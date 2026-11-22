//! The directory walk of an index update: the scan units under the spool
//! directory, or under some scopes of it, with their stats.
//!
//! The order and rules are dascore's indexer walk: entries in readdir
//! order, depth first; hidden names skipped, though a hidden symlink is
//! still followed and what following it meets is reported; symlinks
//! followed; `ext` matched against file names; each directory not hidden
//! offered to the directory-format check before it is entered.
//!
//! The walk goes a level at a time: every directory of a level is listed
//! and its entries stat'ed on the engine's pool, then the level's
//! subdirectories go to the format check in one call on the calling
//! thread, where the caller's context is. The listings are joined depth
//! first at the end.
//!
//! An entry the walk cannot read is a problem, kept in walk order for the
//! update to report: no permission, a symlink loop (a directory link to an
//! ancestor, or a link resolving to itself) or a name that is not UTF-8,
//! which an index cannot store. An entry vanishing mid-walk is skipped.
//! Any other failure is fatal.

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::error::Result;
use crate::index::host::{Host, Unit};

/// Why the walk left an entry out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Problem {
    Permission,
    Loop,
    NotUtf8,
    /// Anything else, which the update raises: the OS error code and text.
    Fatal(i32, String),
}

/// One scan unit, by its path relative to the spool directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub rel: String,
    pub mtime: i64,
    pub size: i64,
}

/// The units under some roots, by relative path in walk order (a path
/// walked twice keeps its first place), and the problems met, in order.
#[derive(Default, Debug)]
pub struct Listing {
    pub entries: Vec<Entry>,
    pub problems: Vec<(Problem, PathBuf)>,
}

/// A relative path's absolute spelling under `root`.
pub fn abs_of(root: &Path, rel: &str) -> PathBuf {
    let mut out = root.to_path_buf();
    if rel != "." {
        out.extend(rel.split('/'));
    }
    out
}

fn rel_join(prefix: &str, name: &str) -> String {
    if prefix == "." {
        name.to_string()
    } else {
        format!("{prefix}/{name}")
    }
}

/// Nanoseconds since the epoch, as `st_mtime_ns` reads them.
pub fn mtime_ns(meta: &fs::Metadata) -> Option<i64> {
    let t = meta.modified().ok()?;
    match t.duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => i64::try_from(d.as_nanos()).ok(),
        Err(e) => i64::try_from(e.duration().as_nanos()).ok().map(|x| -x),
    }
}

/// A file's (mtime_ns, size), or None where the filesystem will not say.
pub fn stats(path: &Path) -> Option<(i64, i64)> {
    let meta = fs::metadata(path).ok()?;
    Some((mtime_ns(&meta)?, meta.len() as i64))
}

/// The entry is gone (deleted, or a parent replaced) since it was listed.
fn gone(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
    )
}

fn looped(e: &io::Error) -> bool {
    #[cfg(unix)]
    return e.raw_os_error() == Some(libc::ELOOP);
    // ERROR_CANT_RESOLVE_FILENAME
    #[cfg(windows)]
    return e.raw_os_error() == Some(1921);
    #[cfg(not(any(unix, windows)))]
    return false;
}

fn fatal(e: &io::Error) -> Problem {
    let mut text = e.to_string();
    if let Some(at) = text.rfind(" (os error ") {
        text.truncate(at);
    }
    Problem::Fatal(e.raw_os_error().unwrap_or(0), text)
}

fn problem(e: &io::Error) -> Problem {
    if e.kind() == io::ErrorKind::PermissionDenied {
        Problem::Permission
    } else if looped(e) {
        Problem::Loop
    } else {
        fatal(e)
    }
}

fn hidden(name: &[u8]) -> bool {
    name.first() == Some(&b'.')
}

/// What one listed entry is to the walk.
enum Class {
    Skip,
    File(i64, i64),
    Dir { link: bool },
    Problem(Problem),
}

fn classify(entry: &fs::DirEntry, ext: Option<&[u8]>) -> Class {
    let name = entry.file_name();
    let bytes = name.as_encoded_bytes();
    let ftype = match entry.file_type() {
        Ok(t) => t,
        Err(e) if gone(&e) => return Class::Skip,
        Err(e) => return Class::Problem(problem(&e)),
    };
    let mut meta = None;
    let (file, dir) = if ftype.is_symlink() {
        match fs::metadata(entry.path()) {
            Ok(m) => {
                let kinds = (m.is_file(), m.is_dir());
                meta = Some(m);
                kinds
            }
            // a dangling link is neither
            Err(e) if gone(&e) => (false, false),
            Err(e) => return Class::Problem(problem(&e)),
        }
    } else {
        (ftype.is_file(), ftype.is_dir())
    };
    if file && ext.is_none_or(|ext| bytes.ends_with(ext)) {
        if hidden(bytes) {
            return Class::Skip;
        }
        if name.to_str().is_none() {
            return Class::Problem(Problem::NotUtf8);
        }
        let meta = match meta {
            Some(m) => m,
            None => match entry.metadata() {
                Ok(m) => m,
                Err(e) if gone(&e) => return Class::Skip,
                Err(e) => return Class::Problem(problem(&e)),
            },
        };
        return match mtime_ns(&meta) {
            Some(t) => Class::File(t, meta.len() as i64),
            None => Class::Skip,
        };
    }
    if dir && !hidden(bytes) {
        if name.to_str().is_none() {
            return Class::Problem(Problem::NotUtf8);
        }
        return Class::Dir {
            link: ftype.is_symlink(),
        };
    }
    Class::Skip
}

/// One listed directory's items, in readdir order.
enum Item {
    Entry(Entry),
    Problem(Problem, PathBuf),
    /// A subdirectory walked as its own node.
    Node(usize),
}

/// A directory the walk enters.
struct Node {
    path: PathBuf,
    rel: String,
    /// Its canonical path, for loop checks against its ancestors'.
    canon: PathBuf,
    parent: Option<usize>,
    /// The root's own listing failing is fatal.
    top: bool,
    items: Vec<Item>,
}

/// A subdirectory met while listing, waiting for the format check.
struct Pending {
    node: usize,
    slot: usize,
    path: PathBuf,
    rel: String,
    link: bool,
}

/// One directory's listing: its classified entries, and the error that
/// ended it early, if one did.
type Listed = std::result::Result<(Vec<(fs::DirEntry, Class)>, Option<io::Error>), io::Error>;

fn list(path: &Path, ext: Option<&[u8]>) -> Listed {
    let read = fs::read_dir(path)?;
    let mut entries = vec![];
    let mut failed = None;
    for entry in read {
        match entry {
            Ok(e) => entries.push(e),
            Err(e) => {
                failed = Some(e);
                break;
            }
        }
    }
    let classes = crate::pool::each(entries.len(), |i| classify(&entries[i], ext));
    Ok((entries.into_iter().zip(classes).collect(), failed))
}

struct Walker<'a> {
    host: &'a mut dyn Host,
    ext: Option<&'a [u8]>,
    nodes: Vec<Node>,
}

impl Walker<'_> {
    fn ancestors_hold(&self, mut at: Option<usize>, canon: &Path) -> bool {
        while let Some(i) = at {
            if self.nodes[i].canon == canon {
                return true;
            }
            at = self.nodes[i].parent;
        }
        false
    }

    /// List one level of nodes; return the subdirectories met.
    fn level(&mut self, level: &[usize]) -> Vec<Pending> {
        let ext = self.ext;
        let paths: Vec<PathBuf> = level.iter().map(|&i| self.nodes[i].path.clone()).collect();
        let listed = crate::pool::each(paths.len(), |k| list(&paths[k], ext));
        let mut pending = vec![];
        for (&node, listed) in level.iter().zip(listed) {
            let top = self.nodes[node].top;
            let path = self.nodes[node].path.clone();
            let rel = self.nodes[node].rel.clone();
            let mut items = vec![];
            let (entries, failed) = match listed {
                Ok(x) => x,
                Err(e) if top => {
                    self.nodes[node].items = vec![Item::Problem(fatal(&e), path)];
                    continue;
                }
                Err(e) if gone(&e) => continue,
                Err(e) => {
                    self.nodes[node].items = vec![Item::Problem(problem(&e), path)];
                    continue;
                }
            };
            for (entry, class) in entries {
                let name = entry.file_name();
                let name = name.to_str().unwrap_or_default();
                match class {
                    Class::Skip => {}
                    Class::File(mtime, size) => items.push(Item::Entry(Entry {
                        rel: rel_join(&rel, name),
                        mtime,
                        size,
                    })),
                    Class::Problem(p) => items.push(Item::Problem(p, entry.path())),
                    Class::Dir { link } => {
                        pending.push(Pending {
                            node,
                            slot: items.len(),
                            path: entry.path(),
                            rel: rel_join(&rel, name),
                            link,
                        });
                        // filled once the format check has answered
                        items.push(Item::Node(usize::MAX));
                    }
                }
            }
            if let Some(e) = failed {
                if top {
                    items.push(Item::Problem(fatal(&e), path));
                } else if !gone(&e) {
                    items.push(Item::Problem(problem(&e), path));
                }
            }
            self.nodes[node].items = items;
        }
        pending
    }

    /// Settle a level's subdirectories: units become entries, the rest
    /// nodes of the next level.
    fn settle(&mut self, pending: Vec<Pending>) -> Result<Vec<usize>> {
        let dirs: Vec<PathBuf> = pending.iter().map(|p| p.path.clone()).collect();
        let answers = if dirs.is_empty() {
            vec![]
        } else {
            self.host.units(&dirs)?
        };
        let mut next = vec![];
        for (p, answer) in pending.into_iter().zip(answers) {
            let item = match answer {
                Unit::Stats(mtime, size) => Item::Entry(Entry {
                    rel: p.rel,
                    mtime,
                    size,
                }),
                // its members would not say: left out, as a failed stat is
                Unit::Unmeasured => Item::Node(usize::MAX),
                Unit::No => {
                    let canon = if p.link {
                        match fs::canonicalize(&p.path) {
                            Ok(c) => Some(c),
                            Err(e) if gone(&e) => None,
                            Err(e) => {
                                self.nodes[p.node].items[p.slot] =
                                    Item::Problem(problem(&e), p.path);
                                continue;
                            }
                        }
                    } else {
                        let name = p.path.file_name().unwrap_or_default();
                        Some(self.nodes[p.node].canon.join(name))
                    };
                    match canon {
                        None => Item::Node(usize::MAX),
                        Some(c) if self.ancestors_hold(Some(p.node), &c) => {
                            Item::Problem(Problem::Loop, p.path)
                        }
                        Some(canon) => {
                            let at = self.nodes.len();
                            self.nodes.push(Node {
                                path: p.path,
                                rel: p.rel,
                                canon,
                                parent: Some(p.node),
                                top: false,
                                items: vec![],
                            });
                            next.push(at);
                            Item::Node(at)
                        }
                    }
                }
            };
            self.nodes[p.node].items[p.slot] = item;
        }
        Ok(next)
    }

    /// Walk from some nodes until no level is left.
    fn run(&mut self, mut level: Vec<usize>) -> Result<()> {
        while !level.is_empty() {
            self.host.interrupted()?;
            let pending = self.level(&level);
            level = self.settle(pending)?;
        }
        Ok(())
    }

    /// The items under a node, depth first.
    fn flatten(&mut self, node: usize, out: &mut Vec<Item>) {
        let items = std::mem::take(&mut self.nodes[node].items);
        for item in items {
            match item {
                Item::Node(usize::MAX) => {}
                Item::Node(child) => self.flatten(child, out),
                other => out.push(other),
            }
        }
    }
}

/// What one root gives before its walk: the root itself as a unit, or a
/// node to walk.
enum Root {
    Items(Vec<Item>),
    Node(usize),
}

/// Walk the spool directory `root`, or only its `scopes` (paths relative
/// to it).
pub fn walk(
    root: &Path,
    scopes: Option<&[String]>,
    ext: Option<&str>,
    host: &mut dyn Host,
) -> Result<Listing> {
    let roots: Vec<(PathBuf, String)> = match scopes {
        None => vec![(root.to_path_buf(), ".".to_string())],
        Some(scopes) => scopes
            .iter()
            .map(|s| (abs_of(root, s), s.clone()))
            .collect(),
    };
    let mut walker = Walker {
        host,
        ext: ext.map(str::as_bytes),
        nodes: vec![],
    };
    let mut starts = vec![];
    for (path, rel) in roots {
        let meta = match fs::metadata(&path) {
            Ok(m) => m,
            Err(e) => {
                starts.push(Root::Items(vec![Item::Problem(fatal(&e), path)]));
                continue;
            }
        };
        let root_hidden = path
            .file_name()
            .is_some_and(|n| hidden(n.as_encoded_bytes()));
        if !meta.is_dir() {
            // the root is the unit
            let bytes = path.as_os_str().as_encoded_bytes();
            let keep = !root_hidden && walker.ext.is_none_or(|ext| bytes.ends_with(ext));
            let items = match mtime_ns(&meta) {
                Some(mtime) if keep => vec![Item::Entry(Entry {
                    rel,
                    mtime,
                    size: meta.len() as i64,
                })],
                _ => vec![],
            };
            starts.push(Root::Items(items));
            continue;
        }
        if !root_hidden {
            match walker.host.units(std::slice::from_ref(&path))?.pop() {
                Some(Unit::Stats(mtime, size)) => {
                    starts.push(Root::Items(vec![Item::Entry(Entry { rel, mtime, size })]));
                    continue;
                }
                Some(Unit::Unmeasured) => {
                    starts.push(Root::Items(vec![]));
                    continue;
                }
                _ => {}
            }
        }
        let canon = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        let at = walker.nodes.len();
        walker.nodes.push(Node {
            path,
            rel,
            canon,
            parent: None,
            top: true,
            items: vec![],
        });
        starts.push(Root::Node(at));
    }
    let level: Vec<usize> = starts
        .iter()
        .filter_map(|s| match s {
            Root::Node(i) => Some(*i),
            Root::Items(_) => None,
        })
        .collect();
    walker.run(level)?;
    let mut items = vec![];
    for start in starts {
        match start {
            Root::Items(found) => items.extend(found),
            Root::Node(i) => walker.flatten(i, &mut items),
        }
    }
    let mut out = Listing::default();
    let mut at: HashMap<String, usize> = HashMap::new();
    for item in items {
        match item {
            Item::Entry(entry) => match at.get(&entry.rel) {
                Some(&i) => out.entries[i] = entry,
                None => {
                    at.insert(entry.rel.clone(), out.entries.len());
                    out.entries.push(entry);
                }
            },
            Item::Problem(p, path) => out.problems.push((p, path)),
            Item::Node(_) => {}
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Category;
    use crate::index::host::Scan;
    use crate::index::records::Source;

    /// A host whose format check calls `units/` directories units.
    struct Plain;

    impl Host for Plain {
        fn units(&mut self, dirs: &[PathBuf]) -> Result<Vec<Unit>> {
            Ok(dirs
                .iter()
                .map(|d| {
                    let name = d.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if name.ends_with(".unit") {
                        Unit::Stats(1, 2)
                    } else {
                        Unit::No
                    }
                })
                .collect())
        }
        fn key_problem(&mut self, _: &str) -> Result<Option<String>> {
            Ok(None)
        }
        fn units_compatible(&mut self, _: &str, _: &str) -> Result<bool> {
            Ok(true)
        }
        fn scan(&mut self, _: &Path, _: &[Scan]) -> Result<Vec<Source>> {
            Ok(vec![])
        }
        fn warn(&mut self, _: Category, _: &str) -> Result<()> {
            Ok(())
        }
        fn report(&mut self, _: &Problem, _: &Path) -> Result<()> {
            Ok(())
        }
        fn interrupted(&mut self) -> Result<()> {
            Ok(())
        }
    }

    fn tree() -> tempdir::Dir {
        let dir = tempdir::Dir::new("walk");
        let root = dir.path();
        for rel in [
            "a/b/c.h5",
            "a/d.h5",
            "e.h5",
            ".hidden/f.h5",
            "a/.g.h5",
            "x.unit/m",
        ] {
            let path = root.join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"x").unwrap();
        }
        dir
    }

    /// The depth-first order of a sequential walk, for comparison.
    fn sequential(root: &Path, rel: &str, out: &mut Vec<String>) {
        for entry in fs::read_dir(root).unwrap() {
            let entry = entry.unwrap();
            let name = entry.file_name().into_string().unwrap();
            let sub = rel_join(rel, &name);
            if name.starts_with('.') {
                continue;
            }
            if entry.file_type().unwrap().is_dir() {
                if name.ends_with(".unit") {
                    out.push(sub);
                } else {
                    sequential(&entry.path(), &sub, out);
                }
            } else {
                out.push(sub);
            }
        }
    }

    #[test]
    fn walks_depth_first_in_readdir_order() {
        let dir = tree();
        let listing = walk(dir.path(), None, None, &mut Plain).unwrap();
        let got: Vec<String> = listing.entries.iter().map(|e| e.rel.clone()).collect();
        let mut want = vec![];
        sequential(dir.path(), ".", &mut want);
        assert_eq!(got, want);
        assert!(listing.problems.is_empty());
        let unit = listing.entries.iter().find(|e| e.rel == "x.unit").unwrap();
        assert_eq!((unit.mtime, unit.size), (1, 2));
    }

    #[test]
    fn scopes_and_extensions() {
        let dir = tree();
        let scopes = vec!["a".to_string(), "e.h5".to_string()];
        let listing = walk(dir.path(), Some(&scopes), Some(".h5"), &mut Plain).unwrap();
        let mut got: Vec<String> = listing.entries.iter().map(|e| e.rel.clone()).collect();
        got.sort();
        assert_eq!(got, ["a/b/c.h5", "a/d.h5", "e.h5"]);
    }

    #[cfg(unix)]
    #[test]
    fn loops_are_problems() {
        let dir = tree();
        std::os::unix::fs::symlink(dir.path().join("a"), dir.path().join("a/b/up")).unwrap();
        let listing = walk(dir.path(), None, None, &mut Plain).unwrap();
        assert_eq!(listing.problems.len(), 1);
        assert_eq!(listing.problems[0].0, Problem::Loop);
    }

    #[test]
    fn a_missing_root_is_fatal() {
        let dir = tree();
        let gone = dir.path().join("nothing");
        let listing = walk(&gone, None, None, &mut Plain).unwrap();
        assert!(matches!(listing.problems[0].0, Problem::Fatal(..)));
    }

    /// A temporary directory, removed when dropped.
    mod tempdir {
        use std::path::{Path, PathBuf};

        pub struct Dir(PathBuf);

        impl Dir {
            pub fn new(tag: &str) -> Dir {
                use std::sync::atomic::{AtomicUsize, Ordering};
                static N: AtomicUsize = AtomicUsize::new(0);
                let n = N.fetch_add(1, Ordering::Relaxed);
                let path =
                    std::env::temp_dir().join(format!("daso3-{tag}-{}-{n}", std::process::id()));
                let _ = std::fs::remove_dir_all(&path);
                std::fs::create_dir_all(&path).unwrap();
                Dir(path)
            }

            pub fn path(&self) -> &Path {
                &self.0
            }
        }

        impl Drop for Dir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
    }
}
