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
use crate::index::host::{Host, Unit, detached};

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
    fn level(nodes: &mut [Node], ext: Option<&[u8]>, level: &[usize]) -> Vec<Pending> {
        let paths: Vec<PathBuf> = level.iter().map(|&i| nodes[i].path.clone()).collect();
        let listed = crate::pool::each(paths.len(), |k| list(&paths[k], ext));
        let mut pending = vec![];
        for (&node, listed) in level.iter().zip(listed) {
            let top = nodes[node].top;
            let path = nodes[node].path.clone();
            let rel = nodes[node].rel.clone();
            let mut items = vec![];
            let (entries, failed) = match listed {
                Ok(x) => x,
                Err(e) if top => {
                    nodes[node].items = vec![Item::Problem(fatal(&e), path)];
                    continue;
                }
                Err(e) if gone(&e) => continue,
                Err(e) => {
                    nodes[node].items = vec![Item::Problem(problem(&e), path)];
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
            nodes[node].items = items;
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
                        match crate::path::canonical(&p.path) {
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
            let (nodes, ext) = (&mut self.nodes, self.ext);
            let pending = detached(self.host, || Ok(Walker::level(nodes, ext, &level)))?;
            level = self.settle(pending)?;
        }
        Ok(())
    }

    /// An item into the listing, a node's items depth first; an entry
    /// walked again keeps its first place.
    fn gather(&mut self, item: Item, out: &mut Listing, at: &mut HashMap<String, usize>) {
        match item {
            Item::Node(usize::MAX) => {}
            Item::Node(node) => {
                for item in std::mem::take(&mut self.nodes[node].items) {
                    self.gather(item, out, at);
                }
            }
            Item::Entry(entry) => match at.get(&entry.rel) {
                Some(&i) => out.entries[i] = entry,
                None => {
                    at.insert(entry.rel.clone(), out.entries.len());
                    out.entries.push(entry);
                }
            },
            Item::Problem(p, path) => out.problems.push((p, path)),
        }
    }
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
    // each root as an entry, a problem, or a node to walk
    let mut starts = vec![];
    for (path, rel) in roots {
        let meta = match fs::metadata(&path) {
            Ok(m) => m,
            Err(e) => {
                starts.push(Item::Problem(fatal(&e), path));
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
            if let Some(mtime) = mtime_ns(&meta).filter(|_| keep) {
                let size = meta.len() as i64;
                starts.push(Item::Entry(Entry { rel, mtime, size }));
            }
            continue;
        }
        if !root_hidden {
            match walker.host.units(std::slice::from_ref(&path))?.pop() {
                Some(Unit::Stats(mtime, size)) => {
                    starts.push(Item::Entry(Entry { rel, mtime, size }));
                    continue;
                }
                Some(Unit::Unmeasured) => continue,
                _ => {}
            }
        }
        let canon = crate::path::canonical(&path).unwrap_or_else(|_| path.clone());
        let at = walker.nodes.len();
        walker.nodes.push(Node {
            path,
            rel,
            canon,
            parent: None,
            top: true,
            items: vec![],
        });
        starts.push(Item::Node(at));
    }
    let level: Vec<usize> = starts
        .iter()
        .filter_map(|s| match s {
            Item::Node(i) => Some(*i),
            _ => None,
        })
        .collect();
    walker.run(level)?;
    let mut out = Listing::default();
    let mut at: HashMap<String, usize> = HashMap::new();
    for start in starts {
        walker.gather(start, &mut out, &mut at);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Category;
    use crate::index::host::Scan;
    use crate::index::records::Source;

    /// A host whose format check calls `.unit` directories units, and
    /// `.unmeasured` ones units it cannot measure.
    struct Plain;

    impl Host for Plain {
        fn units(&mut self, dirs: &[PathBuf]) -> Result<Vec<Unit>> {
            Ok(dirs
                .iter()
                .map(|d| {
                    let name = d.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if name.ends_with(".unit") {
                        Unit::Stats(1, 2)
                    } else if name.ends_with(".unmeasured") {
                        Unit::Unmeasured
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

    fn tree() -> crate::tempdir::Dir {
        let dir = crate::tempdir::Dir::new("walk");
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
        // the link back is not entered
        let mut got = rels(&listing);
        got.sort();
        assert_eq!(got, ["a/b/c.h5", "a/d.h5", "e.h5", "x.unit"]);
        // nor is a link resolving to itself
        let dir = tree();
        let me = dir.path().join("me");
        std::os::unix::fs::symlink("me", &me).unwrap();
        let listing = walk(dir.path(), None, None, &mut Plain).unwrap();
        assert_eq!(listing.problems, [(Problem::Loop, me)]);
    }

    #[test]
    fn a_missing_root_is_fatal() {
        let dir = tree();
        let gone = dir.path().join("nothing");
        let listing = walk(&gone, None, None, &mut Plain).unwrap();
        assert!(matches!(listing.problems[0].0, Problem::Fatal(..)));
    }

    fn rels(listing: &Listing) -> Vec<&str> {
        listing.entries.iter().map(|e| e.rel.as_str()).collect()
    }

    #[cfg(unix)]
    #[test]
    fn odd_entries() {
        use std::os::unix::ffi::OsStrExt;
        let dir = tree();
        let root = dir.path();
        // a link to a file is the file, by the target's stats
        std::os::unix::fs::symlink("../e.h5", root.join("a/link.h5")).unwrap();
        // a link to nothing is neither a file nor a folder
        std::os::unix::fs::symlink("nowhere.h5", root.join("a/dangling.h5")).unwrap();
        // a link whose target name is too long to resolve
        std::os::unix::fs::symlink("x".repeat(300), root.join("long")).unwrap();
        // a name not UTF-8, where the filesystem takes one (APFS does not)
        let odd = fs::create_dir(root.join(std::ffi::OsStr::from_bytes(b"bad\xff"))).is_ok();
        fs::create_dir_all(root.join("m.unmeasured/n")).unwrap();
        // a second before the epoch, as `st_mtime_ns` gives it
        let old = fs::File::create(root.join("old.h5")).unwrap();
        old.set_modified(std::time::UNIX_EPOCH - std::time::Duration::from_secs(1))
            .unwrap();
        let listing = walk(root, None, Some(".h5"), &mut Plain).unwrap();
        let mut got = rels(&listing);
        got.sort();
        let want = [
            "a/b/c.h5",
            "a/d.h5",
            "a/link.h5",
            "e.h5",
            "old.h5",
            "x.unit",
        ];
        assert_eq!(got, want);
        let at = |rel: &str| listing.entries.iter().find(|e| e.rel == rel).unwrap();
        let target = fs::metadata(root.join("e.h5")).unwrap();
        assert_eq!(at("a/link.h5").mtime, mtime_ns(&target).unwrap());
        assert_eq!(at("old.h5").mtime, -1_000_000_000);
        let mut problems: Vec<_> = listing.problems.iter().map(|p| p.0.clone()).collect();
        problems.sort_by_key(|p| format!("{p:?}"));
        let too_long = Problem::Fatal(libc::ENAMETOOLONG, "File name too long".into());
        let mut want = vec![too_long];
        want.extend(odd.then_some(Problem::NotUtf8));
        assert_eq!(problems, want);
    }

    #[cfg(unix)]
    #[test]
    fn unreadable_directories() {
        use std::os::unix::fs::PermissionsExt;
        // permissions bind no superuser
        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        let dir = tree();
        let shut = |path: &Path, mode: u32| {
            fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
        };
        let inner = dir.path().join("a/b");
        shut(&inner, 0o000);
        let listing = walk(dir.path(), None, None, &mut Plain);
        let root = walk(&inner, None, None, &mut Plain);
        shut(&inner, 0o755);
        let listing = listing.unwrap();
        assert!(!rels(&listing).contains(&"a/b/c.h5"));
        assert_eq!(listing.problems, [(Problem::Permission, inner.clone())]);
        let denied = Problem::Fatal(libc::EACCES, "Permission denied".into());
        assert_eq!(root.unwrap().problems, [(denied, inner)]);
    }

    /// A host whose format check deletes each `.vanish` directory it is
    /// asked about, as another process might between the check and the
    /// listing.
    struct Vanishing;

    impl Host for Vanishing {
        fn units(&mut self, dirs: &[PathBuf]) -> Result<Vec<Unit>> {
            for d in dirs
                .iter()
                .filter(|d| d.extension() == Some("vanish".as_ref()))
            {
                fs::remove_dir_all(d).unwrap();
            }
            Ok(dirs.iter().map(|_| Unit::No).collect())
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

    #[test]
    fn a_folder_gone_before_it_is_listed_is_skipped() {
        let dir = tree();
        fs::create_dir_all(dir.path().join("a/n.vanish")).unwrap();
        fs::write(dir.path().join("a/n.vanish/f.h5"), b"x").unwrap();
        let listing = walk(dir.path(), None, None, &mut Vanishing).unwrap();
        assert!(listing.problems.is_empty(), "{:?}", listing.problems);
        assert!(!rels(&listing).iter().any(|r| r.contains("vanish")));
    }

    #[test]
    fn roots_that_are_units_or_filtered_files() {
        let dir = tree();
        let unmeasured = dir.path().join("y.unmeasured");
        fs::create_dir(&unmeasured).unwrap();
        fs::write(unmeasured.join("m.h5"), b"x").unwrap();
        let listing = walk(&unmeasured, None, None, &mut Plain).unwrap();
        assert!(listing.entries.is_empty() && listing.problems.is_empty());
        // a unit root is its one entry; a hidden root is walked all the same
        let unit = walk(&dir.path().join("x.unit"), None, None, &mut Plain).unwrap();
        assert_eq!(
            unit.entries,
            [Entry {
                rel: ".".into(),
                mtime: 1,
                size: 2
            }]
        );
        let hidden = walk(&dir.path().join(".hidden"), None, None, &mut Plain).unwrap();
        assert_eq!(rels(&hidden), ["f.h5"]);
        // a scope that is a file of another extension, and a file walked twice
        fs::write(dir.path().join("f.txt"), b"x").unwrap();
        let scopes = ["f.txt", "a", "a/d.h5"].map(String::from);
        let listing = walk(dir.path(), Some(&scopes), Some(".h5"), &mut Plain).unwrap();
        let mut got = rels(&listing);
        got.sort();
        assert_eq!(got, ["a/b/c.h5", "a/d.h5"]);
    }
}
