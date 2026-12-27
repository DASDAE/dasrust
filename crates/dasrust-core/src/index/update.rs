//! A directory index's update: walk, diff, apply moves and deletions,
//! scan what changed, write it, keep the order, and mark a first update
//! done. Every step that writes is one transaction, and no caller code
//! runs while one is open; every step on the index or the walk's listing
//! runs detached from the caller (`Host::detached`).

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};

use rusqlite::{Connection, OptionalExtension as _};

use crate::error::Category;
use crate::error::{Error, Kind, Result};
use crate::index::base::{Directory, Standing};
use crate::index::conn::Metadata;
use crate::index::hive::Rules;
use crate::index::host::{Host, Scan, detached};
use crate::index::ingest::plan_units;
use crate::index::order;
use crate::index::records::Source;
use crate::index::sync::{self, Stored};
use crate::index::walk::{self, abs_of};
use crate::index::write::{self, Move, Wrote};
use crate::values::text::py_float;

/// What an update is asked to do.
#[derive(Clone, Debug, Default)]
pub struct Update {
    /// Files or folders to walk alone: each path, and how the caller's
    /// object shows it.
    pub paths: Option<Vec<(String, String)>>,
    /// Rescan walked sources that gave no patches.
    pub retry: bool,
    pub ext: Option<String>,
}

fn now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as i64)
}

/// Whether an index's metadata say its files were scanned under the decode
/// `dir` reads with.
pub fn same_decode(dir: &Directory, meta: &Metadata) -> bool {
    recorded(meta, &dir.decode)
}

/// Whether an index's metadata record `decode`.
fn recorded(meta: &Metadata, (snap, shift): &(String, f64)) -> bool {
    meta.snap.as_deref() == Some(snap.as_str()) && meta.max_shift == Some(*shift)
}

/// Where an index stands for a host that reads its files under `decode`
/// with `readers` (`Host::readers`), by its metadata `meta` alone, and
/// whether it records those settings.
pub fn standing_of(meta: &Metadata, decode: &(String, f64), readers: &str) -> (Standing, bool) {
    let same = recorded(meta, decode) && meta.readers == readers;
    let standing = Standing {
        initial_done: meta.last_indexed_ns > 0 && same,
        reset: meta.last_indexed_ns < 0,
    };
    (standing, same)
}

/// The settings files are read under: the snap, as JSON, the `max_shift` and
/// whose readers (`Host::readers`).
type Settings<'a> = (Option<&'a str>, Option<f64>, &'a str);

/// Settings as messages state them: what of them is not as in `other`.
pub fn stated((snap, shift, readers): Settings<'_>, other: Settings<'_>) -> String {
    let mut out = vec![];
    if (snap, shift) != (other.0, other.1) {
        let shift = shift.map_or("None".to_string(), py_float);
        out.push(format!(
            "with snap={} and max_shift={shift}",
            snap.unwrap_or("None")
        ));
    }
    if readers != other.2 {
        let under = match readers {
            "dascore" => ", as under native_readers(False)",
            _ => "",
        };
        out.push(format!("by {readers}'s readers{under}"));
    }
    out.join(" ")
}

/// The refusal of an update of the index at `path`, which records the
/// settings `recorded` where it was opened to be read under `opened`
/// (`Host::keeps_decode`).
fn moved(path: &Path, recorded: Settings<'_>, opened: Settings<'_>) -> Error {
    let msg = format!(
        "The index {} was scanned again {} since it was opened to be read {}; open it again.",
        path.display(),
        stated(recorded, opened),
        stated(opened, recorded),
    );
    Error::text(Kind::InvalidIndex, msg)
}

/// `f` in one write transaction of an update. That of a host that keeps
/// its decode is refused before it writes anything where another update has
/// scanned the index again under another since this one began: the rows are
/// that update's, and the host read its files, and planned what to drop,
/// under the one the index was opened with.
fn written<T: Send>(
    dir: &Directory,
    host: &mut dyn Host,
    f: impl FnOnce(&Connection) -> Result<T> + Send,
) -> Result<T> {
    let (keeps, ours) = (host.keeps_decode(), host.readers()?);
    detached(host, || {
        // asked before the write, which holds the connection that knows it
        let path = dir.path();
        dir.write(|c| {
            let (snap, shift, readers) = write::decode(c)?;
            let recorded = (snap.as_deref(), shift, readers.as_str());
            let opened = (Some(dir.decode.0.as_str()), Some(dir.decode.1), ours);
            match keeps && recorded != opened {
                true => Err(moved(&path, recorded, opened)),
                false => f(c),
            }
        })
    })
}

/// Start the index again where its files were scanned under another
/// decode or with other readers, and note where it stands. Checked before
/// each update, since another spool of the directory may have changed it. For
/// a host that keeps its decode, one changed since the index was opened, in
/// an index an update finished, is refused, not cleared.
fn check_decode(dir: &Directory, host: &mut dyn Host) -> Result<()> {
    let mut meta = detached(host, || dir.metadata())?;
    let (snap, shift) = &dir.decode;
    let (keeps, readers) = (host.keeps_decode(), host.readers()?);
    let (_, same) = standing_of(&meta, &dir.decode, readers);
    if !same {
        let recorded = (meta.snap.as_deref(), meta.max_shift, meta.readers.as_str());
        let opened = (Some(snap.as_str()), Some(*shift), readers);
        // rows an interrupted first update wrote are as stale; it leaves
        // them under the mark 0, or -1 after a rebuild
        let marked = meta.last_indexed_ns > 0;
        if marked && keeps {
            let path = detached(host, || Ok(dir.path()))?;
            return Err(moved(&path, recorded, opened));
        }
        let stale = marked || detached(host, || dir.read(sync::holds_sources))?;
        if stale {
            let msg = format!(
                "The index of {} was scanned {}; rescanning its files {}.",
                dir.root.display(),
                stated(recorded, opened),
                stated(opened, recorded),
            );
            host.warn(Category::User, &msg)?;
        }
        let started = detached(host, || {
            dir.write(|c| {
                // another started it again since, or its rows are there,
                // under the decode it records, or it finished, which a
                // host that keeps its decode leaves
                if write::decode(c)? != (meta.snap.clone(), meta.max_shift, meta.readers.clone())
                    || (keeps && write::is_done(c)?)
                    || (!stale && sync::holds_sources(c)?)
                {
                    return Ok(false);
                }
                if stale {
                    write::clear(c)?;
                }
                write::set_decode(c, snap, *shift, readers)?;
                Ok(true)
            })
        })?;
        if !started {
            return check_decode(dir, host);
        }
        if stale {
            meta.last_indexed_ns = -1;
        }
        (meta.snap, meta.max_shift) = (Some(snap.clone()), Some(*shift));
        meta.readers = readers.into();
    }
    dir.set_standing(standing_of(&meta, &dir.decode, readers).0);
    Ok(())
}

/// Run the first update where none finished, true where it ran. An index
/// one finished is left as it stands.
pub fn ensure_updated(dir: &Directory, host: &mut dyn Host) -> Result<bool> {
    if !dir.standing().initial_done {
        check_decode(dir, host)?;
    }
    if dir.standing().initial_done {
        return Ok(false);
    }
    update(dir, &Update::default(), host)?;
    Ok(true)
}

/// A path made absolute against `base` and cleaned of `.` and `..`, as
/// `os.path.abspath` does, without reading the filesystem.
fn absolute(base: &Path, path: &str) -> PathBuf {
    let mut out = PathBuf::new();
    for part in base.join(path).components() {
        match part {
            Component::ParentDir => {
                if out.parent().is_some() {
                    out.pop();
                }
            }
            // `components` drops each `.` but a leading one, which an
            // absolute base has not
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// The scopes `paths` name, relative and POSIX, refusing bad ones.
fn scopes(root: &Path, paths: &[(String, String)], stored: &[Stored]) -> Result<Vec<String>> {
    let held: HashSet<&str> = stored.iter().map(|s| s.path.as_str()).collect();
    let base = absolute(root, ".");
    let mut out = vec![];
    for (path, one) in paths {
        let full = absolute(&base, path);
        let Some(rel) = crate::path::under(&full, &base) else {
            return Err(Error::text(
                Kind::Value,
                format!("{one} is not inside the spool directory {}", root.display()),
            ));
        };
        let parts: Vec<String> = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect();
        if parts.iter().any(|p| p.starts_with('.')) {
            return Err(Error::text(
                Kind::Value,
                format!("{one} is hidden, and the index skips hidden paths"),
            ));
        }
        // the folders holding it, deepest first, then the root
        let mut parents: Vec<String> = (1..parts.len())
            .rev()
            .map(|n| parts[..n].join("/"))
            .collect();
        if !parts.is_empty() {
            parents.push(".".into());
        }
        if let Some(source) = parents.iter().find(|p| held.contains(p.as_str())) {
            return Err(Error::text(
                Kind::Value,
                format!("{one} is inside the indexed source {source}; name that"),
            ));
        }
        out.push(if parts.is_empty() {
            ".".to_string()
        } else {
            parts.join("/")
        });
    }
    Ok(out)
}

/// Whether another update has written a source since this one began, which
/// found it stored as of `before`, and saw its file at a later time, or longer.
fn overtaken(conn: &Connection, source: &Source, before: Option<(i64, i64)>) -> Result<bool> {
    let mut stmt = conn.prepare_cached(
        "SELECT mtime_ns, size_bytes FROM sources WHERE base_uri = '' AND source_path = ?",
    )?;
    let now = stmt.query_row([&source.path], |row| Ok((row.get(0)?, row.get(1)?)));
    let now: Option<(Option<i64>, Option<i64>)> = now.optional()?;
    let now = now.and_then(|(mtime, size)| mtime.zip(size));
    Ok(now != before && now > source.mtime_ns.zip(source.size_bytes))
}

/// Write records with their attr units planned, again where another
/// writer moved the units in between; with `keep_order`, or where the index
/// is marked done, keep the order too. One another update has `overtaken`
/// is left as that wrote it; `before` has the stats stored as this began.
fn write_records(
    dir: &Directory,
    records: &[Source],
    before: &HashMap<&str, Option<(i64, i64)>>,
    host: &mut dyn Host,
    keep_order: bool,
) -> Result<()> {
    loop {
        let stored = detached(host, || dir.read(write::stored_units))?;
        let attrs = records
            .iter()
            .flat_map(|s| &s.patches)
            .flat_map(|p| &p.attrs);
        let plan = plan_units(attrs, &stored, host)?;
        let wrote = written(dir, host, |c| {
            let mut ours = Cow::Borrowed(records);
            for (k, source) in records.iter().enumerate().rev() {
                if overtaken(c, source, before.get(&*source.path).copied().flatten())? {
                    ours.to_mut().remove(k);
                }
            }
            let wrote = write::write(c, &ours, &plan)?;
            // another update may have finished the first since this one began
            if wrote == Wrote::Done && (keep_order || write::is_done(c)?) {
                order::renumber(c)?;
            }
            Ok(wrote)
        })?;
        if wrote == Wrote::Done {
            return Ok(());
        }
    }
}

/// Sources scanned, validated and written this many at a time, so an
/// update holds no more than a batch of them, as dascore's does.
pub const BATCH: usize = 500;

/// Update the index: scan new and changed sources, drop removed ones,
/// rename moved ones in place. Callers hold `dir.syncing`, so updates of
/// one base run one at a time.
pub fn update(dir: &Directory, opts: &Update, host: &mut dyn Host) -> Result<()> {
    update_in(dir, opts, host, BATCH)
}

/// `update`, scanning and writing `batch` sources at a time.
fn update_in(dir: &Directory, opts: &Update, host: &mut dyn Host, batch: usize) -> Result<()> {
    check_decode(dir, host)?;
    let standing = dir.standing();
    let stored = detached(host, || dir.read(sync::stored))?;
    // only a new, empty index may be built a scope at a time
    let unfinished = !standing.initial_done && (!stored.is_empty() || standing.reset);
    if opts.paths.is_some() && unfinished {
        let msg = format!(
            "The index of {} was rebuilt or never finished its first update; ignoring \
             paths and walking the whole directory.",
            dir.root.display()
        );
        host.warn(Category::User, &msg)?;
    }
    let scoped = match &opts.paths {
        Some(paths) if !unfinished => Some(scopes(&dir.root, paths, &stored)?),
        _ => None,
    };
    let root = &dir.root;
    let mut listing = match &scoped {
        // a vanished root raises rather than reading as deletions
        Some(scopes) if root.is_dir() => {
            let present: Vec<String> = scopes
                .iter()
                .filter(|s| abs_of(root, s).exists())
                .cloned()
                .collect();
            walk::walk(root, Some(&present), opts.ext.as_deref(), host)?
        }
        _ => walk::walk(root, None, opts.ext.as_deref(), host)?,
    };
    if let Some(map_dir) = host.index_map_dir()? {
        let relative = map_dir
            .strip_prefix(root)
            .ok()
            .map(Path::to_path_buf)
            .or_else(|| {
                let root = root.canonicalize().ok()?;
                let map = map_dir.canonicalize().ok()?;
                map.strip_prefix(root).ok().map(Path::to_path_buf)
            });
        if let Some(relative) = relative {
            listing
                .entries
                .retain(|entry| !super::map::foreign_artifact(Path::new(&entry.rel), &relative));
        }
    }
    for (problem, path) in &listing.problems {
        host.report(problem, path)?;
    }
    let mut rules = Rules::default();
    let plan = sync::plan(
        root,
        &listing,
        &stored,
        scoped.as_deref(),
        opts.retry,
        &mut rules,
        host,
    )?;
    let mut moves = vec![];
    for (old, new) in &plan.moves {
        let attrs = rules.attrs_warned(&new.rel, host)?;
        moves.push(Move {
            old: old.clone(),
            new: new.rel.clone(),
            attrs,
        });
    }
    if !moves.is_empty() || !plan.stale.is_empty() {
        let stale: Vec<&str> = plan.stale.iter().map(String::as_str).collect();
        written(dir, host, |c| {
            write::floor(c)?;
            write::move_rows(c, &moves)?;
            write::delete(c, &stale)?;
            order::renumber(c)?;
            Ok(())
        })?;
    }
    if !plan.changed.is_empty() {
        let before = stored.iter().map(|s| (&*s.path, s.stats)).collect();
        // An established index keeps its order with every batch, as reads
        // see it between them, and so does one another process marked done
        // meanwhile. A first update keeps it once, with its mark: one
        // stopped before that is not marked done, so the next update walks
        // the whole directory again and keeps the order.
        host.start_scan(plan.changed.len())?;
        // a first update interrupted after a batch with patches resumes as
        // one scan of the whole directory would end
        let resumed = unfinished && !stored.is_empty();
        let scanned: Result<()> = (|| {
            let units: Vec<Scan> = plan
                .changed
                .iter()
                .map(|e| Scan {
                    rel: e.rel.clone(),
                    abs: abs_of(root, &e.rel),
                    mtime_ns: e.mtime,
                    size_bytes: e.size,
                })
                .collect();
            let given = host.batches(&units)?;
            let own = given.is_none();
            let sizes = given.unwrap_or_else(|| {
                let n = units.len();
                (0..n).step_by(batch).map(|k| batch.min(n - k)).collect()
            });
            // the update's own batches wait for the scan to meet a patch: a
            // scan finding none raises at its end where a reader's
            // dependency is missing, and must not first store the files it
            // skipped; the last waits for that end
            let (mut found, mut waiting): (bool, Vec<Vec<Source>>) = (resumed || !own, vec![]);
            let (mut start, last) = (0, sizes.len());
            for (k, size) in sizes.into_iter().enumerate() {
                let (changed, units) = (
                    &plan.changed[start..start + size],
                    &units[start..start + size],
                );
                start += size;
                let mut records = match host.scan(root, units) {
                    Ok(records) => records,
                    Err(e) => {
                        // the patch met before a failure wrote those waiting
                        if host.met_a_patch() {
                            for records in waiting {
                                write_records(dir, &records, &before, host, standing.initial_done)?;
                            }
                        }
                        return Err(e);
                    }
                };
                found = found || records.iter().any(|s| !s.patches.is_empty());
                // every unit walked gets a row, patches or none, so one no
                // reader reads is not new on every update
                let recorded: HashSet<String> = records.iter().map(|s| s.path.clone()).collect();
                for e in changed {
                    if !recorded.contains(&e.rel) {
                        let attrs = rules.attrs(&e.rel, host)?;
                        records.push(Source::unread(&e.rel, e.mtime, e.size, attrs));
                    }
                }
                waiting.push(records);
                if found {
                    // all but the last of the update's own batches
                    let held = usize::from(own && k + 1 == last);
                    for records in waiting.drain(..waiting.len() - held) {
                        write_records(dir, &records, &before, host, standing.initial_done)?;
                    }
                }
            }
            host.scanned_all(found)?;
            for records in waiting {
                write_records(dir, &records, &before, host, standing.initial_done)?;
            }
            host.wrote_all()
        })();
        let closed = host.end_scan();
        scanned?;
        closed?;
    }
    if !standing.initial_done {
        // ordered with the mark, so a batch another update writes before it
        // is ordered by it, and one written after sees the index done
        written(dir, host, |c| {
            order::renumber(c)?;
            write::mark_done(c, now())
        })?;
        dir.set_standing(Standing {
            initial_done: true,
            reset: standing.reset,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::conn::Fresh;
    use crate::index::host::Unit;
    use crate::index::walk::Problem;

    /// A source of one patch, as a reader gives it.
    fn patched(scan: &Scan) -> Source {
        let patch = crate::index::records::Patch {
            key: String::new(),
            dims: "time".into(),
            dtype: "float64".into(),
            data_size: Some(1),
            attrs: vec![],
            coords: vec![],
            attrs_complete: false,
            attr_dtypes: None,
            attr_defaults: None,
            data_offsets: None,
            data_chunk_rows: None,
        };
        Source {
            path: scan.rel.clone(),
            format: "DASDAE".into(),
            version: "1".into(),
            mtime_ns: Some(scan.mtime_ns),
            size_bytes: Some(scan.size_bytes),
            path_attrs: None,
            patches: vec![patch],
        }
    }

    /// A host keeping the size of each scan it is asked for, refusing the
    /// scans after the first `fails_after`, and reading a patch from each
    /// unit from scan `reads_from` on; `given` are the batches it scans in,
    /// `found` what it was told when the update's own batches were scanned.
    struct Counting {
        sizes: Vec<usize>,
        fails_after: usize,
        reads_from: usize,
        given: Option<Vec<usize>>,
        found: Option<bool>,
        /// The failing scan met a patch first.
        met: bool,
        /// The scan's end refuses the update.
        refuses: bool,
    }

    impl Counting {
        fn new(fails_after: usize) -> Counting {
            Counting {
                sizes: vec![],
                fails_after,
                reads_from: 0,
                given: None,
                found: None,
                met: false,
                refuses: false,
            }
        }
    }

    impl Host for Counting {
        fn units(&mut self, dirs: &[PathBuf]) -> Result<Vec<Unit>> {
            Ok(dirs.iter().map(|_| Unit::No).collect())
        }
        fn key_problem(&mut self, _: &str) -> Result<Option<String>> {
            Ok(None)
        }
        fn units_compatible(&mut self, _: &str, _: &str) -> Result<bool> {
            Ok(true)
        }
        fn scan(&mut self, _: &Path, units: &[Scan]) -> Result<Vec<Source>> {
            if self.sizes.len() >= self.fails_after {
                return Err(Error::text(Kind::Value, "stopped"));
            }
            self.sizes.push(units.len());
            match self.sizes.len() > self.reads_from {
                true => Ok(units.iter().map(patched).collect()),
                false => Ok(vec![]),
            }
        }
        fn met_a_patch(&mut self) -> bool {
            self.met
        }
        fn batches(&mut self, _: &[Scan]) -> Result<Option<Vec<usize>>> {
            Ok(self.given.clone())
        }
        fn scanned_all(&mut self, found: bool) -> Result<()> {
            self.found = Some(found);
            match self.refuses {
                true => Err(Error::text(Kind::Value, "refused")),
                false => Ok(()),
            }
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

    /// A directory of `files` files, and an index of it.
    fn indexed(files: usize) -> (crate::tempdir::Dir, Directory) {
        let dir = crate::tempdir::Dir::new("update");
        for k in 0..files {
            std::fs::write(dir.path().join(format!("f{k}.x")), b"x").unwrap();
        }
        let fresh = Fresh {
            snap: "null",
            max_shift: 0.0,
        };
        let index = dir.path().join(".index.sqlite3");
        let base = Directory::open(dir.path(), &index, false, &fresh).unwrap();
        (dir, base)
    }

    /// Each source's path and ordinal, in order.
    fn ordered(base: &Directory) -> Vec<(String, Option<i64>)> {
        base.read(|c| {
            let sql = "SELECT source_path, ordinal FROM sources ORDER BY ordinal, source_path";
            let mut stmt = c.prepare(sql)?;
            let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
            Ok(rows.collect::<rusqlite::Result<_>>()?)
        })
        .unwrap()
    }

    #[test]
    fn scans_and_writes_a_batch_at_a_time() {
        for (files, scans) in [(4, vec![2, 2]), (5, vec![2, 2, 1])] {
            let (_dir, base) = indexed(files);
            let mut host = Counting::new(usize::MAX);
            update_in(&base, &Update::default(), &mut host, 2).unwrap();
            assert_eq!(host.sizes, scans);
            let want: Vec<(String, Option<i64>)> = (0..files)
                .map(|k| (format!("f{k}.x"), Some(k as i64)))
                .collect();
            assert_eq!(ordered(&base), want);
        }
    }

    #[test]
    fn an_established_index_stopped_between_batches_keeps_its_order() {
        let (dir, base) = indexed(2);
        update_in(&base, &Update::default(), &mut Counting::new(1), 2).unwrap();
        for k in 2..6 {
            std::fs::write(dir.path().join(format!("f{k}.x")), b"x").unwrap();
        }
        let stopped = update_in(&base, &Update::default(), &mut Counting::new(1), 2);
        assert!(stopped.is_err());
        let rows = ordered(&base);
        assert_eq!(rows.len(), 4, "the first batch was written");
        let ordinals: Vec<Option<i64>> = rows.iter().map(|r| r.1).collect();
        assert_eq!(ordinals, [Some(0), Some(1), Some(2), Some(3)]);
    }

    #[test]
    fn batches_wait_for_the_first_patch() {
        // stopped at its third batch, after a second giving the first patch
        let (_dir, base) = indexed(6);
        let mut host = Counting::new(2);
        host.reads_from = 1;
        assert!(update_in(&base, &Update::default(), &mut host, 2).is_err());
        assert_eq!(paths(&base).len(), 4);
        // stopped before any batch gave one
        let (_dir, base) = indexed(6);
        let mut host = Counting::new(2);
        host.reads_from = 2;
        assert!(update_in(&base, &Update::default(), &mut host, 2).is_err());
        assert!(paths(&base).is_empty());
        assert_eq!(host.found, None);
        // run out without a patch: written after the host is told
        let (_dir, base) = indexed(3);
        let mut host = Counting::new(usize::MAX);
        host.reads_from = usize::MAX;
        update_in(&base, &Update::default(), &mut host, 2).unwrap();
        assert_eq!((paths(&base).len(), host.found), (3, Some(false)));
    }

    #[test]
    fn a_patch_met_before_a_failure_writes_the_batches_waiting() {
        // the second batch gives the first patch, then fails
        for (met, written) in [(true, 2), (false, 0)] {
            let (_dir, base) = indexed(6);
            let mut host = Counting::new(1);
            (host.reads_from, host.met) = (1, met);
            assert!(update_in(&base, &Update::default(), &mut host, 2).is_err());
            assert_eq!(paths(&base).len(), written, "{met}");
        }
    }

    #[test]
    fn the_last_batch_waits_for_the_scans_end() {
        // the update's own batches, then a host's, written as scanned
        for (given, written) in [(None, 4), (Some(vec![2, 2, 1]), 5)] {
            let (_dir, base) = indexed(5);
            let mut host = Counting::new(usize::MAX);
            (host.given, host.refuses) = (given, true);
            assert!(update_in(&base, &Update::default(), &mut host, 2).is_err());
            assert_eq!(paths(&base).len(), written);
        }
    }

    #[test]
    fn a_patch_met_in_the_last_batch_writes_those_waiting() {
        // the first two batches give no patch, the last gives one
        let (_dir, base) = indexed(5);
        let mut host = Counting::new(usize::MAX);
        (host.reads_from, host.refuses) = (2, true);
        assert!(update_in(&base, &Update::default(), &mut host, 2).is_err());
        assert_eq!(paths(&base).len(), 4);
    }

    #[test]
    fn a_resumed_first_update_has_found_a_patch() {
        let (dir, base) = indexed(2);
        update_in(&base, &Update::default(), &mut Counting::new(usize::MAX), 2).unwrap();
        // as a first update stopped after its first batch leaves it
        base.write(|c| {
            c.execute("UPDATE meta_data SET last_indexed_ns = 0", [])?;
            Ok(())
        })
        .unwrap();
        base.set_standing(Standing::default());
        for k in 2..4 {
            std::fs::write(dir.path().join(format!("f{k}.x")), b"x").unwrap();
        }
        let mut host = Counting::new(usize::MAX);
        host.reads_from = usize::MAX;
        update_in(&base, &Update::default(), &mut host, 2).unwrap();
        assert_eq!(host.found, Some(true));
    }

    #[test]
    fn a_hosts_batches_are_written_as_scanned() {
        let (_dir, base) = indexed(5);
        let mut host = Counting::new(2);
        host.reads_from = usize::MAX;
        host.given = Some(vec![3, 1, 1]);
        assert!(update_in(&base, &Update::default(), &mut host, 2).is_err());
        assert_eq!((host.sizes, host.found), (vec![3, 1], None));
        assert_eq!(paths(&base).len(), 4);
    }

    /// A host whose first scan waits while another connection's update of
    /// the same index runs whole, and which is stopped at its second.
    struct Meanwhile<'a>(Option<&'a Directory>, usize, &'a dyn Fn());

    impl<'a> Meanwhile<'a> {
        fn grown(other: &'a Directory, grow: &'a dyn Fn()) -> Meanwhile<'a> {
            Meanwhile(Some(other), 0, grow)
        }
    }

    impl Host for Meanwhile<'_> {
        fn units(&mut self, dirs: &[PathBuf]) -> Result<Vec<Unit>> {
            Ok(dirs.iter().map(|_| Unit::No).collect())
        }
        fn key_problem(&mut self, _: &str) -> Result<Option<String>> {
            Ok(None)
        }
        fn units_compatible(&mut self, _: &str, _: &str) -> Result<bool> {
            Ok(true)
        }
        fn scan(&mut self, _: &Path, _: &[Scan]) -> Result<Vec<Source>> {
            if let Some(other) = self.0.take() {
                (self.2)();
                let mut host = Counting::new(usize::MAX);
                update_in(other, &Update::default(), &mut host, 2)?;
            }
            self.1 += 1;
            match self.1 {
                1 => Ok(vec![]),
                _ => Err(Error::text(Kind::Value, "stopped")),
            }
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

    /// A file grows while its update scans it, and another update lists it
    /// as it is then: the first, which saw less, leaves that.
    #[test]
    fn a_file_another_update_listed_later_stays_so() {
        let (dir, base) = indexed(2);
        update_in(&base, &Update::default(), &mut Counting::new(usize::MAX), 2).unwrap();
        let fresh = Fresh {
            snap: "null",
            max_shift: 0.0,
        };
        let index = dir.path().join(".index.sqlite3");
        let other = Directory::open(dir.path(), &index, false, &fresh).unwrap();
        let file = dir.path().join("f0.x");
        let write = |raw: &[u8], second: u64| {
            std::fs::write(&file, raw).unwrap();
            let at = std::time::UNIX_EPOCH + std::time::Duration::from_secs(second);
            let handle = std::fs::File::options().write(true).open(&file).unwrap();
            handle.set_modified(at).unwrap();
        };
        let sizes = || -> Vec<i64> {
            let rows = base.read(sync::stored).unwrap();
            rows.iter().map(|row| row.stats.unwrap().1).collect()
        };
        write(b"xx", 4_000_000_000);
        let grow = || write(b"xxx", 4_000_000_001);
        update_in(
            &base,
            &Update::default(),
            &mut Meanwhile::grown(&other, &grow),
            2,
        )
        .unwrap();
        assert_eq!(sizes(), [3, 1]);
        // nor by the time alone, which two writes may share
        write(b"xxxx", 4_000_000_002);
        let grow = || write(b"xxxxx", 4_000_000_002);
        let mut host = Meanwhile::grown(&other, &grow);
        update_in(&base, &Update::default(), &mut host, 2).unwrap();
        assert_eq!(sizes(), [5, 1]);
        // an older file put in its place is listed, no other update at work
        write(b"xx", 3_000_000_000);
        update_in(&base, &Update::default(), &mut Counting::new(usize::MAX), 2).unwrap();
        assert_eq!(sizes(), [2, 1]);
    }

    #[test]
    fn a_first_update_another_finished_meanwhile_keeps_its_order() {
        let (dir, base) = indexed(5);
        let fresh = Fresh {
            snap: "null",
            max_shift: 0.0,
        };
        let index = dir.path().join(".index.sqlite3");
        let other = Directory::open(dir.path(), &index, false, &fresh).unwrap();
        let stopped = update_in(
            &base,
            &Update::default(),
            &mut Meanwhile::grown(&other, &|| ()),
            2,
        );
        assert!(stopped.is_err());
        // marked done by the other, so no later update walks it whole again
        let ordinals: Vec<Option<i64>> = ordered(&base).iter().map(|r| r.1).collect();
        assert_eq!(ordinals, [Some(0), Some(1), Some(2), Some(3), Some(4)]);
    }

    /// A host for two updates of one index run side by side: `first`
    /// stops in its first scan until told to go on, and fails its second;
    /// the other tells it to go on once it wrote its last batch (the second
    /// detached step after its third scan), and waits for it.
    struct Paired {
        first: bool,
        scans: usize,
        since_last: usize,
        tell: std::sync::mpsc::Sender<()>,
        hear: std::sync::mpsc::Receiver<()>,
    }

    impl Host for Paired {
        fn units(&mut self, dirs: &[PathBuf]) -> Result<Vec<Unit>> {
            Ok(dirs.iter().map(|_| Unit::No).collect())
        }
        fn key_problem(&mut self, _: &str) -> Result<Option<String>> {
            Ok(None)
        }
        fn units_compatible(&mut self, _: &str, _: &str) -> Result<bool> {
            Ok(true)
        }
        fn scan(&mut self, _: &Path, _: &[Scan]) -> Result<Vec<Source>> {
            self.scans += 1;
            match (self.first, self.scans) {
                (true, 1) => {
                    self.tell.send(()).unwrap();
                    self.hear.recv().unwrap();
                    Ok(vec![])
                }
                (true, _) => Err(Error::text(Kind::Value, "stopped")),
                (false, _) => Ok(vec![]),
            }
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
        fn detached(&mut self, work: &mut (dyn FnMut() -> Result<()> + Send)) -> Result<()> {
            work()?;
            if !self.first && self.scans == 3 {
                self.since_last += 1;
                if self.since_last == 2 {
                    self.tell.send(()).unwrap();
                    self.hear.recv().unwrap();
                }
            }
            Ok(())
        }
    }

    #[test]
    fn a_batch_written_before_another_update_marks_it_done_is_ordered() {
        let (dir, base) = indexed(5);
        let fresh = Fresh {
            snap: "null",
            max_shift: 0.0,
        };
        let index = dir.path().join(".index.sqlite3");
        let other = Directory::open(dir.path(), &index, false, &fresh).unwrap();
        let (to_first, first_hears) = std::sync::mpsc::channel();
        let (to_main, main_hears) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let to_main_done = to_main.clone();
            scope.spawn(move || {
                let mut host = Paired {
                    first: true,
                    scans: 0,
                    since_last: 0,
                    tell: to_main,
                    hear: first_hears,
                };
                // walked before the other wrote, so it rewrites the first batch
                assert!(update_in(&other, &Update::default(), &mut host, 2).is_err());
                to_main_done.send(()).unwrap();
            });
            main_hears.recv().unwrap();
            let (to_self, self_hears) = std::sync::mpsc::channel();
            let mut host = Paired {
                first: false,
                scans: 0,
                since_last: 0,
                tell: to_first,
                hear: self_hears,
            };
            // the first update's stop is heard on main's channel and passed on
            let relay = scope.spawn(move || {
                main_hears.recv().unwrap();
                to_self.send(()).unwrap();
            });
            update_in(&base, &Update::default(), &mut host, 2).unwrap();
            relay.join().unwrap();
        });
        let ordinals: Vec<Option<i64>> = ordered(&base).iter().map(|r| r.1).collect();
        assert_eq!(ordinals, [Some(0), Some(1), Some(2), Some(3), Some(4)]);
    }

    /// A host reading nothing, counting the work it runs detached.
    struct Detaching(usize);

    impl Host for Detaching {
        fn units(&mut self, dirs: &[PathBuf]) -> Result<Vec<Unit>> {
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
        fn detached(&mut self, work: &mut (dyn FnMut() -> Result<()> + Send)) -> Result<()> {
            self.0 += 1;
            work()
        }
    }

    #[test]
    fn an_update_detaches_by_step_not_by_statement() {
        let (_dir, base) = indexed(5);
        let mut host = Detaching(0);
        update_in(&base, &Update::default(), &mut host, 2).unwrap();
        // its decode, its stored sources, the one level walked, a read and a
        // write for each of three batches, and the mark
        assert_eq!(host.0, 1 + 1 + 1 + 3 * 2 + 1);
    }

    #[test]
    fn scopes_are_checked() {
        let root = Path::new("/data/spool");
        let stored = vec![Stored {
            path: "unit.x".into(),
            stats: None,
            unread: false,
        }];
        let given = |p: &str| (p.to_string(), p.to_string());
        let paths = [given("a/b"), given("/data/spool/c/../d"), given(".")];
        assert_eq!(scopes(root, &paths, &stored).unwrap(), ["a/b", "d", "."]);
        let refused = |p: &str| match scopes(root, &[given(p)], &stored) {
            Err(e) if e.kind == Kind::Value => e.message(),
            other => panic!("{other:?}"),
        };
        assert_eq!(
            refused("../x"),
            "../x is not inside the spool directory /data/spool"
        );
        assert_eq!(
            refused("a/.h/x"),
            "a/.h/x is hidden, and the index skips hidden paths"
        );
        assert_eq!(
            refused("unit.x/m"),
            "unit.x/m is inside the indexed source unit.x; name that"
        );
        // a root that is itself a source holds every scope but itself
        let unit = [Stored {
            path: ".".into(),
            stats: None,
            unread: false,
        }];
        assert_eq!(scopes(root, &[given(".")], &unit).unwrap(), ["."]);
        let Err(e) = scopes(root, &[given("x")], &unit) else {
            panic!("a scope inside the root's source");
        };
        assert_eq!(e.message(), "x is inside the indexed source .; name that");
    }

    /// A host scanning `f0.x` as a patch of resolution 2 metres and any
    /// other file as one of 3 seconds, whose first units check lets
    /// another writer give the column metres meanwhile; with `refuse`, it
    /// fails each acquisition key check.
    struct Racing {
        index: PathBuf,
        raced: bool,
        refuse: bool,
    }

    impl Host for Racing {
        fn units(&mut self, dirs: &[PathBuf]) -> Result<Vec<Unit>> {
            Ok(dirs.iter().map(|_| Unit::No).collect())
        }
        fn key_problem(&mut self, _: &str) -> Result<Option<String>> {
            match self.refuse {
                true => Err(Error::text(Kind::Value, "no keys")),
                false => Ok(None),
            }
        }
        fn units_compatible(&mut self, to: &str, from: &str) -> Result<bool> {
            if !std::mem::replace(&mut self.raced, true) {
                Connection::open(&self.index)?.execute_batch(
                    "ALTER TABLE attrs ADD COLUMN resolution__num REAL; \
                     INSERT INTO attr_meta VALUES ('resolution', 'num', 'resolution__num', 'm')",
                )?;
            }
            Ok(to == from)
        }
        fn scan(&mut self, _: &Path, units: &[Scan]) -> Result<Vec<Source>> {
            use crate::index::records::{Attr, Patch, Value};
            let one = |scan: &Scan| {
                let (value, units) = match scan.rel.as_str() {
                    "f0.x" => (2.0, "m"),
                    _ => (3.0, "s"),
                };
                let attr = Attr {
                    name: "resolution".into(),
                    kind: crate::relation::Kind::Num,
                    value: Value::Num(value),
                    units: Some(units.into()),
                };
                let patch = Patch {
                    key: String::new(),
                    dims: "time".into(),
                    dtype: "float64".into(),
                    data_size: Some(1),
                    attrs: vec![attr],
                    coords: vec![],
                    attrs_complete: false,
                    attr_dtypes: None,
                    attr_defaults: None,
                    data_offsets: None,
                    data_chunk_rows: None,
                };
                Source {
                    path: scan.rel.clone(),
                    format: "DASDAE".into(),
                    version: "1".into(),
                    mtime_ns: Some(scan.mtime_ns),
                    size_bytes: Some(scan.size_bytes),
                    path_attrs: None,
                    patches: vec![patch],
                }
            };
            Ok(units.iter().map(one).collect())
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
    fn units_another_writer_gave_meanwhile_are_planned_again() {
        let (dir, base) = indexed(2);
        let index = dir.path().join(".index.sqlite3");
        let mut host = Racing {
            index,
            raced: false,
            refuse: false,
        };
        update(&base, &Update::default(), &mut host).unwrap();
        assert!(host.raced);
        let held: Vec<(String, Option<f64>)> = base
            .read(|c| {
                let sql = "SELECT s.source_path, a.resolution__num FROM sources s \
                           JOIN patches p USING (source_row) JOIN attrs a USING (patch_row) \
                           ORDER BY s.source_path";
                let mut stmt = c.prepare(sql)?;
                let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
                Ok(rows.collect::<rusqlite::Result<_>>()?)
            })
            .unwrap();
        // the seconds stay out of the column the other writer made metres
        assert_eq!(held, [("f0.x".into(), Some(2.0)), ("f1.x".into(), None)]);
    }

    /// A host reading nothing, keeping the warnings it is given.
    #[derive(Default)]
    struct Noting(Vec<(Category, String)>);

    impl Host for Noting {
        fn units(&mut self, dirs: &[PathBuf]) -> Result<Vec<Unit>> {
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
        fn warn(&mut self, category: Category, message: &str) -> Result<()> {
            self.0.push((category, message.to_string()));
            Ok(())
        }
        fn report(&mut self, _: &Problem, _: &Path) -> Result<()> {
            Ok(())
        }
        fn interrupted(&mut self) -> Result<()> {
            Ok(())
        }
    }

    fn paths(base: &Directory) -> Vec<String> {
        ordered(base).into_iter().map(|r| r.0).collect()
    }

    #[test]
    fn a_decode_change_rescans_what_was_scanned() {
        let same = ("null", 0.0);
        let shifted = ("null", 1.0);
        let snapped = ("[\"time\"]", 0.0);
        // the mark, whether a source is held, and the decode opened with;
        // warned, the standing and the mark after: rows an interrupted first
        // update wrote are rescanned too
        let cases = [
            (5, true, same, false, (true, false), 5),
            (0, true, same, false, (false, false), 0),
            (-1, true, same, false, (false, true), -1),
            (5, true, shifted, true, (false, true), -1),
            (5, true, snapped, true, (false, true), -1),
            (0, true, shifted, true, (false, true), -1),
            (-1, true, snapped, true, (false, true), -1),
            (0, false, shifted, false, (false, false), 0),
            (-1, false, snapped, false, (false, true), -1),
        ];
        for (mark, held, (snap, max_shift), warned, (initial_done, reset), after) in cases {
            let (dir, base) = indexed(0);
            let source =
                "INSERT INTO sources (source_row, base_uri, source_path) VALUES (1, '', 'a');";
            base.write(|c| {
                Ok(c.execute_batch(&format!(
                    "{} UPDATE meta_data SET last_indexed_ns = {mark}",
                    if held { source } else { "" }
                ))?)
            })
            .unwrap();
            let fresh = Fresh { snap, max_shift };
            let index = dir.path().join(".index.sqlite3");
            let other = Directory::open(dir.path(), &index, false, &fresh).unwrap();
            let mut host = Noting::default();
            check_decode(&other, &mut host).unwrap();
            let case = format!("{mark} {held} {snap} {max_shift}");
            let want = Standing {
                initial_done,
                reset,
            };
            assert_eq!(other.standing(), want, "{case}");
            let stored = other.metadata().unwrap();
            assert_eq!(stored.last_indexed_ns, after, "{case}");
            assert_eq!(
                (stored.snap.as_deref(), stored.max_shift),
                (Some(snap), Some(max_shift)),
                "{case}"
            );
            assert_eq!(paths(&other).len(), usize::from(held && !warned), "{case}");
            let message = format!(
                "The index of {} was scanned with snap=null and max_shift=0.0; rescanning \
                 its files with snap={snap} and max_shift={}.",
                dir.path().display(),
                py_float(max_shift)
            );
            let want = if warned {
                vec![(Category::User, message)]
            } else {
                vec![]
            };
            assert_eq!(host.0, want, "{case}");
        }
    }

    /// A host of either kind that lets another update, under a `max_shift`
    /// of its own, write a batch and stop once this one has looked at the
    /// index and found it empty.
    struct Joined {
        noting: Noting,
        keeps: bool,
        index: PathBuf,
        max_shift: f64,
        looks: usize,
    }

    impl Host for Joined {
        fn keeps_decode(&self) -> bool {
            self.keeps
        }
        fn units(&mut self, dirs: &[PathBuf]) -> Result<Vec<Unit>> {
            self.noting.units(dirs)
        }
        fn key_problem(&mut self, key: &str) -> Result<Option<String>> {
            self.noting.key_problem(key)
        }
        fn units_compatible(&mut self, to: &str, from: &str) -> Result<bool> {
            self.noting.units_compatible(to, from)
        }
        fn scan(&mut self, root: &Path, units: &[Scan]) -> Result<Vec<Source>> {
            self.noting.scan(root, units)
        }
        fn warn(&mut self, category: Category, message: &str) -> Result<()> {
            self.noting.warn(category, message)
        }
        fn report(&mut self, problem: &Problem, path: &Path) -> Result<()> {
            self.noting.report(problem, path)
        }
        fn interrupted(&mut self) -> Result<()> {
            Ok(())
        }
        fn detached(&mut self, work: &mut (dyn FnMut() -> Result<()> + Send)) -> Result<()> {
            work()?;
            self.looks += 1;
            // the metadata, then whether it holds a source
            if self.looks == 2 {
                Connection::open(&self.index)?.execute_batch(&format!(
                    "INSERT INTO sources (source_row, base_uri, source_path) \
                     VALUES (1, '', 'a'); UPDATE meta_data SET max_shift = {}",
                    self.max_shift
                ))?;
            }
            Ok(())
        }
    }

    /// Rows another update writes as this one starts an empty index under
    /// its own decode are told apart by theirs: the same is kept, another
    /// is scanned again, never left under a decode they were not read by.
    #[test]
    fn rows_that_come_as_an_index_is_started_keep_to_their_decode() {
        for (keeps, theirs, kept) in [
            (true, 0.3, false),
            (false, 0.3, false),
            (true, 0.2, true),
            (false, 0.2, true),
        ] {
            let (_dir, base) = indexed(0);
            let fresh = Fresh {
                snap: "null",
                max_shift: 0.2,
            };
            let other = Directory::open(&base.root, &base.path(), false, &fresh).unwrap();
            let mut host = Joined {
                noting: Noting::default(),
                keeps,
                index: base.path(),
                max_shift: theirs,
                looks: 0,
            };
            check_decode(&other, &mut host).unwrap();
            let case = format!("keeps {keeps}, theirs {theirs}");
            assert!(host.looks > 2, "{case}");
            assert_eq!(other.metadata().unwrap().max_shift, Some(0.2), "{case}");
            assert_eq!(paths(&other).len(), usize::from(kept), "{case}");
            assert_eq!(host.noting.0.len(), usize::from(!kept), "{case}");
        }
    }

    #[test]
    fn only_a_new_empty_index_is_built_a_scope_at_a_time() {
        let scoped = |rel: &str| Update {
            paths: Some(vec![(rel.to_string(), rel.to_string())]),
            ..Update::default()
        };
        let (_dir, base) = indexed(2);
        let mut host = Noting::default();
        update(&base, &scoped("f0.x"), &mut host).unwrap();
        assert!(host.0.is_empty());
        assert_eq!(paths(&base), ["f0.x"]);
        // partly built, or cleared: walked whole, with a warning
        for edit in [
            "INSERT INTO sources (source_row, base_uri, source_path) VALUES (1, '', 'f1.x')",
            "UPDATE meta_data SET last_indexed_ns = -1",
        ] {
            let (dir, base) = indexed(2);
            base.write(|c| Ok(c.execute_batch(edit)?)).unwrap();
            let mut host = Noting::default();
            update(&base, &scoped("f0.x"), &mut host).unwrap();
            let message = format!(
                "The index of {} was rebuilt or never finished its first update; ignoring \
                 paths and walking the whole directory.",
                dir.path().display()
            );
            assert_eq!(host.0, [(Category::User, message)], "{edit}");
            assert_eq!(paths(&base), ["f0.x", "f1.x"], "{edit}");
        }
        // finished: the scope alone, quietly
        let (dir, base) = indexed(2);
        update(&base, &Update::default(), &mut Noting::default()).unwrap();
        for k in 2..4 {
            std::fs::write(dir.path().join(format!("f{k}.x")), b"x").unwrap();
        }
        let mut host = Noting::default();
        update(&base, &scoped("f2.x"), &mut host).unwrap();
        assert!(host.0.is_empty());
        assert_eq!(paths(&base), ["f0.x", "f1.x", "f2.x"]);
    }

    #[test]
    fn a_source_gone_from_the_directory_leaves_the_index() {
        let (dir, base) = indexed(2);
        update(&base, &Update::default(), &mut Noting::default()).unwrap();
        std::fs::remove_file(dir.path().join("f1.x")).unwrap();
        update(&base, &Update::default(), &mut Noting::default()).unwrap();
        assert_eq!(paths(&base), ["f0.x"]);
    }

    #[test]
    fn an_update_stamps_the_time_it_ran() {
        let clock = || {
            let since = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
            since.unwrap().as_nanos() as i64
        };
        let (_dir, base) = indexed(1);
        let before = clock();
        update(&base, &Update::default(), &mut Noting::default()).unwrap();
        let after = clock();
        let sql = "SELECT last_indexed_ns FROM meta_data";
        let marked: i64 = base
            .read(|c| Ok(c.query_row(sql, [], |r| r.get(0))?))
            .unwrap();
        assert!((before..=after).contains(&marked), "{marked}");
    }

    #[test]
    fn a_move_whose_key_check_fails_fails_the_update() {
        let (dir, base) = indexed(1);
        let mut host = Racing {
            index: dir.path().join(".index.sqlite3"),
            raced: true,
            refuse: false,
        };
        update(&base, &Update::default(), &mut host).unwrap();
        let keyed = dir.path().join("acquisition_key=k");
        std::fs::create_dir(&keyed).unwrap();
        std::fs::rename(dir.path().join("f0.x"), keyed.join("f0.x")).unwrap();
        host.refuse = true;
        let e = update(&base, &Update::default(), &mut host).unwrap_err();
        assert_eq!((e.kind, e.message().as_str()), (Kind::Value, "no keys"));
        assert_eq!(ordered(&base), [("f0.x".into(), Some(0))], "nothing moved");
    }

    /// A host reading each file as one patch, which keeps its decode or
    /// starts an index of another again. It keeps the paths it scans.
    #[derive(Default)]
    struct Reader {
        keeps: bool,
        scanned: Vec<String>,
    }

    impl Host for Reader {
        fn keeps_decode(&self) -> bool {
            self.keeps
        }
        fn units(&mut self, dirs: &[PathBuf]) -> Result<Vec<Unit>> {
            Ok(dirs.iter().map(|_| Unit::No).collect())
        }
        fn key_problem(&mut self, _: &str) -> Result<Option<String>> {
            Ok(None)
        }
        fn units_compatible(&mut self, _: &str, _: &str) -> Result<bool> {
            Ok(true)
        }
        fn scan(&mut self, _: &Path, units: &[Scan]) -> Result<Vec<Source>> {
            self.scanned.extend(units.iter().map(|u| u.rel.clone()));
            Ok(units.iter().map(patched).collect())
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
    fn a_first_look_builds_only_an_index_no_update_finished() {
        let (dir, base) = indexed(0);
        std::fs::write(dir.path().join("a.x"), b"x").unwrap();
        let mut full = Reader::default();
        check_decode(&base, &mut full).unwrap();
        assert!(!base.standing().initial_done);
        assert!(ensure_updated(&base, &mut full).unwrap());
        assert_eq!(full.scanned, ["a.x"]);
        assert!(base.standing().initial_done);
        assert!(!ensure_updated(&base, &mut full).unwrap());
    }

    /// A step of an update another's finishes before.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Before {
        /// Clearing rows an unfinished update left under another decode.
        Clearing,
        /// Deleting the sources the walk did not find.
        Deleting,
        /// Writing the records of its scan.
        Writing,
        /// Marking a first update done.
        Marking,
    }

    /// A host that keeps its decode and lets another's update of the same
    /// index, under a `max_shift` of its own, finish before a step of its own,
    /// through another base, as another process's would.
    struct Overtaken {
        reader: Reader,
        root: PathBuf,
        index: PathBuf,
        before: Before,
        max_shift: f64,
    }

    impl Overtaken {
        fn new(base: &Directory, before: Before, max_shift: f64) -> Overtaken {
            Overtaken {
                reader: Reader::default(),
                root: base.root.clone(),
                index: base.path(),
                before,
                max_shift,
            }
        }

        fn reached(&self, step: Before) -> Result<()> {
            if step != self.before {
                return Ok(());
            }
            // a file its walk missed is there again
            std::fs::write(self.root.join("done.x"), b"x").unwrap();
            let fresh = Fresh {
                snap: "null",
                max_shift: self.max_shift,
            };
            let other = Directory::open(&self.root, &self.index, false, &fresh)?;
            update(&other, &Update::default(), &mut Reader::default())
        }
    }

    impl Host for Overtaken {
        fn index_map_dir(&mut self) -> Result<Option<PathBuf>> {
            self.reached(Before::Deleting).map(|_| None)
        }
        fn keeps_decode(&self) -> bool {
            true
        }
        fn wrote_all(&mut self) -> Result<()> {
            self.reached(Before::Marking)
        }
        fn units(&mut self, dirs: &[PathBuf]) -> Result<Vec<Unit>> {
            self.reader.units(dirs)
        }
        fn key_problem(&mut self, value: &str) -> Result<Option<String>> {
            self.reader.key_problem(value)
        }
        fn units_compatible(&mut self, to: &str, from: &str) -> Result<bool> {
            self.reader.units_compatible(to, from)
        }
        fn scan(&mut self, root: &Path, units: &[Scan]) -> Result<Vec<Source>> {
            self.reached(Before::Writing)?;
            self.reader.scan(root, units)
        }
        fn warn(&mut self, _: Category, _: &str) -> Result<()> {
            self.reached(Before::Clearing)
        }
        fn report(&mut self, _: &Problem, _: &Path) -> Result<()> {
            Ok(())
        }
        fn interrupted(&mut self) -> Result<()> {
            Ok(())
        }
    }

    /// An update run on a thread of its own, so one that hangs fails.
    fn finished(base: Directory, mut host: Overtaken) -> (Directory, Result<()>) {
        let (done, outcome) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let out = update(&base, &Update::default(), &mut host);
            let _ = done.send((base, out));
        });
        (outcome.recv_timeout(std::time::Duration::from_secs(60)))
            .expect("the update ends, as one waiting for itself does not")
    }

    /// The rows an unfinished update left are cleared once, by the first to
    /// read them under another decode: not again by one that saw them too,
    /// over what the first wrote since.
    #[test]
    fn rows_written_since_under_the_same_decode_are_not_cleared() {
        struct Behind(Reader, Directory);
        impl Host for Behind {
            fn keeps_decode(&self) -> bool {
                true
            }
            fn units(&mut self, dirs: &[PathBuf]) -> Result<Vec<Unit>> {
                self.0.units(dirs)
            }
            fn key_problem(&mut self, value: &str) -> Result<Option<String>> {
                self.0.key_problem(value)
            }
            fn units_compatible(&mut self, to: &str, from: &str) -> Result<bool> {
                self.0.units_compatible(to, from)
            }
            fn scan(&mut self, root: &Path, units: &[Scan]) -> Result<Vec<Source>> {
                self.0.scan(root, units)
            }
            // said before the rows are cleared: another clears them here,
            // and writes its first batch
            fn warn(&mut self, _: Category, _: &str) -> Result<()> {
                self.1.write(|c| {
                    write::clear(c)?;
                    write::set_decode(c, "null", 0.0, "dasrust")?;
                    let batch = "INSERT INTO sources (source_row, base_uri, source_path) \
                                 VALUES (7, '', 'b')";
                    Ok(c.execute_batch(batch)?)
                })
            }
            fn report(&mut self, _: &Problem, _: &Path) -> Result<()> {
                Ok(())
            }
            fn interrupted(&mut self) -> Result<()> {
                Ok(())
            }
        }
        let (_dir, base) = indexed(0);
        let left = "INSERT INTO sources (source_row, base_uri, source_path) \
                    VALUES (1, '', 'a'); UPDATE meta_data SET max_shift = 0.1";
        base.write(|c| Ok(c.execute_batch(left)?)).unwrap();
        let fresh = Fresh {
            snap: "null",
            max_shift: 0.0,
        };
        let other = Directory::open(&base.root, &base.path(), false, &fresh).unwrap();
        check_decode(&base, &mut Behind(Reader::default(), other)).unwrap();
        let held = "SELECT group_concat(source_path) FROM sources";
        let held: String = (base.read(|c| Ok(c.query_row(held, [], |r| r.get(0))?))).unwrap();
        assert_eq!(held, "b");
    }

    /// The update of a host that keeps its decode writes nothing over the
    /// rows of one that scanned the index again under another since it
    /// began, whatever it was about to write: each is refused, and leaves
    /// them as they are.
    #[test]
    fn an_update_overtaken_under_another_decode_writes_nothing() {
        use Before::*;
        for before in [Clearing, Deleting, Writing, Marking] {
            let (dir, base) = indexed(0);
            let file = dir.path().join("done.x");
            std::fs::write(&file, b"x").unwrap();
            match before {
                // the rows an unfinished update left, under another decode
                Clearing => {
                    let left = "INSERT INTO sources (source_row, base_uri, source_path) \
                                VALUES (1, '', 'a'); UPDATE meta_data SET max_shift = 0.1";
                    base.write(|c| Ok(c.execute_batch(left)?)).unwrap();
                }
                Deleting => {
                    update(&base, &Update::default(), &mut Reader::default()).unwrap();
                    std::fs::remove_file(&file).unwrap();
                }
                Writing | Marking => {}
            }
            let host = Overtaken::new(&base, before, 0.3);
            let index = base.path();
            let (base, out) = finished(base, host);
            let Err(e) = out else {
                panic!("an update overtaken before {before:?} went through");
            };
            assert_eq!(e.kind, Kind::InvalidIndex, "{before:?}");
            let message = format!(
                "The index {} was scanned again with snap=null and max_shift=0.3 since it \
                 was opened to be read with snap=null and max_shift=0.0; open it again.",
                index.display()
            );
            assert_eq!(e.message(), message, "{before:?}");
            assert_eq!(paths(&base), ["done.x"], "{before:?}");
            let meta = base.metadata().unwrap();
            assert_eq!(meta.max_shift, Some(0.3), "{before:?}");
            assert!(meta.last_indexed_ns > 0, "{before:?}");
        }
    }
}
