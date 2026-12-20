//! An update's diff of a walk against the stored sources.
//!
//! A source is changed when its stats differ from the stored ones (or it
//! gave no patches and the update retries those, or a native-only scan left
//! it provisional and the update's host reads fully, or no reader of it is
//! recorded, as in an index of version 3), stale when the walk no
//! longer finds it, and moved when a stale source and a new one share
//! `(mtime_ns, size)`, each unique on its side, and the new path keeps
//! every hive key of the old one. A scoped update compares only the stored
//! sources inside its scopes, and drops a source outside them which is
//! gone from disk and whose stats a new file in scope has: a move in.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use rusqlite::Connection;

use crate::error::Result;
use crate::index::hive::Rules;
use crate::index::host::Host;
use crate::index::walk::{Entry, Listing};

/// The one format whose kernel gives patches keys of its own
/// (`kernels::own_keys`), by which dascore's reader finds none of them.
const OWN_KEYS: &str = "source_format = 'MSEED'";

/// A stored source, as the diff reads it.
#[derive(Clone, Debug)]
pub struct Stored {
    pub path: String,
    pub stats: Option<(i64, i64)>,
    /// Scanned without giving a patch.
    pub unread: bool,
    /// Left by a native-only scan for a full one.
    pub provisional: bool,
    /// Of no recorded reader: made before an index recorded which reader
    /// made a source's rows, by version 3.
    pub unknown: bool,
    /// Of a format whose kernel gives keys of its own, whether the kernel
    /// made its rows.
    pub own_keys: Option<bool>,
}

/// Every stored source, in table order.
pub fn stored(conn: &Connection) -> Result<Vec<Stored>> {
    let mut stmt = conn.prepare_cached(&format!(
        "SELECT source_path, mtime_ns, size_bytes, COALESCE(source_format, '') = '', \
         provisional IS 1, native IS NULL, CASE WHEN {OWN_KEYS} THEN native END \
         FROM sources WHERE base_uri = ''",
    ))?;
    let rows = stmt.query_map([], |row| {
        let mtime: Option<i64> = row.get(1)?;
        let size: Option<i64> = row.get(2)?;
        Ok(Stored {
            path: row.get(0)?,
            stats: mtime.zip(size),
            unread: row.get(3)?,
            provisional: row.get(4)?,
            unknown: row.get(5)?,
            own_keys: row.get(6)?,
        })
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// Whether the stored source at `path` records no reader of it
/// (`Stored::unknown`).
pub fn reader_unknown(conn: &Connection, path: &str) -> Result<bool> {
    let sql = "SELECT EXISTS (SELECT 1 FROM sources WHERE base_uri = '' AND source_path = ? \
               AND native IS NULL)";
    Ok(conn.query_row(sql, [path], |r| r.get(0))?)
}

/// Whether the index holds a source of the format with keys of its own.
pub fn holds_own_keys(conn: &Connection) -> Result<bool> {
    let sql = format!("SELECT EXISTS (SELECT 1 FROM sources WHERE {OWN_KEYS})");
    Ok(conn.query_row(&sql, [], |r| r.get(0))?)
}

/// Which reader made its rows of that format (`Metadata::own_keys`).
pub fn own_keys(conn: &Connection) -> Result<Option<bool>> {
    Ok(conn.query_row("SELECT own_keys FROM meta_data", [], |r| r.get(0))?)
}

/// Whether the index holds any source.
pub fn holds_sources(conn: &Connection) -> Result<bool> {
    Ok(conn.query_row("SELECT EXISTS (SELECT 1 FROM sources)", [], |r| r.get(0))?)
}

/// The stored sources an update scans again though their stats are the
/// walk's.
#[derive(Clone, Copy, Debug, Default)]
pub struct Rescan {
    /// Those that gave no patch (`retry`).
    pub unread: bool,
    /// Those a native-only scan left provisional, which a full host reads.
    pub provisional: bool,
    /// Every one: a full host's first update over an index a native-only
    /// host built, so its rows and attrs are made in the order a full
    /// host's alone makes them.
    pub all: bool,
    /// Those of no recorded reader (`Stored::unknown`), once, so the
    /// update records it.
    pub unknown: bool,
    /// Where the index does not record that this host's reader of the
    /// format with keys of its own made its rows, those the other made:
    /// the host's is the kernel, or dascore's.
    pub own_keys: Option<bool>,
}

impl Rescan {
    fn wants(&self, s: &Stored) -> bool {
        self.all
            || (self.unread && s.unread)
            || (self.provisional && s.provisional)
            || (self.unknown && s.unknown)
            || (self.own_keys.zip(s.own_keys)).is_some_and(|(ours, made)| ours != made)
    }
}

/// What one update does.
#[derive(Default, Debug)]
pub struct Plan {
    /// Entries to scan, in walk order.
    pub changed: Vec<Entry>,
    /// Stored paths to delete.
    pub stale: Vec<String>,
    /// (old path, new entry).
    pub moves: Vec<(String, Entry)>,
}

/// Whether a stored path lies in a scope: is one, or under one.
fn inside(path: &str, scopes: &HashSet<&str>) -> bool {
    if scopes.contains(".") || scopes.contains(path) {
        return true;
    }
    (path.char_indices().filter(|(_, c)| *c == '/')).any(|(at, _)| scopes.contains(&path[..at]))
}

/// Whether a path exists, following links; an answer refused reads as yes,
/// so a source is never dropped for want of permission to look.
fn exists(path: &Path) -> bool {
    match std::fs::metadata(path) {
        Ok(_) => true,
        Err(e) => !matches!(
            e.kind(),
            std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
        ),
    }
}

/// Compare a walk with the stored sources, finding the moves.
pub fn plan(
    root: &Path,
    listing: &Listing,
    stored: &[Stored],
    scopes: Option<&[String]>,
    rescan: Rescan,
    rules: &mut Rules,
    host: &mut dyn Host,
) -> Result<Plan> {
    let entries = &listing.entries;
    let walked: HashMap<&str, &Entry> = entries.iter().map(|e| (e.rel.as_str(), e)).collect();
    let by_path: HashMap<&str, &Stored> = stored.iter().map(|s| (s.path.as_str(), s)).collect();
    let mut stale: Vec<&Stored> = match scopes {
        None => stored
            .iter()
            .filter(|s| !walked.contains_key(s.path.as_str()))
            .collect(),
        Some(scopes) => {
            let scopes: HashSet<&str> = scopes.iter().map(String::as_str).collect();
            let within: Vec<&Stored> = stored.iter().filter(|s| inside(&s.path, &scopes)).collect();
            let within_paths: HashSet<&str> = within.iter().map(|s| s.path.as_str()).collect();
            let mut out: Vec<&Stored> = within
                .into_iter()
                .filter(|s| !walked.contains_key(s.path.as_str()))
                .collect();
            let fresh: HashSet<(i64, i64)> = entries
                .iter()
                .filter(|e| !by_path.contains_key(e.rel.as_str()))
                .map(|e| (e.mtime, e.size))
                .collect();
            if !fresh.is_empty() {
                out.extend(stored.iter().filter(|s| {
                    s.stats.is_some_and(|x| fresh.contains(&x))
                        && !within_paths.contains(s.path.as_str())
                        && !exists(&root.join(&s.path))
                }));
            }
            out
        }
    };
    let changed: Vec<&Entry> = entries
        .iter()
        .filter(|e| match by_path.get(e.rel.as_str()) {
            Some(s) => s.stats != Some((e.mtime, e.size)) || rescan.wants(s),
            None => true,
        })
        .collect();
    // moves: stale and new sources sharing stats, each unique on its side
    let mut order: Vec<(i64, i64)> = vec![];
    let mut olds: HashMap<(i64, i64), Vec<&Stored>> = HashMap::new();
    for s in &stale {
        if let Some(stats) = s.stats.filter(|_| s.path != ".") {
            olds.entry(stats)
                .or_insert_with(|| {
                    order.push(stats);
                    vec![]
                })
                .push(s);
        }
    }
    let mut news: HashMap<(i64, i64), Vec<&Entry>> = HashMap::new();
    for e in entries {
        if !by_path.contains_key(e.rel.as_str()) && olds.contains_key(&(e.mtime, e.size)) {
            news.entry((e.mtime, e.size)).or_default().push(e);
        }
    }
    let mut moves: Vec<(String, Entry)> = vec![];
    for stats in order {
        let ([old], Some([new])) = (olds[&stats].as_slice(), news.get(&stats).map(Vec::as_slice))
        else {
            continue;
        };
        // a rename removing a hive key needs the file's own value back
        let kept: HashSet<String> = rules
            .attrs(&new.rel, host)?
            .into_iter()
            .map(|x| x.0)
            .collect();
        let had = rules.attrs(&old.path, host)?;
        if had.iter().any(|(k, _)| !kept.contains(k)) {
            continue;
        }
        // a source scanned again drops its old row and rescans at its new path
        if rescan.wants(old) {
            continue;
        }
        moves.push((old.path.clone(), (*new).clone()));
    }
    let moved_from: HashSet<&str> = moves.iter().map(|m| m.0.as_str()).collect();
    let moved_to: HashSet<&str> = moves.iter().map(|m| m.1.rel.as_str()).collect();
    stale.retain(|s| !moved_from.contains(s.path.as_str()));
    let changed = changed
        .into_iter()
        .filter(|e| !moved_to.contains(e.rel.as_str()))
        .cloned()
        .collect();
    Ok(Plan {
        changed,
        stale: stale.into_iter().map(|s| s.path.clone()).collect(),
        moves,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Category;
    use crate::index::host::{Scan, Unit};
    use crate::index::records::Source;
    use crate::index::walk::Problem;

    /// A host the diff asks nothing of where no move is found.
    struct Silent;

    impl Host for Silent {
        fn units(&mut self, _: &[std::path::PathBuf]) -> Result<Vec<Unit>> {
            unreachable!()
        }
        fn key_problem(&mut self, _: &str) -> Result<Option<String>> {
            unreachable!()
        }
        fn units_compatible(&mut self, _: &str, _: &str) -> Result<bool> {
            unreachable!()
        }
        fn scan(&mut self, _: &Path, _: &[Scan]) -> Result<Vec<Source>> {
            unreachable!()
        }
        fn warn(&mut self, _: Category, _: &str) -> Result<()> {
            unreachable!()
        }
        fn report(&mut self, _: &Problem, _: &Path) -> Result<()> {
            unreachable!()
        }
        fn interrupted(&mut self) -> Result<()> {
            unreachable!()
        }
    }

    #[test]
    fn stale_sources_without_stats_or_at_the_root_never_move() {
        let stored = |path: &str, stats| Stored {
            path: path.into(),
            stats,
            unread: false,
            provisional: false,
            unknown: false,
            own_keys: None,
        };
        let stored = [stored("a.h5", None), stored(".", Some((1, 2)))];
        let entry = Entry {
            rel: "b.h5".into(),
            mtime: 1,
            size: 2,
        };
        let listing = Listing {
            entries: vec![entry.clone()],
            problems: vec![],
        };
        let mut rules = Rules::default();
        let plan = plan(
            Path::new("/"),
            &listing,
            &stored,
            None,
            Rescan::default(),
            &mut rules,
            &mut Silent,
        );
        let plan = plan.unwrap();
        assert_eq!(plan.stale, ["a.h5", "."]);
        assert_eq!(plan.changed, [entry]);
        assert!(plan.moves.is_empty());
    }

    fn held(path: &str, stats: (i64, i64), unread: bool) -> Stored {
        Stored {
            path: path.into(),
            stats: Some(stats),
            unread,
            provisional: false,
            unknown: false,
            own_keys: None,
        }
    }

    fn entry(rel: &str, mtime: i64, size: i64) -> Entry {
        Entry {
            rel: rel.into(),
            mtime,
            size,
        }
    }

    /// The plan of a whole walk.
    fn planned(stored: &[Stored], entries: Vec<Entry>, rescan: Rescan) -> Plan {
        let listing = Listing {
            entries,
            problems: vec![],
        };
        let root = Path::new("/");
        plan(
            root,
            &listing,
            stored,
            None,
            rescan,
            &mut Rules::default(),
            &mut Silent,
        )
        .unwrap()
    }

    fn rels(entries: &[Entry]) -> Vec<&str> {
        entries.iter().map(|e| e.rel.as_str()).collect()
    }

    #[test]
    fn changed_sources_are_new_restated_or_retried() {
        let stored = [
            held("same.h5", (1, 2), false),
            held("grown.h5", (1, 2), false),
            held("touched.h5", (1, 2), false),
            held("unread.txt", (1, 2), true),
        ];
        let entries = || {
            vec![
                entry("same.h5", 1, 2),
                entry("grown.h5", 1, 3),
                entry("touched.h5", 4, 2),
                entry("unread.txt", 1, 2),
                entry("new.h5", 7, 8),
            ]
        };
        let plan = planned(&stored, entries(), Rescan::default());
        assert_eq!(rels(&plan.changed), ["grown.h5", "touched.h5", "new.h5"]);
        let retry = Rescan {
            unread: true,
            provisional: false,
            all: false,
            unknown: false,
            own_keys: None,
        };
        let plan = planned(&stored, entries(), retry);
        let want = ["grown.h5", "touched.h5", "unread.txt", "new.h5"];
        assert_eq!(rels(&plan.changed), want);
    }

    #[test]
    fn a_full_host_rescans_what_a_native_only_scan_left() {
        let mut left = held("raw.h5", (1, 2), false);
        left.provisional = true;
        let mut unread = held("notes.txt", (3, 4), true);
        unread.provisional = true;
        let stored = [held("same.h5", (1, 2), false), left, unread];
        let entries = || {
            vec![
                entry("same.h5", 1, 2),
                entry("raw.h5", 1, 2),
                entry("notes.txt", 3, 4),
            ]
        };
        assert!(
            planned(&stored, entries(), Rescan::default())
                .changed
                .is_empty()
        );
        let full = Rescan {
            unread: false,
            provisional: true,
            all: false,
            unknown: false,
            own_keys: None,
        };
        let plan = planned(&stored, entries(), full);
        assert_eq!(rels(&plan.changed), ["raw.h5", "notes.txt"]);
        // one moved is scanned at its new path, not renamed
        let moved = vec![
            entry("same.h5", 1, 2),
            entry("raw2.h5", 1, 2),
            entry("notes.txt", 3, 4),
        ];
        let plan = planned(&stored, moved.clone(), full);
        assert!(plan.moves.is_empty());
        assert_eq!(rels(&plan.changed), ["raw2.h5", "notes.txt"]);
        assert_eq!(plan.stale, ["raw.h5"]);
        // a native-only host renames it, still provisional
        let plan = planned(&stored, moved, Rescan::default());
        assert_eq!(plan.moves.len(), 1);
    }

    #[test]
    fn rows_of_the_other_readers_keys_are_scanned_again() {
        let made = |path, own_keys| Stored {
            own_keys,
            ..held(path, (1, 2), false)
        };
        let stored = [
            made("kernels.mseed", Some(true)),
            made("dascores.mseed", Some(false)),
            made("other.h5", None),
        ];
        let entries = || stored.iter().map(|s| entry(&s.path, 1, 2)).collect();
        for (own_keys, path) in [(true, "dascores.mseed"), (false, "kernels.mseed")] {
            let other = Rescan {
                own_keys: Some(own_keys),
                ..Rescan::default()
            };
            let plan = planned(&stored, entries(), other);
            assert_eq!(rels(&plan.changed), [path]);
        }
    }

    #[cfg(feature = "readers")]
    #[test]
    fn one_kernel_gives_keys_of_its_own() {
        let own = crate::io::kernels::KERNELS.iter().filter(|k| k.own_keys());
        let mut formats: Vec<&str> = own.flat_map(|k| k.stands_for()).map(|x| x.0).collect();
        formats.dedup();
        assert_eq!(OWN_KEYS, format!("source_format = '{}'", formats.join("")));
    }

    #[test]
    fn a_source_of_no_recorded_reader_is_scanned_again() {
        let mut old = held("old.mseed", (1, 2), false);
        old.unknown = true;
        let stored = [held("same.mseed", (1, 2), false), old];
        let entries = || vec![entry("same.mseed", 1, 2), entry("old.mseed", 1, 2)];
        let once = Rescan {
            unknown: true,
            ..Rescan::default()
        };
        assert!(
            planned(&stored, entries(), Rescan::default())
                .changed
                .is_empty()
        );
        assert_eq!(
            rels(&planned(&stored, entries(), once).changed),
            ["old.mseed"]
        );
    }

    #[test]
    fn a_source_still_in_place_is_no_move_target() {
        // a stale source and a stored one walked again share stats
        let stored = [
            held("gone.h5", (1, 2), false),
            held("kept.h5", (1, 2), false),
        ];
        let plan = planned(&stored, vec![entry("kept.h5", 1, 2)], Rescan::default());
        assert!(plan.moves.is_empty());
        assert_eq!(plan.stale, ["gone.h5"]);
        assert!(plan.changed.is_empty());
    }

    #[test]
    fn stored_sources_without_their_table_are_refused() {
        let bare = Connection::open_in_memory().unwrap();
        let Err(e) = stored(&bare) else {
            panic!("sources read without a table");
        };
        assert_eq!(e.message(), "no such table: sources");
    }
}
