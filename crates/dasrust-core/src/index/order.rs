//! The order a directory index keeps its sources in: earliest patch time,
//! sources without a time last, path breaking ties, numbered 0, 1, 2, ...
//! Every write numbers inside its own transaction, so each committed state
//! is in order; a row already at its number is not rewritten, so appending
//! later files or rescanning one in place rewrites no other row.

use std::collections::HashMap;

use rusqlite::Connection;

use crate::error::Result;

/// Where a source sorts.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Key {
    untimed: bool,
    time: i64,
    path: String,
}

impl Key {
    pub fn new(time: Option<i64>, path: &str) -> Key {
        Key {
            untimed: time.is_none(),
            time: time.unwrap_or(0),
            path: path.to_string(),
        }
    }
}

/// Each row's number: its rank among the keys, by row id.
fn ranks(mut rows: Vec<(Key, i64)>) -> Vec<(i64, i64)> {
    rows.sort_unstable();
    rows.into_iter()
        .enumerate()
        .map(|(rank, (_, row))| (row, rank as i64))
        .collect()
}

/// Number every source in order, rewriting only the rows out of place;
/// returns how many were rewritten.
pub fn renumber(conn: &Connection) -> Result<usize> {
    let mut first: HashMap<i64, i64> = HashMap::new();
    {
        let mut stmt = conn.prepare_cached(
            "SELECT source_row, min(time_min) FROM patches \
             WHERE time_min IS NOT NULL GROUP BY source_row",
        )?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            first.insert(row.get(0)?, row.get(1)?);
        }
    }
    let mut keys = vec![];
    let mut held: HashMap<i64, Option<i64>> = HashMap::new();
    {
        let mut stmt =
            conn.prepare_cached("SELECT source_row, source_path, ordinal FROM sources")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let source: i64 = row.get(0)?;
            let path: String = row.get(1)?;
            keys.push((Key::new(first.get(&source).copied(), &path), source));
            held.insert(source, row.get(2)?);
        }
    }
    let mut stmt = conn.prepare_cached("UPDATE sources SET ordinal = ? WHERE source_row = ?")?;
    let mut changed = 0;
    for (source, rank) in ranks(keys) {
        if held[&source] != Some(rank) {
            stmt.execute([rank, source])?;
            changed += 1;
        }
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::schema::create_statements;

    #[test]
    fn a_renumber_without_its_tables_is_refused() {
        let bare = Connection::open_in_memory().unwrap();
        let Err(e) = renumber(&bare) else {
            panic!("a renumber without a patches table");
        };
        assert_eq!(e.message(), "no such table: patches");
    }

    /// A small deterministic generator for the property test.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n.max(1)
        }
    }

    fn schema() -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        for sql in create_statements() {
            conn.execute_batch(&sql).unwrap();
        }
        conn
    }

    /// The order as SQL states it, which every number must match.
    fn wanted(conn: &Connection) -> Vec<(i64, i64)> {
        let mut stmt = conn
            .prepare(
                "SELECT s.source_row, ROW_NUMBER() OVER (ORDER BY t.m IS NULL, t.m, \
                 s.source_path) - 1 FROM sources s LEFT JOIN (SELECT source_row, \
                 min(time_min) AS m FROM patches GROUP BY source_row) t \
                 ON t.source_row = s.source_row ORDER BY 1",
            )
            .unwrap();
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
    }

    fn held(conn: &Connection) -> Vec<(i64, i64)> {
        let mut stmt = conn
            .prepare("SELECT source_row, ordinal FROM sources ORDER BY 1")
            .unwrap();
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
    }

    #[test]
    fn numbers_stay_consecutive_after_random_edits() {
        for seed in 1..=20u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let conn = schema();
            let mut next_source = 1i64;
            let mut next_patch = 1i64;
            for _ in 0..60 {
                let count: i64 = conn
                    .query_row("SELECT count(*) FROM sources", [], |r| r.get(0))
                    .unwrap();
                match rng.below(4) {
                    // a new file, with a time of its own or none
                    0 | 1 => {
                        let path = format!("p{}.h5", rng.below(1000));
                        let exists: bool = conn
                            .query_row(
                                "SELECT EXISTS (SELECT 1 FROM sources WHERE source_path = ?)",
                                [&path],
                                |r| r.get(0),
                            )
                            .unwrap();
                        if exists {
                            continue;
                        }
                        conn.execute(
                            "INSERT INTO sources (source_row, base_uri, source_path, ordinal) \
                             VALUES (?, '', ?, ?)",
                            rusqlite::params![next_source, path, 1000 + next_source],
                        )
                        .unwrap();
                        for _ in 0..rng.below(3) {
                            let time = (rng.below(50) as i64) - 10;
                            conn.execute(
                                "INSERT INTO patches (patch_row, source_row, \
                                 source_patch_key, dims, time_min) VALUES (?, ?, ?, '', ?)",
                                rusqlite::params![
                                    next_patch,
                                    next_source,
                                    next_patch.to_string(),
                                    time
                                ],
                            )
                            .unwrap();
                            next_patch += 1;
                        }
                        next_source += 1;
                    }
                    // a deletion
                    2 if count > 0 => {
                        conn.execute(
                            "DELETE FROM sources WHERE source_row = \
                             (SELECT source_row FROM sources ORDER BY source_row \
                             LIMIT 1 OFFSET ?)",
                            [rng.below(count as u64) as i64],
                        )
                        .unwrap();
                    }
                    // a rename, or a rescan with a new time
                    _ if count > 0 => {
                        let at = rng.below(count as u64) as i64;
                        if rng.below(2) == 0 {
                            conn.execute(
                                "UPDATE sources SET source_path = ? WHERE source_row = \
                                 (SELECT source_row FROM sources ORDER BY source_row \
                                 LIMIT 1 OFFSET ?)",
                                rusqlite::params![format!("q{}.h5", rng.next()), at],
                            )
                            .unwrap();
                        } else {
                            conn.execute(
                                "UPDATE patches SET time_min = ? WHERE patch_row = \
                                 (SELECT patch_row FROM patches ORDER BY patch_row \
                                 LIMIT 1 OFFSET ?)",
                                rusqlite::params![rng.below(50) as i64, at],
                            )
                            .unwrap();
                        }
                    }
                    _ => continue,
                }
                let before = held(&conn);
                let changed = renumber(&conn).unwrap();
                let after = held(&conn);
                assert_eq!(after, wanted(&conn), "seed {seed}");
                let moved = before.iter().zip(&after).filter(|(a, b)| a != b).count();
                assert_eq!(changed, moved, "only rows out of place are rewritten");
                assert_eq!(renumber(&conn).unwrap(), 0);
            }
        }
    }

    #[test]
    fn appending_later_rewrites_nothing_else() {
        let conn = schema();
        for (row, (path, time)) in [("a", 1), ("b", 2), ("c", 3)].iter().enumerate() {
            let row = row as i64 + 1;
            conn.execute(
                "INSERT INTO sources (source_row, base_uri, source_path) VALUES (?, '', ?)",
                rusqlite::params![row, path],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO patches (patch_row, source_row, source_patch_key, dims, time_min) \
                 VALUES (?, ?, '', '', ?)",
                rusqlite::params![row, row, time],
            )
            .unwrap();
        }
        assert_eq!(renumber(&conn).unwrap(), 3);
        conn.execute(
            "INSERT INTO sources (source_row, base_uri, source_path) VALUES (4, '', 'd')",
            [],
        )
        .unwrap();
        assert_eq!(renumber(&conn).unwrap(), 1);
    }
}
