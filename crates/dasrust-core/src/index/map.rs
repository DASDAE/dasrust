//! External index locations, isolated from other libraries' maps.

use std::path::{Path, PathBuf};
use std::time::Duration;

use blake2::{Blake2b512, Digest};
use rusqlite::{Connection, OpenFlags, OptionalExtension};

use crate::error::{Error, Kind, Result};

/// Read or replace one mapping. Paths are fsencoded by the caller.
pub fn location(dir: &Path, root: &[u8], index: Option<&[u8]>) -> Result<Option<Vec<u8>>> {
    let result = stored_location(dir, root, index);
    // The map is a disposable cache; a damaged or unreadable cache is a miss.
    if index.is_none() {
        Ok(result.unwrap_or(None))
    } else {
        result
    }
}

fn stored_location(dir: &Path, root: &[u8], index: Option<&[u8]>) -> Result<Option<Vec<u8>>> {
    let path = dir.join(".dasrust_index_map.sqlite3");
    if index.is_none() && !path.exists() {
        return Ok(None);
    }
    let conn = if index.is_some() {
        std::fs::create_dir_all(dir).map_err(|e| Error::text(Kind::Os, e.to_string()))?;
        Connection::open(path)?
    } else {
        Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?
    };
    conn.busy_timeout(Duration::from_secs(30))?;
    if let Some(index) = index {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS locations (root BLOB PRIMARY KEY, path BLOB NOT NULL)",
        )?;
        conn.execute(
            "INSERT OR REPLACE INTO locations (root, path) VALUES (?, ?)",
            (root, index),
        )?;
    }
    Ok(conn
        .query_row("SELECT path FROM locations WHERE root = ?", [root], |r| {
            r.get(0)
        })
        .optional()?)
}

/// A stable hidden filename for roots that cannot contain their index.
pub fn fallback(dir: &Path, root: &[u8]) -> PathBuf {
    dir.join(format!(
        ".dasrust_index_{:x}.sqlite3",
        Blake2b512::digest(root)
    ))
}

/// Non-hidden artifacts of the other indexer, only in its configured map.
pub fn foreign_artifact(path: &Path, dir: &Path) -> bool {
    if path.parent() != Some(dir) {
        return false;
    }
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    name.starts_with("_dascore_index_")
        || name
            .strip_suffix(".json")
            .is_some_and(|stem| stem.len() == 64 && stem.bytes().all(|c| c.is_ascii_hexdigit()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_misses_and_replacements() {
        let dir = crate::tempdir::Dir::new("map");
        let path = dir.path().join(".dasrust_index_map.sqlite3");
        assert_eq!(location(dir.path(), b"root", None).unwrap(), None);
        for bytes in [b"".as_slice(), b"not sqlite"] {
            std::fs::write(&path, bytes).unwrap();
            assert_eq!(location(dir.path(), b"root", None).unwrap(), None);
        }
        assert!(location(dir.path(), b"root", Some(b"index")).is_err());
        std::fs::remove_file(path).unwrap();
        for index in [b"first".as_slice(), b"second"] {
            location(dir.path(), b"root", Some(index)).unwrap();
            assert_eq!(
                location(dir.path(), b"root", None).unwrap().as_deref(),
                Some(index)
            );
        }
        assert_eq!(location(dir.path(), b"other", None).unwrap(), None);
        assert_eq!(
            fallback(dir.path(), b"root").file_name().unwrap(),
            ".dasrust_index_da23f3a4e096b0816ec2070050eac6cd9243240dad0b5cde6573e41d6852939ac5468aa9d81b5fbe156feb231a069f5afe8a5146630abc7807b1e0dcdaeb049a.sqlite3"
        );
        assert_ne!(
            fallback(dir.path(), b"root"),
            fallback(dir.path(), b"other")
        );
    }

    #[test]
    fn artifacts_are_confined_to_the_configured_directory() {
        let map = Path::new("maps");
        let name = format!("{}.json", "a".repeat(64));
        assert!(foreign_artifact(&map.join(&name), map));
        assert!(foreign_artifact(
            &map.join("_dascore_index_digest.sqlite3"),
            map
        ));
        assert!(!foreign_artifact(&map.join("nested").join(name), map));
        assert!(!foreign_artifact(
            &map.join(format!("{}.json", "a".repeat(63))),
            map
        ));
        assert!(!foreign_artifact(&map.join("notes.txt"), map));
    }
}
