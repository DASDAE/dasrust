//! Globs as SQLite's GLOB reads them, by the bundled SQLite's own matcher
//! (`sqlite3_strglob`), so labels match as the index's SQL matches them.
//! Text crosses as UTF-8 C strings: it ends at a NUL, and a code point
//! UTF-8 cannot hold (a lone surrogate) reads as U+FFFD.

use std::ffi::CString;

/// A glob, held as the C string SQLite reads.
#[derive(Clone, Debug)]
pub struct Glob {
    pattern: CString,
}

impl Glob {
    /// The glob a pattern spells.
    pub fn parse(pattern: &str) -> Glob {
        Glob {
            pattern: c_text(pattern),
        }
    }

    /// The glob these code points spell.
    pub fn of(points: &[u32]) -> Glob {
        Glob::parse(&text(points.iter().copied()))
    }

    /// Whether the glob matches a string.
    pub fn matches(&self, text: &str) -> bool {
        let text = c_text(text);
        // SAFETY: both are NUL-terminated and outlive the call, which only
        // reads them.
        unsafe { rusqlite::ffi::sqlite3_strglob(self.pattern.as_ptr(), text.as_ptr()) == 0 }
    }

    /// Whether the glob matches these code points.
    pub fn matches_points(&self, points: impl Iterator<Item = u32>) -> bool {
        self.matches(&text(points))
    }
}

/// Text up to its first NUL, as C reads it.
fn c_text(text: &str) -> CString {
    let end = text.find('\0').unwrap_or(text.len());
    CString::new(&text[..end]).expect("text before its first NUL holds none")
}

/// Code points as text, U+FFFD for one UTF-8 cannot hold.
fn text(points: impl Iterator<Item = u32>) -> String {
    points
        .map(|c| char::from_u32(c).unwrap_or(char::REPLACEMENT_CHARACTER))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::Glob;

    #[test]
    fn globs_match_as_sqlite_reads_them() {
        let glob = |p: &str, t: &str| Glob::parse(p).matches(t);
        assert!(glob("some*", "some_tag") && !glob("some*", "Some_tag"));
        assert!(glob("[^a-c]x", "dx") && glob("[]]", "]") && !glob("[abc", "a"));
        // a NUL ends the text, and a lone surrogate is U+FFFD
        assert!(glob("a", "a\0b"));
        let (lone, fffd) = (0xD800, u32::from(char::REPLACEMENT_CHARACTER));
        assert!(Glob::of(&[lone]).matches_points([fffd].into_iter()));
        assert!(
            Glob::parse("b?c").matches_points([u32::from('b'), lone, u32::from('c')].into_iter())
        );
    }

    #[test]
    fn stars_take_bounded_work() {
        let pattern = "*a".repeat(5_000) + "b";
        assert!(!Glob::parse(&pattern).matches(&"a".repeat(6_000)));
        assert!(Glob::parse(&pattern).matches(&("a".repeat(6_000) + "b")));
    }
}
