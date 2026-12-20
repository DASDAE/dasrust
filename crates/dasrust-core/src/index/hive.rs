//! Hive-style `key=value` path attrs. The directories holding a source
//! name its attrs: each segment holds one pair or several joined by `__`,
//! keys and values are percent-decoded after splitting, the deepest (then
//! rightmost) spelling of a key wins, and the source's own name is never
//! read. Values stay strings. The name rules of file attrs apply, and a
//! path may not claim which data a source holds (`origin_id`, `data_id`).

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::catalog::names::{Status, status};
use crate::error::Category;
use crate::error::Result;
use crate::index::host::Host;
use crate::values::ids::Json;
use crate::values::ids::read::{derive, operation_id};
use crate::values::text::py_repr;

/// Hive's NULL partition value, skipped as an empty one is.
const HIVE_NULL: &str = "__HIVE_DEFAULT_PARTITION__";

/// The names only the data may state.
const UNCLAIMABLE: [&str; 2] = ["origin_id", "data_id"];

fn hex(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Percent-decoding as URLs read it: each run of ASCII has its escapes
/// decoded to bytes, read as UTF-8 with invalid sequences replaced.
fn unquote(text: &str) -> String {
    if !text.contains('%') {
        return text.to_string();
    }
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        let ascii = bytes[i] < 0x80;
        while i < bytes.len() && (bytes[i] < 0x80) == ascii {
            i += 1;
        }
        let run = &text[start..i];
        if !ascii {
            out.push_str(run);
            continue;
        }
        let run = run.as_bytes();
        let mut decoded = Vec::with_capacity(run.len());
        let mut j = 0;
        while j < run.len() {
            if run[j] == b'%'
                && let (Some(hi), Some(lo)) = (
                    run.get(j + 1).copied().and_then(hex),
                    run.get(j + 2).copied().and_then(hex),
                )
            {
                decoded.push(hi * 16 + lo);
                j += 3;
                continue;
            }
            decoded.push(run[j]);
            j += 1;
        }
        out.push_str(&String::from_utf8_lossy(&decoded));
    }
    out
}

/// Every pair a relative path's directories state, in first-spelling
/// order, the last value winning.
pub fn parse(rel: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let segments: Vec<&str> = rel.split('/').collect();
    for segment in &segments[..segments.len() - 1] {
        for part in segment.split("__") {
            let Some((key, value)) = part.split_once('=') else {
                continue;
            };
            let (key, value) = (unquote(key), unquote(value));
            if key.is_empty() || value.is_empty() || value == HIVE_NULL {
                continue;
            }
            match out.iter_mut().find(|(k, _)| *k == key) {
                Some(found) => found.1 = value,
                None => out.push((key, value)),
            }
        }
    }
    out
}

/// Why a pair was left out.
#[derive(Clone, Debug, PartialEq)]
enum Note {
    Unclaimable(String),
    Reserved(String),
    /// An acquisition key the inventory rules refuse, with their reason.
    BadKey(String, String),
}

impl Note {
    fn message(&self, rel: &str) -> String {
        let at = py_repr(rel);
        match self {
            Note::Unclaimable(name) => format!(
                "Ignoring hive-style path key {} in {at}; a path says where data is kept, \
                 not which data it is.",
                py_repr(name)
            ),
            Note::Reserved(name) => format!(
                "Skipping hive-style path key {} in {at}; it collides with a structural \
                 index column.",
                py_repr(name)
            ),
            Note::BadKey(name, why) => {
                format!(
                    "Skipping hive-style path key {} in {at}: {why}",
                    py_repr(name)
                )
            }
        }
    }
}

/// What one directory states: its indexable pairs and the notes on the
/// pairs left out.
type Found = (Vec<(String, String)>, Vec<Note>);

/// The pairs each directory states, read once per directory.
#[derive(Default)]
pub struct Rules {
    dirs: HashMap<String, Found>,
    /// The directories whose left-out pairs were warned about.
    warned: HashSet<String>,
}

fn dir_of(rel: &str) -> &str {
    rel.rsplit_once('/').map_or("", |x| x.0)
}

impl Rules {
    fn found(&mut self, rel: &str, host: &mut dyn Host) -> Result<&Found> {
        let dir = dir_of(rel);
        if !self.dirs.contains_key(dir) {
            let found = read(rel, host)?;
            self.dirs.insert(dir.to_string(), found);
        }
        Ok(&self.dirs[dir])
    }

    /// The indexable pairs of a stored relative path.
    pub fn attrs(&mut self, rel: &str, host: &mut dyn Host) -> Result<Vec<(String, String)>> {
        Ok(self.found(rel, host)?.0.clone())
    }

    /// The indexable pairs, warning once per directory about the pairs
    /// left out.
    pub fn attrs_warned(
        &mut self,
        rel: &str,
        host: &mut dyn Host,
    ) -> Result<Vec<(String, String)>> {
        let (pairs, notes) = self.found(rel, host)?.clone();
        if self.warned.insert(dir_of(rel).to_string()) {
            for note in notes {
                host.warn(Category::User, &note.message(rel))?;
            }
        }
        Ok(pairs)
    }
}

fn read(rel: &str, host: &mut dyn Host) -> Result<Found> {
    let mut out = Vec::new();
    let mut notes = Vec::new();
    if !dir_of(rel).contains('=') {
        return Ok((out, notes));
    }
    for (name, value) in parse(rel) {
        if UNCLAIMABLE.contains(&name.as_str()) {
            notes.push(Note::Unclaimable(name));
            continue;
        }
        match status(&name) {
            Status::Ok => {}
            Status::Skip => continue,
            Status::Reserved => {
                notes.push(Note::Reserved(name));
                continue;
            }
        }
        if name == "acquisition_key"
            && let Some(why) = host.key_problem(&value)?
        {
            notes.push(Note::BadKey(name, why));
            continue;
        }
        out.push((name, value));
    }
    Ok((out, notes))
}

/// The pairs folders state over their files, read back from the JSON an
/// index holds of them (`sources.path_attrs`).
pub fn stated(path_attrs: &str) -> BTreeMap<String, String> {
    serde_json::from_str(path_attrs).unwrap_or_default()
}

/// The operation of stating folders' pairs over a file's attrs
/// (`_path_attrs_operation`); None where they state none.
pub fn operation(path_attrs: &str) -> Option<String> {
    let params: Vec<(String, Json)> = (stated(path_attrs).into_iter())
        .map(|(name, value)| (name, Json::str(value)))
        .collect();
    (!params.is_empty()).then(|| operation_id("update_attrs", params))
}

/// `hive_data_id`: the id a file's array takes under folders that state
/// attrs, whether or not the file states the same; its own under others, or
/// where it has none.
pub fn data_id(data_id: &str, path_attrs: Option<&str>) -> String {
    match path_attrs.and_then(operation) {
        Some(operation) if !data_id.is_empty() => derive(&[data_id], &operation),
        _ => data_id.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs_of_directories_only() {
        assert_eq!(
            parse("acquisition_key=XX.R2D1..RAW/cable=n/file.h5"),
            vec![
                ("acquisition_key".to_string(), "XX.R2D1..RAW".to_string()),
                ("cable".to_string(), "n".to_string())
            ]
        );
        assert!(parse("a=b.h5").is_empty());
        let deep = parse("k=1__j=2/k=3/x");
        assert_eq!(deep[0], ("k".to_string(), "3".to_string()));
        assert_eq!(deep[1], ("j".to_string(), "2".to_string()));
        assert!(parse(&format!("k={HIVE_NULL}/x")).is_empty());
        assert!(parse("k=/=v/x").is_empty());
    }

    // Each expected id is dascore's, at the pin, for the same input.
    #[test]
    fn folders_that_state_attrs_name_the_array() {
        let pairs = r#"{"kind": "raw", "network": "YY"}"#;
        let named = |id: &str, pairs: &str| data_id(id, Some(pairs));
        assert_eq!(named("base", pairs), "d91e76ed4afbaa4cc7bdd68bbdb096e8");
        let escaped = r#"{"name": "\u00e9 \"x\""}"#;
        assert_eq!(named("base", escaped), "d9fb151084306254807b23942d783763");
        // no id to derive from, and folders that state nothing
        assert_eq!(named("", pairs), "");
        for nothing in [None, Some(""), Some("{}")] {
            assert_eq!(data_id("base", nothing), "base");
        }
    }

    #[test]
    fn percent_decoding() {
        assert_eq!(unquote("a%3Db"), "a=b");
        assert_eq!(unquote("%5F%5F"), "__");
        assert_eq!(unquote("%zz%4"), "%zz%4");
        assert_eq!(unquote("%C3%A9é"), "éé");
        assert_eq!(unquote("%ff"), "\u{fffd}");
        assert_eq!(parse("a%3Db=c%3Dd/x"), vec![("a=b".into(), "c=d".into())]);
        // lowercase escapes, and escapes beside text that is not ASCII
        assert_eq!(unquote("%c3%a9 a%3db"), "é a=b");
        assert_eq!(unquote("%41\u{c0}%42"), "A\u{c0}B");
    }

    /// A host the hive rules ask only whether an acquisition key is legal.
    struct Keys;

    impl Host for Keys {
        fn units(&mut self, _: &[std::path::PathBuf]) -> Result<Vec<crate::index::host::Unit>> {
            unreachable!()
        }
        fn key_problem(&mut self, value: &str) -> Result<Option<String>> {
            Ok((value == "bad").then(|| "not a key".to_string()))
        }
        fn units_compatible(&mut self, _: &str, _: &str) -> Result<bool> {
            unreachable!()
        }
        fn scan(
            &mut self,
            _: &std::path::Path,
            _: &[crate::index::host::Scan],
        ) -> Result<Vec<crate::index::records::Source>> {
            unreachable!()
        }
        fn warn(&mut self, _: Category, _: &str) -> Result<()> {
            unreachable!()
        }
        fn report(&mut self, _: &crate::index::walk::Problem, _: &std::path::Path) -> Result<()> {
            unreachable!()
        }
        fn interrupted(&mut self) -> Result<()> {
            unreachable!()
        }
    }

    #[test]
    fn the_indexable_pairs_of_a_path() {
        let mut rules = Rules::default();
        let pair = |k: &str, v: &str| (k.to_string(), v.to_string());
        let held = rules.attrs("k=v__j=w/origin_id=1/x.h5", &mut Keys).unwrap();
        assert_eq!(held, [pair("k", "v"), pair("j", "w")]);
        let keyed = rules.attrs("acquisition_key=bad/n=2/x", &mut Keys).unwrap();
        assert_eq!(keyed, [pair("n", "2")]);
        assert!(rules.attrs("plain/x.h5", &mut Keys).unwrap().is_empty());
    }
}
