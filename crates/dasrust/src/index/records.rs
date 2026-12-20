//! A scanned file as the index records it, as dasrust's Python update
//! records a file a kernel reads: each patch's coordinates as the core
//! defines them, its attrs typed as the index types them (`_extract_attrs`),
//! and the hive pairs its path states over them.

use dasrust_core::catalog::names::{Status, status};
use dasrust_core::coords::Coord as Held;
use dasrust_core::index::host::Scan;
use dasrust_core::index::records::{Attr, Coord, Patch, Source, Value as Typed};
use dasrust_core::io::kernels::found::Named;
use dasrust_core::relation::Kind;
use dasrust_core::relation::defs::Def;
use dasrust_core::values::ids::Json;

use crate::attrs::{Attrs, Value};
use crate::coords::MAX_INDEX_RUNS;
use crate::error::Result;
use crate::read::{Found, Read};

/// numpy's not-a-time, which dascore reads as missing.
const NAT: i64 = i64::MIN;

/// The formats whose complete records are proven dasrust's Python's, table
/// by table, for every registry file of each and their edits
/// (`tests/rust_api/test_index.py::TestSettled`); a record of another
/// format waits provisional for dasrust's Python, complete or not.
const SETTLES: [&str; 5] = ["DASHDF5", "H5Simple", "MSEED", "SAC", "TDMS"];

/// Whether a format's complete records may settle.
fn settles(format: &str) -> bool {
    SETTLES.contains(&format)
}

/// A walked unit's record: its patches, its stats as the walk measured
/// them, and the hive pairs its path states, which override the attrs.
pub fn source(unit: &Scan, read: Read, pairs: Vec<(String, String)>) -> Result<Source> {
    let count = read.found.len();
    let mut patches = Vec::with_capacity(count);
    for (ordinal, found) in read.found.iter().enumerate() {
        let mut patch = patch(found, ordinal, count)?;
        for (name, value) in &pairs {
            let hived = Attr {
                name: name.clone(),
                kind: Kind::Str,
                value: Typed::Str(value.clone()),
                units: None,
            };
            match patch.attrs.iter().position(|a| a.name == *name) {
                Some(at) => patch.attrs[at] = hived,
                None => patch.attrs.push(hived),
            }
        }
        patches.push(patch);
    }
    Ok(Source {
        path: unit.rel.clone(),
        format: read.format.to_string(),
        version: read.version,
        mtime_ns: Some(unit.mtime_ns),
        size_bytes: Some(unit.size_bytes),
        path_attrs: (!pairs.is_empty()).then_some(pairs),
        patches,
        // units dascore may spell otherwise wait for its reading, as do the
        // formats not proven
        provisional: read.unproven || !settles(read.format),
        native: true,
    })
}

/// The key a patch is recorded under: none for a file's one patch, unless
/// it names a dataset; a file's position among several that name none.
pub fn key(source: &Named, ordinal: usize, count: usize) -> String {
    match source.key() {
        key if count == 1 && !key.starts_with('/') => String::new(),
        "" if count > 1 => ordinal.to_string(),
        key => key.to_string(),
    }
}

/// The key dascore's reads keep a file's patch under: its own, else its
/// position.
pub fn keeps(found: &Found, ordinal: usize) -> String {
    match found.source.key() {
        "" => ordinal.to_string(),
        own => own.to_string(),
    }
}

/// The places among a read's patches of those a row's `key` names, as
/// dascore's reads keep them: each patch under its own key, else its
/// position; every one under no key, which a file's one patch records.
pub fn keyed(found: &[Found], key: &str) -> Vec<usize> {
    let each = 0..found.len();
    each.filter(|&k| key.is_empty() || keeps(&found[k], k) == key)
        .collect()
}

/// One patch's record (`patch_record`).
fn patch(found: &Found, ordinal: usize, count: usize) -> Result<Patch> {
    let coords = found.patch.coords();
    let shape: Vec<i64> = found.patch.shape().iter().map(|&n| n as i64).collect();
    let mut defined = Vec::with_capacity(coords.entries.len());
    for entry in &coords.entries {
        let def = match &entry.coord {
            Held::Numeric(c) => Def::of_numeric(c, MAX_INDEX_RUNS)?,
            Held::Text(t) => Def::of_text(t, &t.store().descr()),
        };
        defined.push(Coord {
            name: entry.name.clone(),
            dims: entry.dims.join(","),
            dtype: def.dtype.as_deref().unwrap_or("").to_string(),
            def,
        });
    }
    // byte offsets are kept only where they describe the whole stored array
    let (mut data_offsets, mut data_chunk_rows) = (None, None);
    if let Named::Dataset(_, Some((layout, extent))) = &found.source
        && !layout.offsets.is_empty()
        && extent.iter().map(|&n| n as i64).eq(shape.iter().copied())
    {
        let offsets: Vec<String> = layout.offsets.iter().map(|x| x.to_string()).collect();
        data_offsets = Some(offsets.join(" "));
        data_chunk_rows = (layout.chunk_rows != 0).then_some(layout.chunk_rows);
    }
    let (attrs, complete, attr_dtypes) = typed(found.patch.attrs(), &found.attr_dtypes);
    Ok(Patch {
        key: key(&found.source, ordinal, count),
        dims: coords.dims.join(","),
        dtype: found.dtype.clone(),
        data_size: Some(shape.iter().product()),
        attrs,
        coords: defined,
        attrs_complete: complete,
        attr_dtypes,
        attr_defaults: None,
        data_offsets,
        data_chunk_rows,
    })
}

/// A patch's attrs typed as the index types them, whether they are all its
/// attrs hold (complete attrs whose every value the index holds as given,
/// or leaves out as unset), and the dtypes of its numbers as JSON, those
/// the read gave or else a Python number's. `PatchAttrs` declares no
/// defaults of its own, so none are recorded.
fn typed(attrs: &Attrs, given: &[(String, String)]) -> (Vec<Attr>, bool, Option<String>) {
    let base = crate::attrs::base_attrs();
    let own = |name: &str| base.iter().any(|(n, _)| *n == name);
    let mut complete = attrs.is_complete();
    let mut out = vec![];
    let mut dtypes: Vec<(String, &str)> = vec![];
    let dtype = |name: &str, python: &'static str| {
        let found = given.iter().find(|(n, _)| n == name);
        found.map_or(python, |(_, d)| d.as_str())
    };
    for (name, value) in attrs.iter() {
        match status(name) {
            Status::Ok => {}
            Status::Reserved => {
                complete = false;
                continue;
            }
            Status::Skip => {
                complete &= own(name) || name.starts_with('_');
                continue;
            }
        }
        // the ids are always recorded, unset ones as empty text
        let typed = match (name, value) {
            ("origin_id" | "data_id", Value::Str(id)) => {
                Some((Kind::Str, Typed::Str(id.to_string())))
            }
            _ => typed_value(value),
        };
        let Some((kind, typed)) = typed else {
            complete &= own(name) && missing(value);
            continue;
        };
        match value {
            Value::Int(i) => {
                complete &= (*i as f64) as i128 == *i as i128;
                dtypes.push((name.to_string(), dtype(name, "<i8")));
            }
            Value::Float(_) => dtypes.push((name.to_string(), dtype(name, "<f8"))),
            _ => {}
        }
        out.push(Attr {
            name: name.to_string(),
            kind,
            value: typed,
            units: None,
        });
    }
    let dtypes = (!dtypes.is_empty()).then(|| {
        let items: Vec<String> = dtypes
            .iter()
            .map(|(n, d)| format!("{}: {}", Json::str(n).compact(), Json::str(*d).compact()))
            .collect();
        format!("{{{}}}", items.join(", "))
    });
    (out, complete, dtypes)
}

/// A value as the index types it, None where it holds none: missing values
/// and lists are left out. Units are strings until L4, so no number carries
/// any.
fn typed_value(value: &Value) -> Option<(Kind, Typed)> {
    Some(match value {
        Value::Str(text) if !text.is_empty() => (Kind::Str, Typed::Str(text.to_string())),
        Value::Bool(b) => (Kind::Bool, Typed::Bool(*b)),
        Value::Int(i) => (Kind::Num, Typed::Num(*i as f64)),
        Value::Float(x) if !x.is_nan() => (Kind::Num, Typed::Num(*x)),
        Value::Time(t) if *t != NAT => (Kind::Time, Typed::Ticks(*t)),
        Value::Duration(t) if *t != NAT => (Kind::Dur, Typed::Ticks(*t)),
        _ => return None,
    })
}

/// `_is_missing`: None, NaN or NaT, or empty text.
fn missing(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Str(text) => text.is_empty(),
        Value::Float(x) => x.is_nan(),
        Value::Time(t) | Value::Duration(t) => *t == NAT,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn complete(entries: Vec<(&str, Value)>) -> Attrs {
        let entries = entries.into_iter().map(|(n, v)| (n.into(), v)).collect();
        Attrs::stated(entries, true)
    }

    #[test]
    fn attrs_are_typed_as_the_index_types_them() {
        let attrs = complete(vec![
            ("tag", "XX".into()),
            ("data_units", Value::Null),
            ("history", Value::List(vec![])),
            ("origin_id", "".into()),
            ("data_id", "d".into()),
            ("sample_rate", 100.0.into()),
            ("record_length", 512i64.into()),
            ("_private", 1i64.into()),
        ]);
        let given = [("record_length".to_string(), "<i2".to_string())];
        let (typed, complete, dtypes) = typed(&attrs, &given);
        let named: Vec<(&str, &Typed)> = typed.iter().map(|a| (&*a.name, &a.value)).collect();
        assert_eq!(
            named,
            [
                ("tag", &Typed::Str("XX".into())),
                ("origin_id", &Typed::Str("".into())),
                ("data_id", &Typed::Str("d".into())),
                ("sample_rate", &Typed::Num(100.0)),
                ("record_length", &Typed::Num(512.0)),
            ]
        );
        assert!(complete);
        assert_eq!(
            dtypes.as_deref(),
            Some(r#"{"sample_rate": "<f8", "record_length": "<i2"}"#)
        );
    }

    #[test]
    fn what_the_index_cannot_hold_leaves_the_attrs_incomplete() {
        let cases = [
            ("big", Value::Int((1 << 53) + 1)),
            ("listed", Value::List(vec!["a".into()])),
            ("blank", "".into()),
            ("dtype", "float32".into()),
            ("coords", Value::Null),
        ];
        for (name, value) in cases {
            let attrs = complete(vec![(name, value)]);
            assert!(!typed(&attrs, &[]).1, "{name}");
        }
        let raw: Attrs = [("tag", "a")].into_iter().collect();
        assert!(!typed(&raw, &[]).1);
    }

    #[test]
    fn only_proven_formats_settle() {
        assert!(settles("MSEED") && settles("H5Simple"));
        assert!(!settles("SEGY") && !settles("PRODML"));
    }

    #[test]
    fn keys_are_recorded_as_a_scan_records_them() {
        let named = |k: &str| Named::Key(k.into());
        assert_eq!(key(&named("v2:XX"), 0, 1), "");
        assert_eq!(key(&Named::Dataset("/data".into(), None), 0, 1), "/data");
        assert_eq!(key(&Named::Nothing, 2, 3), "2");
        assert_eq!(key(&named("v2:XX"), 2, 3), "v2:XX");
    }
}
