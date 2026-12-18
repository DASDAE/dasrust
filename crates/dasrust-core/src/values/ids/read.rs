//! The ids a read gives each patch it finds in a file: dascore's
//! `_stamp_source_ids`, with the `origin_id_for`, `derive` and
//! `read_operation_id` it is made of.

use super::{Json, h};

/// The `max_shift` a read's id assumes when it names none (dascore's
/// config default).
const DEFAULT_MAX_SHIFT: f64 = 0.2;

/// What a `snap` option names, as `_snap_names` reads it: every dimension,
/// or these names, sorted and each once.
#[derive(Clone, Debug, PartialEq)]
pub enum SnapNames {
    All,
    Names(Vec<String>),
}

impl SnapNames {
    /// The names given, sorted and each once.
    pub fn of(names: impl IntoIterator<Item = String>) -> SnapNames {
        let mut names: Vec<String> = names.into_iter().collect();
        names.sort();
        names.dedup();
        SnapNames::Names(names)
    }

    /// The names a stored `_snapped_dims` text lists, empty parts left out.
    pub fn listed(text: &str) -> SnapNames {
        SnapNames::of(text.split(',').filter(|x| !x.is_empty()).map(String::from))
    }

    fn any(&self) -> bool {
        match self {
            SnapNames::All => true,
            SnapNames::Names(n) => !n.is_empty(),
        }
    }

    /// `names or False`, as `encode` spells it.
    fn json(&self) -> Json {
        let flag = |b| Json::Dict(vec![("$bool".into(), Json::Bool(b))]);
        match self {
            SnapNames::All => flag(true),
            SnapNames::Names(n) if n.is_empty() => flag(false),
            SnapNames::Names(n) => Json::List(n.iter().cloned().map(Json::Str).collect()),
        }
    }
}

/// `operation_id(name, params)`.
fn operation_id(name: &str, params: Vec<(String, Json)>) -> String {
    let payload = vec![
        ("name".to_string(), Json::str(name)),
        ("version".to_string(), Json::str("1.0")),
        ("params".to_string(), Json::Dict(params)),
    ];
    h("operation", Json::Dict(payload))
}

/// `read_operation_id(snap, default)` under `max_shift`: the id of decoding
/// a file other than its format does by default, or None.
pub fn read_operation(snap: &SnapNames, default: &SnapNames, max_shift: f64) -> Option<String> {
    let mut options = vec![];
    if snap != default {
        options.push(("snap".to_string(), snap.json()));
    }
    if snap.any() && max_shift != DEFAULT_MAX_SHIFT {
        options.push(("max_shift".to_string(), Json::Float(max_shift)));
    }
    (!options.is_empty()).then(|| operation_id("Read", options))
}

/// `derive(inputs, operation)`: the data id of an operation's one result.
pub fn derive(inputs: &[&str], operation: &str) -> String {
    let inputs = inputs.iter().map(|x| Json::str(*x)).collect();
    h(
        "derived",
        Json::List(vec![Json::List(inputs), Json::str(operation)]),
    )
}

/// What a stored patch is: its reader, the canonical path, size and mtime
/// of its file, and its key there (its ordinal where it has none).
pub struct Origin<'a> {
    pub format: &'a str,
    pub version: &'a str,
    pub path: &'a str,
    pub key: &'a str,
    pub ordinal: usize,
    pub size_bytes: Option<i64>,
    pub mtime_ns: Option<i64>,
}

/// `origin_id_for`.
pub fn origin_id(origin: &Origin<'_>) -> String {
    let maybe = |x: Option<i64>| x.map_or(Json::Null, |x| Json::Int(x.into()));
    let key = match origin.key {
        "" => Json::Int(origin.ordinal as i128),
        key => Json::str(key),
    };
    let payload = vec![
        ("format".to_string(), Json::str(origin.format)),
        ("version".to_string(), Json::str(origin.version)),
        ("path".to_string(), Json::str(origin.path)),
        ("key".to_string(), key),
        ("size_bytes".to_string(), maybe(origin.size_bytes)),
        ("mtime_ns".to_string(), maybe(origin.mtime_ns)),
    ];
    h("origin", Json::Dict(payload))
}

/// A patch's two ids.
#[derive(Clone, Debug, PartialEq)]
pub struct Ids {
    pub origin_id: String,
    pub data_id: String,
}

/// The ids `_stamp_source_ids` gives a patch: an origin id its file stores
/// wins, with the data id the file states beside it; else both are the
/// derived origin id. A `decode` other than the format's default derives
/// the data id from it.
pub fn stamp(origin: &Origin<'_>, stored: &str, stated: &str, decode: Option<&str>) -> Ids {
    let derived = match stored {
        "" => origin_id(origin),
        stored => stored.to_string(),
    };
    let data_id = match (stored, stated) {
        ("", _) | (_, "") => derived.clone(),
        (_, stated) => stated.to_string(),
    };
    let data_id = match decode {
        Some(op) => derive(&[&data_id], op),
        None => data_id,
    };
    Ids {
        origin_id: derived,
        data_id,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Each expected id is dascore's, at the pin, for the same input.
    #[test]
    fn origin_ids() {
        let origin = Origin {
            format: "DASDAE",
            version: "1",
            path: "/data/a.h5",
            key: "",
            ordinal: 0,
            size_bytes: Some(1024),
            mtime_ns: Some(1_700_000_000_000_000_000),
        };
        assert_eq!(origin_id(&origin), "f19e4fb28f8c4c846ebbdf44300b250b");
        let keyed = Origin {
            key: "patch_1",
            size_bytes: None,
            mtime_ns: None,
            ..origin
        };
        assert_eq!(origin_id(&keyed), "565defd40e34821eecd040dbd5f11d54");
    }

    #[test]
    fn read_operations() {
        let all = SnapNames::All;
        let none = SnapNames::of([]);
        let time = SnapNames::of(["time".to_string(), "time".to_string()]);
        assert_eq!(read_operation(&all, &all, DEFAULT_MAX_SHIFT), None);
        assert_eq!(
            read_operation(&none, &all, DEFAULT_MAX_SHIFT).as_deref(),
            Some("bfad7b19e179f157cc1fd196d76b2616")
        );
        assert_eq!(
            read_operation(&time, &all, 0.3).as_deref(),
            Some("0b4d714d574954542698a00dc4ccc1cf")
        );
        assert_eq!(read_operation(&none, &none, 0.3), None);
        // snap=True where the format's default snaps nothing
        assert_eq!(
            read_operation(&all, &none, DEFAULT_MAX_SHIFT).as_deref(),
            Some("ea362aac0ae0a77e091716431b100207")
        );
        assert_eq!(
            read_operation(&all, &none, 0.3).as_deref(),
            Some("9d5b5c6fc98432ca2d53362d027e2064")
        );
        assert_eq!(derive(&["abc"], "def"), "4d262289744c972a140e102b86e3c101");
    }
}
