//! The data id an operation stamps on the patch it makes, as dascore
//! stamps it (`dascore.utils.identity`): a window of an array is named from
//! the array's id and the window, anything else is derived from its input's
//! id and the operation's. Attrs holding no data id are left without one,
//! where dascore gives a random one. Marked to move into the core with
//! select (`manager::query`).

use dasrust_core::coords::string::StringCoord;
#[cfg(feature = "spool")]
use dasrust_core::plan::output::Conflict;
use dasrust_core::units::{self, num::Num};
use dasrust_core::values::Column;
use dasrust_core::values::ids::hash_array;
use dasrust_core::values::ids::read::derive;
use dasrust_core::values::ids::{Json, h};

use crate::attrs::{Attrs, Value};
use crate::coords::{Labels, column};
use crate::select::{End, Query, Samples};

/// The attrs with the data id `id` makes of theirs, as they are where they
/// hold none.
pub(crate) fn restamped(attrs: &Attrs, id: impl FnOnce(&str) -> String) -> Attrs {
    match attrs.get("data_id") {
        Some(Value::Str(base)) if !base.is_empty() => attrs.stamped(id(base)),
        _ => attrs.clone(),
    }
}

/// `window_data_id(base, windows, extent)`: the id of the samples a
/// `start..stop` on each axis takes of an array of `extent`.
pub(crate) fn window(base: &str, windows: &[(usize, usize)], extent: &[usize]) -> String {
    let whole = windows.iter().zip(extent).all(|(&w, &n)| w == (0, n));
    if windows.is_empty() || whole {
        return base.to_string();
    }
    let int = |n: usize| Json::Int(n as i128);
    let windows = (windows.iter())
        .map(|&(start, stop)| Json::List(vec![int(start), int(stop)]))
        .collect();
    h(
        "window",
        Json::List(vec![Json::str(base), Json::List(windows)]),
    )
}

/// `derive([base], operation)`: the id of what an operation made of one
/// array.
pub(crate) fn derived(base: &str, operation: &str) -> String {
    derive(&[base], operation)
}

/// The id of `select(**queries)`, each query spelled as a Python caller
/// spells it: a range as a tuple, an open end as None.
pub(crate) fn select_operation(queries: &[(&str, Query)]) -> String {
    let params = (queries.iter())
        .map(|(name, query)| (name.to_string(), query_json(query)))
        .collect();
    versioned("select", "1.1", params)
}

/// The id of `select(samples=True, **queries)`, a range spelled as a
/// tuple and one sample as an int.
pub(crate) fn iselect_operation(queries: &[(&str, Samples)]) -> String {
    let end = |e: Option<i64>| e.map_or(Json::Null, |i| Json::Int(i.into()));
    let samples = |s: &Samples| match s {
        Samples::Range(start, stop) => Json::List(vec![end(*start), end(*stop)]),
        Samples::At(index) => Json::Int((*index).into()),
        Samples::Positions(at) => column_json(&Column::i64s(at.clone())),
    };
    let mut params: Vec<(String, Json)> = (queries.iter())
        .map(|(name, s)| (name.to_string(), samples(s)))
        .collect();
    params.push(("samples".into(), tagged("$bool", Json::Bool(true))));
    versioned("select", "1.1", params)
}

/// The id of `transpose(*dims)`, `...` standing for the dimensions not
/// named; none given is its default.
pub(crate) fn transpose_operation(dims: &[&str]) -> String {
    let dim = |d: &&str| match *d {
        "..." => tagged("$ellipsis", Json::Bool(true)),
        name => Json::str(name),
    };
    let params = match dims {
        [] => vec![],
        dims => vec![("dims".into(), Json::List(dims.iter().map(dim).collect()))],
    };
    operation("transpose", params)
}

/// The id of `update_attrs(**params)`, the data's units the quantity
/// dascore reads of them.
pub(crate) fn update_operation(params: &[(String, Value)]) -> String {
    let json = |name: &str, value: &Value| match (name, value) {
        ("data_units", Value::Str(text)) => quantity_json(text),
        (_, value) => value_json(value),
    };
    let params = (params.iter())
        .map(|(name, v)| (name.clone(), json(name, v)))
        .collect();
    operation("update_attrs", params)
}

/// A unit string as the quantity it reads as, empty text none, and as text
/// where the units core leaves it to pint.
fn quantity_json(text: &str) -> Json {
    let (magnitude, units) = match units::encoded(text) {
        Some(Some(read)) => read,
        Some(None) => return Json::Null,
        None => return Json::str(text),
    };
    let pair = vec![num_json(magnitude), Json::str(&units)];
    tagged("$quantity", Json::List(pair))
}

/// The data id of a merge of the arrays `parents` names along `dim`, each
/// from its offset in the result (`derive` of `merge_operation(
/// merge_layout(dim, offsets, conflict))`). The policy is part of what was
/// done where it settles what members disagree on.
#[cfg(feature = "spool")]
pub(crate) fn merged(parents: &[&str], dim: &str, offsets: &[usize], conflict: Conflict) -> String {
    let offsets = offsets.iter().map(|&n| Json::Int(n as i128)).collect();
    let mut params = vec![
        ("dim".to_string(), Json::str(dim)),
        ("offsets".to_string(), Json::List(offsets)),
    ];
    if conflict != Conflict::Raise {
        params.push(("conflict".to_string(), Json::str(conflict.name())));
    }
    derive(parents, &operation("Merge", params))
}

/// The data id of a concatenation of the arrays `parents` names along `dim`,
/// at most `count` of them to an output.
#[cfg(feature = "spool")]
pub(crate) fn concatenated(
    parents: &[&str],
    (dim, count): (&str, Option<usize>),
    conflict: Conflict,
) -> String {
    let count = count.map_or(Json::Null, |n| Json::Int(n as i128));
    let asked = Json::List(vec![Json::str(dim), count]);
    let params = vec![
        ("arguments".to_string(), Json::List(vec![asked])),
        ("conflict".to_string(), Json::str(conflict.name())),
    ];
    derive(parents, &operation("Concatenate", params))
}

/// The id of putting `dim`'s labels on a grid (`_regridded`): its dtype,
/// its units' quantity (`grid_quantity`), which the caller has read, and
/// what tells the labels, their coordinate's id or `label_block`s of them.
#[cfg(feature = "spool")]
pub(crate) fn regrid_operation(dim: &str, (dtype, units): (&str, Json), labels: Json) -> String {
    let params = vec![
        ("dim".to_string(), Json::str(dim)),
        ("dtype".to_string(), Json::str(dtype)),
        ("units".to_string(), units),
        ("labels".to_string(), labels),
    ];
    operation("Regrid", params)
}

/// A grid's unit string as `encode` spells the quantity dascore's grid
/// holds, which a stretch's grid reads again from dascore's spelling of
/// the units (`get_quantity(get_quantity_str(...))`): "m/m", spelled
/// "dimensionless", is `[1, ""]`; "10 s", spelled "10 second", is `[10,
/// "s"]`, a number before units of magnitude one keeping its type, or a
/// float where the units' is. None where the core cannot say: units it
/// leaves to pint, such as "km/2", or a number before units whose spelling
/// would not read back as them.
#[cfg(feature = "spool")]
pub(crate) fn grid_quantity(text: &str) -> Option<Json> {
    if let Some(spelled) = units::spelled(text) {
        return Some(spelled.map_or(Json::Null, |s| quantity_json(&s)));
    }
    let (number, rest) = text.split_once(' ')?;
    let number = literal(number)?;
    let Some(Some(spelled)) = units::spelled(rest) else {
        return None;
    };
    let Some(Some((one, symbols))) =
        units::encoded(rest).filter(|_| units::identical(&spelled, rest))
    else {
        return None;
    };
    let magnitude = num_json(number.mul(one)?);
    Some(tagged(
        "$quantity",
        Json::List(vec![magnitude, Json::str(&symbols)]),
    ))
}

/// A number as Python reads its literal: digits an int, a decimal or an
/// exponent a float.
#[cfg(feature = "spool")]
fn literal(text: &str) -> Option<Num> {
    let plain = text.starts_with(|c: char| c.is_ascii_digit() || c == '.')
        && text
            .chars()
            .all(|c| c.is_ascii_digit() || ".eE+-".contains(c));
    if !plain {
        return None;
    }
    match text.parse::<i128>() {
        Ok(n) => Some(Num::Int(n)),
        Err(_) => text.parse::<f64>().ok().map(Num::Float),
    }
}

/// One block of a grid's labels, of dtype `descr` and `bytes`: an array
/// `encode` spells by its hash, encoded again among the params, where its
/// tag is a key, so spelled as a pair.
#[cfg(feature = "spool")]
pub(crate) fn label_block(descr: &str, n: usize, bytes: &[u8]) -> Json {
    let pair = Json::List(vec![Json::str("$array"), array_json(descr, n, bytes)]);
    tagged("$dict", Json::List(vec![pair]))
}

/// An array of one axis as `encode` spells it under its tag: its dtype,
/// its shape and the hash of its bytes.
pub(crate) fn array_json(descr: &str, n: usize, bytes: &[u8]) -> Json {
    Json::Dict(vec![
        ("dtype".to_string(), Json::str(descr)),
        ("shape".to_string(), Json::List(vec![Json::Int(n as i128)])),
        (
            "hash".to_string(),
            Json::str(hash_array(Json::str(descr), &[n], bytes)),
        ),
    ])
}

/// `operation_id(name, params)`, the params a dict: a name given twice
/// holds its last value, as a call's keywords would.
fn operation(name: &str, given: Vec<(String, Json)>) -> String {
    versioned(name, "1.0", given)
}

/// `operation_id(name, params, version)`.
pub(crate) fn versioned(name: &str, version: &str, given: Vec<(String, Json)>) -> String {
    let mut params: Vec<(String, Json)> = vec![];
    for (key, value) in given {
        match params.iter_mut().find(|(k, _)| *k == key) {
            Some(held) => held.1 = value,
            None => params.push((key, value)),
        }
    }
    let payload = vec![
        ("name".to_string(), Json::str(name)),
        ("version".to_string(), Json::str(version)),
        ("params".to_string(), Json::Dict(params)),
    ];
    h("operation", Json::Dict(payload))
}

/// A value under one of `encode`'s tags.
pub(crate) fn tagged(tag: &str, value: Json) -> Json {
    Json::Dict(vec![(tag.into(), value)])
}

/// A magnitude as `encode` spells it.
pub(crate) fn num_json(n: Num) -> Json {
    match n {
        Num::Int(n) => Json::Int(n),
        Num::Float(x) => float_json(x),
    }
}

/// A float as `encode` spells it: tagged where JSON cannot.
fn float_json(x: f64) -> Json {
    match x {
        x if x.is_nan() => tagged("$float", Json::str("nan")),
        x if x.is_infinite() => tagged("$float", Json::str(if x > 0.0 { "inf" } else { "-inf" })),
        x => Json::Float(x),
    }
}

fn query_json(query: &Query) -> Json {
    let end = |e: End| match e {
        End::Open => Json::Null,
        End::Time(ns) => tagged("$datetime64", Json::Int(ns.into())),
        End::Duration(ns) => tagged("$timedelta64", Json::Int(ns.into())),
        End::Int(i) => Json::Int(i.into()),
        End::Float(x) => float_json(x),
    };
    match query {
        Query::Range(r) => Json::List(vec![end(r.start), end(r.stop)]),
        // a label a Python caller could not pass as a str, which would be
        // read as a glob, is passed as the glob of it alone
        Query::Equal(label) => Json::str(literal_glob(label)),
        // a pattern dascore reads otherwise is under a tag of its own:
        // dascore's ids hold no `$` key but its tags
        Query::Glob(label) if unix_only(label) => tagged("$glob", Json::str(label.as_str())),
        Query::Glob(label) => Json::str(label.as_str()),
        Query::In(labels) | Query::Labels(Labels::Text(labels))
            if labels.iter().any(|l| unix_only(l)) =>
        {
            tagged("$glob", texts(labels))
        }
        Query::In(labels) => texts(labels),
        Query::Labels(Labels::Text(labels)) => {
            let held = StringCoord::of_labels(labels);
            let (store, n) = (held.store(), labels.len());
            tagged("$array", array_json(&store.descr(), n, store.bytes()))
        }
        Query::Value(value) => value_json(value),
        Query::Labels(Labels::Bool(mask)) => {
            let bytes: Vec<u8> = mask.iter().map(|&b| b.into()).collect();
            tagged("$array", array_json("|b1", mask.len(), &bytes))
        }
        Query::Labels(labels) => column_json(&column(labels).expect("labels of numbers")),
    }
}

/// An array of numbers or times as `encode` spells it.
pub(crate) fn column_json(labels: &Column) -> Json {
    let descr = labels.dtype().descr(false);
    let held = array_json(&descr, labels.len(), &labels.to_bytes());
    tagged("$array", held)
}

/// Whether a pattern may hold a `[!...]`, which SQLite, and so dascore,
/// reads as a set holding `!`.
fn unix_only(pattern: &str) -> bool {
    pattern.contains("[!")
}

/// The glob that matches this text alone, each character of a glob's in a
/// set of its own.
fn literal_glob(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '*' | '?' | '[' => out.extend(['[', c, ']']),
            c => out.push(c),
        }
    }
    out
}

fn texts(labels: &[String]) -> Json {
    Json::List(labels.iter().map(|l| Json::str(l.as_str())).collect())
}

fn value_json(value: &Value) -> Json {
    match value {
        Value::Null => Json::Null,
        Value::Bool(b) => tagged("$bool", Json::Bool(*b)),
        Value::Int(i) => Json::Int((*i).into()),
        Value::Float(x) => float_json(*x),
        Value::Str(s) => Json::str(&**s),
        Value::Time(ns) => tagged("$datetime64", Json::Int((*ns).into())),
        Value::Duration(ns) => tagged("$timedelta64", Json::Int((*ns).into())),
        Value::List(items) => Json::List(items.iter().map(value_json).collect()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::select::Range;

    #[test]
    fn a_window_of_the_whole_array_is_the_array() {
        assert_eq!(window("a", &[(0, 3)], &[3]), "a");
        assert_eq!(window("a", &[], &[]), "a");
        assert_ne!(window("a", &[(0, 2)], &[3]), "a");
        assert_ne!(window("a", &[(0, 2)], &[3]), window("a", &[(1, 3)], &[3]));
    }

    #[test]
    fn attrs_without_a_data_id_keep_none() {
        let attrs: Attrs = [("tag", "a")].into_iter().collect();
        let out = restamped(&attrs, |_| unreachable!("no id to derive from"));
        assert_eq!(out, attrs);
    }

    #[test]
    fn a_stamp_keeps_the_attrs_place_and_the_rest() {
        let attrs: Attrs = [("data_id", "a"), ("tag", "t")].into_iter().collect();
        let out = restamped(&attrs, |base| format!("{base}!"));
        let names: Vec<&str> = out.iter().map(|(n, _)| n).collect();
        assert_eq!(names, ["data_id", "tag"]);
        assert_eq!(out.get("data_id"), Some(&Value::from("a!")));
    }

    #[test]
    fn a_name_given_twice_is_its_last_query() {
        let range = |a, z| Query::Range(Range::new(End::Int(a), End::Int(z)));
        let twice = [("time", range(0, 2)), ("time", range(1, 3))];
        assert_eq!(select_operation(&twice), select_operation(&twice[1..]));
        let twice = [("time", Samples::At(0)), ("time", Samples::At(1))];
        assert_eq!(iselect_operation(&twice), iselect_operation(&twice[1..]));
    }

    #[test]
    fn text_is_spelled_as_dascore_reads_it_alike() {
        let id = |query: Query| select_operation(&[("station", query)]);
        let label = || Query::Equal("A*".into());
        let listed = |labels: &[&str]| Query::In(labels.iter().map(|&l| l.into()).collect());
        assert_ne!(id(label()), id(Query::Glob("A*".into())));
        assert_eq!(id(Query::Equal("A".into())), id(Query::Glob("A".into())));
        assert_eq!(
            query_json(&Query::Equal("A*[1]?".into())),
            Json::str("A[*][[]1][?]")
        );
        // a list is dascore's list, but for what dascore reads otherwise
        let text = |labels: &[&str]| Json::List(labels.iter().map(|&l| Json::str(l)).collect());
        assert_eq!(query_json(&listed(&["A", "B*"])), text(&["A", "B*"]));
        assert_ne!(id(label()), id(listed(&["A*"])));
        let globs = tagged("$glob", text(&["A", "[!B]"]));
        assert_eq!(query_json(&listed(&["A", "[!B]"])), globs);
        let array = Query::Labels(Labels::Text(vec!["A".into(), "[!B]".into()]));
        assert_eq!(query_json(&array), globs);
        let glob = Query::Glob("[!B]".into());
        assert_eq!(query_json(&glob), tagged("$glob", Json::str("[!B]")));
    }

    #[test]
    fn floats_json_cannot_spell_are_tagged() {
        assert_eq!(float_json(f64::NAN), tagged("$float", Json::str("nan")));
        assert_eq!(
            float_json(-f64::INFINITY),
            tagged("$float", Json::str("-inf"))
        );
        assert_eq!(float_json(0.5), Json::Float(0.5));
    }
}
