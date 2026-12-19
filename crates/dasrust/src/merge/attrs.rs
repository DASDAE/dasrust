//! A merge's attrs, as `combine_patch_attrs` combines its members' under
//! `conflict="raise"`: every attr but the ids, history and private ones
//! must hold one value across the members, an empty one (null, NaN, NaT,
//! "") equal only to another; the first member's history is carried; the
//! ids are the merge's own.

use std::sync::Arc;

use dasrust_core::error::{Error as CoreError, Kind};
use dasrust_core::values::text::py_list;

use crate::attrs::{Attrs, Value};
use crate::error::Result;
use crate::ids;
use crate::patch::{null, values_equal};
use crate::read::base_attrs;

/// The ids and the names they had before, which a merge stamps anew
/// (`_DROPPED_IDS`).
const IDS: [&str; 4] = ["origin_id", "data_id", "patch_id", "processing_id"];

/// What records how the members were made, never compared: the first
/// member's is carried (`MERGE_EXEMPT_ATTRS`).
const EXEMPT: [&str; 2] = ["history", "segy_text_header"];

/// The attrs of members merged along `dim`, each laid from its offset in
/// the result, as dascore's validated attrs lay them out; complete where
/// every member's are, as nothing here validates the rest.
pub(crate) fn combined(members: &[&Attrs], dim: &str, offsets: &[usize]) -> Result<Attrs> {
    let first = members[0];
    let compared = |attrs: &Attrs| -> Vec<(Arc<str>, Value)> {
        let skipped =
            |name: &str| name.starts_with('_') || IDS.contains(&name) || EXEMPT.contains(&name);
        (attrs.iter())
            .filter(|(name, _)| !skipped(name))
            .map(|(name, value)| (Arc::from(name), value.clone()))
            .collect()
    };
    let held: Vec<Vec<(Arc<str>, Value)>> = members.iter().map(|a| compared(a)).collect();
    let value = |k: usize, name: &str| {
        let found = held[k].iter().find(|(n, _)| &**n == name).map(|(_, v)| v);
        found.filter(|v| !missing(v))
    };
    let mut kept: Vec<(Arc<str>, Value)> = vec![];
    let mut conflicts: Vec<Arc<str>> = vec![];
    for name in names(&held) {
        let agreed = (1..members.len()).all(|k| match (value(0, &name), value(k, &name)) {
            (Some(a), Some(b)) => values_equal(a, b),
            (a, b) => a.is_none() && b.is_none(),
        });
        match (agreed, value(0, &name)) {
            (false, _) => conflicts.push(name),
            (true, Some(v)) => kept.push((name, v.clone())),
            (true, None) => {}
        }
    }
    if !conflicts.is_empty() {
        let message = format!(
            "Cannot merge models, the following non-dim attrs hold conflicting values: {}. \
             Consider setting the `conflict` argument for more flexibility in merging unequal \
             attributes.",
            py_list(&conflicts)
        );
        return Err(CoreError::text(Kind::AttributeMerge, message).into());
    }
    for name in EXEMPT {
        if let Some(v) = first.get(name).filter(|v| !is_default(name, v)) {
            kept.push((Arc::from(name), v.clone()));
        }
    }
    kept.push(("origin_id".into(), Value::from(origin(members))));
    kept.push(("data_id".into(), Value::from(data(members, dim, offsets))));
    let complete = members.iter().all(|a| a.is_complete());
    Ok(Attrs::stated(validated(kept), complete))
}

/// The names the members compare, in the order first met, a field holding
/// its default left out, as `model_dump(exclude_defaults=True)` leaves it.
fn names(held: &[Vec<(Arc<str>, Value)>]) -> Vec<Arc<str>> {
    let mut out: Vec<Arc<str>> = vec![];
    for (name, value) in held.iter().flatten() {
        if !is_default(name, value) && !out.contains(name) {
            out.push(name.clone());
        }
    }
    out
}

/// `PatchAttrs(**kept)`: its own fields in order, each kept or its
/// default, then the rest in the order kept.
fn validated(kept: Vec<(Arc<str>, Value)>) -> Vec<(Arc<str>, Value)> {
    let base = base_attrs();
    let own = |name: &str| base.iter().any(|(n, _)| *n == name);
    let mut out: Vec<(Arc<str>, Value)> = (base.iter())
        .map(|(name, default)| {
            let value = kept.iter().find(|(n, _)| &**n == *name).map(|(_, v)| v);
            (Arc::from(*name), value.unwrap_or(default).clone())
        })
        .collect();
    out.extend(kept.into_iter().filter(|(name, _)| !own(name)));
    out
}

/// Whether a value is one of `PatchAttrs`' defaults for its field.
fn is_default(name: &str, value: &Value) -> bool {
    base_attrs()
        .iter()
        .any(|(n, default)| *n == name && default == value)
}

/// An attr nobody recorded (`_is_missing`): null, NaN, NaT, or "".
fn missing(value: &Value) -> bool {
    null(value) || matches!(value, Value::Str(s) if s.is_empty())
}

/// The members' origins folded (`fold_origin_ids`).
fn origin(members: &[&Attrs]) -> String {
    let origins: Vec<&str> = members.iter().map(|a| text(a, "origin_id")).collect();
    ids::folded(&origins)
}

/// The merge's data id, derived from each member's (`result_ids`); empty
/// where a member names no data, which dascore gives a random one.
fn data(members: &[&Attrs], dim: &str, offsets: &[usize]) -> String {
    let parents: Vec<&str> = members.iter().map(|a| text(a, "data_id")).collect();
    if parents.iter().any(|p| p.is_empty()) {
        return String::new();
    }
    ids::merged(&parents, dim, offsets)
}

/// An attr's text, empty where it holds none.
fn text<'a>(attrs: &'a Attrs, name: &str) -> &'a str {
    match attrs.get(name) {
        Some(Value::Str(s)) => s,
        _ => "",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn attrs(entries: &[(&str, Value)]) -> Attrs {
        entries.iter().cloned().collect()
    }

    #[test]
    fn empty_values_agree_and_are_left_out() {
        let a = attrs(&[("tag", "".into()), ("gain", Value::Float(f64::NAN))]);
        let b = attrs(&[("tag", Value::Null), ("gain", Value::Null)]);
        let out = combined(&[&a, &b], "time", &[0, 3]).unwrap();
        let names: Vec<&str> = out.iter().map(|(n, _)| n).collect();
        let fields: Vec<&str> = base_attrs().iter().map(|(n, _)| *n).collect();
        assert_eq!(names, fields);
    }

    #[test]
    fn conflicts_are_named_in_the_order_met() {
        let a = attrs(&[("station", "A".into()), ("tag", "x".into())]);
        let b = attrs(&[("tag", "y".into()), ("station", "B".into())]);
        let Err(crate::Error::Core(e)) = combined(&[&a, &b], "time", &[0, 3]) else {
            panic!("a conflict");
        };
        assert_eq!(e.kind(), Kind::AttributeMerge);
        assert!(
            e.message().contains("['station', 'tag']"),
            "{}",
            e.message()
        );
    }

    #[test]
    fn the_first_history_is_carried_and_ids_are_the_merges() {
        let a = attrs(&[
            ("history", Value::List(vec!["a".into()])),
            ("data_id", "1".into()),
            ("origin_id", "o".into()),
        ]);
        let b = attrs(&[
            ("history", Value::List(vec![])),
            ("data_id", "2".into()),
            ("origin_id", "o".into()),
        ]);
        let out = combined(&[&a, &b], "time", &[0, 3]).unwrap();
        assert_eq!(out.get("history"), a.get("history"));
        assert_eq!(out.get("origin_id"), Some(&Value::from("o")));
        let swapped = combined(&[&b, &a], "time", &[0, 3]).unwrap();
        assert_ne!(out.get("data_id"), swapped.get("data_id"));
        assert!(!out.is_complete());
    }

    #[test]
    fn a_member_naming_no_data_leaves_the_merge_none() {
        let a = attrs(&[("data_id", "1".into())]);
        let b = attrs(&[("data_id", "".into())]);
        let out = combined(&[&a, &b], "time", &[0, 3]).unwrap();
        assert_eq!(out.get("data_id"), Some(&Value::from("")));
    }
}
