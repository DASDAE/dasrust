//! A merge's attrs, as `combine_patch_attrs` combines its members': an
//! attr that holds one value across them is carried, an empty one (null,
//! NaN, NaT, "") equal only to another, and `conflict` settles one that
//! does not. The ids, history and private ones are not compared: the first
//! member's history is carried, the ids are the merge's own, and of the
//! private ones stays what `dft` noted, where all members hold it alike.

use std::sync::Arc;

use dasrust_core::error::{Error as CoreError, Kind};
use dasrust_core::plan::output::Conflict;
use dasrust_core::values::ids::folded;
use dasrust_core::values::text::py_list;

use crate::attrs::{Attrs, REAL_AFTER, Value, base_attrs};
use crate::error::Result;
use crate::ids;
use crate::patch::{Patch, null, values_equal};

/// The ids and the names they had before, which a merge stamps anew
/// (`_DROPPED_IDS`).
const IDS: [&str; 4] = ["origin_id", "data_id", "patch_id", "processing_id"];

/// What records how the members were made, never compared: the first
/// member's is carried (`MERGE_EXEMPT_ATTRS`).
const EXEMPT: [&str; 2] = ["history", "segy_text_header"];

/// The attrs of members merged along `dim`, each laid from its offset in
/// the result, as dascore's validated attrs lay them out; complete where
/// every member's are, as nothing here validates the rest.
pub(crate) fn combined(
    members: &[&Attrs],
    dim: &str,
    offsets: &[usize],
    conflict: Conflict,
) -> Result<Attrs> {
    settled(members, conflict, |parents| {
        ids::merged(parents, dim, offsets, conflict)
    })
}

/// `combined`, the data id what `id` derives from the members'.
pub(crate) fn settled(
    members: &[&Attrs],
    conflict: Conflict,
    id: impl FnOnce(&[&str]) -> String,
) -> Result<Attrs> {
    let base = base_attrs();
    let default = |name: &str, value: &Value| base.iter().any(|(n, d)| *n == name && d == value);
    let skipped =
        |name: &str| name.starts_with('_') || IDS.contains(&name) || EXEMPT.contains(&name);
    let held: Vec<Vec<(&str, &Value)>> = (members.iter())
        .map(|a| a.iter().filter(|(name, _)| !skipped(name)).collect())
        .collect();
    let value = |k: usize, name: &str| {
        let found = held[k].iter().find(|(n, _)| *n == name).map(|(_, v)| *v);
        found.filter(|v| !missing(v))
    };
    // the names in the order first met, a field holding its default left
    // out, as `model_dump(exclude_defaults=True)` leaves it
    let mut names: Vec<&str> = vec![];
    for &(name, v) in held.iter().flatten() {
        if !default(name, v) && !names.contains(&name) {
            names.push(name);
        }
    }
    let mut kept: Vec<(&str, Value)> = vec![];
    let mut conflicts: Vec<&str> = vec![];
    for name in names {
        let agreed = (1..members.len()).all(|k| match (value(0, name), value(k, name)) {
            (Some(a), Some(b)) => values_equal(a, b),
            (a, b) => a.is_none() && b.is_none(),
        });
        match (agreed || conflict == Conflict::KeepFirst, value(0, name)) {
            (false, _) => conflicts.push(name),
            (true, Some(v)) => kept.push((name, v.clone())),
            (true, None) => {}
        }
    }
    if !conflicts.is_empty() && conflict == Conflict::Raise {
        let message = format!(
            "Cannot merge patches that hold conflicting values of the attrs {}. Merge under the \
             conflict policy \"drop\" or \"keep_first\" to allow them.",
            py_list(&conflicts)
        );
        return Err(CoreError::text(Kind::AttributeMerge, message).into());
    }
    let first = members[0];
    for name in EXEMPT {
        if let Some(v) = first.get(name).filter(|v| !default(name, v)) {
            kept.push((name, v.clone()));
        }
    }
    kept.push(("origin_id", Value::from(origin(members))));
    kept.push(("data_id", Value::from(data(members, id))));
    let noted = |name: &str| name.starts_with("_dft_") || name.starts_with("_pre_dft_");
    for (name, v) in first.iter().filter(|(name, _)| noted(name)) {
        if members.iter().all(|a| a.get(name) == Some(v)) {
            kept.push((name, v.clone()));
        }
    }
    // half of the spectrum of complex samples has no inverse, though one
    // member's alone were complex
    let complex = (members.iter()).any(|a| a.get(REAL_AFTER) == Some(&Value::Null));
    if complex && !kept.iter().any(|(name, _)| *name == REAL_AFTER) {
        kept.push((REAL_AFTER, Value::Null));
    }
    let complete = members.iter().all(|a| a.is_complete());
    Ok(Attrs::stated(validated(&base, kept), complete))
}

/// `PatchAttrs(**kept)`: its own fields in order, each kept or its
/// default, then the rest in the order kept.
fn validated(base: &[(&str, Value)], kept: Vec<(&str, Value)>) -> Vec<(Arc<str>, Value)> {
    let own = |name: &str| base.iter().any(|(n, _)| *n == name);
    let mut out: Vec<(Arc<str>, Value)> = (base.iter())
        .map(|(name, default)| {
            let value = kept.iter().find(|(n, _)| n == name).map(|(_, v)| v);
            (Arc::from(*name), value.unwrap_or(default).clone())
        })
        .collect();
    let rest = kept.into_iter().filter(|(name, _)| !own(name));
    out.extend(rest.map(|(name, v)| (Arc::from(name), v)));
    out
}

/// Whether the members hold one value of an attr, or none does.
pub(crate) fn agree(members: &[Patch], name: &str) -> bool {
    let value = |p: &Patch| p.attrs().get(name).filter(|v| !missing(v)).cloned();
    let first = value(&members[0]);
    members[1..].iter().all(|p| match (&first, &value(p)) {
        (Some(a), Some(b)) => values_equal(a, b),
        (a, b) => a.is_none() && b.is_none(),
    })
}

/// An attr nobody recorded (`_is_missing`): null, NaN, NaT, or "".
fn missing(value: &Value) -> bool {
    null(value) || matches!(value, Value::Str(s) if s.is_empty())
}

/// The members' origins folded (`fold_origin_ids`).
fn origin(members: &[&Attrs]) -> String {
    folded(members.iter().map(|a| text(a, "origin_id")))
}

/// The merge's data id, which `id` derives from each member's
/// (`result_ids`); empty where a member names no data, which dascore gives
/// a random one.
fn data(members: &[&Attrs], id: impl FnOnce(&[&str]) -> String) -> String {
    let parents: Vec<&str> = members.iter().map(|a| text(a, "data_id")).collect();
    if parents.iter().any(|p| p.is_empty()) {
        return String::new();
    }
    id(&parents)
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
        let out = combined(&[&a, &b], "time", &[0, 3], Conflict::Raise).unwrap();
        let names: Vec<&str> = out.iter().map(|(n, _)| n).collect();
        let fields: Vec<&str> = base_attrs().iter().map(|(n, _)| *n).collect();
        assert_eq!(names, fields);
    }

    #[test]
    fn conflicts_are_named_in_the_order_met() {
        let a = attrs(&[("station", "A".into()), ("tag", "x".into())]);
        let b = attrs(&[("tag", "y".into()), ("station", "B".into())]);
        let merged = |conflict| combined(&[&a, &b], "time", &[0, 3], conflict);
        let Err(crate::Error::Core(e)) = merged(Conflict::Raise) else {
            panic!("a conflict");
        };
        assert_eq!(e.kind(), Kind::AttributeMerge);
        assert!(
            e.message().contains("['station', 'tag']"),
            "{}",
            e.message()
        );
        let dropped = merged(Conflict::Drop).unwrap();
        assert_eq!(
            (dropped.get("station"), dropped.get("tag")),
            (None, Some(&"".into()))
        );
        let first = merged(Conflict::KeepFirst).unwrap();
        assert_eq!(
            (first.get("station"), first.get("tag")),
            (a.get("station"), a.get("tag"))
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
        let out = combined(&[&a, &b], "time", &[0, 3], Conflict::Raise).unwrap();
        assert_eq!(out.get("history"), a.get("history"));
        assert_eq!(out.get("origin_id"), Some(&Value::from("o")));
        let swapped = combined(&[&b, &a], "time", &[0, 3], Conflict::Raise).unwrap();
        assert_ne!(out.get("data_id"), swapped.get("data_id"));
        assert!(!out.is_complete());
    }

    #[test]
    fn a_member_naming_no_data_leaves_the_merge_none() {
        let a = attrs(&[("data_id", "1".into())]);
        let b = attrs(&[("data_id", "".into())]);
        let out = combined(&[&a, &b], "time", &[0, 3], Conflict::Raise).unwrap();
        assert_eq!(out.get("data_id"), Some(&Value::from("")));
    }
}
