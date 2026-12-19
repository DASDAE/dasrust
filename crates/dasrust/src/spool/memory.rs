//! A memory spool's relation, which the catalog reads: a row a patch, its
//! attrs typed as dascore's index types them.

use std::collections::HashMap;
use std::sync::Arc;

use dasrust_core::catalog::frame;
use dasrust_core::catalog::live::{self, Member};
use dasrust_core::catalog::pred::{self, Typed};
use dasrust_core::relation::{Kind, Relation};
use dasrust_core::values::num::NAT;

use crate::attrs::Value;
use crate::coords::MAX_INDEX_RUNS;
use crate::error::{Error, Result};
use crate::patch::Patch;

/// The relation of these patches, a row each in this order, its paths
/// these, one a patch, as dascore's contents frame holds a memory spool's
/// rows: an attr named as one of the frame's columns left out, as a merge
/// plans with them. Paths of another count are refused (`Kind::Value`). A
/// read's patch states the key of the patch the read found.
pub fn relation(patches: &[Patch], paths: &[&str]) -> Result<Relation> {
    let rel = rows(patches, paths)?;
    Ok(frame::framed(&rel, &rel).unwrap_or(rel))
}

/// The rows of a memory spool's base: `relation`'s, every attr kept, as a
/// selection reads them.
pub(super) fn rows(patches: &[Patch], paths: &[&str]) -> Result<Relation> {
    if paths.len() != patches.len() {
        let message = format!("{} paths name {} patches.", paths.len(), patches.len());
        return Err(Error::select(dasrust_core::error::Kind::Value, message));
    }
    let dtypes: Vec<String> = patches.iter().map(|p| p.dtype().name()).collect();
    // patches mostly share their attrs' names, each made once
    let mut names: HashMap<&str, Arc<str>> = HashMap::new();
    let attrs: Vec<Vec<(Arc<str>, Typed)>> =
        patches.iter().map(|p| typed_attrs(p, &mut names)).collect();
    let members: Vec<Member<'_>> = (patches.iter().enumerate())
        .map(|(k, p)| Member {
            path: paths[k],
            key: p.source_key().unwrap_or_default(),
            coords: p.coords(),
            dtype: &dtypes[k],
            attrs: &attrs[k],
        })
        .collect();
    Ok(live::relation(&members, MAX_INDEX_RUNS)?)
}

/// A patch's attrs the index holds a value of, typed as it types them
/// (`typed_value`): no nulls, NaNs, NaTs, lists or empty text, but an
/// empty data id.
fn typed_attrs<'p>(
    patch: &'p Patch,
    names: &mut HashMap<&'p str, Arc<str>>,
) -> Vec<(Arc<str>, Typed)> {
    let attrs = patch.attrs().iter();
    let typed = attrs.filter_map(|(name, value)| {
        let typed = typed(name, value)?;
        let name = names.entry(name).or_insert_with(|| Arc::from(name)).clone();
        Some((name, typed))
    });
    typed.collect()
}

fn typed(name: &str, value: &Value) -> Option<Typed> {
    let (kind, value) = match value {
        Value::Str(s) if s.is_empty() && name != "data_id" => return None,
        Value::Str(s) => (Kind::Str, pred::Value::Str(s.clone())),
        Value::Bool(b) => (Kind::Bool, pred::Value::Bool(*b)),
        Value::Int(i) => (Kind::Num, pred::Value::Num(*i as f64)),
        Value::Float(x) if x.is_nan() => return None,
        Value::Float(x) => (Kind::Num, pred::Value::Num(*x)),
        Value::Time(ns) if *ns != NAT => (Kind::Time, pred::Value::Ticks(*ns)),
        Value::Duration(ns) if *ns != NAT => (Kind::Dur, pred::Value::Ticks(*ns)),
        _ => return None,
    };
    Some(Typed { kind, value })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_the_index_holds_none_of_are_left_out() {
        let none = [
            ("tag", Value::from("")),
            ("gain", Value::Float(f64::NAN)),
            ("start", Value::Time(NAT)),
            ("history", Value::List(vec![])),
            ("units", Value::Null),
        ];
        for (name, value) in none {
            assert_eq!(typed(name, &value), None, "{name}");
        }
        let empty = typed("data_id", &Value::from("")).unwrap();
        assert_eq!(empty.value, pred::Value::Str(Arc::from("")));
        let count = typed("count", &Value::Int(3)).unwrap();
        assert_eq!(
            (count.kind, count.value),
            (Kind::Num, pred::Value::Num(3.0))
        );
        let span = typed("span", &Value::Duration(5)).unwrap();
        assert_eq!((span.kind, span.value), (Kind::Dur, pred::Value::Ticks(5)));
    }

    #[test]
    fn paths_name_every_patch() {
        let patch = Patch::new(
            crate::Data::from_vec(vec![0f32; 2], vec![2]).unwrap(),
            crate::manager(
                &["x"],
                vec![("x", None, crate::range(0i64, 1, 2, None).unwrap())],
            )
            .unwrap(),
            crate::Attrs::new(),
        )
        .unwrap();
        for paths in [&[][..], &["a", "b"][..]] {
            let refused = relation(std::slice::from_ref(&patch), paths).err().unwrap();
            assert_eq!(refused.kind(), Some(dasrust_core::error::Kind::Value));
        }
        assert_eq!(relation(&[patch], &["a"]).unwrap().len(), 1);
    }
}
