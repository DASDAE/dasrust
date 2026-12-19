//! Several relations as one (`PatchCatalog.union`): their rows in source
//! order, coordinate and attr columns unified by name and kind, the defs
//! tables merged by key with each part's codes remapped, the side tables
//! beside the rows they serve. The same source keeps one entry, at its
//! first place: two records of one revision merge patch by patch, the
//! later one's metadata winning, and a later revision replaces an
//! earlier one whole.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::types::UInt8Type;
use arrow_array::{
    Array, BooleanArray, Float64Array, Int64Array, PrimitiveArray, StringArray, UInt32Array,
};

use crate::error::Result;
use crate::index::host::Host;
use crate::index::ingest::plan_keyed;
use crate::relation::defs::Defs;
use crate::relation::side::Side;
use crate::relation::{AttrCol, AttrValues, Bounds, CoordCol, Family, Kind, Relation, Rows};

/// One relation entering a union: its rows, and the root its relative
/// paths are under.
pub struct Part<'a> {
    pub rel: &'a Relation,
    pub root: Option<&'a str>,
}

/// Where a union's row came from: its part, and its position there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Origin {
    pub part: usize,
    pub row: usize,
}

/// A row's path as the union states it: absolute under its part's root,
/// whose path is stated as `as_posix()` spells it.
pub fn path_of(part: &Part<'_>, i: usize) -> String {
    let path = part.rel.rows.source_path.value(i);
    match part.root {
        Some(root) if !path.contains("://") && !std::path::Path::new(path).is_absolute() => {
            let root = root.trim_end_matches('/');
            match path {
                // the root itself, as `_absolutize_record` names it
                "." if root.is_empty() => "/".to_string(),
                "." => root.to_string(),
                _ => format!("{root}/{path}"),
            }
        }
        _ => path.to_string(),
    }
}

/// The rows a union keeps, in its order, each with its stated path.
fn kept(parts: &[Part<'_>]) -> Vec<(Origin, String)> {
    // a source's patches by key, in first-occurrence order
    struct Source {
        stat: (Option<i64>, Option<i64>),
        patches: Vec<(String, Origin)>,
    }
    let mut order: Vec<String> = vec![];
    let mut sources: HashMap<String, Source> = HashMap::new();
    for (p, part) in parts.iter().enumerate() {
        let r = &part.rel.rows;
        // a part's rows of one source form one record
        let mut records: Vec<(String, Source)> = vec![];
        let mut slot: HashMap<String, usize> = HashMap::new();
        for i in 0..part.rel.len() {
            let path = path_of(part, i);
            let stat = (
                r.mtime_ns.is_valid(i).then(|| r.mtime_ns.value(i)),
                r.size_bytes.is_valid(i).then(|| r.size_bytes.value(i)),
            );
            let key = r.source_patch_key.value(i).to_string();
            let origin = Origin { part: p, row: i };
            match slot.get(&path) {
                Some(&k) => records[k].1.patches.push((key, origin)),
                None => {
                    slot.insert(path.clone(), records.len());
                    let patches = vec![(key, origin)];
                    records.push((path, Source { stat, patches }));
                }
            }
        }
        for (path, new) in records {
            match sources.get_mut(&path) {
                None => {
                    order.push(path.clone());
                    sources.insert(path, new);
                }
                Some(old) if old.stat != new.stat => *old = new,
                Some(old) => {
                    for (key, origin) in new.patches {
                        match old.patches.iter_mut().find(|(k, _)| *k == key) {
                            Some(slot) => slot.1 = origin,
                            None => old.patches.push((key, origin)),
                        }
                    }
                }
            }
        }
    }
    order
        .into_iter()
        .flat_map(|path| {
            let s = sources.remove(&path).expect("listed");
            s.patches.into_iter().map(move |(_, o)| (o, path.clone()))
        })
        .collect()
}

/// The union of the parts, and each of its rows' origin; an attr's values
/// in units that do not convert to its column's are left out, with a
/// warning, as an index's write leaves them (`plan_units`).
pub fn union(parts: &[Part<'_>], host: &mut dyn Host) -> Result<(Relation, Vec<Origin>)> {
    let rows = kept(parts);
    let n = rows.len();
    let origins: Vec<Origin> = rows.iter().map(|(o, _)| *o).collect();
    let at = |o: &Origin| (parts[o.part].rel, o.row);
    // sources number in order; a row's id is its place
    let mut ordinals: Vec<i64> = Vec::with_capacity(n);
    for (k, (_, path)) in rows.iter().enumerate() {
        let next = match ordinals.last() {
            Some(&last) if rows[k - 1].1 == *path => last,
            Some(&last) => last + 1,
            None => 0,
        };
        ordinals.push(next);
    }
    let pick_str = |f: fn(&Rows) -> &StringArray| -> StringArray {
        StringArray::from_iter(origins.iter().map(|o| {
            let (rel, i) = at(o);
            let a = f(&rel.rows);
            a.is_valid(i).then(|| a.value(i))
        }))
    };
    let pick_int = |f: fn(&Rows) -> &Int64Array| -> Int64Array {
        Int64Array::from_iter(origins.iter().map(|o| {
            let (rel, i) = at(o);
            let a = f(&rel.rows);
            a.is_valid(i).then(|| a.value(i))
        }))
    };
    let pick_bool = |f: fn(&Rows) -> &BooleanArray| -> BooleanArray {
        BooleanArray::from_iter(origins.iter().map(|o| {
            let (rel, i) = at(o);
            Some(f(&rel.rows).value(i))
        }))
    };
    let out_rows = Rows {
        patch_row: Int64Array::from_iter_values(1..=n as i64),
        resolver: PrimitiveArray::<UInt8Type>::from_iter_values(origins.iter().map(|o| {
            let (rel, i) = at(o);
            rel.rows.resolver.value(i)
        })),
        ordinal: Int64Array::from(ordinals),
        source_path: StringArray::from_iter_values(rows.iter().map(|(_, p)| p.as_str())),
        source_format: pick_str(|r| &r.source_format),
        source_version: pick_str(|r| &r.source_version),
        source_patch_key: pick_str(|r| &r.source_patch_key),
        mtime_ns: pick_int(|r| &r.mtime_ns),
        size_bytes: pick_int(|r| &r.size_bytes),
        dims: pick_str(|r| &r.dims),
        dtype: pick_str(|r| &r.dtype),
        data_size: pick_int(|r| &r.data_size),
        modified: pick_bool(|r| &r.modified),
        forgot: pick_bool(|r| &r.forgot),
        emptied: pick_bool(|r| &r.emptied),
        attrs_complete: pick_bool(|r| &r.attrs_complete),
    };
    // definitions by key, each part's codes remapped
    let mut defs = Defs::default();
    let remap: Vec<Vec<u32>> = parts
        .iter()
        .map(|p| {
            p.rel
                .defs
                .items
                .iter()
                .map(|d| defs.code(d.clone()))
                .collect()
        })
        .collect();
    let mut side = Side::default();
    for (k, o) in origins.iter().enumerate() {
        let (rel, i) = at(o);
        side.insert(k as i64 + 1, rel.side.get(rel.rows.patch_row.value(i)));
    }
    let coords = coords_of(parts, &origins, &remap);
    let attrs = attrs_of(parts, &origins, host)?;
    let rel = Relation {
        rows: out_rows,
        coords,
        attrs,
        defs: Arc::new(defs),
        side: Arc::new(side),
    };
    Ok((rel, origins))
}

/// The coordinate columns of a name and family, unified across parts.
fn coords_of(parts: &[Part<'_>], origins: &[Origin], remap: &[Vec<u32>]) -> Vec<CoordCol> {
    let mut keys: Vec<(Arc<str>, Family)> = vec![];
    for o in origins {
        for c in &parts[o.part].rel.coords {
            if c.held(o.row) && !keys.iter().any(|(n, f)| *n == c.name && *f == c.family) {
                keys.push((c.name.clone(), c.family));
            }
        }
    }
    keys.sort();
    keys.into_iter()
        .map(|(name, family)| {
            let held: Vec<Option<(&CoordCol, usize, usize)>> = origins
                .iter()
                .map(|o| {
                    parts[o.part]
                        .rel
                        .coords
                        .iter()
                        .find(|c| c.name == name && c.family == family && c.held(o.row))
                        .map(|c| (c, o.row, o.part))
                })
                .collect();
            let strs = |f: fn(&CoordCol) -> &StringArray| -> StringArray {
                StringArray::from_iter(
                    held.iter()
                        .map(|h| h.and_then(|(c, i, _)| f(c).is_valid(i).then(|| f(c).value(i)))),
                )
            };
            let ints = |f: fn(&CoordCol) -> &Int64Array| -> Int64Array {
                Int64Array::from_iter(
                    held.iter()
                        .map(|h| h.and_then(|(c, i, _)| f(c).is_valid(i).then(|| f(c).value(i)))),
                )
            };
            let bounds = |f: fn(&CoordCol) -> &Bounds| {
                Bounds::of(
                    family,
                    held.iter().map(|h| h.and_then(|(c, i, _)| f(c).get(i))),
                )
            };
            CoordCol {
                name: name.clone(),
                family,
                def: UInt32Array::from_iter(
                    held.iter()
                        .map(|h| h.map(|(c, i, p)| remap[p][c.def.value(i) as usize])),
                ),
                dims: strs(|c| &c.dims),
                dtype: strs(|c| &c.dtype),
                units: strs(|c| &c.units),
                len: ints(|c| &c.len),
                exact: BooleanArray::from_iter(
                    held.iter().map(|h| h.map(|(c, i, _)| c.exact.value(i))),
                ),
                lo: bounds(|c| &c.lo),
                hi: bounds(|c| &c.hi),
                step: bounds(|c| &c.step),
                num: ints(|c| &c.num),
                den: ints(|c| &c.den),
                phase: ints(|c| &c.phase),
            }
        })
        .collect()
}

/// Each origin's value in the first column `named` holding one there, as
/// `value` reads a row of the column's values.
fn gather<'a, T: 'a>(
    parts: &'a [Part<'_>],
    origins: &'a [Origin],
    named: impl Fn(&AttrCol) -> bool + 'a,
    value: impl Fn(&'a AttrValues, usize) -> Option<T> + 'a,
) -> impl Iterator<Item = Option<T>> + 'a {
    origins.iter().map(move |o| {
        let attrs = &parts[o.part].rel.attrs;
        attrs
            .iter()
            .filter(|a| named(a))
            .find_map(|a| value(&a.values, o.row))
    })
}

/// The attr columns of a name and kind, in the order an index of the
/// union's records would add them: each row's attrs in its part's order.
fn attrs_of(parts: &[Part<'_>], origins: &[Origin], host: &mut dyn Host) -> Result<Vec<AttrCol>> {
    let mut keys: Vec<(Arc<str>, Kind)> = vec![];
    // each part's columns holding a value the union keeps
    let mut used: Vec<Vec<bool>> = parts
        .iter()
        .map(|p| vec![false; p.rel.attrs.len()])
        .collect();
    for o in origins {
        for (c, a) in parts[o.part].rel.attrs.iter().enumerate() {
            if !a.values.is_valid(o.row) {
                continue;
            }
            used[o.part][c] = true;
            if !keys.iter().any(|(n, k)| *n == a.name && *k == a.kind) {
                keys.push((a.name.clone(), a.kind));
            }
        }
    }
    let columns = parts.iter().zip(&used).flat_map(|(p, used)| {
        (p.rel.attrs.iter().zip(used))
            .filter(|(_, used)| **used)
            .map(|(a, _)| {
                (
                    (a.name.to_string(), a.kind),
                    a.units.as_deref().map(String::from),
                )
            })
    });
    let plan = plan_keyed(columns, &HashMap::new(), host)?;
    let joins = |a: &AttrCol| match &a.units {
        Some(u) => !(plan.skip).contains(&(a.name.to_string(), a.kind, u.to_string())),
        None => true,
    };
    let cols = keys
        .into_iter()
        .map(|(name, kind)| {
            let units = plan.canonical[&(name.to_string(), kind)]
                .as_deref()
                .map(Arc::from);
            let named = |a: &AttrCol| a.name == name && a.kind == kind && joins(a);
            let values = match kind {
                Kind::Num => AttrValues::Num(Float64Array::from_iter(gather(
                    parts,
                    origins,
                    named,
                    |v, i| match v {
                        AttrValues::Num(v) if v.is_valid(i) => Some(v.value(i)),
                        _ => None,
                    },
                ))),
                Kind::Str => AttrValues::Str(StringArray::from_iter(gather(
                    parts,
                    origins,
                    named,
                    |v, i| match v {
                        AttrValues::Str(v) if v.is_valid(i) => Some(v.value(i)),
                        _ => None,
                    },
                ))),
                Kind::Bool => AttrValues::Bool(BooleanArray::from_iter(gather(
                    parts,
                    origins,
                    named,
                    |v, i| match v {
                        AttrValues::Bool(v) if v.is_valid(i) => Some(v.value(i)),
                        _ => None,
                    },
                ))),
                Kind::Time | Kind::Dur => AttrValues::Ticks(Int64Array::from_iter(gather(
                    parts,
                    origins,
                    named,
                    |v, i| match v {
                        AttrValues::Ticks(v) if v.is_valid(i) => Some(v.value(i)),
                        _ => None,
                    },
                ))),
            };
            AttrCol {
                name,
                kind,
                units,
                values,
            }
        })
        .collect();
    Ok(cols)
}
