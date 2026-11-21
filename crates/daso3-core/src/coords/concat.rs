//! Concatenating monotonic coordinates into one (`concat_coords`): each
//! input's runs in order, fused where they continue.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::Arc;

use crate::coords::error::{Arg, Error, Kind, Result};
use crate::coords::numeric::{CoordDType, NumericCoord};
use crate::coords::run::Run;
use crate::err;
use crate::values::{DType, Store};

/// One coordinate of the inputs' runs, ordered by their envelopes. The
/// inputs are numeric, not degenerate, and already carry the units asked for.
pub fn concat(coords: &[Arc<NumericCoord>]) -> Result<Arc<NumericCoord>> {
    if coords.is_empty() {
        return Err(Error::coord(
            "concat_coords requires at least one non-empty coordinate.",
        ));
    }
    check_concat(coords)?;
    let multi: Vec<&Arc<NumericCoord>> =
        coords.iter().filter(|c| c.len().unwrap_or(0) > 1).collect();
    let ascending = match multi.first() {
        Some(c) => c.sorted()?,
        None => {
            let (first, last) = (coords[0].min()?, coords[coords.len() - 1].min()?);
            coords.len() < 2 || last.gt(first)
        }
    };
    let dtypes: Vec<DType> = coords.iter().map(|c| c.num_dtype().clone()).collect();
    let dtype = DType::promote_all(&dtypes).ok_or_else(|| Error::coord("no common dtype"))?;
    union_sources(coords)?;
    // runs, not whole coordinates, may not overlap; sorted on native values
    let mut parts: Vec<NumericCoord> = vec![];
    for c in coords {
        parts.extend(c.segments()?);
    }
    let mut keyed: Vec<(crate::values::Num, NumericCoord)> = vec![];
    for part in parts {
        keyed.push((part.min()?, part));
    }
    keyed.sort_by(|(a, _), (b, _)| {
        let order = a.compare(*b).unwrap_or(Ordering::Equal);
        if ascending { order } else { order.reverse() }
    });
    let parts: Vec<NumericCoord> = keyed.into_iter().map(|(_, p)| p).collect();
    check_chain(&parts, ascending)?;
    let runs: Vec<Run> = parts.iter().flat_map(|p| p.runs().to_vec()).collect();
    let site = crate::coords::error::Site::Concat;
    let out = NumericCoord::at(
        site,
        runs,
        Some(CoordDType::native(dtype)),
        coords[0].units.clone(),
        None,
    )?;
    Ok(Arc::new(out))
}

fn check_concat(coords: &[Arc<NumericCoord>]) -> Result<()> {
    for c in coords {
        if c.ndim() != 1 || c.direction()? == 0 {
            return Err(Error::coord(
                "Concatenated coordinates must be 1D and monotonic.",
            ));
        }
    }
    let mut dtypes: Vec<CoordDType> = vec![];
    for c in coords {
        if !dtypes.contains(&c.dtype) {
            dtypes.push(c.dtype.clone());
        }
    }
    let kinds: std::collections::HashSet<char> = dtypes.iter().map(|d| d.dtype.kind()).collect();
    let nano: Vec<&CoordDType> = dtypes
        .iter()
        .filter(|d| d.dtype.descr(false).ends_with("[ns]"))
        .collect();
    let plain: Vec<DType> = dtypes.iter().map(|d| d.dtype.clone()).collect();
    // the common dtype is native, so a big-endian nanosecond one is never it
    let common = DType::promote_all(&plain).map(CoordDType::native);
    let mixed = !nano.is_empty() && (nano.len() != 1 || Some(nano[0].clone()) != common);
    if kinds.len() > 1 || mixed {
        let msg = "Concatenated coordinates must share compatible dtypes, got {}.";
        return Err(Error::new(Kind::Coord, msg, vec![Arg::CoordDTypes(dtypes)]));
    }
    let units: std::collections::HashSet<Option<&str>> =
        coords.iter().map(|c| c.units.as_deref()).collect();
    if units.len() > 1 {
        return Err(Error::coord(
            "All concatenated coordinates must have the same units.",
        ));
    }
    Ok(())
}

/// Refuse an id two unlike arrays answer to (`_union_sources`).
fn union_sources(coords: &[Arc<NumericCoord>]) -> Result<()> {
    let mut held: HashMap<Arc<str>, &Store> = HashMap::new();
    for c in coords {
        for run in c.runs() {
            if let Run::Labels(w) = run {
                let id = w.store.id().clone();
                match held.get(&id) {
                    Some(other)
                        if !std::ptr::eq(*other, &*w.store) && !other.same_array(&w.store) =>
                    {
                        return Err(err!(
                            Coord,
                            "Two different arrays of labels are named {!r}.",
                            id.to_string()
                        ));
                    }
                    Some(_) => {}
                    None => {
                        held.insert(id, &w.store);
                    }
                }
            }
        }
    }
    Ok(())
}

fn check_chain(parts: &[NumericCoord], ascending: bool) -> Result<()> {
    for part in parts {
        if part.len()? > 1 && part.sorted()? != ascending {
            return Err(Error::coord(
                "All concatenated coordinates must share a sort direction.",
            ));
        }
    }
    for pair in parts.windows(2) {
        let (prev, next) = (&pair[0], &pair[1]);
        let good = if ascending {
            next.min()?.gt(prev.max()?)
        } else {
            next.max()?.lt(prev.min()?)
        };
        if !good {
            let msg = "Concatenated coordinates must be monotonic and non-overlapping; ({}, {}) overlaps or precedes ({}, {}).";
            let args = vec![
                next.min()?.into(),
                next.max()?.into(),
                prev.min()?.into(),
                prev.max()?.into(),
            ];
            return Err(Error::new(Kind::Coord, msg, args));
        }
    }
    Ok(())
}
