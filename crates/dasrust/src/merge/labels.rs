//! Coordinates joined as their labels (`np.concatenate`), as
//! `merge_coord_managers` joins those riding the merged dimension, and the
//! dimension's own where `concat_coords` cannot join it: along the
//! dimension's axis, in the members' data order, numbers in the dtype
//! they promote to, read as a coordinate again.

use std::sync::Arc;

use dasrust_core::coords::Coord;
use dasrust_core::coords::build::{Snap, from_data};
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::string::StringCoord;
use dasrust_core::error::{Error as CoreError, Kind};
use dasrust_core::values::store::Store;
use dasrust_core::values::{Column, DType};

use crate::coords::MAX_INDEX_RUNS;
use crate::error::{Error, Result};

/// The coordinates `parts`, each of one name and dimensions, joined along
/// `axis` in their order, in `units` (`get_coord(data=..., snap=True)`
/// where there are units, the labels as they are otherwise).
pub(crate) fn joined(
    name: &str,
    axis: usize,
    parts: &[&Coord],
    units: Option<Arc<str>>,
) -> Result<Coord> {
    let shapes: Vec<&[usize]> = parts.iter().map(|c| c.shape()).collect();
    let mut shape = shapes[0].to_vec();
    shape[axis] = shapes.iter().map(|s| s[axis]).sum();
    let order = positions(&shapes, axis);
    let texts: Vec<&StringCoord> = (parts.iter())
        .filter_map(|c| match c {
            Coord::Text(t) => Some(t.as_ref()),
            Coord::Numeric(_) => None,
        })
        .collect();
    let numbers: Vec<&Arc<NumericCoord>> = parts.iter().filter_map(|c| c.numeric()).collect();
    if texts.len() == parts.len() {
        let labels: Vec<&Box<[u8]>> = texts.iter().flat_map(|t| t.values()).collect();
        let joined = order.iter().map(|&k| labels[k].clone()).collect();
        return Ok(Coord::Text(Arc::new(StringCoord::of_encoded(
            joined, shape,
        ))));
    }
    let columns = (numbers.iter())
        .map(|n| Ok(n.labels()?.clone()))
        .collect::<Result<Vec<Column>>>()?;
    let dtypes: Vec<DType> = columns.iter().map(Column::dtype).collect();
    let joined = (DType::promote_all(&dtypes).filter(|_| numbers.len() == parts.len()))
        .and_then(|dtype| Column::concat(&dtype, &columns))
        .ok_or_else(|| unjoinable(name))?;
    let store = Arc::new(Store::from_column(&joined.take(&order), shape));
    let snap = match units {
        Some(_) => Snap::Released,
        None => Snap::Exact,
    };
    let coord = from_data(store, None, snap, units, None, MAX_INDEX_RUNS)?;
    Ok(Coord::Numeric(coord))
}

/// Where each label of the join comes from among the parts' labels laid
/// end to end, each part's in C order: along `axis`, each part's run of
/// labels in turn, for each position on the axes before it.
fn positions(shapes: &[&[usize]], axis: usize) -> Vec<usize> {
    let outer: usize = shapes[0][..axis].iter().product();
    let inner: usize = shapes[0][axis + 1..].iter().product();
    let runs: Vec<usize> = shapes.iter().map(|s| s[axis] * inner).collect();
    let mut bases = vec![0];
    for s in shapes {
        bases.push(bases.last().unwrap() + s.iter().product::<usize>());
    }
    let mut out = Vec::with_capacity(bases[shapes.len()]);
    for o in 0..outer {
        for (p, run) in runs.iter().enumerate() {
            out.extend(bases[p] + o * run..bases[p] + (o + 1) * run);
        }
    }
    out
}

/// The refusal of labels no one dtype holds, text beside numbers or
/// times beside floats, which the planner keeps in other outputs.
fn unjoinable(name: &str) -> Error {
    let message = format!("The labels of {name} hold dtypes that cannot be joined.");
    CoreError::text(Kind::Type, message).into()
}
