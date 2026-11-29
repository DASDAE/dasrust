//! The data id an output of files loads with, from its members' rows
//! alone.

use daso3_core::assemble::{Mode, collapse};
use daso3_core::plan::chunk::Member;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::merge::merged_coord;
use super::{Planned, Source, spec};
use crate::errors::to_py;

/// The data id an output of files loads with, from its members' rows
/// alone (`PlanResolver.layout_data_id`): each member its file's id, or the
/// window of it a cut keeps, laid out and put on its stretch's grid as
/// loading does. None where loading could name it otherwise: a plan other
/// than a chunk, a fill, members not files or converted to other units,
/// and selections naming a coordinate beside a member's dimensions.
pub fn layout_id(py: Python<'_>, planned: &Planned, output: usize) -> PyResult<Option<String>> {
    use daso3_core::catalog::replay::{row_coord, stored_window};
    use daso3_core::coords::index::{Slice, sliced};
    let (plan, parent) = (&planned.plan, planned.parent.get());
    let merge = planned.merge.bind(py);
    let fills = merge.get_item("fill_value")?.is_some_and(|v| !v.is_none());
    if plan.mode != Mode::Chunk || fills || !matches!(parent.source, Source::Directory(_)) {
        return Ok(None);
    }
    let order = plan.order(output);
    let members: Vec<&Member> = order.iter().map(|&k| &plan.members[output][k]).collect();
    let rows: Vec<usize> = members.iter().map(|m| m.row).collect();
    let mut named = vec![];
    for r in parent.residuals.bind(py).iter() {
        for n in r.get_item(0)?.cast_into::<PyDict>()?.keys() {
            named.push(n.extract::<String>()?);
        }
    }
    let units = |i: usize| -> Option<String> {
        use arrow_array::Array;
        use daso3_core::relation::AttrValues;
        plan.rows
            .attrs_named("data_units")
            .find_map(|a| match &a.values {
                AttrValues::Str(v) if v.is_valid(i) && !v.value(i).is_empty() => {
                    Some(v.value(i).to_string())
                }
                _ => None,
            })
    };
    for &i in &rows {
        let dims: Vec<&str> = plan.rows.rows.dims.value(i).split(',').collect();
        let beside = named.iter().any(|n| !dims.contains(&n.as_str()));
        // loading converts a member in other units, of its data or labels
        if beside || plan.restated[i] || units(i) != units(rows[0]) {
            return Ok(None);
        }
    }
    let (rel, moved) = collapse::trimmed(plan.rows.take(&rows), &plan.dim, &members);
    if moved.iter().any(|m| *m) {
        return Ok(None);
    }
    let window_id = python!(py, "dascore.utils.identity", "window_data_id")?;
    let (mut ids, mut coords) = (vec![], vec![]);
    // each member's first sample in its array, the array's coordinate as
    // rebuilt, and the id of the one it holds (`_member_layout`)
    let mut arrays = vec![];
    for k in 0..rel.len() {
        let dims: Vec<&str> = rel.rows.dims.value(k).split(',').collect();
        let axis = dims.iter().position(|d| *d == plan.dim);
        let col = rel.coords_named(&plan.dim).find(|c| c.held(k));
        let (Some(axis), Some(col)) = (axis, col) else {
            return Ok(None);
        };
        let def = rel.defs.get(col.def.value(k));
        let Some(whole) = row_coord(col, k, def) else {
            return Ok(None);
        };
        if !rel.rows.modified.value(k)
            && let Some(id) = super::union::data_id(&rel, k)
        {
            ids.push(id.to_string());
            arrays.push((0, whole.clone(), def.data_id()));
            coords.push(whole);
            continue;
        }
        // a cut member is the window it keeps of its file
        let (Some(base), Some(window)) = (super::union::stored_id(&rel, k), stored_window(&rel, k))
        else {
            return Ok(None);
        };
        let (spans, extent): (Vec<_>, Vec<_>) = window.into_iter().unzip();
        let span = Slice::new(Some(spans[axis].0), Some(spans[axis].1));
        ids.push(window_id.call1((base, &spans, extent))?.extract()?);
        coords.push(sliced(&whole, span).map_err(|e| to_py(py, e, None))?);
        arrays.push((spans[axis].0, whole, def.data_id()));
    }
    let mut offsets = vec![0usize];
    for c in &coords[..coords.len() - 1] {
        let n = c.len().map_err(|e| to_py(py, e, None))?;
        offsets.push(offsets.last().copied().unwrap_or(0) + n);
    }
    let mut data_id = ids[0].clone();
    if ids.len() > 1 {
        let conflict = match merge.get_item("conflict")? {
            Some(c) if c.is_truthy()? => c,
            _ => "raise".into_pyobject(py)?.into_any(),
        };
        let layout = python!(py, "dascore.utils.patch", "merge_layout")?
            .call1((&plan.dim, &offsets, conflict))?;
        let operation =
            python!(py, "dascore.utils.identity", "merge_operation")?.call1((layout,))?;
        data_id = python!(py, "dascore.utils.identity", "derive")?
            .call1((ids, operation))?
            .extract()?;
    }
    // only a stretch's grid moves labels
    let stretch = match &plan.stretches[output] {
        Some(s) => spec(py, s)?,
        None => None,
    };
    let Some(stretch) = stretch else {
        return Ok(Some(data_id));
    };
    // the labels each member loads with: a float grid's rebuilt labels only
    // where its array's coordinate id confirms them (`_held_labels`)
    let held_labels = python!(py, "dascore.utils.patch_assembly", "_held_labels")?;
    let (mut rebuilt, mut held) = (vec![], vec![]);
    for ((c, (start, whole, id)), at) in coords.into_iter().zip(arrays).zip(offsets) {
        let coord = Bound::new(py, crate::coord::Coord::new(c))?.into_any();
        let array = (start, crate::coord::Coord::new(whole), id);
        let labels = held_labels.call1((&coord, array, at, &stretch))?;
        if labels.is_none() {
            return Ok(None);
        }
        held.push(labels);
        rebuilt.push(coord);
    }
    let row = PyDict::new(py);
    row.set_item(format!("_{}_stretch", plan.dim), stretch)?;
    let get_manager = python!(py, "daso3._engine", "get_coord_manager")?;
    let dims = PyTuple::new(py, [&plan.dim])?;
    let split = python!(py, "dascore.utils.patch", "_split_coord_merge_kwargs")?.call1((merge,))?;
    let kwargs = split.get_item(1)?.cast_into::<PyDict>()?;
    let regridded = python!(py, "dascore.utils.patch_assembly", "_regridded")?;
    // the id the output takes where its members hold these labels
    let placed = |labels: &[Bound<'_, PyAny>]| -> PyResult<String> {
        let mut managers = vec![];
        for x in labels {
            let given = PyDict::new(py);
            given.set_item(&plan.dim, x)?;
            managers.push(get_manager.call1((given, &dims))?);
        }
        let joined = merged_coord(py, &plan.dim, &managers, &kwargs)?;
        let attrs = PyDict::new(py);
        attrs.set_item("data_id", &data_id)?;
        let attrs = python!(py, "dascore", "PatchAttrs")?.call((), Some(&attrs))?;
        let placed = regridded.call1((joined, attrs, &plan.dim, &row))?;
        placed.get_item(1)?.getattr("data_id")?.extract()
    };
    // members merged from the rows keep the labels the rows rebuild unless
    // every file holds the stretch's grid, so both must name it alike
    let on_grid = held.iter().zip(&rebuilt).all(|(x, y)| !x.is(y));
    let named = placed(&held)?;
    if held.len() > 1 && !on_grid && placed(&rebuilt)? != named {
        return Ok(None);
    }
    Ok(Some(named))
}
