//! A plan's output assembled from its members as its row loads, or its
//! coordinates alone as planning recovers them.

use std::collections::HashMap;

use daso3_core::assemble::{self, Mode};
use daso3_core::plan::chunk::Member;
use daso3_core::relation::Resolver;
use daso3_core::relation::defs::Bound as End;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use super::merge::{concatenated, merge, merged_coord};
use super::reads::projected;
use super::{Planned, Source, spec, value_of};
use crate::convert::numpy;
use crate::errors::dascore;

/// The output patch of a plan row, assembled from its members; a fill's
/// filled onto its slice of the stretch's grid, in `dtype`, its row's,
/// or the part of it a view's `trim` asks for.
pub fn load_output<'py>(
    py: Python<'py>,
    planned: &Planned,
    output: usize,
    dtype: Option<&str>,
    trim: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    if planned.merge.bind(py).contains("fill_value")? {
        return super::fill::load(py, planned, output, dtype, trim);
    }
    // members the rows describe merge from the rows, as dascore's do; a
    // backend which reads its own way is handed each member's window
    let own = super::backend::reads_its_own_way(py)?;
    let mut learned = vec![];
    if !own && let Some(merged) = super::indexed::merged(py, planned, output, &mut learned)? {
        return on_grid(py, &planned.plan, output, merged);
    }
    assembled(py, planned, output, true, (None, learned))
}

/// Output `output`'s members loaded and merged (those `keep` marks, where
/// given; the first members already loaded, where `learned` holds them),
/// put on the stretch's grid where `regrid`, unless a member's file changed
/// since planning, whose samples keep their own labels.
pub fn assembled<'py>(
    py: Python<'py>,
    planned: &Planned,
    output: usize,
    regrid: bool,
    (keep, learned): (Option<&[bool]>, Vec<Bound<'py, PyAny>>),
) -> PyResult<Bound<'py, PyAny>> {
    let plan = &planned.plan;
    let regrid = regrid
        && !(plan.stretches[output].is_some() && super::indexed::changed(py, planned, output)?);
    let placed = |p| match regrid {
        true => on_grid(py, plan, output, p),
        false => Ok(p),
    };
    let dim = &plan.dim;
    let members = &plan.members[output];
    let quantity = python!(py, "dascore.units", "get_quantity")?;
    let kept = |k: &usize| keep.is_none_or(|x| x[*k]);
    let mut patches = loaded(py, planned, output, None, (keep, learned))?;
    if plan.mode == Mode::Concat {
        return concatenated(py, plan, patches);
    }
    // members merge into the first data units any states (`plan_data_units`)
    let missing = python!(py, "dascore.utils.attrs", "_is_missing")?;
    let mut stated: Option<Bound<'py, PyAny>> = None;
    for p in &patches {
        let units = p.getattr("attrs")?.getattr("data_units")?;
        if !missing.call1((&units,))?.is_truthy()? {
            stated = Some(quantity.call1((units,))?);
            break;
        }
    }
    if let Some(units) = stated {
        let want = units.str()?;
        for p in patches.iter_mut() {
            let have = quantity.call1((p.getattr("attrs")?.getattr("data_units")?,))?;
            if !have.str()?.as_any().eq(want.as_any())? {
                *p = p.call_method1("convert_units", (&units,))?;
            }
        }
    }
    if patches.len() == 1 {
        return placed(patches.remove(0));
    }
    // members in the output coordinate's order
    let order: Vec<usize> = plan.order(output).into_iter().filter(kept).collect();
    let at: HashMap<usize, usize> = (0..members.len())
        .filter(kept)
        .enumerate()
        .map(|(p, k)| (k, p))
        .collect();
    let patches: Vec<Bound<'py, PyAny>> = order.iter().map(|k| patches[at[k]].clone()).collect();
    // a merge whose size the rows state streams into one buffer, which
    // promotes a member at a time (`_stream`)
    let ordered: Vec<&Member> = order.iter().map(|&k| &members[k]).collect();
    let streamed = super::indexed::streams(&plan.rows, dim, &ordered);
    let merged = merge(py, planned, &patches, streamed)?;
    placed(merged)
}

/// The members of output `output`, each loaded as dascore's assembler
/// loads it (`_load_trimmed_patch`): read under the plan's selections, put
/// in the plan's units and cut to its window; the first read already where
/// `learned` holds them. With `coords`, a member that is another plan's
/// output is its coordinates alone, as planning recovers them, projected to
/// the name given (`_source_manager`).
fn loaded<'py>(
    py: Python<'py>,
    planned: &Planned,
    output: usize,
    coords: Option<Option<&str>>,
    (keep, learned): (Option<&[bool]>, Vec<Bound<'py, PyAny>>),
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let plan = &planned.plan;
    let dim = &plan.dim;
    let parent = planned.parent.get();
    let quantity = python!(py, "dascore.units", "get_quantity")?;
    let local = !plan.raw && parent.local(py)?;
    let mut patches = vec![];
    let mut learned = learned.into_iter();
    for (k, m) in plan.members[output].iter().enumerate() {
        if keep.is_some_and(|x| !x[k]) {
            continue;
        }
        let time = plan.time(m);
        let window = match plan.window(m) {
            Some((lo, hi)) => Some((value_of(py, &lo, time)?, value_of(py, &hi, time)?)),
            None => None,
        };
        let trims = PyDict::new(py);
        for t in plan.trims(m) {
            let end = |b: Option<End>| match b {
                Some(b) => value_of(py, &b, t.time),
                None => Ok(py.None().into_bound(py)),
            };
            trims.set_item(&t.dim, PyList::new(py, [end(t.lo)?, end(t.hi)?])?)?;
        }
        let held = match (coords, &parent.source) {
            (Some(projection), Source::Plan(inner)) => {
                let at = (plan.rows.rows.patch_row.value(m.row) - 1) as usize;
                recovered(py, inner, at, projection)?
            }
            _ => None,
        };
        let mut patch = match held {
            Some(held) if plan.raw => held,
            Some(held) => super::load::exact(py, held, parent.residuals.bind(py).as_any())?,
            None if plan.raw => super::load::source(py, parent, &plan.rows, m.row, Some(&trims))?,
            // another plan's output (or a union's part) loads the part its
            // member asks for, unless a selection resolves against the whole
            None if matches!(parent.source, Source::Plan(_) | Source::Union(_)) && !local => {
                let held = super::load::source(py, parent, &plan.rows, m.row, Some(&trims))?;
                super::load::exact(py, held, parent.residuals.bind(py).as_any())?
            }
            None => match learned.next() {
                Some(read) => read,
                None => super::load::patch(py, parent, &plan.rows, m.row)?,
            },
        };
        patch = super::load::exact(py, patch, planned.outer.bind(py).as_any())?;
        // a piece is cut on the other dimensions its windows bound, where
        // its trim does not span what loaded (`_plan_trim_kwargs`)
        for t in plan.trims(m) {
            if planned.windows.as_ref().is_some_and(|w| w.contains(&t.dim)) {
                let ends = trims.get_item(&t.dim)?.expect("a trim of the member");
                let coord = patch.call_method1("get_coord", (&t.dim,))?;
                let (lo, hi) = (ends.get_item(0)?, ends.get_item(1)?);
                if coord.len()? == 0
                    || (lo.le(coord.call_method0("min")?)? && hi.ge(coord.call_method0("max")?)?)
                {
                    continue;
                }
                let ranges = PyDict::new(py);
                ranges.set_item(
                    &t.dim,
                    PyTuple::new(py, ends.try_iter()?.collect::<PyResult<Vec<_>>>()?)?,
                )?;
                patch = patch.call_method("select", (), Some(&ranges))?;
            }
        }
        // a member without labels on the dimension, which a selection
        // emptied, loads as it is
        let labelled = |p: &Bound<'py, PyAny>| -> PyResult<bool> {
            let coord = p
                .getattr("coords")?
                .getattr("coord_map")?
                .call_method1("get", (dim,))?;
            Ok(!coord.is_none() && coord.len()? > 0)
        };
        // a member loaded under a sample or relative selection is cut to
        // its row's range on the plan's dimension after
        if local
            && labelled(&patch)?
            && let Some(range) = trims.get_item(dim)?
            && patch.getattr("dims")?.contains(dim)?
        {
            let ranges = PyDict::new(py);
            let ends = range.try_iter()?.collect::<PyResult<Vec<_>>>()?;
            ranges.set_item(dim, PyTuple::new(py, ends)?)?;
            // a selection names the window of the member it keeps, an empty
            // one too
            patch = patch.call_method("select", (), Some(&ranges))?;
        }
        // the member in the unit the plan states
        if let Some(units) = &m.units {
            let coord = patch
                .getattr("coords")?
                .getattr("coord_map")?
                .get_item(dim)
                .ok();
            let current = match coord {
                Some(c) => c.getattr("units")?,
                None => py.None().into_bound(py),
            };
            if !current.is_none()
                && !quantity
                    .call1((&current,))?
                    .eq(quantity.call1((&**units,))?)?
            {
                let kwargs = PyDict::new(py);
                kwargs.set_item(dim, &**units)?;
                patch = python!(py, "dascore.proc.units", "convert_units")?
                    .getattr("raw_function")?
                    .call((&patch,), Some(&kwargs))?;
            }
        }
        if let Some((lo, hi)) = window.clone()
            && labelled(&patch)?
        {
            // a number in the plan's units is a quantity; a duration selects
            // as itself
            let numeric = matches!(m.lo, End::Num(_));
            let (lo, hi) = match &m.units {
                Some(u) if numeric && !u.is_empty() => {
                    let q = quantity.call1((&**u,))?;
                    (lo.mul(&q)?, hi.mul(&q)?)
                }
                _ => (lo, hi),
            };
            let kwargs = PyDict::new(py);
            kwargs.set_item(dim, PyTuple::new(py, [lo, hi])?)?;
            // a window on a coordinate off the dimensions cuts what it rides
            let axis: Option<usize> = match patch.getattr("dims")?.contains(dim)? {
                true => Some(patch.call_method1("get_axis", (dim,))?.extract()?),
                false => None,
            };
            let length = |p: &Bound<'py, PyAny>| -> PyResult<usize> {
                axis.map_or(Ok(1), |a| p.getattr("shape")?.get_item(a)?.extract())
            };
            let before = length(&patch)?;
            // the cut, named by the samples it keeps
            patch = patch.call_method("select", (), Some(&kwargs))?;
            // a file read the plan's window leaves empty is no patch; one
            // its selections emptied is an empty patch
            let file = plan.rows.rows.resolver.value(m.row) == Resolver::File as u8;
            if before > 0 && length(&patch)? == 0 && file {
                let msg = "No patch remained after applying load filters; the requested range \
                           may have trimmed it to nothing.";
                return Err(dascore(py, "MissingPatchError", msg));
            }
        }
        patches.push(super::backend::of_the_spool(patch)?);
    }
    super::backend::taken_in(patches)
}

/// Output `output`'s coordinates as dascore's planning recovers them
/// (`_planned_manager`): its members' merged without warning and put on the
/// stretch's grid, no attrs or data assembled; projected to the plan's
/// dimension where `projection` names it under selections of it alone, so
/// riders the members cannot join raise only where the output loads; then
/// `projection` alone. None where a member or the output holds none.
pub(super) fn output_coord<'py>(
    py: Python<'py>,
    planned: &Planned,
    output: usize,
    projection: Option<&str>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let dim = planned.plan.dim.as_str();
    let projected = projected(py, planned, projection)?;
    // a filled output takes its grid from the output, not its members
    let filled = match planned.merge.bind(py).contains("fill_value")? {
        true => super::fill::grid(py, planned, output)?,
        false => None,
    };
    if projected && let Some(grid) = &filled {
        let manager = python!(py, "daso3._engine", "get_coord_manager")?;
        let given = PyDict::new(py);
        given.set_item(dim, grid)?;
        return manager.call1((given, PyTuple::new(py, [dim])?)).map(Some);
    }
    let mut managers = vec![];
    for patch in loaded(
        py,
        planned,
        output,
        Some(projected.then_some(dim)),
        (None, vec![]),
    )? {
        let Some(coords) = alone(py, patch.getattr("coords")?, projected.then_some(dim))? else {
            return Ok(None);
        };
        managers.push(coords);
    }
    let coords = match managers.len() {
        1 => managers.remove(0),
        _ => {
            let split = python!(py, "dascore.utils.patch", "_split_coord_merge_kwargs")?
                .call1((planned.merge.bind(py),))?;
            let kwargs = split.get_item(1)?.cast_into::<PyDict>()?;
            // the merge loading the output warns of what it settles
            kwargs.set_item("warn", false)?;
            let merged = merged_coord(py, dim, &managers, &kwargs)?;
            python!(py, "daso3._engine", "get_coord_manager")?.call1((merged,))?
        }
    };
    let row = PyDict::new(py);
    if let Some(s) = &planned.plan.stretches[output] {
        row.set_item(format!("_{dim}_stretch"), spec(py, s)?)?;
    }
    let mut coords = python!(py, "dascore.utils.patch_assembly", "on_stretch_grid")?
        .call1((coords, dim, row))?;
    let current = coords.getattr("coord_map")?.call_method1("get", (dim,))?;
    if let Some(grid) = filled
        && !current.is_none()
        && !grid.eq(&current)?
    {
        // riders of the dimension hold no labels for the filled samples
        let mut riding = vec![];
        for item in coords
            .getattr("dim_map")?
            .call_method0("items")?
            .try_iter()?
        {
            let (name, dims): (String, Vec<String>) = item?.extract()?;
            if name != dim && dims.iter().any(|d| d == dim) {
                riding.push(name);
            }
        }
        coords = coords
            .call_method1("drop_coords", PyTuple::new(py, riding)?)?
            .get_item(0)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item(dim, grid)?;
        coords = coords.call_method("_update_grid", (dim,), Some(&kwargs))?;
    }
    alone(py, coords, projection)
}

/// The coordinates with `name` alone where one is named (`_project_manager`);
/// None where they hold no `name`.
fn alone<'py>(
    py: Python<'py>,
    coords: Bound<'py, PyAny>,
    name: Option<&str>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(name) = name else {
        return Ok(Some(coords));
    };
    let coord = coords.getattr("coord_map")?.call_method1("get", (name,))?;
    if coord.is_none() {
        return Ok(None);
    }
    let given = PyDict::new(py);
    given.set_item(name, coord)?;
    let dims = PyTuple::new(py, [name])?;
    python!(py, "daso3._engine", "get_coord_manager")?
        .call1((given, dims))
        .map(Some)
}

/// A patch of output `output`'s coordinates as planning recovers them
/// (`output_coord`), holding no samples; None where it holds none named.
fn recovered<'py>(
    py: Python<'py>,
    planned: &Planned,
    output: usize,
    projection: Option<&str>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(coords) = output_coord(py, planned, output, projection)? else {
        return Ok(None);
    };
    let np = numpy(py)?;
    let zero = np.getattr("float64")?.call1((0,))?;
    let kwargs = PyDict::new(py);
    let shape = coords.getattr("shape")?;
    kwargs.set_item("data", np.getattr("broadcast_to")?.call1((zero, shape))?)?;
    kwargs.set_item("dims", coords.getattr("dims")?)?;
    kwargs.set_item("coords", coords)?;
    crate::patch::new_patch(&kwargs).map(Some)
}

/// An output on its stretch's grid, the labels the grid moves joining its
/// id (`_on_stretch_grid`).
pub(super) fn on_grid<'py>(
    py: Python<'py>,
    plan: &assemble::Planned,
    output: usize,
    patch: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let dim = &plan.dim;
    let row = PyDict::new(py);
    if let Some(s) = &plan.stretches[output] {
        row.set_item(format!("_{dim}_stretch"), spec(py, s)?)?;
    }
    let coords = patch.getattr("coords")?;
    let placed = python!(py, "dascore.utils.patch_assembly", "_regridded")?.call1((
        &coords,
        patch.getattr("attrs")?,
        dim,
        &row,
    ))?;
    let grid = placed.get_item(0)?;
    if grid.is(&coords) {
        return Ok(patch);
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("data", patch.getattr("_data")?)?;
    kwargs.set_item("coords", grid)?;
    kwargs.set_item("attrs", placed.get_item(1)?)?;
    kwargs.set_item("dims", patch.getattr("dims")?)?;
    // the same data on other labels, of the backend they were of
    let out = crate::patch::new_patch(&kwargs)?;
    out.setattr("_backend", patch.getattr("_backend")?)?;
    Ok(out)
}
