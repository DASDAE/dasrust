//! A plan's output assembled from its members as its row loads, or its
//! coordinates alone as planning recovers them.

use std::collections::HashMap;

use dasrust_core::assemble;
use dasrust_core::plan::output::{Member, Mode};
use dasrust_core::relation::Resolver;
use dasrust_core::relation::defs::Bound as End;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use super::merge::{concatenated, merge};
use super::reads::projected;
use super::{Planned, Source, spec, value_of};
use crate::py::none;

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
    if planned.fills() {
        return super::fill::load(py, planned, output, dtype, trim);
    }
    // Lazy backends can keep the indexed recipe, including its dtype casts.
    let own = super::backend::reads_its_own_way(py)?;
    let mut learned = vec![];
    let backend = if own {
        super::backend::lazy_reader(py)?
    } else {
        None
    };
    if (!own || backend.is_some())
        && let Some(merged) =
            super::indexed::merged(py, planned, output, &mut learned, backend.as_ref())?
    {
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
    let kept = |k: &usize| keep.is_none_or(|x| x[*k]);
    let mut patches = loaded(py, planned, output, None, (keep, learned))?;
    if plan.mode == Mode::Concat {
        return concatenated(py, plan, patches);
    }
    patches = python!(py, "dasrust.core._members", "data_units")?
        .call1((PyList::new(py, patches)?,))?
        .extract()?;
    if patches.len() == 1 {
        return placed(patches.remove(0));
    }
    // members in the output coordinate's order
    let order: Vec<usize> = plan
        .order_on_grid(output)
        .into_iter()
        .filter(kept)
        .collect();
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
    let merged = merge(py, planned, &patches, (streamed, plan.descends(output)))?;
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
    let local = !plan.raw && parent.local();
    let windows = PyList::new(py, planned.windows.as_deref().unwrap_or(&[]))?;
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
                None => Ok(none(py)),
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
            Some(held) => super::load::exact(py, held, parent.residuals_py(py)?.as_any())?,
            None if plan.raw => super::load::source(py, parent, &plan.rows, m.row, Some(&trims))?,
            // another plan's output (or a union's part) loads the part its
            // member asks for, unless a selection resolves against the whole
            None if matches!(parent.source, Source::Plan(_) | Source::Union(_)) && !local => {
                let held = super::load::source(py, parent, &plan.rows, m.row, Some(&trims))?;
                super::load::exact(py, held, parent.residuals_py(py)?.as_any())?
            }
            None => match learned.next() {
                Some(read) => read,
                None => super::load::patch(py, parent, &plan.rows, m.row)?,
            },
        };
        patch = super::load::exact(py, patch, planned.outer_py(py)?.as_any())?;
        patch = python!(py, "dasrust.core._members", "trimmed")?.call1((
            patch,
            dim,
            &trims,
            &windows,
            local,
            m.units.as_deref(),
            window,
            matches!(m.lo, End::Num(_)),
            plan.rows.rows.resolver.value(m.row) == Resolver::File as u8,
        ))?;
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
    let projected = projected(planned, projection);
    // a filled output takes its grid from the output, not its members
    let filled = match planned.fills() {
        true => super::fill::grid(py, planned, output)?,
        false => None,
    };
    if projected && let Some(grid) = &filled {
        let manager = python!(py, "dasrust._engine", "get_coord_manager")?;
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
    let down = planned.plan.descends(output);
    if down {
        let order = planned.plan.order_on_grid(output);
        managers = order.iter().map(|&k| managers[k].clone()).collect();
    }
    let options = match managers.len() {
        1 => None,
        _ => Some(planned.merge_py(py)?),
    };
    let coords = python!(py, "dasrust.core._members", "joined_managers")?.call1((
        PyList::new(py, managers)?,
        dim,
        options,
        down,
    ))?;
    let row = PyDict::new(py);
    if let Some(s) = &planned.plan.stretches[output] {
        row.set_item(format!("_{dim}_stretch"), spec(py, s)?)?;
    }
    python!(py, "dasrust.core._members", "finished_coords")?
        .call1((coords, dim, row, filled, projection))?
        .extract()
        .map_err(Into::into)
}

/// The coordinates with `name` alone where one is named (`_project_manager`);
/// None where they hold no `name`.
fn alone<'py>(
    py: Python<'py>,
    coords: Bound<'py, PyAny>,
    name: Option<&str>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    python!(py, "dasrust.core._members", "alone")?
        .call1((coords, name))?
        .extract()
        .map_err(Into::into)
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
    python!(py, "dasrust.core._members", "recovered")?
        .call1((coords,))
        .map(Some)
}

/// An output on its stretch's grid, the labels the grid moves joining its
/// id (`_on_stretch_grid`).
pub(in crate::spool) fn on_grid<'py>(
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
    python!(py, "dasrust.core._members", "on_grid")?.call1((patch, dim, row))
}
