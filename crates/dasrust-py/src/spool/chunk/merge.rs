//! Members merged or concatenated along the plan's dimension, as
//! dascore's assembler joins them, and the `concatenate` verb.

use std::collections::HashMap;
use std::sync::Arc;

use dasrust_core::assemble::{self, collapse};
use dasrust_core::catalog::residual::Residuals;
use dasrust_core::catalog::view::{Memory, Spec, View};
use dasrust_core::plan::derived;
use dasrust_core::plan::output::{Conflict, Mode};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

use super::collapse::over;
use super::report::{PyUnits, config_kinds, group_of};
use super::union::token;
use super::{Planned, Source, State, spool_of, state};
use crate::convert::numpy;
use crate::errors::{Raised, dascore, warn_with};
use crate::py::{Maybe, none};

/// Merge member patches with Python's coordinate and attribute helpers,
/// from the top label where the output's grid runs `down`.
pub(super) fn merge<'py>(
    py: Python<'py>,
    planned: &Planned,
    patches: &[Bound<'py, PyAny>],
    (streamed, down): (bool, bool),
) -> PyResult<Bound<'py, PyAny>> {
    let dim = planned.plan.dim.as_str();
    let preparing = python!(py, "dasrust.core._assembly", "prepare_merge")?.call1((
        dim,
        PyList::new(py, patches)?,
        streamed,
        down,
    ))?;
    let prepared = joined_preparation(preparing)?;
    let coords: Vec<Bound<'py, PyAny>> = prepared.getattr("coords")?.extract()?;
    let attrs = prepared.getattr("attrs")?;
    let split = python!(py, "dasrust._borrowed", "_split_coord_merge_kwargs")?
        .call1((planned.merge_py(py)?,))?;
    let (attr_kwargs, coord_kwargs) = (
        split.get_item(0)?.cast_into::<PyDict>()?,
        split.get_item(1)?.cast_into::<PyDict>()?,
    );
    let coords = merged_coord(py, dim, &coords, &coord_kwargs, down)?;
    python!(py, "dasrust._borrowed", "warn_if_histories_differ")?.call1((attrs, "Merging"))?;
    python!(py, "dasrust.core._assembly", "finish_merge")?.call1((
        dim,
        prepared,
        coords,
        attr_kwargs,
        coord_kwargs,
        PyTuple::new(py, planned.stamped(py))?,
    ))
}

/// The members' coordinates merged along `dim`, as dascore's
/// `_get_merged_coord` merges them: the dimension's coordinates joined as
/// segments, else, out of order, by their values; dascore's join refuses
/// dasrust's coordinates, so dasrust's joins them. Members of one sample
/// state no direction, and dascore joins theirs from the lowest label up:
/// where their grid runs `down`, they are given from the top one and what
/// was joined is turned over.
pub fn merged_coord<'py>(
    py: Python<'py>,
    dim: &str,
    coords: &[Bound<'py, PyAny>],
    kwargs: &Bound<'py, PyDict>,
    down: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let mut members: Vec<Bound<'py, PyAny>> = coords
        .iter()
        .map(|c| c.getattr("coord_map")?.get_item(dim))
        .collect::<PyResult<_>>()?;
    let mut turned = down;
    for member in &members {
        turned = turned && !member.getattr("reverse_sorted")?.is_truthy()?;
    }
    if turned {
        members.reverse();
    }
    let merge = python!(py, "dasrust._borrowed", "merge_coord_managers")?;
    let kwargs = kwargs.copy()?;
    kwargs.set_item("dim", dim)?;
    match python!(py, "dasrust._engine", "concat_coords")?.call1(PyTuple::new(py, &members)?) {
        Ok(joined) => kwargs.set_item("dim_coord", joined)?,
        Err(e) if e.is_instance(py, python!(py, "dascore.exceptions", "CoordError")?) => {}
        Err(e) => return Err(e),
    }
    let merged = merge.call((PyList::new(py, coords)?,), Some(&kwargs))?;
    if !turned {
        return Ok(merged);
    }
    python!(py, "dasrust._engine", "get_coord_manager")?
        .call1((merged,))?
        .call_method1("flip", (dim,))
}

/// Concatenate patches in order along a dimension.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#concatenate>.
#[pyfunction]
#[pyo3(signature = (spool, check_behavior = None, *, conflict = Maybe::Omitted, group = None, **kwargs))]
pub fn spool_concatenate<'py>(
    spool: &Bound<'py, PyAny>,
    check_behavior: Option<Bound<'py, PyAny>>,
    conflict: Maybe<'py>,
    group: Option<Bound<'py, PyAny>>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    use dasrust_core::plan::concat;
    let py = spool.py();
    if check_behavior.is_some_and(|x| !x.is_none()) {
        let msg = "check_behavior is deprecated and ignored by Spool.concatenate: patches which \
                   cannot be concatenated together are placed in separate outputs. Drop the \
                   argument.";
        let category = py.get_type::<pyo3::exceptions::PyDeprecationWarning>();
        PyErr::warn(py, &category, &std::ffi::CString::new(msg)?, 2)?;
    }
    let s = state(spool)?;
    s.get().check(py)?;
    let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
    let param = |m: String| dascore(py, "ParameterError", m);
    if kwargs.len() != 1 {
        let keys = python!(py, "builtins", "sorted")?.call1((&kwargs,))?;
        return Err(param(format!(
            "concatenate requires exactly one dimension keyword, got {}",
            keys.repr()?
        )));
    }
    let conflict = conflict.or(PyString::new(py, "raise").into_any());
    python!(py, "dasrust._borrowed", "validate_conflict")?.call1((&conflict,))?;
    let (name, value) = kwargs.iter().next().expect("one keyword");
    let name: String = name.extract()?;
    let value = if value.is(py.Ellipsis()) {
        none(py)
    } else {
        value
    };
    let integer = python!(py, "numbers", "Integral")?;
    let count = if value.is_none() {
        None
    } else if value.is_instance(integer)? && !value.is_instance_of::<pyo3::types::PyBool>()
        || value.is_instance_of::<pyo3::types::PyBool>()
    {
        let count: i64 = value.extract()?;
        if count < 1 {
            return Err(param(
                "The number of patches per concatenated output must be at least 1.".into(),
            ));
        }
        Some(count as usize)
    } else {
        return Err(param(format!(
            "The number of patches per concatenated output is a whole number; got {}. Pass \
             None to put a whole partition in one output.",
            value.repr()?
        )));
    };
    let (kinds, _) = config_kinds(py)?;
    let group = group_of(group.as_ref())?;
    let conflict_kind = Conflict::named(&conflict.extract::<String>()?);
    let (over, reads) = over(py, &s, &name)?;
    reads.warn(py)?;
    let collapsing = over.raw;
    let rel = over.rel.clone();
    let cands = over.cands.clone();
    // a collapse's members join as segments of their outputs' runs
    let runs = match collapsing {
        true => over.index_runs(&name),
        false => HashMap::new(),
    };
    let args = concat::Args {
        name: &name,
        count,
        conflict: conflict_kind,
        group: group.as_deref(),
        kind_names: &kinds,
        runs: &runs,
    };
    let mut units = PyUnits { py };
    let planned = if collapsing {
        concat::plan(
            &collapse::numbered(&rel),
            &collapse::numbered(&cands),
            &args,
            &mut units,
        )
    } else {
        concat::plan(&rel, &cands, &args, &mut units)
    };
    let plan = planned.raised(py)?;
    for w in &plan.warnings {
        warn_with(py, w, &[])?;
    }
    let stale = over.trimmed(&s.get().residuals);
    let token = token();
    let parents = over.parents();
    let outputs_rel = derived::outputs(
        (&rel, &parents),
        &plan,
        &name,
        &stale,
        over.ranged.as_deref(),
        &token,
        conflict_kind,
    )
    .raised(py)?;
    let members = plan.members_by_output();
    let source = Planned {
        plan: assemble::Planned {
            mode: Mode::Concat,
            count,
            conflict: conflict_kind,
            rows: rel,
            dim: name,
            raw: collapsing,
            ranged: over.ranged,
            origins: over.origins,
            restated: over.restated,
            stretches: vec![None; plan.outputs.len()],
            members,
        },
        parent: over.parent,
        outer: over.outer,
        merge: None,
        windows: None,
        stamps: vec![],
        held: Default::default(),
    };
    let view = View::new(Arc::new(Memory::of(outputs_rel)), Spec::default());
    let out = State::new(
        view,
        Source::Plan(super::Held::new(py, source)?),
        Residuals::default(),
    );
    spool_of(spool, out)
}

/// Reconcile the planned members, then concatenate them in their order.
pub(super) fn concatenated<'py>(
    py: Python<'py>,
    plan: &assemble::Planned,
    patches: Vec<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let preparing = python!(py, "dasrust.core._assembly", "prepare_concatenated")?.call1((
        PyList::new(py, patches)?,
        plan.dim.as_str(),
        plan.count,
        plan.conflict.name(),
    ))?;
    let prepared = joined_preparation(preparing)?;
    python!(py, "dasrust._borrowed", "warn_if_histories_differ")?
        .call1((prepared.getattr("members")?, "Concatenating"))?;
    python!(py, "dasrust.core._assembly", "finish_concatenated")?.call1((prepared,))
}

/// Run the yielded data join with assembly frames suspended, so fallback
/// warnings keep the public caller. Sending the result yields the prepared members.
fn joined_preparation<'py>(preparing: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let (call, args): (Bound<'py, PyAny>, Bound<'py, PyTuple>) =
        preparing.call_method0("__next__")?.extract()?;
    let data = call.call1(args)?;
    preparing.call_method1("send", (data,))
}

/// Quiet coordinate recovery through the native manager merge boundary.
#[pyfunction]
pub fn assembly_coords<'py>(
    py: Python<'py>,
    dim: &str,
    coords: Vec<Bound<'py, PyAny>>,
    options: &Bound<'py, PyDict>,
    down: bool,
) -> PyResult<Bound<'py, PyAny>> {
    merged_coord(py, dim, &coords, options, down)
}

/// Join prepared members without changing the engine's lazy-array handling.
#[pyfunction]
pub fn assembly_join<'py>(
    py: Python<'py>,
    patches: Vec<Bound<'py, PyAny>>,
    axis: usize,
    streamed: bool,
) -> PyResult<Bound<'py, PyAny>> {
    join(py, &patches, axis, streamed)
}

/// Construct an assembled patch inside its operation and on its first backend.
#[pyfunction]
pub fn assembly_patch<'py>(
    first: &Bound<'py, PyAny>,
    data: &Bound<'py, PyAny>,
    coords: &Bound<'py, PyAny>,
    attrs: &Bound<'py, PyAny>,
    dims: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = first.py();
    let kwargs = PyDict::new(py);
    kwargs.set_item("data", data)?;
    kwargs.set_item("coords", coords)?;
    kwargs.set_item("attrs", attrs)?;
    kwargs.set_item("dims", dims)?;
    let out = crate::patch::new_patch(&kwargs)?;
    let backend = first.getattr("_backend")?;
    if backend.is_none() {
        return Ok(out);
    }
    super::backend::on(out, &backend)
}

/// Members' data laid end to end along an axis: in memory where every
/// member's is, as dascore's buffer copies them, else joined lazily where
/// they are, the in-memory ones as arrays of what they hold. Members of
/// several dtypes a stream merges are promoted a member at a time, each
/// rounded where that chain first rounds it, in memory, as dascore's
/// buffer holds them (`_cast_chain`).
fn join<'py>(
    py: Python<'py>,
    patches: &[Bound<'py, PyAny>],
    axis: usize,
    streamed: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let np = numpy(py)?;
    let lazy = python!(py, "dasrust._engine", "LazyArray")?;
    // unread dasrust arrays join as the recipes they are
    let data: Vec<Bound<'py, PyAny>> = patches
        .iter()
        .map(|p| crate::array::as_lazy(p.getattr("_data")?))
        .collect::<PyResult<_>>()?;
    let dtypes = data
        .iter()
        .map(|d| d.getattr("dtype"))
        .collect::<PyResult<Vec<_>>>()?;
    let mut mixed = false;
    for d in &dtypes[1..] {
        mixed |= d.ne(&dtypes[0])?;
    }
    // another library's arrays are cast and joined there, as dascore's
    // join takes them; dasrust's are read, as dascore's lazy arrays load
    let is_foreign = python!(py, "dasrust._borrowed", "is_foreign")?;
    let mut foreign = vec![];
    for d in &data {
        let ours = d.is_instance_of::<crate::array::Array>() || d.is_instance(lazy)?;
        foreign.push(!ours && is_foreign.call1((d,))?.is_truthy()?);
    }
    let joined = |arrays: &[Bound<'py, PyAny>]| match foreign.contains(&true) {
        true => python!(py, "dasrust._borrowed", "join")?.call1((PyList::new(py, arrays)?, axis)),
        false => np
            .getattr("concatenate")?
            .call1((PyList::new(py, arrays)?, axis)),
    };
    if streamed && mixed {
        let (dtype, casts) = super::indexed::cast_chain(py, dtypes)?;
        let on_library = python!(py, "dasrust._borrowed", "cast_on_library")?;
        let mut cast = vec![];
        for ((d, via), &elsewhere) in data.iter().zip(casts.try_iter()?).zip(&foreign) {
            let (mut array, via) = (d.clone(), via?);
            if !elsewhere {
                array = np.getattr("asarray")?.call1((d,))?;
            } else {
                let loaded_to = python!(py, "dasrust._borrowed", "_loaded_to")?;
                cast.push(loaded_to.call1((array, &dtype, via))?);
                continue;
            }
            if !via.is_none() {
                array = on_library.call1((array, via))?;
            }
            cast.push(on_library.call1((array, &dtype))?);
        }
        return joined(&cast);
    }
    let mut any_lazy = false;
    for d in &data {
        any_lazy |= d.is_instance(lazy)?;
    }
    if !any_lazy {
        return joined(&data);
    }
    let data: Vec<Bound<'py, PyAny>> = data
        .into_iter()
        .map(|d| {
            if d.is_instance(lazy)? {
                Ok(d)
            } else {
                lazy.call1((np.getattr("asarray")?.call1((d,))?,))
            }
        })
        .collect::<PyResult<_>>()?;
    python!(py, "dasrust._engine", "lazy_concat")?.call1((PyList::new(py, &data)?, axis))
}
