//! Members merged or concatenated along the plan's dimension, as
//! dascore's assembler joins them, and the `concatenate` verb.

use std::collections::HashMap;
use std::sync::Arc;

use daso3_core::assemble::{self, collapse};
use daso3_core::catalog::residual::Residuals;
use daso3_core::catalog::view::{Memory, Spec, View};
use daso3_core::plan::derived;
use daso3_core::plan::output::{Conflict, Mode};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyRange, PyString, PyTuple};

use super::collapse::over;
use super::report::{PyUnits, config_kinds, group_of};
use super::union::token;
use super::{Planned, Source, State, spool_of, state};
use crate::convert::numpy;
use crate::errors::{Raised, dascore, warn_with};
use crate::py::{Maybe, coord_map, kwarg, none};

/// Members merged along the plan's dimension, as dascore's assembler
/// merges them: the first member's units, its axes' order, the data laid
/// end to end and promoted a member at a time, the coordinates and attrs
/// merged under the plan's `conflict`.
pub(super) fn merge<'py>(
    py: Python<'py>,
    planned: &Planned,
    patches: &[Bound<'py, PyAny>],
    streamed: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let dim = planned.plan.dim.as_str();
    let mut target: Option<Bound<'py, PyAny>> = None;
    let mut aligned = vec![];
    let dims: Bound<'py, PyAny> = patches[0].getattr("dims")?;
    for p in patches {
        let mut p = p.clone();
        let match_units = python!(py, "dascore.utils.patch_assembly", "_match_merge_units")?;
        let out = match_units.call1((&p, dim, target.clone()))?;
        p = out.get_item(0)?;
        target = Some(out.get_item(1)?).filter(|x| !x.is_none());
        if !p.getattr("dims")?.eq(&dims)? {
            p = p.call_method1(
                "transpose",
                PyTuple::new(py, dims.try_iter()?.collect::<PyResult<Vec<_>>>()?)?,
            )?;
        }
        aligned.push(p);
    }
    let axis: usize = dims.call_method1("index", (dim,))?.extract()?;
    refuse_mixed(py, &aligned, "Merging patches")?;
    // data follow the merged coordinate's order; attrs keep plan order
    let (mins, mut reverse) = (PyList::empty(py), false);
    for p in &aligned {
        let coord = p.call_method1("get_coord", (dim,))?;
        reverse |= coord.getattr("reverse_sorted")?.is_truthy()?;
        mins.append(coord.call_method0("min")?)?;
    }
    let sort = PyDict::new(py);
    sort.set_item("key", mins.getattr("__getitem__")?)?;
    sort.set_item("reverse", reverse)?;
    let order: Vec<usize> = python!(py, "builtins", "sorted")?
        .call((PyRange::new(py, 0, aligned.len() as isize)?,), Some(&sort))?
        .extract()?;
    let ordered: Vec<_> = order.iter().map(|&k| aligned[k].clone()).collect();
    let joined = join(py, &ordered, axis, streamed)?;
    let coords: Vec<Bound<'py, PyAny>> = aligned
        .iter()
        .map(|p| p.getattr("coords"))
        .collect::<PyResult<_>>()?;
    let attrs: Vec<Bound<'py, PyAny>> = aligned
        .iter()
        .map(|p| p.getattr("attrs"))
        .collect::<PyResult<_>>()?;
    let split = python!(py, "dascore.utils.patch", "_split_coord_merge_kwargs")?
        .call1((planned.merge_py(py)?,))?;
    let (attr_kwargs, coord_kwargs) = (
        split.get_item(0)?.cast_into::<PyDict>()?,
        split.get_item(1)?.cast_into::<PyDict>()?,
    );
    let merged_coords = merged_coord(py, dim, &coords, &coord_kwargs)?;
    python!(py, "dascore.utils.attrs", "warn_if_histories_differ")?
        .call1((PyList::new(py, &attrs)?, "Merging"))?;
    // the attrs a cut states are its outputs' own, not their members'
    attr_kwargs.set_item("drop_attrs", PyTuple::new(py, planned.stamped(py))?)?;
    // what the merge did: each member's offset along the dimension
    let mut offsets = vec![0usize; aligned.len()];
    let mut at = 0usize;
    for &k in &order {
        offsets[k] = at;
        at += aligned[k]
            .getattr("shape")?
            .get_item(axis)?
            .extract::<usize>()?;
    }
    let layout = python!(py, "dascore.utils.patch", "merge_layout")?.call1((
        dim,
        offsets,
        coord_kwargs.get_item("conflict")?,
    ))?;
    attr_kwargs.set_item("merge_params", layout)?;
    let merged_attrs = python!(py, "dascore.utils.attrs", "combine_patch_attrs")?
        .call((PyList::new(py, &attrs)?,), Some(&attr_kwargs))?;
    let manager = python!(py, "daso3._engine", "get_coord_manager")?.call1((merged_coords,))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("data", joined)?;
    kwargs.set_item("coords", manager)?;
    kwargs.set_item("attrs", merged_attrs)?;
    kwargs.set_item("dims", python!(py, "builtins", "list")?.call1((dims,))?)?;
    on_first_backend(crate::patch::new_patch(&kwargs)?, &patches[0])
}

/// The members' coordinates merged along `dim`, as dascore's
/// `_get_merged_coord` merges them: the dimension's coordinates joined as
/// segments, else, out of order, by their values; dascore's join refuses
/// daso3's coordinates, so daso3's joins them.
pub fn merged_coord<'py>(
    py: Python<'py>,
    dim: &str,
    coords: &[Bound<'py, PyAny>],
    kwargs: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let members: Vec<Bound<'py, PyAny>> = coords
        .iter()
        .map(|c| c.getattr("coord_map")?.get_item(dim))
        .collect::<PyResult<_>>()?;
    let merge = python!(py, "dascore.utils.coordmanager", "merge_coord_managers")?;
    let kwargs = kwargs.copy()?;
    kwargs.set_item("dim", dim)?;
    match python!(py, "daso3._engine", "concat_coords")?.call1(PyTuple::new(py, &members)?) {
        Ok(joined) => kwargs.set_item("dim_coord", joined)?,
        Err(e) if e.is_instance(py, python!(py, "dascore.exceptions", "CoordError")?) => {}
        Err(e) => return Err(e),
    }
    merge.call((PyList::new(py, coords)?,), Some(&kwargs))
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
    use daso3_core::plan::concat;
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
    python!(py, "dascore.utils.attrs", "validate_conflict")?.call1((&conflict,))?;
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

/// The members of a concat output joined as dascore's
/// `concatenate_planned` joins them: coordinates other than the dimension
/// reconciled or refused, the attrs folded under `conflict`, data units
/// made the first stated, then the dimension joined (a new one gaining a
/// sample per member) and the data laid end to end.
pub(super) fn concatenated<'py>(
    py: Python<'py>,
    plan: &assemble::Planned,
    patches: Vec<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let dim = plan.dim.as_str();
    let conflict = PyString::new(py, plan.conflict.name());
    let mut patches: Vec<Bound<'py, PyAny>> = patches
        .into_iter()
        .map(|p| p.call_method0("drop_private_coords"))
        .collect::<PyResult<_>>()?;
    let first_dims = patches[0].getattr("dims")?;
    // the other coordinates: equal, or a rider every member states alike
    let mut names: Vec<String> = vec![];
    for p in &patches {
        for k in coord_map(p)?.call_method0("keys")?.try_iter()? {
            let k: String = k?.extract()?;
            if k != dim && !names.contains(&k) {
                names.push(k);
            }
        }
    }
    names.sort();
    let mut unreconciled: Vec<String> = vec![];
    for name in &names {
        let holders: Vec<&Bound<'py, PyAny>> = patches
            .iter()
            .filter(|p| coord_map(p).and_then(|m| m.contains(name)).unwrap_or(false))
            .collect();
        let dim_of = |p: &Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> {
            p.getattr("coords")?.getattr("dim_map")?.get_item(name)
        };
        let coord_of =
            |p: &Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> { coord_map(p)?.get_item(name) };
        let cdims = dim_of(holders[0])?;
        let mut bad = false;
        for h in &holders {
            if !dim_of(h)?.eq(&cdims)? {
                bad = true;
            }
        }
        if !bad && cdims.contains(dim)? {
            bad = holders.len() != patches.len();
        } else if !bad {
            let reference = coord_of(holders[0])?;
            for h in &holders {
                if coord_of(h)?.ne(&reference)? {
                    bad = true;
                }
            }
        }
        if bad {
            unreconciled.push(name.clone());
            continue;
        }
        // one every holder states alike rides along on the first member
        let first_holds = coord_map(&patches[0])?.contains(name)?;
        if !cdims.contains(dim)? && holders.len() != patches.len() && !first_holds {
            let update = PyDict::new(py);
            update.set_item(name, (&cdims, coord_of(holders[0])?))?;
            let coords = patches[0]
                .getattr("coords")?
                .call_method("update", (), Some(&update))?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("coords", coords)?;
            patches[0] = patches[0].call_method("update", (), Some(&kwargs))?;
        }
    }
    if !unreconciled.is_empty() {
        let listed = PyList::new(py, &unreconciled)?;
        let msg = format!(
            "Cannot concatenate along {}: the coordinates {} cannot be reconciled — the patches \
             hold different values, attach them to different dimensions, or some patch does not \
             state them. Drop them before concatenating.",
            PyString::new(py, dim).repr()?,
            listed.repr()?
        );
        return Err(dascore(py, "CoordMergeError", msg));
    }
    let attrs_of = |ps: &[Bound<'py, PyAny>]| -> PyResult<Bound<'py, PyList>> {
        PyList::new(
            py,
            ps.iter()
                .map(|p| p.getattr("attrs"))
                .collect::<PyResult<Vec<_>>>()?,
        )
    };
    let kwargs = PyDict::new(py);
    kwargs.set_item("conflict", &conflict)?;
    let mut attrs = python!(py, "dascore.utils.attrs", "combine_patch_attrs")?
        .call((attrs_of(&patches)?,), Some(&kwargs))?;
    // data units: the first any member states, the rest converted
    let missing = python!(py, "dascore.utils.attrs", "_is_missing")?;
    let quantity = python!(py, "dascore.units", "get_quantity")?;
    let mut kept: Option<Bound<'py, PyAny>> = None;
    for p in &patches {
        let units = p.getattr("attrs")?.getattr("data_units")?;
        if !missing.call1((&units,))?.is_truthy()? {
            kept = Some(units);
            break;
        }
    }
    if let Some(kept) = kept {
        let same = quantity.call1((&kept,))?.str()?;
        for p in patches.iter_mut() {
            let units = p.getattr("attrs")?.getattr("data_units")?;
            if !quantity
                .call1((&units,))?
                .str()?
                .as_any()
                .eq(same.as_any())?
            {
                *p = p.call_method1("convert_units", (&kept,))?;
            }
        }
        attrs = attrs.call_method("update", (), Some(&kwarg(py, "data_units", &kept)?))?;
    }
    let arguments = PyDict::new(py);
    arguments.set_item("arguments", ((dim, plan.count),))?;
    arguments.set_item("conflict", &conflict)?;
    let operation =
        python!(py, "dascore.utils.identity", "operation_id")?.call1(("Concatenate", arguments))?;
    let first = patches[0].clone();
    let new_dim = !first_dims.contains(dim)?;
    let (data, coords, dims) = if new_dim {
        refuse_mixed(py, &patches, "Joining patches")?;
        let arrays: Vec<Bound<'py, PyAny>> = patches
            .iter()
            .map(|p| p.getattr("data"))
            .collect::<PyResult<_>>()?;
        let dims = PyTuple::new(
            py,
            first_dims
                .try_iter()?
                .chain(std::iter::once(Ok(PyString::new(py, dim).into_any())))
                .collect::<PyResult<Vec<_>>>()?,
        )?;
        let axis = dims.len() - 1;
        let lazy = python!(py, "dascore.lazy.array", "LazyArray")?;
        let any_lazy = arrays.iter().try_fold(false, |found, array| {
            Ok::<_, PyErr>(found || array.is_instance(lazy)?)
        })?;
        let arrays = PyList::new(py, arrays)?;
        let joined = if any_lazy {
            python!(py, "dascore.lazy.array", "join")?.call1((arrays, axis, true))?
        } else {
            numpy(py)?.getattr("stack")?.call1((arrays, axis))?
        };
        let update = PyDict::new(py);
        update.set_item(dim, (dim, patches.len()))?;
        let coords = first
            .getattr("coords")?
            .call_method("update", (), Some(&update))?;
        (joined, coords, dims.into_any())
    } else {
        let members: Vec<Bound<'py, PyAny>> = patches
            .iter()
            .map(|p| p.call_method1("get_coord", (dim,)))
            .collect::<PyResult<_>>()?;
        let lowest = python!(py, "dascore.utils.patch", "_lowest_units")?
            .call1((PyList::new(py, &members)?,))?;
        let mut units = lowest;
        if units.is_none() {
            for m in &members {
                let u = m.getattr("units")?;
                if !u.is_none() {
                    units = u;
                    break;
                }
            }
        }
        let members: Vec<Bound<'py, PyAny>> = if units.is_none() {
            members
        } else {
            members
                .into_iter()
                .map(|m| {
                    if m.getattr("units")?.is_none() {
                        Ok(m)
                    } else {
                        m.call_method1("convert_units", (&units,))
                    }
                })
                .collect::<PyResult<_>>()?
        };
        let joined = joined_coord(py, &members, dim, &units)?;
        let update = PyDict::new(py);
        update.set_item(dim, joined)?;
        update.update(riders(py, &patches, dim)?.as_mapping())?;
        let coords = first
            .getattr("coords")?
            .call_method("update", (), Some(&update))?;
        let axis: usize = first_dims.call_method1("index", (dim,))?.extract()?;
        refuse_mixed(py, &patches, "Joining patches")?;
        let joined = join(py, &patches, axis, false)?;
        (joined, coords, first_dims.clone())
    };
    let all = attrs_of(&patches)?;
    python!(py, "dascore.utils.attrs", "warn_if_histories_differ")?
        .call1((&all, "Concatenating"))?;
    let attrs = python!(py, "dascore.utils.patch", "_maybe_add_history_str")?
        .call1((attrs, "concatenate"))?;
    let attrs = python!(py, "dascore.utils.identity", "stamp")?.call1((attrs, all, operation))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("data", data)?;
    kwargs.set_item("attrs", attrs)?;
    kwargs.set_item("coords", coords)?;
    kwargs.set_item("dims", dims)?;
    on_first_backend(crate::patch::new_patch(&kwargs)?, &first)
}

/// dascore's refusal of members whose arrays are of different array
/// libraries, before any is read (`_refuse_mixed`).
fn refuse_mixed(py: Python<'_>, patches: &[Bound<'_, PyAny>], doing: &str) -> PyResult<()> {
    let data: Vec<Bound<'_, PyAny>> = patches
        .iter()
        .map(|p| p.getattr("_data"))
        .collect::<PyResult<_>>()?;
    python!(py, "dascore.backends", "_refuse_mixed")?.call1((PyList::new(py, data)?, doing))?;
    Ok(())
}

/// A patch made of several on the backend of the first, as dascore's are.
fn on_first_backend<'py>(
    out: Bound<'py, PyAny>,
    first: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let backend = first.getattr("_backend")?;
    if backend.is_none() {
        return Ok(out);
    }
    super::backend::on(out, &backend)
}

/// The coordinates riding the dimension, each joined along it as its
/// dimension is: in the units of the member lowest along it, a member
/// stating none taking the others' kind (`_concatenate_group`).
fn riders<'py>(
    py: Python<'py>,
    patches: &[Bound<'py, PyAny>],
    dim: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let dim_map = patches[0].getattr("coords")?.getattr("dim_map")?;
    for item in dim_map.call_method0("items")?.try_iter()? {
        let (name, cdims): (String, Bound<'py, PyTuple>) = item?.extract()?;
        if name == dim || !cdims.contains(dim)? {
            continue;
        }
        let mut members: Vec<Bound<'py, PyAny>> = patches
            .iter()
            .map(|p| p.call_method1("get_coord", (&name,)))
            .collect::<PyResult<_>>()?;
        let lowest = python!(py, "dascore.utils.patch", "_lowest_units")?;
        let units = match lowest.call1((PyList::new(py, &members)?,)) {
            Ok(units) => units,
            Err(e) => return Err(unjoinable(py, e, dim, &name)),
        };
        if !units.is_none() {
            members = members
                .into_iter()
                .map(|m| m.call_method1("convert_units", (&units,)))
                .collect::<PyResult<_>>()
                .map_err(|e| unjoinable(py, e, dim, &name))?;
        }
        let axis = cdims.index(dim)?;
        let arrays = python!(py, "dascore.utils.patch", "_joinable")?
            .call1((PyList::new(py, &members)?, dim))?;
        let values = numpy(py)?.getattr("concatenate")?.call1((arrays, axis))?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("data", values)?;
        kwargs.set_item("units", units)?;
        let joined = python!(py, "daso3._engine", "get_coord")?.call((), Some(&kwargs))?;
        out.set_item(name, (cdims, joined))?;
    }
    Ok(out)
}

/// The refusal of a rider whose members' units do not convert.
fn unjoinable(py: Python<'_>, e: PyErr, dim: &str, name: &str) -> PyErr {
    let pint = python!(py, "pint", "DimensionalityError")
        .map(|t| e.is_instance(py, t))
        .unwrap_or(false);
    let units = python!(py, "dascore.exceptions", "UnitError")
        .map(|t| e.is_instance(py, t))
        .unwrap_or(false);
    if !(pint || units) {
        return e;
    }
    let msg = format!(
        "Cannot concatenate along {}: the coordinate {} is stated in units which do not \
         convert to one another ({}). Pass conflict='drop' to leave it out.",
        PyString::new(py, dim)
            .repr()
            .map(|x| x.to_string())
            .unwrap_or_default(),
        PyString::new(py, name)
            .repr()
            .map(|x| x.to_string())
            .unwrap_or_default(),
        e.value(py)
    );
    dascore(py, "CoordMergeError", msg)
}

/// The members' coordinates of the dimension joined: in order, each its
/// own segment, else by their values, warning where they come out of order.
fn joined_coord<'py>(
    py: Python<'py>,
    members: &[Bound<'py, PyAny>],
    dim: &str,
    units: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let coord_error = python!(py, "dascore.exceptions", "CoordError")?;
    let concat = python!(py, "daso3._engine", "concat_coords")?.call1(PyTuple::new(py, members)?);
    if let Ok(joined) = &concat {
        let mut lows: Vec<Bound<'py, PyAny>> = vec![];
        for m in members {
            if m.getattr("degenerate")?.is_truthy()? {
                continue;
            }
            for seg in m.getattr("segments")?.try_iter()? {
                lows.push(seg?.call_method0("min")?);
            }
        }
        let listed = PyList::new(py, &lows)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("reverse", joined.getattr("reverse_sorted")?)?;
        let sorted = python!(py, "builtins", "sorted")?.call((&listed,), Some(&kwargs))?;
        if listed.eq(sorted)? {
            return Ok(joined.clone());
        }
    } else if let Err(e) = &concat
        && !e.is_instance(py, coord_error)
        && !e.is_instance_of::<pyo3::exceptions::PyTypeError>(py)
    {
        return Err(e.clone_ref(py));
    }
    let arrays =
        python!(py, "dascore.utils.patch", "_joinable")?.call1((PyList::new(py, members)?, dim))?;
    let values = numpy(py)?.getattr("concatenate")?.call1((arrays, 0))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("data", &values)?;
    kwargs.set_item("units", units)?;
    kwargs.set_item("snap", true)?;
    let joined = python!(py, "daso3._engine", "get_coord")?.call((), Some(&kwargs))?;
    let ordered =
        joined.getattr("sorted")?.is_truthy()? || joined.getattr("reverse_sorted")?.is_truthy()?;
    let partial = joined.getattr("_partial")?.is_truthy()?;
    let null = python!(py, "pandas", "isnull")?
        .call1((&values,))?
        .call_method0("any")?
        .is_truthy()?;
    if !(ordered || partial || null) {
        let msg = format!(
            "Concatenating along {}: gave labels out of order, as the patches overlap or are not in order.",
            PyString::new(py, dim).repr()?
        );
        let msg = msg.replace(": gave", " gave");
        let category = python!(py, "dascore.warnings", "DASCoreWarning")?;
        PyErr::warn(
            py,
            category.cast::<pyo3::types::PyType>()?,
            &std::ffi::CString::new(msg)?,
            2,
        )?;
    }
    Ok(joined)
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
    let lazy = python!(py, "daso3._engine", "LazyArray")?;
    // unread daso3 arrays join as the recipes they are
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
    // join takes them; daso3's are read, as dascore's lazy arrays load
    let is_foreign = python!(py, "dascore.utils.array_api", "is_foreign")?;
    let mut foreign = vec![];
    for d in &data {
        let ours = d.is_instance_of::<crate::array::Array>() || d.is_instance(lazy)?;
        foreign.push(!ours && is_foreign.call1((d,))?.is_truthy()?);
    }
    let joined = |arrays: &[Bound<'py, PyAny>]| match foreign.contains(&true) {
        true => python!(py, "dascore.lazy.array", "join")?.call1((PyList::new(py, arrays)?, axis)),
        false => np
            .getattr("concatenate")?
            .call1((PyList::new(py, arrays)?, axis)),
    };
    if streamed && mixed {
        let (dtype, casts) = super::indexed::cast_chain(py, dtypes)?;
        let on_library = python!(py, "dascore.lazy.array", "cast_on_library")?;
        let mut cast = vec![];
        for ((d, via), &elsewhere) in data.iter().zip(casts.try_iter()?).zip(&foreign) {
            let (mut array, via) = (d.clone(), via?);
            if !elsewhere {
                array = np.getattr("asarray")?.call1((d,))?;
            } else {
                let loaded_to = python!(py, "dascore.utils.patch_assembly", "_loaded_to")?;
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
    python!(py, "daso3._engine", "lazy_concat")?.call1((PyList::new(py, &data)?, axis))
}
