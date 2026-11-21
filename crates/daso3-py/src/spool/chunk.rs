//! `chunk`: the caller's arguments refused or resolved as dascore's
//! `build_chunk_plan` does, the plan the engine makes, and its outputs
//! assembled from their members when a row loads: each member read through
//! the spool it came from, trimmed to its slice, and the members laid end
//! to end with the engine's lazy join, labelled on their stretch's grid.

use std::sync::Arc;

use daso3_core::catalog::view::{Memory, Spec, View};
use daso3_core::plan::along::Units;
use daso3_core::plan::chunk::{self, Args, Conflict, Host, Length, Member, PartInfo, Stretch};
use daso3_core::plan::derived;
use daso3_core::plan::error::{Category, Result as PlanResult};
use daso3_core::plan::numbers::Num;
use daso3_core::plan::report::Tolerances;
use daso3_core::plan::seams::Tolerance;
use daso3_core::relation::defs::Bound as End;
use daso3_core::relation::{Relation, Resolver};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

use super::report::{PyTolerances, PyUnits, config_kinds, enveloped, group_of, plan_error};
use super::union::{token, trimmed};
use super::{Source, State, dascore_error, spool_of, state};
use crate::convert::numpy;
use crate::py::Maybe;

/// How a plan's outputs are assembled.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Members laid end to end, labelled on their stretch's grid.
    Chunk,
    /// Members joined as dascore's `concatenate_planned` joins them.
    Concat,
}

/// A plan's outputs, and what assembles each from its members.
pub struct Planned {
    pub mode: Mode,
    /// Rows per output, for a concatenation.
    pub count: Option<usize>,
    /// The spool the plan was made over, whose rows the members are.
    pub parent: Py<State>,
    /// Selections a member takes once its parent loads it: a collapsed
    /// plan's own view's.
    pub outer: Py<PyTuple>,
    pub rows: Arc<Relation>,
    pub dim: String,
    pub conflict: Py<PyAny>,
    pub merge: Py<PyDict>,
    /// Each output's slice of its stretch's grid, for a chunk.
    pub stretches: Vec<Option<Stretch>>,
    /// Each output's members, in plan order.
    pub members: Vec<Vec<Member>>,
}

/// A number as numpy reads it, with its strength (NEP 50).
pub fn num_of(value: &Bound<'_, PyAny>) -> PyResult<Option<Num>> {
    if value.is_none() {
        return Ok(None);
    }
    if value.is_exact_instance_of::<PyFloat>() {
        return Ok(Some(Num::WF(value.extract()?)));
    }
    if value.is_exact_instance_of::<PyInt>() {
        return Ok(Some(match value.extract::<i64>() {
            Ok(v) => Num::WI(v),
            Err(_) => Num::WF(value.extract::<f64>()?),
        }));
    }
    let np = numpy(value.py())?;
    if value.is_instance(&np.getattr("timedelta64")?)?
        || value.is_instance(&np.getattr("datetime64")?)?
    {
        let ns = value
            .call_method1("astype", ("m8[ns]",))?
            .call_method1("astype", ("int64",))?
            .extract::<i64>()?;
        return Ok(Some(Num::I(ns)));
    }
    let name = value.get_type().name()?.to_string();
    if name == "float32" {
        return Ok(Some(Num::F32(value.extract::<f64>()? as f32)));
    }
    if !value.is_instance_of::<PyFloat>()
        && let Ok(v) = value.extract::<i64>()
    {
        return Ok(Some(Num::I(v)));
    }
    Ok(Some(Num::F(value.extract::<f64>()?)))
}

/// The caller's arguments, resolved for the engine.
struct PyHost<'py> {
    units: PyUnits<'py>,
    tolerances: PyTolerances<'py>,
    max_shift: f64,
    name: String,
    value: Option<Bound<'py, PyAny>>,
    overlap: Option<Bound<'py, PyAny>>,
    failed: Option<PyErr>,
}

impl Units for PyHost<'_> {
    fn base(&mut self, unit: &str) -> PlanResult<String> {
        self.units.base(unit)
    }

    fn convert(&mut self, values: &[f64], from: &str, to: &str) -> PlanResult<Vec<f64>> {
        self.units.convert(values, from, to)
    }
}

impl Tolerances for PyHost<'_> {
    fn begin(&mut self) -> PlanResult<f64> {
        Ok(self.max_shift)
    }

    fn resolve(
        &mut self,
        kind: char,
        units: Option<Option<&str>>,
    ) -> PlanResult<Option<Tolerance>> {
        self.tolerances.resolve(kind, units)
    }
}

impl<'py> PyHost<'py> {
    /// One length or overlap: coerced to the dimension's dtype, a quantity
    /// converted to its units or, a data size, its bytes.
    fn length(&self, x: &Bound<'py, PyAny>, part: &PartInfo<'_>) -> PyResult<Length> {
        let py = x.py();
        let kind = part.kind;
        let quantity = python!(py, "dascore.units", "Quantity")?;
        let time = kind == 'M' || kind == 'm';
        if x.is_instance(quantity)? {
            if python!(py, "dascore.units", "is_data_size")?
                .call1((x,))?
                .is_truthy()?
            {
                let magnitude: f64 = x.getattr("magnitude")?.extract()?;
                let bytes: f64 = python!(py, "dascore.units", "get_byte_count")?
                    .call1((x.call_method0("__abs__")?,))?
                    .extract()?;
                return Ok(Length::Bytes(if magnitude < 0.0 { -bytes } else { bytes }));
            }
            if x.getattr("dimensionless")?.is_truthy()? {
                let msg = format!(
                    "Cannot chunk {} by {}: a dimensionless quantity has no meaning as a \
                     length. Use a data size (eg '25 MB') or the coordinate's units.",
                    PyString::new(py, &self.name).repr()?,
                    x.str()?
                );
                return Err(dascore_error(py, "UnitError", msg));
            }
            let dtype = numpy(py)?.getattr("dtype")?.call1((dtype_of(kind),))?;
            let units = match part.units {
                Some(u) => PyString::new(py, u).into_any(),
                None => py.None().into_bound(py),
            };
            let prefix = format!(
                "Cannot chunk {} by {}",
                PyString::new(py, &self.name).repr()?,
                x.str()?
            );
            let out = python!(py, "dascore.utils.gaps", "_quantity_to_dim_value")?
                .call1((x, dtype, units, prefix))?;
            return Ok(Length::Num(coerced(&out, time)?));
        }
        Ok(Length::Num(coerced(x, time)?))
    }
}

/// A numpy dtype spelling of a kind.
fn dtype_of(kind: char) -> &'static str {
    match kind {
        'M' => "datetime64[ns]",
        'm' => "timedelta64[ns]",
        'i' => "int64",
        _ => "float64",
    }
}

/// A length coerced as `_coerce_length_overlap` does: a duration for a
/// time-like dimension, else the number as given.
fn coerced(x: &Bound<'_, PyAny>, time: bool) -> PyResult<Num> {
    let py = x.py();
    let value = if time {
        python!(py, "dascore.utils.time", "to_timedelta64")?.call1((x,))?
    } else {
        x.clone()
    };
    num_of(&value)?.ok_or_else(|| pyo3::exceptions::PyTypeError::new_err("a length is needed"))
}

impl Host for PyHost<'_> {
    fn lengths(&mut self, part: &PartInfo<'_>) -> PlanResult<(Length, Option<Length>)> {
        let held = |e: PyErr, failed: &mut Option<PyErr>| {
            *failed = Some(e);
            daso3_core::plan::error::Error::new(
                daso3_core::plan::error::Class::Value,
                "the caller failed",
            )
        };
        let value = self.value.clone().expect("a length");
        let length = self
            .length(&value, part)
            .map_err(|e| held(e, &mut self.failed))?;
        let overlap = match self.overlap.clone() {
            Some(o) => Some(
                self.length(&o, part)
                    .map_err(|e| held(e, &mut self.failed))?,
            ),
            None => None,
        };
        Ok((length, overlap))
    }
}

/// Chunk the data in the spool along specified dimension.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#chunk>.
#[pyfunction]
#[pyo3(signature = (spool, overlap = None, keep_partial = None, snap_coords = Maybe::Omitted, tolerance = None, conflict = None, group = None, on_missing_dim = None, max_shift = None, **kwargs))]
#[allow(clippy::too_many_arguments)]
pub fn spool_chunk<'py>(
    spool: &Bound<'py, PyAny>,
    overlap: Option<Bound<'py, PyAny>>,
    keep_partial: Option<Bound<'py, PyAny>>,
    snap_coords: Maybe<'py>,
    tolerance: Option<Bound<'py, PyAny>>,
    conflict: Option<Bound<'py, PyAny>>,
    group: Option<Bound<'py, PyAny>>,
    on_missing_dim: Option<Bound<'py, PyAny>>,
    max_shift: Option<Bound<'py, PyAny>>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let unset = python!(py, "dascore.core.spool", "_UNSET")?;
    python!(py, "dascore.core.spool", "_warn_snap_coords")?
        .call1((snap_coords.or(unset.clone()),))?;
    let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
    let param = |m: String| dascore_error(py, "ParameterError", m);
    if kwargs.contains("on_incomplete")? {
        return Err(param(
            "chunk's on_incomplete was removed with its explicit windows; drop it, and pass \
             explicit windows to Spool.cut, which keeps incomplete windows' samples."
                .into(),
        ));
    }
    if kwargs.contains("fill_value")? {
        return Err(param(
            "chunk takes no fill_value: fill gaps first with Spool.fill_gaps, eg \
             spool.fill_gaps(time=10).chunk(time=60)."
                .into(),
        ));
    }
    let s = state(spool)?;
    s.get().check(py)?;
    if kwargs.len() != 1 {
        return Err(param(format!(
            "Chunking only supported along one dimension. You passed kwargs: {}",
            kwargs.str()?
        )));
    }
    let (name, value) = kwargs.iter().next().expect("one keyword");
    let name: String = name.extract()?;
    if !python!(py, "dascore.utils.explicit_ranges", "explicit_ranges")?
        .call1((&value,))?
        .is_none()
    {
        return Err(param(
            "chunk takes lengths only. For explicit (n, 2) windows use Spool.cut, which joins \
             each window, or Spool.select, which returns each source's matching part unjoined."
                .into(),
        ));
    }
    let conflict = conflict.unwrap_or_else(|| PyString::new(py, "raise").into_any());
    python!(py, "dascore.utils.attrs", "validate_conflict")?.call1((&conflict,))?;
    let mut tolerances = PyTolerances::new(py, &name, tolerance, max_shift.clone());
    let max_shift: f64 = {
        let given = tolerances.given.clone();
        if let Some(given) = &given {
            let kw = PyDict::new(py);
            kw.set_item("seam", true)?;
            let gap = python!(py, "dascore.utils.gaps", "GapTolerance")?
                .getattr("from_user")?
                .call((given, &name), Some(&kw))?;
            tolerances.gap = Some(gap);
        }
        python!(py, "dascore.utils.chunk_plan", "resolve_max_shift")?
            .call1((max_shift.clone(),))?
            .extract()?
    };
    let value = if value.is(py.Ellipsis()) {
        py.None().into_bound(py)
    } else {
        value
    };
    let check = python!(py, "dascore.utils.chunk_plan", "_validate_quantity")?;
    check.call1(("chunk value", &value, &name))?;
    check.call1(("overlap", overlap.clone(), &name))?;
    let merge = python!(py, "pandas", "isnull")?
        .call1((&value,))?
        .is_truthy()?;
    let overlap_given = overlap
        .as_ref()
        .is_some_and(|o| o.is_truthy().unwrap_or(true));
    let keep_partial = match &keep_partial {
        Some(k) => k.is_truthy()?,
        None => false,
    };
    if merge && (keep_partial || overlap_given) {
        return Err(param(
            "When chunk value is None (ie chunking is used for merging) keep_partial and \
             overlap are not supported."
                .into(),
        ));
    }
    if !merge {
        let timedelta = python!(py, "dascore.utils.time", "is_timedelta64")?.call1((&value,))?;
        let zero = if timedelta.is_truthy()? {
            python!(py, "dascore.utils.time", "to_timedelta64")?.call1((0,))?
        } else {
            PyInt::new(py, 0).into_any()
        };
        if value.le(zero)? {
            return Err(param("Chunk value must be greater than 0.".into()));
        }
    }
    let on_missing_dim = on_missing_dim.unwrap_or_else(|| PyString::new(py, "raise").into_any());
    python!(py, "dascore.utils.chunk_plan", "_validate_on_missing_dim")?
        .call1((&on_missing_dim,))?;
    let quantity = python!(py, "dascore.units", "Quantity")?;
    let per_partition = value.is_instance(quantity)?
        || overlap
            .as_ref()
            .is_some_and(|o| o.is_instance(quantity).unwrap_or(false));
    let (kinds, sampling) = config_kinds(py)?;
    let group = group_of(group.as_ref())?;
    let conflict_kind = match conflict.extract::<String>()?.as_str() {
        "drop" => Conflict::Drop,
        "keep_first" => Conflict::KeepFirst,
        _ => Conflict::Raise,
    };
    // re-chunking the plan's own dimension plans over its members
    let collapsed = collapse(py, s.get(), &name)?;
    let collapsing = collapsed.is_some();
    let (rel, cands, parent, outer) = match collapsed {
        Some(c) => c,
        None => (
            s.get().engine(py, |v| v.realized())?,
            s.get().engine(py, |v| v.ordered())?,
            s.clone().unbind(),
            PyTuple::empty(py).unbind(),
        ),
    };
    let stale: Vec<String> = trimmed(&s.get().view, &rel).into_iter().collect();
    let args = Args {
        name: &name,
        merge,
        keep_partial,
        conflict: conflict_kind,
        group: group.as_deref(),
        kind_names: &kinds,
        sampling_tolerance: sampling,
        raise_missing: on_missing_dim.extract::<String>()? == "raise",
        enveloped: enveloped(py, s.get(), &name)?,
        per_partition,
        data_size: value.is_instance(quantity)?
            && python!(py, "dascore.units", "is_data_size")?
                .call1((&value,))?
                .is_truthy()?,
        trimmed: &stale,
    };
    let mut host = PyHost {
        units: PyUnits { py, failed: None },
        tolerances,
        max_shift,
        name: name.clone(),
        value: (!merge).then(|| value.clone()),
        overlap: overlap.clone().filter(|o| !o.is_none()),
        failed: None,
    };
    let mut spread = false;
    let planned = if collapsing {
        chunk::plan(
            &numbered(&rel),
            &numbered(&cands),
            &args,
            &mut host,
            &mut spread,
        )
    } else {
        chunk::plan(&rel, &cands, &args, &mut host, &mut spread)
    };
    if spread {
        warn_spread(py, &host, &name)?;
    }
    let plan = match planned {
        Ok(p) => p,
        Err(e) => {
            if let Some(e) = host
                .failed
                .take()
                .or(host.units.failed.take())
                .or(host.tolerances.failed.take())
            {
                return Err(e);
            }
            let seconds = python!(py, "dascore.utils.time", "to_float")?
                .call1((&value,))
                .ok()
                .map(|x| x.str().map(|s| s.to_string()).unwrap_or_default())
                .unwrap_or_default();
            let seconds = PyString::new(py, &seconds);
            let shown = value.str()?;
            let mut e = e;
            e.message = e
                .message
                .replace("{value}", &shown.to_string())
                .replace("{seconds}", &seconds.to_string());
            return Err(plan_error(py, e, &[]));
        }
    };
    for w in &plan.warnings {
        let message = w.message.replace("{value}", &value.str()?.to_string());
        let category = match w.category {
            Category::Deprecation => py.get_type::<pyo3::exceptions::PyDeprecationWarning>(),
            _ => py.get_type::<pyo3::exceptions::PyUserWarning>(),
        };
        PyErr::warn(py, &category, &std::ffi::CString::new(message)?, 2)?;
    }
    let token = token();
    let stale: std::collections::HashSet<String> = stale.into_iter().collect();
    let outputs_rel = derived::chunked(&rel, &plan, &name, &stale, &token);
    let mut members: Vec<Vec<Member>> = vec![vec![]; plan.outputs.len()];
    let index: std::collections::HashMap<i64, usize> = plan
        .outputs
        .iter()
        .enumerate()
        .map(|(j, o)| (o.id, j))
        .collect();
    for m in &plan.members {
        members[index[&m.output]].push(m.clone());
    }
    let merge_kwargs = PyDict::new(py);
    merge_kwargs.set_item("conflict", &conflict)?;
    if let Some(gap) = &host.tolerances.gap {
        merge_kwargs.set_item("tolerance", gap)?;
    }
    merge_kwargs.set_item("max_shift", max_shift)?;
    let source = Planned {
        mode: Mode::Chunk,
        count: None,
        parent,
        outer,
        rows: rel,
        dim: name,
        conflict: conflict.unbind(),
        merge: merge_kwargs.unbind(),
        stretches: plan.outputs.iter().map(|o| o.stretch.clone()).collect(),
        members,
    };
    let view = View::new(Arc::new(Memory::of(outputs_rel)), Spec::default());
    let out = State::new(
        view,
        Source::Plan(Arc::new(source)),
        PyTuple::empty(py).unbind(),
    );
    spool_of(spool, out)
}

/// The warning that a tolerance spread labels across a gap.
fn warn_spread(py: Python<'_>, host: &PyHost<'_>, name: &str) -> PyResult<()> {
    let Some(gap) = &host.tolerances.gap else {
        return Ok(());
    };
    let count = gap.getattr("count")?;
    let shown = if count.is_none() {
        gap.getattr("excess")?.str()?.to_string()
    } else {
        python!(py, "builtins", "format")?
            .call1((count, "g"))?
            .extract::<String>()?
    };
    let msg = format!(
        "There is a gap in the patch along dimension {name} but a merge tolerance of {shown} \
         was used to force merging the patches. As a result, some chunked patches have their \
         labels spread evenly across the gap, lengthening their sampling step."
    );
    let category = py.get_type::<pyo3::exceptions::PyUserWarning>();
    PyErr::warn(py, &category, &std::ffi::CString::new(msg)?, 2)
}

/// A bound as the Python value a selection takes.
fn value_of<'py>(py: Python<'py>, b: &End, time: Option<bool>) -> PyResult<Bound<'py, PyAny>> {
    let np = numpy(py)?;
    Ok(match b {
        End::Num(x) => np.getattr("float64")?.call1((*x,))?,
        End::Ticks(t) => match time {
            Some(true) => np.getattr("datetime64")?.call1((*t, "ns"))?,
            _ => np.getattr("timedelta64")?.call1((*t, "ns"))?,
        },
        End::Str(s) => PyString::new(py, s).into_any(),
    })
}

/// A stretch slice as dascore's `_{dim}_stretch` spec states it.
fn spec<'py>(py: Python<'py>, s: &Stretch) -> PyResult<Option<Bound<'py, PyAny>>> {
    Ok(match s {
        Stretch::Labels => Some(PyString::new(py, "labels").into_any()),
        Stretch::Exact {
            grid,
            first,
            size,
            dtype,
        } => Some(
            (
                grid.origin,
                grid.num,
                grid.den,
                grid.count,
                grid.phase,
                *first,
                *size,
                &**dtype,
            )
                .into_pyobject(py)?
                .into_any(),
        ),
        Stretch::Float {
            origin,
            step,
            count,
            first,
            size,
            dtype,
        } => {
            let np = numpy(py)?;
            let f = |x: f64| np.getattr("float64")?.call1((x,));
            Some(
                PyTuple::new(
                    py,
                    [
                        f(*origin)?,
                        f(*step)?,
                        PyInt::new(py, 0).into_any(),
                        PyInt::new(py, *count).into_any(),
                        PyInt::new(py, 0).into_any(),
                        PyInt::new(py, *first).into_any(),
                        PyInt::new(py, *size).into_any(),
                        PyString::new(py, dtype).into_any(),
                    ],
                )?
                .into_any(),
            )
        }
    })
}

/// The output patch of a plan row, assembled from its members.
pub fn load_output<'py>(
    py: Python<'py>,
    planned: &Planned,
    output: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let dim = &planned.dim;
    let parent = planned.parent.get();
    let members = &planned.members[output];
    let time = match members.first().map(|m| &m.lo) {
        Some(End::Ticks(_)) => Some(parent_is_time(&planned.rows, dim)),
        _ => None,
    };
    let quantity = python!(py, "dascore.units", "get_quantity")?;
    let mut patches = vec![];
    for m in members {
        let mut patch = super::load::patch(py, parent, &planned.rows, m.row)?;
        let outer = planned.outer.bind(py);
        if !outer.is_empty() {
            patch = python!(py, "dascore.io.index.catalog", "apply_exact_residuals")?
                .call1((patch, outer))?;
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
        if m.modified
            && patch
                .getattr("coords")?
                .getattr("coord_map")?
                .contains(dim)?
        {
            let lo = value_of(py, &m.lo, time)?;
            let hi = value_of(py, &m.hi, time)?;
            let (lo, hi) = match (&m.units, &m.lo) {
                (Some(u), End::Num(_)) => {
                    let q = quantity.call1((&**u,))?;
                    (
                        lo.call_method1("__mul__", (&q,))?,
                        hi.call_method1("__mul__", (&q,))?,
                    )
                }
                _ => (lo, hi),
            };
            let kwargs = PyDict::new(py);
            kwargs.set_item(dim, PyTuple::new(py, [lo, hi])?)?;
            patch = patch.call_method("select", (), Some(&kwargs))?;
            // a file read the plan's window leaves empty is no patch
            let axis: usize = patch.call_method1("get_axis", (dim,))?.extract()?;
            let length: usize = patch.getattr("shape")?.get_item(axis)?.extract()?;
            let file = planned.rows.rows.resolver.value(m.row) == Resolver::File as u8;
            if length == 0 && file {
                let msg = "No patch remained after applying load filters; the requested range \
                           may have trimmed it to nothing.";
                return Err(dascore_error(py, "MissingPatchError", msg));
            }
        }
        patches.push(patch);
    }
    if planned.mode == Mode::Concat {
        return concatenated(py, planned, patches);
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
    let row = PyDict::new(py);
    if let Some(s) = &planned.stretches[output] {
        row.set_item(format!("_{dim}_stretch"), spec(py, s)?)?;
    }
    // relabelling is part of the merge the plan named, not another operation
    let stretched = |patch: Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> {
        let coords = patch.getattr("coords")?;
        let grid = python!(py, "dascore.utils.patch_assembly", "on_stretch_grid")?
            .call1((&coords, dim, &row))?;
        if grid.is(&coords) {
            return Ok(patch);
        }
        let context = python!(py, "dascore.utils.identity", "operation_context")?.call0()?;
        context.call_method0("__enter__")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("data", patch.getattr("data")?)?;
        kwargs.set_item("coords", grid)?;
        kwargs.set_item("attrs", patch.getattr("attrs")?)?;
        kwargs.set_item("dims", patch.getattr("dims")?)?;
        let out = python!(py, "daso3.core.patch", "Patch")?.call((), Some(&kwargs));
        context.call_method1("__exit__", (py.None(), py.None(), py.None()))?;
        out
    };
    if patches.len() == 1 {
        return stretched(patches.remove(0));
    }
    // members in the output coordinate's order
    let descending = members.iter().all(|m| {
        matches!(m.step, Some(End::Num(x)) if x < 0.0)
            || matches!(m.step, Some(End::Ticks(x)) if x < 0)
    });
    let mut order: Vec<usize> = (0..members.len()).collect();
    let key = |m: &Member| match m.lo {
        End::Num(x) => x,
        End::Ticks(t) => t as f64,
        End::Str(_) => 0.0,
    };
    order.sort_by(|&a, &b| {
        let (x, y) = (key(&members[a]), key(&members[b]));
        let o = x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal);
        if descending { o.reverse() } else { o }
    });
    let patches: Vec<Bound<'py, PyAny>> = order.iter().map(|&k| patches[k].clone()).collect();
    let merged = merge(py, planned, &patches)?;
    stretched(merged)
}

/// Whether a plan dimension's ticks are absolute times.
fn parent_is_time(rel: &Relation, dim: &str) -> bool {
    rel.coords_named(dim)
        .any(|c| c.family == daso3_core::relation::Family::Time)
}

/// Members merged along the plan's dimension, as dascore's assembler
/// merges them: the first member's units, its axes' order, the data laid
/// end to end and promoted a member at a time, the coordinates and attrs
/// merged under the plan's `conflict`.
fn merge<'py>(
    py: Python<'py>,
    planned: &Planned,
    patches: &[Bound<'py, PyAny>],
) -> PyResult<Bound<'py, PyAny>> {
    let dim = planned.dim.as_str();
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
    let joined = join(py, &aligned, axis)?;
    let coords: Vec<Bound<'py, PyAny>> = aligned
        .iter()
        .map(|p| p.getattr("coords"))
        .collect::<PyResult<_>>()?;
    let attrs: Vec<Bound<'py, PyAny>> = aligned
        .iter()
        .map(|p| p.getattr("attrs"))
        .collect::<PyResult<_>>()?;
    let split = python!(py, "dascore.utils.patch", "_split_coord_merge_kwargs")?
        .call1((planned.merge.bind(py),))?;
    let (attr_kwargs, coord_kwargs) = (
        split.get_item(0)?.cast_into::<PyDict>()?,
        split.get_item(1)?.cast_into::<PyDict>()?,
    );
    let merged_coords = python!(py, "dascore.utils.patch", "_get_merged_coord")?
        .call((dim, PyList::new(py, &coords)?), Some(&coord_kwargs))?;
    python!(py, "dascore.utils.attrs", "warn_if_histories_differ")?
        .call1((PyList::new(py, &attrs)?, "Merging"))?;
    attr_kwargs.set_item("drop_attrs", PyTuple::empty(py))?;
    attr_kwargs.set_item("merge_params", planned.merge.bind(py))?;
    let merged_attrs = python!(py, "dascore.utils.attrs", "combine_patch_attrs")?
        .call((PyList::new(py, &attrs)?,), Some(&attr_kwargs))?;
    let manager = python!(py, "daso3._engine", "get_coord_manager")?.call1((merged_coords,))?;
    let context = python!(py, "dascore.utils.identity", "operation_context")?.call0()?;
    context.call_method0("__enter__")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("data", joined)?;
    kwargs.set_item("coords", manager)?;
    kwargs.set_item("attrs", merged_attrs)?;
    kwargs.set_item("dims", python!(py, "builtins", "list")?.call1((dims,))?)?;
    let out = python!(py, "daso3.core.patch", "Patch")?.call((), Some(&kwargs));
    context.call_method1("__exit__", (py.None(), py.None(), py.None()))?;
    out
}

/// Concatenate patches in order along a dimension.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#concatenate>.
#[pyfunction]
#[pyo3(signature = (spool, check_behavior = None, *, conflict = None, group = None, **kwargs))]
pub fn spool_concatenate<'py>(
    spool: &Bound<'py, PyAny>,
    check_behavior: Option<Bound<'py, PyAny>>,
    conflict: Option<Bound<'py, PyAny>>,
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
    let param = |m: String| dascore_error(py, "ParameterError", m);
    if kwargs.len() != 1 {
        let keys = python!(py, "builtins", "sorted")?.call1((&kwargs,))?;
        return Err(param(format!(
            "concatenate requires exactly one dimension keyword, got {}",
            keys.repr()?
        )));
    }
    let conflict = conflict.unwrap_or_else(|| PyString::new(py, "raise").into_any());
    python!(py, "dascore.utils.attrs", "validate_conflict")?.call1((&conflict,))?;
    let (name, value) = kwargs.iter().next().expect("one keyword");
    let name: String = name.extract()?;
    let value = if value.is(py.Ellipsis()) {
        py.None().into_bound(py)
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
    let conflict_kind = match conflict.extract::<String>()?.as_str() {
        "drop" => Conflict::Drop,
        "keep_first" => Conflict::KeepFirst,
        _ => Conflict::Raise,
    };
    let collapsed = collapse(py, s.get(), &name)?;
    let collapsing = collapsed.is_some();
    let (rel, cands, parent, outer) = match collapsed {
        Some(c) => c,
        None => (
            s.get().engine(py, |v| v.realized())?,
            s.get().engine(py, |v| v.ordered())?,
            s.clone().unbind(),
            PyTuple::empty(py).unbind(),
        ),
    };
    let args = concat::Args {
        name: &name,
        count,
        conflict: conflict_kind,
        group: group.as_deref(),
        kind_names: &kinds,
    };
    let mut units = PyUnits { py, failed: None };
    let planned = if collapsing {
        concat::plan(&numbered(&rel), &numbered(&cands), &args, &mut units)
    } else {
        concat::plan(&rel, &cands, &args, &mut units)
    };
    let plan = match planned {
        Ok(p) => p,
        Err(e) => {
            if let Some(e) = units.failed.take() {
                return Err(e);
            }
            return Err(plan_error(py, e, &[]));
        }
    };
    for w in &plan.warnings {
        let category = python!(py, "dascore.warnings", "DASCoreWarning")?;
        let category = category.cast::<pyo3::types::PyType>()?;
        PyErr::warn(py, category, &std::ffi::CString::new(w.message.clone())?, 2)?;
    }
    let stale: std::collections::HashSet<String> = trimmed(&s.get().view, &rel);
    let token = token();
    let outputs_rel = derived::concatenated(&rel, &plan, &name, &stale, &token);
    let members: Vec<Vec<Member>> = plan
        .outputs
        .iter()
        .map(|o| {
            o.rows
                .iter()
                .map(|&i| Member {
                    output: o.id,
                    row: i,
                    lo: End::Num(0.0),
                    hi: End::Num(0.0),
                    step: None,
                    modified: false,
                    units: plan.units[i].clone(),
                })
                .collect()
        })
        .collect();
    let source = Planned {
        mode: Mode::Concat,
        count,
        parent,
        outer,
        rows: rel,
        dim: name,
        conflict: conflict.unbind(),
        merge: PyDict::new(py).unbind(),
        stretches: vec![None; plan.outputs.len()],
        members,
    };
    let view = View::new(Arc::new(Memory::of(outputs_rel)), Spec::default());
    let out = State::new(
        view,
        Source::Plan(Arc::new(source)),
        PyTuple::empty(py).unbind(),
    );
    spool_of(spool, out)
}

/// The members of a concat output joined as dascore's
/// `concatenate_planned` joins them: coordinates other than the dimension
/// reconciled or refused, the attrs folded under `conflict`, data units
/// made the first stated, then the dimension joined (a new one gaining a
/// sample per member) and the data laid end to end.
fn concatenated<'py>(
    py: Python<'py>,
    planned: &Planned,
    patches: Vec<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let dim = planned.dim.as_str();
    let conflict = planned.conflict.bind(py);
    let mut patches: Vec<Bound<'py, PyAny>> = patches
        .into_iter()
        .map(|p| p.call_method0("drop_private_coords"))
        .collect::<PyResult<_>>()?;
    let first_dims = patches[0].getattr("dims")?;
    // the other coordinates: equal, or a rider every member states alike
    let mut names: Vec<String> = vec![];
    for p in &patches {
        for k in p
            .getattr("coords")?
            .getattr("coord_map")?
            .call_method0("keys")?
            .try_iter()?
        {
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
            .filter(|p| {
                p.getattr("coords")
                    .and_then(|c| c.getattr("coord_map"))
                    .and_then(|m| m.contains(name))
                    .unwrap_or(false)
            })
            .collect();
        let dim_of = |p: &Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> {
            p.getattr("coords")?.getattr("dim_map")?.get_item(name)
        };
        let coord_of = |p: &Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> {
            p.getattr("coords")?.getattr("coord_map")?.get_item(name)
        };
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
        return Err(dascore_error(py, "CoordMergeError", msg));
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
    kwargs.set_item("conflict", conflict)?;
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
        let update = PyDict::new(py);
        update.set_item("data_units", &kept)?;
        attrs = attrs.call_method("update", (), Some(&update))?;
    }
    let arguments = PyDict::new(py);
    arguments.set_item("arguments", ((dim, planned.count),))?;
    arguments.set_item("conflict", conflict)?;
    let operation =
        python!(py, "dascore.utils.identity", "operation_id")?.call1(("Concatenate", arguments))?;
    let first = patches[0].clone();
    let new_dim = !first_dims.contains(dim)?;
    let (data, coords, dims) = if new_dim {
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
        let joined = numpy(py)?
            .getattr("stack")?
            .call1((PyList::new(py, arrays)?, axis))?;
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
        let coords = first
            .getattr("coords")?
            .call_method("update", (), Some(&update))?;
        let axis: usize = first_dims.call_method1("index", (dim,))?.extract()?;
        let joined = join(py, &patches, axis)?;
        (joined, coords, first_dims.clone())
    };
    let all = attrs_of(&patches)?;
    python!(py, "dascore.utils.attrs", "warn_if_histories_differ")?
        .call1((&all, "Concatenating"))?;
    let attrs = python!(py, "dascore.utils.patch", "_maybe_add_history_str")?
        .call1((attrs, "concatenate"))?;
    let attrs = python!(py, "dascore.utils.identity", "stamp")?.call1((attrs, all, operation))?;
    let context = python!(py, "dascore.utils.identity", "operation_context")?.call0()?;
    context.call_method0("__enter__")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("data", data)?;
    kwargs.set_item("attrs", attrs)?;
    kwargs.set_item("coords", coords)?;
    kwargs.set_item("dims", dims)?;
    let out = python!(py, "daso3.core.patch", "Patch")?.call((), Some(&kwargs));
    context.call_method1("__exit__", (py.None(), py.None(), py.None()))?;
    out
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

/// The relation a re-chunk along a plan's own dimension plans over: the
/// plan's members, each its source row trimmed to its window, restricted
/// to the outputs the view presents, the view's selections replayed onto
/// them (`collapse_working_df`). With them, the spool they load through
/// and the view's selections, which each member then takes.
#[allow(clippy::type_complexity)]
fn collapse(
    py: Python<'_>,
    s: &State,
    name: &str,
) -> PyResult<Option<(Arc<Relation>, Arc<Relation>, Py<State>, Py<PyTuple>)>> {
    let Source::Plan(plan) = &s.source else {
        return Ok(None);
    };
    if plan.dim != name {
        return Ok(None);
    }
    // a concatenation that dropped or picked among conflicting attrs has
    // members still holding them all, so it plans over its outputs
    let lossy = plan.mode == Mode::Concat && plan.conflict.bind(py).extract::<String>()? != "raise";
    if lossy {
        return Ok(None);
    }
    let residuals = s.residuals.bind(py);
    for r in residuals.iter() {
        if r.get_item(1)?.is_truthy()? || r.get_item(2)?.is_truthy()? {
            return Ok(None);
        }
    }
    let presented = s.engine(py, |v| v.realized())?;
    let mut picked: Vec<usize> = vec![];
    let mut windows: Vec<&Member> = vec![];
    for i in 0..presented.len() {
        let output = (presented.rows.patch_row.value(i) - 1) as usize;
        for m in &plan.members[output] {
            picked.push(m.row);
            windows.push(m);
        }
    }
    let mut members = plan.rows.take(&picked);
    if plan.mode == Mode::Chunk {
        trim_to(&mut members, name, &windows);
    }
    let base = Arc::new(Memory::of(members));
    let view = View::new(
        base,
        Spec {
            log: s.view.spec.log.clone(),
            ..Spec::default()
        },
    );
    let rel = view.realized().map_err(|e| super::index_error(py, e))?;
    let cands = view.ordered().map_err(|e| super::index_error(py, e))?;
    Ok(Some((
        rel,
        cands,
        plan.parent.clone_ref(py),
        s.residuals.clone_ref(py),
    )))
}

/// The rows as planning numbers them: by position, as a frame of members
/// carries no row ids of its own (`_ensure_patch_row`).
fn numbered(rel: &Relation) -> Relation {
    let mut out = rel.clone();
    out.rows.patch_row = arrow_array::Int64Array::from_iter_values(0..rel.len() as i64);
    out
}

/// Member rows with the dimension's envelope their windows, marked where a
/// window cut them.
fn trim_to(rel: &mut Relation, name: &str, windows: &[&Member]) {
    use arrow_array::{Array, BooleanArray, Float64Array, Int64Array};
    use daso3_core::relation::Bounds;
    let n = rel.len();
    let modified: Vec<bool> = (0..n)
        .map(|k| rel.rows.modified.value(k) || windows[k].modified)
        .collect();
    rel.rows.modified = BooleanArray::from(modified);
    for col in rel.coords.iter_mut().filter(|c| &*c.name == name) {
        let pick = |b: &Bounds, lo: bool| -> Bounds {
            match b {
                Bounds::Num(a) => Bounds::Num(Float64Array::from_iter((0..n).map(|k| {
                    match (lo, &windows[k].lo, &windows[k].hi) {
                        (true, End::Num(x), _) if col.held(k) => Some(*x),
                        (false, _, End::Num(x)) if col.held(k) => Some(*x),
                        _ => a.is_valid(k).then(|| a.value(k)),
                    }
                }))),
                Bounds::Ticks(a) => Bounds::Ticks(Int64Array::from_iter((0..n).map(|k| {
                    match (lo, &windows[k].lo, &windows[k].hi) {
                        (true, End::Ticks(x), _) if col.held(k) => Some(*x),
                        (false, _, End::Ticks(x)) if col.held(k) => Some(*x),
                        _ => a.is_valid(k).then(|| a.value(k)),
                    }
                }))),
                other => other.clone(),
            }
        };
        let (lo, hi) = (pick(&col.lo, true), pick(&col.hi, false));
        col.lo = lo;
        col.hi = hi;
    }
}

/// Members' data laid end to end along an axis: in memory where every
/// member's is, as dascore's buffer copies them, else joined lazily where
/// they are, the in-memory ones as arrays of what they hold.
fn join<'py>(
    py: Python<'py>,
    patches: &[Bound<'py, PyAny>],
    axis: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let lazy = python!(py, "daso3._engine", "LazyArray")?;
    let data: Vec<Bound<'py, PyAny>> = patches
        .iter()
        .map(|p| p.getattr("_data"))
        .collect::<PyResult<_>>()?;
    let mut any_lazy = false;
    for d in &data {
        any_lazy |= d.is_instance(lazy)?;
    }
    if !any_lazy {
        return numpy(py)?
            .getattr("concatenate")?
            .call1((PyList::new(py, &data)?, axis));
    }
    let data: Vec<Bound<'py, PyAny>> = data
        .into_iter()
        .map(|d| {
            if d.is_instance(lazy)? {
                Ok(d)
            } else {
                lazy.call1((d,))
            }
        })
        .collect::<PyResult<_>>()?;
    python!(py, "daso3._engine", "lazy_concat")?.call1((PyList::new(py, &data)?, axis))
}
