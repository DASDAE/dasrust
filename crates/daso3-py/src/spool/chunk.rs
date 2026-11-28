//! `chunk`: the caller's arguments refused or resolved as dascore's
//! `build_chunk_plan` does, the plan the engine makes, and its outputs
//! assembled from their members when a row loads: each member read through
//! the spool it came from, trimmed to its slice, and the members laid end
//! to end with the engine's lazy join, labelled on their stretch's grid.

use std::collections::HashMap;
use std::sync::Arc;

use daso3_core::assemble::{self, Mode, collapse};
use daso3_core::catalog::view::{Memory, Spec, View};
use daso3_core::error::Result as PlanResult;
use daso3_core::plan::along::{Origin, Units};
use daso3_core::plan::chunk::{self, Args, Conflict, Host, Length, Member, PartInfo, Stretch};
use daso3_core::plan::derived;
use daso3_core::plan::report::{LabelKind, Tolerances};
use daso3_core::plan::seams::Tolerance;
use daso3_core::relation::defs::{Bound as End, RunRow};
use daso3_core::relation::{Relation, Resolver};
use daso3_core::values::{Num, TimeTy};
use pyo3::PyTraverseError;
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyInt, PyList, PyRange, PyString, PyTuple};

use super::report::{PyTolerances, PyUnits, config_kinds, enveloped, group_of, source_runs};
use super::union::{token, trimmed, trimmed_by};
use super::{Source, State, spool_of, state};
use crate::convert::numpy;
use crate::errors::{dascore, deferred, host, to_py, to_py_with, warn_with};
use crate::py::Maybe;

/// A plan's outputs, and what assembles each from its members: the
/// engine's plan, the spool its members load through, and what the merge
/// of them takes from Python.
#[pyclass(frozen, module = "daso3._engine")]
pub struct Planned {
    pub plan: assemble::Planned,
    /// The spool the plan was made over, whose rows the members are.
    pub parent: Py<State>,
    /// Selections a member takes once its parent loads it: a collapsed
    /// plan's own view's.
    pub outer: Py<PyTuple>,
    /// The merge's options, for a chunk.
    pub merge: Py<PyDict>,
    /// For explicit windows' pieces, which never collapse: the dimensions
    /// besides the plan's they cut, each member trimmed to its row there.
    pub windows: Option<Vec<String>>,
    /// For a cut, the attrs it states on its outputs, as their rows do.
    pub stamps: Vec<String>,
}

#[pymethods]
impl Planned {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.parent)?;
        visit.call(&self.outer)?;
        visit.call(&self.merge)
    }
}

impl Planned {
    /// The attrs its outputs state as a cut stated them: its own, and
    /// those of the spool it plans over.
    pub fn stamped(&self, py: Python<'_>) -> Vec<String> {
        let mut out = self.parent.get().stamped(py);
        out.extend(
            self.stamps
                .iter()
                .filter(|x| !out.contains(x))
                .cloned()
                .collect::<Vec<_>>(),
        );
        out
    }
}

/// A number as numpy reads it, with its strength (NEP 50).
pub fn num_of(value: &Bound<'_, PyAny>) -> PyResult<Option<Num>> {
    if value.is_none() {
        return Ok(None);
    }
    if value.is_exact_instance_of::<PyFloat>() {
        return Ok(Some(Num::PyFloat(value.extract()?)));
    }
    // a Python int past int64 is read as the float it rounds to
    if value.is_exact_instance_of::<PyInt>() {
        return Ok(Some(match value.extract::<i64>() {
            Ok(v) => Num::PyInt(v.into()),
            Err(_) => Num::PyFloat(value.extract::<f64>()?),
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
        return Ok(Some(Num::i64(ns)));
    }
    let name = value.get_type().name()?.to_string();
    if name == "float32" {
        return Ok(Some(Num::f32(value.extract::<f64>()? as f32)));
    }
    if !value.is_instance_of::<PyFloat>()
        && let Ok(v) = value.extract::<i64>()
    {
        return Ok(Some(Num::i64(v)));
    }
    Ok(Some(Num::f64(value.extract::<f64>()?)))
}

/// The caller's arguments, resolved for the engine.
struct PyHost<'py> {
    units: PyUnits<'py>,
    tolerances: PyTolerances<'py>,
    max_shift: f64,
    name: String,
    value: Option<Bound<'py, PyAny>>,
    overlap: Option<Bound<'py, PyAny>>,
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
        kind: LabelKind,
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
        let time = kind.is_time();
        if x.is_instance(quantity)? {
            if python!(py, "dascore.units", "is_data_size")?
                .call1((x,))?
                .is_truthy()?
            {
                let magnitude: f64 = x.getattr("magnitude")?.extract()?;
                let bytes: f64 = python!(py, "dascore.units", "get_byte_count")?
                    .call1((x.abs()?,))?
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
                return Err(dascore(py, "UnitError", msg));
            }
            let dtype = numpy(py)?.getattr("dtype")?.call1((kind.dtype(),))?;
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

/// A length coerced as `_coerce_length_overlap` does: a duration for a
/// time-like dimension, else the number as given, a duration still one.
fn coerced(x: &Bound<'_, PyAny>, time: bool) -> PyResult<Num> {
    let py = x.py();
    let value = if time {
        python!(py, "dascore.utils.time", "to_timedelta64")?.call1((x,))?
    } else {
        x.clone()
    };
    let num = num_of(&value)?
        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err("a length is needed"))?;
    let duration = value.is_instance(&numpy(py)?.getattr("timedelta64")?)?;
    Ok(match num.int_value() {
        Some(ns) if duration && !time => Num::Time(ns as i64, TimeTy::ns(true)),
        _ => num,
    })
}

impl Host for PyHost<'_> {
    fn lengths(&mut self, part: &PartInfo<'_>) -> PlanResult<(Length, Option<Length>)> {
        let value = self.value.clone().expect("a length");
        let length = self.length(&value, part).map_err(host)?;
        let overlap = self.overlap.clone();
        let overlap = overlap.map(|o| self.length(&o, part)).transpose();
        Ok((length, overlap.map_err(host)?))
    }
}

/// Chunk the data in the spool along specified dimension.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#chunk>.
#[pyfunction]
#[pyo3(signature = (spool, overlap = None, keep_partial = None, snap_coords = Maybe::Omitted, tolerance = None, conflict = Maybe::Omitted, group = None, on_missing_dim = Maybe::Omitted, max_shift = None, **kwargs))]
#[expect(clippy::too_many_arguments)]
pub fn spool_chunk<'py>(
    spool: &Bound<'py, PyAny>,
    overlap: Option<Bound<'py, PyAny>>,
    keep_partial: Option<Bound<'py, PyAny>>,
    snap_coords: Maybe<'py>,
    tolerance: Option<Bound<'py, PyAny>>,
    conflict: Maybe<'py>,
    group: Option<Bound<'py, PyAny>>,
    on_missing_dim: Maybe<'py>,
    max_shift: Option<Bound<'py, PyAny>>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let given = (overlap, keep_partial, snap_coords, tolerance, conflict);
    chunked(
        spool,
        given,
        (group, on_missing_dim, max_shift, kwargs),
        false,
    )
}

/// Return the plan `chunk` would execute, without touching any data.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#chunk_plan>.
#[pyfunction]
#[pyo3(signature = (spool, overlap = None, keep_partial = None, snap_coords = Maybe::Omitted, tolerance = None, conflict = Maybe::Omitted, group = None, on_missing_dim = Maybe::Omitted, max_shift = None, **kwargs))]
#[expect(clippy::too_many_arguments)]
pub fn spool_chunk_plan<'py>(
    spool: &Bound<'py, PyAny>,
    overlap: Option<Bound<'py, PyAny>>,
    keep_partial: Option<Bound<'py, PyAny>>,
    snap_coords: Maybe<'py>,
    tolerance: Option<Bound<'py, PyAny>>,
    conflict: Maybe<'py>,
    group: Option<Bound<'py, PyAny>>,
    on_missing_dim: Maybe<'py>,
    max_shift: Option<Bound<'py, PyAny>>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let given = (overlap, keep_partial, snap_coords, tolerance, conflict);
    chunked(
        spool,
        given,
        (group, on_missing_dim, max_shift, kwargs),
        true,
    )
}

/// The arguments `chunk` takes before the dimension's.
type Given<'py> = (
    Option<Bound<'py, PyAny>>,
    Option<Bound<'py, PyAny>>,
    Maybe<'py>,
    Option<Bound<'py, PyAny>>,
    Maybe<'py>,
);

/// The arguments `chunk` takes from the group on.
type Rest<'a, 'py> = (
    Option<Bound<'py, PyAny>>,
    Maybe<'py>,
    Option<Bound<'py, PyAny>>,
    Option<&'a Bound<'py, PyDict>>,
);

/// A chunk of the spool, or, `diagnose`d, the plan it makes.
fn chunked<'py>(
    spool: &Bound<'py, PyAny>,
    (overlap, keep_partial, snap_coords, tolerance, conflict): Given<'py>,
    (group, on_missing_dim, max_shift, kwargs): Rest<'_, 'py>,
    diagnose: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let unset = python!(py, "dascore.core.spool", "_UNSET")?;
    python!(py, "dascore.core.spool", "_warn_snap_coords")?
        .call1((snap_coords.or(unset.clone()),))?;
    let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
    let param = |m: String| dascore(py, "ParameterError", m);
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
    // a chunk of a fill along its dimension, under no seam test of its
    // own, plans the fill's files with the fill's (`_PendingFill.windows`)
    let given = |x: &Option<Bound<'py, PyAny>>| x.as_ref().is_some_and(|x| !x.is_none());
    if !given(&tolerance)
        && !given(&max_shift)
        && let Some((origin, merge)) = fill_of(py, s.get(), &name)?
    {
        let fill = Fill {
            value: merge.as_any().get_item("fill_value")?,
            pending: None,
        };
        let keep_partial = keep_partial.map(|k| k.is_truthy()).transpose()?;
        return plan_chunk(
            spool,
            &state(&origin)?,
            (name, value),
            (overlap, keep_partial.unwrap_or(false)),
            conflict,
            (merge.get_item("tolerance")?, merge.get_item("max_shift")?),
            (group, on_missing_dim),
            (Some(fill), diagnose),
        );
    }
    s.get().check(py)?;
    let keep_partial = keep_partial
        .map(|k| k.is_truthy())
        .transpose()?
        .unwrap_or(false);
    plan_chunk(
        spool,
        &s,
        (name, value),
        (overlap, keep_partial),
        conflict,
        (tolerance, max_shift),
        (group, on_missing_dim),
        (None, diagnose),
    )
}

/// A fill's options, which its plan's outputs load with: its value, and
/// for `fill_gaps` itself, what a chunk of it plans over again.
pub struct Fill<'py> {
    pub value: Bound<'py, PyAny>,
    pub pending: Option<super::Held<super::fill::Pending>>,
}

/// The spool a chunk of `s` along `name` plans over, and the fill's
/// options, where `s` is a fill along `name` whose attrs no conflict other
/// than "raise" settled over its whole stretches.
fn fill_of<'py>(
    py: Python<'py>,
    s: &State,
    name: &str,
) -> PyResult<Option<(Bound<'py, PyAny>, Bound<'py, PyDict>)>> {
    let Some(p) = s.pending.as_ref().filter(|p| p.dim == name) else {
        return Ok(None);
    };
    let merge = p.merge.bind(py);
    let raise = merge.as_any().get_item("conflict")?.eq("raise")?;
    Ok(raise.then(|| (p.origin.bind(py).clone(), merge.clone())))
}

/// The plan of a chunk along `name`, its options resolved as dascore's
/// `build_chunk_plan` resolves them; a fill's, with `fill`. The spool it
/// makes, or, `diagnose`d, dascore's `ChunkPlan` of it.
#[expect(clippy::too_many_arguments)]
pub fn plan_chunk<'py>(
    spool: &Bound<'py, PyAny>,
    s: &Bound<'py, State>,
    (name, value): (String, Bound<'py, PyAny>),
    (overlap, keep_partial): (Option<Bound<'py, PyAny>>, bool),
    conflict: Maybe<'py>,
    (tolerance, max_shift): (Option<Bound<'py, PyAny>>, Option<Bound<'py, PyAny>>),
    (group, on_missing_dim): (Option<Bound<'py, PyAny>>, Maybe<'py>),
    (fill, diagnose): (Option<Fill<'py>>, bool),
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let param = |m: String| dascore(py, "ParameterError", m);
    // an explicit None is refused, as dascore's validator refuses it
    let conflict = conflict.or(PyString::new(py, "raise").into_any());
    python!(py, "dascore.utils.attrs", "validate_conflict")?.call1((&conflict,))?;
    let mut tolerances = PyTolerances::new(py, &name, tolerance, max_shift);
    let max_shift = tolerances.read()?;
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
    // `keep_partial or overlap`, so an overlap's truth is asked only then
    let overlap_given = || overlap.as_ref().map_or(Ok(false), |o| o.is_truthy());
    if merge && (keep_partial || overlap_given()?) {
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
    let on_missing_dim = on_missing_dim.or(PyString::new(py, "raise").into_any());
    python!(py, "dascore.utils.chunk_plan", "_validate_on_missing_dim")?
        .call1((&on_missing_dim,))?;
    let quantity = python!(py, "dascore.units", "Quantity")?;
    let per_partition = value.is_instance(quantity)?
        || overlap
            .as_ref()
            .is_some_and(|o| o.is_instance(quantity).unwrap_or(false));
    let (kinds, sampling) = config_kinds(py)?;
    // a fill joins patches whatever their steps, judging each as a patch's
    let sampling = if fill.is_some() {
        f64::INFINITY
    } else {
        sampling
    };
    let group = group_of(group.as_ref())?;
    let conflict_kind = Conflict::named(&conflict.extract::<String>()?);
    // re-chunking the plan's own dimension plans over its members
    let (over, mut reads) = over(py, s, &name)?;
    let collapsing = over.raw;
    let rel = over.rel.clone();
    let cands = over.cands.clone();
    let stale: Vec<String> = over.trimmed(py, s.get())?.into_iter().collect();
    // a sample or relative selection resolves against the whole patch,
    // so its runs are not planned apart; a collapse cuts its members at
    // the runs their outputs hold
    let local = s.get().local(py)?;
    let runs = if local {
        Default::default()
    } else if collapsing {
        over.index_runs(&name)
    } else {
        source_runs(py, s.get(), &rel, &name)?
    };
    // windows cut a row with no step by its labels, read from its source;
    // a collapse's member's, from the output holding it
    let labels = if merge {
        Default::default()
    } else {
        let rows = daso3_core::plan::labels::stepless_rows(&rel, &name, !local, &runs);
        let (from, at) = over.read_at(&rows);
        let joined = matches!(&s.get().source, Source::Plan(p) if p.plan.mode == Mode::Concat);
        if collapsing && joined {
            // a concatenation's member, whole and in its own units, reads
            // the one coordinate from its own source (`_planned_manager`),
            // counting the files its output's read opens
            for &(_, k) in &at {
                reads.count(s.get(), from, k, &name);
            }
            let own: Vec<(usize, usize)> = rows.iter().map(|&i| (i, i)).collect();
            reads.labels(py, over.parent.get(), &rel, &name, &own)?
        } else {
            reads.labels(py, s.get(), from, &name, &at)?
        }
    };
    reads.warn(py)?;
    let args = Args {
        name: &name,
        merge,
        keep_partial,
        conflict: conflict_kind,
        group: group.as_deref(),
        kind_names: &kinds,
        sampling_tolerance: sampling,
        raise_missing: on_missing_dim.extract::<String>()? == "raise",
        starts: &over.starts,
        runs: &runs,
        labels: &labels,
        cut: !local,
        per_partition,
        data_size: value.is_instance(quantity)?
            && python!(py, "dascore.units", "is_data_size")?
                .call1((&value,))?
                .is_truthy()?,
        trimmed: &stale,
        fill: fill.is_some(),
    };
    let mut host = PyHost {
        units: PyUnits { py },
        tolerances,
        max_shift,
        name: name.clone(),
        value: (!merge).then(|| value.clone()),
        overlap: overlap.clone().filter(|o| !o.is_none()),
    };
    let mut spread = false;
    let planned = if collapsing {
        chunk::plan(
            &collapse::numbered(&rel),
            &collapse::numbered(&cands),
            &args,
            &mut host,
            &mut spread,
        )
    } else {
        chunk::plan(&rel, &cands, &args, &mut host, &mut spread)
    };
    let shown = || -> PyResult<Vec<Bound<'py, PyAny>>> {
        // the request as the caller gave it, and in seconds
        let seconds = python!(py, "dascore.utils.time", "to_float")?
            .call1((&value,))
            .ok()
            .map(|x| x.str().map(|s| s.to_string()).unwrap_or_default())
            .unwrap_or_default();
        Ok(vec![
            value.str()?.into_any(),
            PyString::new(py, &seconds).into_any(),
        ])
    };
    let plan = settled(py, planned, (spread, &host), shown)?;
    let token = token();
    let stale: std::collections::HashSet<String> = stale.into_iter().collect();
    let parents = over.parents();
    let outputs_rel = derived::chunked(
        (&rel, &parents),
        &plan,
        &name,
        &stale,
        over.ranged.as_deref(),
        &token,
        conflict_kind,
    );
    let mut members: Vec<Vec<Member>> = vec![vec![]; plan.outputs.len()];
    let index: HashMap<i64, usize> = plan
        .outputs
        .iter()
        .enumerate()
        .map(|(j, o)| (o.id, j))
        .collect();
    for m in &plan.members {
        members[index[&m.output]].push(m.clone());
    }
    let merge_kwargs = merge_options(py, &conflict, &host)?;
    if let Some(f) = &fill {
        merge_kwargs.set_item("fill_value", &f.value)?;
    }
    let asked = diagnose.then(|| super::chunk_plan::Asked {
        overlap: overlap.clone(),
        keep_partial,
        tolerance: host.tolerances.gap.clone(),
        max_shift: host.max_shift,
        fill_value: fill.as_ref().map(|f| f.value.clone()),
        conflict: conflict.clone(),
        on_missing_dim: on_missing_dim.clone(),
        sampling,
    });
    let planned_over = (rel.clone(), name.clone());
    let source = Planned {
        plan: assemble::Planned {
            mode: Mode::Chunk,
            count: None,
            conflict: conflict_kind,
            rows: rel,
            dim: name,
            raw: collapsing,
            ranged: over.ranged,
            origins: over.origins,
            restated: over.restated,
            stretches: plan.outputs.iter().map(|o| o.stretch.clone()).collect(),
            members,
        },
        parent: over.parent,
        outer: over.outer,
        merge: merge_kwargs.unbind(),
        windows: None,
        stamps: vec![],
    };
    let view = View::new(Arc::new(Memory::of(outputs_rel)), Spec::default());
    let mut out = State::new(
        view,
        Source::Plan(super::Held::new(py, source)?),
        PyTuple::empty(py).unbind(),
    );
    out.pending = fill.and_then(|f| f.pending);
    let chunked = spool_of(spool, out)?;
    let Some(asked) = asked else {
        return Ok(chunked);
    };
    let (rel, name) = planned_over;
    let over = (&plan, &*rel, collapsing);
    super::chunk_plan::chunk_plan(&chunked, over, (&name, &value), asked)
}

/// The plan merging `rel`'s rows along `name` as `chunk(name=None)` plans
/// them, by `group` and under the caller's seam options, its rows cut at
/// no runs; and the merge's options, which its outputs load with.
pub(super) fn merge_plan<'py>(
    py: Python<'py>,
    (rel, cands): (&Relation, &Relation),
    (name, starts, trimmed): (&str, &[Origin], &[String]),
    (group, conflict): (&[String], &Bound<'py, PyAny>),
    (tolerance, max_shift): (Option<Bound<'py, PyAny>>, Option<Bound<'py, PyAny>>),
) -> PyResult<(chunk::Plan, Bound<'py, PyDict>)> {
    let mut tolerances = PyTolerances::new(py, name, tolerance, max_shift);
    let max_shift = tolerances.read()?;
    let (kinds, sampling) = config_kinds(py)?;
    let none = Default::default();
    let args = Args {
        name,
        merge: true,
        keep_partial: false,
        conflict: Conflict::named(&conflict.extract::<String>()?),
        group: Some(group),
        kind_names: &kinds,
        sampling_tolerance: sampling,
        raise_missing: true,
        starts,
        runs: &none,
        labels: &Default::default(),
        cut: false,
        per_partition: false,
        data_size: false,
        trimmed,
        fill: false,
    };
    let mut host = PyHost {
        units: PyUnits { py },
        tolerances,
        max_shift,
        name: name.to_string(),
        value: None,
        overlap: None,
    };
    let mut spread = false;
    let planned = chunk::plan(rel, cands, &args, &mut host, &mut spread);
    let none = || Ok(vec![PyString::new(py, "None").into_any(); 2]);
    let plan = settled(py, planned, (spread, &host), none)?;
    let merge = merge_options(py, conflict, &host)?;
    Ok((plan, merge))
}

/// A plan as planning left it, its runs coalesced: the spread warned of
/// and the planner's warnings given, a callback's own exception raised as
/// it was, any other error with the request `shown` as the caller gave it.
fn settled<'py>(
    py: Python<'py>,
    planned: PlanResult<chunk::Plan>,
    (spread, host): (bool, &PyHost<'py>),
    shown: impl Fn() -> PyResult<Vec<Bound<'py, PyAny>>>,
) -> PyResult<chunk::Plan> {
    if spread {
        warn_spread(py, host, &host.name)?;
    }
    let plan = match planned {
        Ok(p) => p.coalesced(),
        Err(e) => match deferred(py, &e) {
            Some(raised) => return Err(raised),
            None => return Err(to_py_with(py, e, None, &shown()?)),
        },
    };
    for w in &plan.warnings {
        warn_with(py, w, &shown()?[..1])?;
    }
    Ok(plan)
}

/// The options a plan's outputs merge with: the policy, and the seam
/// options, a tolerance not given among them, naming its result.
fn merge_options<'py>(
    py: Python<'py>,
    conflict: &Bound<'py, PyAny>,
    host: &PyHost<'py>,
) -> PyResult<Bound<'py, PyDict>> {
    let merge = PyDict::new(py);
    merge.set_item("conflict", conflict)?;
    merge.set_item("tolerance", host.tolerances.gap.as_ref())?;
    merge.set_item("max_shift", host.max_shift)?;
    Ok(merge)
}

/// Coordinates a plan read from the rows' sources, as dascore's planning
/// reads those the index holds only the ends of (`Spool._read_coord`): the
/// names read, and the files read them from.
#[derive(Default)]
pub struct Reads {
    names: std::collections::BTreeSet<String>,
    files: std::collections::HashSet<String>,
}

impl Reads {
    /// Row `i`'s coordinate `name`, read from its source and selected as
    /// it loads; an empty patch where the selections leave none, and None
    /// where it lacks the coordinate.
    pub fn coord(
        &mut self,
        py: Python<'_>,
        s: &State,
        rel: &Relation,
        i: usize,
        name: &str,
    ) -> PyResult<Option<daso3_core::coords::Coord>> {
        self.count(s, rel, i, name);
        let manager = match read_coords(py, s, rel, i, name, false) {
            Ok(Some(manager)) => manager,
            Ok(None) => return Ok(None),
            Err(e) if super::load::missing(py, &e)? => {
                let none = daso3_core::values::Column::f64s(vec![]);
                let coord = daso3_core::coords::build::labelled(&none, None, usize::MAX)
                    .map_err(|e| to_py(py, e, None))?;
                return Ok(Some(coord));
            }
            Err(e) => return Err(e),
        };
        let manager = manager.cast::<crate::manager::Manager>()?;
        let found = manager.get().inner.entries.iter().find(|e| e.name == name);
        Ok(found.map(|e| e.coord.clone()))
    }

    /// Count reading row `i`'s coordinate `name` among the reads.
    fn count(&mut self, s: &State, rel: &Relation, i: usize, name: &str) {
        self.names.insert(name.to_string());
        files_read(s, rel, i, name, &mut self.files);
    }
}

/// The coordinates of row `i` holding `name` as it loads, selected as the
/// spool selects it (`_read_coord`). A plan's output is recovered from its
/// members' coordinates, never assembled (`_planned_manager`): `name` alone
/// where no selection, the spool's or one `whole` stands for, names another
/// coordinate; a union's row as its part's. None where the row holds no
/// `name` read alone.
pub(super) fn read_coords<'py>(
    py: Python<'py>,
    s: &State,
    rel: &Relation,
    i: usize,
    name: &str,
    whole: bool,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let residuals = s.residuals.bind(py);
    let whole = whole || !only_on(&[residuals], name)?;
    let coords = match &s.source {
        Source::Plan(planned) => {
            let output = (rel.rows.patch_row.value(i) - 1) as usize;
            output_coord(py, planned, output, (!whole).then_some(name))?
        }
        Source::Union(u) => {
            let origin = u.origins[(rel.rows.patch_row.value(i) - 1) as usize];
            let (part, rows) = &u.parts[origin.part];
            // a snap takes the whole coordinates, snapped as the row loads
            let whole = whole || u.snap.is_some();
            let found = read_coords(py, part.get(), rows, origin.row, name, whole)?;
            match (&u.snap, found) {
                (Some(snap), Some(coords)) => Some(snapped(py, snap.bind(py), coords)?),
                (_, found) => found,
            }
        }
        _ => {
            return super::load::patch(py, s, rel, i)?
                .getattr("coords")
                .map(Some);
        }
    };
    let Some(coords) = coords else {
        return Ok(None);
    };
    let select = python!(py, "dascore.utils.explicit_ranges", "_select_manager")?;
    select.call1((coords, residuals)).map(Some)
}

/// Coordinates snapped as a `snap_coords` view snaps its rows' patches: the
/// names it gives (every dimension where none) the coordinates hold, its
/// warnings left to the load.
fn snapped<'py>(
    py: Python<'py>,
    snap: &Bound<'py, PyTuple>,
    coords: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (names, kwargs) = snap.extract::<(Bound<'py, PyTuple>, Bound<'py, PyDict>)>()?;
    let dims = coords.getattr("dims")?;
    let given: Vec<Bound<'py, PyAny>> = match names.is_empty() {
        true => dims.try_iter()?.collect::<PyResult<_>>()?,
        false => names.iter().collect(),
    };
    let mut held = vec![];
    for name in given {
        if dims.contains(&name)? {
            held.push(name);
        }
    }
    let quiet = python!(py, "dascore.utils.misc", "suppress_warnings")?
        .call1((py.get_type::<pyo3::exceptions::PyUserWarning>(),))?;
    let out = crate::py::within(&quiet, |_| {
        coords.call_method("snap", PyTuple::new(py, held)?, Some(&kwargs))
    })?;
    out.get_item(0)
}

/// Whether a plan's outputs are recovered projected to `projection`: its
/// dimension, under selections of it alone.
fn projected(py: Python<'_>, planned: &Planned, projection: Option<&str>) -> PyResult<bool> {
    let dim = planned.plan.dim.as_str();
    let mut taken = vec![planned.outer.bind(py)];
    if !planned.plan.raw {
        taken.push(planned.parent.get().residuals.bind(py));
    }
    Ok(projection == Some(dim) && only_on(&taken, dim)?)
}

/// Whether the selections name no coordinate but `name`.
fn only_on(selections: &[&Bound<'_, PyTuple>], name: &str) -> PyResult<bool> {
    for r in selections.iter().flat_map(|s| s.iter()) {
        for n in r.get_item(0)?.cast_into::<PyDict>()?.keys() {
            if n.extract::<String>()? != name {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// The files reading row `i`'s coordinate `name` opens (`_source_manager`):
/// a file row's own; a plan output's, those of the members their rows
/// cannot state the labels of (no step, or floats, which the index holds
/// only to their rounding); a union row's, its part's; none in memory.
fn files_read(
    s: &State,
    rel: &Relation,
    i: usize,
    name: &str,
    out: &mut std::collections::HashSet<String>,
) {
    use arrow_array::Array;
    match &s.source {
        Source::Directory(_) if rel.rows.source_path.is_valid(i) => {
            out.insert(rel.rows.source_path.value(i).to_string());
        }
        Source::Plan(planned) => {
            let output = (rel.rows.patch_row.value(i) - 1) as usize;
            let rows = &planned.plan.rows;
            for m in planned.plan.members.get(output).into_iter().flatten() {
                let stated = rows
                    .coords_named(name)
                    .find(|c| c.held(m.row))
                    .is_some_and(|c| {
                        let step = c
                            .step
                            .get(m.row)
                            .is_some_and(|b| !matches!(b, End::Num(x) if x.is_nan()));
                        let float =
                            c.dtype.is_valid(m.row) && c.dtype.value(m.row).starts_with("float");
                        step && !float
                    });
                if !stated {
                    files_read(planned.parent.get(), rows, m.row, name, out);
                }
            }
        }
        Source::Union(u) => {
            let origin = u.origins[(rel.rows.patch_row.value(i) - 1) as usize];
            let (part, rows) = &u.parts[origin.part];
            files_read(part.get(), rows, origin.row, name, out);
        }
        _ => {}
    }
}

impl Reads {
    /// The labels of rows stating no step on `name`, by row (`with_labels`):
    /// each pair a row and the row of `rel` read for it, read once.
    fn labels(
        &mut self,
        py: Python<'_>,
        s: &State,
        rel: &Relation,
        name: &str,
        rows: &[(usize, usize)],
    ) -> PyResult<HashMap<usize, daso3_core::values::Column>> {
        let mut read = HashMap::new();
        let mut out = HashMap::new();
        for &(i, k) in rows {
            if let std::collections::hash_map::Entry::Vacant(slot) = read.entry(k) {
                let labels = match self.coord(py, s, rel, k, name)? {
                    Some(daso3_core::coords::Coord::Numeric(c)) => {
                        Some(c.labels().map_err(|e| to_py(py, e, None))?.clone())
                    }
                    _ => None,
                };
                slot.insert(labels);
            }
            if let Some(Some(labels)) = read.get(&k) {
                out.insert(i, labels.clone());
            }
        }
        Ok(out)
    }

    /// Warn where planning read files (`_plan_frames`).
    pub fn warn(&self, py: Python<'_>) -> PyResult<()> {
        if self.files.is_empty() {
            return Ok(());
        }
        let names: Vec<String> = self.names.iter().map(|n| format!("'{n}'")).collect();
        let msg = format!(
            "Planning read the {} labels of {} file(s), since the index holds only the ends \
             of a coordinate with no step. To plan from the index alone, write the data on a \
             grid, eg snapped with Spool.snap_coords.",
            names.join(", "),
            self.files.len()
        );
        let category = python!(py, "dascore.warnings", "DASCoreWarning")?;
        PyErr::warn(py, category, &std::ffi::CString::new(msg)?, 2)
    }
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
pub(super) fn value_of<'py>(
    py: Python<'py>,
    b: &End,
    time: Option<bool>,
) -> PyResult<Bound<'py, PyAny>> {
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
pub(super) fn spec<'py>(py: Python<'py>, s: &Stretch) -> PyResult<Option<Bound<'py, PyAny>>> {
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
pub(super) fn assembled<'py>(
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
fn output_coord<'py>(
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

/// Members merged along the plan's dimension, as dascore's assembler
/// merges them: the first member's units, its axes' order, the data laid
/// end to end and promoted a member at a time, the coordinates and attrs
/// merged under the plan's `conflict`.
fn merge<'py>(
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
        .call1((planned.merge.bind(py),))?;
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
pub(super) fn merged_coord<'py>(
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
    let plan = planned.map_err(|e| to_py(py, e, None))?;
    for w in &plan.warnings {
        warn_with(py, w, &[])?;
    }
    let stale = over.trimmed(py, s.get())?;
    let token = token();
    let parents = over.parents();
    let outputs_rel = derived::concatenated(
        (&rel, &parents),
        &plan,
        &name,
        &stale,
        over.ranged.as_deref(),
        &token,
        conflict_kind,
    )
    .map_err(|e| to_py(py, e, None))?;
    let members: Vec<Vec<Member>> = plan.outputs.iter().map(|o| o.members.clone()).collect();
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
        merge: PyDict::new(py).unbind(),
        windows: None,
        stamps: vec![],
    };
    let view = View::new(Arc::new(Memory::of(outputs_rel)), Spec::default());
    let out = State::new(
        view,
        Source::Plan(super::Held::new(py, source)?),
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
            continue;
        }
        // one every holder states alike rides along on the first member
        let first_holds = patches[0]
            .getattr("coords")?
            .getattr("coord_map")?
            .contains(name)?;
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
        let update = PyDict::new(py);
        update.set_item("data_units", &kept)?;
        attrs = attrs.call_method("update", (), Some(&update))?;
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

/// What a plan along a dimension plans over and its members load through.
pub(super) struct Over {
    pub(super) rel: Arc<Relation>,
    pub(super) cands: Arc<Relation>,
    pub(super) parent: Py<State>,
    /// The selections members take after their parent loads them.
    pub(super) outer: Py<PyTuple>,
    /// The rows are a collapsed plan's members.
    raw: bool,
    /// Per row of `rel`: where planning counts its samples from.
    pub(super) starts: Vec<Origin>,
    pub(super) ranged: Option<Vec<bool>>,
    /// Per row of `rel`: as a member, where it states its samples count
    /// from.
    pub(super) origins: Vec<Origin>,
    pub(super) restated: Vec<bool>,
    /// The relation holding each row's runs, and its row there
    /// (`_index_row`): a collapse's members' are their outputs'.
    pub(super) index: Arc<Relation>,
    pub(super) index_rows: Vec<Option<usize>>,
}

impl Over {
    /// The rows a mask keeps.
    fn keeping(self, keep: &[bool]) -> Over {
        if keep.iter().all(|k| *k) {
            return self;
        }
        let positions: Vec<usize> = (0..keep.len()).filter(|&i| keep[i]).collect();
        self.taking(&positions)
    }

    /// The rows at these positions, a row as often as it is named.
    pub(super) fn taking(self, positions: &[usize]) -> Over {
        fn pick<T: Clone>(v: &[T], at: &[usize]) -> Vec<T> {
            at.iter().map(|&i| v[i].clone()).collect()
        }
        Over {
            rel: Arc::new(self.rel.take(positions)),
            starts: pick(&self.starts, positions),
            ranged: self.ranged.as_deref().map(|r| pick(r, positions)),
            origins: pick(&self.origins, positions),
            restated: pick(&self.restated, positions),
            index_rows: pick(&self.index_rows, positions),
            ..self
        }
    }

    /// The dimensions the selections the rows load under trim: a
    /// collapse's members load under their plan's selections, then the
    /// view's (`_member_residuals`).
    pub(super) fn trimmed(
        &self,
        py: Python<'_>,
        s: &State,
    ) -> PyResult<std::collections::HashSet<String>> {
        match self.raw {
            true => trimmed_by(self.outer.bind(py), &self.rel),
            false => trimmed(py, s, &self.rel),
        }
    }

    /// The relation a row's coordinates load from, and its row there, for
    /// each of `rows`: a collapse's member reads the output holding it
    /// (`_read_coord` by `_index_row`), any other row itself.
    fn read_at(&self, rows: &[usize]) -> (&Relation, Vec<(usize, usize)>) {
        if !self.raw {
            return (&self.rel, rows.iter().map(|&i| (i, i)).collect());
        }
        let at = rows.iter().filter_map(|&i| Some((i, self.index_rows[i]?)));
        (&self.index, at.collect())
    }

    /// Where the rows find their coordinates' runs.
    fn parents(&self) -> derived::Parents<'_> {
        derived::Parents {
            rel: &self.index,
            rows: self.index_rows.clone(),
        }
    }

    /// The runs of `name` each row is cut at, as its index row holds them;
    /// none where it holds fewer than two.
    fn index_runs(&self, name: &str) -> HashMap<usize, Vec<RunRow>> {
        let index = &self.index;
        (0..self.rel.len())
            .map(|j| {
                let held = self.index_rows[j].and_then(|k| {
                    let c = index.coords_named(name).find(|c| c.held(k))?;
                    Some(index.defs.get(c.def.value(k)).runs.clone())
                });
                (j, held.unwrap_or_default())
            })
            .collect()
    }
}

/// Per row, whether its first label on `name` still places its samples: a
/// selection on other dimensions marks the rows it cuts trimmed but leaves
/// their labels on `name` their source's own; a plan's output counts too,
/// as a selection's envelope ends on the samples it keeps
/// (`with_untrimmed_origins`).
fn untrimmed(py: Python<'_>, s: &State, rel: &Relation, name: &str) -> PyResult<Vec<bool>> {
    let whole = !s.residuals.bind(py).is_empty() && !trimmed(py, s, rel)?.contains(name);
    Ok(vec![whole; rel.len()])
}

/// The rows' origins as a plan's members state them: their own, and,
/// where the plan's selections withhold every row's range, the start of
/// each row that keeps it and states none, not even an unplaced one
/// (`_with_grid_origins`).
fn member_origins(origins: Vec<Origin>, ranged: &Option<Vec<bool>>, kept: &[bool]) -> Vec<Origin> {
    match ranged {
        Some(_) => origins,
        None => origins
            .into_iter()
            .zip(kept)
            .map(|(o, &k)| match o {
                Origin::Unknown if k => Origin::Source,
                o => o,
            })
            .collect(),
    }
}

/// Whether every selection is one plain value range on `name`, which a
/// row's trim can stand for (`_value_residuals_on`).
fn value_ranges_on(py: Python<'_>, residuals: &Bound<'_, PyTuple>, name: &str) -> PyResult<bool> {
    if residuals.is_empty() {
        return Ok(true);
    }
    python!(py, "dascore.io.index.planned", "_value_residuals_on")?
        .call1((residuals, name))?
        .is_truthy()
}

/// The rows a plan along `name` plans over: a plan's own members where
/// it re-plans its dimension (`collapse`), else the presented rows; and
/// what it read from their sources to tell.
pub(super) fn over(py: Python<'_>, s: &Bound<'_, State>, name: &str) -> PyResult<(Over, Reads)> {
    let over = match collapse(py, s.get(), name)? {
        Some(c) => c,
        None => presented(py, s, name)?,
    };
    unemptied(py, s, over)
}

/// The rows without those a selection emptied, which hold nothing to plan.
pub(super) fn unemptied(
    py: Python<'_>,
    s: &Bound<'_, State>,
    over: Over,
) -> PyResult<(Over, Reads)> {
    let (mut selected, mut known) = (vec![], vec![]);
    for r in s.get().residuals.bind(py).iter() {
        for n in r.get_item(0)?.cast_into::<PyDict>()?.keys() {
            let n: String = n.extract()?;
            if !selected.contains(&n) {
                if enveloped(py, s.get(), &n)? {
                    known.push(n.clone());
                }
                selected.push(n);
            }
        }
    }
    let known: Vec<&str> = known.iter().map(String::as_str).collect();
    let mut keep = daso3_core::plan::emptied::kept(&over.rel, &known);
    // one stating no step on a selected coordinate is judged by its labels
    let mut reads = Reads::default();
    let selected: Vec<&str> = selected.iter().map(String::as_str).collect();
    for (i, n) in daso3_core::plan::emptied::stepless(&over.rel, &selected) {
        let (from, at) = over.read_at(&[i]);
        if let (true, Some(&(_, k))) = (keep[i], at.first())
            && let Some(c) = reads.coord(py, s.get(), from, k, n)?
            && c.length().map_err(|e| to_py(py, e, None))? == 0
        {
            keep[i] = false;
        }
    }
    Ok((over.keeping(&keep), reads))
}

/// The presented rows a plan plans over, as their view states them.
pub(super) fn presented(py: Python<'_>, s: &Bound<'_, State>, name: &str) -> PyResult<Over> {
    let rel = s.get().framed_rows(py)?;
    let cands = s.get().engine(py, |v| v.ordered())?;
    let enveloped = enveloped(py, s.get(), name)?;
    let whole: Vec<bool> = (0..rel.len())
        .map(|i| !rel.rows.modified.value(i))
        .collect();
    let ranged = value_ranges_on(py, s.get().residuals.bind(py), name)?.then(|| whole.clone());
    let starts: Vec<Origin> = untrimmed(py, s.get(), &rel, name)?
        .into_iter()
        .map(|u| match enveloped || u {
            true => Origin::Source,
            false => Origin::Unknown,
        })
        .collect();
    Ok(Over {
        origins: member_origins(starts.clone(), &ranged, &whole),
        starts,
        restated: vec![false; rel.len()],
        ranged,
        index: rel.clone(),
        index_rows: (0..rel.len()).map(Some).collect(),
        rel,
        cands,
        parent: s.clone().unbind(),
        outer: PyTuple::empty(py).unbind(),
        raw: false,
    })
}

/// The relation a re-chunk along a plan's own dimension plans over: the
/// plan's members, each its source row trimmed to its window, restricted
/// to the outputs the view presents, the view's selections replayed onto
/// them (`collapse_working_df`). With them, the spool they load through
/// and the view's selections, which each member then takes.
fn collapse(py: Python<'_>, s: &State, name: &str) -> PyResult<Option<Over>> {
    let Source::Plan(planned) = &s.source else {
        return Ok(None);
    };
    let plan = &planned.plan;
    if plan.dim != name {
        return Ok(None);
    }
    // a concatenation that dropped or picked among conflicting attrs has
    // members still holding them all, so it plans over its outputs
    if plan.mode == Mode::Concat && plan.conflict != Conflict::Raise {
        return Ok(None);
    }
    // a fill adds samples its members do not hold, and pieces leave out
    // samples their sources do, which a plan over them would get wrong
    if planned.windows.is_some() || planned.merge.bind(py).contains("fill_value")? {
        return Ok(None);
    }
    // members load under sample or relative selections, the view's or
    // those the plan's members take, which bare member rows would drop
    let outer = planned.outer.bind(py);
    for r in outer.iter() {
        if r.get_item(1)?.is_truthy()? || r.get_item(2)?.is_truthy()? {
            return Ok(None);
        }
    }
    if s.local(py)? || planned.parent.get().local(py)? {
        return Ok(None);
    }
    let presented = s.engine(py, |v| v.realized())?;
    // a selection on a coordinate riding the dimension, in any output or
    // member, trims it as the outputs load, which their members' envelopes
    // do not say, so the plan is made over the outputs (`collapse_working_df`)
    use arrow_array::Array;
    let rides_in = |rel: &Relation, n: &str| {
        rel.coords_named(n).any(|c| {
            (0..rel.len()).any(|i| {
                c.held(i) && c.dims.is_valid(i) && c.dims.value(i).split(',').any(|d| d == name)
            })
        })
    };
    for r in s.residuals.bind(py).iter() {
        for n in r.get_item(0)?.cast_into::<PyDict>()?.keys() {
            let n: String = n.extract()?;
            let rides = rides_in(&presented, &n) || rides_in(&plan.rows, &n);
            if n != name && rides {
                return Ok(None);
            }
        }
    }
    let m =
        collapse::members(plan, &presented, &s.view.spec.log).map_err(|e| to_py(py, e, None))?;
    // members load from their sources under the selections the plan's
    // members took, its parent's or those carried, then the view's
    // (`_member_residuals`); those withhold the members' own ranges
    let taken = if plan.raw {
        planned.outer.bind(py)
    } else {
        planned.parent.get().residuals.bind(py)
    };
    let under = taken.add(s.residuals.bind(py))?.cast_into::<PyTuple>()?;
    let whole: Vec<bool> = (0..m.rel.len())
        .map(|j| !m.rel.rows.modified.value(j))
        .collect();
    let kept = m.ranged.clone().unwrap_or_else(|| whole.clone());
    let ranged = value_ranges_on(py, &under, name)?.then_some(kept.clone());
    // each member's runs are its output's
    let at = presented.positions();
    let index_rows = m
        .outputs
        .iter()
        .map(|&o| at.get(&(o as i64 + 1)).copied())
        .collect();
    Ok(Some(Over {
        index: presented,
        index_rows,
        rel: m.rel,
        cands: m.cands,
        parent: planned.parent.clone_ref(py),
        outer: under.unbind(),
        raw: true,
        starts: m.starts,
        origins: member_origins(m.origins, &ranged, &kept),
        ranged,
        restated: m.restated,
    }))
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
