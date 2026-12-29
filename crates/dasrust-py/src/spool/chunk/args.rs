//! The caller's arguments to `chunk` refused or resolved as dascore's
//! `build_chunk_plan` does, and the plan the engine makes of them; the
//! merge plan `cut` makes the same way.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use dasrust_core::assemble::Merge;
use dasrust_core::assemble::frames::Taken;
use dasrust_core::catalog::residual::Residuals;
use dasrust_core::catalog::view::{Memory, Spec, View};
use dasrust_core::error::Result as PlanResult;
use dasrust_core::plan::along::{Origin, Units};
use dasrust_core::plan::chunk::{self, Args, Host, Length, PartInfo};
use dasrust_core::plan::output::{self, Conflict};
use dasrust_core::plan::report::{LabelKind, Tolerances};
use dasrust_core::plan::seams::Tolerance;
use dasrust_core::relation::Relation;
use dasrust_core::values::{Column, Num, TimeTy};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyInt, PyString, PyTuple};

use super::collapse::{Over, over};
use super::report::{PyTolerances, PyUnits, config_kinds, group_of};
use super::residuals::{erased, held};
use super::union::token;
use super::{Planned, Source, State, spool_of, state};
use crate::convert::numpy;
use crate::edge::is_duration;
use crate::errors::{Raised, dascore, deferred, host, to_py_with, warn_with};
use crate::py::{Maybe, is_int, none};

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
        let quantity = python!(py, "pint", "Quantity")?;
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
                None => none(py),
            };
            let prefix = format!(
                "Cannot chunk {} by {}",
                PyString::new(py, &self.name).repr()?,
                x.str()?
            );
            let out = python!(py, "dasrust._borrowed", "_quantity_to_dim_value")?
                .call1((x, dtype, units, prefix))?;
            return Ok(Length::Num(coerced(&out, time)?));
        }
        Ok(Length::Num(coerced(x, time)?))
    }
}

/// A length coerced as `_coerce_length_overlap` does: a duration for a
/// time-like dimension, else the number as given, one of no length still a
/// duration.
fn coerced(x: &Bound<'_, PyAny>, time: bool) -> PyResult<Num> {
    let py = x.py();
    let value = if time {
        python!(py, "dascore.utils.time", "to_timedelta64")?.call1((x,))?
    } else if is_duration(x)? && x.is_truthy()? {
        let msg = "A duration can't be a length or overlap along labels which are numbers; give \
                   a number.";
        return Err(dascore(py, "ParameterError", msg));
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

/// A length, Python's durations as numpy's.
fn numpys<'py>(x: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = x.py();
    if x.is_instance(python!(py, "datetime", "timedelta")?)? && is_duration(&x)? {
        return python!(py, "dascore.utils.time", "to_timedelta64")?.call1((x,));
    }
    Ok(x)
}

impl Host for PyHost<'_> {
    fn converted_dtype(
        &mut self,
        dtype: &str,
        from: &str,
        to: &str,
    ) -> PlanResult<Option<Arc<str>>> {
        let py = self.units.py;
        let convert = || -> PyResult<Arc<str>> {
            let empty = numpy(py)?.getattr("empty")?.call1((0, dtype))?;
            let array = python!(py, "dascore.units", "convert_units")?.call1((empty, to, from))?;
            Ok(Arc::from(array.getattr("dtype")?.str()?.to_str()?))
        };
        match convert() {
            Ok(dtype) => Ok(Some(dtype)),
            Err(error) => {
                let unit_error = python!(py, "dascore.exceptions", "UnitError").map_err(host)?;
                if error.is_instance_of::<pyo3::exceptions::PyTypeError>(py)
                    || error.is_instance(py, unit_error)
                {
                    Ok(None)
                } else {
                    Err(host(error))
                }
            }
        }
    }

    fn promoted_dtype(
        &mut self,
        dtypes: &[Arc<str>],
        chained: bool,
    ) -> PlanResult<Option<Arc<str>>> {
        let py = self.units.py;
        let promote = || -> PyResult<Option<Arc<str>>> {
            let np = numpy(py)?;
            let (dtype, result_type) = (np.getattr("dtype")?, np.getattr("result_type")?);
            let read: Vec<Bound<'_, PyAny>> = dtypes
                .iter()
                .map(|x| dtype.call1((&**x,)))
                .collect::<PyResult<_>>()?;
            let Some(first) = read.first() else {
                return Ok(None);
            };
            let out = match chained {
                true => read[1..]
                    .iter()
                    .try_fold(first.clone(), |a, b| result_type.call1((a, b)))?,
                false => result_type.call1(PyTuple::new(py, &read)?)?,
            };
            Ok(Some(Arc::from(out.str()?.to_str()?)))
        };
        match promote() {
            Err(error) if error.is_instance_of::<pyo3::exceptions::PyTypeError>(py) => Ok(None),
            out => out.map_err(host),
        }
    }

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
#[pyo3(signature = (spool, overlap = None, keep_partial = None, snap_coords = Maybe::Omitted, tolerance = None, conflict = Maybe::Omitted, group = None, on_missing_dim = Maybe::Omitted, max_shift = None, samples = None, **kwargs))]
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
    samples: Option<Bound<'py, PyAny>>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let given = (overlap, keep_partial, snap_coords, tolerance, conflict);
    chunked(
        spool,
        given,
        (group, on_missing_dim, max_shift, samples, kwargs),
        false,
    )
}

/// Return the plan `chunk` would execute, without touching any data.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#chunk_plan>.
#[pyfunction]
#[pyo3(signature = (spool, overlap = None, keep_partial = None, snap_coords = Maybe::Omitted, tolerance = None, conflict = Maybe::Omitted, group = None, on_missing_dim = Maybe::Omitted, max_shift = None, samples = None, **kwargs))]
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
    samples: Option<Bound<'py, PyAny>>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let given = (overlap, keep_partial, snap_coords, tolerance, conflict);
    chunked(
        spool,
        given,
        (group, on_missing_dim, max_shift, samples, kwargs),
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
    Option<Bound<'py, PyAny>>,
    Option<&'a Bound<'py, PyDict>>,
);

/// A chunk of the spool, or, `diagnose`d, the plan it makes.
fn chunked<'py>(
    spool: &Bound<'py, PyAny>,
    (overlap, keep_partial, snap_coords, tolerance, conflict): Given<'py>,
    (group, on_missing_dim, max_shift, samples, kwargs): Rest<'_, 'py>,
    diagnose: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let unset = python!(py, "dasrust._borrowed", "_UNSET")?;
    python!(py, "dasrust._borrowed", "_warn_snap_coords")?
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
    let samples = samples.map_or(Ok(false), |x| x.is_truthy())?;
    let s = state(spool)?;
    if kwargs.len() != 1 {
        return Err(param(format!(
            "Chunking only supported along one dimension. You passed kwargs: {}",
            kwargs.str()?
        )));
    }
    let (name, value) = kwargs.iter().next().expect("one keyword");
    let name: String = name.extract()?;
    if !python!(py, "dasrust._borrowed", "explicit_ranges")?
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
        && let Some(fill) = fill_of(s.get(), &name)
    {
        let merge = &fill.merge;
        let tolerance = merge.tolerance.as_ref().map(|t| held(py, t));
        let max_shift = merge.max_shift.into_pyobject(py)?.into_any();
        let keep_partial = keep_partial.map(|k| k.is_truthy()).transpose()?;
        let options = Options {
            overlap,
            keep_partial: keep_partial.unwrap_or(false),
            conflict,
            tolerance,
            max_shift: Some(max_shift),
            group,
            on_missing_dim,
            samples,
            fill: Some(Fill {
                value: held(py, merge.fill.as_ref().expect("a fill's value")),
                rows: fill.rows(py)?,
                pending: None,
            }),
            diagnose,
        };
        return plan_chunk(spool, &s, (name, value), options);
    }
    s.get().check(py)?;
    let keep_partial = keep_partial
        .map(|k| k.is_truthy())
        .transpose()?
        .unwrap_or(false);
    let options = Options {
        overlap,
        keep_partial,
        conflict,
        tolerance,
        max_shift,
        group,
        on_missing_dim,
        samples,
        fill: None,
        diagnose,
    };
    plan_chunk(spool, &s, (name, value), options)
}

/// What `chunk` was asked past its length, each as the caller gave it,
/// and the fill a chunk of a fill takes on.
#[derive(Default)]
pub struct Options<'py> {
    pub overlap: Option<Bound<'py, PyAny>>,
    pub keep_partial: bool,
    pub conflict: Maybe<'py>,
    pub tolerance: Option<Bound<'py, PyAny>>,
    pub max_shift: Option<Bound<'py, PyAny>>,
    pub group: Option<Bound<'py, PyAny>>,
    pub on_missing_dim: Maybe<'py>,
    /// The length and overlap count samples.
    pub samples: bool,
    pub fill: Option<Fill<'py>>,
    /// A plan dascore's `chunk_plan` reports.
    pub diagnose: bool,
}

/// A fill's options, which its plan's outputs load with: its value, the
/// rows it plans over, and for `fill_gaps` itself, what a chunk of it
/// takes on.
pub struct Fill<'py> {
    pub value: Bound<'py, PyAny>,
    pub rows: Arc<Rows>,
    pub pending: Option<super::Held<super::fill::Pending>>,
}

/// The fill a chunk of `s` along `name` takes on, where `s` is a fill along
/// `name` whose attrs no conflict other than "raise" settled over its whole
/// stretches.
fn fill_of<'a>(s: &'a State, name: &str) -> Option<&'a super::fill::Pending> {
    let fill = s.pending.as_deref()?;
    (fill.dim == name && fill.merge.conflict == Conflict::Raise).then_some(fill)
}

/// The rows a chunk or a fill plans over (`_plan_frames`), the dimensions
/// whose identities no longer describe what loads, and the labels of the
/// rows of no step, which `windows` cut.
pub struct Rows {
    pub over: Over,
    stale: HashSet<String>,
    labels: HashMap<usize, Column>,
}

impl Rows {
    pub fn read(s: &Bound<'_, State>, name: &str, windows: bool) -> PyResult<Arc<Rows>> {
        let py = s.py();
        // re-chunking the plan's own dimension plans over its members
        let mut frames = over(py, s, name)?;
        frames.cut(name, Taken::Exact).raised(py)?;
        let labels = match windows {
            true => frames.labels(name).raised(py)?,
            false => HashMap::new(),
        };
        frames.sources.warn()?;
        Ok(Arc::new(Rows {
            stale: frames.stale(),
            over: frames.over,
            labels,
        }))
    }
}

/// The plan of a chunk along `name`, its options resolved as dascore's
/// `build_chunk_plan` resolves them; a fill's, with `fill`. The spool it
/// makes, or, `diagnose`d, dascore's `ChunkPlan` of it.
pub fn plan_chunk<'py>(
    spool: &Bound<'py, PyAny>,
    s: &Bound<'py, State>,
    (name, value): (String, Bound<'py, PyAny>),
    Options {
        overlap,
        keep_partial,
        conflict,
        tolerance,
        max_shift,
        group,
        on_missing_dim,
        samples,
        fill,
        diagnose,
    }: Options<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let param = |m: String| dascore(py, "ParameterError", m);
    // an explicit None is refused, as dascore's validator refuses it
    let conflict = conflict.or(PyString::new(py, "raise").into_any());
    python!(py, "dasrust._borrowed", "validate_conflict")?.call1((&conflict,))?;
    let mut tolerances = PyTolerances::new(py, &name, tolerance, max_shift);
    let max_shift = tolerances.read()?;
    let value = if value.is(py.Ellipsis()) {
        none(py)
    } else {
        numpys(value)?
    };
    let overlap = overlap.map(numpys).transpose()?;
    let check = python!(py, "dasrust._borrowed", "_validate_quantity")?;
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
    if samples {
        let lengths = [Some(&value), overlap.as_ref()];
        for x in lengths.into_iter().flatten().filter(|x| !x.is_none()) {
            let duration = python!(py, "dascore.utils.time", "is_timedelta64")?.call1((x,))?;
            // numpy counts a timedelta64 among its integers
            if !is_int(x)? || duration.is_truthy()? {
                return Err(param("When samples==True values must be integers.".into()));
            }
        }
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
    crate::helpers::validate_on_missing_dim(&on_missing_dim)?;
    let quantity = python!(py, "pint", "Quantity")?;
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
    let rows = match &fill {
        Some(fill) => fill.rows.clone(),
        None => Rows::read(s, &name, !merge)?,
    };
    let Rows {
        over,
        stale,
        labels,
    } = &*rows;
    let trimmed: Vec<String> = stale.iter().cloned().collect();
    let args = Args {
        name: &name,
        merge,
        keep_partial,
        align: false,
        conflict: conflict_kind,
        group: group.as_deref(),
        kind_names: &kinds,
        max_drift: None,
        sampling_tolerance: sampling,
        raise_missing: on_missing_dim.extract::<String>()? == "raise",
        origins: &over.origins,
        labels,
        per_partition,
        data_size: value.is_instance(quantity)?
            && python!(py, "dascore.units", "is_data_size")?
                .call1((&value,))?
                .is_truthy()?,
        samples: match samples && !merge {
            true => {
                let overlap = overlap.as_ref().filter(|o| !o.is_none());
                Some((value.extract()?, overlap.map(|o| o.extract()).transpose()?))
            }
            false => None,
        },
        trimmed: &trimmed,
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
    let planned = chunk::plan(&over.working, &over.columns, &args, &mut host, &mut spread);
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
    let policy = (None, conflict_kind);
    let (made, outputs) = over
        .planned(&plan, (&name, stale), policy, &token())
        .raised(py)?;
    let mut merge = merge_options(conflict_kind, &host);
    merge.fill = fill.as_ref().map(|f| erased(&f.value));
    let asked = diagnose.then(|| super::chunk_plan::Asked {
        overlap: overlap.clone(),
        keep_partial,
        tolerance: host.tolerances.gap.clone(),
        max_shift: host.max_shift,
        fill_value: fill.as_ref().map(|f| f.value.clone()),
        conflict: conflict.clone(),
        on_missing_dim: on_missing_dim.clone(),
        samples,
        sampling,
    });
    let (rel, collapsing) = (made.rows.clone(), made.raw);
    let source = Planned {
        plan: made,
        parent: over.parent.clone_ref(py),
        outer: over.outer.clone(),
        merge: Some(merge),
        windows: None,
        stamps: vec![],
        held: Default::default(),
    };
    let view = View::new(Arc::new(Memory::of(outputs)), Spec::default());
    let mut out = State::new(
        view,
        Source::Plan(super::Held::new(py, source)?),
        Residuals::default(),
    );
    out.pending = fill.and_then(|f| f.pending);
    let chunked = spool_of(spool, out)?;
    let Some(asked) = asked else {
        return Ok(chunked);
    };
    let over = (&plan, &*rel, collapsing);
    super::chunk_plan::chunk_plan(&chunked, over, (&name, &value), asked)
}

/// The plan merging `rel`'s rows along `name` as `chunk(name=None)` plans
/// them, their frame having these `columns`, by `group` and under the
/// caller's seam options; and the merge's options, which its outputs load
/// with.
pub fn merge_plan<'py>(
    py: Python<'py>,
    (rel, columns): (&Relation, &[String]),
    (name, origins, trimmed): (&str, &[Origin], &[String]),
    (group, conflict): (&[String], &Bound<'py, PyAny>),
    (tolerance, max_shift): (Option<Bound<'py, PyAny>>, Option<Bound<'py, PyAny>>),
) -> PyResult<(output::Plan, Merge)> {
    let mut tolerances = PyTolerances::new(py, name, tolerance, max_shift);
    let max_shift = tolerances.read()?;
    let (kinds, sampling) = config_kinds(py)?;
    let conflict_kind = Conflict::named(&conflict.extract::<String>()?);
    let args = Args {
        name,
        merge: true,
        keep_partial: false,
        align: false,
        conflict: conflict_kind,
        group: Some(group),
        kind_names: &kinds,
        max_drift: None,
        sampling_tolerance: sampling,
        raise_missing: true,
        origins,
        labels: &Default::default(),
        per_partition: false,
        data_size: false,
        samples: None,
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
    let planned = chunk::plan(rel, columns, &args, &mut host, &mut spread);
    let none = || Ok(vec![PyString::new(py, "None").into_any(); 2]);
    let plan = settled(py, planned, (spread, &host), none)?;
    Ok((plan, merge_options(conflict_kind, &host)))
}

/// A plan as planning left it, its runs coalesced: the spread warned of
/// and the planner's warnings given, a callback's own exception raised as
/// it was, any other error with the request `shown` as the caller gave it.
fn settled<'py>(
    py: Python<'py>,
    planned: PlanResult<output::Plan>,
    (spread, host): (bool, &PyHost<'py>),
    shown: impl Fn() -> PyResult<Vec<Bound<'py, PyAny>>>,
) -> PyResult<output::Plan> {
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
fn merge_options(conflict: Conflict, host: &PyHost<'_>) -> Merge {
    Merge {
        conflict,
        tolerance: host.tolerances.gap.as_ref().map(erased),
        max_shift: host.max_shift,
        fill: None,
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
