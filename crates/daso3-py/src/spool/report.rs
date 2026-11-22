//! `get_gaps` and `get_coverage`: the engine's report, laid out as
//! dascore's frames, with pandas inferring each column's dtype from the
//! same values dascore's frames are built of.

use daso3_core::plan::along::Units;
use daso3_core::plan::error::{Class, Error, Result as PlanResult};
use daso3_core::plan::report::{self, Args, Cell, Labels, Report, Tolerances};
use daso3_core::plan::seams::Tolerance;
use daso3_core::relation::Family;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};

use super::{State, dascore_error, state};
use crate::convert::numpy;

/// A planning error as dascore raises it, the caller's arguments filled in.
pub fn plan_error(py: Python<'_>, e: Error, args: &[(&str, &Bound<'_, PyAny>)]) -> PyErr {
    let mut message = e.message;
    for (key, value) in args {
        let shown = value.repr().map(|r| r.to_string()).unwrap_or_default();
        message = message.replace(&format!("{{{key}}}"), &shown);
    }
    match e.class {
        Class::Parameter => dascore_error(py, "ParameterError", message),
        Class::Chunk => dascore_error(py, "ChunkError", message),
        Class::Unit => dascore_error(py, "UnitError", message),
        Class::InvalidSpoolQuery => dascore_error(py, "InvalidSpoolQueryError", message),
        Class::CoordMerge => dascore_error(py, "CoordMergeError", message),
        Class::Value => pyo3::exceptions::PyValueError::new_err(message),
        Class::Type => pyo3::exceptions::PyTypeError::new_err(message),
        Class::Overflow => pyo3::exceptions::PyOverflowError::new_err(message),
        Class::ZeroDivision => pyo3::exceptions::PyZeroDivisionError::new_err(message),
        Class::Memory => pyo3::exceptions::PyMemoryError::new_err(message),
    }
}

/// The error a host call left, carried through the engine.
fn held(failed: &mut Option<PyErr>, e: PyErr) -> Error {
    *failed = Some(e);
    Error::new(Class::Value, "the caller failed")
}

/// pint's unit conversions, through dascore.
pub struct PyUnits<'py> {
    pub py: Python<'py>,
    pub failed: Option<PyErr>,
}

impl Units for PyUnits<'_> {
    fn base(&mut self, unit: &str) -> PlanResult<String> {
        let py = self.py;
        let run = || -> PyResult<String> {
            let q = python!(py, "dascore.units", "get_quantity")?.call1((unit,))?;
            q.call_method0("to_base_units")?
                .getattr("units")?
                .str()?
                .extract()
        };
        run().map_err(|e| held(&mut self.failed, e))
    }

    fn convert(&mut self, values: &[f64], from: &str, to: &str) -> PlanResult<Vec<f64>> {
        let py = self.py;
        let run = || -> PyResult<Vec<f64>> {
            let asarray = numpy(py)?.getattr("asarray")?;
            let array = asarray.call1((PyList::new(py, values)?, "float64"))?;
            asarray
                .call1((convert(py, &array, to, from)?, "float64"))?
                .call_method0("tolist")?
                .extract()
        };
        run().map_err(|e| held(&mut self.failed, e))
    }
}

/// A value in other units, converted by dascore.
pub fn convert<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
    to: &str,
    from: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let kwargs = PyDict::new(py);
    kwargs.set_item("to_units", to)?;
    kwargs.set_item("from_units", from)?;
    python!(py, "dascore.units", "convert_units")?.call((value,), Some(&kwargs))
}

/// Whether dascore converts `from` to `to`.
pub fn convertible(py: Python<'_>, to: &str, from: &str) -> PyResult<bool> {
    match convert(py, &1.0f64.into_pyobject(py)?.into_any(), to, from) {
        Ok(_) => Ok(true),
        Err(e)
            if e.value(py)
                .is_instance(python!(py, "dascore.exceptions", "UnitError")?)? =>
        {
            Ok(false)
        }
        Err(e) => Err(e),
    }
}

/// The caller's tolerance and `max_shift`, read as dascore reads them.
pub struct PyTolerances<'py> {
    pub py: Python<'py>,
    pub name: String,
    pub given: Option<Bound<'py, PyAny>>,
    pub max_shift: Option<Bound<'py, PyAny>>,
    pub gap: Option<Bound<'py, PyAny>>,
    pub failed: Option<PyErr>,
}

impl<'py> PyTolerances<'py> {
    pub fn new(
        py: Python<'py>,
        name: &str,
        given: Option<Bound<'py, PyAny>>,
        max_shift: Option<Bound<'py, PyAny>>,
    ) -> PyTolerances<'py> {
        PyTolerances {
            py,
            name: name.to_string(),
            given: given.filter(|x| !x.is_none()),
            max_shift,
            gap: None,
            failed: None,
        }
    }

    /// The tolerance as dascore reads it, and the resolved `max_shift`.
    pub fn read(&mut self) -> PyResult<f64> {
        let py = self.py;
        if let Some(given) = &self.given {
            let kwargs = PyDict::new(py);
            kwargs.set_item("seam", true)?;
            let gap = python!(py, "dascore.utils.gaps", "GapTolerance")?
                .getattr("from_user")?
                .call((given, &self.name), Some(&kwargs))?;
            self.gap = Some(gap);
        }
        python!(py, "dascore.utils.chunk_plan", "resolve_max_shift")?
            .call1((self.max_shift.clone(),))?
            .extract()
    }

    fn resolved(&mut self, kind: char, units: Option<Option<&str>>) -> PyResult<Option<Tolerance>> {
        let py = self.py;
        let Some(gap) = &self.gap else {
            return Ok(None);
        };
        let dtype = match kind {
            'M' => "datetime64[ns]",
            'm' => "timedelta64[ns]",
            'i' => "int64",
            _ => "float64",
        };
        let dtype = numpy(py)?.getattr("dtype")?.call1((dtype,))?;
        let units = match units {
            None => py.Ellipsis().into_bound(py),
            Some(None) => py.None().into_bound(py),
            Some(Some(u)) => PyString::new(py, u).into_any(),
        };
        let t = gap.call_method1("resolve", (dtype, units, &self.name))?;
        let count: Option<f64> = t.getattr("count")?.extract()?;
        let excess = if count.is_none() {
            let value = numpy(py)?
                .getattr("asarray")?
                .call1((t.getattr("excess")?,))?;
            let kind: String = value.getattr("dtype")?.getattr("kind")?.extract()?;
            if kind == "m" || kind == "M" {
                value
                    .call_method1("astype", ("m8[ns]",))?
                    .call_method1("view", ("int64",))?
                    .extract::<i64>()? as f64
            } else {
                value.call_method1("astype", ("float64",))?.extract()?
            }
        } else {
            0.0
        };
        Ok(Some(Tolerance {
            count,
            excess,
            seam: t.getattr("seam")?.is_truthy()?,
            nearest: t.getattr("nearest")?.is_truthy()?,
        }))
    }
}

impl Tolerances for PyTolerances<'_> {
    fn begin(&mut self) -> PlanResult<f64> {
        self.read().map_err(|e| held(&mut self.failed, e))
    }

    fn resolve(
        &mut self,
        kind: char,
        units: Option<Option<&str>>,
    ) -> PlanResult<Option<Tolerance>> {
        self.resolved(kind, units)
            .map_err(|e| held(&mut self.failed, e))
    }
}

/// Group names as the caller gave them: one name, or several.
pub fn group_of(group: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<String>>> {
    let Some(group) = group.filter(|g| !g.is_none()) else {
        return Ok(None);
    };
    if let Ok(s) = group.cast::<PyString>() {
        return Ok(Some(vec![s.to_string()]));
    }
    let mut out = vec![];
    for x in group.try_iter()? {
        out.push(x?.str()?.to_string());
    }
    Ok(Some(out))
}

/// dascore's config values a plan reads.
pub fn config_kinds(py: Python<'_>) -> PyResult<(Vec<String>, f64)> {
    let config = python!(py, "dascore", "get_config")?.call0()?;
    let kinds: Vec<String> = config.getattr("patch_kind_attrs")?.extract()?;
    let tolerance: f64 = config.getattr("sampling_group_tolerance")?.extract()?;
    Ok((kinds, tolerance))
}

/// Whether the frame keeps a dimension's untrimmed envelopes: a
/// coordinate a reader can be told of, or one a relative range selects
/// (`_source_envelopes`).
pub fn enveloped(py: Python<'_>, s: &State, name: &str) -> PyResult<bool> {
    let residuals = s.residuals.bind(py);
    if residuals.is_empty() {
        return Ok(false);
    }
    let names = python!(py, "dascore.io.index.catalog", "_hintable_names")?.call1((residuals,))?;
    let mut named = names.contains(name)?;
    for r in residuals.iter() {
        if r.get_item(2)?.is_truthy()? && r.get_item(0)?.contains(name)? {
            named = true;
        }
    }
    Ok(named && s.engine(py, |v| v.tells_envelopes())?)
}

/// The runs of the rows whose definitions the index stores without them,
/// read from each row's source as it loads (`Spool._with_runs`); a row
/// whose source is gone keeps its envelope.
pub fn source_runs(
    py: Python<'_>,
    s: &State,
    rel: &daso3_core::relation::Relation,
    name: &str,
) -> PyResult<std::collections::HashMap<usize, Vec<daso3_core::relation::defs::RunRow>>> {
    use daso3_core::manager::Coord;
    let local = s.local(py)?;
    let mut out = std::collections::HashMap::new();
    for i in daso3_core::plan::along::unread_runs(rel, name, local) {
        let patch = match super::load::patch(py, s, rel, i) {
            Ok(p) => p,
            Err(e) if super::load::missing(py, &e)? => continue,
            Err(e) => return Err(e),
        };
        let manager = patch.getattr("coords")?;
        let manager = manager.cast::<crate::manager::Manager>()?;
        let found = manager.get().inner.entries.iter().find(|e| e.name == name);
        if let Some(Coord::Numeric(c)) = found.map(|e| &e.coord) {
            let def = daso3_core::relation::Def::of_numeric(c, usize::MAX)
                .map_err(|e| crate::errors::to_py(py, e, None))?;
            out.insert(i, def.runs);
        }
    }
    Ok(out)
}

/// The report the engine makes over a spool's rows.
#[allow(clippy::too_many_arguments)]
fn run<'py>(
    spool: &Bound<'py, PyAny>,
    dim: &str,
    tolerance: Option<Bound<'py, PyAny>>,
    max_shift: Option<Bound<'py, PyAny>>,
    group: Option<Bound<'py, PyAny>>,
    on_missing_dim: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, State>, Report)> {
    let py = spool.py();
    let s = state(spool)?;
    s.get().check(py)?;
    let rel = s.get().engine(py, |v| v.realized())?;
    let cands = s.get().engine(py, |v| v.ordered())?;
    let (kinds, sampling) = config_kinds(py)?;
    let group = group_of(group.as_ref())?;
    let missing = on_missing_dim.extract::<String>().ok();
    let args = Args {
        name: dim,
        group: group.as_deref(),
        kind_names: &kinds,
        sampling_tolerance: sampling,
        raise_missing: match missing.as_deref() {
            Some("raise") => Some(true),
            Some("drop") => Some(false),
            _ => None,
        },
        enveloped: enveloped(py, s.get(), dim)?,
        runs: &source_runs(py, s.get(), &rel, dim)?,
    };
    let mut units = PyUnits { py, failed: None };
    let mut tolerances = PyTolerances::new(py, dim, tolerance, max_shift);
    let out = report::report(&rel, &cands, &args, &mut units, &mut tolerances);
    let out = match out {
        Ok(x) => x,
        Err(e) => {
            if let Some(e) = units.failed.or(tolerances.failed) {
                return Err(e);
            }
            return Err(plan_error(py, e, &[("on_missing_dim", on_missing_dim)]));
        }
    };
    Ok((s, out))
}

/// A cell's numbers as a numpy array of the frame's dtype for them.
fn labels<'py>(py: Python<'py>, v: &Labels, family: Family) -> PyResult<Bound<'py, PyAny>> {
    let np = numpy(py)?;
    Ok(match v {
        Labels::Ticks(t) => {
            let a = np
                .getattr("asarray")?
                .call1((PyList::new(py, t)?, "int64"))?;
            match family {
                Family::Time => a.call_method1("view", ("M8[ns]",))?,
                Family::Dur => a.call_method1("view", ("m8[ns]",))?,
                _ => a,
            }
        }
        Labels::Floats(f) => np
            .getattr("asarray")?
            .call1((PyList::new(py, f)?, "float64"))?,
    })
}

/// A cell's steps as the frame's step column holds them.
fn steps<'py>(
    py: Python<'py>,
    values: &[f64],
    ticks: &[Option<i64>],
    family: Family,
) -> PyResult<Bound<'py, PyAny>> {
    let np = numpy(py)?;
    if matches!(family, Family::Time | Family::Dur) {
        let v: Vec<i64> = ticks.iter().map(|x| x.unwrap_or(i64::MIN)).collect();
        return np
            .getattr("asarray")?
            .call1((PyList::new(py, v)?, "int64"))?
            .call_method1("view", ("m8[ns]",));
    }
    np.getattr("asarray")?
        .call1((PyList::new(py, values)?, "float64"))
}

/// The frame column a report carries, its units re-spelled where planning
/// re-spelled them.
fn carried_column<'py>(
    frame: &Bound<'py, PyAny>,
    rep: &Report,
    name: &str,
    column: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let series = frame.get_item(column)?;
    if column != format!("{name}_units") {
        return Ok(series);
    }
    let series = series.call_method0("copy")?;
    let values: Vec<Option<String>> = series.call_method0("tolist")?.extract().unwrap_or_default();
    for (i, u) in rep.units.iter().enumerate() {
        if let Some(u) = u
            && values.get(i).and_then(|x| x.as_deref()) != Some(&**u)
        {
            series.getattr("iloc")?.set_item(i, &**u)?;
        }
    }
    Ok(series)
}

/// One cell's gaps, as `_cell_gaps` frames them.
fn cell_gaps<'py>(
    py: Python<'py>,
    rep: &Report,
    cell: &Cell,
    names: &[String; 3],
    carried: &[(String, Bound<'py, PyAny>)],
) -> PyResult<Bound<'py, PyAny>> {
    let family = rep.family.expect("a cell holds envelopes");
    let np = numpy(py)?;
    let low = labels(py, &cell.gap_min, family)?;
    let high = labels(py, &cell.gap_max, family)?;
    let n: usize = low.len()?;
    let data = PyDict::new(py);
    let as_frame = |a: Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> {
        if cell.int_ticks {
            a.call_method1("astype", ("float64",))
        } else {
            Ok(a)
        }
    };
    data.set_item(&names[0], as_frame(low.clone())?)?;
    data.set_item(&names[1], as_frame(high.clone())?)?;
    data.set_item(
        &names[2],
        steps(py, &cell.gap_step, &cell.gap_step_ticks, family)?,
    )?;
    data.set_item("gap_size", high.call_method1("__sub__", (&low,))?)?;
    data.set_item(
        "missing",
        np.getattr("asarray")?
            .call1((PyList::new(py, &cell.missing)?, "float64"))?,
    )?;
    data.set_item(
        "group_id",
        np.getattr("full")?.call1((n, cell.group_id, "int64"))?,
    )?;
    let first = cell.rows[0];
    for (name, series) in carried {
        let one = series
            .getattr("iloc")?
            .get_item(PyList::new(py, [first])?)?;
        data.set_item(
            name,
            one.call_method1("repeat", (n,))?.call_method0("to_numpy")?,
        )?;
    }
    python!(py, "pandas", "DataFrame")?.call1((data,))
}

/// The frame's columns sliced empty, which a report with no rows keeps
/// the dtypes of.
fn empty<'py>(
    py: Python<'py>,
    columns: &[(String, Bound<'py, PyAny>)],
) -> PyResult<Bound<'py, PyAny>> {
    let data = PyDict::new(py);
    for (k, v) in columns {
        let sliced = v
            .getattr("iloc")?
            .get_item(pyo3::types::PySlice::new(py, 0, 0, 1))?;
        data.set_item(k, sliced)?;
    }
    python!(py, "pandas", "DataFrame")?.call1((data,))
}

/// The names of a dimension's envelope columns.
fn names_of(dim: &str) -> [String; 3] {
    [
        format!("{dim}_min"),
        format!("{dim}_max"),
        format!("{dim}_step"),
    ]
}

/// Return a dataframe with one row per gap along a dimension.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#get_gaps>.
#[pyfunction]
#[pyo3(signature = (spool, dim = "time".to_string(), *, tolerance = None, max_shift = None, group = None, on_missing_dim = None))]
pub fn get_gaps<'py>(
    spool: &Bound<'py, PyAny>,
    dim: String,
    tolerance: Option<Bound<'py, PyAny>>,
    max_shift: Option<Bound<'py, PyAny>>,
    group: Option<Bound<'py, PyAny>>,
    on_missing_dim: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let missing = on_missing_dim.unwrap_or_else(|| PyString::new(py, "drop").into_any());
    let (s, rep) = run(spool, &dim, tolerance, max_shift, group, &missing)?;
    let frame = s.get().frame(py)?;
    let names = names_of(&dim);
    let carried: Vec<(String, Bound<'py, PyAny>)> = rep
        .carried
        .iter()
        .map(|c| Ok((c.clone(), carried_column(&frame, &rep, &dim, c)?)))
        .collect::<PyResult<_>>()?;
    let mut columns: Vec<String> = names.to_vec();
    columns.extend(["gap_size", "missing", "group_id"].map(String::from));
    columns.extend(rep.carried.iter().cloned());
    let mut frames = vec![];
    for cell in &rep.cells {
        let gaps = match &cell.gap_min {
            Labels::Ticks(v) => v.len(),
            Labels::Floats(v) => v.len(),
        };
        if gaps > 0 {
            frames.push(cell_gaps(py, &rep, cell, &names, &carried)?);
        }
    }
    let columns_list = PyList::new(py, &columns)?;
    if frames.is_empty() {
        let pd = py.import("pandas")?;
        let low = frame.get_item(&names[0])?;
        let high = frame.get_item(&names[1])?;
        let mut parts = vec![
            (names[0].clone(), low.clone()),
            (names[1].clone(), high.clone()),
            (names[2].clone(), frame.get_item(&names[2])?),
            ("gap_size".into(), high.call_method1("__sub__", (&low,))?),
            (
                "missing".into(),
                pd.getattr("Series")?
                    .call((), Some(&[("dtype", "float64")].into_py_dict(py)?))?,
            ),
            (
                "group_id".into(),
                pd.getattr("Series")?
                    .call((), Some(&[("dtype", "int64")].into_py_dict(py)?))?,
            ),
        ];
        parts.extend(carried);
        return empty(py, &parts)?.get_item(columns_list);
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("ignore_index", true)?;
    let out = python!(py, "pandas", "concat")?.call((PyList::new(py, frames)?,), Some(&kwargs))?;
    let by = PyList::new(py, ["group_id", names[0].as_str()])?;
    let reset = PyDict::new(py);
    reset.set_item("drop", true)?;
    out.get_item(columns_list)?
        .call_method1("sort_values", (by,))?
        .call_method("reset_index", (), Some(&reset))
}

use pyo3::types::IntoPyDict;

/// A cell's envelope end or step as the frame's scalar.
fn scalar<'py>(
    py: Python<'py>,
    value: f64,
    ticks: Option<i64>,
    family: Family,
    step: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let np = numpy(py)?;
    match family {
        Family::Time if !step => python!(py, "pandas", "Timestamp")?.call1((ticks.unwrap_or(0),)),
        Family::Time | Family::Dur => match ticks {
            Some(t) if !(step && value.is_nan()) => {
                if step {
                    np.getattr("timedelta64")?.call1((t, "ns"))
                } else {
                    python!(py, "pandas", "Timedelta")?.call1((t,))
                }
            }
            _ => np.getattr("timedelta64")?.call1(("NaT", "ns")),
        },
        _ => np.getattr("float64")?.call1((value,)),
    }
}

/// Return a dataframe summarizing how complete the spool is.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#get_coverage>.
#[pyfunction]
#[pyo3(signature = (spool, dim = "time".to_string(), *, tolerance = None, max_shift = None, group = None, on_missing_dim = None))]
pub fn get_coverage<'py>(
    spool: &Bound<'py, PyAny>,
    dim: String,
    tolerance: Option<Bound<'py, PyAny>>,
    max_shift: Option<Bound<'py, PyAny>>,
    group: Option<Bound<'py, PyAny>>,
    on_missing_dim: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let missing = on_missing_dim.unwrap_or_else(|| PyString::new(py, "drop").into_any());
    let (s, rep) = run(spool, &dim, tolerance, max_shift, group, &missing)?;
    let frame = s.get().frame(py)?;
    let names = names_of(&dim);
    let carried: Vec<(String, Bound<'py, PyAny>)> = rep
        .carried
        .iter()
        .map(|c| Ok((c.clone(), carried_column(&frame, &rep, &dim, c)?)))
        .collect::<PyResult<_>>()?;
    let mut columns: Vec<String> = names.to_vec();
    columns.extend(
        [
            "span",
            "gap_total",
            "covered",
            "coverage",
            "missing",
            "group_id",
        ]
        .map(String::from),
    );
    columns.extend(rep.carried.iter().cloned());
    let columns_list = PyList::new(py, &columns)?;
    let pd = py.import("pandas")?;
    if rep.cells.is_empty() {
        let low = frame.get_item(&names[0])?;
        let high = frame.get_item(&names[1])?;
        let span = high.call_method1("__sub__", (&low,))?;
        let float = || {
            pd.getattr("Series")?
                .call((), Some(&[("dtype", "float64")].into_py_dict(py)?))
        };
        let mut parts = vec![
            (names[0].clone(), low.clone()),
            (names[1].clone(), high.clone()),
            (names[2].clone(), frame.get_item(&names[2])?),
            ("span".into(), span.clone()),
            ("gap_total".into(), span.clone()),
            ("covered".into(), span.clone()),
            ("coverage".into(), float()?),
            ("missing".into(), float()?),
            (
                "group_id".into(),
                pd.getattr("Series")?
                    .call((), Some(&[("dtype", "int64")].into_py_dict(py)?))?,
            ),
        ];
        parts.extend(carried);
        return empty(py, &parts)?.get_item(columns_list);
    }
    let family = rep.family.expect("cells hold envelopes");
    let rows = PyList::empty(py);
    for cell in &rep.cells {
        let gaps = cell_gaps(py, &rep, cell, &names, &carried)?;
        let low = scalar(py, cell.low, cell.low_ticks, family, false)?;
        let high = scalar(py, cell.high, cell.high_ticks, family, false)?;
        let span = high.call_method1("__sub__", (&low,))?;
        let gap_total = if gaps.len()? > 0 {
            gaps.get_item("gap_size")?.call_method0("sum")?
        } else {
            span.call_method1("__sub__", (&span,))?
        };
        let kwargs = PyDict::new(py);
        kwargs.set_item("skipna", false)?;
        let missing = gaps
            .get_item("missing")?
            .call_method("sum", (), Some(&kwargs))?;
        let row = PyDict::new(py);
        row.set_item(&names[0], low)?;
        row.set_item(&names[1], high)?;
        row.set_item(
            &names[2],
            scalar(py, cell.step, cell.step_ticks, family, true)?,
        )?;
        row.set_item("span", span)?;
        row.set_item("gap_total", gap_total)?;
        row.set_item("missing", missing)?;
        row.set_item("group_id", cell.group_id)?;
        for (name, series) in &carried {
            row.set_item(name, series.getattr("iloc")?.get_item(cell.rows[0])?)?;
        }
        rows.append(row)?;
    }
    let out = pd.getattr("DataFrame")?.call1((rows,))?;
    let covered = out
        .get_item("span")?
        .call_method1("__sub__", (out.get_item("gap_total")?,))?;
    out.set_item("covered", &covered)?;
    let to_float = python!(py, "dascore.utils.time", "to_float")?;
    let np = numpy(py)?;
    let as_float = |x: Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> {
        let kwargs = [("dtype", "float64")].into_py_dict(py)?;
        np.getattr("asarray")?
            .call((to_float.call1((x,))?,), Some(&kwargs))
    };
    let covered = as_float(out.get_item("covered")?)?;
    let total = as_float(out.get_item("span")?)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("out", np.getattr("ones_like")?.call1((&total,))?)?;
    kwargs.set_item("where", total.call_method1("__ne__", (0,))?)?;
    let coverage = np
        .getattr("divide")?
        .call((covered, &total), Some(&kwargs))?;
    out.set_item("coverage", coverage)?;
    let reset = PyDict::new(py);
    reset.set_item("drop", true)?;
    out.get_item(columns_list)?
        .call_method("reset_index", (), Some(&reset))
}
