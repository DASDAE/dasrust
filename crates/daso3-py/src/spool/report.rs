//! `get_gaps` and `get_coverage`: the engine's report, laid out as
//! dascore's frames, each column built once in the dtype dascore's frames
//! give it.

use daso3_core::error::Result as PlanResult;
use daso3_core::plan::along::Units;
use daso3_core::plan::report::{self, Args, Cell, LabelKind, Labels, Report, Tolerances};
use daso3_core::plan::seams::Tolerance;
use daso3_core::relation::Family;
use pyo3::prelude::*;
use pyo3::pyclass::CompareOp;
use pyo3::types::{PyDict, PyList, PyString};

use super::{State, frame, state};
use crate::convert::numpy;
use crate::errors::{host, to_py, to_py_with};
use crate::py::Maybe;

/// pint's unit conversions, through dascore.
pub struct PyUnits<'py> {
    pub py: Python<'py>,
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
        run().map_err(host)
    }

    fn convert(&mut self, values: &[f64], from: &str, to: &str) -> PlanResult<Vec<f64>> {
        let py = self.py;
        let run = || -> PyResult<Vec<f64>> {
            let asarray = numpy(py)?.getattr("asarray")?;
            let array = frame::floats(py, values.iter().copied().map(Some))?;
            asarray
                .call1((convert(py, &array, to, from)?, "float64"))?
                .call_method0("tolist")?
                .extract()
        };
        run().map_err(host)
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

    fn resolved(
        &mut self,
        kind: LabelKind,
        units: Option<Option<&str>>,
    ) -> PyResult<Option<Tolerance>> {
        let py = self.py;
        let Some(gap) = &self.gap else {
            return Ok(None);
        };
        let dtype = numpy(py)?.getattr("dtype")?.call1((kind.dtype(),))?;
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
        self.read().map_err(host)
    }

    fn resolve(
        &mut self,
        kind: LabelKind,
        units: Option<Option<&str>>,
    ) -> PlanResult<Option<Tolerance>> {
        self.resolved(kind, units).map_err(host)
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
    let rows = daso3_core::plan::along::unread_runs(rel, name, s.local(py)?);
    runs_of(py, rows, name, |i| super::load::patch(py, s, rel, i))
}

/// The runs of `name` in the patch `load` gives each of `rows`; a row
/// whose source is gone states none.
pub fn runs_of<'py>(
    py: Python<'py>,
    rows: Vec<usize>,
    name: &str,
    load: impl Fn(usize) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<std::collections::HashMap<usize, Vec<daso3_core::relation::defs::RunRow>>> {
    use daso3_core::coords::Coord;
    let mut out = std::collections::HashMap::new();
    for i in rows {
        let gone = |e: &PyErr| -> PyResult<bool> {
            let file = e.is_instance_of::<pyo3::exceptions::PyFileNotFoundError>(py);
            Ok(file || super::load::missing(py, e)?)
        };
        let patch = match load(i) {
            Ok(p) => p,
            Err(e) if gone(&e)? => continue,
            Err(e) => return Err(e),
        };
        let manager = patch.getattr("coords")?;
        let manager = manager.cast::<crate::manager::Manager>()?;
        let found = manager.get().inner.entries.iter().find(|e| e.name == name);
        if let Some(Coord::Numeric(c)) = found.map(|e| &e.coord) {
            let def = daso3_core::relation::Def::of_numeric(c, usize::MAX)
                .map_err(|e| to_py(py, e, None))?;
            out.insert(i, def.runs);
        }
    }
    Ok(out)
}

/// The report the engine makes over a spool's rows.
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
    let mut units = PyUnits { py };
    let mut tolerances = PyTolerances::new(py, dim, tolerance, max_shift);
    let out = report::report(&rel, &cands, &args, &mut units, &mut tolerances)
        .map_err(|e| to_py_with(py, e, None, std::slice::from_ref(on_missing_dim)))?;
    Ok((s, out))
}

/// One value of a report column, as the frame holds it.
#[derive(Clone, Copy)]
enum Value {
    Instant(Option<i64>),
    Duration(Option<i64>),
    Int(i64),
    Float(f64),
}

/// A report column of one dtype: datetime64 or timedelta64, int64, or
/// float64 where ints and floats meet; objects for several families.
fn column<'py>(py: Python<'py>, values: &[Value]) -> PyResult<Bound<'py, PyAny>> {
    use Value::*;
    let ticks = |dtype| {
        let values = values.iter().map(|v| match v {
            Instant(t) | Duration(t) => *t,
            _ => None,
        });
        frame::ticks(py, values, dtype)
    };
    if values.iter().all(|v| matches!(v, Instant(_))) {
        return ticks("datetime64[ns]");
    }
    if values.iter().all(|v| matches!(v, Duration(_))) {
        return ticks("timedelta64[ns]");
    }
    if values.iter().all(|v| matches!(v, Int(_))) {
        let ints = values.iter().map(|v| match v {
            Int(x) => x.to_ne_bytes(),
            _ => unreachable!("ints"),
        });
        return frame::written(py, ints, "int64");
    }
    if values.iter().all(|v| matches!(v, Int(_) | Float(_))) {
        let floats = values.iter().map(|v| match v {
            Int(x) => Some(*x as f64),
            Float(x) => Some(*x),
            _ => unreachable!("numbers"),
        });
        return frame::floats(py, floats);
    }
    let items = values
        .iter()
        .map(|v| match v {
            Instant(Some(t)) => python!(py, "pandas", "Timestamp")?.call1((*t,)),
            Duration(Some(t)) => python!(py, "pandas", "Timedelta")?.call1((*t,)),
            Instant(None) | Duration(None) => python!(py, "pandas", "NaT").cloned(),
            Int(x) => Ok(x.into_pyobject(py)?.into_any()),
            Float(x) => Ok(x.into_pyobject(py)?.into_any()),
        })
        .collect::<PyResult<Vec<_>>>()?;
    frame::objects(py, items)
}

/// A coverage column as dascore's frame holds it, from each kind's arrays:
/// steps as numpy's scalars typed as pandas types them (a missing duration
/// in the unit `nat` gives its cell); gap totals of one dtype where their
/// cells share one, else numbers as numpy's and durations as pandas', the
/// numbers at `spanned` as Python's, a span less itself (a cell without
/// gaps) of pandas' minimum and maximum.
fn arrayed<'py>(
    py: Python<'py>,
    values: &[Value],
    nat: Option<&[&str]>,
    spanned: &[bool],
) -> PyResult<Bound<'py, PyAny>> {
    if nat.is_none() {
        let one = column(py, values)?;
        if !one.getattr("dtype")?.getattr("kind")?.eq("O")? {
            return Ok(one);
        }
    }
    let np = numpy(py)?;
    let items = values
        .iter()
        .zip(spanned.iter().chain(std::iter::repeat(&false)))
        .enumerate()
        .map(|(k, (v, &spanned))| match (v, nat) {
            (Value::Float(x), _) if spanned => Ok(x.into_pyobject(py)?.into_any()),
            (Value::Duration(Some(t)), Some(_)) => np.getattr("timedelta64")?.call1((*t, "ns")),
            (Value::Duration(None), Some(units)) => {
                np.getattr("timedelta64")?.call1(("NaT", units[k]))
            }
            (Value::Duration(Some(t)), None) => python!(py, "pandas", "Timedelta")?.call1((*t,)),
            (Value::Float(x), _) => np.getattr("float64")?.call1((*x,)),
            (Value::Int(x), _) => np.getattr("int64")?.call1((*x,)),
            _ => python!(py, "pandas", "NaT").cloned(),
        })
        .collect::<PyResult<Vec<_>>>()?;
    match nat {
        Some(_) => python!(py, "pandas", "Series")?.call1((PyList::new(py, items)?,)),
        None => frame::objects(py, items),
    }
}

/// The unit of each cell's missing step: dascore holds each kind's steps
/// in its own dtype (`_as_kind`), and steps the frame holds as objects,
/// missing throughout a kind's rows and the segments cut from them, coerce
/// to seconds.
fn nat_units(frame: &Bound<'_, PyAny>, rep: &Report, column: &str) -> PyResult<Vec<&'static str>> {
    let steps = frame.get_item(column)?;
    let objects = steps.getattr("dtype")?.getattr("kind")?.eq("O")?;
    let stated: Vec<bool> = steps
        .call_method0("notna")?
        .call_method0("tolist")?
        .extract()?;
    let mut stepped = vec![];
    for cell in rep
        .cells
        .iter()
        .filter(|c| !c.step.is_nan() || c.rows.iter().any(|&i| stated[i]))
    {
        stepped.push(cell.family);
    }
    let unit = |c: &Cell| match objects && !stepped.contains(&c.family) {
        true => "s",
        false => "ns",
    };
    Ok(rep.cells.iter().map(unit).collect())
}

/// A label of a cell as the frame holds it; integers counted in ticks are
/// floats again.
fn label(cell: &Cell, ticks: Option<i64>, float: f64) -> Value {
    match (cell.family, ticks) {
        (Family::Time, t) => Value::Instant(t),
        (Family::Dur, t) => Value::Duration(t),
        (_, Some(t)) => Value::Float(t as f64),
        (_, None) => Value::Float(float),
    }
}

/// A step or size of a cell as the frame holds it: ticks of a number are
/// ints.
fn length(cell: &Cell, ticks: Option<i64>, float: f64) -> Value {
    match (cell.family, ticks) {
        (Family::Time | Family::Dur, t) => Value::Duration(t),
        (_, Some(t)) => Value::Int(t),
        (_, None) => Value::Float(float),
    }
}

/// A gap's end: whole ticks or a float.
fn end(labels: &Labels, k: usize) -> (Option<i64>, f64) {
    match labels {
        Labels::Ticks(v) => (Some(v[k]), v[k] as f64),
        Labels::Floats(v) => (None, v[k]),
    }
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

/// The columns a report's rows carry, each taken once at those rows as the
/// values dascore's frames are built of, a gap frame's as a numpy array, a
/// coverage frame's as scalars, which pandas infers a dtype from.
fn carried_at<'py>(
    py: Python<'py>,
    carried: &[(String, Bound<'py, PyAny>)],
    rows: &[usize],
    scalars: bool,
) -> PyResult<Vec<(String, Bound<'py, PyAny>)>> {
    let at = PyList::new(py, rows)?;
    let out = if scalars { "tolist" } else { "to_numpy" };
    carried
        .iter()
        .map(|(name, series)| {
            let taken = series.getattr("iloc")?.get_item(&at)?;
            Ok((name.clone(), taken.call_method0(out)?))
        })
        .collect()
}

/// The report's carried columns, as the frame holds them.
fn carried_of<'py>(
    frame: &Bound<'py, PyAny>,
    rep: &Report,
    dim: &str,
) -> PyResult<Vec<(String, Bound<'py, PyAny>)>> {
    rep.carried
        .iter()
        .map(|c| Ok((c.clone(), carried_column(frame, rep, dim, c)?)))
        .collect()
}

/// A frame of these columns, in order.
fn table<'py>(
    py: Python<'py>,
    columns: Vec<(String, Bound<'py, PyAny>)>,
) -> PyResult<Bound<'py, PyAny>> {
    let data = PyDict::new(py);
    for (k, v) in columns {
        data.set_item(k, v)?;
    }
    python!(py, "pandas", "DataFrame")?.call1((data,))
}

/// Return a dataframe with one row per gap along a dimension.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#get_gaps>.
#[pyfunction]
#[pyo3(signature = (spool, dim = "time".to_string(), *, tolerance = None, max_shift = None, group = None, on_missing_dim = Maybe::Omitted))]
pub fn get_gaps<'py>(
    spool: &Bound<'py, PyAny>,
    dim: String,
    tolerance: Option<Bound<'py, PyAny>>,
    max_shift: Option<Bound<'py, PyAny>>,
    group: Option<Bound<'py, PyAny>>,
    on_missing_dim: Maybe<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    // an explicit None is refused, as dascore's validator refuses it
    let missing = on_missing_dim.or(PyString::new(py, "drop").into_any());
    let (s, rep) = run(spool, &dim, tolerance, max_shift, group, &missing)?;
    let frame = s.get().frame(py)?;
    let names = names_of(&dim);
    let carried = carried_of(&frame, &rep, &dim)?;
    let gaps = rep.gaps();
    if gaps.is_empty() {
        let pd = py.import("pandas")?;
        // the rows reported, their range in its kind's dtype where the
        // frame holds several kinds as objects (`_own_dtypes`)
        let mut rows: Vec<usize> = rep.cells.iter().flat_map(|c| c.rows.clone()).collect();
        rows.sort_unstable();
        let ends = frame
            .get_item(PyList::new(py, &names)?)?
            .getattr("iloc")?
            .get_item(PyList::new(py, rows)?)?;
        let ends = python!(py, "dascore.utils.chunk_plan", "_own_dtypes")?.call1((ends, &dim))?;
        let low = ends.get_item(&names[0])?;
        let high = ends.get_item(&names[1])?;
        let series = |dtype: &str| {
            pd.getattr("Series")?
                .call((), Some(&[("dtype", dtype)].into_py_dict(py)?))
        };
        let mut parts = vec![
            (names[0].clone(), low.clone()),
            (names[1].clone(), high.clone()),
            (names[2].clone(), ends.get_item(&names[2])?),
            ("gap_size".into(), high.sub(&low)?),
            ("missing".into(), series("float64")?),
            ("group_id".into(), series("int64")?),
        ];
        parts.extend(carried);
        return empty(py, &parts);
    }
    let mut columns: [Vec<Value>; 4] = Default::default();
    let (mut lost, mut groups, mut first) = (vec![], vec![], vec![]);
    for &(c, k) in &gaps {
        let cell = &rep.cells[c];
        let (lo, hi) = (end(&cell.gap_min, k), end(&cell.gap_max, k));
        let (ticks, float) = cell.gap_size(k).map_err(|e| to_py(py, e, None))?;
        columns[0].push(label(cell, lo.0, lo.1));
        columns[1].push(label(cell, hi.0, hi.1));
        columns[2].push(length(cell, cell.gap_step_ticks[k], cell.gap_step[k]));
        columns[3].push(length(cell, ticks, float));
        lost.push(Some(cell.missing[k]));
        groups.push(cell.group_id.to_ne_bytes());
        first.push(cell.rows[0]);
    }
    let [lo, hi, steps, sizes] = columns;
    let mut out = vec![
        (names[0].clone(), column(py, &lo)?),
        (names[1].clone(), column(py, &hi)?),
        (names[2].clone(), column(py, &steps)?),
        ("gap_size".into(), column(py, &sizes)?),
        ("missing".into(), frame::floats(py, lost.into_iter())?),
        (
            "group_id".into(),
            frame::written(py, groups.into_iter(), "int64")?,
        ),
    ];
    out.extend(carried_at(py, &carried, &first, false)?);
    table(py, out)
}

use pyo3::types::IntoPyDict;

/// Return a dataframe summarizing how complete the spool is.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#get_coverage>.
#[pyfunction]
#[pyo3(signature = (spool, dim = "time".to_string(), *, tolerance = None, max_shift = None, group = None, on_missing_dim = Maybe::Omitted))]
pub fn get_coverage<'py>(
    spool: &Bound<'py, PyAny>,
    dim: String,
    tolerance: Option<Bound<'py, PyAny>>,
    max_shift: Option<Bound<'py, PyAny>>,
    group: Option<Bound<'py, PyAny>>,
    on_missing_dim: Maybe<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    // an explicit None is refused, as dascore's validator refuses it
    let missing = on_missing_dim.or(PyString::new(py, "drop").into_any());
    let (s, rep) = run(spool, &dim, tolerance, max_shift, group, &missing)?;
    let frame = s.get().frame(py)?;
    let names = names_of(&dim);
    let carried = carried_of(&frame, &rep, &dim)?;
    let pd = py.import("pandas")?;
    if rep.cells.is_empty() {
        let low = frame.get_item(&names[0])?;
        let high = frame.get_item(&names[1])?;
        let span = high.sub(&low)?;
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
        return empty(py, &parts);
    }
    let np = numpy(py)?;
    // a cell's float sums as numpy sums its frame's column
    let summed = |values: Vec<f64>, nan_skipped: bool| -> PyResult<f64> {
        let array = frame::floats(py, values.into_iter().map(Some))?;
        let sum = if nan_skipped { "nansum" } else { "sum" };
        np.getattr(sum)?.call1((array,))?.extract()
    };
    // the gaps sized before the spans, as dascore's frame sizes them
    let totals = rep
        .cells
        .iter()
        .map(Cell::tick_total)
        .collect::<daso3_core::error::Result<Vec<_>>>()
        .map_err(|e| to_py(py, e, None))?;
    let mut columns: [Vec<Value>; 5] = Default::default();
    let (mut lost, mut groups, mut first, mut gapless) = (vec![], vec![], vec![], vec![]);
    for (cell, &ticks) in rep.cells.iter().zip(&totals) {
        let gaps = cell.gap_count();
        gapless.push(gaps == 0);
        let low = label(cell, cell.low_ticks, cell.low);
        let high = label(cell, cell.high_ticks, cell.high);
        let step = cell.step_ticks.filter(|_| !cell.step.is_nan());
        let every = length(cell, step, cell.step);
        let span = match (low, high) {
            (Value::Float(a), Value::Float(b)) => Value::Float(b - a),
            (Value::Instant(a) | Value::Duration(a), Value::Instant(b) | Value::Duration(b)) => {
                match a.zip(b) {
                    Some((a, b)) => Value::Duration(Some(match b.checked_sub(a) {
                        Some(t) => t,
                        // past pandas' range its subtraction refuses, as dascore's does
                        None => {
                            let class = match cell.family {
                                Family::Time => python!(py, "pandas", "Timestamp")?,
                                _ => python!(py, "pandas", "Timedelta")?,
                            };
                            let (a, b) = (class.call1((a,))?, class.call1((b,))?);
                            b.sub(a)?.getattr("value")?.extract()?
                        }
                    })),
                    None => Value::Duration(None),
                }
            }
            _ => unreachable!("a cell's ends are of one family"),
        };
        let total = match (span, ticks) {
            (_, _) if gaps == 0 => match span {
                Value::Duration(t) => Value::Duration(t.map(|_| 0)),
                Value::Float(x) => Value::Float(if x.is_finite() { 0.0 } else { f64::NAN }),
                _ => unreachable!("a span is a duration or a float"),
            },
            (Value::Duration(_), t) => Value::Duration(t),
            (_, Some(t)) => Value::Int(t),
            (_, None) => {
                let sizes = (0..gaps).map(|k| cell.gap_size(k).map(|(_, x)| x));
                let sizes = sizes.collect::<daso3_core::error::Result<_>>();
                Value::Float(summed(sizes.map_err(|e| to_py(py, e, None))?, true)?)
            }
        };
        columns[0].push(low);
        columns[1].push(high);
        columns[2].push(every);
        columns[3].push(span);
        columns[4].push(total);
        lost.push(Some(summed(cell.missing.clone(), false)?));
        groups.push(cell.group_id.to_ne_bytes());
        first.push(cell.rows[0]);
    }
    let [lo, hi, steps, span, total] = columns;
    let span = column(py, &span)?;
    let total = arrayed(py, &total, None, &gapless)?;
    let covered = span.sub(&total)?;
    let to_float = python!(py, "dascore.utils.time", "to_float")?;
    // seconds of durations, the floats as they are
    let as_float = |x: &Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> {
        let kwargs = [("dtype", "float64")].into_py_dict(py)?;
        let floats = if x.getattr("dtype")?.getattr("kind")?.eq("O")? {
            let each = x
                .try_iter()?
                .map(|v| to_float.call1((v?,)))
                .collect::<PyResult<Vec<_>>>()?;
            PyList::new(py, each)?.into_any()
        } else {
            to_float.call1((x,))?
        };
        np.getattr("asarray")?.call((floats,), Some(&kwargs))
    };
    let whole = as_float(&span)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("out", np.getattr("ones_like")?.call1((&whole,))?)?;
    kwargs.set_item("where", whole.rich_compare(0, CompareOp::Ne)?)?;
    let coverage = np
        .getattr("divide")?
        .call((as_float(&covered)?, &whole), Some(&kwargs))?;
    let mut out = vec![
        (names[0].clone(), column(py, &lo)?),
        (names[1].clone(), column(py, &hi)?),
        (
            names[2].clone(),
            arrayed(py, &steps, Some(&nat_units(&frame, &rep, &names[2])?), &[])?,
        ),
        ("span".into(), span),
        ("gap_total".into(), total),
        ("covered".into(), covered),
        ("coverage".into(), coverage),
        ("missing".into(), frame::floats(py, lost.into_iter())?),
        (
            "group_id".into(),
            frame::written(py, groups.into_iter(), "int64")?,
        ),
    ];
    out.extend(carried_at(py, &carried, &first, true)?);
    table(py, out)
}
