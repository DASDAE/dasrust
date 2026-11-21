//! The numeric coordinate as a Python object, and the ways to build one.

use std::collections::HashMap;
use std::sync::Arc;

use daso3_core::coords::blank::Blank;
use daso3_core::coords::build::{self, Range, Snap};
use daso3_core::coords::change;
use daso3_core::coords::error::Error;
use daso3_core::coords::exact_grid::ExactGrid;
use daso3_core::coords::float_grid::FloatGrid;
use daso3_core::coords::numeric::{CoordDType, NumericCoord};
use daso3_core::coords::run::Run;
use daso3_core::coords::window::Window;
use daso3_core::values::{Num, Store};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::convert::{
    column_out, dtype_in, dtype_out, frac_out, num_in, num_out, opt_num, step_in, step_out,
    store_array, store_borrow, store_copy, units_in, window_view,
};
use crate::errors::engine;

/// A numeric coordinate held by the engine.
#[pyclass(frozen, module = "daso3._engine")]
pub struct Coord {
    pub inner: Arc<NumericCoord>,
    values: PyOnceLock<Py<PyAny>>,
}

impl Coord {
    pub fn new(inner: Arc<NumericCoord>) -> Coord {
        Coord {
            inner,
            values: PyOnceLock::new(),
        }
    }
}

/// The engine object for a result: the same Python object where the
/// result is the coordinate itself.
pub fn result(
    py: Python<'_>,
    this: &Bound<'_, Coord>,
    out: Arc<NumericCoord>,
) -> PyResult<Py<Coord>> {
    if Arc::ptr_eq(&out, &this.get().inner) {
        return Ok(this.clone().unbind());
    }
    Py::new(py, Coord::new(out))
}

fn opt_dtype(dtype: Option<&Bound<'_, PyAny>>) -> PyResult<Option<CoordDType>> {
    dtype.filter(|d| !d.is_none()).map(dtype_in).transpose()
}

fn shape_in(shape: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let items: Vec<Bound<'_, PyAny>> = shape.try_iter()?.collect::<PyResult<_>>()?;
    let mut out = vec![];
    for item in &items {
        let bad = item.is_instance_of::<pyo3::types::PyBool>() || item.extract::<i128>().is_err();
        let value = if bad { -1 } else { item.extract::<i128>()? };
        if value < 0 {
            let tuple = PyTuple::new(shape.py(), &items)?;
            let msg = format!(
                "A shape holds non-negative integers, not {}.",
                tuple.repr()?
            );
            return Err(crate::errors::to_py(shape.py(), Error::coord(msg), None));
        }
        out.push(value as usize);
    }
    Ok(out)
}

/// Runs from their tagged tuples: `("grid", *astuple(Grid))`,
/// `("labels", id, count, offset, stride)`, `("blank", shape, start, stop)`,
/// or `("array", values)` for labels to store.
fn runs_in(runs: &Bound<'_, PyAny>, sources: &Bound<'_, PyDict>) -> PyResult<Vec<Run>> {
    let mut stores: HashMap<String, Arc<Store>> = HashMap::new();
    let mut out = vec![];
    for item in runs.try_iter()? {
        let item = item?;
        let tag: String = item.get_item(0)?.extract()?;
        let field = |i: usize| item.get_item(i);
        let int = |i: usize| -> PyResult<i64> { field(i)?.extract() };
        let fail = |e: Error| crate::errors::to_py(item.py(), e, None);
        out.push(match tag.as_str() {
            "grid" => {
                let (den, count, k0) = (int(3)?, int(4)?, int(5)?);
                if den > 0 {
                    let origin: i128 = field(1)?.call_method0("__int__")?.extract()?;
                    let num: i128 = field(2)?.call_method0("__int__")?.extract()?;
                    let phase: i128 = field(6)?.extract()?;
                    Run::Exact(
                        ExactGrid::new(origin, num, den as i128, count, k0 as i128, phase)
                            .map_err(fail)?,
                    )
                } else {
                    let parent: Option<i64> = field(7)?.extract()?;
                    let (origin, step) = (num_in(&field(1)?)?, num_in(&field(2)?)?);
                    Run::Float(
                        FloatGrid::new(origin, step, count, k0, parent, int(8)?).map_err(fail)?,
                    )
                }
            }
            "labels" => {
                let id: String = field(1)?.extract()?;
                let store = match stores.get(&id) {
                    Some(s) => s.clone(),
                    None => {
                        let Some(array) = sources.get_item(&id)? else {
                            let msg = format!(
                                "A run names labels no source holds: {}.",
                                field(1)?.repr()?
                            );
                            return Err(fail(Error::coord(msg)));
                        };
                        let store = store_borrow(&array, &id)?;
                        stores.insert(id, store.clone());
                        store
                    }
                };
                let window = Window {
                    store,
                    count: int(2)?,
                    offset: int(3)?,
                    stride: int(4)?,
                };
                window.check().map_err(fail)?;
                Run::Labels(window)
            }
            "blank" => Run::Blank(Blank::new(
                shape_in(&field(1)?)?,
                opt_num(Some(&field(2)?))?,
                opt_num(Some(&field(3)?))?,
            )),
            "array" => Run::Labels(Window::whole(store_copy(&field(1)?)?)),
            other => return Err(PyTypeError::new_err(format!("no run is a {other}"))),
        });
    }
    Ok(out)
}

/// A run as its tagged tuple (see `runs_in`).
fn run_out<'py>(py: Python<'py>, run: &Run) -> PyResult<Bound<'py, PyTuple>> {
    let none = py.None().into_bound(py);
    let n = |x: Num| num_out(py, x).map(|o| o.into_bound(py));
    let int = |x: i128| x.into_pyobject(py).map(|o| o.into_any());
    match run {
        Run::Exact(g) => {
            let parts = [
                int(g.origin)?,
                int(g.num)?,
                int(g.den)?,
                int(g.count as i128)?,
                int(0)?,
                int(g.phase)?,
                none,
                int(1)?,
            ];
            tagged(py, "grid", parts)
        }
        Run::Float(g) => {
            let parent = match g.parent {
                Some(p) => int(p as i128)?,
                None => none,
            };
            let parts = [
                n(g.origin)?,
                n(g.step)?,
                int(0)?,
                int(g.count as i128)?,
                int(g.k0 as i128)?,
                int(0)?,
                parent,
                int(g.stride as i128)?,
            ];
            tagged(py, "grid", parts)
        }
        Run::Labels(w) => {
            let id = w.store.id().to_string().into_pyobject(py)?.into_any();
            tagged(
                py,
                "labels",
                [
                    id,
                    int(w.count as i128)?,
                    int(w.offset as i128)?,
                    int(w.stride as i128)?,
                ],
            )
        }
        Run::Blank(b) => {
            let shape = PyTuple::new(py, &b.shape)?.into_any();
            let end = |x: Option<Num>| match x {
                Some(v) => n(v),
                None => Ok(py.None().into_bound(py)),
            };
            tagged(py, "blank", [shape, end(b.start)?, end(b.stop)?])
        }
    }
}

fn tagged<'py, const N: usize>(
    py: Python<'py>,
    tag: &str,
    parts: [Bound<'py, PyAny>; N],
) -> PyResult<Bound<'py, PyTuple>> {
    let mut items = vec![tag.into_pyobject(py)?.into_any()];
    items.extend(parts);
    PyTuple::new(py, items)
}

#[pymethods]
impl Coord {
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.shape)
    }

    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        dtype_out(py, &self.inner.dtype)
    }

    #[getter]
    fn unit_str(&self) -> Option<String> {
        self.inner.units.as_deref().map(str::to_string)
    }

    #[getter]
    fn step(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        if let Some(stated) = self.inner.fraction_step {
            return step_out(py, stated).map(Some);
        }
        self.inner.step.map(|s| num_out(py, s)).transpose()
    }

    #[getter]
    fn step_exact(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner.step_exact().map(|f| frac_out(py, f)).transpose()
    }

    #[getter]
    fn evenly_sampled(&self) -> bool {
        self.inner.evenly_sampled()
    }

    #[getter]
    fn sorted(slf: &Bound<'_, Self>) -> PyResult<bool> {
        engine(slf.py(), Some(slf.as_any()), || slf.get().inner.sorted())
    }

    #[getter]
    fn reverse_sorted(slf: &Bound<'_, Self>) -> PyResult<bool> {
        engine(slf.py(), Some(slf.as_any()), || {
            slf.get().inner.reverse_sorted()
        })
    }

    #[getter]
    fn direction(slf: &Bound<'_, Self>) -> PyResult<i8> {
        engine(slf.py(), Some(slf.as_any()), || slf.get().inner.direction())
    }

    /// As dascore computes it: a Python bool for a 0-d shape, else the
    /// numpy bool `np.prod(shape) == 0` gives.
    #[getter]
    fn degenerate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let out = self.inner.degenerate();
        if self.inner.shape.is_empty() {
            return Ok(out.into_pyobject(py)?.to_owned().into_any().unbind());
        }
        num_out(py, Num::Bool(out))
    }

    #[getter]
    fn runs_count(&self) -> usize {
        self.inner.runs_count()
    }

    #[getter]
    fn partial(&self) -> bool {
        self.inner.is_blank()
    }

    #[getter]
    fn data_id(slf: &Bound<'_, Self>) -> PyResult<String> {
        engine(slf.py(), Some(slf.as_any()), || slf.get().inner.data_id())
    }

    fn __len__(slf: &Bound<'_, Self>) -> PyResult<usize> {
        engine(slf.py(), Some(slf.as_any()), || slf.get().inner.len())
    }

    fn min(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let value = engine(slf.py(), Some(slf.as_any()), || slf.get().inner.min())?;
        num_out(slf.py(), value)
    }

    fn max(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let value = engine(slf.py(), Some(slf.as_any()), || slf.get().inner.max())?;
        num_out(slf.py(), value)
    }

    /// The labels as a read-only array, cached; a single stored run is a
    /// view of its store.
    #[getter]
    fn values(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let this = slf.get();
        let out = this.values.get_or_try_init(py, || {
            let coord = &this.inner;
            if let Some(w) = coord.lone_window() {
                let own = CoordDType {
                    dtype: w.store.dtype.clone(),
                    big_endian: w.store.big_endian,
                };
                if own == coord.dtype {
                    let array = store_array(py, &w.store)?;
                    let view = if w.store.ndim() == 0 {
                        array
                    } else {
                        window_view(py, &array, w.offset, w.count, w.stride)?
                    };
                    return Ok::<_, PyErr>(view.unbind());
                }
            }
            let labels = engine(py, Some(slf.as_any()), || coord.labels().cloned())?;
            // a blank's nulls are numpy's own scalars; only floats take the order
            let mut dtype = coord.dtype.clone();
            dtype.big_endian &= !coord.is_blank() || dtype.dtype.is_float();
            Ok(column_out(py, &labels, &dtype, &coord.shape)?.unbind())
        })?;
        Ok(out.clone_ref(py))
    }

    /// The runs as tagged tuples.
    fn runs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let items = self
            .inner
            .runs()
            .iter()
            .map(|r| run_out(py, r))
            .collect::<PyResult<Vec<_>>>()?;
        PyList::new(py, items)
    }

    /// The arrays the stored runs read, by id.
    fn sources<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for run in self.inner.runs() {
            if let Run::Labels(w) = run {
                out.set_item(w.store.id().to_string(), store_array(py, &w.store)?)?;
            }
        }
        Ok(out)
    }

    fn segments(slf: &Bound<'_, Self>) -> PyResult<Vec<Coord>> {
        let parts = engine(slf.py(), Some(slf.as_any()), || slf.get().inner.segments())?;
        Ok(parts.into_iter().map(|c| Coord::new(Arc::new(c))).collect())
    }

    /// A coordinate of these runs with this one's metadata (`_with_runs`).
    #[pyo3(signature = (runs, sources, dtype=None))]
    fn with_runs(
        slf: &Bound<'_, Self>,
        runs: &Bound<'_, PyAny>,
        sources: &Bound<'_, PyDict>,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Coord> {
        let runs = runs_in(runs, sources)?;
        let dtype = opt_dtype(dtype)?;
        let out = engine(slf.py(), Some(slf.as_any()), || {
            slf.get().inner.with_runs(runs, dtype)
        })?;
        Ok(Coord::new(Arc::new(out)))
    }

    fn change_length(slf: &Bound<'_, Self>, length: i128) -> PyResult<Py<Coord>> {
        let out = engine(slf.py(), Some(slf.as_any()), || {
            change::change_length(&slf.get().inner, length)
        })?;
        result(slf.py(), slf, out)
    }
}

fn wrap(coord: NumericCoord) -> Coord {
    Coord::new(Arc::new(coord))
}

/// `get_coord(start=, stop=, step=)` with no data or shape.
#[pyfunction]
#[pyo3(signature = (start, stop, step, units=None))]
pub fn coord_from_range(
    py: Python<'_>,
    start: &Bound<'_, PyAny>,
    stop: &Bound<'_, PyAny>,
    step: &Bound<'_, PyAny>,
    units: Option<String>,
) -> PyResult<Coord> {
    let range = Range::new(
        opt_num(Some(start))?,
        opt_num(Some(stop))?,
        step_in(Some(step))?,
        None,
    );
    let out = engine(py, None, || {
        build::range_coord(&range, units_in(units), None)
    })?;
    Ok(wrap(out))
}

/// `get_coord(shape=...)` with no data: a range or a blank.
#[pyfunction]
#[pyo3(signature = (shape, start=None, stop=None, step=None, units=None, dtype=None))]
pub fn coord_from_shape(
    py: Python<'_>,
    shape: &Bound<'_, PyAny>,
    start: Option<&Bound<'_, PyAny>>,
    stop: Option<&Bound<'_, PyAny>>,
    step: Option<&Bound<'_, PyAny>>,
    units: Option<String>,
    dtype: Option<&Bound<'_, PyAny>>,
) -> PyResult<Coord> {
    let shape = shape_in(shape)?;
    let range = Range::new(opt_num(start)?, opt_num(stop)?, step_in(step)?, None);
    let dtype = opt_dtype(dtype)?;
    let out = engine(py, None, || {
        build::from_shape(shape, range, units_in(units), dtype)
    })?;
    Ok(wrap(out))
}

/// `get_coord(data=array)` once the Python side has dispatched: a numeric
/// array of at least one dimension (or 0-d under the default snap).
#[pyfunction]
#[pyo3(signature = (data, step, snap, limit, units=None, dtype=None))]
pub fn coord_from_data(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    step: Option<&Bound<'_, PyAny>>,
    snap: bool,
    limit: usize,
    units: Option<String>,
    dtype: Option<&Bound<'_, PyAny>>,
) -> PyResult<Coord> {
    let store = store_copy(data)?;
    let step = step_in(step)?;
    let dtype = opt_dtype(dtype)?;
    let snap = if snap { Snap::Released } else { Snap::Exact };
    let out = engine(py, None, || {
        build::from_data(store, step, snap, units_in(units), dtype, limit)
    })?;
    Ok(Coord::new(out))
}

/// `get_coord(runs=..., sources=...)`.
#[pyfunction]
#[pyo3(signature = (runs, sources, dtype=None, units=None, step=None))]
pub fn coord_from_runs(
    py: Python<'_>,
    runs: &Bound<'_, PyAny>,
    sources: &Bound<'_, PyDict>,
    dtype: Option<&Bound<'_, PyAny>>,
    units: Option<String>,
    step: Option<&Bound<'_, PyAny>>,
) -> PyResult<Coord> {
    let runs = runs_in(runs, sources)?;
    let dtype = opt_dtype(dtype)?;
    let step = step_in(step)?;
    let out = engine(py, None, || {
        build::from_runs(runs, dtype, units_in(units), step)
    })?;
    Ok(wrap(out))
}

/// `NumericCoord.from_labels`: one stored run of these labels.
#[pyfunction]
#[pyo3(signature = (data, units=None))]
pub fn coord_from_labels(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    units: Option<String>,
) -> PyResult<Coord> {
    let store = store_copy(data)?;
    let out = engine(py, None, || {
        NumericCoord::from_labels(store, units_in(units))
    })?;
    Ok(wrap(out))
}

/// A blank coordinate (`_blank_coord`).
#[pyfunction]
#[pyo3(signature = (shape, start=None, stop=None, step=None, units=None, dtype=None))]
pub fn coord_blank(
    py: Python<'_>,
    shape: &Bound<'_, PyAny>,
    start: Option<&Bound<'_, PyAny>>,
    stop: Option<&Bound<'_, PyAny>>,
    step: Option<&Bound<'_, PyAny>>,
    units: Option<String>,
    dtype: Option<&Bound<'_, PyAny>>,
) -> PyResult<Coord> {
    let shape = shape_in(shape)?;
    let (start, stop, step) = (opt_num(start)?, opt_num(stop)?, step_in(step)?);
    let dtype = opt_dtype(dtype)?;
    let out = engine(py, None, || {
        NumericCoord::blank(shape, start, stop, step, units_in(units), dtype)
    })?;
    Ok(wrap(out))
}

/// `NumericCoord(runs=..., sources=...)`: the runs exactly as given.
#[pyfunction]
#[pyo3(signature = (runs, sources, dtype=None, units=None, step=None))]
pub fn coord_new(
    py: Python<'_>,
    runs: &Bound<'_, PyAny>,
    sources: &Bound<'_, PyDict>,
    dtype: Option<&Bound<'_, PyAny>>,
    units: Option<String>,
    step: Option<&Bound<'_, PyAny>>,
) -> PyResult<Coord> {
    let runs = runs_in(runs, sources)?;
    let dtype = opt_dtype(dtype)?;
    let step = step_in(step)?;
    let out = engine(py, None, || {
        NumericCoord::new(runs, dtype, units_in(units), step.and_then(|s| s.num()))?.stating(step)
    })?;
    Ok(wrap(out))
}
