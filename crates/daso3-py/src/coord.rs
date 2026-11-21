//! The numeric coordinate as a Python object, and the ways to build one.

use std::collections::HashMap;
use std::sync::Arc;

use daso3_core::coords::blank::Blank;
use daso3_core::coords::error::Error;
use daso3_core::coords::exact_grid::ExactGrid;
use daso3_core::coords::float_grid::FloatGrid;
use daso3_core::coords::index::{self, Slice};
use daso3_core::coords::numeric::{CoordDType, NumericCoord};
use daso3_core::coords::request::{self, Made, Reduce, Sorted};
use daso3_core::coords::run::Run;
use daso3_core::coords::select::{self, Bound as Bound_, Chosen, Indexer};
use daso3_core::coords::window::Window;
use daso3_core::coords::{change, query, seams, units};
use daso3_core::values::{Column, DType, Num, Store};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyInt, PyList, PySlice, PyTuple};

use crate::convert::{
    column_out, dtype_in, dtype_out, frac_out, num_in, num_out, opt_num, step_in, step_out,
    store_array, store_borrow, store_copy, units_in, window_view,
};
use crate::errors::engine;
use crate::request::{made_in, made_out, request_in, summary_in};
use crate::twin::Twin;

/// What `align` gives: each coordinate (None where numpy indexes the
/// labels) and the indexer of each.
type Aligned<'py> = (
    Option<Py<PyAny>>,
    Option<Py<PyAny>>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);

/// A numeric coordinate held by the engine.
#[pyclass(frozen, weakref, module = "daso3._engine")]
pub struct Coord {
    pub inner: Arc<NumericCoord>,
    values: PyOnceLock<Py<PyAny>>,
    twin: Twin,
}

impl Coord {
    pub fn new(inner: Arc<NumericCoord>) -> Coord {
        Coord {
            inner,
            values: PyOnceLock::new(),
            twin: Twin::default(),
        }
    }

    /// An engine call on this coordinate (see `engine`).
    fn call<T: Send>(
        slf: &Bound<'_, Self>,
        f: impl FnOnce(&Arc<NumericCoord>) -> daso3_core::coords::error::Result<T> + Send,
    ) -> PyResult<T> {
        let coord = &slf.get().inner;
        engine(slf.py(), Some(slf.as_any()), coord.size(), || f(coord))
    }

    /// Where an overlap sits, as `order` gives it: a span is the slice of
    /// it, its ends int64 as the positions' would be.
    fn overlapped<'py>(
        slf: &Bound<'py, Self>,
        overlap: query::Overlap,
        limit: usize,
    ) -> PyResult<(Option<Py<PyAny>>, Bound<'py, PyAny>)> {
        let (start, stop) = match overlap {
            query::Overlap::Positions(inds) => return Coord::ordered(slf, None, inds, limit),
            query::Overlap::Span(start, stop) => (start, stop),
        };
        let py = slf.py();
        let whole = start == 0 && stop == Coord::__len__(slf)? as i64;
        let indexer = if whole {
            slice_out(py, Slice::ALL)?
        } else {
            let end = |x: i64| num_out(py, Num::i64(x));
            py.get_type::<PySlice>().call1((end(start)?, end(stop)?))?
        };
        Ok((Coord::getitem(slf, &indexer, limit)?, indexer))
    }

    /// `self[inds]` and `_maybe_array_to_slice(inds)`, as `order` gives
    /// them: the positions as `taken`, or int64 where that is None. The
    /// coordinate is None where numpy indexes the labels.
    fn ordered<'py>(
        slf: &Bound<'py, Self>,
        taken: Option<Bound<'py, PyAny>>,
        inds: Vec<i64>,
        limit: usize,
    ) -> PyResult<(Option<Py<PyAny>>, Bound<'py, PyAny>)> {
        let py = slf.py();
        let taken = match taken {
            Some(t) => t,
            None => {
                let column = Column::i64s(inds.clone());
                column_out(py, &column, &CoordDType::native(DType::I64), &[inds.len()])?
            }
        };
        let out = Coord::getitem(slf, &taken, limit)?;
        let n = Coord::__len__(slf)? as i64;
        // `_maybe_array_to_slice`, in the positions' own type
        let indexer = match select::maybe_slice(inds, n) {
            Indexer::Slice(s) if s == Slice::ALL => slice_out(py, s)?,
            Indexer::Slice(_) => {
                let (first, last) = (taken.get_item(0)?, taken.get_item(-1)?);
                py.get_type::<PySlice>()
                    .call1((first, last.call_method1("__add__", (1,))?))?
            }
            _ => taken,
        };
        Ok((out, indexer))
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

pub fn shape_in(shape: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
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
pub fn runs_in(runs: &Bound<'_, PyAny>, sources: &Bound<'_, PyDict>) -> PyResult<Vec<Run>> {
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
pub fn run_out<'py>(py: Python<'py>, run: &Run) -> PyResult<Bound<'py, PyTuple>> {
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
    /// The dascore coordinate holding these labels, built once by `build`.
    fn twin(slf: &Bound<'_, Self>, build: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        slf.get().twin.get(slf.as_any(), build)
    }

    /// The dascore twin, if one has been built.
    fn built_twin(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.twin.built(py)
    }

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
        Coord::call(slf, |c| c.sorted())
    }

    #[getter]
    fn reverse_sorted(slf: &Bound<'_, Self>) -> PyResult<bool> {
        Coord::call(slf, |c| c.reverse_sorted())
    }

    #[getter]
    fn direction(slf: &Bound<'_, Self>) -> PyResult<i8> {
        Coord::call(slf, |c| c.direction())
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
        Coord::call(slf, |c| c.data_id())
    }

    fn __len__(slf: &Bound<'_, Self>) -> PyResult<usize> {
        Coord::call(slf, |c| c.len())
    }

    fn min(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let value = Coord::call(slf, |c| c.min())?;
        num_out(slf.py(), value)
    }

    fn max(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let value = Coord::call(slf, |c| c.max())?;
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
            let labels = engine(py, Some(slf.as_any()), slf.get().inner.size(), || {
                coord.labels().cloned()
            })?;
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

    /// Each run as a coordinate; a coordinate of one run is its own segment.
    fn segments(slf: &Bound<'_, Self>) -> PyResult<Vec<Coord>> {
        let coord = &slf.get().inner;
        if coord.runs_count() == 1 {
            return Ok(vec![Coord::new(coord.clone())]);
        }
        let parts = engine(slf.py(), Some(slf.as_any()), slf.get().inner.size(), || {
            coord.segments()
        })?;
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
        let out = Coord::call(slf, |c| c.with_runs(runs, dtype))?;
        Ok(Coord::new(Arc::new(out)))
    }

    fn change_length(slf: &Bound<'_, Self>, length: i128) -> PyResult<Py<Coord>> {
        let out = Coord::call(slf, |c| change::change_length(c, length))?;
        result(slf.py(), slf, out)
    }

    /// `coord[item]`: a label or a coordinate; None where numpy indexes the
    /// labels (N-d and tuple items), which the edge does. `limit` is
    /// `max_index_runs`.
    fn getitem(
        slf: &Bound<'_, Self>,
        item: &Bound<'_, PyAny>,
        limit: usize,
    ) -> PyResult<Option<Py<PyAny>>> {
        let py = slf.py();
        let coord = &slf.get().inner;
        let np = crate::convert::numpy(py)?;
        let wrapped = |out: Arc<NumericCoord>| -> PyResult<Option<Py<PyAny>>> {
            Ok(Some(result(py, slf, out)?.into_any()))
        };
        if coord.is_blank() {
            let probe = np
                .getattr("broadcast_to")?
                .call1((false, PyTuple::new(py, &coord.shape)?))?;
            let shape: Vec<usize> = probe.get_item(item)?.getattr("shape")?.extract()?;
            let whole = item.is_instance_of::<PySlice>() && {
                let step = item.getattr("step")?;
                step.is_none() || step.extract::<i64>().is_ok_and(|s| s == 1)
            };
            return wrapped(Coord::call(slf, |c| index::blank_index(c, shape, whole))?);
        }
        let one_d = coord.ndim() == 1;
        let integer =
            item.is_instance_of::<PyInt>() || item.is_instance(&np.getattr("integer")?)?;
        if one_d && integer {
            let at: i128 = item.call_method0("__index__")?.extract()?;
            let label = Coord::call(slf, |c| index::label_at(c, at))?;
            return num_out(py, label).map(Some);
        }
        if one_d && item.is_instance_of::<PySlice>() {
            let s = Slice {
                start: index_in(&item.getattr("start")?)?,
                stop: index_in(&item.getattr("stop")?)?,
                step: index_in(&item.getattr("step")?)?,
            };
            return wrapped(Coord::call(slf, |c| index::sliced(c, s))?);
        }
        if one_d {
            let mut indices = np.getattr("asarray")?.call1((item,))?;
            let kind: String = indices.getattr("dtype")?.getattr("kind")?.extract()?;
            let shape: Vec<usize> = indices.getattr("shape")?.extract()?;
            if kind == "b" && shape == coord.shape {
                indices = np.getattr("flatnonzero")?.call1((indices,))?;
            }
            let kind: String = indices.getattr("dtype")?.getattr("kind")?.extract()?;
            let shape: Vec<usize> = indices.getattr("shape")?.extract()?;
            if shape.len() == 1 && shape[0] > 0 && (kind == "i" || kind == "u") {
                let positions = positions_in(&indices)?;
                if let Some(out) = Coord::call(slf, |c| index::take(c, &positions, limit))? {
                    return wrapped(out);
                }
            }
        }
        Ok(None)
    }

    /// `select` of what the edge made of its argument (`_edge.selection`):
    /// an array, a slice of samples, or a pair of bounds. The coordinate is
    /// None where numpy indexes the labels (see `getitem`).
    fn select<'py>(
        slf: &Bound<'py, Self>,
        query: &Bound<'py, PyAny>,
        relative: bool,
        samples: bool,
        limit: usize,
    ) -> PyResult<(Option<Py<PyAny>>, Bound<'py, PyAny>)> {
        let py = slf.py();
        let coord = &slf.get().inner;
        let np = crate::convert::numpy(py)?;
        let is_array = query.is_instance(&np.getattr("ndarray")?)?;
        if coord.is_blank() && (relative || !samples) && is_array {
            return Err(crate::errors::to_py(
                py,
                Error::coord(select::BLANK_QUERY),
                None,
            ));
        }
        if query.is_instance_of::<PySlice>() {
            return Ok((Coord::getitem(slf, query, limit)?, query.clone()));
        }
        let chosen = if is_array {
            let kind: String = query.getattr("dtype")?.getattr("kind")?.extract()?;
            if samples {
                // numpy counts timedeltas as integers, and isin compares them so
                if kind != "i" && kind != "u" && kind != "m" {
                    let msg =
                        "Using an array input for select with samples requires integer dtype.";
                    return Err(crate::errors::to_py(py, Error::coord(msg), None));
                }
                let positions = positions_in(query)?;
                Coord::call(slf, |c| select::select_samples(c, &positions))?
            } else if kind == "b" {
                (Chosen::Index, Indexer::Mask(vec![]))
            } else {
                let values = column_in(query)?;
                Coord::call(slf, |c| {
                    let values = if relative {
                        select::relative_values(c, &values)?
                    } else {
                        values
                    };
                    select::select_values(c, &values)
                })?
            }
        } else {
            let bounds = (
                bound_of(&query.get_item(0)?)?,
                bound_of(&query.get_item(1)?)?,
            );
            Coord::call(slf, |c| select::select_range(c, bounds, relative, None))?
        };
        // a bool array selects as it is given; only it leaves the mask empty
        let as_given = is_array
            && !samples
            && query
                .getattr("dtype")?
                .getattr("kind")?
                .extract::<String>()?
                == "b";
        let indexer = if as_given {
            query.clone()
        } else {
            indexer_out(py, &chosen.1, &coord.shape)?
        };
        let out = match chosen.0 {
            Chosen::Same => Some(slf.clone().unbind().into_any()),
            Chosen::Empty => Some(Py::new(py, Coord::empty(slf, None)?)?.into_any()),
            Chosen::Index => Coord::getitem(slf, &indexer, limit)?,
        };
        Ok((out, indexer))
    }

    /// `order` by an array the edge made labels of (`_edge.order_values`),
    /// or by samples. The coordinate is None where numpy indexes the labels.
    fn order<'py>(
        slf: &Bound<'py, Self>,
        array: &Bound<'py, PyAny>,
        relative: bool,
        samples: bool,
        limit: usize,
    ) -> PyResult<(Option<Py<PyAny>>, Bound<'py, PyAny>)> {
        let py = slf.py();
        let coord = &slf.get().inner;
        if coord.is_blank() && (relative || !samples) {
            return Err(crate::errors::to_py(
                py,
                Error::coord(select::BLANK_QUERY),
                None,
            ));
        }
        let np = crate::convert::numpy(py)?;
        let (taken, inds) = if samples {
            let kind: String = array.getattr("dtype")?.getattr("kind")?.extract()?;
            // numpy counts timedeltas as integers, but refuses them as indices
            if kind != "i" && kind != "u" && kind != "m" {
                let msg = "Using an array input for select with samples requires integer dtype.";
                return Err(crate::errors::to_py(py, Error::coord(msg), None));
            }
            let given: Vec<Num> = column_in(array)?.nums().collect();
            if kind == "m" {
                // the comparisons numpy warns about, as dascore makes them
                let n = Coord::__len__(slf)? as i64;
                array.call_method1("__ge__", (-n,))?;
                array.call_method1("__lt__", (n,))?;
            }
            Coord::call(slf, |c| select::order_samples(c, &given))?;
            if kind == "m" {
                let msg = "arrays used as indices must be of integer (or boolean) type";
                return Err(pyo3::exceptions::PyIndexError::new_err(msg));
            }
            (array.clone(), positions_in(array)?)
        } else {
            let values = column_in(array)?;
            let values = if relative {
                Coord::call(slf, |c| select::relative_values(c, &values))?
            } else {
                values
            };
            let argsort: Option<Vec<i64>> = if Coord::call(slf, |c| c.direction())? == 0 {
                let labels = Coord::values(slf)?.into_bound(py);
                let argsort = np.getattr("argsort")?.call1((&labels,))?;
                if coord.ndim() != 1 {
                    // numpy's sort and search of N-d labels refuse as they do in dascore
                    let held = np.getattr("isin")?.call1((array, &labels))?;
                    let missing = array.get_item(held.call_method0("__invert__")?)?;
                    if missing.len()? > 0 {
                        let values = column_in(&missing)?;
                        let refusal = select::order_values(coord, &values, None).err();
                        if let Some(e) = refusal {
                            return Err(crate::errors::to_py(py, e, Some(slf.as_any())));
                        }
                    }
                    let sorted = labels.get_item(&argsort)?;
                    np.getattr("searchsorted")?.call1((sorted, array))?;
                }
                Some(positions_in(&argsort)?)
            } else {
                None
            };
            let inds = Coord::call(slf, |c| {
                select::order_values(c, &values, argsort.as_deref())
            })?;
            return Coord::ordered(slf, None, inds, limit);
        };
        Coord::ordered(slf, Some(taken), inds, limit)
    }

    /// `new(**kwargs)` of what the edge made of them (`_edge.request`).
    #[pyo3(name = "new")]
    fn renew<'py>(slf: &Bound<'py, Self>, kwargs: &Bound<'py, PyDict>) -> PyResult<Py<PyAny>> {
        let kw = request_in(kwargs)?;
        let samples = slf.get().inner.size() + samples_of(&kw);
        let coord = &slf.get().inner;
        let made = engine(slf.py(), Some(slf.as_any()), samples, || {
            request::new(coord, &kw)
        })?;
        made_out(slf.py(), Some(slf), made)
    }

    /// `update(**kwargs)`: `all` the arguments and those `changed`, as the
    /// edge made them; true where the units given remain to be converted.
    fn update<'py>(
        slf: &Bound<'py, Self>,
        all: &Bound<'py, PyDict>,
        changed: &Bound<'py, PyDict>,
    ) -> PyResult<(Py<PyAny>, bool)> {
        let (all, changed) = (request_in(all)?, request_in(changed)?);
        let convert = !slf.get().inner.is_blank() && matches!(changed.units, Some(Some(_)));
        let samples = slf.get().inner.size() + samples_of(&all);
        let coord = &slf.get().inner;
        let made = engine(slf.py(), Some(slf.as_any()), samples, || {
            request::update(coord, &all, &changed)
        })?;
        Ok((made_out(slf.py(), Some(slf), made)?, convert))
    }

    /// `update_limits(min, max, step, **kwargs)`, its bounds in `limits`.
    fn update_limits<'py>(
        slf: &Bound<'py, Self>,
        limits: &Bound<'py, PyDict>,
        kwargs: &Bound<'py, PyDict>,
    ) -> PyResult<Py<PyAny>> {
        let (limits, kw) = (request_in(limits)?, request_in(kwargs)?);
        let made = Coord::call(slf, |c| request::update_limits(c, &limits, &kw))?;
        made_out(slf.py(), Some(slf), made)
    }

    /// `sort(reverse)`; unordered labels come with numpy's argsort and the
    /// labels in its order (`_edge.sorting`).
    fn sort<'py>(
        slf: &Bound<'py, Self>,
        reverse: bool,
        argsort: &Bound<'py, PyAny>,
        sorted: &Bound<'py, PyAny>,
        limit: usize,
    ) -> PyResult<(Py<Coord>, Bound<'py, PyAny>)> {
        let py = slf.py();
        let sorted = opt_array(sorted)?;
        let (out, how) = Coord::call(slf, |c| request::sort(c, reverse, sorted, limit))?;
        let indexer = match how {
            Sorted::Same => slice_out(py, Slice::ALL)?,
            Sorted::Reversed => slice_out(
                py,
                Slice {
                    step: Some(-1),
                    ..Slice::ALL
                },
            )?,
            Sorted::Argsort => argsort.clone(),
        };
        Ok((result(py, slf, out)?, indexer))
    }

    /// `align_to(other)`, unordered labels with numpy's argsort of each.
    fn align<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, Coord>,
        argsort: &Bound<'py, PyAny>,
        other_argsort: &Bound<'py, PyAny>,
        limit: usize,
    ) -> PyResult<Aligned<'py>> {
        let py = slf.py();
        let sorts = (opt_positions(argsort)?, opt_positions(other_argsort)?);
        let (a, b) = (&slf.get().inner, &other.get().inner);
        let aligned = engine(py, Some(slf.as_any()), a.size() + b.size(), || {
            query::align(a, b, sorts.0.as_deref(), sorts.1.as_deref())
        })?;
        let Some((first, second)) = aligned else {
            let all = slice_out(py, Slice::ALL)?;
            let (one, two) = (slf.clone().unbind(), other.clone().unbind());
            return Ok((Some(one.into_any()), Some(two.into_any()), all.clone(), all));
        };
        let (one, at) = Coord::overlapped(slf, first, limit)?;
        let (two, other_at) = Coord::overlapped(other, second, limit)?;
        Ok((one, two, at, other_at))
    }

    /// `reduce_coord(dim_reduce)`: `values` the labels the edge aggregated,
    /// None for "empty" and "squeeze".
    fn reduce<'py>(
        slf: &Bound<'py, Self>,
        dim_reduce: &Bound<'py, PyAny>,
        values: &Bound<'py, PyAny>,
        limit: usize,
    ) -> PyResult<Option<Py<PyAny>>> {
        let how = match opt_array(values)? {
            Some(store) => Reduce::Values(store),
            None if dim_reduce.extract::<String>().is_ok_and(|x| x == "empty") => Reduce::Empty,
            None => Reduce::Squeeze,
        };
        let made = Coord::call(slf, |c| request::reduce(c, how, limit))?;
        made.map(|m| made_out(slf.py(), Some(slf), m)).transpose()
    }

    /// Every label moved by `delta` (`_shifted`).
    fn shifted(slf: &Bound<'_, Self>, delta: &Bound<'_, PyAny>) -> PyResult<Py<Coord>> {
        let delta = num_in(delta)?;
        let out = Coord::call(slf, |c| change::shifted(c, delta))?;
        result(slf.py(), slf, out)
    }

    /// `snap(step, max_shift, warn)`; `limit` is `max_index_runs`.
    fn snap(
        slf: &Bound<'_, Self>,
        step: Option<&Bound<'_, PyAny>>,
        max_shift: Option<&Bound<'_, PyAny>>,
        warn: bool,
        limit: usize,
    ) -> PyResult<Py<Coord>> {
        let (step, max_shift) = (opt_num(step)?, opt_num(max_shift)?);
        let out = Coord::call(slf, |c| change::snap(c, step, max_shift, warn, limit))?;
        result(slf.py(), slf, out)
    }

    /// The coordinate with other units set, not converted.
    #[pyo3(signature = (units=None))]
    fn with_units(slf: &Bound<'_, Self>, units: Option<String>) -> PyResult<Coord> {
        let out = Coord::call(slf, |c| change::with_units(c, units_in(units)))?;
        Ok(Coord::new(out))
    }

    /// What each run needs converted: `("blank", start, stop)`,
    /// `("labels", array)` or `("grid", first label, step)`.
    fn unit_plan<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        let py = slf.py();
        let coord = &slf.get().inner;
        let pieces = engine(py, Some(slf.as_any()), slf.get().inner.size(), || {
            units::plan(coord)
        })?;
        let none = || py.None().into_bound(py);
        let opt = |x: Option<Num>| -> PyResult<Bound<'py, PyAny>> {
            Ok(x.map(|v| num_out(py, v))
                .transpose()?
                .map_or_else(none, |o| o.into_bound(py)))
        };
        let mut out = vec![];
        for piece in pieces {
            out.push(match piece {
                units::Piece::Blank(a, b) => PyTuple::new(
                    py,
                    ["blank".into_pyobject(py)?.into_any(), opt(a)?, opt(b)?],
                )?,
                units::Piece::Labels(values) => {
                    let n = values.len();
                    PyTuple::new(
                        py,
                        [
                            "labels".into_pyobject(py)?.into_any(),
                            column_out(py, &values, &coord.dtype, &[n])?,
                        ],
                    )?
                }
                units::Piece::Grid(start, step, _) => {
                    let parts = [
                        "grid".into_pyobject(py)?.into_any(),
                        num_out(py, start)?.into_bound(py),
                        num_out(py, step)?.into_bound(py),
                    ];
                    PyTuple::new(py, parts)?
                }
            });
        }
        PyList::new(py, out)
    }

    /// The coordinate rebuilt from its converted runs (see `unit_plan`).
    #[pyo3(signature = (pieces, units=None, step=None))]
    fn unit_rebuild(
        slf: &Bound<'_, Self>,
        pieces: &Bound<'_, PyList>,
        units: Option<String>,
        step: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Coord> {
        let mut converted = vec![];
        for piece in pieces.iter() {
            let tag: String = piece.get_item(0)?.extract()?;
            converted.push(match tag.as_str() {
                "blank" => units::Converted::Blank(
                    opt_num(Some(&piece.get_item(1)?))?,
                    opt_num(Some(&piece.get_item(2)?))?,
                ),
                "labels" => {
                    let store = store_copy(&piece.get_item(1)?)?;
                    let values = store
                        .column()
                        .cloned()
                        .ok_or_else(|| PyTypeError::new_err("converted labels are numbers"))?;
                    units::Converted::Labels(values)
                }
                _ => units::Converted::Grid(
                    num_in(&piece.get_item(1)?)?,
                    num_in(&piece.get_item(2)?)?,
                ),
            });
        }
        let step = opt_num(step)?;
        let coord = &slf.get().inner;
        let out = engine(slf.py(), Some(slf.as_any()), slf.get().inner.size(), || {
            units::rebuild(coord, converted, units_in(units), step)
        })?;
        Ok(Coord::new(out))
    }

    #[pyo3(signature = (extend=true))]
    fn coord_range(slf: &Bound<'_, Self>, extend: bool) -> PyResult<Py<PyAny>> {
        let out = Coord::call(slf, |c| query::coord_range(c, extend))?;
        num_out(slf.py(), out)
    }

    /// `get_sample_count`; `value` is the edge's bound, or an int of samples.
    fn sample_count(
        slf: &Bound<'_, Self>,
        value: &Bound<'_, PyAny>,
        given: &Bound<'_, PyAny>,
        samples: bool,
        enforce: bool,
    ) -> PyResult<i128> {
        let py = slf.py();
        let coord = &slf.get().inner;
        let inputs = [given.clone()];
        if samples {
            let ok = value.is_instance_of::<PyInt>()
                || value.is_instance(&crate::convert::numpy(py)?.getattr("integer")?)?;
            if !ok && coord.ndim() == 1 && coord.evenly_sampled() {
                return Err(crate::errors::to_py(
                    py,
                    Error::parameter("When samples==True values must be integers."),
                    None,
                ));
            }
            let n: i128 = if ok {
                value.call_method0("__index__")?.extract()?
            } else {
                0
            };
            return crate::errors::engine_with(
                py,
                Some(slf.as_any()),
                &inputs,
                coord.size(),
                || query::sample_count_of_samples(coord, n, enforce),
            );
        }
        let bound = bound_of(value)?;
        crate::errors::engine_with(py, Some(slf.as_any()), &inputs, coord.size(), || {
            query::sample_count(coord, bound, enforce)
        })
    }

    /// `get_next_index` over samples, or what the edge made of values: an
    /// array in the coordinate's kind, or `("%", magnitudes)` of its range.
    fn next_index<'py>(
        slf: &Bound<'py, Self>,
        query: &Bound<'py, PyAny>,
        samples: bool,
        allow_out: bool,
        relative: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        if !Coord::call(slf, |c| c.sorted())? {
            let msg = "Coords must be sorted to use get_next_index, {} is not.";
            let error = Error::new(
                daso3_core::coords::error::Kind::Coord,
                msg,
                vec![daso3_core::coords::error::Arg::This],
            );
            return Err(crate::errors::to_py(py, error, Some(slf.as_any())));
        }
        let out = if samples {
            let positions = query::Next::Samples(positions_in(query)?);
            Coord::call(slf, |c| {
                query::next_index(c, positions, allow_out, relative)
            })?
        } else if query.is_instance_of::<PyTuple>() {
            // a percent of the range: relative, resolved by the engine
            let magnitudes = column_in(&query.get_item(1)?)?.f64_values();
            Coord::call(slf, |c| {
                let mut values = vec![];
                for m in magnitudes {
                    values.extend(select::compatible(c, Bound_::Percent(m), true)?);
                }
                query::next_index(c, query::Next::Values(values), allow_out, false)
            })?
        } else {
            let values = query::Next::Values(column_in(query)?.nums().collect());
            Coord::call(slf, |c| query::next_index(c, values, allow_out, relative))?
        };
        let n = out.len();
        column_out(
            py,
            &Column::i64s(out),
            &CoordDType::native(DType::I64),
            &[n],
        )
    }

    /// `==` with another engine coordinate.
    fn equals(slf: &Bound<'_, Self>, other: &Bound<'_, Coord>) -> PyResult<bool> {
        let other = &other.get().inner;
        Coord::call(slf, |c| query::equal(c, other))
    }

    /// `approx_equal`, a numpy bool where `all_close` answers.
    fn approx_equal(slf: &Bound<'_, Self>, other: &Bound<'_, Coord>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let other = &other.get().inner;
        let (out, numpy) = Coord::call(slf, |c| query::approx_equal(c, other))?;
        if numpy {
            return num_out(py, Num::Bool(out));
        }
        Ok(out.into_pyobject(py)?.to_owned().into_any().unbind())
    }

    /// The `(index, before, after, expected)` rows of every discontinuity.
    fn seams<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        let py = slf.py();
        let rows = Coord::call(slf, |c| seams::seams(c))?;
        let mut out = vec![];
        for (index, before, after, expected) in rows {
            let expected = match expected {
                Some(v) => num_out(py, v)?.into_bound(py),
                None => py.None().into_bound(py),
            };
            let parts = [
                index.into_pyobject(py)?.into_any(),
                num_out(py, before)?.into_bound(py),
                num_out(py, after)?.into_bound(py),
                expected,
            ];
            out.push(PyTuple::new(py, parts)?);
        }
        PyList::new(py, out)
    }

    /// The fields a summary is built from; `limit` is `max_index_runs`.
    fn summary<'py>(slf: &Bound<'py, Self>, limit: usize) -> PyResult<Bound<'py, PyDict>> {
        let py = slf.py();
        let s = Coord::call(slf, |c| daso3_core::coords::summary::summary(c, limit))?;
        let out = PyDict::new(py);
        let opt = |x: Option<Num>| -> PyResult<Py<PyAny>> {
            x.map(|v| num_out(py, v))
                .transpose()
                .map(|o| o.unwrap_or_else(|| py.None()))
        };
        out.set_item("min", num_out(py, s.min)?)?;
        out.set_item("max", num_out(py, s.max)?)?;
        out.set_item("step", opt(s.step)?)?;
        out.set_item("len", s.len)?;
        out.set_item("data_id", s.data_id)?;
        out.set_item("run_count", s.run_count)?;
        if let Some(records) = s.runs {
            let mut rows = vec![];
            for (count, low, high, step) in records {
                rows.push((count, num_out(py, low)?, num_out(py, high)?, opt(step)?));
            }
            out.set_item("runs", rows)?;
        }
        if let Some((num, den, offset)) = s.terms {
            out.set_item("step_numerator", num)?;
            out.set_item("step_denominator", den)?;
            out.set_item("origin_offset", offset)?;
        }
        Ok(out)
    }

    /// `empty(axes)`: a blank of the dtype with those axes zeroed.
    #[pyo3(signature = (axes=None))]
    fn empty(slf: &Bound<'_, Self>, axes: Option<Vec<usize>>) -> PyResult<Coord> {
        let out = Coord::call(slf, |c| index::empty(c, axes.as_deref()))?;
        Ok(Coord::new(out))
    }

    /// The labels at these sample indices (`_get_index_values`).
    fn index_values<'py>(slf: &Bound<'py, Self>, indices: Vec<i64>) -> PyResult<Bound<'py, PyAny>> {
        let coord = &slf.get().inner;
        let values = engine(slf.py(), Some(slf.as_any()), slf.get().inner.size(), || {
            coord.index_values(&indices)
        })?;
        column_out(slf.py(), &values, &coord.dtype, &[indices.len()])
    }
}

fn wrap(coord: NumericCoord) -> Coord {
    Coord::new(Arc::new(coord))
}

/// `get_coord(**kwargs)` of what the edge made of them (`_edge.request`).
#[pyfunction]
pub fn get_coord(py: Python<'_>, kwargs: &Bound<'_, PyDict>) -> PyResult<Py<PyAny>> {
    let req = request_in(kwargs)?;
    let made = engine(py, None, samples_of(&req), || request::get_coord(&req))?;
    // a coordinate given as data comes back as the same object
    let given = kwargs.get_item("data")?.and_then(|d| d.get_item(0).ok());
    if let Some(given) = given {
        let same = match (made_in(&given), &made) {
            (Some(Made::Numeric(a)), Made::Numeric(b)) => Arc::ptr_eq(&a, b),
            (Some(Made::Text(a)), Made::Text(b)) => Arc::ptr_eq(&a, b),
            _ => false,
        };
        if same {
            return Ok(given.unbind());
        }
    }
    made_out(py, None, made)
}

/// The labels a request hands the engine to read, which decide, with a
/// coordinate's own, whether the call runs detached.
fn samples_of(req: &request::Request) -> usize {
    [&req.data, &req.values]
        .iter()
        .filter_map(|d| d.as_ref().and_then(Option::as_ref))
        .map(|d| match &d.held {
            request::Held::Labels(s) => s.size(),
            request::Held::Coord(Made::Numeric(c)) => c.size(),
            _ => 0,
        })
        .sum()
}

/// `CoordSummary.to_coord` of the summary's fields (`_edge.summary_fields`).
#[pyfunction]
pub fn summary_coord(py: Python<'_>, fields: &Bound<'_, PyDict>) -> PyResult<Coord> {
    let summary = summary_in(fields)?;
    let out = engine(py, None, 0, || request::summary_coord(&summary))?;
    Ok(Coord::new(out))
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
    let out = engine(py, None, store.size(), || {
        NumericCoord::from_labels(store, units_in(units))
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
    let out = engine(py, None, 0, || {
        NumericCoord::new(runs, dtype, units_in(units), step.and_then(|s| s.num()))?.stating(step)
    })?;
    Ok(wrap(out))
}

/// A Python slice of an indexer.
fn slice_out<'py>(py: Python<'py>, s: Slice) -> PyResult<Bound<'py, PyAny>> {
    let end = |x: Option<i64>| -> PyResult<Bound<'py, PyAny>> {
        Ok(match x {
            Some(v) => v.into_pyobject(py)?.into_any(),
            None => py.None().into_bound(py),
        })
    };
    py.get_type::<PySlice>()
        .call1((end(s.start)?, end(s.stop)?, end(s.step)?))
}

/// An indexer as the data takes it: a slice, int positions or a bool mask
/// of the coordinate's shape.
fn indexer_out<'py>(
    py: Python<'py>,
    indexer: &Indexer,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    match indexer {
        Indexer::Slice(s) => slice_out(py, *s),
        Indexer::Positions(p) => {
            let column = Column::i64s(p.clone());
            column_out(py, &column, &CoordDType::native(DType::I64), &[p.len()])
        }
        Indexer::Mask(m) => {
            let column = Column::bools(m.clone());
            let whole = shape.iter().product::<usize>() == m.len();
            let shape = if whole { shape.to_vec() } else { vec![m.len()] };
            column_out(py, &column, &CoordDType::native(DType::Bool), &shape)
        }
    }
}

/// An optional Python index (`operator.index`), None for None or `...`.
fn index_in(value: &Bound<'_, PyAny>) -> PyResult<Option<i64>> {
    if value.is_none() || value.is(value.py().Ellipsis()) {
        return Ok(None);
    }
    Ok(Some(
        value
            .py()
            .import("operator")?
            .getattr("index")?
            .call1((value,))?
            .extract()?,
    ))
}

/// A bound the edge converted (`_edge.bound`): None for open, `("%", m)`
/// for a percent of the range, else a value in the coordinate's kind.
fn bound_of(value: &Bound<'_, PyAny>) -> PyResult<Bound_> {
    if value.is_none() {
        return Ok(Bound_::Open);
    }
    if value.is_instance_of::<PyTuple>() {
        return Ok(Bound_::Percent(value.get_item(1)?.extract()?));
    }
    Ok(Bound_::Value(num_in(value)?))
}

/// Numbers the edge converted, as a column of their own dtype.
fn column_in(values: &Bound<'_, PyAny>) -> PyResult<Column> {
    let values = crate::convert::numpy(values.py())?
        .getattr("atleast_1d")?
        .call1((values,))?;
    store_copy(&values)?
        .column()
        .cloned()
        .ok_or_else(|| PyTypeError::new_err("the values to query by are numbers"))
}

/// Integer positions, flattened, as int64.
fn positions_in(positions: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let ints = positions
        .call_method1("astype", ("int64",))?
        .call_method0("ravel")?;
    match column_in(&ints)? {
        Column::I64(v) => Ok(v.to_vec()),
        _ => unreachable!("an int64 array reads as int64"),
    }
}

/// `concat_coords` of what the edge made of its inputs (`_edge.segment`).
#[pyfunction]
pub fn concat_coords(py: Python<'_>, items: &Bound<'_, PyAny>) -> PyResult<Coord> {
    let items = crate::request::items_in(items)?;
    let out = engine(py, None, 0, || request::concat_items(items))?;
    Ok(Coord::new(out))
}

/// An optional array of labels, copied into a store.
fn opt_array(values: &Bound<'_, PyAny>) -> PyResult<Option<Arc<Store>>> {
    if values.is_none() {
        return Ok(None);
    }
    store_copy(values).map(Some)
}

/// Optional integer positions.
fn opt_positions(positions: &Bound<'_, PyAny>) -> PyResult<Option<Vec<i64>>> {
    if positions.is_none() {
        return Ok(None);
    }
    positions_in(positions).map(Some)
}
