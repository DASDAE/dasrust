//! The numeric coordinate as a Python object, and the ways to build one.

use std::collections::HashMap;
use std::sync::Arc;

use daso3_core::coords::blank::Blank;
use daso3_core::coords::build::{self, Range, Snap};
use daso3_core::coords::error::Error;
use daso3_core::coords::exact_grid::ExactGrid;
use daso3_core::coords::float_grid::FloatGrid;
use daso3_core::coords::index::{self, Slice};
use daso3_core::coords::numeric::{CoordDType, NumericCoord};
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

    /// Each run as a coordinate; a coordinate of one run is its own segment.
    fn segments(slf: &Bound<'_, Self>) -> PyResult<Vec<Coord>> {
        let coord = &slf.get().inner;
        if coord.runs_count() == 1 {
            return Ok(vec![Coord::new(coord.clone())]);
        }
        let parts = engine(slf.py(), Some(slf.as_any()), || coord.segments())?;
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

    /// `coord[item]`: a label, a coordinate, or what numpy indexing gives.
    fn getitem(slf: &Bound<'_, Self>, item: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let this = slf.get();
        let coord = &this.inner;
        let np = crate::convert::numpy(py)?;
        let wrapped = |out: Arc<NumericCoord>| -> PyResult<Py<PyAny>> {
            Ok(result(py, slf, out)?.into_any())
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
            return wrapped(engine(py, Some(slf.as_any()), || {
                index::blank_index(coord, shape, whole)
            })?);
        }
        let one_d = coord.ndim() == 1;
        let integer =
            item.is_instance_of::<PyInt>() || item.is_instance(&np.getattr("integer")?)?;
        if one_d && integer {
            let at: i128 = item.call_method0("__index__")?.extract()?;
            let label = engine(py, Some(slf.as_any()), || index::label_at(coord, at))?;
            return num_out(py, label);
        }
        if one_d && item.is_instance_of::<PySlice>() {
            let s = Slice {
                start: index_in(&item.getattr("start")?)?,
                stop: index_in(&item.getattr("stop")?)?,
                step: index_in(&item.getattr("step")?)?,
            };
            return wrapped(engine(py, Some(slf.as_any()), || index::sliced(coord, s))?);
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
                let positions: Vec<i64> = indices
                    .call_method1("astype", ("int64",))?
                    .call_method0("tolist")?
                    .extract()?;
                let limit = max_index_runs(py)?;
                if let Some(out) = engine(py, Some(slf.as_any()), || {
                    index::take(coord, &positions, limit)
                })? {
                    return wrapped(out);
                }
            }
        }
        // anything else is numpy indexing of the labels, read back
        let out = Coord::values(slf)?.into_bound(py).get_item(item)?;
        if np.getattr("ndim")?.call1((&out,))?.extract::<usize>()? == 0 {
            return Ok(out.unbind());
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("data", out)?;
        kwargs.set_item("units", this.inner.units.as_deref())?;
        if !coord.evenly_sampled() {
            kwargs.set_item("snap", false)?;
        }
        let get_coord = py.import("daso3.core.coords")?.getattr("get_coord")?;
        Ok(get_coord.call((), Some(&kwargs))?.unbind())
    }

    /// `select(args, relative, samples)`.
    fn select<'py>(
        slf: &Bound<'py, Self>,
        args: &Bound<'py, PyAny>,
        relative: bool,
        samples: bool,
    ) -> PyResult<(Py<PyAny>, Bound<'py, PyAny>)> {
        let py = slf.py();
        let coord = &slf.get().inner;
        let np = crate::convert::numpy(py)?;
        let is_array = args.is_instance(&np.getattr("ndarray")?)?;
        let blank_query = coord.is_blank() && (relative || !samples);
        if blank_query && is_array {
            return Err(crate::errors::to_py(
                py,
                Error::coord(select::BLANK_QUERY),
                None,
            ));
        }
        let chosen = if is_array {
            let kind: String = args.getattr("dtype")?.getattr("kind")?.extract()?;
            if samples {
                if kind != "i" && kind != "u" {
                    let msg =
                        "Using an array input for select with samples requires integer dtype.";
                    return Err(crate::errors::to_py(py, Error::coord(msg), None));
                }
                let positions: Vec<i64> = args
                    .call_method1("astype", ("int64",))?
                    .call_method0("ravel")?
                    .call_method0("tolist")?
                    .extract()?;
                engine(py, Some(slf.as_any()), || {
                    select::select_samples(coord, &positions)
                })?
            } else if kind == "b" {
                (Chosen::Index, Indexer::Mask(vec![]))
            } else {
                let values = values_in(slf, args, relative)?;
                engine(py, Some(slf.as_any()), || {
                    select::select_values(coord, &values)
                })?
            }
        } else if samples && !blank_query {
            let misc = py.import("dascore.utils.misc")?;
            misc.getattr("_validate_sample_values")?.call1((args,))?;
            let given = misc.getattr("_to_slice")?.call1((args,))?;
            let out = Coord::getitem(slf, &given)?;
            return Ok((out, given));
        } else {
            let pair = py
                .import("dascore.utils.misc")?
                .getattr("sanitize_range_param")?
                .call1((args,))?;
            let read = if blank_query { false } else { relative };
            let bounds = (
                bound_in(slf, &pair.get_item(0)?, read)?,
                bound_in(slf, &pair.get_item(1)?, read)?,
            );
            engine(py, Some(slf.as_any()), || {
                select::select_range(coord, bounds, relative, None)
            })?
        };
        let indexer = match &chosen.1 {
            Indexer::Mask(m) if m.is_empty() && is_array => args.clone(),
            other => indexer_out(py, other, &coord.shape)?,
        };
        let out = match chosen.0 {
            Chosen::Same => slf.clone().unbind().into_any(),
            Chosen::Empty => Py::new(py, Coord::empty(slf, None)?)?.into_any(),
            Chosen::Index => Coord::getitem(slf, &indexer)?,
        };
        Ok((out, indexer))
    }

    /// `order(array, relative, samples)`.
    fn order<'py>(
        slf: &Bound<'py, Self>,
        array: &Bound<'py, PyAny>,
        relative: bool,
        samples: bool,
    ) -> PyResult<(Py<PyAny>, Bound<'py, PyAny>)> {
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
        let array = np.getattr("atleast_1d")?.call1((array,))?;
        let n = Coord::__len__(slf)? as i64;
        let (taken, inds) = if samples {
            let kind: String = array.getattr("dtype")?.getattr("kind")?.extract()?;
            if kind != "i" && kind != "u" {
                let msg = "Using an array input for select with samples requires integer dtype.";
                return Err(crate::errors::to_py(py, Error::coord(msg), None));
            }
            let positions: Vec<i64> = array
                .call_method1("astype", ("int64",))?
                .call_method0("tolist")?
                .extract()?;
            engine(py, Some(slf.as_any()), || {
                select::order_samples(coord, &positions)
            })?;
            (array.clone(), positions)
        } else {
            let values = values_in(slf, &array, relative)?;
            let argsort: Option<Vec<i64>> =
                if engine(py, Some(slf.as_any()), || coord.direction())? == 0 {
                    let labels = Coord::values(slf)?.into_bound(py);
                    let argsort = np.getattr("argsort")?.call1((&labels,))?;
                    if coord.ndim() != 1 {
                        // numpy's sort and search of N-d labels refuse as they do in dascore
                        let probes = values_in(slf, &array, relative).map(|_| array.clone())?;
                        let held = np.getattr("isin")?.call1((&probes, &labels))?;
                        let missing = probes.get_item(held.call_method0("__invert__")?)?;
                        if missing.len()? > 0 {
                            let values = values_in(slf, &missing, false)?;
                            let refusal = select::order_values(coord, &values, None).err();
                            if let Some(e) = refusal {
                                return Err(crate::errors::to_py(py, e, Some(slf.as_any())));
                            }
                        }
                        let sorted = labels.get_item(&argsort)?;
                        np.getattr("searchsorted")?.call1((sorted, probes))?;
                    }
                    Some(argsort.call_method0("tolist")?.extract()?)
                } else {
                    None
                };
            let inds = engine(py, Some(slf.as_any()), || {
                select::order_values(coord, &values, argsort.as_deref())
            })?;
            let column = Column::i64s(inds.clone());
            (
                column_out(py, &column, &CoordDType::native(DType::I64), &[inds.len()])?,
                inds,
            )
        };
        let out = Coord::getitem(slf, &taken)?;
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

    /// `update_limits(min, max, step)` before any `new(**kwargs)`; values
    /// already compatible with the dtype.
    #[pyo3(signature = (min=None, max=None, step=None))]
    fn update_limits(
        slf: &Bound<'_, Self>,
        min: Option<&Bound<'_, PyAny>>,
        max: Option<&Bound<'_, PyAny>>,
        step: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<Coord>> {
        let (min, max, step) = (opt_num(min)?, opt_num(max)?, step_in(step)?);
        let coord = &slf.get().inner;
        let out = engine(slf.py(), Some(slf.as_any()), || {
            change::update_limits(coord, min, max, step)
        })?;
        result(slf.py(), slf, out)
    }

    /// Every label moved by `delta` (`_shifted`).
    fn shifted(slf: &Bound<'_, Self>, delta: &Bound<'_, PyAny>) -> PyResult<Py<Coord>> {
        let delta = num_in(delta)?;
        let out = engine(slf.py(), Some(slf.as_any()), || {
            change::shifted(&slf.get().inner, delta)
        })?;
        result(slf.py(), slf, out)
    }

    /// `snap(step, max_shift, warn)`.
    #[pyo3(signature = (step=None, max_shift=None, warn=false))]
    fn snap(
        slf: &Bound<'_, Self>,
        step: Option<&Bound<'_, PyAny>>,
        max_shift: Option<&Bound<'_, PyAny>>,
        warn: bool,
    ) -> PyResult<Py<Coord>> {
        let (step, max_shift) = (opt_num(step)?, opt_num(max_shift)?);
        let coord = &slf.get().inner;
        let out = engine(slf.py(), Some(slf.as_any()), || {
            change::snap(coord, step, max_shift, warn)
        })?;
        result(slf.py(), slf, out)
    }

    /// The coordinate with other units set, not converted.
    #[pyo3(signature = (units=None))]
    fn with_units(slf: &Bound<'_, Self>, units: Option<String>) -> PyResult<Coord> {
        let out = engine(slf.py(), Some(slf.as_any()), || {
            change::with_units(&slf.get().inner, units_in(units))
        })?;
        Ok(Coord::new(out))
    }

    /// What each run needs converted: `("blank", start, stop)`,
    /// `("labels", array)` or `("grid", first label, step)`.
    fn unit_plan<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        let py = slf.py();
        let coord = &slf.get().inner;
        let pieces = engine(py, Some(slf.as_any()), || units::plan(coord))?;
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
        let out = engine(slf.py(), Some(slf.as_any()), || {
            units::rebuild(coord, converted, units_in(units), step)
        })?;
        Ok(Coord::new(out))
    }

    #[pyo3(signature = (extend=true))]
    fn coord_range(slf: &Bound<'_, Self>, extend: bool) -> PyResult<Py<PyAny>> {
        let out = engine(slf.py(), Some(slf.as_any()), || {
            query::coord_range(&slf.get().inner, extend)
        })?;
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
            return crate::errors::engine_with(py, Some(slf.as_any()), &inputs, || {
                query::sample_count_of_samples(coord, n, enforce)
            });
        }
        let bound = bound_in(slf, value, true)?;
        crate::errors::engine_with(py, Some(slf.as_any()), &inputs, || {
            query::sample_count(coord, bound, enforce)
        })
    }

    /// `get_next_index` over an array of samples or values.
    fn next_index<'py>(
        slf: &Bound<'py, Self>,
        array: &Bound<'py, PyAny>,
        samples: bool,
        allow_out: bool,
        relative: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let coord = &slf.get().inner;
        if !engine(py, Some(slf.as_any()), || coord.sorted())? {
            let msg = "Coords must be sorted to use get_next_index, {} is not.";
            let error = Error::new(
                daso3_core::coords::error::Kind::Coord,
                msg,
                vec![daso3_core::coords::error::Arg::This],
            );
            return Err(crate::errors::to_py(py, error, Some(slf.as_any())));
        }
        let query = if samples {
            query::Next::Samples(
                array
                    .call_method1("astype", ("int64",))?
                    .call_method0("tolist")?
                    .extract()?,
            )
        } else {
            let read =
                edge(py, "bound")?.call1((edge(py, "wrap")?.call1((slf,))?, array, relative))?;
            if read.is_instance_of::<PyTuple>() {
                // a percent of the range: relative, resolved by the engine
                let magnitudes = crate::convert::numpy(py)?
                    .getattr("atleast_1d")?
                    .call1((read.get_item(1)?,))?;
                let mut values = vec![];
                for m in magnitudes.try_iter()? {
                    let bound = Bound_::Percent(m?.extract()?);
                    let value = engine(py, Some(slf.as_any()), || {
                        select::compatible(coord, bound, true)
                    })?;
                    values.extend(value);
                }
                let out = engine(py, Some(slf.as_any()), || {
                    query::next_index(coord, query::Next::Values(values), allow_out, false)
                })?;
                let n = out.len();
                return column_out(
                    py,
                    &Column::i64s(out),
                    &CoordDType::native(DType::I64),
                    &[n],
                );
            }
            let read = crate::convert::numpy(py)?
                .getattr("atleast_1d")?
                .call1((read,))?;
            let store = store_copy(&read)?;
            let column = store
                .column()
                .cloned()
                .ok_or_else(|| PyTypeError::new_err("values are numbers"))?;
            query::Next::Values(column.nums().collect())
        };
        let out = engine(py, Some(slf.as_any()), || {
            query::next_index(coord, query, allow_out, relative)
        })?;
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
        engine(slf.py(), Some(slf.as_any()), || {
            query::equal(&slf.get().inner, &other.get().inner)
        })
    }

    /// `approx_equal`, a numpy bool where `all_close` answers.
    fn approx_equal(slf: &Bound<'_, Self>, other: &Bound<'_, Coord>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let (out, numpy) = engine(py, Some(slf.as_any()), || {
            query::approx_equal(&slf.get().inner, &other.get().inner)
        })?;
        if numpy {
            return num_out(py, Num::Bool(out));
        }
        Ok(out.into_pyobject(py)?.to_owned().into_any().unbind())
    }

    /// `np.intersect1d` of the labels of two coordinates.
    fn intersect<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, Coord>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let (a, b) = (&slf.get().inner, &other.get().inner);
        let out = engine(py, Some(slf.as_any()), || {
            Ok(query::intersect(a.labels()?, b.labels()?))
        })?;
        let n = out.len();
        column_out(py, &out, &CoordDType::native(out.dtype()), &[n])
    }

    /// The `(index, before, after, expected)` rows of every discontinuity.
    fn seams<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        let py = slf.py();
        let rows = engine(py, Some(slf.as_any()), || seams::seams(&slf.get().inner))?;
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

    /// The fields a summary is built from.
    fn summary<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        let py = slf.py();
        let limit = max_index_runs(py)?;
        let s = engine(py, Some(slf.as_any()), || {
            daso3_core::coords::summary::summary(&slf.get().inner, limit)
        })?;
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

    /// An exact grid's `(step_numerator, step_denominator, origin_offset)`
    /// from its first label, and its first label and the one past its end.
    fn grid_terms<'py>(slf: &Bound<'py, Self>) -> PyResult<Option<(i128, i128, i128)>> {
        let coord = &slf.get().inner;
        match coord.grid() {
            Some(Run::Exact(g)) => {
                engine(slf.py(), Some(slf.as_any()), || g.terms(coord.num_dtype())).map(Some)
            }
            _ => Ok(None),
        }
    }

    /// A grid's first label and the label one past its end.
    fn grid_ends(slf: &Bound<'_, Self>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let py = slf.py();
        let coord = &slf.get().inner;
        let grid = coord
            .grid()
            .ok_or_else(|| PyTypeError::new_err("a grid states its ends"))?;
        let n = Coord::__len__(slf)? as i64;
        let ends = engine(py, Some(slf.as_any()), || {
            grid.grid_labels(&[0, n], coord.num_dtype())
        })?;
        Ok((num_out(py, ends.get(0))?, num_out(py, ends.get(1))?))
    }

    /// `empty(axes)`: a blank of the dtype with those axes zeroed.
    #[pyo3(signature = (axes=None))]
    fn empty(slf: &Bound<'_, Self>, axes: Option<Vec<usize>>) -> PyResult<Coord> {
        let out = engine(slf.py(), Some(slf.as_any()), || {
            index::empty(&slf.get().inner, axes.as_deref())
        })?;
        Ok(Coord::new(out))
    }

    /// The labels at these sample indices (`_get_index_values`).
    fn index_values<'py>(slf: &Bound<'py, Self>, indices: Vec<i64>) -> PyResult<Bound<'py, PyAny>> {
        let coord = &slf.get().inner;
        let values = engine(slf.py(), Some(slf.as_any()), || {
            coord.index_values(&indices)
        })?;
        column_out(slf.py(), &values, &coord.dtype, &[indices.len()])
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

fn edge<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    py.import("daso3.core._edge")?.getattr(name)
}

/// One bound as the edge reads it.
fn bound_in(this: &Bound<'_, Coord>, value: &Bound<'_, PyAny>, relative: bool) -> PyResult<Bound_> {
    let py = this.py();
    let read = edge(py, "bound")?.call1((edge(py, "wrap")?.call1((this,))?, value, relative))?;
    if read.is_none() {
        return Ok(Bound_::Open);
    }
    if read.is_instance_of::<PyTuple>() {
        return Ok(Bound_::Percent(read.get_item(1)?.extract()?));
    }
    Ok(Bound_::Value(num_in(&read)?))
}

/// An array argument read as labels, through the edge's conversions.
fn values_in(
    this: &Bound<'_, Coord>,
    value: &Bound<'_, PyAny>,
    relative: bool,
) -> PyResult<Column> {
    let py = this.py();
    let read = edge(py, "bound")?.call1((edge(py, "wrap")?.call1((this,))?, value, relative))?;
    let read = crate::convert::numpy(py)?
        .getattr("atleast_1d")?
        .call1((read,))?;
    let store = store_copy(&read)?;
    let column = store
        .column()
        .ok_or_else(|| PyTypeError::new_err("values to select by are numbers"))?;
    let column = column.clone();
    if !relative {
        return Ok(column);
    }
    let coord = &this.get().inner;
    let (mut dtype, mut values) = (column.dtype(), vec![]);
    for v in column.nums() {
        let value = engine(py, Some(this.as_any()), || {
            select::compatible(coord, Bound_::Value(v), true)
        })?
        .unwrap_or(v);
        // widened to hold every value, as numpy's where would
        dtype = DType::promote(&dtype, &value.dtype()).unwrap_or(dtype);
        values.push(value);
    }
    Ok(Column::from_nums(&dtype, values).expect("numeric"))
}

/// `dascore.get_config().max_index_runs`.
pub fn max_index_runs(py: Python<'_>) -> PyResult<usize> {
    py.import("dascore")?
        .getattr("get_config")?
        .call0()?
        .getattr("max_index_runs")?
        .extract()
}

/// `concat_coords` of numeric engine coordinates, units already set.
#[pyfunction]
pub fn concat_coords(py: Python<'_>, coords: Vec<Bound<'_, Coord>>) -> PyResult<Coord> {
    let parts: Vec<Arc<NumericCoord>> = coords.iter().map(|c| c.get().inner.clone()).collect();
    let out = engine(py, None, || daso3_core::coords::concat::concat(&parts))?;
    Ok(Coord::new(out))
}

/// `_grid_coord`: the range a spec states on an exact grid's terms; the
/// spec holds start, stop, step and shape.
#[pyfunction]
#[pyo3(signature = (terms, spec, units=None, dtype=None))]
pub fn grid_coord(
    py: Python<'_>,
    terms: (i128, i128, i128),
    spec: &Bound<'_, PyDict>,
    units: Option<String>,
    dtype: Option<&Bound<'_, PyAny>>,
) -> PyResult<Coord> {
    let get = |key: &str| spec.get_item(key);
    let shape = match get("shape")? {
        Some(s) if !s.is_none() => Some(s.extract::<Vec<usize>>()?),
        _ => None,
    };
    let range = Range {
        start: opt_num(get("start")?.as_ref())?,
        stop: opt_num(get("stop")?.as_ref())?,
        step: step_in(get("step")?.as_ref())?,
        shape,
        terms: Some(terms),
    };
    let dtype = opt_dtype(dtype)?;
    let out = engine(py, None, || {
        build::grid_coord(range, units_in(units), dtype)
    })?;
    Ok(Coord::new(Arc::new(out)))
}
