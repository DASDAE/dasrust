//! The numeric coordinate, `daso3.core.NumericCoord`, with dascore's API.

use std::sync::Arc;

use daso3_core::coords::error::{Arg, Error, Kind};
use daso3_core::coords::index::{self, Slice};
use daso3_core::coords::numeric::{CoordDType, NumericCoord};
use daso3_core::coords::request::{self, Made, Reduce, Sorted};
use daso3_core::coords::select::{self, Bound as Bound_, Chosen, Indexer};
use daso3_core::coords::{change, query, seams, units};
use daso3_core::values::{Column, DType, Num};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyInt, PyList, PySlice, PyTuple};

use crate::convert::{
    column_out, dtype_out, frac_out, num_in, num_out, numpy, opt_num, step_out, store_array,
    store_copy, window_view,
};
use crate::edge;
use crate::errors::{engine, engine_with, to_py};
use crate::py::{Maybe, Truth, call_kw, max_index_runs, obj, time_like};
use crate::request::{made_in, made_out, request_in, summary_in};
use crate::twin::Twin;
use crate::view;

/// What `align` gives: each coordinate (None where numpy indexes the
/// labels) and the indexer of each.
type Aligned<'py> = (
    Option<Py<PyAny>>,
    Option<Py<PyAny>>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);

/// What `align_to` gives: each coordinate and the indexer of each.
type Alignment<'py> = (Py<PyAny>, Py<PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>);

/// A numeric coordinate: grids, stored labels and blanks, held by the
/// engine. See <https://dascore.org/api/dascore/core/coords/NumericCoord.html>.
#[pyclass(frozen, weakref, name = "NumericCoord", module = "daso3.core")]
pub struct Coord {
    pub inner: Arc<NumericCoord>,
    values: PyOnceLock<Py<PyAny>>,
    runs: PyOnceLock<Py<PyTuple>>,
    units: PyOnceLock<Py<PyAny>>,
    twin: Twin,
}

impl Coord {
    pub fn new(inner: Arc<NumericCoord>) -> Coord {
        Coord {
            inner,
            values: PyOnceLock::new(),
            runs: PyOnceLock::new(),
            units: PyOnceLock::new(),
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

    /// The dascore coordinate holding the same runs, built once.
    pub fn twin<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        slf.get().twin.get(slf.py(), || view::numeric_twin(slf))
    }

    /// A coordinate made from this one: this one where it is the same.
    fn public(slf: &Bound<'_, Self>, out: Arc<NumericCoord>) -> PyResult<Py<PyAny>> {
        Ok(result(slf.py(), slf, out)?.into_any())
    }

    /// The result of `coord[item]`: numpy's indexing where the engine
    /// leaves it (None).
    fn taken(
        slf: &Bound<'_, Self>,
        out: Option<Py<PyAny>>,
        item: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        if let Some(out) = out {
            return Ok(out);
        }
        let py = slf.py();
        let labels = Coord::values(slf)?.into_bound(py).get_item(item)?;
        if labels.getattr("ndim")?.extract::<usize>()? == 0 {
            return Ok(labels.unbind());
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("data", labels)?;
        kwargs.set_item("units", slf.get().inner.units.as_deref())?;
        if !slf.get().inner.evenly_sampled() {
            kwargs.set_item("snap", false)?;
        }
        get_coord_with(&kwargs).map(Bound::unbind)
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

    /// `coord[item]` in the engine: a label or a coordinate; None where
    /// numpy indexes the labels (N-d and tuple items).
    fn getitem(
        slf: &Bound<'_, Self>,
        item: &Bound<'_, PyAny>,
        limit: usize,
    ) -> PyResult<Option<Py<PyAny>>> {
        let py = slf.py();
        let coord = &slf.get().inner;
        let np = numpy(py)?;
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

    /// `select` of a converted query (`edge::selection`): an array, a slice
    /// of samples, or a pair of bounds. The coordinate is None where numpy
    /// indexes the labels.
    fn selected<'py>(
        slf: &Bound<'py, Self>,
        query: &Bound<'py, PyAny>,
        relative: bool,
        samples: bool,
        limit: usize,
    ) -> PyResult<(Option<Py<PyAny>>, Bound<'py, PyAny>)> {
        let py = slf.py();
        let coord = &slf.get().inner;
        let np = numpy(py)?;
        let is_array = query.is_instance(&np.getattr("ndarray")?)?;
        if coord.is_blank() && (relative || !samples) && is_array {
            return Err(to_py(py, Error::coord(select::BLANK_QUERY), None));
        }
        if query.is_instance_of::<PySlice>() {
            return Ok((Coord::getitem(slf, query, limit)?, query.clone()));
        }
        let kind = |q: &Bound<'_, PyAny>| -> PyResult<String> {
            q.getattr("dtype")?.getattr("kind")?.extract()
        };
        let chosen = if is_array {
            let kind = kind(query)?;
            if samples {
                // numpy counts timedeltas as integers, and isin compares them so
                if kind != "i" && kind != "u" && kind != "m" {
                    let msg =
                        "Using an array input for select with samples requires integer dtype.";
                    return Err(to_py(py, Error::coord(msg), None));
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
        let as_given = is_array && !samples && kind(query)? == "b";
        let indexer = if as_given {
            query.clone()
        } else {
            indexer_out(py, &chosen.1, &coord.shape)?
        };
        let out = match chosen.0 {
            Chosen::Same => Some(slf.clone().unbind().into_any()),
            Chosen::Empty => Some(Py::new(py, Coord::emptied(slf, None)?)?.into_any()),
            Chosen::Index => Coord::getitem(slf, &indexer, limit)?,
        };
        Ok((out, indexer))
    }

    /// `order` by converted values (`edge::order_values`), or by samples.
    /// The coordinate is None where numpy indexes the labels.
    fn ordered_by<'py>(
        slf: &Bound<'py, Self>,
        array: &Bound<'py, PyAny>,
        relative: bool,
        samples: bool,
        limit: usize,
    ) -> PyResult<(Option<Py<PyAny>>, Bound<'py, PyAny>)> {
        let py = slf.py();
        let coord = &slf.get().inner;
        if coord.is_blank() && (relative || !samples) {
            return Err(to_py(py, Error::coord(select::BLANK_QUERY), None));
        }
        let np = numpy(py)?;
        if samples {
            let kind: String = array.getattr("dtype")?.getattr("kind")?.extract()?;
            // numpy counts timedeltas as integers, but refuses them as indices
            if kind != "i" && kind != "u" && kind != "m" {
                let msg = "Using an array input for select with samples requires integer dtype.";
                return Err(to_py(py, Error::coord(msg), None));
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
            return Coord::ordered(slf, Some(array.clone()), positions_in(array)?, limit);
        }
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
                    if let Err(e) = select::order_values(coord, &values, None) {
                        return Err(to_py(py, e, Some(slf.as_any())));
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
        Coord::ordered(slf, None, inds, limit)
    }

    /// `empty(axes)`: a blank of the dtype with those axes zeroed.
    fn emptied(slf: &Bound<'_, Self>, axes: Option<Vec<usize>>) -> PyResult<Coord> {
        let out = Coord::call(slf, |c| index::empty(c, axes.as_deref()))?;
        Ok(Coord::new(out))
    }

    /// What each run needs converted: `("blank", start, stop)`,
    /// `("labels", array)` or `("grid", first label, step)`.
    fn unit_plan<'py>(slf: &Bound<'py, Self>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let py = slf.py();
        let coord = &slf.get().inner;
        let pieces = engine(py, Some(slf.as_any()), coord.size(), || units::plan(coord))?;
        let opt = |x: Option<Num>| -> PyResult<Bound<'py, PyAny>> {
            x.map_or_else(
                || Ok(py.None().into_bound(py)),
                |v| Ok(num_out(py, v)?.into_bound(py)),
            )
        };
        let mut out = vec![];
        for piece in pieces {
            let parts = match piece {
                units::Piece::Blank(a, b) => vec![obj(py, "blank")?, opt(a)?, opt(b)?],
                units::Piece::Labels(values) => {
                    let n = values.len();
                    vec![
                        obj(py, "labels")?,
                        column_out(py, &values, &coord.dtype, &[n])?,
                    ]
                }
                units::Piece::Grid(start, step, _) => vec![
                    obj(py, "grid")?,
                    num_out(py, start)?.into_bound(py),
                    num_out(py, step)?.into_bound(py),
                ],
            };
            out.push(PyTuple::new(py, parts)?.into_any());
        }
        Ok(out)
    }

    /// The coordinate rebuilt from its converted runs (see `unit_plan`).
    fn unit_rebuild(
        slf: &Bound<'_, Self>,
        pieces: Vec<Bound<'_, PyAny>>,
        units_to: Option<Arc<str>>,
        step: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Coord> {
        let mut converted = vec![];
        for piece in pieces {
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
        let out = engine(slf.py(), Some(slf.as_any()), coord.size(), || {
            units::rebuild(coord, converted, units_to, step)
        })?;
        Ok(Coord::new(out))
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
                obj(py, index)?,
                num_out(py, before)?.into_bound(py),
                num_out(py, after)?.into_bound(py),
                expected,
            ];
            out.push(PyTuple::new(py, parts)?);
        }
        PyList::new(py, out)
    }

    /// The fields a summary is built from.
    fn summary_fields<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        let py = slf.py();
        let limit = max_index_runs(py)?;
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
            let record = python!(py, "dascore.utils.gaps", "RunRecord")?;
            let mut rows = vec![];
            for (count, low, high, step) in records {
                rows.push(record.call1((
                    count,
                    num_out(py, low)?,
                    num_out(py, high)?,
                    opt(step)?,
                ))?);
            }
            out.set_item("runs", PyTuple::new(py, rows)?)?;
        }
        if let Some((num, den, offset)) = s.terms {
            out.set_item("step_numerator", num)?;
            out.set_item("step_denominator", den)?;
            out.set_item("origin_offset", offset)?;
        }
        Ok(out)
    }

    /// The engine coordinate of another numeric coordinate, daso3's or
    /// dascore's.
    fn other<'py>(other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Coord>> {
        if let Ok(c) = other.cast::<Coord>() {
            return Ok(c.clone());
        }
        Ok(view::from_dascore(other)?.cast_into::<Coord>()?)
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
            return Err(to_py(shape.py(), Error::coord(msg), None));
        }
        out.push(value as usize);
    }
    Ok(out)
}

/// The dascore API page of a coordinate member, for docstrings.
macro_rules! doc_url {
    ($name:literal) => {
        concat!(
            "See <https://dascore.org/api/dascore/core/coords/NumericCoord/",
            $name,
            ".html>."
        )
    };
}

#[pymethods]
impl Coord {
    /// The labels, as a read-only array.
    #[doc = doc_url!("values")]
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
            let labels = engine(py, Some(slf.as_any()), coord.size(), || {
                coord.labels().cloned()
            })?;
            // a blank's nulls are numpy's own scalars; only floats take the order
            let mut dtype = coord.dtype.clone();
            dtype.big_endian &= !coord.is_blank() || dtype.dtype.is_float();
            Ok(column_out(py, &labels, &dtype, &coord.shape)?.unbind())
        })?;
        Ok(out.clone_ref(py))
    }

    /// The labels; an alias of `values`.
    #[getter]
    fn data(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        Coord::values(slf)
    }

    /// The units, as a quantity, or None.
    #[doc = doc_url!("units")]
    #[getter]
    fn units(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let out = self.units.get_or_try_init(py, || {
            edge::quantity(py, self.inner.units.as_deref()).map(Bound::unbind)
        })?;
        Ok(out.clone_ref(py))
    }

    /// The units as a string, or None.
    #[getter]
    fn unit_str(&self) -> Option<String> {
        self.inner.units.as_deref().map(str::to_string)
    }

    /// The step of one grid (or a blank's stated step), else None.
    #[doc = doc_url!("step")]
    #[getter]
    fn step(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        if let Some(stated) = self.inner.fraction_step {
            return step_out(py, stated).map(Some);
        }
        self.inner.step.map(|s| num_out(py, s)).transpose()
    }

    /// The labels' dtype.
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        dtype_out(py, &self.inner.dtype)
    }

    /// The labels' shape.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.shape)
    }

    /// The number of dimensions.
    #[getter]
    fn ndim(&self) -> usize {
        self.inner.ndim()
    }

    /// The number of labels.
    #[getter]
    fn size(&self) -> usize {
        self.inner.size()
    }

    /// Whether the coordinate is one grid.
    #[getter]
    fn evenly_sampled(&self) -> bool {
        self.inner.evenly_sampled()
    }

    /// Whether the labels ascend.
    #[getter]
    fn sorted(slf: &Bound<'_, Self>) -> PyResult<bool> {
        Coord::call(slf, |c| c.sorted())
    }

    /// Whether the labels descend.
    #[getter]
    fn reverse_sorted(slf: &Bound<'_, Self>) -> PyResult<bool> {
        Coord::call(slf, |c| c.reverse_sorted())
    }

    /// Whether the coordinate is empty or 0-d: a Python bool for a 0-d
    /// shape, else the numpy bool `np.prod(shape) == 0` gives.
    #[getter]
    fn degenerate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let out = self.inner.degenerate();
        if self.inner.shape.is_empty() {
            return Ok(obj(py, out)?.unbind());
        }
        num_out(py, Num::Bool(out))
    }

    /// The exact spacing in coordinate units (seconds for time), or None.
    #[doc = doc_url!("step_exact")]
    #[getter]
    fn step_exact(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner.step_exact().map(|f| frac_out(py, f)).transpose()
    }

    /// How many runs the coordinate holds.
    #[getter]
    fn runs_count(&self) -> usize {
        self.inner.runs_count()
    }

    /// Each run as a coordinate of its own, in order.
    #[doc = doc_url!("segments")]
    #[getter]
    fn segments<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let coord = &slf.get().inner;
        if coord.runs_count() == 1 {
            return PyTuple::new(py, [Coord::new(coord.clone())]);
        }
        let parts = engine(py, Some(slf.as_any()), coord.size(), || coord.segments())?;
        PyTuple::new(py, parts.into_iter().map(|c| Coord::new(Arc::new(c))))
    }

    /// The id of the labels the coordinate holds.
    #[doc = doc_url!("data_id")]
    #[getter]
    fn data_id(slf: &Bound<'_, Self>) -> PyResult<String> {
        Coord::call(slf, |c| c.data_id())
    }

    /// The runs, as dascore's `Grid`, `Labels` and `Blank`.
    #[getter]
    fn runs<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let out = slf.get().runs.get_or_try_init(py, || {
            view::runs_out(py, &slf.get().inner).map(Bound::unbind)
        })?;
        Ok(out.bind(py).clone())
    }

    /// The arrays the stored runs read, by id.
    #[getter]
    fn sources<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        view::sources_out(py, &self.inner)
    }

    #[getter]
    fn _grid<'py>(slf: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyAny>>> {
        if !slf.get().inner.evenly_sampled() {
            return Ok(None);
        }
        Coord::runs(slf)?.get_item(0).map(Some)
    }

    #[getter]
    fn _partial(&self) -> bool {
        self.inner.is_blank()
    }

    /// A coordinate holding these labels exactly, as one stored run.
    #[doc = doc_url!("from_labels")]
    #[staticmethod]
    #[pyo3(signature = (values, units=None))]
    fn from_labels(
        py: Python<'_>,
        values: &Bound<'_, PyAny>,
        units: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Coord> {
        let store = store_copy(&numpy(py)?.getattr("asarray")?.call1((values,))?)?;
        let units = units.map(edge::units).transpose()?.flatten();
        let out = engine(py, None, store.size(), || {
            NumericCoord::from_labels(store, units)
        })?;
        Ok(Coord::new(Arc::new(out)))
    }

    /// The least label.
    fn min(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let value = Coord::call(slf, |c| c.min())?;
        num_out(slf.py(), value)
    }

    /// The greatest label.
    fn max(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let value = Coord::call(slf, |c| c.max())?;
        num_out(slf.py(), value)
    }

    /// The coordinate with its length changed at the end.
    #[doc = doc_url!("change_length")]
    fn change_length(slf: &Bound<'_, Self>, length: i128) -> PyResult<Py<PyAny>> {
        let out = Coord::call(slf, |c| change::change_length(c, length))?;
        Coord::public(slf, out)
    }

    fn __getitem__(slf: &Bound<'_, Self>, item: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let out = Coord::getitem(slf, item, max_index_runs(slf.py())?)?;
        Coord::taken(slf, out, item)
    }

    /// Index the coordinate; a slice keeps the runs, as `coord[slice]` does.
    #[doc = doc_url!("index")]
    #[pyo3(signature = (indexer, axis=None))]
    fn index(
        slf: &Bound<'_, Self>,
        indexer: &Bound<'_, PyAny>,
        axis: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        index_coord(slf.as_any(), indexer, axis)
    }

    /// Select by values, ranges or samples: the coordinate and the indexer
    /// for the data.
    #[doc = doc_url!("select")]
    #[pyo3(signature = (args, relative=Truth(false), samples=Truth(false)))]
    fn select<'py>(
        slf: &Bound<'py, Self>,
        args: &Bound<'py, PyAny>,
        relative: Truth,
        samples: Truth,
    ) -> PyResult<(Py<PyAny>, Bound<'py, PyAny>)> {
        let relative = relative.0;
        let samples = samples.0;
        let query = edge::selection(slf.as_any(), args, relative, samples)?;
        let limit = max_index_runs(slf.py())?;
        let (out, indexer) = Coord::selected(slf, &query, relative, samples, limit)?;
        Ok((Coord::taken(slf, out, &indexer)?, indexer))
    }

    /// Order by values or samples: the coordinate and the indexer.
    #[doc = doc_url!("order")]
    #[pyo3(signature = (array, relative=Truth(false), samples=Truth(false)))]
    fn order<'py>(
        slf: &Bound<'py, Self>,
        array: &Bound<'py, PyAny>,
        relative: Truth,
        samples: Truth,
    ) -> PyResult<(Py<PyAny>, Bound<'py, PyAny>)> {
        let relative = relative.0;
        let samples = samples.0;
        let array = edge::order_values(slf.as_any(), array, relative, samples)?;
        let limit = max_index_runs(slf.py())?;
        let (out, indexer) = Coord::ordered_by(slf, &array, relative, samples, limit)?;
        Ok((Coord::taken(slf, out, &indexer)?, indexer))
    }

    /// The coordinate emptied, along all axes or those given.
    #[doc = doc_url!("empty")]
    #[pyo3(signature = (axes=None))]
    fn empty(slf: &Bound<'_, Self>, axes: Option<&Bound<'_, PyAny>>) -> PyResult<Coord> {
        let axes = match axes.filter(|a| !a.is_none()) {
            Some(a) => Some(
                numpy(slf.py())?
                    .getattr("atleast_1d")?
                    .call1((a,))?
                    .call_method0("tolist")?
                    .extract()?,
            ),
            None => None,
        };
        Coord::emptied(slf, axes)
    }

    /// The coordinate with some parts updated.
    #[doc = doc_url!("update")]
    #[pyo3(signature = (**kwargs))]
    fn update(slf: &Bound<'_, Self>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let changed = edge::changed(slf.as_any(), &kwargs)?;
        let all = request_in(&kwargs, Some(slf.as_any()), false)?;
        let limits = request_in(&changed, Some(slf.as_any()), true)?;
        let convert = !slf.get().inner.is_blank() && matches!(limits.units, Some(Some(_)));
        let samples = slf.get().inner.size() + samples_of(&all);
        let coord = &slf.get().inner;
        let made = engine(py, Some(slf.as_any()), samples, || {
            request::update(coord, &all, &limits)
        })?;
        let out = made_out(py, Some(slf), made)?;
        if convert {
            return Ok(out
                .bind(py)
                .call_method1("convert_units", (changed.get_item("units")?,))?
                .unbind());
        }
        Ok(out)
    }

    /// The coordinate with its limits or sampling updated.
    #[doc = doc_url!("update_limits")]
    #[pyo3(signature = (min=None, max=None, step=None, **kwargs))]
    fn update_limits<'py>(
        slf: &Bound<'py, Self>,
        min: Option<&Bound<'py, PyAny>>,
        max: Option<&Bound<'py, PyAny>>,
        step: Option<&Bound<'py, PyAny>>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let given = PyDict::new(py);
        given.set_item("min", min)?;
        given.set_item("max", max)?;
        given.set_item("step", step)?;
        let limits = request_in(&given, Some(slf.as_any()), true)?;
        let kw = request_in(
            &kwargs.cloned().unwrap_or_else(|| PyDict::new(py)),
            Some(slf.as_any()),
            false,
        )?;
        let made = Coord::call(slf, |c| request::update_limits(c, &limits, &kw))?;
        made_out(py, Some(slf), made)
    }

    /// A coordinate like this one, the runs kept unless the labels change.
    #[doc = doc_url!("new")]
    #[pyo3(name = "new", signature = (**kwargs))]
    fn renew<'py>(
        slf: &Bound<'py, Self>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let kw = request_in(
            &kwargs.cloned().unwrap_or_else(|| PyDict::new(py)),
            Some(slf.as_any()),
            false,
        )?;
        let samples = slf.get().inner.size() + samples_of(&kw);
        let coord = &slf.get().inner;
        let made = engine(py, Some(slf.as_any()), samples, || request::new(coord, &kw))?;
        made_out(py, Some(slf), made)
    }

    fn _shifted(slf: &Bound<'_, Self>, delta: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let delta = num_in(delta)?;
        let out = Coord::call(slf, |c| change::shifted(c, delta))?;
        Coord::public(slf, out)
    }

    /// The coordinate snapped to an evenly sampled grid.
    #[doc = doc_url!("snap")]
    #[pyo3(signature = (step=None, max_shift=None, warn=Truth(false)))]
    fn snap(
        slf: &Bound<'_, Self>,
        step: Option<&Bound<'_, PyAny>>,
        max_shift: Option<&Bound<'_, PyAny>>,
        warn: Truth,
    ) -> PyResult<Py<PyAny>> {
        let warn = warn.0;
        let py = slf.py();
        let mut step = step.filter(|s| !s.is_none()).cloned();
        if let Some(given) = &step {
            let delta = python!(py, "dascore.utils.time", "is_timedelta64")?
                .call1((given,))?
                .is_truthy()?;
            if time_like(&Coord::dtype(slf.get(), py)?)? && !delta {
                step = Some(python!(py, "dascore.utils.time", "to_timedelta64")?.call1((given,))?);
            }
        }
        let (step, max_shift) = (opt_num(step.as_ref())?, opt_num(max_shift)?);
        let limit = max_index_runs(py)?;
        let out = Coord::call(slf, |c| change::snap(c, step, max_shift, warn, limit))?;
        Coord::public(slf, out)
    }

    /// The coordinate sorted, and the indexer that sorts the data.
    #[doc = doc_url!("sort")]
    #[pyo3(signature = (reverse=Truth(false)))]
    fn sort<'py>(
        slf: &Bound<'py, Self>,
        reverse: Truth,
    ) -> PyResult<(Py<PyAny>, Bound<'py, PyAny>)> {
        let reverse = reverse.0;
        let py = slf.py();
        // the argsort numpy gives unordered labels, which the engine follows
        let (argsort, sorted) =
            if slf.get().inner.is_blank() || Coord::call(slf, |c| c.direction())? != 0 {
                (py.None().into_bound(py), None)
            } else {
                let labels = Coord::values(slf)?.into_bound(py);
                let step = if reverse { -1 } else { 1 };
                let slice = py
                    .get_type::<PySlice>()
                    .call1((py.None(), py.None(), step))?;
                let argsort = numpy(py)?
                    .getattr("argsort")?
                    .call1((&labels,))?
                    .get_item(slice)?;
                let sorted = store_copy(&labels.get_item(&argsort)?)?;
                (argsort, Some(sorted))
            };
        let limit = max_index_runs(py)?;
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
            Sorted::Argsort => argsort,
        };
        Ok((Coord::public(slf, out)?, indexer))
    }

    /// Align this coordinate to another: each one and each indexer.
    #[doc = doc_url!("align_to")]
    fn align_to<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Alignment<'py>> {
        let py = slf.py();
        let other = Coord::other(other)?;
        let argsort = |c: &Bound<'py, Coord>| -> PyResult<Option<Vec<i64>>> {
            if Coord::call(c, |x| x.direction())? != 0 {
                return Ok(None);
            }
            let sorted = numpy(py)?.getattr("argsort")?.call1((Coord::values(c)?,))?;
            positions_in(&sorted).map(Some)
        };
        let sorts = (argsort(slf)?, argsort(&other)?);
        let limit = max_index_runs(py)?;
        let (one, two, first, second) = Coord::aligned(slf, &other, sorts, limit)?;
        let two = Coord::taken(&other, two, &second)?;
        Ok((Coord::taken(slf, one, &first)?, two, first, second))
    }

    /// The coordinate reduced: emptied, squeezed, or aggregated.
    #[doc = doc_url!("reduce_coord")]
    #[pyo3(signature = (dim_reduce=Maybe::Omitted))]
    fn reduce_coord(slf: &Bound<'_, Self>, dim_reduce: Maybe<'_>) -> PyResult<Option<Py<PyAny>>> {
        let py = slf.py();
        let dim_reduce = &dim_reduce.or(obj(py, "empty")?);
        let how = match edge::reduced(slf.as_any(), dim_reduce)? {
            Some(values) => Reduce::Values(store_copy(&values)?),
            None if dim_reduce.extract::<String>().is_ok_and(|x| x == "empty") => Reduce::Empty,
            None => Reduce::Squeeze,
        };
        let limit = max_index_runs(py)?;
        let made = Coord::call(slf, |c| request::reduce(c, how, limit))?;
        made.map(|m| made_out(py, Some(slf), m)).transpose()
    }

    /// The coordinate with these units set, not converted.
    #[doc = doc_url!("set_units")]
    fn set_units(slf: &Bound<'_, Self>, units: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        if edge::units_match(Coord::units(slf.get(), py)?.bind(py), units)? {
            return Ok(slf.clone().unbind().into_any());
        }
        let units = edge::units(units)?;
        let out = Coord::call(slf, |c| change::with_units(c, units))?;
        Ok(Py::new(py, Coord::new(out))?.into_any())
    }

    /// The coordinate converted to these units (set where it has none).
    #[doc = doc_url!("convert_units")]
    fn convert_units(slf: &Bound<'_, Self>, units: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let own = Coord::units(slf.get(), py)?.into_bound(py);
        let dtype = Coord::dtype(slf.get(), py)?;
        if edge::units_match(&own, units)? || time_like(&dtype)? {
            return Ok(slf.clone().unbind().into_any());
        }
        if own.is_none() {
            return Coord::set_units(slf, units);
        }
        let pieces = Coord::unit_plan(slf)?
            .iter()
            .map(|piece| edge::converted(piece, units, &own))
            .collect::<PyResult<Vec<_>>>()?;
        let step = match Coord::step(slf.get(), py)? {
            Some(s) => Some(edge::converted_step(s.bind(py), units, &own)?),
            None => None,
        };
        let out = Coord::unit_rebuild(slf, pieces, edge::units(units)?, step.as_ref())?;
        Ok(Py::new(py, out)?.into_any())
    }

    /// The coordinate in its simplest units.
    #[doc = doc_url!("simplify_units")]
    fn simplify_units(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let units = Coord::units(slf.get(), py)?;
        let factored = call_kw(
            python!(py, "dascore.units", "get_factor_and_unit")?,
            (units,),
            &[("simplify", obj(py, true)?)],
        )?;
        Coord::convert_units(slf, &factored.get_item(1)?)
    }

    /// The coordinate's range as one scalar.
    #[doc = doc_url!("coord_range")]
    #[pyo3(signature = (extend=Truth(true)))]
    fn coord_range(slf: &Bound<'_, Self>, extend: Truth) -> PyResult<Py<PyAny>> {
        let extend = extend.0;
        let out = Coord::call(slf, |c| query::coord_range(c, extend))?;
        num_out(slf.py(), out)
    }

    /// The number of samples a value spans.
    #[doc = doc_url!("get_sample_count")]
    #[pyo3(signature = (value, samples=Truth(false), enforce_lt_coord=Truth(false)))]
    fn get_sample_count(
        slf: &Bound<'_, Self>,
        value: &Bound<'_, PyAny>,
        samples: Truth,
        enforce_lt_coord: Truth,
    ) -> PyResult<i128> {
        let samples = samples.0;
        let enforce_lt_coord = enforce_lt_coord.0;
        let py = slf.py();
        let coord = &slf.get().inner;
        let inputs = [value.clone()];
        if samples {
            let ok = crate::request::is_int(value)?;
            if !ok && coord.ndim() == 1 && coord.evenly_sampled() {
                let msg = "When samples==True values must be integers.";
                return Err(to_py(py, Error::parameter(msg), None));
            }
            let n: i128 = if ok {
                value.call_method0("__index__")?.extract()?
            } else {
                0
            };
            return engine_with(py, Some(slf.as_any()), &inputs, coord.size(), || {
                query::sample_count_of_samples(coord, n, enforce_lt_coord)
            });
        }
        let bound = bound_of(&edge::bound(slf.as_any(), value, true)?)?;
        engine_with(py, Some(slf.as_any()), &inputs, coord.size(), || {
            query::sample_count(coord, bound, enforce_lt_coord)
        })
    }

    /// The index a value would have in the coordinate.
    #[doc = doc_url!("get_next_index")]
    #[pyo3(signature = (value, samples=Truth(false), allow_out_of_bounds=Truth(false), relative=Truth(false)))]
    fn get_next_index<'py>(
        slf: &Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
        samples: Truth,
        allow_out_of_bounds: Truth,
        relative: Truth,
    ) -> PyResult<Bound<'py, PyAny>> {
        let samples = samples.0;
        let allow_out_of_bounds = allow_out_of_bounds.0;
        let relative = relative.0;
        let py = slf.py();
        let query = edge::next_values(slf.as_any(), value, samples, relative)?;
        if !Coord::call(slf, |c| c.sorted())? {
            let msg = "Coords must be sorted to use get_next_index, {} is not.";
            let error = Error::new(Kind::Coord, msg, vec![Arg::This]);
            return Err(to_py(py, error, Some(slf.as_any())));
        }
        let allow = allow_out_of_bounds;
        let out = if samples {
            let positions = query::Next::Samples(positions_in(&query)?);
            Coord::call(slf, |c| query::next_index(c, positions, allow, relative))?
        } else if query.is_instance_of::<PyTuple>() {
            // a percent of the range: relative, resolved by the engine
            let magnitudes = column_in(&query.get_item(1)?)?.f64_values();
            Coord::call(slf, |c| {
                let mut values = vec![];
                for m in magnitudes {
                    values.extend(select::compatible(c, Bound_::Percent(m), true)?);
                }
                query::next_index(c, query::Next::Values(values), allow, false)
            })?
        } else {
            let values = query::Next::Values(column_in(&query)?.nums().collect());
            Coord::call(slf, |c| query::next_index(c, values, allow, relative))?
        };
        let n = out.len();
        let out = column_out(
            py,
            &Column::i64s(out),
            &CoordDType::native(DType::I64),
            &[n],
        )?;
        if value.is_instance(python!(py, "collections.abc", "Sized")?)? {
            return Ok(out);
        }
        out.get_item(0)
    }

    /// Whether another coordinate is approximately equal.
    #[doc = doc_url!("approx_equal")]
    fn approx_equal(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        if slf.is(other) {
            return Ok(obj(py, true)?.unbind());
        }
        let other = Coord::other(other)?;
        let other = &other.get().inner;
        let (out, numpy) = Coord::call(slf, |c| query::approx_equal(c, other))?;
        if numpy {
            return num_out(py, Num::Bool(out));
        }
        Ok(obj(py, out)?.unbind())
    }

    /// A frame of the coordinate's discontinuities.
    #[doc = doc_url!("get_discontinuities")]
    #[pyo3(signature = (kind=Maybe::Omitted, tolerance=None))]
    fn get_discontinuities<'py>(
        slf: &Bound<'py, Self>,
        kind: Maybe<'py>,
        tolerance: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let kind = &kind.or(obj(py, "all")?);
        let known = kind
            .extract::<String>()
            .is_ok_and(|k| k == "all" || k == "gaps");
        if !known {
            let msg = format!("kind must be 'all' or 'gaps', got {}", kind.repr()?);
            return Err(to_py(py, Error::parameter(msg), None));
        }
        let tolerance = Coord::_gap_tolerance(slf, tolerance)?;
        python!(py, "dascore.core.coords", "_discontinuity_frame")?.call1((
            Coord::seams(slf)?,
            kind,
            tolerance,
        ))
    }

    fn _gap_tolerance<'py>(
        slf: &Bound<'py, Self>,
        tolerance: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let base = python!(slf.py(), "dascore.core.coords", "BaseCoord")?;
        base.getattr("_gap_tolerance")?.call1((slf, tolerance))
    }

    /// The coordinate's summary.
    #[doc = doc_url!("to_summary")]
    #[pyo3(signature = (dims=Maybe::Omitted))]
    fn to_summary<'py>(slf: &Bound<'py, Self>, dims: Maybe<'py>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let fields = Coord::summary_fields(slf)?;
        fields.set_item("dtype", Coord::dtype(slf.get(), py)?)?;
        fields.set_item("units", Coord::units(slf.get(), py)?)?;
        let runs = fields.get_item("runs")?;
        if runs.is_some() {
            fields.del_item("runs")?;
        }
        fields.set_item("dims", dims.or(PyTuple::empty(py).into_any()))?;
        python!(py, "dascore.core.coords", "_cast_summary_values")?.call1((&fields,))?;
        let dims = python!(py, "builtins", "tuple")?.call1((fields.get_item("dims")?,))?;
        fields.set_item("dims", dims)?;
        if let Some(runs) = runs {
            fields.set_item("runs", runs)?;
        }
        python!(py, "daso3.core._summary", "CoordSummary")?.call_method(
            "model_construct",
            (),
            Some(&fields),
        )
    }

    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let theirs = other.is_instance(python!(py, "dascore.core.coords", "NumericCoord")?)?;
        if other.cast::<Coord>().is_ok() || theirs {
            let other = Coord::other(other)?;
            let other = &other.get().inner;
            return Ok(obj(py, Coord::call(slf, |c| query::equal(c, other))?)?.unbind());
        }
        let mapping = other.is_instance(python!(py, "collections.abc", "Mapping")?)?;
        let coord = other.cast::<crate::string::StringCoord>().is_ok()
            || other.is_instance(python!(py, "dascore.core.coords", "BaseCoord")?)?;
        if mapping || coord {
            return Ok(obj(py, false)?.unbind());
        }
        Ok(py.NotImplemented())
    }

    fn __hash__(&self) -> PyResult<isize> {
        Err(PyTypeError::new_err(
            "Coordinates are not hashable; use `data_id` for stable IDs.",
        ))
    }

    #[pyo3(signature = (*args, **kwargs))]
    fn _get_compatible_value<'py>(
        slf: &Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        base_method(
            slf.as_any(),
            "BaseCoord",
            "_get_compatible_value",
            args,
            kwargs,
        )
    }

    #[pyo3(signature = (*args, **kwargs))]
    fn _get_relative_values<'py>(
        slf: &Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        base_method(
            slf.as_any(),
            "BaseCoord",
            "_get_relative_values",
            args,
            kwargs,
        )
    }

    fn _get_index_values<'py>(
        slf: &Bound<'py, Self>,
        indices: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let np = numpy(py)?;
        let flat: Vec<i64> = np
            .getattr("ravel")?
            .call1((indices,))?
            .call_method0("tolist")?
            .extract()?;
        let coord = &slf.get().inner;
        let values = engine(py, Some(slf.as_any()), coord.size(), || {
            coord.index_values(&flat)
        })?;
        let out = column_out(py, &values, &coord.dtype, &[flat.len()])?;
        out.call_method1("reshape", (np.getattr("shape")?.call1((indices,))?,))
    }

    /// The index a value (or each of an array of them) would occupy; None
    /// for a scalar past the coordinate in the direction asked.
    #[pyo3(signature = (value, forward=Truth(true)))]
    fn _get_index<'py>(
        slf: &Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
        forward: Truth,
    ) -> PyResult<Bound<'py, PyAny>> {
        let forward = forward.0;
        let py = slf.py();
        let args = PyTuple::new(py, [value])?;
        let mut value = Coord::_get_compatible_value(slf, &args, None)?;
        if value.is_none() {
            return Ok(value);
        }
        let np = numpy(py)?;
        let array = value.is_instance(np.getattr("ndarray")?.as_any())?;
        if array && value.getattr("ndim")?.extract::<usize>()? == 0 {
            value = value.get_item(PyTuple::empty(py))?;
        }
        if value.is_instance(python!(py, "collections.abc", "Sized")?)? {
            let values: Vec<Num> = column_in(&value)?.nums().collect();
            let out = Coord::call(slf, |c| match c.grid() {
                None => select::searched_index(c, &values, forward),
                Some(_) => values
                    .iter()
                    .map(|v| select::index_many(c, *v, forward))
                    .collect(),
            })?;
            let n = out.len();
            return column_out(
                py,
                &Column::i64s(out),
                &CoordDType::native(DType::I64),
                &[n],
            );
        }
        let value = num_in(&value)?;
        // stored labels answer by search, with no end checks, as dascore's do
        let out = Coord::call(slf, |c| match c.grid() {
            None => select::searched_index(c, &[value], forward).map(|v| Some(v[0] as i128)),
            Some(_) => select::get_index(c, Some(value), forward),
        })?;
        obj(py, out.map(|i| i as i64))
    }

    /// The first sample of each run.
    fn _run_offsets<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let offsets: Vec<i64> = slf
            .get()
            .inner
            .offsets()
            .iter()
            .map(|&x| x as i64)
            .collect();
        let n = offsets.len();
        let column = Column::i64s(offsets);
        column_out(slf.py(), &column, &CoordDType::native(DType::I64), &[n])
    }

    /// The labels of one run (one of `runs`, or a grid like them), at these
    /// indices or all of them.
    #[pyo3(signature = (run, indices=None))]
    fn _run_labels<'py>(
        slf: &Bound<'py, Self>,
        run: &Bound<'py, PyAny>,
        indices: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let dtype = slf.get().dtype(py)?;
        if run.is_instance(python!(py, "dascore.core.coords", "Labels")?)? {
            let sources = slf.get().sources(py)?;
            let values =
                python!(py, "dascore.core.coords", "_source")?.call1((sources, run, dtype))?;
            return match indices.filter(|i| !i.is_none()) {
                Some(i) => values.get_item(i),
                None => Ok(values),
            };
        }
        let indices = match indices.filter(|i| !i.is_none()) {
            Some(i) => i.clone(),
            None => numpy(py)?
                .getattr("arange")?
                .call1((run.getattr("count")?,))?,
        };
        run.call_method1("labels", (indices, dtype))
    }

    /// The coordinate holding the samples a range of positions names.
    fn _slice_runs(slf: &Bound<'_, Self>, indices: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let span = index::Span {
            start: indices.getattr("start")?.extract()?,
            stop: indices.getattr("stop")?.extract()?,
            step: indices.getattr("step")?.extract()?,
        };
        let out = Coord::call(slf, |c| index::slice_runs(c, span))?;
        Coord::public(slf, out)
    }

    fn __len__(slf: &Bound<'_, Self>) -> PyResult<usize> {
        Coord::call(slf, |c| c.len())
    }

    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__(
        slf: &Bound<'_, Self>,
        dtype: Option<&Bound<'_, PyAny>>,
        copy: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let _ = (dtype, copy);
        Coord::values(slf)
    }

    fn __rich__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        Coord::twin(slf)?.call_method0("__rich__")
    }

    fn __str__(slf: &Bound<'_, Self>) -> PyResult<String> {
        Ok(Coord::__rich__(slf)?.str()?.to_string())
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        Coord::__str__(slf)
    }

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        let py = slf.py();
        let rebuild = py.import("daso3._engine")?.getattr("coord_new")?;
        let this = slf.get();
        let state = [
            Coord::runs(slf)?.into_any(),
            Coord::sources(this, py)?.into_any(),
            Coord::dtype(this, py)?,
            obj(py, Coord::unit_str(this))?,
            obj(py, Coord::step(this, py)?)?,
        ];
        Ok((rebuild, PyTuple::new(py, state)?))
    }

    /// A coordinate of these runs with this one's metadata.
    #[pyo3(signature = (runs, dtype=None))]
    fn _with_runs(
        slf: &Bound<'_, Self>,
        runs: &Bound<'_, PyAny>,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Coord> {
        let sources = Coord::sources(slf.get(), slf.py())?;
        let runs = view::runs_in(runs, sources.as_any())?;
        let dtype = dtype
            .filter(|d| !d.is_none())
            .map(crate::convert::dtype_in)
            .transpose()?;
        let out = Coord::call(slf, |c| c.with_runs(runs, dtype))?;
        Ok(Coord::new(Arc::new(out)))
    }

    fn _identity(slf: &Bound<'_, Self>) -> PyResult<(&'static str, String)> {
        Ok(("coord", Coord::data_id(slf)?))
    }

    /// The coordinate's fields, in dascore's layout.
    #[pyo3(signature = (**kwargs))]
    fn model_dump<'py>(
        slf: &Bound<'py, Self>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Coord::twin(slf)?.call_method("model_dump", (), kwargs)
    }
}

impl Coord {
    /// `align_to` in the engine, with numpy's argsort of unordered labels.
    fn aligned<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, Coord>,
        sorts: (Option<Vec<i64>>, Option<Vec<i64>>),
        limit: usize,
    ) -> PyResult<Aligned<'py>> {
        let py = slf.py();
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
}

/// dascore's `{class}.{name}(coord, *args, **kwargs)`: the generic paths that
/// read only a coordinate's public surface.
pub fn base_method<'py>(
    coord: &Bound<'py, PyAny>,
    class: &str,
    name: &str,
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = coord.py();
    let method = py
        .import("dascore.core.coords")?
        .getattr(class)?
        .getattr(name)?;
    let mut all = vec![coord.clone()];
    all.extend(args.iter());
    method.call(PyTuple::new(py, all)?, kwargs)
}

/// `index(indexer, axis)` of either coordinate: a slice keeps the runs, as
/// `coord[slice]` does; a scalar becomes a coordinate of one label.
pub fn index_coord(
    coord: &Bound<'_, PyAny>,
    indexer: &Bound<'_, PyAny>,
    axis: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let py = coord.py();
    let axis = axis.filter(|a| a.is_truthy().unwrap_or(false));
    if indexer.is_instance_of::<PySlice>() && axis.is_none() {
        return Ok(coord.get_item(indexer)?.unbind());
    }
    let indexer = match axis {
        Some(axis) => {
            let axis: usize = axis.extract()?;
            let ndim: usize = coord.getattr("ndim")?.extract()?;
            if ndim < axis + 1 {
                return Err(pyo3::exceptions::PyAssertionError::new_err(()));
            }
            let all = py.get_type::<PySlice>().call1((py.None(), py.None()))?;
            let parts = (0..ndim).map(|i| {
                if i == axis {
                    indexer.clone()
                } else {
                    all.clone()
                }
            });
            PyTuple::new(py, parts)?.into_any()
        }
        None => indexer.clone(),
    };
    let mut out = coord.get_item(&indexer)?;
    if made_in(&out).is_some() {
        if out.getattr("ndim")?.extract::<usize>()? > 0 {
            return Ok(out.unbind());
        }
        out = out.getattr("values")?.get_item(PyTuple::empty(py))?;
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("data", out)?;
    kwargs.set_item("units", coord.getattr("units")?)?;
    get_coord_with(&kwargs).map(Bound::unbind)
}

/// The keyword arguments `get_coord` takes.
const GET_COORD: [&str; 14] = [
    "data", "values", "start", "min", "stop", "max", "step", "units", "shape", "dtype", "segments",
    "runs", "sources", "snap",
];

/// `get_coord(**kwargs)`, Nones left out; a coordinate given as data comes
/// back as the same object.
pub fn get_coord_with<'py>(kwargs: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyAny>> {
    let py = kwargs.py();
    let given = PyDict::new(py);
    for (key, value) in kwargs.iter() {
        let name: String = key.extract()?;
        if !GET_COORD.contains(&name.as_str()) {
            let msg = format!("get_coord() got an unexpected keyword argument '{name}'");
            return Err(PyTypeError::new_err(msg));
        }
        if !value.is_none() {
            given.set_item(key, value)?;
        }
    }
    let req = request_in(&given, None, false)?;
    let made = engine(py, None, samples_of(&req), || request::get_coord(&req))?;
    if let Some(data) = given.get_item("data")? {
        let same = match (made_in(&data), &made) {
            (Some(Made::Numeric(a)), Made::Numeric(b)) => Arc::ptr_eq(&a, b),
            (Some(Made::Text(a)), Made::Text(b)) => Arc::ptr_eq(&a, b),
            _ => false,
        };
        if same {
            return Ok(data);
        }
    }
    Ok(made_out(py, None, made)?.into_bound(py))
}

/// A coordinate from its inputs: data, values, a range, a shape, segments
/// or runs. See <https://dascore.org/api/dascore/core/coords/get_coord.html>.
#[pyfunction]
#[pyo3(signature = (
    *, data=None, values=None, start=None, min=None, stop=None, max=None, step=None,
    units=None, shape=None, dtype=None, segments=None, runs=None, sources=None, snap=None
))]
#[allow(clippy::too_many_arguments)]
pub fn get_coord<'py>(
    py: Python<'py>,
    data: Option<Bound<'py, PyAny>>,
    values: Option<Bound<'py, PyAny>>,
    start: Option<Bound<'py, PyAny>>,
    min: Option<Bound<'py, PyAny>>,
    stop: Option<Bound<'py, PyAny>>,
    max: Option<Bound<'py, PyAny>>,
    step: Option<Bound<'py, PyAny>>,
    units: Option<Bound<'py, PyAny>>,
    shape: Option<Bound<'py, PyAny>>,
    dtype: Option<Bound<'py, PyAny>>,
    segments: Option<Bound<'py, PyAny>>,
    runs: Option<Bound<'py, PyAny>>,
    sources: Option<Bound<'py, PyAny>>,
    snap: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let kwargs = PyDict::new(py);
    let given = [
        ("data", data),
        ("values", values),
        ("start", start),
        ("min", min),
        ("stop", stop),
        ("max", max),
        ("step", step),
        ("units", units),
        ("shape", shape),
        ("dtype", dtype),
        ("segments", segments),
        ("runs", runs),
        ("sources", sources),
        ("snap", snap),
    ];
    for (key, value) in given {
        if let Some(value) = value {
            kwargs.set_item(key, value)?;
        }
    }
    get_coord_with(&kwargs)
}

/// Monotonic coordinates joined into one, these units set on it.
/// See <https://dascore.org/api/dascore/core/coords/concat_coords.html>.
#[pyfunction]
#[pyo3(signature = (*coords, units=None))]
pub fn concat_coords(
    py: Python<'_>,
    coords: &Bound<'_, PyTuple>,
    units: Option<Bound<'_, PyAny>>,
) -> PyResult<Coord> {
    let units = units.unwrap_or_else(|| py.None().into_bound(py));
    let items = crate::request::items_in(coords.as_any(), &units)?;
    let out = engine(py, None, 0, || request::concat_items(items))?;
    Ok(Coord::new(out))
}

/// A coordinate of these runs exactly, with this metadata (as a pickle
/// gives it back).
#[pyfunction]
#[pyo3(signature = (runs, sources, dtype=None, units=None, step=None))]
pub fn coord_new(
    py: Python<'_>,
    runs: &Bound<'_, PyAny>,
    sources: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    units: Option<String>,
    step: Option<&Bound<'_, PyAny>>,
) -> PyResult<Coord> {
    let runs = view::runs_in(runs, sources)?;
    let dtype = dtype
        .filter(|d| !d.is_none())
        .map(crate::convert::dtype_in)
        .transpose()?;
    let step = crate::convert::step_in(step)?;
    let units = units.map(Arc::from);
    let out = engine(py, None, 0, || {
        NumericCoord::new(runs, dtype, units, step.and_then(|s| s.num()))?.stating(step)
    })?;
    Ok(Coord::new(Arc::new(out)))
}

/// `CoordSummary.to_coord`: the coordinate a summary states.
#[pyfunction]
pub fn summary_coord(py: Python<'_>, summary: &Bound<'_, PyAny>) -> PyResult<Coord> {
    let summary = summary_in(summary)?;
    let out = engine(py, None, 0, || request::summary_coord(&summary))?;
    Ok(Coord::new(out))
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

/// A Python slice of an indexer.
fn slice_out<'py>(py: Python<'py>, s: Slice) -> PyResult<Bound<'py, PyAny>> {
    let end = |x: Option<i64>| -> PyResult<Bound<'py, PyAny>> {
        Ok(match x {
            Some(v) => obj(py, v)?,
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
        python!(value.py(), "operator", "index")?
            .call1((value,))?
            .extract()?,
    ))
}

/// A converted bound (`edge::bound`): None for open, `("%", m)` for a
/// percent of the range, else a value in the coordinate's kind.
fn bound_of(value: &Bound<'_, PyAny>) -> PyResult<Bound_> {
    if value.is_none() {
        return Ok(Bound_::Open);
    }
    if value.is_instance_of::<PyTuple>() {
        return Ok(Bound_::Percent(value.get_item(1)?.extract()?));
    }
    Ok(Bound_::Value(num_in(value)?))
}

/// Converted numbers, as a column of their own dtype.
fn column_in(values: &Bound<'_, PyAny>) -> PyResult<Column> {
    let values = numpy(values.py())?
        .getattr("atleast_1d")?
        .call1((values,))?;
    store_copy(&values)?
        .column()
        .cloned()
        .ok_or_else(|| PyTypeError::new_err("the values to query by are numbers"))
}

/// Integer positions, flattened, as int64.
pub fn positions_in(positions: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let ints = positions
        .call_method1("astype", ("int64",))?
        .call_method0("ravel")?;
    match column_in(&ints)? {
        Column::I64(v) => Ok(v.to_vec()),
        _ => Err(PyValueError::new_err("an int64 array reads as int64")),
    }
}
