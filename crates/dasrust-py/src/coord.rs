//! The numeric coordinate, `dasrust.core.NumericCoord`, with dascore's API.

use std::sync::Arc;

use dasrust_core::coords::Coord as Engine;
use dasrust_core::coords::index::{self, Slice};
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::request::{self, Reduce, Sorted};
use dasrust_core::coords::select::{self, Bound as End, Chosen, Indexer};
use dasrust_core::coords::{change, query, seams, units};
use dasrust_core::error::{Arg, Error, Kind};
use dasrust_core::values::{Column, DType, Num};
use pyo3::PyTraverseError;
use pyo3::exceptions::{PyIndexError, PyNotImplementedError, PyTypeError};
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyInt, PyList, PySlice, PyTuple};

use crate::convert::{
    column_in, column_out, dtype_in, dtype_out, flat_out, frac_out, ints_out, num_in, num_out,
    numpy, opt_num, opt_num_out, positions_in, step_in, step_out, store_array, store_copy,
    store_dtype, window_view,
};
use crate::edge;
use crate::errors::{engine, engine_with, to_py};
use crate::public::{coord_out, engine_of};
use crate::py::{
    Maybe, Truth, along, is_int, max_index_runs, none, obj, slice_all, slice_in, slice_out,
    time_like,
};
use crate::request::{request_in, summary_in};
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

/// A coordinate and the indexer of the data, as select, order and sort
/// give them; the coordinate is None where numpy indexes the labels.
type Taken<'py> = (Option<Py<PyAny>>, Bound<'py, PyAny>);

/// The message a samples query of another dtype raises.
const SAMPLE_INTS: &str = "Using an array input for select with samples requires integer dtype.";

/// A numeric coordinate: grids, stored labels and blanks, held by the
/// engine. See <https://dascore.org/api/dascore/core/coords/NumericCoord.html>.
#[pyclass(frozen, weakref, name = "NumericCoord", module = "dasrust.core")]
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

    /// Whether the labels are Python objects, which dascore's coordinate
    /// orders and reduces through numpy: its twin answers for them.
    fn objects(&self) -> bool {
        matches!(self.inner.num_dtype(), DType::Opaque(o) if o.kind == 'O')
    }

    /// An engine call on this coordinate (see `engine`).
    fn call<T: Send>(
        slf: &Bound<'_, Self>,
        f: impl FnOnce(&Arc<NumericCoord>) -> dasrust_core::error::Result<T> + Send,
    ) -> PyResult<T> {
        let coord = &slf.get().inner;
        engine(slf.py(), Some(slf.as_any()), coord.size(), || f(coord))
    }

    /// The dascore coordinate holding the same runs, built once.
    pub fn twin<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        slf.get().twin.get(slf.py(), || view::numeric_twin(slf))
    }

    /// The object of an engine result: this one where it is the same.
    fn wrap(slf: &Bound<'_, Self>, out: Arc<NumericCoord>) -> PyResult<Py<PyAny>> {
        if Arc::ptr_eq(&out, &slf.get().inner) {
            return Ok(slf.clone().into_any().unbind());
        }
        Ok(Py::new(slf.py(), Coord::new(out))?.into_any())
    }

    /// The object of an engine coordinate of either class: this one where
    /// it is the same.
    fn made(slf: &Bound<'_, Self>, made: Engine) -> PyResult<Py<PyAny>> {
        match made {
            Engine::Numeric(c) => Coord::wrap(slf, c),
            text => coord_out(slf.py(), text),
        }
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
        let reading = crate::units::reading(py, slf.get().inner.units.as_ref());
        kwargs.set_item("units", reading.given(py)?)?;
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
    ) -> PyResult<Taken<'py>> {
        let (start, stop) = match overlap {
            query::Overlap::Positions(inds) => return Coord::ordered(slf, None, inds, limit),
            query::Overlap::Span(start, stop) => (start, stop),
        };
        let py = slf.py();
        let indexer = if start == 0 && stop == Coord::__len__(slf)? as i64 {
            slice_all(py)?
        } else {
            let end = |x: i64| num_out(py, Num::i64(x));
            py.get_type::<PySlice>().call1((end(start)?, end(stop)?))?
        };
        Ok((Coord::getitem(slf, &indexer, limit)?, indexer))
    }

    /// `self[inds]` and `_maybe_array_to_slice(inds)`, as `order` gives
    /// them: the positions as `taken`, or int64 where that is None.
    fn ordered<'py>(
        slf: &Bound<'py, Self>,
        taken: Option<Bound<'py, PyAny>>,
        inds: Vec<i64>,
        limit: usize,
    ) -> PyResult<Taken<'py>> {
        let py = slf.py();
        let taken = match taken {
            Some(t) => t,
            None => ints_out(py, inds.clone())?,
        };
        let out = Coord::getitem(slf, &taken, limit)?;
        let n = Coord::__len__(slf)? as i64;
        // `_maybe_array_to_slice`, in the positions' own type
        let indexer = match select::maybe_slice(inds, n) {
            Indexer::Slice(s) if s == Slice::ALL => slice_out(py, s)?,
            Indexer::Slice(_) => {
                let (first, last) = (taken.get_item(0)?, taken.get_item(-1)?);
                py.get_type::<PySlice>().call1((first, last.add(1)?))?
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
        let wrapped = |out| Coord::wrap(slf, out).map(Some);
        if coord.is_blank() {
            let probe = np
                .getattr("broadcast_to")?
                .call1((false, PyTuple::new(py, &coord.shape)?))?;
            let shape: Vec<usize> = probe.get_item(item)?.getattr("shape")?.extract()?;
            let slice = match item.is_instance_of::<PySlice>() {
                true => Some(slice_in(item, false)?),
                false => None,
            };
            return wrapped(Coord::call(slf, |c| index::blank_index(c, shape, slice))?);
        }
        if coord.ndim() != 1 {
            return Ok(None);
        }
        if item.is_instance_of::<PyInt>() || item.is_instance(&np.getattr("integer")?)? {
            let at: i128 = item.call_method0("__index__")?.extract()?;
            let label = Coord::call(slf, |c| index::label_at(c, at))?;
            return Ok(Some(num_out(py, label)?.unbind()));
        }
        if item.is_instance_of::<PySlice>() {
            let s = slice_in(item, true)?;
            return wrapped(Coord::call(slf, |c| index::sliced(c, s))?);
        }
        let kind_shape = |x: &Bound<'_, PyAny>| -> PyResult<(String, Vec<usize>)> {
            Ok((
                x.getattr("dtype")?.getattr("kind")?.extract()?,
                x.getattr("shape")?.extract()?,
            ))
        };
        let mut indices = np.getattr("asarray")?.call1((item,))?;
        if kind_shape(&indices)? == ("b".to_string(), coord.shape.clone()) {
            indices = np.getattr("flatnonzero")?.call1((indices,))?;
        }
        let (kind, shape) = kind_shape(&indices)?;
        if shape.len() == 1 && shape[0] > 0 && (kind == "i" || kind == "u") {
            let positions = positions_in(&indices)?;
            if let Some(out) = Coord::call(slf, |c| index::take(c, &positions, limit))? {
                return wrapped(out);
            }
        }
        Ok(None)
    }

    /// `select` of a converted query (`edge::selection`): an array, a slice
    /// of samples, or a pair of bounds.
    fn selected<'py>(
        slf: &Bound<'py, Self>,
        query: &Bound<'py, PyAny>,
        relative: bool,
        samples: bool,
        limit: usize,
    ) -> PyResult<Taken<'py>> {
        let py = slf.py();
        let coord = &slf.get().inner;
        let is_array = query.is_instance(&numpy(py)?.getattr("ndarray")?)?;
        if coord.is_blank() && (relative || !samples) && is_array {
            return Err(to_py(py, Error::coord(select::BLANK_QUERY), None));
        }
        if query.is_instance_of::<PySlice>() {
            return Ok((Coord::getitem(slf, query, limit)?, query.clone()));
        }
        let kind: String = match is_array {
            true => query.getattr("dtype")?.getattr("kind")?.extract()?,
            false => String::new(),
        };
        // a bool array selects as it is given
        if kind == "b" && !samples {
            return Ok((Coord::getitem(slf, query, limit)?, query.clone()));
        }
        let chosen = if !is_array {
            let ends = (end_in(&query.get_item(0)?)?, end_in(&query.get_item(1)?)?);
            Coord::call(slf, |c| select::select_range(c, ends, relative, None))?
        } else if samples {
            // numpy counts timedeltas as integers, and isin compares them so
            if !["i", "u", "m"].contains(&kind.as_str()) {
                return Err(to_py(py, Error::coord(SAMPLE_INTS), None));
            }
            let positions = positions_in(query)?;
            Coord::call(slf, |c| select::select_samples(c, &positions))?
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
        };
        let indexer = indexer_out(py, &chosen.1, &coord.shape)?;
        let out = match (chosen.0, &chosen.1) {
            (Chosen::Same, _) => Some(slf.clone().into_any().unbind()),
            (Chosen::Empty, _) => Some(Py::new(py, Coord::emptied(slf, None)?)?.into_any()),
            // the positions a 1-D selection gives, taken as `getitem` takes them
            (Chosen::Index, Indexer::Positions(p)) if coord.ndim() == 1 && !coord.is_blank() => {
                let taken = Coord::call(slf, |c| index::take(c, p, limit))?;
                taken.map(|out| Coord::wrap(slf, out)).transpose()?
            }
            (Chosen::Index, _) => Coord::getitem(slf, &indexer, limit)?,
        };
        Ok((out, indexer))
    }

    /// `order` by converted values (`edge::order_values`), or by samples.
    fn ordered_by<'py>(
        slf: &Bound<'py, Self>,
        array: &Bound<'py, PyAny>,
        relative: bool,
        samples: bool,
        limit: usize,
    ) -> PyResult<Taken<'py>> {
        let py = slf.py();
        let coord = &slf.get().inner;
        if coord.is_blank() && (relative || !samples) {
            return Err(to_py(py, Error::coord(select::BLANK_QUERY), None));
        }
        let np = numpy(py)?;
        if samples {
            let kind: String = array.getattr("dtype")?.getattr("kind")?.extract()?;
            // numpy counts timedeltas as integers, but refuses them as indices
            if !["i", "u", "m"].contains(&kind.as_str()) {
                return Err(to_py(py, Error::coord(SAMPLE_INTS), None));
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
                return Err(PyIndexError::new_err(msg));
            }
            return Coord::ordered(slf, Some(array.clone()), positions_in(array)?, limit);
        }
        // text, which no numeric coordinate holds: nothing to order by, or
        // refused as values it lacks
        let kind: String = array.getattr("dtype")?.getattr("kind")?.extract()?;
        if matches!(kind.as_str(), "U" | "S") {
            let flat = array.call_method0("ravel")?;
            let n = flat.len()?;
            if n == 0 {
                let none = np.getattr("empty")?.call1((0, "int64"))?;
                return Coord::ordered_by(slf, &none, relative, false, limit);
            }
            let mut shown = (0..n.min(3))
                .map(|k| Ok(flat.get_item(k)?.str()?.to_string()))
                .collect::<PyResult<Vec<String>>>()?;
            if n > 3 {
                shown.push("...".into());
            }
            let msg = format!(
                "order got {n} value(s) the coordinate does not hold ({}). Select only values the coordinate holds.",
                shown.join(", ")
            );
            return Err(to_py(py, Error::coord(msg), None));
        }
        let values = column_in(array)?;
        let values = if relative {
            Coord::call(slf, |c| select::relative_values(c, &values))?
        } else {
            values
        };
        let argsort = if Coord::call(slf, |c| c.direction())? == 0 {
            let labels = Coord::values(slf)?.into_bound(py);
            let argsort = np.getattr("argsort")?.call1((&labels,))?;
            if coord.ndim() != 1 {
                // numpy's sort and search of N-d labels refuse as they do in dascore
                let held = np.getattr("isin")?.call1((array, &labels))?;
                let missing = array.get_item(held.call_method0("__invert__")?)?;
                if missing.len()? > 0 {
                    let values = column_in(&missing)?;
                    select::order_values(coord, &values, None)
                        .map_err(|e| to_py(py, e, Some(slf.as_any())))?;
                }
                np.getattr("searchsorted")?
                    .call1((labels.get_item(&argsort)?, array))?;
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
    fn emptied(slf: &Bound<'_, Self>, axes: Option<Vec<i64>>) -> PyResult<Coord> {
        Ok(Coord::new(Coord::call(slf, |c| {
            index::empty(c, axes.as_deref())
        })?))
    }

    /// The `(index, before, after, expected)` rows of every discontinuity.
    fn seams<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        let py = slf.py();
        let rows = Coord::call(slf, |c| seams::seams(c))?;
        let mut out = vec![];
        for (index, before, after, expected) in rows {
            let parts = [
                obj(py, index)?,
                num_out(py, before)?,
                num_out(py, after)?,
                opt_num_out(py, expected)?,
            ];
            out.push(PyTuple::new(py, parts)?);
        }
        PyList::new(py, out)
    }

    /// The fields a summary is built from.
    fn summary_fields<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        let py = slf.py();
        if slf.get().objects() {
            let twin = Coord::twin(slf)?;
            let fields = twin
                .call_method1("_summary_fields", (PyTuple::empty(py),))?
                .cast_into::<PyDict>()?;
            fields.call_method1("update", (twin.call_method0("_summary_update")?,))?;
            return Ok(fields);
        }
        let limit = max_index_runs(py)?;
        let s = Coord::call(slf, |c| dasrust_core::coords::summary::summary(c, limit))?;
        let out = PyDict::new(py);
        out.set_item("min", num_out(py, s.min)?)?;
        out.set_item("max", num_out(py, s.max)?)?;
        out.set_item("step", opt_num_out(py, s.step)?)?;
        out.set_item("len", s.len)?;
        out.set_item("data_id", s.data_id)?;
        out.set_item("run_count", s.run_count)?;
        out.set_item("direction", s.direction)?;
        if let Some(records) = s.runs {
            let record = python!(py, "dascore.extensions", "RunRecord")?;
            let mut rows = vec![];
            for (count, low, high, step) in records {
                rows.push(record.call1((
                    count,
                    num_out(py, low)?,
                    num_out(py, high)?,
                    opt_num_out(py, step)?,
                ))?);
            }
            out.set_item("runs", PyTuple::new(py, rows)?)?;
        }
        if let Some((num, den, offset)) = s.terms {
            out.set_item("step_numerator", num)?;
            out.set_item("step_denominator", den)?;
            out.set_item("origin_offset", offset)?;
        }
        if let Some(t) = s.float {
            out.set_item("grid_origin", t.grid.origin)?;
            out.set_item("grid_step", t.grid.step)?;
            out.set_item("grid_count", t.grid.count)?;
            out.set_item("grid_first", t.first)?;
            out.set_item("grid_stride", t.stride)?;
        }
        Ok(out)
    }

    /// The engine coordinate of another numeric coordinate: dasrust's,
    /// dascore's or another package's registered one; None for a
    /// coordinate of text.
    fn other<'py>(other: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, Coord>>> {
        if let Ok(c) = other.cast::<Coord>() {
            return Ok(Some(c.clone()));
        }
        // what is no coordinate fails where dascore's reading of one fails
        let public = match crate::public::public(other)? {
            Some(coord) => coord,
            None => view::from_dascore(other)?,
        };
        Ok(public.cast_into::<Coord>().ok())
    }

    /// dascore's generic `name(other)`, which compares against a text
    /// coordinate as it compares any two.
    fn generic<'py>(
        slf: &Bound<'py, Self>,
        name: &str,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let args = PyTuple::new(slf.py(), [other])?;
        base_method(
            slf.as_any(),
            python!(slf.py(), "dasrust._borrowed", "_CoordModel")?,
            name,
            &args,
            None,
        )
    }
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
    /// A coordinate of these runs over the arrays their labels window, as
    /// dascore's model builds one from `runs`, `sources`, `dtype`, `units`
    /// and `step`, other fields ignored. See
    /// <https://dascore.org/api/dascore/core/coords/NumericCoord.html>.
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn __new__(py: Python<'_>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Coord> {
        let given = |name: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
            let found = kwargs.map(|k| k.get_item(name)).transpose()?.flatten();
            Ok(found.filter(|v| !v.is_none()))
        };
        // the runs as dascore's validator iterates them: one run alone, or
        // an array's rows each a run
        let runs = match given("runs")? {
            Some(r) => crate::helpers::iterate(&r)?,
            None => PyTuple::empty(py).into_any(),
        };
        let runs = PyTuple::new(py, runs.try_iter()?.collect::<PyResult<Vec<_>>>()?)?.into_any();
        let sources = given("sources")?.unwrap_or_else(|| PyDict::new(py).into_any());
        let dtype = given("dtype")?
            .map(|d| edge::dtype(&d))
            .transpose()?
            .flatten();
        let units = given("units")?
            .map(|u| edge::units(&u))
            .transpose()?
            .flatten();
        built(
            py,
            &runs,
            &sources,
            dtype.as_ref(),
            units,
            given("step")?.as_ref(),
        )
    }

    /// The labels, as a read-only array.
    #[doc = doc_url!("values")]
    #[getter]
    fn values(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let this = slf.get();
        let out = this.values.get_or_try_init(py, || {
            let coord = &this.inner;
            if let Some(w) = coord
                .lone_window()
                .filter(|w| store_dtype(&w.store) == coord.dtype)
            {
                let array = store_array(py, &w.store)?;
                if w.store.ndim() == 0 {
                    return Ok::<_, PyErr>(array.unbind());
                }
                return Ok(window_view(py, &array, w.offset, w.count, w.stride)?.unbind());
            }
            let labels = Coord::call(slf, |c| c.labels().cloned())?;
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

    /// The units, as a quantity, or None: the quantity dascore reads the
    /// units argument as, which the unit string may read otherwise.
    #[doc = doc_url!("units")]
    #[getter]
    fn units(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let out = self.units.get_or_try_init(py, || {
            let reading = crate::units::reading(py, self.inner.units.as_ref());
            reading.quantity(py).map(Bound::unbind)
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
    fn step<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self.inner.fraction_step {
            Some(stated) => step_out(py, stated),
            None => opt_num_out(py, self.inner.step),
        }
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
    fn size<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::convert::size_out(py, &self.inner.shape)
    }

    /// Whether the coordinate is one grid.
    #[getter]
    fn evenly_sampled(&self) -> bool {
        self.inner.evenly_sampled()
    }

    /// Whether the labels ascend.
    #[getter]
    fn sorted(slf: &Bound<'_, Self>) -> PyResult<bool> {
        if slf.get().objects() {
            return Coord::twin(slf)?.getattr("sorted")?.extract();
        }
        Coord::call(slf, |c| c.sorted())
    }

    /// Whether the labels descend.
    #[getter]
    fn reverse_sorted(slf: &Bound<'_, Self>) -> PyResult<bool> {
        if slf.get().objects() {
            return Coord::twin(slf)?.getattr("reverse_sorted")?.extract();
        }
        Coord::call(slf, |c| c.reverse_sorted())
    }

    /// Whether the coordinate is empty or 0-d: a Python bool for a 0-d
    /// shape, else the numpy bool `np.prod(shape) == 0` gives.
    #[getter]
    fn degenerate<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        degenerate_out(py, &self.inner.shape)
    }

    /// The exact spacing in coordinate units (seconds for time), or None.
    #[doc = doc_url!("step_exact")]
    #[getter]
    fn step_exact<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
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
        let coord = &slf.get().inner;
        if coord.runs_count() == 1 {
            return PyTuple::new(slf.py(), [Coord::new(coord.clone())]);
        }
        let parts = Coord::call(slf, |c| c.segments())?;
        PyTuple::new(slf.py(), parts.into_iter().map(|c| Coord::new(Arc::new(c))))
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

    /// A float grid's first label, step, lookup slack, spacing and last
    /// label, as dascore's `_onto_grid` reads them.
    fn _lookup_terms(slf: &Bound<'_, Self>) -> PyResult<(f64, f64, f64, f64, f64)> {
        let Some(t) = Coord::call(slf, |c| select::lookup_terms(c))? else {
            let msg = "only a float grid has lookup terms";
            return Err(pyo3::exceptions::PyAttributeError::new_err(msg));
        };
        Ok((t.first, t.step, t.slack, t.spacing, t.last))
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
    fn min<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        if slf.get().objects() {
            return Coord::twin(slf)?.call_method0("min");
        }
        num_out(slf.py(), Coord::call(slf, |c| c.min())?)
    }

    /// The greatest label.
    fn max<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        if slf.get().objects() {
            return Coord::twin(slf)?.call_method0("max");
        }
        num_out(slf.py(), Coord::call(slf, |c| c.max())?)
    }

    /// The coordinate with its length changed at the end.
    #[doc = doc_url!("change_length")]
    fn change_length(slf: &Bound<'_, Self>, length: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        // an integer, never a bool, as `_validate_new_length` takes it
        if length.is_instance_of::<pyo3::types::PyBool>() || !is_int(length)? {
            let msg = format!(
                "change_length requires an integer length, not {}.",
                length.repr()?
            );
            return Err(crate::errors::dascore(slf.py(), "ParameterError", msg));
        }
        let length: i128 = length.extract()?;
        Coord::wrap(slf, Coord::call(slf, |c| change::change_length(c, length))?)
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
        let query = edge::selection(slf.as_any(), args, relative.0, samples.0)?;
        let limit = max_index_runs(slf.py())?;
        let (out, indexer) = Coord::selected(slf, &query, relative.0, samples.0, limit)?;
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
        let array = edge::order_values(slf.as_any(), array, relative.0, samples.0)?;
        let limit = max_index_runs(slf.py())?;
        let (out, indexer) = Coord::ordered_by(slf, &array, relative.0, samples.0, limit)?;
        Ok((Coord::taken(slf, out, &indexer)?, indexer))
    }

    /// The coordinate emptied, along all axes or those given.
    #[doc = doc_url!("empty")]
    #[pyo3(signature = (axes=None))]
    fn empty(slf: &Bound<'_, Self>, axes: Option<&Bound<'_, PyAny>>) -> PyResult<Coord> {
        Coord::emptied(slf, edge::empty_axes(axes)?)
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
        let coord = &slf.get().inner;
        let convert = !coord.is_blank() && matches!(limits.units, Some(Some(_)));
        let samples = coord.size() + samples_of(&all);
        let made = engine(py, Some(slf.as_any()), samples, || {
            request::update(coord, &all, &limits)
        })?;
        let out = Coord::made(slf, made)?;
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
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let kw = request_in(&kwargs, Some(slf.as_any()), false)?;
        Coord::made(
            slf,
            Coord::call(slf, |c| request::update_limits(c, &limits, &kw))?,
        )
    }

    /// A coordinate like this one, the runs kept unless the labels change.
    #[doc = doc_url!("new")]
    #[pyo3(name = "new", signature = (**kwargs))]
    fn renew<'py>(
        slf: &Bound<'py, Self>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let kw = request_in(&kwargs, Some(slf.as_any()), false)?;
        let coord = &slf.get().inner;
        let samples = coord.size() + samples_of(&kw);
        Coord::made(
            slf,
            engine(py, Some(slf.as_any()), samples, || request::new(coord, &kw))?,
        )
    }

    fn _shifted(slf: &Bound<'_, Self>, delta: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let delta = num_in(delta)?;
        Coord::wrap(slf, Coord::call(slf, |c| change::shifted(c, delta))?)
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
        let py = slf.py();
        // unknown labels snap to themselves, whatever the step
        if slf.get().inner.is_blank() {
            return Ok(slf.clone().into_any().unbind());
        }
        let mut step = step.filter(|s| !s.is_none()).cloned();
        if let Some(given) = &step {
            let delta = python!(py, "dascore.utils.time", "is_timedelta64")?.call1((given,))?;
            if time_like(&slf.get().dtype(py)?)? && !delta.is_truthy()? {
                step = Some(python!(py, "dascore.utils.time", "to_timedelta64")?.call1((given,))?);
            }
        }
        let (step, max_shift) = (opt_num(step.as_ref())?, opt_num(max_shift)?);
        let limit = max_index_runs(py)?;
        Coord::wrap(
            slf,
            Coord::call(slf, |c| change::snap(c, step, max_shift, warn.0, limit))?,
        )
    }

    /// The coordinate sorted, and the indexer that sorts the data.
    #[doc = doc_url!("sort")]
    #[pyo3(signature = (reverse=Truth(false)))]
    fn sort<'py>(
        slf: &Bound<'py, Self>,
        reverse: Truth,
    ) -> PyResult<(Py<PyAny>, Bound<'py, PyAny>)> {
        let (py, reverse) = (slf.py(), reverse.0);
        // the argsort numpy gives unordered labels, which the engine follows
        // object labels order as their twin orders them
        let direction = match slf.get().objects() {
            true => match (Coord::sorted(slf)?, Coord::reverse_sorted(slf)?) {
                (true, _) => 1,
                (_, true) => -1,
                _ => 0,
            },
            false if slf.get().inner.is_blank() => 1,
            false => Coord::call(slf, |c| c.direction())?,
        };
        let (argsort, sorted) = if direction != 0 {
            (none(py), None)
        } else {
            let labels = Coord::values(slf)?.into_bound(py);
            let back = slice_out(
                py,
                Slice {
                    step: Some(if reverse { -1 } else { 1 }),
                    ..Slice::ALL
                },
            )?;
            let argsort = numpy(py)?
                .getattr("argsort")?
                .call1((&labels,))?
                .get_item(back)?;
            let sorted = store_copy(&labels.get_item(&argsort)?)?;
            (argsort, Some(sorted))
        };
        let limit = max_index_runs(py)?;
        let (out, how) = Coord::call(slf, |c| {
            request::sort(c, (reverse, direction), sorted, limit)
        })?;
        let indexer = match how {
            Sorted::Same => slice_all(py)?,
            Sorted::Reversed => slice_out(
                py,
                Slice {
                    step: Some(-1),
                    ..Slice::ALL
                },
            )?,
            Sorted::Argsort => argsort,
        };
        Ok((Coord::wrap(slf, out)?, indexer))
    }

    /// Align this coordinate to another: each one and each indexer.
    #[doc = doc_url!("align_to")]
    fn align_to<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Alignment<'py>> {
        let py = slf.py();
        let Some(other) = Coord::other(other)? else {
            return Coord::generic(slf, "align_to", other)?.extract();
        };
        let argsort = |c: &Bound<'py, Coord>| -> PyResult<Option<Vec<i64>>> {
            if c.get().inner.is_blank() || Coord::call(c, |x| x.direction())? != 0 {
                return Ok(None);
            }
            positions_in(&numpy(py)?.getattr("argsort")?.call1((Coord::values(c)?,))?).map(Some)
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
        let how = reduce_in(slf.as_any(), dim_reduce)?;
        let limit = max_index_runs(slf.py())?;
        let made = Coord::call(slf, |c| request::reduce(c, how, limit))?;
        made.map(|m| Coord::made(slf, m)).transpose()
    }

    /// The coordinate with these units set, not converted.
    #[doc = doc_url!("set_units")]
    fn set_units(slf: &Bound<'_, Self>, units: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let this = slf.get();
        let quantity = || this.units(py).map(|q| q.into_bound(py));
        let own = crate::units::reading(py, this.inner.units.as_ref());
        if edge::own_units_match(own.text(), quantity, units)? {
            return Ok(slf.clone().into_any().unbind());
        }
        let units = edge::units(units)?;
        let out = Coord::call(slf, |c| change::with_units(c, units))?;
        Ok(Py::new(py, Coord::new(out))?.into_any())
    }

    /// The coordinate converted to these units (set where it has none).
    #[doc = doc_url!("convert_units")]
    fn convert_units<'py>(
        slf: &Bound<'py, Self>,
        units: &Bound<'py, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let this = slf.get();
        let reading = crate::units::reading(py, this.inner.units.as_ref());
        let own = reading.text();
        let quantity = || this.units(py).map(|q| q.into_bound(py));
        if edge::own_units_match(own, quantity, units)? || time_like(&this.dtype(py)?)? {
            return Ok(slf.clone().into_any().unbind());
        }
        if this.inner.units.is_none() {
            return Coord::set_units(slf, units);
        }
        // each run converted in its own form, with dascore's factors (found
        // at the first value, as dascore finds them), then read
        let found = std::cell::OnceCell::new();
        let factors = || -> PyResult<&Option<[Bound<'py, PyAny>; 3]>> {
            if let Some(factors) = found.get() {
                return Ok(factors);
            }
            let factors = edge::factors(own, quantity, units)?;
            Ok(found.get_or_init(|| factors))
        };
        let convert = |x: Bound<'py, PyAny>| edge::converted(x, factors()?);
        let end = |x: Option<Num>| x.map_or_else(|| Ok(none(py)), |v| convert(num_out(py, v)?));
        let plan = Coord::call(slf, |c| units::plan(c))?;
        let mut given = vec![];
        for piece in &plan {
            given.push(match piece {
                units::Piece::Blank(a, b) => [end(*a)?, end(*b)?],
                units::Piece::Labels(values) => {
                    let labels = column_out(py, values, &this.inner.dtype, &[values.len()])?;
                    [convert(labels)?, none(py)]
                }
                units::Piece::Grid(start, step) => [
                    convert(num_out(py, *start)?)?,
                    edge::converted_step(&num_out(py, *step)?, factors()?)?,
                ],
            });
        }
        let step = this.step(py)?;
        let step = (!step.is_none())
            .then(|| edge::converted_step(&step, factors()?))
            .transpose()?;
        let to = edge::units(units)?;
        let mut converted = vec![];
        for (piece, [a, b]) in plan.iter().zip(given) {
            converted.push(match piece {
                units::Piece::Blank(..) => {
                    units::Converted::Blank(opt_num(Some(&a))?, opt_num(Some(&b))?)
                }
                units::Piece::Labels(_) => {
                    let column = store_copy(&a)?.column().cloned();
                    units::Converted::Labels(
                        column
                            .ok_or_else(|| PyTypeError::new_err("converted labels are numbers"))?,
                    )
                }
                units::Piece::Grid(..) => units::Converted::Grid(num_in(&a)?, num_in(&b)?),
            });
        }
        let step = opt_num(step.as_ref())?;
        let out = Coord::call(slf, |c| units::rebuild(c, converted, to, step))?;
        Ok(Py::new(py, Coord::new(out))?.into_any())
    }

    /// The coordinate in its simplest units.
    #[doc = doc_url!("simplify_units")]
    fn simplify_units(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let (py, this) = (slf.py(), slf.get());
        let quantity = || this.units(py).map(|q| q.into_bound(py));
        let own = crate::units::reading(py, this.inner.units.as_ref());
        Coord::convert_units(slf, &edge::simplest(py, own.text(), quantity)?)
    }

    /// The coordinate's range as one scalar.
    #[doc = doc_url!("coord_range")]
    #[pyo3(signature = (extend=Truth(true)))]
    fn coord_range<'py>(slf: &Bound<'py, Self>, extend: Truth) -> PyResult<Bound<'py, PyAny>> {
        num_out(
            slf.py(),
            Coord::call(slf, |c| query::coord_range(c, extend.0))?,
        )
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
        let py = slf.py();
        let coord = &slf.get().inner;
        let (inputs, enforce) = ([value.clone()], enforce_lt_coord.0);
        if !samples.0 {
            let bound = end_in(&edge::bound(slf.as_any(), value, true)?)?;
            return engine_with(py, Some(slf.as_any()), &inputs, coord.size(), || {
                query::sample_count(coord, bound, enforce)
            });
        }
        let int = is_int(value)?;
        if !int && coord.ndim() == 1 && coord.evenly_sampled() {
            let msg = "When samples==True values must be integers.";
            return Err(to_py(py, Error::parameter(msg), None));
        }
        let n: i128 = if int {
            value.call_method0("__index__")?.extract()?
        } else {
            0
        };
        engine_with(py, Some(slf.as_any()), &inputs, coord.size(), || {
            query::sample_count_of_samples(coord, n, enforce)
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
        let py = slf.py();
        let (allow, relative) = (allow_out_of_bounds.0, relative.0);
        let query = edge::next_values(slf.as_any(), value, samples.0, relative)?;
        if !Coord::call(slf, |c| c.sorted())? {
            let msg = "Coords must be sorted to use get_next_index, {} is not.";
            let error = Error::new(Kind::Coord, msg, vec![Arg::This]);
            return Err(to_py(py, error, Some(slf.as_any())));
        }
        let out = if samples.0 {
            let positions = query::Next::Samples(positions_in(&query)?);
            Coord::call(slf, |c| query::next_index(c, positions, allow, relative))?
        } else if query.is_instance_of::<PyTuple>() {
            // a percent of the range: relative, resolved by the engine
            let magnitudes = column_in(&query.get_item(1)?)?.f64_values().into_owned();
            Coord::call(slf, |c| {
                let mut values = vec![];
                for m in magnitudes {
                    values.extend(select::compatible(c, End::Percent(m), true)?);
                }
                query::next_index(c, query::Next::Values(values), allow, false)
            })?
        } else {
            let values = query::Next::Values(column_in(&query)?.nums().collect());
            Coord::call(slf, |c| query::next_index(c, values, allow, relative))?
        };
        let out = ints_out(py, out)?;
        if value.is_instance(python!(py, "collections.abc", "Sized")?)? {
            return Ok(out);
        }
        out.get_item(0)
    }

    /// Whether another coordinate is approximately equal.
    #[doc = doc_url!("approx_equal")]
    fn approx_equal<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        if slf.is(other) {
            return obj(py, true);
        }
        let Some(other) = Coord::other(other)? else {
            return Coord::generic(slf, "approx_equal", other);
        };
        let other = &other.get().inner;
        let (out, numpy) = Coord::call(slf, |c| query::approx_equal(c, other))?;
        if numpy {
            num_out(py, Num::Bool(out))
        } else {
            obj(py, out)
        }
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
        if !kind
            .extract::<String>()
            .is_ok_and(|k| k == "all" || k == "gaps")
        {
            let msg = format!("kind must be 'all' or 'gaps', got {}", kind.repr()?);
            return Err(to_py(py, Error::parameter(msg), None));
        }
        let tolerance = Coord::_gap_tolerance(slf, tolerance)?;
        python!(py, "dasrust._borrowed", "_discontinuity_frame")?.call1((
            Coord::seams(slf)?,
            kind,
            tolerance,
        ))
    }

    fn _gap_tolerance<'py>(
        slf: &Bound<'py, Self>,
        tolerance: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let base = python!(slf.py(), "dasrust._borrowed", "_CoordModel")?;
        base.getattr("_gap_tolerance")?.call1((slf, tolerance))
    }

    /// The coordinate's summary.
    #[doc = doc_url!("to_summary")]
    #[pyo3(signature = (dims=Maybe::Omitted))]
    fn to_summary<'py>(slf: &Bound<'py, Self>, dims: Maybe<'py>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let fields = Coord::summary_fields(slf)?;
        fields.set_item("dtype", slf.get().dtype(py)?)?;
        fields.set_item("units", slf.get().units(py)?)?;
        let runs = fields.get_item("runs")?;
        if runs.is_some() {
            fields.del_item("runs")?;
        }
        fields.set_item("dims", dims.or(PyTuple::empty(py).into_any()))?;
        python!(py, "dasrust._borrowed", "_cast_summary_values")?.call1((&fields,))?;
        let dims = python!(py, "builtins", "tuple")?.call1((fields.get_item("dims")?,))?;
        fields.set_item("dims", dims)?;
        if let Some(runs) = runs {
            fields.set_item("runs", runs)?;
        }
        summary_out(&fields)
    }

    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let theirs = other.is_instance(python!(py, "dascore.extensions", "NumericCoord")?)?;
        if (other.cast::<Coord>().is_ok() || theirs)
            && let Some(given) = Coord::other(other)?
        {
            let inner = &given.get().inner;
            return match Coord::call(slf, |c| query::equal(c, inner)) {
                // labels the engine holds as values only compare as their
                // twins compare them
                Err(e) if e.is_instance_of::<PyNotImplementedError>(py) => {
                    let same = Coord::twin(slf)?.eq(Coord::twin(&given)?)?;
                    Ok(obj(py, same)?.unbind())
                }
                out => Ok(obj(py, out?)?.unbind()),
            };
        }
        let coord = other.is_instance(python!(py, "dascore.extensions", "BaseCoord")?)?;
        not_equal(other, coord)
    }

    fn __hash__(&self) -> PyResult<isize> {
        Err(unhashable())
    }

    #[pyo3(signature = (*args, **kwargs))]
    fn _get_compatible_value<'py>(
        slf: &Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        base_method(
            slf.as_any(),
            python!(slf.py(), "dasrust._borrowed", "_CoordModel")?,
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
            python!(slf.py(), "dasrust._borrowed", "_CoordModel")?,
            "_get_relative_values",
            args,
            kwargs,
        )
    }

    /// 1 where the labels ascend, -1 where they descend, else 0.
    fn _direction(slf: &Bound<'_, Self>) -> PyResult<i8> {
        Coord::call(slf, |c| c.direction())
    }

    /// The `(start, stop)` a selection's bounds give, in the labels' terms.
    #[pyo3(signature = (*args, **kwargs))]
    fn _get_slice_tuple<'py>(
        slf: &Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        base_method(
            slf.as_any(),
            python!(slf.py(), "dasrust._borrowed", "_CoordModel")?,
            "_get_slice_tuple",
            args,
            kwargs,
        )
    }

    /// How many steps a duration spans, unrounded, as the twin counts them.
    fn _samples_in<'py>(
        slf: &Bound<'py, Self>,
        duration: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Coord::twin(slf)?.call_method1("_samples_in", (duration,))
    }

    /// Each run as a spool index records it, as the twin states them.
    fn _run_records<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        Coord::twin(slf)?.call_method0("_run_records")
    }

    /// The facts the coordinate's display states, as its printed twin's.
    fn _repr_fields<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        view::shown_of(slf.as_any())?.call_method0("_repr_fields")
    }

    /// The colour the coordinate's display takes, as its printed twin's.
    #[getter]
    fn _rich_style<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        view::shown_of(slf.as_any())?.getattr("_rich_style")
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
        let values = Coord::call(slf, |c| c.index_values(&flat))?;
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
        let (py, forward) = (slf.py(), forward.0);
        let mut value = Coord::_get_compatible_value(slf, &PyTuple::new(py, [value])?, None)?;
        if value.is_none() {
            return Ok(value);
        }
        let array = value.is_instance(&numpy(py)?.getattr("ndarray")?)?;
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
            return ints_out(py, out);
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
        ints_out(
            slf.py(),
            slf.get()
                .inner
                .offsets()
                .iter()
                .map(|&x| x as i64)
                .collect(),
        )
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
        let indices = indices.filter(|i| !i.is_none());
        if run.is_instance(python!(py, "dascore.extensions", "Labels")?)? {
            let sources = slf.get().sources(py)?;
            let values =
                python!(py, "dasrust._borrowed", "_source")?.call1((sources, run, dtype))?;
            return match indices {
                Some(i) => values.get_item(i),
                None => Ok(values),
            };
        }
        let indices = match indices {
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
        Coord::wrap(slf, Coord::call(slf, |c| index::slice_runs(c, span))?)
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
        view::shown_of(slf.as_any())?.call_method0("__rich__")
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
        let rebuild = py.import("dasrust._engine")?.getattr("coord_new")?;
        let this = slf.get();
        let held = match crate::units::reading(py, this.inner.units.as_ref()) {
            reading @ crate::units::Reading::Held(_) => reading.value(py)?,
            crate::units::Reading::Spelled(_) => none(py),
        };
        let state = [
            Coord::runs(slf)?.into_any(),
            this.sources(py)?.into_any(),
            this.dtype(py)?,
            obj(py, this.unit_str())?,
            this.step(py)?,
            held,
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
        let runs = view::runs_in(runs, slf.get().sources(slf.py())?.as_any())?;
        let dtype = dtype.filter(|d| !d.is_none()).map(dtype_in).transpose()?;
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

    /// The coordinate's fields as JSON, in dascore's layout.
    #[pyo3(signature = (**kwargs))]
    fn model_dump_json<'py>(
        slf: &Bound<'py, Self>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Coord::twin(slf)?.call_method("model_dump_json", (), kwargs)
    }

    /// A copy, its fields updated as dascore's `model_copy` updates them.
    #[pyo3(signature = (**kwargs))]
    fn model_copy<'py>(
        slf: &Bound<'py, Self>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        view::copied(Coord::twin(slf)?, kwargs)
    }

    /// Refused as dascore's frozen model refuses it.
    fn __setattr__(slf: &Bound<'_, Self>, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        Coord::twin(slf)?.setattr(name, value)
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.twin.traverse(&visit)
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
            let all = slice_all(py)?;
            let (one, two) = (
                slf.clone().into_any().unbind(),
                other.clone().into_any().unbind(),
            );
            return Ok((Some(one), Some(two), all.clone(), all));
        };
        let (one, at) = Coord::overlapped(slf, first, limit)?;
        let (two, other_at) = Coord::overlapped(other, second, limit)?;
        Ok((one, two, at, other_at))
    }
}

/// dascore's `class.name(coord, *args, **kwargs)`: the generic paths that
/// read only a coordinate's public surface.
pub fn base_method<'py>(
    coord: &Bound<'py, PyAny>,
    class: &Bound<'py, PyAny>,
    name: &str,
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = coord.py();
    let method = class.getattr(name)?;
    let all: Vec<Bound<'py, PyAny>> = std::iter::once(coord.clone()).chain(args.iter()).collect();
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
            let (axis, ndim): (usize, usize) = (axis.extract()?, coord.getattr("ndim")?.extract()?);
            if ndim < axis + 1 {
                return Err(pyo3::exceptions::PyAssertionError::new_err(()));
            }
            along(py, ndim, axis, indexer)?.into_any()
        }
        None => indexer.clone(),
    };
    let mut out = coord.get_item(&indexer)?;
    if engine_of(&out).is_some() {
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

/// How `reduce_coord` reduces, of either coordinate: by "empty",
/// "squeeze", or the labels an aggregation reduces to.
pub fn reduce_in(coord: &Bound<'_, PyAny>, dim_reduce: Maybe<'_>) -> PyResult<Reduce> {
    let dim_reduce = &dim_reduce.or(obj(coord.py(), "empty")?);
    Ok(match edge::reduced(coord, dim_reduce)? {
        Some(values) => Reduce::Values(store_copy(&values)?),
        None if dim_reduce.extract::<String>().is_ok_and(|x| x == "empty") => Reduce::Empty,
        None => Reduce::Squeeze,
    })
}

/// `degenerate` of a shape: a Python bool for a 0-d one, else numpy's.
pub fn degenerate_out<'py>(py: Python<'py>, shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    let out = shape.iter().product::<usize>() == 0;
    if shape.is_empty() {
        obj(py, true)
    } else {
        num_out(py, Num::Bool(out))
    }
}

/// `==` of a coordinate with something not of its class: False for a
/// mapping or a coordinate the class compares as unequal, else not
/// implemented.
pub fn not_equal(other: &Bound<'_, PyAny>, coord: bool) -> PyResult<Py<PyAny>> {
    let py = other.py();
    if coord || other.is_instance(python!(py, "collections.abc", "Mapping")?)? {
        return Ok(obj(py, false)?.unbind());
    }
    Ok(py.NotImplemented())
}

/// What hashing a coordinate raises.
pub fn unhashable() -> PyErr {
    PyTypeError::new_err("Coordinates are not hashable; use `data_id` for stable IDs.")
}

/// dasrust's `CoordSummary` of these fields, not validated again.
pub fn summary_out<'py>(fields: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyAny>> {
    let class = python!(fields.py(), "dasrust.core.coords", "CoordSummary")?;
    class.call_method("model_construct", (), Some(fields))
}

/// The keyword arguments `get_coord` takes.
const GET_COORD: [&str; 14] = [
    "data", "values", "start", "min", "stop", "max", "step", "units", "shape", "dtype", "segments",
    "runs", "sources", "snap",
];

/// Refuse a keyword `get_coord` does not take.
fn known_keyword(key: &Bound<'_, PyAny>) -> PyResult<()> {
    let name: String = key.extract()?;
    if GET_COORD.contains(&name.as_str()) {
        return Ok(());
    }
    let msg = format!("get_coord() got an unexpected keyword argument '{name}'");
    Err(PyTypeError::new_err(msg))
}

/// A `datetime` or `timedelta` end or step as numpy's nanosecond scalar of
/// it, where dascore keeps a grid of Python objects (docs/deviations.md).
fn time_end_in<'py>(
    key: &Bound<'py, PyAny>,
    value: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    if !matches!(
        key.extract::<&str>()?,
        "start" | "min" | "stop" | "max" | "step"
    ) {
        return Ok(value);
    }
    let scalar = if value.is_instance(python!(py, "datetime", "datetime")?)? {
        "datetime64"
    } else if value.is_instance(python!(py, "datetime", "timedelta")?)? {
        "timedelta64"
    } else {
        return Ok(value);
    };
    numpy(py)?.getattr(scalar)?.call1((value, "ns"))
}

/// `get_coord(**kwargs)`, Nones left out; a coordinate given as data comes
/// back as the same object.
pub fn get_coord_with<'py>(kwargs: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyAny>> {
    let py = kwargs.py();
    let given = PyDict::new(py);
    for (key, value) in kwargs.iter() {
        known_keyword(&key)?;
        if !value.is_none() {
            given.set_item(&key, time_end_in(&key, value)?)?;
        }
    }
    let req = request_in(&given, None, false)?;
    let made = engine(py, None, samples_of(&req), || request::get_coord(&req))?;
    if let Some(data) = given.get_item("data")?
        && engine_of(&data).is_some_and(|c| c.same(&made))
    {
        return Ok(data);
    }
    Ok(coord_out(py, made)?.into_bound(py))
}

/// A coordinate from its inputs: data, values, a range, a shape, segments
/// or runs. See <https://dascore.org/api/dascore/core/coords/get_coord.html>.
#[pyfunction]
#[pyo3(
    signature = (**kwargs),
    text_signature = "(*, data=None, values=None, start=None, min=None, stop=None, max=None, \
                      step=None, units=None, shape=None, dtype=None, segments=None, runs=None, \
                      sources=None, snap=None)"
)]
pub fn get_coord<'py>(
    py: Python<'py>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    // read in the order get_coord declares its keywords, not the caller's
    let ordered = PyDict::new(py);
    if let Some(kwargs) = kwargs {
        for key in kwargs.keys() {
            known_keyword(&key)?;
        }
        for name in GET_COORD {
            if let Some(value) = kwargs.get_item(name)? {
                ordered.set_item(name, value)?;
            }
        }
    }
    get_coord_with(&ordered)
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
    let items = crate::request::items_in(coords.as_any(), &units.unwrap_or_else(|| none(py)))?;
    Ok(Coord::new(engine(py, None, 0, || {
        request::concat_items(items)
    })?))
}

/// A coordinate of these runs exactly, with this metadata (as a pickle
/// gives it back); `held`, what the unit string was spelled from, where it
/// may read otherwise (`edge::hold_given`).
#[pyfunction]
#[pyo3(signature = (runs, sources, dtype=None, units=None, step=None, held=None))]
pub fn coord_new(
    py: Python<'_>,
    runs: &Bound<'_, PyAny>,
    sources: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    units: Option<String>,
    step: Option<&Bound<'_, PyAny>>,
    held: Option<&Bound<'_, PyAny>>,
) -> PyResult<Coord> {
    let dtype = dtype.filter(|d| !d.is_none());
    let units = units.map(Arc::<str>::from);
    if let (Some(units), Some(held)) = (&units, held) {
        edge::hold_given(units, held)?;
    }
    built(py, runs, sources, dtype, units, step)
}

/// The coordinate of these runs, refused as dascore's model validator
/// refuses it.
fn built(
    py: Python<'_>,
    runs: &Bound<'_, PyAny>,
    sources: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    units: Option<Arc<str>>,
    step: Option<&Bound<'_, PyAny>>,
) -> PyResult<Coord> {
    let runs = view::runs_in(runs, sources)?;
    let dtype = dtype.map(dtype_in).transpose()?;
    let step = step_in(step)?;
    let out = engine(py, None, 0, || {
        NumericCoord::new(runs, dtype, units, step.and_then(|s| s.num()))
            .map_err(Error::validated)?
            .stating(step)
    })?;
    Ok(Coord::new(Arc::new(out)))
}

/// `CoordSummary.to_coord`: the coordinate a summary states.
#[pyfunction]
pub fn summary_coord(py: Python<'_>, summary: &Bound<'_, PyAny>) -> PyResult<Coord> {
    let summary = summary_in(summary)?;
    Ok(Coord::new(engine(py, None, 0, || {
        request::summary_coord(&summary)
    })?))
}

/// The labels a request hands the engine to read, which decide, with a
/// coordinate's own, whether the call runs detached.
fn samples_of(req: &request::Request) -> usize {
    [&req.data, &req.values]
        .iter()
        .filter_map(|d| d.as_ref().and_then(Option::as_ref))
        .map(|d| match &d.held {
            request::Held::Labels(s) => s.size(),
            request::Held::Coord(Engine::Numeric(c)) => c.size(),
            _ => 0,
        })
        .sum()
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
        Indexer::Positions(p) => ints_out(py, p.clone()),
        Indexer::Mask(m) => {
            let mask = flat_out(py, &Column::bools(m.clone()))?;
            if shape.iter().product::<usize>() != m.len() {
                return Ok(mask);
            }
            mask.call_method1("reshape", (PyTuple::new(py, shape)?,))
        }
    }
}

/// A converted bound (`edge::bound`): None for open, `("%", m)` for a
/// percent of the range, else a value in the coordinate's kind.
fn end_in(value: &Bound<'_, PyAny>) -> PyResult<End> {
    if value.is_none() {
        return Ok(End::Open);
    }
    if value.is_instance_of::<PyTuple>() {
        return Ok(End::Percent(value.get_item(1)?.extract()?));
    }
    Ok(End::Value(num_in(value)?))
}
