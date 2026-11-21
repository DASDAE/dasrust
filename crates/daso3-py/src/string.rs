//! The string coordinate, `daso3.core.CoordString`, with dascore's API.

use std::sync::Arc;

use daso3_core::coords::error::Error;
use daso3_core::coords::numeric::CoordDType;
use daso3_core::coords::request::{self, Reduce};
use daso3_core::coords::string::StringCoord as Engine;
use daso3_core::values::{Column, DType, Num};
use pyo3::exceptions::{PyIndexError, PyNotImplementedError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySlice, PyTuple};

use crate::convert::{column_out, dtype_out, num_out, numpy, store_array, store_copy};
use crate::coord::{Coord, base_method, get_coord_with, index_coord};
use crate::edge;
use crate::errors::{engine, to_py};
use crate::py::{Maybe, Truth, call_kw, max_index_runs, obj};
use crate::twin::Twin;
use crate::view;

/// A coordinate of text labels. See
/// <https://dascore.org/api/dascore/core/coords/CoordString.html>.
#[pyclass(frozen, weakref, name = "CoordString", module = "daso3.core")]
pub struct StringCoord {
    pub inner: Arc<Engine>,
    twin: Twin,
}

impl StringCoord {
    pub fn wrap(inner: Arc<Engine>) -> StringCoord {
        StringCoord {
            inner,
            twin: Twin::default(),
        }
    }

    /// A coordinate of a copy of these `<U` labels.
    pub fn of(values: &Bound<'_, PyAny>) -> PyResult<StringCoord> {
        let store = store_copy(values)?;
        let samples = store.size();
        let inner = engine(values.py(), None, samples, || Engine::new(store))?;
        Ok(StringCoord::wrap(Arc::new(inner)))
    }

    /// The dascore coordinate holding the same labels, built once.
    pub fn twin<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        slf.get().twin.get(slf.py(), || view::string_twin(slf))
    }

    /// A call on the labels, detached past `DETACHED` of them (see `engine`).
    fn run<T: Send>(&self, py: Python<'_>, f: impl FnOnce(&Engine) -> T + Send) -> PyResult<T> {
        let inner = &self.inner;
        engine(py, None, inner.store.size(), || Ok(f(inner)))
    }

    fn extreme(&self, py: Python<'_>, value: Option<&str>) -> PyResult<Py<PyAny>> {
        match value {
            Some(v) => Ok(numpy(py)?.getattr("str_")?.call1((v,))?.unbind()),
            None => Ok(py.None()),
        }
    }

    fn mask<'py>(&self, py: Python<'py>, mask: Vec<bool>) -> PyResult<Bound<'py, PyAny>> {
        let shape = self.inner.shape().to_vec();
        column_out(
            py,
            &Column::bools(mask),
            &CoordDType::native(DType::Bool),
            &shape,
        )
    }

    /// dascore's generic `BaseCoord` method of this name, on this coordinate.
    fn base<'py>(
        slf: &Bound<'py, Self>,
        name: &str,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        base_method(slf.as_any(), "BaseCoord", name, args, kwargs)
    }

    /// The labels a value, glob or compiled regex selects.
    fn matching<'py>(
        slf: &Bound<'py, Self>,
        args: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let np = numpy(py)?;
        if args.is_instance_of::<PySlice>() || args.is_instance_of::<PyTuple>() {
            return Err(refused(py, "range selection"));
        }
        let values = slf.get().values(py)?;
        if args.is_instance(python!(py, "re", "Pattern")?)? {
            let found = values
                .try_iter()?
                .map(|v| args.call_method1("search", (v?,))?.is_truthy())
                .collect::<PyResult<Vec<bool>>>()?;
            return values.get_item(np.getattr("array")?.call1((found,))?);
        }
        let pattern = args.extract::<String>().ok();
        if let Some(pattern) = pattern.filter(|t| t.contains(['*', '?', '['])) {
            // a list of bools, as dascore builds it: no labels make a float array
            let mask = slf.get().run(py, |c| c.glob(&pattern))?;
            return values.get_item(np.getattr("array")?.call1((mask,))?);
        }
        np.getattr("asarray")?.call1(([args],))
    }

    /// The labels equal to one of these, and the mask of them.
    fn by_values<'py>(
        slf: &Bound<'py, Self>,
        array: &Bound<'py, PyAny>,
    ) -> PyResult<(Py<PyAny>, Bound<'py, PyAny>)> {
        let py = slf.py();
        let probes: Vec<String> = numpy(py)?
            .getattr("asarray")?
            .call1((array,))?
            .call_method0("ravel")?
            .try_iter()?
            .map(|x| Ok(x?.str()?.to_string()))
            .collect::<PyResult<_>>()?;
        let mask = slf.get().run(py, |c| c.isin(&probes))?;
        let mask = slf.get().mask(py, mask)?;
        Ok((StringCoord::__getitem__(slf, &mask)?, mask))
    }
}

/// The error string coordinates raise for numeric operations.
fn refused(py: Python<'_>, operation: &str) -> PyErr {
    let msg = format!("String coordinates do not support {operation}.");
    to_py(py, Error::coord(msg), None)
}

/// A string coordinate of text labels, as dascore normalizes them (and as
/// a pickle gives one back).
#[pyfunction]
pub fn string_coord(values: &Bound<'_, PyAny>) -> PyResult<StringCoord> {
    StringCoord::of(&edge::text(values)?)
}

/// The dascore API page of a string coordinate member, for docstrings.
macro_rules! doc_url {
    ($name:literal) => {
        concat!(
            "See <https://dascore.org/api/dascore/core/coords/CoordString/",
            $name,
            ".html>."
        )
    };
}

/// The methods dascore's generic `BaseCoord` implementation serves on a
/// string coordinate, reading only its public surface.
const GENERIC: [&str; 15] = [
    "order",
    "_order_by_value_array",
    "_order_by_sample_array",
    "_get_value_index",
    "_select_by_array",
    "_select_by_samples",
    "_select_by_sample_array",
    "get_sample_count",
    "get_next_index",
    "get_discontinuities",
    "_gap_tolerance",
    "approx_equal",
    "_summary_fields",
    "_summary_update",
    "align_to",
];

#[pymethods]
impl StringCoord {
    /// dascore's generic methods (`GENERIC`), bound to this coordinate.
    fn __getattr__<'py>(slf: &Bound<'py, Self>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        if !GENERIC.contains(&name) {
            let msg = format!("'CoordString' object has no attribute '{name}'");
            return Err(pyo3::exceptions::PyAttributeError::new_err(msg));
        }
        let method = python!(py, "dascore.core.coords", "BaseCoord")?.getattr(name)?;
        python!(py, "types", "MethodType")?.call1((method, slf))
    }

    /// The labels, as a read-only array.
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        store_array(py, &self.inner.store)
    }

    /// The labels; an alias of `values`.
    #[getter]
    fn data<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.values(py)
    }

    /// The labels' shape.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.shape())
    }

    /// The labels' dtype.
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let store = &self.inner.store;
        let dtype = CoordDType {
            dtype: store.dtype.clone(),
            big_endian: store.big_endian,
        };
        dtype_out(py, &dtype)
    }

    /// The number of dimensions.
    #[getter]
    fn ndim(&self) -> usize {
        self.inner.shape().len()
    }

    /// The number of labels.
    #[getter]
    fn size(&self) -> usize {
        self.inner.shape().iter().product()
    }

    /// The id of the labels.
    #[getter]
    fn data_id(&self, py: Python<'_>) -> PyResult<String> {
        self.run(py, |c| c.data_id())
    }

    /// Whether the labels are nondecreasing.
    #[getter]
    fn sorted(&self, py: Python<'_>) -> PyResult<bool> {
        self.run(py, |c| c.sorted())
    }

    /// Whether the labels are nonincreasing.
    #[getter]
    fn reverse_sorted(&self, py: Python<'_>) -> PyResult<bool> {
        self.run(py, |c| c.reverse_sorted())
    }

    /// Whether the coordinate is empty or 0-d.
    #[getter]
    fn degenerate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let shape = self.inner.shape();
        if shape.is_empty() {
            return Ok(obj(py, true)?.unbind());
        }
        num_out(py, Num::Bool(shape.iter().product::<usize>() == 0))
    }

    /// None: text has no units.
    #[getter]
    fn units(&self, py: Python<'_>) -> Py<PyAny> {
        py.None()
    }

    #[getter]
    fn unit_str(&self, py: Python<'_>) -> Py<PyAny> {
        py.None()
    }

    #[getter]
    fn step(&self, py: Python<'_>) -> Py<PyAny> {
        py.None()
    }

    #[getter]
    fn step_exact(&self, py: Python<'_>) -> Py<PyAny> {
        py.None()
    }

    #[getter]
    fn _grid(&self, py: Python<'_>) -> Py<PyAny> {
        py.None()
    }

    #[getter]
    fn evenly_sampled(&self) -> bool {
        false
    }

    #[getter]
    fn _partial(&self) -> bool {
        false
    }

    /// The least label as numpy's str scalar, or None.
    fn min(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value = self.run(py, |c| c.min().map(str::to_string))?;
        self.extreme(py, value.as_deref())
    }

    /// The greatest label as numpy's str scalar, or None.
    fn max(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value = self.run(py, |c| c.max().map(str::to_string))?;
        self.extreme(py, value.as_deref())
    }

    fn __len__(&self) -> PyResult<usize> {
        let first = self.inner.shape().first().copied();
        first.ok_or_else(|| PyIndexError::new_err("tuple index out of range"))
    }

    fn __getitem__(slf: &Bound<'_, Self>, item: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let np = numpy(py)?;
        let out = slf.get().values(py)?.get_item(item)?;
        if np.getattr("ndim")?.call1((&out,))?.extract::<usize>()? == 0 {
            return Ok(out.unbind());
        }
        let labels = np.getattr("asarray")?.call1((out, slf.get().dtype(py)?))?;
        Ok(Py::new(py, string_coord(&labels)?)?.into_any())
    }

    /// Select by exact values, wildcard patterns, regexes, samples or masks.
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
        let py = slf.py();
        if relative {
            return Err(refused(py, "relative selection"));
        }
        if args.is_none() {
            let all = py.get_type::<PySlice>().call1((py.None(), py.None()))?;
            return Ok((slf.clone().unbind().into_any(), all));
        }
        let array = args.is_instance(numpy(py)?.getattr("ndarray")?.as_any())?;
        if !(array || samples) {
            let wanted = StringCoord::matching(slf, args)?;
            return StringCoord::by_values(slf, &wanted);
        }
        let given = PyTuple::new(py, [args])?;
        let out = if array {
            let kwargs = PyDict::new(py);
            kwargs.set_item("samples", samples)?;
            StringCoord::base(slf, "_select_by_array", &given, Some(&kwargs))?
        } else {
            StringCoord::base(slf, "_select_by_samples", &given, None)?
        };
        Ok((out.get_item(0)?.unbind(), out.get_item(1)?))
    }

    fn _select_by_value_array<'py>(
        slf: &Bound<'py, Self>,
        array: &Bound<'py, PyAny>,
    ) -> PyResult<(Py<PyAny>, Bound<'py, PyAny>)> {
        StringCoord::by_values(slf, array)
    }

    #[pyo3(signature = (*args, **kwargs))]
    fn _get_compatible_value<'py>(
        slf: &Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        base_method(
            slf.as_any(),
            "CoordString",
            "_get_compatible_value",
            args,
            kwargs,
        )
    }

    /// Index the coordinate.
    #[doc = doc_url!("index")]
    #[pyo3(signature = (indexer, axis=None))]
    fn index(
        slf: &Bound<'_, Self>,
        indexer: &Bound<'_, PyAny>,
        axis: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        index_coord(slf.as_any(), indexer, axis)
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
        let inner = &slf.get().inner;
        let made = engine(py, None, inner.store.size(), || {
            request::reduce_text(inner, how, limit)
        })?;
        made.map(|m| crate::request::made_out(py, None, m))
            .transpose()
    }

    /// The coordinate's summary.
    #[doc = doc_url!("to_summary")]
    #[pyo3(signature = (dims=Maybe::Omitted))]
    fn to_summary<'py>(slf: &Bound<'py, Self>, dims: Maybe<'py>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let dims = dims.or(PyTuple::empty(py).into_any());
        let summary = StringCoord::base(slf, "to_summary", &PyTuple::new(py, [dims])?, None)?;
        let fields = python!(py, "builtins", "dict")?.call1((summary,))?;
        python!(py, "daso3.core._summary", "CoordSummary")?.call_method(
            "model_construct",
            (),
            Some(fields.cast::<PyDict>()?),
        )
    }

    fn _seams<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        PyList::empty(py)
    }

    #[pyo3(signature = (value, forward=Truth(true)))]
    fn _get_index(&self, py: Python<'_>, value: &Bound<'_, PyAny>, forward: Truth) -> PyResult<()> {
        let forward = forward.0;
        let _ = (value, forward);
        let msg = "CoordString does not support indexing by value.";
        Err(to_py(py, Error::coord(msg), None))
    }

    /// The labels sorted, and the indexer that sorts them.
    #[doc = doc_url!("sort")]
    #[pyo3(signature = (reverse=Truth(false)))]
    fn sort<'py>(
        slf: &Bound<'py, Self>,
        reverse: Truth,
    ) -> PyResult<(Py<PyAny>, Bound<'py, PyAny>)> {
        let reverse = reverse.0;
        let py = slf.py();
        let argsort = numpy(py)?.getattr("argsort")?;
        let mut inds = argsort.call1((slf.get().values(py)?,))?;
        if reverse {
            let back = py.get_type::<PySlice>().call1((py.None(), py.None(), -1))?;
            inds = inds.get_item(back)?;
        }
        Ok((StringCoord::__getitem__(slf, &inds)?, inds))
    }

    /// String coordinates do not support range calculations.
    #[pyo3(signature = (extend=Truth(true)))]
    fn coord_range(&self, py: Python<'_>, extend: Truth) -> PyResult<()> {
        let extend = extend.0;
        let _ = extend;
        Err(refused(py, "range operations"))
    }

    /// Refuse numeric limit updates on string coordinates.
    #[pyo3(signature = (min=None, max=None, step=None, **kwargs))]
    fn update_limits<'py>(
        slf: &Bound<'py, Self>,
        min: Option<&Bound<'py, PyAny>>,
        max: Option<&Bound<'py, PyAny>>,
        step: Option<&Bound<'py, PyAny>>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let given = [min, max, step]
            .iter()
            .any(|x| x.is_some_and(|v| !v.is_none()));
        let other = kwargs.is_some_and(|k| {
            k.keys()
                .iter()
                .any(|key| key.extract::<String>().is_ok_and(|k| k != "data"))
        });
        if given || other {
            return Err(refused(slf.py(), "limit updates"));
        }
        Ok(slf.clone().unbind().into_any())
    }

    /// String coordinates cannot be converted between units.
    fn convert_units(slf: &Bound<'_, Self>, units: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        if edge::units_match(&py.None().into_bound(py), units)? {
            return Ok(slf.clone().unbind().into_any());
        }
        Err(refused(py, "unit conversion"))
    }

    /// String coordinates take no units.
    fn set_units(slf: &Bound<'_, Self>, units: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        StringCoord::convert_units(slf, units)
    }

    /// Simplify the units, of which there are none.
    fn simplify_units(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let factored = call_kw(
            python!(py, "dascore.units", "get_factor_and_unit")?,
            (py.None(),),
            &[("simplify", obj(py, true)?)],
        )?;
        StringCoord::convert_units(slf, &factored.get_item(1)?)
    }

    /// String coordinates have no grid to snap to.
    #[pyo3(signature = (step=None, max_shift=None, warn=Truth(false)))]
    fn snap(
        slf: &Bound<'_, Self>,
        step: Option<&Bound<'_, PyAny>>,
        max_shift: Option<&Bound<'_, PyAny>>,
        warn: Truth,
    ) -> Py<PyAny> {
        let warn = warn.0;
        let _ = (step, max_shift, warn);
        slf.clone().unbind().into_any()
    }

    /// Not implemented for string coordinates.
    fn change_length(&self, length: &Bound<'_, PyAny>) -> PyResult<()> {
        let _ = length;
        let msg = "Coordinate type <class 'dascore.core.coords.CoordString'> does not \
                   implement change_length";
        Err(PyNotImplementedError::new_err(msg))
    }

    /// The coordinate with some parts updated.
    #[doc = doc_url!("update")]
    #[pyo3(signature = (**kwargs))]
    fn update(slf: &Bound<'_, Self>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let this = slf.get();
        let close = python!(py, "dascore.utils.misc", "all_close")?;
        let fields = PyDict::new(py);
        for (key, value) in kwargs
            .map(|k| k.iter().collect::<Vec<_>>())
            .unwrap_or_default()
        {
            let stated = match key.extract::<String>()?.as_str() {
                "shape" => this.shape(py)?.into_any(),
                "dtype" => this.dtype(py)?,
                "values" => this.values(py)?,
                _ => py.None().into_bound(py),
            };
            if !close.call1((&value, stated))?.is_truthy()? {
                fields.set_item(key, value)?;
            }
        }
        let units = fields.get_item("units")?;
        for key in ["units", "dtype"] {
            if fields.contains(key)? {
                fields.del_item(key)?;
            }
        }
        let mut out = slf.clone().into_any();
        if !fields.is_empty() {
            let values = fields.get_item("values")?;
            if values.is_some() {
                fields.del_item("values")?;
            }
            out = out.call_method("update_limits", (), Some(&fields))?;
            if let Some(values) = values.filter(|v| !v.is_none()) {
                let kwargs = PyDict::new(py);
                kwargs.set_item("data", values)?;
                out = get_coord_with(&kwargs)?;
            }
        }
        match units.filter(|u| !u.is_none()) {
            Some(u) => Ok(out.call_method1("convert_units", (u,))?.unbind()),
            None => Ok(out.unbind()),
        }
    }

    /// A coordinate like this one, with some parts replaced.
    #[doc = doc_url!("new")]
    #[pyo3(name = "new", signature = (**kwargs))]
    fn renew<'py>(
        slf: &Bound<'py, Self>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let this = slf.get();
        let info = PyDict::new(py);
        if !kwargs.is_some_and(|k| k.contains("values").unwrap_or(false)) {
            info.set_item("shape", this.shape(py)?)?;
        }
        info.set_item("dtype", this.dtype(py)?)?;
        info.set_item("values", this.values(py)?)?;
        if let Some(k) = kwargs {
            info.update(k.as_mapping())?;
        }
        get_coord_with(&info)
    }

    /// The coordinate emptied, along all axes or those given.
    #[doc = doc_url!("empty")]
    #[pyo3(signature = (axes=None))]
    fn empty<'py>(
        slf: &Bound<'py, Self>,
        axes: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let none = py.None().into_bound(py);
        let shape = edge::emptied(slf.as_any(), axes.unwrap_or(&none))?;
        let dtype = slf.get().dtype(py)?;
        let data = numpy(py)?
            .getattr("empty")?
            .call1((PyTuple::new(py, shape)?, dtype))?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("data", data)?;
        get_coord_with(&kwargs)
    }

    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let theirs = other.is_instance(python!(py, "dascore.core.coords", "CoordString")?)?;
        if other.cast::<StringCoord>().is_err() && !theirs {
            let mapping = other.is_instance(python!(py, "collections.abc", "Mapping")?)?;
            if other.cast::<Coord>().is_ok() || mapping {
                return Ok(obj(py, false)?.unbind());
            }
            return Ok(py.NotImplemented());
        }
        let this = slf.get();
        let equal = this.dtype(py)?.eq(other.getattr("dtype")?)?
            && numpy(py)?
                .getattr("array_equal")?
                .call1((this.values(py)?, other.getattr("values")?))?
                .is_truthy()?;
        Ok(obj(py, equal)?.unbind())
    }

    fn __hash__(&self) -> PyResult<isize> {
        Err(PyTypeError::new_err(
            "Coordinates are not hashable; use `data_id` for stable IDs.",
        ))
    }

    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        copy: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = (dtype, copy);
        self.values(py)
    }

    fn __rich__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        StringCoord::twin(slf)?.call_method0("__rich__")
    }

    fn __str__(slf: &Bound<'_, Self>) -> PyResult<String> {
        Ok(StringCoord::__rich__(slf)?.str()?.to_string())
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        StringCoord::__str__(slf)
    }

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        let py = slf.py();
        let rebuild = py.import("daso3._engine")?.getattr("string_coord")?;
        Ok((rebuild, PyTuple::new(py, [slf.get().values(py)?])?))
    }

    fn _identity(&self, py: Python<'_>) -> PyResult<(&'static str, String)> {
        Ok(("coord", self.data_id(py)?))
    }

    /// The coordinate's fields, in dascore's layout.
    #[pyo3(signature = (**kwargs))]
    fn model_dump<'py>(
        slf: &Bound<'py, Self>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        StringCoord::twin(slf)?.call_method("model_dump", (), kwargs)
    }
}
