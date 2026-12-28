//! The string coordinate, `dasrust.core.CoordString`, with dascore's API.

use std::sync::Arc;

use dasrust_core::coords::index::{self, Slice};
use dasrust_core::coords::request;
use dasrust_core::coords::string::{StringCoord as Engine, encoded};
use dasrust_core::error::Error;
use dasrust_core::values::Column;
use dasrust_core::values::glob::Glob;
use pyo3::PyTraverseError;
use pyo3::exceptions::{PyAttributeError, PyIndexError, PyNotImplementedError};
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyFrozenSet, PyList, PySet, PySlice, PyString, PyTuple};

use crate::convert::{dtype_out, flat_out, numpy, store_array, store_copy, store_dtype};
use crate::coord::{
    Coord, base_method, degenerate_out, get_coord_with, index_coord, not_equal, reduce_in,
    summary_out, unhashable,
};
use crate::edge;
use crate::errors::{engine, to_py};
use crate::public::coord_out;
use crate::py::{Maybe, Truth, max_index_runs, none, obj, slice_all, slice_out};
use crate::twin::Twin;
use crate::view;

/// A coordinate of text labels. See
/// <https://dascore.org/api/dascore/core/coords/CoordString.html>.
#[pyclass(frozen, weakref, name = "CoordString", module = "dasrust.core")]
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
        let inner = engine(values.py(), None, store.size(), || Engine::new(store))?;
        Ok(StringCoord::wrap(Arc::new(inner)))
    }

    /// The dascore coordinate holding the same labels, built once.
    pub fn twin<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        slf.get().twin.get(slf.py(), || view::string_twin(slf))
    }

    /// A call on the labels, detached past `DETACHED` of them (see `engine`).
    fn run<T: Send>(&self, py: Python<'_>, f: impl FnOnce(&Engine) -> T + Send) -> PyResult<T> {
        let inner = &self.inner;
        engine(py, None, inner.store().size(), || Ok(f(inner)))
    }

    /// The least or greatest label as numpy's str scalar, or None.
    fn extreme<'py>(&self, py: Python<'py>, upper: bool) -> PyResult<Bound<'py, PyAny>> {
        match self.run(py, |c| if upper { c.max() } else { c.min() })? {
            Some(i) => self.values(py)?.getattr("flat")?.get_item(i),
            None => Ok(none(py)),
        }
    }

    /// dascore's generic `_CoordModel` method of this name, on this coordinate.
    fn base<'py>(
        slf: &Bound<'py, Self>,
        name: &str,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        base_method(
            slf.as_any(),
            python!(slf.py(), "dasrust._borrowed", "_CoordModel")?,
            name,
            args,
            kwargs,
        )
    }

    /// Which labels a glob or a compiled regex matches, whatever their shape;
    /// None for any other selector.
    fn matching(slf: &Bound<'_, Self>, args: &Bound<'_, PyAny>) -> PyResult<Option<Vec<bool>>> {
        let py = slf.py();
        if args.is_instance(python!(py, "re", "Pattern")?)? {
            let labels = slf.get().values(py)?.call_method0("ravel")?;
            let found = labels
                .try_iter()?
                .map(|v| args.call_method1("search", (v?,))?.is_truthy());
            return found.collect::<PyResult<_>>().map(Some);
        }
        match args.cast::<PyString>() {
            Ok(text) => glob(text)?
                .map(|glob| slf.get().run(py, |c| c.glob(&glob)))
                .transpose(),
            Err(_) => Ok(None),
        }
    }

    /// The labels where `mask` is true, and it in their shape.
    fn kept<'py>(
        slf: &Bound<'py, Self>,
        mask: Vec<bool>,
    ) -> PyResult<(Py<PyAny>, Bound<'py, PyAny>)> {
        let py = slf.py();
        let mask = flat_out(py, &Column::bools(mask))?;
        let mask = mask.call_method1("reshape", (PyTuple::new(py, slf.get().inner.shape())?,))?;
        Ok((StringCoord::__getitem__(slf, &mask)?, mask))
    }

    /// The labels equal to one of these, or matched by one that is a glob,
    /// and the mask of them.
    fn by_values<'py>(
        slf: &Bound<'py, Self>,
        array: &Bound<'py, PyAny>,
    ) -> PyResult<(Py<PyAny>, Bound<'py, PyAny>)> {
        let py = slf.py();
        let np = numpy(py)?;
        let flat = np
            .getattr("asarray")?
            .call1((array,))?
            .call_method0("ravel")?;
        let kind: String = flat.getattr("dtype")?.getattr("kind")?.extract()?;
        if flat.len()? > 0 && numbers(&flat, &kind)? {
            return Err(refused(
                py,
                &format!("selection by number. {TEXT_SELECTORS}"),
            ));
        }
        if !matches!(kind.as_str(), "U" | "O") {
            // numpy's isin, as dascore's: other dtypes meet text by a rule
            // that turns on their length
            let mask = np.getattr("isin")?.call1((slf.get().values(py)?, flat))?;
            return Ok((StringCoord::__getitem__(slf, &mask)?, mask));
        }
        // text alone equals a label, as numpy compares them
        let (mut probes, mut globs): (Vec<Vec<u8>>, _) = (vec![], vec![]);
        for x in flat.try_iter()? {
            if let Ok(text) = x?.cast_into::<PyString>() {
                probes.push(label(&text)?);
                globs.extend(glob(&text)?);
            }
        }
        let mask = slf.get().run(py, |c| c.among(&probes, &globs))?;
        StringCoord::kept(slf, mask)
    }
}

/// The glob a string spells, None where it holds none of a glob's
/// characters.
fn glob(text: &Bound<'_, PyString>) -> PyResult<Option<Glob>> {
    let points = points(text)?;
    let special = |c: &u32| (*b"*?[").map(u32::from).contains(c);
    Ok(points.iter().any(special).then(|| Glob::of(&points)))
}

/// A Python string's code points, a lone surrogate among them.
fn points(text: &Bound<'_, PyString>) -> PyResult<Vec<u32>> {
    if let Ok(s) = text.to_str() {
        return Ok(s.chars().map(u32::from).collect());
    }
    let wide = text.call_method1("encode", ("utf-32-le", "surrogatepass"))?;
    let bytes = wide.cast::<PyBytes>()?.as_bytes();
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect())
}

/// A Python string as a label is held: its UTF-8, a lone surrogate's too.
fn label(text: &Bound<'_, PyString>) -> PyResult<Vec<u8>> {
    match text.to_str() {
        Ok(s) => Ok(s.as_bytes().to_vec()),
        Err(_) => Ok(encoded(points(text)?)),
    }
}

/// What a string coordinate is selected by, as dascore's messages say it.
const TEXT_SELECTORS: &str = "Pass a label, a pattern such as 'HH*', or an array of labels; \
    samples=True selects by position";

/// Whether an array of values holds a number, which equals no label; a null
/// among objects is a missing label.
fn numbers(flat: &Bound<'_, PyAny>, kind: &str) -> PyResult<bool> {
    if kind != "O" {
        return Ok("biufcmM".contains(kind));
    }
    let null = python!(flat.py(), "pandas", "isnull")?;
    for x in flat.try_iter()? {
        let x = x?;
        let text = x.is_instance_of::<PyString>() || x.is_instance_of::<PyBytes>();
        if !text && !null.call1((x,))?.is_truthy()? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether a selector is a range, one open at both ends keeping every
/// label; refused where an end is given.
fn open_range(args: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = args.py();
    let slice = args.is_instance_of::<PySlice>();
    if !(slice || args.is_instance_of::<PyTuple>() || args.is(py.Ellipsis())) {
        return Ok(false);
    }
    if !(slice && !args.getattr("step")?.is_none()) {
        let pair = python!(py, "dasrust._borrowed", "sanitize_range_param")?.call1((args,))?;
        if pair.get_item(0)?.is_none() && pair.get_item(1)?.is_none() {
            return Ok(true);
        }
    }
    Err(no_range(py))
}

/// The refusal of a range along labels of text.
pub fn no_range(py: Python<'_>) -> PyErr {
    refused(py, &format!("range selection. {TEXT_SELECTORS}"))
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

/// The methods dascore's generic `_CoordModel` implementation serves on a
/// string coordinate, reading only its public surface.
const GENERIC: [&str; 18] = [
    "order",
    "_get_slice_tuple",
    "_get_index_values",
    "_samples_in",
    "_order_by_value_array",
    "_order_by_sample_array",
    "_get_value_index",
    "_select_by_array",
    "_select_by_samples",
    "_select_by_sample_array",
    "get_sample_count",
    "get_discontinuities",
    "_gap_tolerance",
    "approx_equal",
    "_stated_bounds",
    "_summary_fields",
    "_summary_update",
    "align_to",
];

#[pymethods]
impl StringCoord {
    /// A string coordinate of these labels, validated as dascore's model
    /// validates them. See
    /// <https://dascore.org/api/dascore/core/coords/CoordString.html>.
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn __new__(py: Python<'_>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<StringCoord> {
        let theirs = python!(py, "dascore.extensions", "CoordString")?.call((), kwargs)?;
        string_coord(&theirs.getattr("values")?)
    }

    /// The coordinate fields describe, validated as dascore validates them.
    #[classmethod]
    #[pyo3(signature = (obj, **kwargs))]
    fn model_validate<'py>(
        cls: &Bound<'py, pyo3::types::PyType>,
        obj: &Bound<'py, PyAny>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // an instance validates as itself, as pydantic's does
        if obj.cast::<StringCoord>().is_ok() {
            return Ok(obj.clone());
        }
        let class = python!(cls.py(), "dascore.extensions", "CoordString")?;
        let theirs = class.call_method("model_validate", (obj,), kwargs)?;
        view::from_dascore(&theirs)
    }

    /// dascore's generic methods (`GENERIC`), bound to this coordinate.
    fn __getattr__<'py>(slf: &Bound<'py, Self>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        if !GENERIC.contains(&name) {
            let msg = format!("'CoordString' object has no attribute '{name}'");
            return Err(PyAttributeError::new_err(msg));
        }
        let method = python!(py, "dasrust._borrowed", "_CoordModel")?.getattr(name)?;
        python!(py, "types", "MethodType")?.call1((method, slf))
    }

    /// Whether dascore's generic methods may find labels by a sorted search,
    /// which they do of numbers and times alone.
    fn _can_search(&self, _labels: &Bound<'_, PyAny>) -> bool {
        false
    }

    /// The labels, as a read-only array.
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        store_array(py, self.inner.store())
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
        dtype_out(py, &store_dtype(self.inner.store()))
    }

    /// The number of dimensions.
    #[getter]
    fn ndim(&self) -> usize {
        self.inner.shape().len()
    }

    /// The number of labels.
    #[getter]
    fn size<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::convert::size_out(py, self.inner.shape())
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
    fn degenerate<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        degenerate_out(py, self.inner.shape())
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
    fn min<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.extreme(py, false)
    }

    /// The greatest label as numpy's str scalar, or None.
    fn max<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.extreme(py, true)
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
        let py = slf.py();
        if relative.0 {
            return Err(refused(py, "relative selection"));
        }
        if args.is_none() {
            return Ok((slf.clone().into_any().unbind(), slice_all(py)?));
        }
        let array = args.is_instance(&numpy(py)?.getattr("ndarray")?)?;
        if !(array || samples.0) {
            if open_range(args)? {
                return Ok((slf.clone().into_any().unbind(), slice_all(py)?));
            }
            if let Some(mask) = StringCoord::matching(slf, args)? {
                return StringCoord::kept(slf, mask);
            }
            let set = args.is_instance_of::<PySet>() || args.is_instance_of::<PyFrozenSet>();
            let items = match set {
                // objects, so a number among text stays one
                true => {
                    let items = args.try_iter()?.collect::<PyResult<Vec<_>>>()?;
                    numpy(py)?.call_method1("array", (items, "O"))?
                }
                false => PyList::new(py, [args])?.into_any(),
            };
            return StringCoord::by_values(slf, &items);
        }
        let given = PyTuple::new(py, [args])?;
        let out = if array {
            let kwargs = PyDict::new(py);
            kwargs.set_item("samples", samples.0)?;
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
            python!(slf.py(), "dascore.extensions", "CoordString")?,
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
        let how = reduce_in(slf.as_any(), dim_reduce)?;
        let limit = max_index_runs(py)?;
        let inner = &slf.get().inner;
        let made = engine(py, None, inner.store().size(), || {
            request::reduce_text(inner, how, limit)
        })?;
        made.map(|m| coord_out(py, m)).transpose()
    }

    /// The coordinate's summary.
    #[doc = doc_url!("to_summary")]
    #[pyo3(signature = (dims=Maybe::Omitted))]
    fn to_summary<'py>(slf: &Bound<'py, Self>, dims: Maybe<'py>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let dims = dims.or(PyTuple::empty(py).into_any());
        let summary = StringCoord::base(slf, "to_summary", &PyTuple::new(py, [dims])?, None)?;
        let fields = python!(py, "builtins", "dict")?.call1((&summary,))?;
        let fields = fields.cast::<PyDict>()?;
        fields.set_item("_fields_set", summary.getattr("model_fields_set")?)?;
        summary_out(fields)
    }

    fn _seams<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        PyList::empty(py)
    }

    #[pyo3(signature = (value, forward=Truth(true)))]
    fn _get_index(&self, py: Python<'_>, value: &Bound<'_, PyAny>, forward: Truth) -> PyResult<()> {
        let _ = (value, forward);
        let msg = "CoordString does not support indexing by value. Pass positions with \
                   samples=True, along sorted labels.";
        Err(to_py(py, Error::coord(msg), None))
    }

    /// The index of positions; text has no next label.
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
        if !samples.0 {
            slf.get()._get_index(py, value, Truth(true))?;
        }
        let args = (value, true, allow_out_of_bounds.0, relative.0).into_pyobject(py)?;
        StringCoord::base(slf, "get_next_index", &args, None)
    }

    /// The labels sorted, and the indexer that sorts them.
    #[doc = doc_url!("sort")]
    #[pyo3(signature = (reverse=Truth(false)))]
    fn sort<'py>(
        slf: &Bound<'py, Self>,
        reverse: Truth,
    ) -> PyResult<(Py<PyAny>, Bound<'py, PyAny>)> {
        let py = slf.py();
        let mut inds = numpy(py)?
            .getattr("argsort")?
            .call1((slf.get().values(py)?,))?;
        if reverse.0 {
            inds = inds.get_item(slice_out(
                py,
                Slice {
                    step: Some(-1),
                    ..Slice::ALL
                },
            )?)?;
        }
        Ok((StringCoord::__getitem__(slf, &inds)?, inds))
    }

    /// String coordinates do not support range calculations.
    #[pyo3(signature = (extend=Truth(true)))]
    fn coord_range(&self, py: Python<'_>, extend: Truth) -> PyResult<()> {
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
        Ok(slf.clone().into_any().unbind())
    }

    /// String coordinates cannot be converted between units.
    fn convert_units(slf: &Bound<'_, Self>, units: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        if edge::units_match(&none(py), units)? {
            return Ok(slf.clone().into_any().unbind());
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
        StringCoord::convert_units(slf, &edge::simplest(&none(py))?)
    }

    /// String coordinates have no grid to snap to.
    #[pyo3(signature = (step=None, max_shift=None, warn=Truth(false)))]
    fn snap(
        slf: &Bound<'_, Self>,
        step: Option<&Bound<'_, PyAny>>,
        max_shift: Option<&Bound<'_, PyAny>>,
        warn: Truth,
    ) -> Py<PyAny> {
        let _ = (step, max_shift, warn);
        slf.clone().into_any().unbind()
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
        let fields = PyDict::new(py);
        for (key, value) in kwargs
            .map(|k| k.iter().collect::<Vec<_>>())
            .unwrap_or_default()
        {
            let stated = match key.extract::<String>()?.as_str() {
                "shape" => this.shape(py)?.into_any(),
                "dtype" => this.dtype(py)?,
                "values" => this.values(py)?,
                _ => none(py),
            };
            if !crate::helpers::all_close(&value, &stated)?.is_truthy()? {
                fields.set_item(key, value)?;
            }
        }
        let units = fields.get_item("units")?;
        let values = fields.get_item("values")?;
        for key in ["units", "dtype", "values"] {
            if fields.contains(key)? {
                fields.del_item(key)?;
            }
        }
        let mut out = slf.clone().into_any();
        if !fields.is_empty() || values.is_some() {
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
        let shape: Vec<usize> = slf.getattr("shape")?.extract()?;
        let axes = edge::empty_axes(axes)?;
        let shape = index::emptied_shape(&shape, axes.as_deref())
            .map_err(|e| to_py(py, e, Some(slf.as_any())))?;
        let data = numpy(py)?
            .getattr("empty")?
            .call1((PyTuple::new(py, shape)?, slf.get().dtype(py)?))?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("data", data)?;
        get_coord_with(&kwargs)
    }

    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let theirs = other.is_instance(python!(py, "dascore.extensions", "CoordString")?)?;
        if other.cast::<StringCoord>().is_err() && !theirs {
            return not_equal(other, other.cast::<Coord>().is_ok());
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
        Err(unhashable())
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

    /// The facts the coordinate's display states, as the twin states them.
    fn _repr_fields<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        StringCoord::twin(slf)?.call_method0("_repr_fields")
    }

    /// The colour the coordinate's display takes, as the twin's.
    #[getter]
    fn _rich_style<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        StringCoord::twin(slf)?.getattr("_rich_style")
    }

    fn __str__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyString>> {
        StringCoord::__rich__(slf)?.str()
    }

    fn __repr__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyString>> {
        StringCoord::__str__(slf)
    }

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        let py = slf.py();
        let rebuild = py.import("dasrust._engine")?.getattr("string_coord")?;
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

    /// The coordinate's fields as JSON, in dascore's layout.
    #[pyo3(signature = (**kwargs))]
    fn model_dump_json<'py>(
        slf: &Bound<'py, Self>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        StringCoord::twin(slf)?.call_method("model_dump_json", (), kwargs)
    }

    /// A copy, its fields updated as dascore's `model_copy` updates them.
    #[pyo3(signature = (**kwargs))]
    fn model_copy<'py>(
        slf: &Bound<'py, Self>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        view::copied(StringCoord::twin(slf)?, kwargs)
    }

    /// Refused as dascore's frozen model refuses it.
    fn __setattr__(slf: &Bound<'_, Self>, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        StringCoord::twin(slf)?.setattr(name, value)
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.twin.traverse(&visit)
    }
}
