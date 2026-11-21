//! The coordinate manager, `daso3.CoordManager`, with dascore's API.

use std::sync::Arc;

use daso3_core::coords::error::{Error, Kind, Result as CoreResult};
use daso3_core::manager::build;
use daso3_core::manager::index::Key;
use daso3_core::manager::update::{self, Update};
use daso3_core::manager::{Coord, CoordManager, Entry, reshape, select};
use pyo3::exceptions::PyAttributeError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PySet, PySlice, PyTuple};

use crate::convert::numpy;
use crate::edge;
use crate::errors::engine_with;
use crate::managed::{self, Known, iterate, key_in, strings};
use crate::py::{Truth, max_index_runs, obj};
use crate::twin::Twin;
use crate::view;

/// A coordinate manager held by the engine, with its public coordinates.
/// See <https://dascore.org/api/dascore/core/coordmanager/CoordManager.html>.
#[pyclass(frozen, weakref, name = "CoordManager", module = "daso3.core")]
pub struct Manager {
    pub inner: Arc<CoordManager>,
    coords: Vec<Py<PyAny>>,
    coord_map: PyOnceLock<Py<PyAny>>,
    dim_map: PyOnceLock<Py<PyAny>>,
    twin: Twin,
}

/// How many labels a manager holds, which decides whether a call on it
/// runs detached.
fn samples(cm: &CoordManager) -> usize {
    cm.entries.iter().map(|e| e.coord.size()).sum()
}

fn frozen<'py>(dict: Bound<'py, PyDict>) -> PyResult<Bound<'py, PyAny>> {
    python!(dict.py(), "dascore.utils.mapping", "FrozenDict")?.call1((dict,))
}

fn pairs(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<(String, String)>> {
    kwargs.map_or(Ok(vec![]), |k| {
        k.iter()
            .map(|(a, b)| Ok((a.extract()?, b.extract()?)))
            .collect()
    })
}

fn kwargs_or<'py>(py: Python<'py>, kwargs: Option<&Bound<'py, PyDict>>) -> Bound<'py, PyDict> {
    kwargs.cloned().unwrap_or_else(|| PyDict::new(py))
}

/// `array[key]` along the union of the keys (`_apply_union_indexers`).
fn indexed<'py>(key: &Bound<'py, PyAny>, array: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    python!(key.py(), "dascore.utils.misc", "_apply_union_indexers")?.call1((key, array))
}

/// A missing step as a typed null, as `PatchAttrs.flat_dump` writes one.
fn typed_step<'py>(
    step: Bound<'py, PyAny>,
    start: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = step.py();
    if !step.is_none() {
        return Ok(step);
    }
    let np = numpy(py)?;
    let time = start.is_instance(np.getattr("datetime64")?.as_any())?
        || start.is_instance(np.getattr("timedelta64")?.as_any())?;
    if time {
        return np.getattr("timedelta64")?.call1(("NaT", "ns"));
    }
    let float = start.is_instance_of::<pyo3::types::PyFloat>()
        || start.is_instance(np.getattr("floating")?.as_any())?;
    if float {
        return np.getattr("nan");
    }
    Ok(py.None().into_bound(py))
}

/// Values by name: a group's coordinates, or its dimensions' keys.
type Named<'py> = Vec<(String, Bound<'py, PyAny>)>;

/// What a selection does: the operation, its flags, and whether to compose
/// the positional indexers on the original grid.
struct How {
    operation: &'static str,
    relative: bool,
    samples: bool,
    drop: bool,
}

impl Manager {
    /// A manager the engine built, its coordinates made public.
    pub fn from_core(py: Python<'_>, inner: CoordManager) -> PyResult<Py<Manager>> {
        Py::new(py, Manager::made(py, Arc::new(inner), &Known::default())?)
    }

    fn made(py: Python<'_>, inner: Arc<CoordManager>, known: &Known) -> PyResult<Manager> {
        let coords = inner
            .entries
            .iter()
            .map(|e| known.public(py, &e.coord))
            .collect::<PyResult<_>>()?;
        Ok(Manager {
            inner,
            coords,
            coord_map: PyOnceLock::new(),
            dim_map: PyOnceLock::new(),
            twin: Twin::default(),
        })
    }

    /// The Python object of a result: this one where it is unchanged.
    fn result(
        slf: &Bound<'_, Self>,
        out: Arc<CoordManager>,
        mut known: Known,
    ) -> PyResult<Py<Manager>> {
        if Arc::ptr_eq(&out, &slf.get().inner) {
            return Ok(slf.clone().unbind());
        }
        let py = slf.py();
        let this = slf.get();
        known.extend(Known::of(py, &this.inner.entries, &this.coords));
        Py::new(py, Manager::made(py, out, &known)?)
    }

    /// An engine call on this manager (see `engine`).
    fn call<'py, T: Send>(
        slf: &Bound<'py, Self>,
        inputs: &[Bound<'py, PyAny>],
        f: impl FnOnce(&Arc<CoordManager>) -> CoreResult<T> + Send,
    ) -> PyResult<T> {
        let cm = &slf.get().inner;
        engine_with(slf.py(), None, inputs, samples(cm), || f(cm))
    }

    /// A reshaping call, its result this manager where unchanged.
    fn reshaped(
        slf: &Bound<'_, Self>,
        f: impl FnOnce(&Arc<CoordManager>) -> CoreResult<Arc<CoordManager>> + Send,
    ) -> PyResult<Py<Manager>> {
        let out = Manager::call(slf, &[], f)?;
        Manager::result(slf, out, Known::default())
    }

    fn named(slf: &Bound<'_, Self>, name: &str) -> PyResult<Py<PyAny>> {
        Manager::call(slf, &[], |cm| cm.coord(name).map(|_| ()))?;
        let this = slf.get();
        let at = this
            .inner
            .entries
            .iter()
            .position(|e| e.name == name)
            .expect("held");
        Ok(this.coords[at].clone_ref(slf.py()))
    }

    /// A coordinate a query asks, refused unless 1-D (`_ensure_1d_coord`).
    fn queried(slf: &Bound<'_, Self>, name: &str) -> PyResult<Py<PyAny>> {
        let out = Manager::named(slf, name)?;
        let ndim = slf.get().inner.coord(name).map(Coord::ndim).unwrap_or(1);
        if ndim != 1 {
            let msg = format!(
                "Only 1 dimensional coordinates can be used for selection; {name} has {ndim} \
                 dimensions. Use a mask instead, such as patch.where(cond) with cond built \
                 from patch.get_array({}).",
                daso3_core::manager::py_repr(name)
            );
            let class = python!(slf.py(), "dascore.exceptions", "CoordError")?;
            return Err(PyErr::from_value(class.call1((msg,))?));
        }
        Ok(out)
    }

    /// The manager's update, `grid` the dimensions whose cell edges drop.
    fn updated(
        slf: &Bound<'_, Self>,
        kwargs: Option<&Bound<'_, PyDict>>,
        grid: Vec<String>,
    ) -> PyResult<Py<Manager>> {
        let py = slf.py();
        let mut known = Known::default();
        let coord_map = Manager::coord_map(slf.get(), py)?.into_bound(py);
        let dims = Manager::dims(slf.get(), py)?;
        let change: Update =
            managed::update(&coord_map, &dims, &kwargs_or(py, kwargs), grid, &mut known)?;
        let limit = max_index_runs(py)?;
        let out = Manager::call(slf, &[], |cm| update::update(cm, change, limit))?;
        Manager::result(slf, out, known)
    }

    /// A group's selected coordinates and the positional key of each dimension.
    fn resolved<'py>(
        slf: &Bound<'py, Self>,
        queries: &Bound<'py, PyDict>,
        group: &[String],
        how: &How,
    ) -> PyResult<(Named<'py>, Named<'py>)> {
        let py = slf.py();
        let mut chosen = vec![];
        let mut raw = vec![];
        if how.operation == "isel" {
            for dim in group {
                raw.push((dim.clone(), queries.get_item(dim)?.expect("a query")));
            }
        } else {
            let kwargs = PyDict::new(py);
            kwargs.set_item("relative", how.relative)?;
            kwargs.set_item("samples", how.samples)?;
            for name in group {
                let coord = Manager::queried(slf, name)?.into_bound(py);
                let query = queries.get_item(name)?.expect("a query");
                let out = coord.call_method(how.operation, (query,), Some(&kwargs))?;
                chosen.push((name.clone(), out.get_item(0)?));
                let dims = &slf
                    .get()
                    .inner
                    .require(name)
                    .map_err(|e| crate::errors::to_py(py, e, None))?
                    .dims;
                if let Some(dim) = dims.first() {
                    raw.push((dim.clone(), out.get_item(1)?));
                }
            }
        }
        let positional = python!(py, "dascore.utils.indexing", "positional_indexer")?;
        let mut keys = vec![];
        for (dim, value) in raw {
            let size = slf
                .get()
                .inner
                .coord(&dim)
                .map_err(|e| crate::errors::to_py(py, e, None))?
                .length()
                .map_err(|e| crate::errors::to_py(py, e, None))?;
            keys.push((dim, positional.call1((value, size))?));
        }
        Ok((chosen, keys))
    }

    /// `_select`: each group of queries applied in turn, the positional
    /// indexers composed on the original grid into `indexers` where given.
    fn selected<'py>(
        slf: &Bound<'py, Self>,
        queries: &Bound<'py, PyDict>,
        array: Bound<'py, PyAny>,
        how: How,
        indexers: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<(Py<Manager>, Bound<'py, PyAny>)> {
        let py = slf.py();
        let names = strings(queries.keys().as_any())?;
        if how.relative || how.samples {
            let inputs = [queries.clone().into_any()];
            Manager::call(slf, &inputs, |cm| select::check_relative(cm, &names))?;
        }
        let groups = if how.operation == "isel" {
            vec![names]
        } else {
            select::groups(&slf.get().inner, &names)
        };
        let original = slf.get().inner.clone();
        let sizes = original
            .shape()
            .map_err(|e| crate::errors::to_py(py, e, None))?;
        let compose = python!(py, "dascore.utils.indexing", "compose_indexers")?;
        let all = py.get_type::<PySlice>().call1((py.None(), py.None()))?;
        let limit = max_index_runs(py)?;
        let mut cm = slf.clone();
        let mut array = array;
        for group in groups.into_iter().filter(|g| !g.is_empty()) {
            let (chosen, keys) = Manager::resolved(&cm, queries, &group, &how)?;
            if let Some(indexers) = indexers {
                for (dim, key) in &keys {
                    let at = original
                        .dims
                        .iter()
                        .position(|d| d == dim)
                        .expect("a dimension");
                    let previous = indexers.get_item(dim)?.unwrap_or_else(|| all.clone());
                    indexers.set_item(dim, compose.call1((sizes[at], previous, key))?)?;
                }
            }
            let dims = cm.get().inner.dims.clone();
            let key = dims.iter().map(|d| {
                keys.iter()
                    .find(|(k, _)| k == d)
                    .map_or_else(|| all.clone(), |(_, v)| v.clone())
            });
            let key = PyTuple::new(py, key)?;
            let mut known = Known::default();
            let mut picked = vec![];
            for (name, coord) in &chosen {
                picked.push((name.clone(), known.add(coord)?));
            }
            let positions = keys
                .iter()
                .map(|(dim, k)| Ok((dim.clone(), key_in(k)?)))
                .collect::<PyResult<Vec<(String, Key)>>>()?;
            let drop = how.drop;
            let out = Manager::call(&cm, &[], |m| {
                select::apply(m, picked, &positions, drop, limit).map(Arc::new)
            })?;
            cm = Manager::result(&cm, out, known)?.into_bound(py);
            array = indexed(key.as_any(), &array)?;
        }
        Ok((cm.unbind(), array))
    }

    /// `set_units` or `convert_units` of the coordinates named.
    fn units(
        slf: &Bound<'_, Self>,
        kwargs: Option<&Bound<'_, PyDict>>,
        method: &str,
    ) -> PyResult<Py<Manager>> {
        let py = slf.py();
        let kwargs = kwargs_or(py, kwargs);
        let names = strings(kwargs.keys().as_any())?;
        let mut known = Known::default();
        let mut new = vec![];
        for (name, key) in reshape::unit_targets(&slf.get().inner, &names) {
            let coord = Manager::named(slf, &name)?.into_bound(py);
            let out = coord.call_method1(method, (kwargs.get_item(&key)?.expect("a unit"),))?;
            if !out.is(&coord) {
                new.push((name, known.add(&out)?));
            }
        }
        let out = Manager::call(slf, &[], |cm| reshape::replaced(cm, new))?;
        Manager::result(slf, out, known)
    }

    /// The dascore manager holding these coordinates' twins, not validated
    /// again, built once.
    fn twin<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        slf.get().twin.get(py, || {
            let this = slf.get();
            let coords = PyDict::new(py);
            for (entry, coord) in this.inner.entries.iter().zip(&this.coords) {
                coords.set_item(&entry.name, view::twin_of(coord.bind(py))?)?;
            }
            let kwargs = [
                ("dims", Manager::dims(this, py)?.into_any()),
                ("scalar", obj(py, this.inner.scalar)?),
                ("coord_map", frozen(coords)?),
                ("dim_map", Manager::dim_map(this, py)?.into_bound(py)),
            ];
            let class = python!(py, "dascore.core.coordmanager", "CoordManager")?;
            crate::py::call_kw(&class.getattr("model_construct")?, (), &kwargs)
        })
    }
}

/// The dascore API page of a manager member, for docstrings.
macro_rules! doc_url {
    ($name:literal) => {
        concat!(
            "See <https://dascore.org/api/dascore/core/coordmanager/CoordManager/",
            $name,
            ".html>."
        )
    };
}

#[pymethods]
impl Manager {
    #[new]
    #[pyo3(signature = (*, dims, coord_map, dim_map, scalar=false))]
    fn __new__(
        py: Python<'_>,
        dims: &Bound<'_, PyAny>,
        coord_map: &Bound<'_, PyAny>,
        dim_map: &Bound<'_, PyAny>,
        scalar: bool,
    ) -> PyResult<Manager> {
        let mut known = Known::default();
        let mut entries = vec![];
        for item in coord_map.call_method0("items")?.try_iter()? {
            let (name, coord): (String, Bound<'_, PyAny>) = item?.extract()?;
            let public = edge::public(&coord)?.unwrap_or_else(|| py.None().into_bound(py));
            entries.push(Entry {
                dims: strings(&dim_map.get_item(&name)?)?,
                coord: known.add(&public)?,
                name,
            });
        }
        let dims = strings(dims)?;
        let samples = entries.iter().map(|e| e.coord.size()).sum();
        let out = engine_with(py, None, &[], samples, || {
            CoordManager::new(dims, entries, scalar)
        })?;
        Manager::made(py, Arc::new(out), &known)
    }

    /// The dimension names.
    #[getter]
    fn dims<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.dims)
    }

    /// Whether the data is a scalar.
    #[getter]
    fn scalar(&self) -> bool {
        self.inner.scalar
    }

    /// The data's shape.
    #[getter]
    fn shape<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let shape = Manager::call(slf, &[], |cm| cm.shape())?;
        PyTuple::new(slf.py(), shape)
    }

    /// The data's size.
    #[getter]
    fn size(slf: &Bound<'_, Self>) -> PyResult<usize> {
        Ok(Manager::call(slf, &[], |cm| cm.shape())?.iter().product())
    }

    /// The number of dimensions.
    #[getter]
    fn ndim(&self) -> usize {
        self.inner.dims.len()
    }

    /// `{name: coordinate}`, made once.
    #[getter]
    fn coord_map(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let out = self.coord_map.get_or_try_init(py, || {
            let dict = PyDict::new(py);
            for (entry, coord) in self.inner.entries.iter().zip(&self.coords) {
                dict.set_item(&entry.name, coord)?;
            }
            Ok::<_, PyErr>(frozen(dict)?.unbind())
        })?;
        Ok(out.clone_ref(py))
    }

    /// `{name: dims}`, made once.
    #[getter]
    fn dim_map(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let out = self.dim_map.get_or_try_init(py, || {
            let dict = PyDict::new(py);
            for entry in &self.inner.entries {
                dict.set_item(&entry.name, PyTuple::new(py, &entry.dims)?)?;
            }
            Ok::<_, PyErr>(frozen(dict)?.unbind())
        })?;
        Ok(out.clone_ref(py))
    }

    /// `{dimension: the coordinates along it}`.
    #[getter]
    fn dim_to_coord_map<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let dict = PyDict::new(py);
        for (dim, names) in self.inner.dim_to_coord_map() {
            dict.set_item(dim, PyTuple::new(py, names)?)?;
        }
        frozen(dict)
    }

    /// `{name: shape}`.
    #[getter]
    fn coord_shapes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let dict = PyDict::new(py);
        for entry in &self.inner.entries {
            dict.set_item(&entry.name, PyTuple::new(py, entry.coord.shape())?)?;
        }
        frozen(dict)
    }

    fn __getitem__(slf: &Bound<'_, Self>, item: &str) -> PyResult<Py<PyAny>> {
        Manager::named(slf, item)
    }

    fn __getattr__(slf: &Bound<'_, Self>, item: &str) -> PyResult<Py<PyAny>> {
        match Manager::named(slf, item) {
            Ok(out) => Ok(out),
            Err(e) => {
                let message = if item.starts_with('_') {
                    format!("dascore private `{item}` is not provided by daso3")
                } else {
                    e.value(slf.py()).str()?.to_string()
                };
                Err(PyAttributeError::new_err(message))
            }
        }
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.coord_map(py)?
            .bind(py)
            .call_method0("items")?
            .try_iter()
            .map(Bound::into_any)
    }

    /// `(name, (dims, coord))` of each coordinate, which dascore's own
    /// conversion reads from a manager that is not its class.
    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.get_coord_tuple_map(py)?.call_method0("items")
    }

    fn __contains__(&self, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        let name = key.extract::<String>();
        Ok(name.is_ok_and(|n| self.inner.entries.iter().any(|e| e.name == n)))
    }

    /// The manager with these coordinates updated.
    #[doc = doc_url!("update")]
    #[pyo3(signature = (**kwargs))]
    fn update(slf: &Bound<'_, Self>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Py<Manager>> {
        Manager::updated(slf, kwargs, vec![])
    }

    /// The manager with these coordinates updated.
    #[doc = doc_url!("update_coords")]
    #[pyo3(signature = (**kwargs))]
    fn update_coords(
        slf: &Bound<'_, Self>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<Manager>> {
        Manager::updated(slf, kwargs, vec![])
    }

    #[pyo3(signature = (*dims, **kwargs))]
    fn _update_grid(
        slf: &Bound<'_, Self>,
        dims: Vec<String>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<Manager>> {
        Manager::updated(slf, kwargs, dims)
    }

    /// Drop, with a warning, the non-dimensional coordinates along a dimension.
    #[pyo3(signature = (dim, action))]
    fn drop_associated(
        slf: &Bound<'_, Self>,
        dim: &str,
        action: Option<&str>,
    ) -> PyResult<Py<Manager>> {
        Manager::reshaped(slf, |cm| update::drop_associated(cm, dim, action))
    }

    /// The manager sorted along these coordinates, and the data with it.
    #[doc = doc_url!("sort")]
    #[pyo3(signature = (*coords, array=None, reverse=Truth(false)))]
    fn sort<'py>(
        slf: &Bound<'py, Self>,
        coords: Vec<String>,
        array: Option<Bound<'py, PyAny>>,
        reverse: Truth,
    ) -> PyResult<(Py<Manager>, Bound<'py, PyAny>)> {
        let reverse = reverse.0;
        let py = slf.py();
        let array = array.unwrap_or_else(|| py.None().into_bound(py));
        let given = if coords.is_empty() {
            None
        } else {
            Some(coords)
        };
        let names = Manager::call(slf, &[], |cm| reshape::sort_plan(cm, given, reverse))?;
        if names.is_empty() {
            return Ok((slf.clone().unbind(), array));
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("reverse", reverse)?;
        let mut known = Known::default();
        let mut sorts = vec![];
        let mut indexers = vec![];
        for name in names {
            let out = Manager::named(slf, &name)?.into_bound(py).call_method(
                "sort",
                (),
                Some(&kwargs),
            )?;
            let indexer = out.get_item(1)?;
            sorts.push((name, known.add(&out.get_item(0)?)?, key_in(&indexer)?));
            indexers.push(indexer);
        }
        let limit = max_index_runs(py)?;
        let (out, axes) = Manager::call(slf, &[], |cm| reshape::sorted(cm, sorts, limit))?;
        let mut array = array;
        let ndim = slf.get().inner.dims.len();
        let all = py.get_type::<PySlice>().call1((py.None(), py.None()))?;
        for (indexer, axis) in indexers.into_iter().zip(axes) {
            if !array.is_none() {
                let key = (0..ndim).map(|i| {
                    if i == axis {
                        indexer.clone()
                    } else {
                        all.clone()
                    }
                });
                array = array.get_item(PyTuple::new(py, key)?)?;
            }
        }
        Ok((Manager::result(slf, out, known)?, array))
    }

    /// The manager with these coordinates sorted and evenly sampled.
    #[doc = doc_url!("snap")]
    #[pyo3(signature = (*coords, array=None, reverse=Truth(false), step=None, max_shift=None))]
    fn snap<'py>(
        slf: &Bound<'py, Self>,
        coords: Vec<String>,
        array: Option<Bound<'py, PyAny>>,
        reverse: Truth,
        step: Option<Bound<'py, PyAny>>,
        max_shift: Option<Bound<'py, PyAny>>,
    ) -> PyResult<(Py<Manager>, Bound<'py, PyAny>)> {
        let reverse = reverse.0;
        let py = slf.py();
        let names = if coords.is_empty() {
            slf.get().inner.dims.clone()
        } else {
            coords
        };
        let (cm, array) = Manager::sort(slf, names.clone(), array, Truth(reverse))?;
        let cm = cm.into_bound(py);
        let kwargs = PyDict::new(py);
        kwargs.set_item("step", step)?;
        kwargs.set_item("max_shift", max_shift)?;
        kwargs.set_item("warn", true)?;
        let mut known = Known::default();
        let mut snapped = vec![];
        for name in names {
            let out = Manager::named(&cm, &name)?.into_bound(py).call_method(
                "snap",
                (),
                Some(&kwargs),
            )?;
            snapped.push((name, known.add(&out)?));
        }
        let limit = max_index_runs(py)?;
        let out = Manager::call(&cm, &[], |m| reshape::snapped(m, snapped, limit))?;
        Ok((Manager::result(&cm, out, known)?, array))
    }

    /// A manager with these parts in place of this one's.
    #[doc = doc_url!("new")]
    #[pyo3(signature = (dims=None, coord_map=None, dim_map=None, **kwargs))]
    fn new(
        slf: &Bound<'_, Self>,
        dims: Option<&Bound<'_, PyAny>>,
        coord_map: Option<&Bound<'_, PyAny>>,
        dim_map: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<Manager>> {
        let py = slf.py();
        let this = slf.get().inner.clone();
        let scalar = match kwargs.map(|k| k.get_item("scalar")).transpose()?.flatten() {
            Some(s) => s.is_truthy()?,
            None => this.scalar,
        };
        let mut known = Known::default();
        let coords: Vec<(String, Coord)> = match coord_map.filter(|c| !c.is_none()) {
            Some(map) => {
                let mut out = vec![];
                for item in map.call_method0("items")?.try_iter()? {
                    let (name, coord): (String, Bound<'_, PyAny>) = item?.extract()?;
                    let public = edge::public(&coord)?.unwrap_or_else(|| py.None().into_bound(py));
                    out.push((name, known.add(&public)?));
                }
                out
            }
            None => this
                .entries
                .iter()
                .map(|e| (e.name.clone(), e.coord.clone()))
                .collect(),
        };
        let dims_of: Vec<(String, Vec<String>)> = match dim_map.filter(|d| !d.is_none()) {
            Some(map) => {
                let mut out = vec![];
                for item in map.call_method0("items")?.try_iter()? {
                    let (name, on): (String, Bound<'_, PyAny>) = item?.extract()?;
                    out.push((name, strings(&on)?));
                }
                out
            }
            None => this
                .entries
                .iter()
                .map(|e| (e.name.clone(), e.dims.clone()))
                .collect(),
        };
        let dims = match dims.filter(|d| !d.is_none()) {
            Some(d) => strings(d)?,
            None => this.dims.clone(),
        };
        let out = Manager::call(slf, &[], |_| {
            let entries = coords
                .into_iter()
                .map(|(name, coord)| {
                    let dims = dims_of
                        .iter()
                        .find(|(n, _)| *n == name)
                        .map(|(_, d)| d.clone())
                        .ok_or_else(|| Error::new(Kind::Key, "{}", vec![name.as_str().into()]))?;
                    Ok(Entry { name, dims, coord })
                })
                .collect::<CoreResult<Vec<_>>>()?;
            CoordManager::new(dims, entries, scalar).map(Arc::new)
        })?;
        Manager::result(slf, out, known)
    }

    /// The manager without these coordinates, and the data with it.
    #[doc = doc_url!("drop_coords")]
    #[pyo3(signature = (*coords, array=None))]
    fn drop_coords<'py>(
        slf: &Bound<'py, Self>,
        coords: &Bound<'py, PyTuple>,
        array: Option<Bound<'py, PyAny>>,
    ) -> PyResult<(Py<Manager>, Bound<'py, PyAny>)> {
        let py = slf.py();
        let array = array.unwrap_or_else(|| py.None().into_bound(py));
        // the names in the order Python's set gives them, as dascore reads them
        let set = PySet::empty(py)?;
        for coord in coords.iter() {
            for name in iterate(&coord)? {
                set.add(name)?;
            }
        }
        let names = strings(set.as_any())?;
        let (out, flags) = Manager::call(slf, &[], |cm| reshape::drop_coords(cm, &names))?;
        let array = match flags {
            Some(flags) => {
                let slice = py.get_type::<PySlice>();
                let parts = flags
                    .iter()
                    .map(|empty| {
                        if *empty {
                            slice.call1((0, 0))
                        } else {
                            slice.call1((py.None(), py.None()))
                        }
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                indexed(PyTuple::new(py, parts)?.as_any(), &array)?
            }
            None => array,
        };
        Ok((Manager::result(slf, out, Known::default())?, array))
    }

    /// The manager with these coordinates disassociated from their dimensions.
    #[doc = doc_url!("disassociate_coord")]
    #[pyo3(signature = (*coord))]
    fn disassociate_coord(slf: &Bound<'_, Self>, coord: Vec<String>) -> PyResult<Py<Manager>> {
        let limit = max_index_runs(slf.py())?;
        Manager::reshaped(slf, |cm| reshape::disassociate(cm, &coord, limit))
    }

    /// The manager without the coordinates no dimension holds.
    #[doc = doc_url!("drop_disassociated_coords")]
    fn drop_disassociated_coords<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Py<Manager>, Bound<'py, PyAny>)> {
        let names = PyTuple::new(slf.py(), reshape::disassociated_names(&slf.get().inner))?;
        Manager::drop_coords(slf, &names, None)
    }

    /// The manager without the coordinates whose names start with `_`.
    #[doc = doc_url!("drop_private_coords")]
    #[pyo3(signature = (array=None))]
    fn drop_private_coords<'py>(
        slf: &Bound<'py, Self>,
        array: Option<Bound<'py, PyAny>>,
    ) -> PyResult<(Py<Manager>, Bound<'py, PyAny>)> {
        let names = PyTuple::new(slf.py(), reshape::private_names(&slf.get().inner))?;
        Manager::drop_coords(slf, &names, array)
    }

    /// The manager with non-dimensional coordinates made dimensions.
    #[doc = doc_url!("set_dims")]
    #[pyo3(signature = (**kwargs))]
    fn set_dims(
        slf: &Bound<'_, Self>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<Manager>> {
        let given = pairs(kwargs)?;
        Manager::reshaped(slf, |cm| reshape::set_dims(cm, &given))
    }

    /// Select on coordinates: the manager and the data with it.
    #[doc = doc_url!("select")]
    #[pyo3(signature = (array=None, relative=Truth(false), samples=Truth(false), **kwargs))]
    fn select<'py>(
        slf: &Bound<'py, Self>,
        array: Option<Bound<'py, PyAny>>,
        relative: Truth,
        samples: Truth,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<(Py<Manager>, Bound<'py, PyAny>)> {
        let relative = relative.0;
        let samples = samples.0;
        let py = slf.py();
        let how = How {
            operation: "select",
            relative,
            samples,
            drop: false,
        };
        let array = array.unwrap_or_else(|| py.None().into_bound(py));
        Manager::selected(slf, &kwargs_or(py, kwargs), array, how, None)
    }

    /// Select on coordinates: the manager and each dimension's positional
    /// indexer on the original grid.
    #[doc = doc_url!("select_indexers")]
    #[pyo3(signature = (*, relative=Truth(false), samples=Truth(false), **kwargs))]
    fn select_indexers<'py>(
        slf: &Bound<'py, Self>,
        relative: Truth,
        samples: Truth,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<(Py<Manager>, Bound<'py, PyDict>)> {
        let relative = relative.0;
        let samples = samples.0;
        let py = slf.py();
        let indexers = PyDict::new(py);
        let how = How {
            operation: "select",
            relative,
            samples,
            drop: false,
        };
        let none = py.None().into_bound(py);
        let (cm, _) = Manager::selected(slf, &kwargs_or(py, kwargs), none, how, Some(&indexers))?;
        Ok((cm, indexers))
    }

    #[pyo3(signature = (queries, array=None, *, operation="select", relative=Truth(false), samples=Truth(false), drop=Truth(false), _indexers=None))]
    #[allow(clippy::too_many_arguments)]
    fn _select<'py>(
        slf: &Bound<'py, Self>,
        queries: &Bound<'py, PyAny>,
        array: Option<Bound<'py, PyAny>>,
        operation: &str,
        relative: Truth,
        samples: Truth,
        drop: Truth,
        _indexers: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<(Py<Manager>, Bound<'py, PyAny>)> {
        let relative = relative.0;
        let samples = samples.0;
        let drop = drop.0;
        let py = slf.py();
        let operation = match operation {
            "isel" => "isel",
            "order" => "order",
            _ => "select",
        };
        let how = How {
            operation,
            relative,
            samples,
            drop,
        };
        let queries = python!(py, "builtins", "dict")?
            .call1((queries,))?
            .cast_into::<PyDict>()?;
        let array = array.unwrap_or_else(|| py.None().into_bound(py));
        Manager::selected(slf, &queries, array, how, _indexers)
    }

    /// Index dimensions by position, reducing scalar-indexed axes.
    #[doc = doc_url!("isel")]
    #[pyo3(signature = (indexers=None, *, array=None, drop=Truth(false), missing_dims="raise", **indexers_kwargs))]
    fn isel<'py>(
        slf: &Bound<'py, Self>,
        indexers: Option<Bound<'py, PyAny>>,
        array: Option<Bound<'py, PyAny>>,
        drop: Truth,
        missing_dims: &str,
        indexers_kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<(Py<Manager>, Bound<'py, PyAny>)> {
        let drop = drop.0;
        let py = slf.py();
        let requested = python!(py, "dascore.utils.indexing", "get_indexers")?.call1((
            indexers,
            kwargs_or(py, indexers_kwargs),
            Manager::dims(slf.get(), py)?,
            missing_dims,
        ))?;
        let requested = python!(py, "builtins", "dict")?
            .call1((requested,))?
            .cast_into::<PyDict>()?;
        let how = How {
            operation: "isel",
            relative: false,
            samples: false,
            drop,
        };
        let array = array.unwrap_or_else(|| py.None().into_bound(py));
        Manager::selected(slf, &requested, array, how, None)
    }

    /// Order coordinates by values: the manager and the data with it.
    #[doc = doc_url!("order")]
    #[pyo3(signature = (array=None, relative=Truth(false), samples=Truth(false), **kwargs))]
    fn order<'py>(
        slf: &Bound<'py, Self>,
        array: Option<Bound<'py, PyAny>>,
        relative: Truth,
        samples: Truth,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<(Py<Manager>, Bound<'py, PyAny>)> {
        let relative = relative.0;
        let samples = samples.0;
        let py = slf.py();
        let how = How {
            operation: "order",
            relative,
            samples,
            drop: false,
        };
        let array = array.unwrap_or_else(|| py.None().into_bound(py));
        Manager::selected(slf, &kwargs_or(py, kwargs), array, how, None)
    }

    /// The manager made broadcastable to a shape.
    #[doc = doc_url!("make_broadcastable_to")]
    #[pyo3(signature = (shape, *, drop_coords=Truth(false)))]
    fn make_broadcastable_to(
        slf: &Bound<'_, Self>,
        shape: &Bound<'_, PyAny>,
        drop_coords: Truth,
    ) -> PyResult<Py<Manager>> {
        let drop_coords = drop_coords.0;
        let py = slf.py();
        let target: Vec<usize> = numpy(py)?
            .getattr("broadcast_shapes")?
            .call1((Manager::shape(slf)?, shape))?
            .extract()?;
        let limit = max_index_runs(py)?;
        Manager::reshaped(slf, |cm| {
            reshape::broadcast(cm, &target, drop_coords, limit)
        })
    }

    #[pyo3(signature = (depth=0))]
    fn _repr_section<'py>(slf: &Bound<'py, Self>, depth: usize) -> PyResult<Bound<'py, PyAny>> {
        Manager::twin(slf)?.call_method1("_repr_section", (depth,))
    }

    fn __rich__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        Manager::twin(slf)?.call_method0("__rich__")
    }

    fn __str__(slf: &Bound<'_, Self>) -> PyResult<String> {
        Ok(Manager::__rich__(slf)?.str()?.to_string())
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        Manager::__str__(slf)
    }

    /// The data axis of a dimension.
    #[doc = doc_url!("get_axis")]
    fn get_axis(slf: &Bound<'_, Self>, dim: &str) -> PyResult<usize> {
        Manager::call(slf, &[], |cm| cm.axis(dim))
    }

    /// Whether another manager's coordinates are approximately equal.
    #[doc = doc_url!("equals")]
    fn equals(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(other) = other.cast::<Manager>() else {
            return Ok(false);
        };
        let other = other.get().inner.clone();
        Manager::call(slf, &[], |cm| reshape::equals(cm, &other))
    }

    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        Manager::equals(slf, other)
    }

    /// The data, checked to fit the coordinates.
    #[doc = doc_url!("validate_data")]
    fn validate_data<'py>(
        slf: &Bound<'py, Self>,
        data: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let data = if data.is_none() {
            numpy(py)?.getattr("asarray")?.call1((PyList::empty(py),))?
        } else {
            data.clone()
        };
        let shape: Vec<usize> = data.getattr("shape")?.extract()?;
        Manager::call(slf, &[], |cm| {
            let own = cm.shape()?;
            if own == shape {
                return Ok(());
            }
            let template = "Data array has a shape of {} which doesnt match the coordinate \
                            manager shape of {}.";
            let args = vec![
                daso3_core::manager::py_ints(&shape).into(),
                daso3_core::manager::py_ints(&own).into(),
            ];
            Err(Error::new(Kind::CoordData, template, args))
        })?;
        Ok(data)
    }

    /// `{name: (dims, coordinate)}`.
    #[doc = doc_url!("get_coord_tuple_map")]
    fn get_coord_tuple_map<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let out = PyDict::new(py);
        for (entry, coord) in self.inner.entries.iter().zip(&self.coords) {
            out.set_item(&entry.name, (PyTuple::new(py, &entry.dims)?, coord))?;
        }
        Ok(out.into_any())
    }

    fn _get_dim_coord_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.get_coord_tuple_map(py)
    }

    fn _get_coord_dims_tuple<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items = self.inner.entries.iter().map(|e| {
            let mut parts = vec![e.name.clone()];
            parts.extend(e.dims.iter().cloned());
            PyTuple::new(py, parts)
        });
        PyTuple::new(py, items.collect::<PyResult<Vec<_>>>()?)
    }

    /// The manager with these units set on its coordinates.
    #[doc = doc_url!("set_units")]
    #[pyo3(signature = (**kwargs))]
    fn set_units(
        slf: &Bound<'_, Self>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<Manager>> {
        Manager::units(slf, kwargs, "set_units")
    }

    /// The manager with its coordinates converted to these units.
    #[doc = doc_url!("convert_units")]
    #[pyo3(signature = (**kwargs))]
    fn convert_units(
        slf: &Bound<'_, Self>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<Manager>> {
        Manager::units(slf, kwargs, "convert_units")
    }

    /// The manager with every coordinate's units simplified.
    #[doc = doc_url!("simplify_units")]
    fn simplify_units(slf: &Bound<'_, Self>) -> PyResult<Py<Manager>> {
        let py = slf.py();
        let mut known = Known::default();
        let mut new = vec![];
        for (entry, coord) in slf.get().inner.entries.iter().zip(&slf.get().coords) {
            let coord = coord.bind(py);
            let out = coord.call_method0("simplify_units")?;
            if !out.is(coord) {
                new.push((entry.name.clone(), known.add(&out)?));
            }
        }
        let out = Manager::call(slf, &[], |cm| reshape::replaced(cm, new))?;
        Manager::result(slf, out, known)
    }

    /// The manager with its dimensions in this order (`...` for the rest).
    #[doc = doc_url!("transpose")]
    #[pyo3(signature = (*dims))]
    fn transpose(slf: &Bound<'_, Self>, dims: &Bound<'_, PyTuple>) -> PyResult<Py<Manager>> {
        let py = slf.py();
        let given = dims
            .iter()
            .map(|d| {
                if d.is(py.Ellipsis()) {
                    Ok(None)
                } else {
                    d.extract().map(Some)
                }
            })
            .collect::<PyResult<Vec<Option<String>>>>()?;
        Manager::reshaped(slf, |cm| reshape::transpose(cm, &given))
    }

    /// The manager with coordinates or dimensions renamed.
    #[doc = doc_url!("rename_coord")]
    #[pyo3(signature = (**kwargs))]
    fn rename_coord(
        slf: &Bound<'_, Self>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<Manager>> {
        let given = pairs(kwargs)?;
        Manager::reshaped(slf, |cm| reshape::rename(cm, &given))
    }

    /// The manager without length-one dimensions.
    #[doc = doc_url!("squeeze")]
    #[pyo3(signature = (dim=None))]
    fn squeeze(slf: &Bound<'_, Self>, dim: Option<&Bound<'_, PyAny>>) -> PyResult<Py<Manager>> {
        let dims = match dim.filter(|d| !d.is_none()) {
            Some(d) => Some(
                iterate(d)?
                    .iter()
                    .map(|x| x.extract())
                    .collect::<PyResult<Vec<String>>>()?,
            ),
            None => None,
        };
        Manager::reshaped(slf, |cm| reshape::squeeze(cm, dims))
    }

    /// The manager subsampled along a dimension, and the data slices.
    #[doc = doc_url!("decimate")]
    #[pyo3(signature = (**kwargs))]
    fn decimate<'py>(
        slf: &Bound<'py, Self>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<(Py<Manager>, Bound<'py, PyTuple>)> {
        let py = slf.py();
        let kwargs = kwargs_or(py, kwargs);
        let int = python!(py, "builtins", "int")?;
        let given = kwargs
            .iter()
            .map(|(name, step)| {
                Ok((
                    name.extract::<String>()?,
                    int.call1((step,))?.extract::<i64>()?,
                ))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let limit = max_index_runs(py)?;
        let out = Manager::reshaped(slf, |cm| reshape::decimate(cm, &given, limit))?;
        let (dim, value) = kwargs
            .iter()
            .next()
            .ok_or_else(|| pyo3::exceptions::PyStopIteration::new_err(()))?;
        let dim: String = dim.extract()?;
        let slice = py.get_type::<PySlice>();
        let steps = out
            .get()
            .inner
            .dims
            .iter()
            .map(|d| {
                let step = if *d == dim {
                    value.clone()
                } else {
                    py.None().into_bound(py)
                };
                slice.call1((py.None(), py.None(), step))
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok((out, PyTuple::new(py, steps)?))
    }

    /// The coordinate names.
    #[doc = doc_url!("keys")]
    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.coord_map(py)?.into_bound(py).call_method0("keys")
    }

    /// `{name: summary}` of every coordinate.
    #[doc = doc_url!("to_summary_dict")]
    fn to_summary_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (entry, coord) in self.inner.entries.iter().zip(&self.coords) {
            let kwargs = PyDict::new(py);
            kwargs.set_item("dims", PyTuple::new(py, &entry.dims)?)?;
            out.set_item(
                &entry.name,
                coord
                    .bind(py)
                    .call_method("to_summary", (), Some(&kwargs))?,
            )?;
        }
        Ok(out)
    }

    fn _get_dim_summary<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        let py = slf.py();
        let dims = &slf.get().inner.dims;
        let info = PyDict::new(py);
        info.set_item("dims", dims.join(","))?;
        for dim in dims {
            let coord = Manager::named(slf, dim)?.into_bound(py);
            let start = coord.call_method0("min")?;
            info.set_item(format!("{dim}_min"), &start)?;
            info.set_item(format!("{dim}_max"), coord.call_method0("max")?)?;
            info.set_item(
                format!("{dim}_step"),
                typed_step(coord.getattr("step")?, &start)?,
            )?;
        }
        Ok(info)
    }

    /// One coordinate.
    #[doc = doc_url!("get_coord")]
    fn get_coord(slf: &Bound<'_, Self>, coord_name: &str) -> PyResult<Py<PyAny>> {
        Manager::named(slf, coord_name)
    }

    /// A coordinate's least label.
    #[doc = doc_url!("min")]
    fn min<'py>(slf: &Bound<'py, Self>, coord_name: &str) -> PyResult<Bound<'py, PyAny>> {
        Manager::named(slf, coord_name)?
            .into_bound(slf.py())
            .call_method0("min")
    }

    /// A coordinate's greatest label.
    #[doc = doc_url!("max")]
    fn max<'py>(slf: &Bound<'py, Self>, coord_name: &str) -> PyResult<Bound<'py, PyAny>> {
        Manager::named(slf, coord_name)?
            .into_bound(slf.py())
            .call_method0("max")
    }

    /// A coordinate's step.
    #[doc = doc_url!("step")]
    fn step<'py>(slf: &Bound<'py, Self>, coord_name: &str) -> PyResult<Bound<'py, PyAny>> {
        Manager::named(slf, coord_name)?
            .into_bound(slf.py())
            .getattr("step")
    }

    /// A coordinate's labels, as an array.
    #[doc = doc_url!("get_array")]
    fn get_array<'py>(slf: &Bound<'py, Self>, coord_name: &str) -> PyResult<Bound<'py, PyAny>> {
        let coord = Manager::named(slf, coord_name)?;
        numpy(slf.py())?.getattr("asarray")?.call1((coord,))
    }

    /// A coordinate's size.
    #[doc = doc_url!("coord_size")]
    fn coord_size<'py>(slf: &Bound<'py, Self>, coord_name: &str) -> PyResult<Bound<'py, PyAny>> {
        Manager::named(slf, coord_name)?
            .into_bound(slf.py())
            .getattr("size")
    }

    /// A coordinate's range as one scalar.
    #[doc = doc_url!("coord_range")]
    fn coord_range<'py>(slf: &Bound<'py, Self>, coord_name: &str) -> PyResult<Bound<'py, PyAny>> {
        Manager::named(slf, coord_name)?
            .into_bound(slf.py())
            .call_method0("coord_range")
    }

    /// The manager with these coordinates flipped.
    #[doc = doc_url!("flip")]
    #[pyo3(signature = (*dims))]
    fn flip(slf: &Bound<'_, Self>, dims: Vec<String>) -> PyResult<Py<Manager>> {
        let limit = max_index_runs(slf.py())?;
        Manager::reshaped(slf, |cm| reshape::flip(cm, &dims, limit))
    }

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        let py = slf.py();
        let this = slf.get();
        let class = py.import("daso3._engine")?.getattr("CoordManager")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("dims", Manager::dims(this, py)?)?;
        kwargs.set_item("coord_map", Manager::coord_map(this, py)?)?;
        kwargs.set_item("dim_map", Manager::dim_map(this, py)?)?;
        kwargs.set_item("scalar", this.inner.scalar)?;
        let rebuild = py.import("daso3._engine")?.getattr("manager_new")?;
        Ok((rebuild, PyTuple::new(py, [class, kwargs.into_any()])?))
    }
}

/// `cls(**kwargs)`: how a pickled manager is built back.
#[pyfunction]
pub fn manager_new<'py>(
    cls: &Bound<'py, PyAny>,
    kwargs: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    cls.call((), Some(kwargs))
}

/// A daso3 manager as it is, a dascore one converted (its coordinates
/// borrowed); else None.
fn manager_of<'py>(value: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, Manager>>> {
    if let Ok(cm) = value.cast::<Manager>() {
        return Ok(Some(cm.clone()));
    }
    let py = value.py();
    if !value.is_instance(python!(py, "dascore.core.coordmanager", "CoordManager")?)? {
        return Ok(None);
    }
    let kwargs = [
        ("dims", value.getattr("dims")?),
        ("coord_map", value.getattr("coord_map")?),
        ("dim_map", value.getattr("dim_map")?),
        ("scalar", value.getattr("scalar")?),
    ];
    let cls = py.get_type::<Manager>();
    let out = crate::py::call_kw(cls.as_any(), (), &kwargs)?;
    Ok(Some(out.cast_into()?))
}

/// A manager from coordinates and dims, or a manager given again.
/// See <https://dascore.org/api/dascore/core/coordmanager/get_coord_manager.html>.
#[pyfunction]
#[pyo3(signature = (coords=None, dims=None, shape=None))]
pub fn get_coord_manager<'py>(
    py: Python<'py>,
    coords: Option<Bound<'py, PyAny>>,
    dims: Option<Bound<'py, PyAny>>,
    shape: Option<Bound<'py, PyAny>>,
) -> PyResult<Py<Manager>> {
    let dims = dims
        .filter(|d| !d.is_none())
        .map(|d| strings(&d))
        .transpose()?;
    let shape: Option<Vec<i64>> = shape
        .filter(|s| !s.is_none())
        .map(|s| s.extract())
        .transpose()?;
    let coords = coords.unwrap_or_else(|| py.None().into_bound(py));
    if let Some(manager) = manager_of(&coords)? {
        return Manager::reshaped(&manager, |cm| build::renamed(cm, dims, shape));
    }
    let names = coords.is_instance(python!(py, "collections.abc", "Mapping")?)?
        && coords
            .try_iter()?
            .all(|k| k.is_ok_and(|k| k.is_instance_of::<pyo3::types::PyString>()));
    let dims = if dims.is_none() && !names {
        Some(vec![])
    } else {
        dims
    };
    let coords = if coords.is_none() {
        PyDict::new(py).into_any()
    } else {
        coords
    };
    let mut known = Known::default();
    let mut inputs = vec![];
    for item in coords.call_method0("items")?.try_iter()? {
        let (name, value): (String, Bound<'_, PyAny>) = item?.extract()?;
        inputs.push(managed::input(name, &value, &mut known)?);
    }
    // the dimensions no coordinate names, in the order Python's set gives them
    let fill = match (&dims, &shape) {
        (Some(d), Some(s)) if !d.is_empty() && !s.is_empty() => {
            let missing = PySet::new(py, d)?.call_method1(
                "__sub__",
                (PySet::new(
                    py,
                    coords.try_iter()?.collect::<PyResult<Vec<_>>>()?,
                )?,),
            )?;
            strings(&missing)?
        }
        _ => vec![],
    };
    let limit = max_index_runs(py)?;
    let count = inputs
        .iter()
        .filter_map(|i| i.coord.as_ref())
        .map(Coord::size)
        .sum();
    let out = engine_with(py, None, &[], count, || {
        build::get_coord_manager(&inputs, dims, shape, &fill, limit)
    })?;
    Py::new(py, Manager::made(py, Arc::new(out), &known)?)
}
