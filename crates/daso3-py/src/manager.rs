//! The coordinate manager as a Python object, and the ways to build one.

use std::sync::Arc;

use daso3_core::coords::error::Result as CoreResult;
use daso3_core::coords::index::Slice;
use daso3_core::manager::build::{self, Form, Input};
use daso3_core::manager::index::Key;
use daso3_core::manager::update::{self, Attr, Limit, Update};
use daso3_core::manager::{Coord, CoordManager, Entry, reshape, select};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyInt, PyList, PySlice, PyTuple};

use crate::coord::Coord as PyCoord;
use crate::errors::engine_with;
use crate::request::{made_in, request_in};
use crate::string::StringCoord;
use crate::twin::Twin;

static PUBLIC: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static FROZEN: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

fn imported<'py>(
    py: Python<'py>,
    cell: &'static PyOnceLock<Py<PyAny>>,
    module: &str,
    name: &str,
) -> PyResult<&'py Bound<'py, PyAny>> {
    cell.get_or_try_init(py, || {
        Ok::<_, PyErr>(py.import(module)?.getattr(name)?.unbind())
    })
    .map(|f| f.bind(py))
}

/// The engine object of a coordinate.
pub fn engine_object(py: Python<'_>, coord: &Coord) -> PyResult<Py<PyAny>> {
    Ok(match coord {
        Coord::Numeric(c) => Py::new(py, PyCoord::new(c.clone()))?.into_any(),
        Coord::Text(t) => Py::new(py, StringCoord::wrap(t.clone()))?.into_any(),
    })
}

/// The public coordinate of an engine object (`_edge.public`).
pub fn public<'py>(py: Python<'py>, engine: &Py<PyAny>) -> PyResult<Bound<'py, PyAny>> {
    imported(py, &PUBLIC, "daso3.core._edge", "public")?.call1((engine,))
}

fn frozen<'py>(py: Python<'py>, dict: Bound<'py, PyDict>) -> PyResult<Bound<'py, PyAny>> {
    imported(py, &FROZEN, "dascore.utils.mapping", "FrozenDict")?.call1((dict,))
}

/// Where a coordinate's engine value lives, which names it among others.
fn address(coord: &Coord) -> usize {
    match coord {
        Coord::Numeric(c) => Arc::as_ptr(c) as *const () as usize,
        Coord::Text(t) => Arc::as_ptr(t) as *const () as usize,
    }
}

/// A coordinate given from Python: an engine object or a public one; the
/// public one is kept to be given back.
fn coord_in(value: &Bound<'_, PyAny>) -> PyResult<(Coord, Option<Py<PyAny>>)> {
    if let Some(made) = made_in(value) {
        return Ok((made, None));
    }
    let engine = value.getattr("_e").map_err(|_| {
        PyTypeError::new_err(format!(
            "{} is not a coordinate",
            value
                .get_type()
                .name()
                .map_or_else(|_| "?".to_string(), |n| n.to_string())
        ))
    })?;
    let made = made_in(&engine).ok_or_else(|| PyTypeError::new_err("not a coordinate"))?;
    Ok((made, Some(value.clone().unbind())))
}

fn strings(value: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    value.try_iter()?.map(|x| x?.extract()).collect()
}

fn pairs(value: &Bound<'_, PyAny>) -> PyResult<Vec<(String, String)>> {
    value.try_iter()?.map(|x| x?.extract()).collect()
}

/// A Python slice's ends, as positions.
fn slice_in(value: &Bound<'_, PyAny>) -> PyResult<Slice> {
    let end = |name: &str| -> PyResult<Option<i64>> {
        let x = value.getattr(name)?;
        if x.is_none() {
            return Ok(None);
        }
        let index = value.py().import("operator")?.getattr("index")?;
        Ok(Some(index.call1((x,))?.extract()?))
    };
    Ok(Slice {
        start: end("start")?,
        stop: end("stop")?,
        step: end("step")?,
    })
}

/// A key `positional_indexer` normalized: a slice, an int or positions.
fn key_in(value: &Bound<'_, PyAny>) -> PyResult<Key> {
    if value.is_instance_of::<PySlice>() {
        return Ok(Key::Slice(slice_in(value)?));
    }
    let np = crate::convert::numpy(value.py())?;
    if value.is_instance_of::<PyInt>() || value.is_instance(&np.getattr("integer")?)? {
        let index = value.py().import("operator")?.getattr("index")?;
        return Ok(Key::Int(index.call1((value,))?.extract()?));
    }
    let array = np
        .getattr("asarray")?
        .call1((value,))?
        .call_method1("astype", ("int64",))?;
    Ok(Key::Positions(
        array
            .call_method0("ravel")?
            .call_method0("tolist")?
            .extract()?,
    ))
}

/// One input as the edge gives it: `(name, form, dims, coordinate, shape)`.
fn input_in(value: &Bound<'_, PyAny>, known: &mut Known) -> PyResult<Input> {
    let (name, form, dims, coord, shape): (
        String,
        String,
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
    ) = value.extract()?;
    let form = match form.as_str() {
        "simple" => Form::Simple,
        "nested" => Form::Nested {
            dims: strings(&dims)?,
            shape: shape.extract()?,
        },
        _ => Form::Unpaired,
    };
    let coord = if coord.is_none() {
        None
    } else {
        Some(known.add(&coord)?)
    };
    Ok(Input { name, form, coord })
}

fn inputs_in(values: &Bound<'_, PyAny>, known: &mut Known) -> PyResult<Vec<Input>> {
    values.try_iter()?.map(|x| input_in(&x?, known)).collect()
}

/// A `{dim}_{attr}` key as the edge gives it: `(target, attr, all, changed)`.
fn limit_in(value: &Bound<'_, PyAny>) -> PyResult<Limit> {
    let (target, attr, all, changed): (String, String, Bound<'_, PyDict>, Bound<'_, PyDict>) =
        value.extract()?;
    let attr = match attr.as_str() {
        "step" => Attr::Step,
        "min" => Attr::Min,
        _ => Attr::Max,
    };
    Ok(Limit {
        target,
        attr,
        all: request_in(&all)?,
        changed: request_in(&changed)?,
    })
}

/// Public coordinate objects already made, by their engine value.
#[derive(Default)]
struct Known(Vec<(usize, Py<PyAny>, bool)>);

impl Known {
    /// A manager's own public coordinates.
    fn of(py: Python<'_>, manager: &Manager) -> Known {
        let items = manager
            .inner
            .entries
            .iter()
            .zip(&manager.coords)
            .map(|(e, c)| (address(&e.coord), c.clone_ref(py), true))
            .collect();
        Known(items)
    }

    /// Note a coordinate given from Python, and read it.
    fn add(&mut self, value: &Bound<'_, PyAny>) -> PyResult<Coord> {
        let (coord, public) = coord_in(value)?;
        let (object, is_public) = match public {
            Some(p) => (p, true),
            None => (value.clone().unbind(), false),
        };
        self.0.push((address(&coord), object, is_public));
        Ok(coord)
    }

    /// The public object of an engine value: one already made, else new.
    fn public(&self, py: Python<'_>, coord: &Coord) -> PyResult<Py<PyAny>> {
        let at = address(coord);
        if let Some((_, object, true)) = self.0.iter().find(|(a, _, p)| *a == at && *p) {
            return Ok(object.clone_ref(py));
        }
        let engine = match self.0.iter().find(|(a, _, _)| *a == at) {
            Some((_, object, _)) => object.clone_ref(py),
            None => engine_object(py, coord)?,
        };
        Ok(public(py, &engine)?.unbind())
    }
}

/// A coordinate manager held by the engine, with its public coordinates.
#[pyclass(frozen, weakref, name = "CoordManager", module = "daso3._engine")]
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

impl Manager {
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
        known.0.extend(Known::of(py, slf.get()).0);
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

    fn public_of(&self, py: Python<'_>, name: &str) -> Option<Py<PyAny>> {
        let at = self.inner.entries.iter().position(|e| e.name == name)?;
        Some(self.coords[at].clone_ref(py))
    }

    fn named(slf: &Bound<'_, Self>, name: &str) -> PyResult<Py<PyAny>> {
        Manager::call(slf, &[], |cm| cm.coord(name).map(|_| ()))?;
        Ok(slf
            .get()
            .public_of(slf.py(), name)
            .expect("the coordinate is held"))
    }
}

/// Positional slices of the data: emptied axes `slice(0, 0)`.
fn emptied<'py>(py: Python<'py>, flags: &[bool]) -> PyResult<Bound<'py, PyTuple>> {
    let slice = py.get_type::<PySlice>();
    let slices = flags
        .iter()
        .map(|empty| {
            if *empty {
                slice.call1((0, 0))
            } else {
                slice.call1((py.None(), py.None()))
            }
        })
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, slices)
}

#[pymethods]
impl Manager {
    /// The dascore manager holding these coordinates, built once by `build`.
    fn twin(slf: &Bound<'_, Self>, build: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        slf.get().twin.get(slf.as_any(), build)
    }

    /// The dascore twin, if one has been built.
    fn built_twin(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.twin.built(py)
    }

    #[getter]
    fn dims<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.dims)
    }

    #[getter]
    fn scalar(&self) -> bool {
        self.inner.scalar
    }

    #[getter]
    fn shape<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let shape = Manager::call(slf, &[], |cm| cm.shape())?;
        PyTuple::new(slf.py(), shape)
    }

    /// `{name: coordinate}`, made once.
    #[getter]
    fn coord_map(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let out = self.coord_map.get_or_try_init(py, || {
            let dict = PyDict::new(py);
            for (entry, coord) in self.inner.entries.iter().zip(&self.coords) {
                dict.set_item(&entry.name, coord)?;
            }
            Ok::<_, PyErr>(frozen(py, dict)?.unbind())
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
            Ok::<_, PyErr>(frozen(py, dict)?.unbind())
        })?;
        Ok(out.clone_ref(py))
    }

    /// `(name, dims, coordinate)` of each coordinate, in order.
    fn entries<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let items = self
            .inner
            .entries
            .iter()
            .zip(&self.coords)
            .map(|(e, c)| {
                PyTuple::new(
                    py,
                    [
                        e.name.clone().into_pyobject(py)?.into_any(),
                        PyTuple::new(py, &e.dims)?.into_any(),
                        c.bind(py).clone(),
                    ],
                )
            })
            .collect::<PyResult<Vec<_>>>()?;
        PyList::new(py, items)
    }

    /// `get_coord`.
    fn coord(slf: &Bound<'_, Self>, name: &str) -> PyResult<Py<PyAny>> {
        Manager::named(slf, name)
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
            let class = slf
                .py()
                .import("dascore.exceptions")?
                .getattr("CoordError")?;
            return Err(PyErr::from_value(class.call1((msg,))?));
        }
        Ok(out)
    }

    /// `get_axis`.
    fn axis(slf: &Bound<'_, Self>, dim: &str) -> PyResult<usize> {
        Manager::call(slf, &[], |cm| cm.axis(dim))
    }

    fn dim_to_coord_map<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let dict = PyDict::new(py);
        for (dim, names) in self.inner.dim_to_coord_map() {
            dict.set_item(dim, PyTuple::new(py, names)?)?;
        }
        frozen(py, dict)
    }

    fn coord_shapes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let dict = PyDict::new(py);
        for entry in &self.inner.entries {
            dict.set_item(&entry.name, PyTuple::new(py, entry.coord.shape())?)?;
        }
        frozen(py, dict)
    }

    /// `_check_multiple_relative`, whose message shows the queries.
    fn check_relative(slf: &Bound<'_, Self>, queries: &Bound<'_, PyDict>) -> PyResult<()> {
        let names = strings(queries.keys().as_any())?;
        let inputs = [queries.clone().into_any()];
        Manager::call(slf, &inputs, |cm| select::check_relative(cm, &names))
    }

    /// `_get_single_dim_kwarg_list`.
    fn groups(&self, names: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<String>>> {
        Ok(select::groups(&self.inner, &strings(names)?))
    }

    /// One group of a selection applied: the coordinates its queries gave
    /// (`{name: coordinate}`) and each dimension's key (`{dim: key}`).
    fn apply(
        slf: &Bound<'_, Self>,
        selected: &Bound<'_, PyDict>,
        keys: &Bound<'_, PyDict>,
        drop: bool,
        limit: usize,
    ) -> PyResult<Py<Manager>> {
        let mut known = Known::default();
        let mut chosen = vec![];
        for (name, coord) in selected.iter() {
            chosen.push((name.extract::<String>()?, known.add(&coord)?));
        }
        let keys = keys
            .iter()
            .map(|(dim, key)| Ok((dim.extract::<String>()?, key_in(&key)?)))
            .collect::<PyResult<Vec<_>>>()?;
        let out = Manager::call(slf, &[], |cm| {
            select::apply(cm, chosen, &keys, drop, limit).map(Arc::new)
        })?;
        Manager::result(slf, out, known)
    }

    /// `update` (`_update_grid` with `grid`): the edge's inputs, the names
    /// dropped and the `{dim}_{attr}` keys.
    fn update(
        slf: &Bound<'_, Self>,
        adds: &Bound<'_, PyAny>,
        drops: &Bound<'_, PyAny>,
        limits: &Bound<'_, PyAny>,
        grid: &Bound<'_, PyAny>,
        limit: usize,
    ) -> PyResult<Py<Manager>> {
        let mut known = Known::default();
        let change = Update {
            adds: inputs_in(adds, &mut known)?,
            drops: strings(drops)?,
            limits: limits
                .try_iter()?
                .map(|x| limit_in(&x?))
                .collect::<PyResult<_>>()?,
            grid: strings(grid)?,
        };
        let out = Manager::call(slf, &[], |cm| update::update(cm, change, limit))?;
        Manager::result(slf, out, known)
    }

    /// `drop_coords`: the manager, and the data's slices (None where
    /// nothing is dropped).
    fn drop<'py>(
        slf: &Bound<'py, Self>,
        names: &Bound<'py, PyAny>,
    ) -> PyResult<(Py<Manager>, Option<Bound<'py, PyTuple>>)> {
        let names = strings(names)?;
        let (out, flags) = Manager::call(slf, &[], |cm| reshape::drop_coords(cm, &names))?;
        let slices = flags.map(|f| emptied(slf.py(), &f)).transpose()?;
        Ok((Manager::result(slf, out, Known::default())?, slices))
    }

    fn private_names(&self) -> Vec<String> {
        reshape::private_names(&self.inner)
    }

    fn disassociated_names(&self) -> Vec<String> {
        reshape::disassociated_names(&self.inner)
    }

    #[pyo3(signature = (dim, action=None))]
    fn drop_associated(
        slf: &Bound<'_, Self>,
        dim: &str,
        action: Option<&str>,
    ) -> PyResult<Py<Manager>> {
        let out = Manager::call(slf, &[], |cm| update::drop_associated(cm, dim, action))?;
        Manager::result(slf, out, Known::default())
    }

    fn disassociate(
        slf: &Bound<'_, Self>,
        names: &Bound<'_, PyAny>,
        limit: usize,
    ) -> PyResult<Py<Manager>> {
        let names = strings(names)?;
        let out = Manager::call(slf, &[], |cm| reshape::disassociate(cm, &names, limit))?;
        Manager::result(slf, out, Known::default())
    }

    fn rename(slf: &Bound<'_, Self>, given: &Bound<'_, PyAny>) -> PyResult<Py<Manager>> {
        let given = pairs(given)?;
        let out = Manager::call(slf, &[], |cm| reshape::rename(cm, &given))?;
        Manager::result(slf, out, Known::default())
    }

    fn set_dims(slf: &Bound<'_, Self>, given: &Bound<'_, PyAny>) -> PyResult<Py<Manager>> {
        let given = pairs(given)?;
        let out = Manager::call(slf, &[], |cm| reshape::set_dims(cm, &given))?;
        Manager::result(slf, out, Known::default())
    }

    /// `transpose`, `...` given as None.
    fn transpose(slf: &Bound<'_, Self>, dims: Vec<Option<String>>) -> PyResult<Py<Manager>> {
        let out = Manager::call(slf, &[], |cm| reshape::transpose(cm, &dims))?;
        Manager::result(slf, out, Known::default())
    }

    #[pyo3(signature = (dims=None))]
    fn squeeze(slf: &Bound<'_, Self>, dims: Option<Vec<String>>) -> PyResult<Py<Manager>> {
        let out = Manager::call(slf, &[], |cm| reshape::squeeze(cm, dims))?;
        Manager::result(slf, out, Known::default())
    }

    /// `decimate(**kwargs)`, each step taken as `int(step)`.
    fn decimate(
        slf: &Bound<'_, Self>,
        given: &Bound<'_, PyAny>,
        limit: usize,
    ) -> PyResult<Py<Manager>> {
        let py = slf.py();
        let int = py.import("builtins")?.getattr("int")?;
        let given = given
            .try_iter()?
            .map(|x| {
                let (name, step): (String, Bound<'_, PyAny>) = x?.extract()?;
                Ok((name, int.call1((step,))?.extract::<i64>()?))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let out = Manager::call(slf, &[], |cm| reshape::decimate(cm, &given, limit))?;
        Manager::result(slf, out, Known::default())
    }

    fn flip(
        slf: &Bound<'_, Self>,
        names: &Bound<'_, PyAny>,
        limit: usize,
    ) -> PyResult<Py<Manager>> {
        let names = strings(names)?;
        let out = Manager::call(slf, &[], |cm| reshape::flip(cm, &names, limit))?;
        Manager::result(slf, out, Known::default())
    }

    /// `make_broadcastable_to`, given the shape numpy broadcasts to.
    fn broadcast(
        slf: &Bound<'_, Self>,
        target: Vec<usize>,
        drop: bool,
        limit: usize,
    ) -> PyResult<Py<Manager>> {
        let out = Manager::call(slf, &[], |cm| reshape::broadcast(cm, &target, drop, limit))?;
        Manager::result(slf, out, Known::default())
    }

    #[pyo3(signature = (names, reverse))]
    fn sort_plan(
        slf: &Bound<'_, Self>,
        names: Option<Vec<String>>,
        reverse: bool,
    ) -> PyResult<Vec<String>> {
        Manager::call(slf, &[], |cm| reshape::sort_plan(cm, names, reverse))
    }

    /// `sort` applied: `(name, sorted coordinate, indexer)` of each; the
    /// manager and the data axis of each indexer.
    fn sorted(
        slf: &Bound<'_, Self>,
        results: &Bound<'_, PyAny>,
        limit: usize,
    ) -> PyResult<(Py<Manager>, Vec<usize>)> {
        let mut known = Known::default();
        let mut given = vec![];
        for item in results.try_iter()? {
            let (name, coord, key): (String, Bound<'_, PyAny>, Bound<'_, PyAny>) =
                item?.extract()?;
            given.push((name, known.add(&coord)?, key_in(&key)?));
        }
        let (out, axes) = Manager::call(slf, &[], |cm| reshape::sorted(cm, given, limit))?;
        Ok((Manager::result(slf, out, known)?, axes))
    }

    /// `snap` applied: `(name, snapped coordinate)` of each.
    fn snapped(
        slf: &Bound<'_, Self>,
        results: &Bound<'_, PyAny>,
        limit: usize,
    ) -> PyResult<Py<Manager>> {
        let mut known = Known::default();
        let mut given = vec![];
        for item in results.try_iter()? {
            let (name, coord): (String, Bound<'_, PyAny>) = item?.extract()?;
            given.push((name, known.add(&coord)?));
        }
        let out = Manager::call(slf, &[], |cm| reshape::snapped(cm, given, limit))?;
        Manager::result(slf, out, known)
    }

    /// `_replace_coords`.
    fn replaced(slf: &Bound<'_, Self>, new: &Bound<'_, PyDict>) -> PyResult<Py<Manager>> {
        let mut known = Known::default();
        let mut given = vec![];
        for (name, coord) in new.iter() {
            given.push((name.extract::<String>()?, known.add(&coord)?));
        }
        let out = Manager::call(slf, &[], |cm| reshape::replaced(cm, given))?;
        Manager::result(slf, out, known)
    }

    /// `_with_cell_edge_units`: `(name, the name whose units it takes)`.
    fn unit_targets(&self, names: &Bound<'_, PyAny>) -> PyResult<Vec<(String, String)>> {
        Ok(reshape::unit_targets(&self.inner, &strings(names)?))
    }

    fn equals(slf: &Bound<'_, Self>, other: &Bound<'_, Manager>) -> PyResult<bool> {
        let other = other.get().inner.clone();
        Manager::call(slf, &[], |cm| reshape::equals(cm, &other))
    }

    /// `validate_data`'s check of the data's shape.
    fn check_shape(slf: &Bound<'_, Self>, shape: Vec<usize>) -> PyResult<()> {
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
            Err(daso3_core::coords::error::Error::new(
                daso3_core::coords::error::Kind::CoordData,
                template,
                args,
            ))
        })
    }

    /// `get_coord_manager` of this manager.
    #[pyo3(signature = (dims=None, shape=None))]
    fn renamed(
        slf: &Bound<'_, Self>,
        dims: Option<Vec<String>>,
        shape: Option<Vec<i64>>,
    ) -> PyResult<Py<Manager>> {
        let out = Manager::call(slf, &[], |cm| build::renamed(cm, dims, shape))?;
        Manager::result(slf, out, Known::default())
    }

    /// `new`: these parts in place of this manager's, validated only.
    #[pyo3(signature = (dims, coord_map, dim_map, scalar))]
    fn new(
        slf: &Bound<'_, Self>,
        dims: Option<Vec<String>>,
        coord_map: Option<&Bound<'_, PyDict>>,
        dim_map: Option<&Bound<'_, PyDict>>,
        scalar: bool,
    ) -> PyResult<Py<Manager>> {
        let mut known = Known::default();
        let this = slf.get().inner.clone();
        let coords: Vec<(String, Coord)> = match coord_map {
            Some(map) => map
                .iter()
                .map(|(n, c)| Ok((n.extract::<String>()?, known.add(&c)?)))
                .collect::<PyResult<_>>()?,
            None => this
                .entries
                .iter()
                .map(|e| (e.name.clone(), e.coord.clone()))
                .collect(),
        };
        let dims_of: Vec<(String, Vec<String>)> = match dim_map {
            Some(map) => map
                .iter()
                .map(|(n, d)| Ok((n.extract::<String>()?, strings(&d)?)))
                .collect::<PyResult<_>>()?,
            None => this
                .entries
                .iter()
                .map(|e| (e.name.clone(), e.dims.clone()))
                .collect(),
        };
        let dims = dims.unwrap_or_else(|| this.dims.clone());
        let out = Manager::call(slf, &[], |_| {
            let entries = coords
                .into_iter()
                .map(|(name, coord)| {
                    let dims = dims_of
                        .iter()
                        .find(|(n, _)| *n == name)
                        .map(|(_, d)| d.clone())
                        .ok_or_else(|| {
                            daso3_core::coords::error::Error::new(
                                daso3_core::coords::error::Kind::Key,
                                "{}",
                                vec![name.as_str().into()],
                            )
                        })?;
                    Ok(Entry { name, dims, coord })
                })
                .collect::<CoreResult<Vec<_>>>()?;
            CoordManager::new(dims, entries, scalar).map(Arc::new)
        })?;
        Manager::result(slf, out, known)
    }
}

/// A manager of these parts, validated only (`CoordManager(...)`):
/// `(name, dims, coordinate)` entries.
#[pyfunction]
pub fn manager_new(
    py: Python<'_>,
    dims: Vec<String>,
    entries: &Bound<'_, PyAny>,
    scalar: bool,
) -> PyResult<Manager> {
    let mut known = Known::default();
    let mut given = vec![];
    for item in entries.try_iter()? {
        let (name, on, coord): (String, Bound<'_, PyAny>, Bound<'_, PyAny>) = item?.extract()?;
        given.push(Entry {
            name,
            dims: strings(&on)?,
            coord: known.add(&coord)?,
        });
    }
    let samples = given.iter().map(|e| e.coord.size()).sum();
    let out = engine_with(py, None, &[], samples, || {
        CoordManager::new(dims, given, scalar)
    })?;
    Manager::made(py, Arc::new(out), &known)
}

/// `get_coord_manager` of a mapping, as the edge made its inputs.
#[pyfunction]
#[pyo3(signature = (inputs, dims, shape, fill, limit))]
pub fn get_coord_manager(
    py: Python<'_>,
    inputs: &Bound<'_, PyAny>,
    dims: Option<Vec<String>>,
    shape: Option<Vec<i64>>,
    fill: Vec<String>,
    limit: usize,
) -> PyResult<Manager> {
    let mut known = Known::default();
    let inputs = inputs_in(inputs, &mut known)?;
    let samples = inputs
        .iter()
        .filter_map(|i| i.coord.as_ref())
        .map(Coord::size)
        .sum();
    let out = engine_with(py, None, &[], samples, || {
        build::get_coord_manager(&inputs, dims, shape, &fill, limit)
    })?;
    Manager::made(py, Arc::new(out), &known)
}
