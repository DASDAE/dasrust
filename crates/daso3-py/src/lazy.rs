//! `daso3.LazyArray`: a recipe with numpy's protocol, filled once by the
//! engine with the interpreter released, and the host that reads what the
//! engine cannot through dascore's readers.

use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;

use daso3_core::coords::numeric::CoordDType;
use daso3_core::lazy::block::Block;
use daso3_core::lazy::error::{Error, Kind};
use daso3_core::lazy::fill::{self, Dest, Fail, Host, Strided};
use daso3_core::lazy::jobs::{Read, Task};
use daso3_core::lazy::recipe::Recipe;
use daso3_core::lazy::source::{Constant, Layout, Memory, OnChange, Source, Stat, Stored};
use daso3_core::values::store::{Buffer, Held};
use pyo3::exceptions::{PyOSError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyEllipsis, PyInt, PySlice, PyTuple};

use crate::convert::{dtype_in, dtype_out, num_in, numpy};

static EDGE: PyOnceLock<Py<PyModule>> = PyOnceLock::new();

fn edge(py: Python<'_>) -> PyResult<&Bound<'_, PyModule>> {
    EDGE.get_or_try_init(py, || py.import("daso3.lazy._edge").map(Bound::unbind))
        .map(|m| m.bind(py))
}

/// A lazy array error as the class dascore or numpy raises.
fn to_py(py: Python<'_>, error: Error) -> PyErr {
    let dascore = |name: &str| -> PyErr {
        match py
            .import("dascore.exceptions")
            .and_then(|m| m.getattr(name))
            .and_then(|class| class.call1((error.message.clone(),)))
        {
            Ok(exc) => PyErr::from_value(exc),
            Err(e) => e,
        }
    };
    match error.kind {
        Kind::Parameter => dascore("ParameterError"),
        Kind::Patch => dascore("PatchError"),
        Kind::Value => PyValueError::new_err(error.message),
        Kind::Os => PyOSError::new_err(error.message),
        Kind::Axis => match numpy(py)
            .and_then(|np| np.getattr("exceptions")?.getattr("AxisError"))
            .and_then(|class| class.call1((error.message,)))
        {
            Ok(exc) => PyErr::from_value(exc),
            Err(e) => e,
        },
    }
}

/// A numpy array a memory source reads in place, kept alive with it: the
/// bytes from its lowest element to the end of its highest.
struct Holder {
    array: Py<PyAny>,
    start: usize,
    len: usize,
}

// SAFETY: the array keeps its memory alive at its address, and numpy never
// moves an array's data while a reference is held. A write through another
// array sharing the memory during a fill gives unspecified values, which is
// numpy's own contract for kernels that release the interpreter.
unsafe impl Held for Holder {
    fn bytes(&self) -> &[u8] {
        // SAFETY: the span lies inside the array's memory (see `held`).
        unsafe { std::slice::from_raw_parts(self.start as *const u8, self.len) }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// An array's first element, shape and byte strides, as numpy states them.
fn layout_of(array: &Bound<'_, PyAny>) -> PyResult<(usize, Vec<usize>, Vec<isize>)> {
    let interface = array.getattr("__array_interface__")?;
    let ptr: usize = interface.get_item("data")?.get_item(0)?.extract()?;
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    let strides: Vec<isize> = array.getattr("strides")?.extract()?;
    Ok((ptr, shape, strides))
}

/// A memory source reading an array where it lies.
/// A dtype a lazy array holds: any but objects, whose samples are
/// references the engine does not own.
fn sample_dtype(dtype: &Bound<'_, PyAny>) -> PyResult<CoordDType> {
    let out = dtype_in(dtype)?;
    if out.dtype.kind() == 'O' {
        return Err(PyTypeError::new_err(
            "daso3 lazy arrays do not hold objects.",
        ));
    }
    Ok(out)
}

fn memory_source(array: &Bound<'_, PyAny>) -> PyResult<Memory> {
    let dtype = sample_dtype(&array.getattr("dtype")?)?;
    let (ptr, shape, strides) = layout_of(array)?;
    let item = dtype.dtype.itemsize() as isize;
    let (mut low, mut high) = (0isize, item);
    if shape.contains(&0) {
        high = 0;
    } else {
        for (&n, &s) in shape.iter().zip(&strides) {
            let reach = (n as isize - 1) * s;
            low += reach.min(0);
            high += reach.max(0);
        }
    }
    let start = (ptr as isize + low) as usize;
    let holder = Holder {
        array: array.clone().unbind(),
        start,
        len: (high - low) as usize,
    };
    let buffer: Buffer = Arc::new(holder);
    Memory::new(buffer, (-low) as usize, shape, strides, dtype, "".into())
        .map_err(|e| to_py(array.py(), e))
}

/// The recipe of an array in memory: one member reading all of it.
fn memory_recipe(array: &Bound<'_, PyAny>) -> PyResult<Recipe> {
    let memory = memory_source(array)?;
    let shape: Vec<i64> = memory.shape.iter().map(|&n| n as i64).collect();
    let ndim = shape.len();
    let dtype = memory.dtype.clone();
    let mut block = Block::empty(
        shape.clone(),
        dtype,
        Arc::from(vec![Source::Memory(memory)]),
        Arc::from(vec![]),
    );
    if shape.iter().all(|&n| n > 0) {
        block.push(daso3_core::lazy::block::Member {
            source: 0,
            cast: None,
            out_start: vec![0; ndim],
            out_stop: shape.clone(),
            src_axis: (0..ndim as i64).collect(),
            src_start: vec![0; ndim],
            src_extent: shape,
        });
    }
    Ok(Recipe::new(block))
}

/// The recipe of a dascore recipe, source or lazy array, from the columns
/// the edge reads off it: one row per member.
fn dascore_recipe(data: &Bound<'_, PyAny>) -> PyResult<Recipe> {
    let py = data.py();
    let parts = edge(py)?.getattr("parts")?.call1((data,))?;
    let shape: Vec<i64> = parts.get_item(0)?.extract()?;
    let dtype = sample_dtype(&parts.get_item(1)?)?;
    let axes: Vec<Vec<i64>> = parts.get_item(2)?.extract()?;
    let columns = parts.get_item(3)?;
    let column = |name: &str| columns.get_item(name);
    let texts = |name: &str| -> PyResult<Vec<String>> { column(name)?.extract() };
    let (path, format, version) = (texts("path")?, texts("format")?, texts("version")?);
    let (key, origin_id, stored) = (texts("key")?, texts("origin_id")?, texts("dtype")?);
    let (offsets, cast) = (texts("offsets")?, texts("cast")?);
    let chunk_rows: Vec<i64> = column("chunk_rows")?.extract()?;
    let mtime: Vec<Option<i64>> = column("mtime_ns")?.extract()?;
    let size: Vec<Option<u64>> = column("size_bytes")?.extract()?;
    let filled: Vec<bool> = column("filled")?.extract()?;
    let values: Vec<Bound<'_, PyAny>> = column("value")?.extract()?;
    let mut dtypes: HashMap<String, CoordDType> = HashMap::new();
    let mut parse = |text: &str| -> PyResult<CoordDType> {
        if let Some(d) = dtypes.get(text) {
            return Ok(d.clone());
        }
        let d = sample_dtype(&numpy(py)?.getattr("dtype")?.call1((text,))?)?;
        dtypes.insert(text.to_string(), d.clone());
        Ok(d)
    };
    let mut sources: Vec<Source> = vec![];
    let mut seen = HashMap::new();
    let mut casts: Vec<CoordDType> = vec![];
    let mut cast_codes: HashMap<String, u32> = HashMap::new();
    let mut block_sources = vec![];
    let mut block_casts = vec![];
    for m in 0..path.len() {
        let dtype = parse(&stored[m])?;
        let source = if filled[m] {
            let value = num_in(&values[m])?;
            Source::Constant(Constant { value, dtype })
        } else {
            let offsets: Vec<i64> = offsets[m]
                .split_whitespace()
                .map(|x| x.parse().unwrap_or(0))
                .collect();
            let layout = (!offsets.is_empty()).then(|| Layout {
                offsets,
                chunk_rows: chunk_rows[m],
            });
            let stat = match (mtime[m], size[m]) {
                (Some(mtime_ns), Some(size)) => Some(Stat { mtime_ns, size }),
                _ => None,
            };
            Source::Stored(Stored {
                path: path[m].as_str().into(),
                format: format[m].as_str().into(),
                version: version[m].as_str().into(),
                key: key[m].as_str().into(),
                origin_id: origin_id[m].as_str().into(),
                dtype,
                layout,
                stat,
                on_change: OnChange::Refuse,
            })
        };
        // Every field apart, and a value by its type and repr, so 1, 1.0
        // and True are three values and no two fields run together.
        let value = values[m].get_type().name()?.to_string() + &values[m].repr()?.to_string();
        let name = (
            filled[m],
            (&path[m], &format[m], &version[m], &key[m], &origin_id[m]),
            (&stored[m], &offsets[m], chunk_rows[m], mtime[m], size[m]),
            value,
        );
        let code = *seen.entry(name).or_insert_with(|| {
            sources.push(source);
            (sources.len() - 1) as u32
        });
        block_sources.push(code);
        block_casts.push(if cast[m].is_empty() {
            None
        } else {
            let text = cast[m].clone();
            if !cast_codes.contains_key(&text) {
                casts.push(parse(&text)?);
                cast_codes.insert(text.clone(), (casts.len() - 1) as u32);
            }
            Some(cast_codes[&text])
        });
    }
    let mut block = Block::empty(shape, dtype, Arc::from(sources), Arc::from(casts));
    let [out_start, out_stop, src_axis, src_start, src_extent] =
        <[Vec<i64>; 5]>::try_from(axes).map_err(|_| PyTypeError::new_err("five axis columns"))?;
    block.source = block_sources;
    block.cast = block_casts;
    (block.out_start, block.out_stop, block.src_axis) = (out_start, out_stop, src_axis);
    (block.src_start, block.src_extent) = (src_start, src_extent);
    Ok(Recipe::new(block))
}

/// Something only one thread touches at a time, sent across a detach.
struct Unchecked<T>(T);

// SAFETY: used only to run a placement with the interpreter released on the
// thread that made it; the array it reads stays alive across.
unsafe impl<T> Send for Unchecked<T> {}

impl<T> Unchecked<T> {
    fn get(self) -> T {
        self.0
    }
}

/// Reads members through dascore: stored arrays by their FiberIO, and
/// conversions the engine does not make with numpy.
struct PyHost;

static ARRAY_SOURCE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

fn cached<'py>(
    py: Python<'py>,
    cell: &'static PyOnceLock<Py<PyAny>>,
    module: &str,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    cell.get_or_try_init(py, || {
        Ok::<_, PyErr>(py.import(module)?.getattr(name)?.unbind())
    })
    .map(|f| f.bind(py).clone())
}

/// dascore's `ArraySource` for what one member reads.
fn array_source<'py>(
    py: Python<'py>,
    read: &Read<'_>,
    stored: &Stored,
) -> PyResult<Bound<'py, PyAny>> {
    let class = cached(py, &ARRAY_SOURCE, "dascore.core.source", "ArraySource")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("path", &*stored.path)?;
    kwargs.set_item("format", &*stored.format)?;
    kwargs.set_item("version", &*stored.version)?;
    kwargs.set_item("key", &*stored.key)?;
    kwargs.set_item("origin_id", &*stored.origin_id)?;
    kwargs.set_item("windows", PyTuple::new(py, &read.windows)?)?;
    let shape: Vec<i64> = read.windows.iter().map(|(a, z)| z - a).collect();
    kwargs.set_item("shape", PyTuple::new(py, shape)?)?;
    kwargs.set_item("dtype", dtype_out(py, &stored.dtype)?)?;
    kwargs.set_item("extent", PyTuple::new(py, &read.extent)?)?;
    if let Some(layout) = &stored.layout {
        kwargs.set_item("offsets", PyTuple::new(py, &layout.offsets)?)?;
        kwargs.set_item("chunk_rows", layout.chunk_rows)?;
    }
    if let Some(stat) = stored.stat {
        kwargs.set_item("mtime_ns", stat.mtime_ns)?;
        kwargs.set_item("size_bytes", stat.size)?;
    }
    class.call((), Some(&kwargs))
}

/// The array a member the engine cannot convert reads, in its source dtype.
fn unconverted<'py>(py: Python<'py>, read: &Read<'_>) -> PyResult<Bound<'py, PyAny>> {
    let np = numpy(py)?;
    let shape: Vec<i64> = read.windows.iter().map(|(a, z)| z - a).collect();
    match read.source {
        Source::Constant(c) => {
            let value = crate::convert::num_out(py, c.value)?;
            np.getattr("full")?
                .call1((PyTuple::new(py, shape)?, value, dtype_out(py, &c.dtype)?))
        }
        Source::Memory(memory) => {
            let holder = memory.buffer().as_any().downcast_ref::<Holder>();
            let holder = holder.expect("memory the bindings hold");
            let slices = read
                .windows
                .iter()
                .map(|&(a, z)| PySlice::new(py, a as isize, z as isize, 1))
                .collect::<Vec<_>>();
            holder.array.bind(py).get_item(PyTuple::new(py, slices)?)
        }
        Source::Stored(_) => unreachable!("stored members are read by their resource"),
    }
}

/// An array converted to the output's dtype, through `via` first, as
/// numpy's `astype` converts it.
fn converted<'py>(array: Bound<'py, PyAny>, read: &Read<'_>) -> PyResult<Bound<'py, PyAny>> {
    let py = array.py();
    let kwargs = PyDict::new(py);
    kwargs.set_item("copy", false)?;
    let mut out = array;
    for dtype in read.via.into_iter().chain([read.dtype]) {
        out = out.call_method("astype", (dtype_out(py, dtype)?,), Some(&kwargs))?;
    }
    Ok(out)
}

/// Hand an array to the engine to copy into place, with the interpreter
/// released while it copies.
fn place_array(
    py: Python<'_>,
    i: usize,
    array: &Bound<'_, PyAny>,
    place: &mut dyn FnMut(usize, Strided<'_>) -> Result<(), Error>,
) -> PyResult<()> {
    let (ptr, shape, strides) = layout_of(array)?;
    let mut call = || {
        place(
            i,
            Strided {
                ptr: ptr as *const u8,
                shape: &shape,
                strides: &strides,
            },
        )
    };
    let call = Unchecked(&mut call);
    py.detach(move || (call.get())()).map_err(|e| to_py(py, e))
}

impl Host for PyHost {
    type Error = PyErr;

    fn read(
        &mut self,
        task: &Task<'_>,
        place: &mut dyn FnMut(usize, Strided<'_>) -> Result<(), Error>,
    ) -> Result<(), Fail<PyErr>> {
        Python::attach(|py| {
            let Source::Stored(_) = task.reads[0].source else {
                let read = &task.reads[0];
                let array = converted(unconverted(py, read)?, read)?;
                return place_array(py, 0, &array, place);
            };
            read_resource(py, task, place)
        })
        .map_err(Fail::Host)
    }
}

/// Read the stored members of one resource through dascore's
/// `_open_array_reader`, which opens it once.
fn read_resource(
    py: Python<'_>,
    task: &Task<'_>,
    place: &mut dyn FnMut(usize, Strided<'_>) -> Result<(), Error>,
) -> PyResult<()> {
    let sources = task
        .reads
        .iter()
        .map(|read| match read.source {
            Source::Stored(stored) => array_source(py, read, stored),
            _ => unreachable!("one resource's members are stored"),
        })
        .collect::<PyResult<Vec<_>>>()?;
    // Looked up each time, so a reader dascore's module holds now is used.
    let open = py
        .import("dascore.io.core")?
        .getattr("_open_array_reader")?;
    let context = open.call1((&sources[0],))?;
    let load = context.call_method0("__enter__")?;
    let mut run = || -> PyResult<()> {
        for (i, (read, source)) in task.reads.iter().zip(&sources).enumerate() {
            let array = converted(load.call1((source,))?, read)?;
            place_array(py, i, &array, place)?;
        }
        Ok(())
    };
    match run() {
        Ok(()) => context
            .call_method1("__exit__", (py.None(), py.None(), py.None()))
            .map(|_| ()),
        Err(error) => {
            let (kind, value) = (error.get_type(py), error.value(py));
            context.call_method1("__exit__", (kind, value, error.traceback(py)))?;
            Err(error)
        }
    }
}

/// Fill a new array with what a recipe describes, read-only once full.
fn filled<'py>(py: Python<'py>, recipe: &Recipe) -> PyResult<Bound<'py, PyAny>> {
    let prepared = py
        .detach(|| fill::prepare(recipe))
        .map_err(|e| to_py(py, e))?;
    let shape = PyTuple::new(py, recipe.shape())?;
    let out = numpy(py)?
        .getattr("empty")?
        .call1((shape, dtype_out(py, recipe.dtype())?))?;
    let (ptr, _, _) = layout_of(&out)?;
    let len: usize = out.getattr("nbytes")?.extract()?;
    // SAFETY: the new array is C-contiguous, aligned for its dtype, and no
    // one else holds it until the fill returns.
    let dest = unsafe { Dest::new(ptr as *mut u8, len) };
    let result = py.detach(|| prepared.run(&dest, &mut PyHost));
    match result {
        Ok(()) => {}
        Err(Fail::Engine(e)) => return Err(to_py(py, e)),
        Err(Fail::Host(e)) => return Err(e),
    }
    out.getattr("flags")?.setattr("writeable", false)?;
    Ok(out)
}

/// An array described by a recipe, read only when its data are asked for,
/// then held: dascore's `LazyArray` with numpy's protocol.
#[pyclass(frozen, module = "daso3.lazy", name = "LazyArray")]
pub struct LazyArray {
    recipe: Recipe,
    cache: PyOnceLock<Py<PyAny>>,
}

impl LazyArray {
    fn of(recipe: Recipe) -> LazyArray {
        LazyArray {
            recipe,
            cache: PyOnceLock::new(),
        }
    }

    /// The array, filled on first use; every later use answers from it.
    fn data<'py>(&self, py: Python<'py>) -> PyResult<&Bound<'py, PyAny>> {
        self.cache
            .get_or_try_init(py, || filled(py, &self.recipe).map(Bound::unbind))
            .map(|array| array.bind(py))
    }

    /// The step-1 slices a key gives, or None for any other key.
    fn spans(&self, key: &Bound<'_, PyAny>) -> PyResult<Option<Vec<(i64, i64)>>> {
        let items: Vec<Bound<'_, PyAny>> = match key.cast::<PyTuple>() {
            Ok(tuple) => tuple.iter().collect(),
            Err(_) => vec![key.clone()],
        };
        let shape = self.recipe.shape();
        let ellipses = items
            .iter()
            .filter(|x| x.is_instance_of::<PyEllipsis>())
            .count();
        if ellipses > 1 || items.len() - ellipses > shape.len() {
            return Ok(None);
        }
        let explicit = items.len() - ellipses;
        let mut spans: Vec<(i64, i64)> = vec![];
        for item in items {
            if item.is_instance_of::<PyEllipsis>() {
                for _ in explicit..shape.len() {
                    spans.push((0, shape[spans.len()]));
                }
                continue;
            }
            let Ok(slice) = item.cast::<PySlice>() else {
                return Ok(None);
            };
            let found = slice.indices(shape[spans.len()] as isize)?;
            if found.step != 1 {
                return Ok(None);
            }
            let (start, stop) = (found.start as i64, found.stop as i64);
            spans.push((start, stop.max(start)));
        }
        Ok(Some(spans))
    }

    /// The axes numpy's `transpose(*axes)` names, or None where numpy must
    /// read them.
    fn axes(&self, given: &Bound<'_, PyTuple>) -> Option<Vec<i64>> {
        let ndim = self.recipe.ndim() as i64;
        let first = given.get_item(0).ok();
        if given.is_empty() || (given.len() == 1 && first.as_ref().is_some_and(|x| x.is_none())) {
            return Some((0..ndim).rev().collect());
        }
        let items: Vec<Bound<'_, PyAny>> = match first.filter(|_| given.len() == 1) {
            Some(one) if !one.is_instance_of::<PyInt>() => {
                one.try_iter().ok()?.collect::<PyResult<_>>().ok()?
            }
            _ => given.iter().collect(),
        };
        // numpy takes axes as integers only, a bool not among them.
        if items.iter().any(|x| x.is_instance_of::<PyBool>()) {
            return None;
        }
        items.iter().map(|x| x.extract::<i64>().ok()).collect()
    }
}

#[pymethods]
impl LazyArray {
    #[new]
    fn new(data: &Bound<'_, PyAny>) -> PyResult<LazyArray> {
        let ndarray = numpy(data.py())?.getattr("ndarray")?;
        let recipe = if data.is_instance(&ndarray)? {
            memory_recipe(data)?
        } else {
            dascore_recipe(data)?
        };
        Ok(LazyArray::of(recipe))
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.recipe.shape())
    }

    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        dtype_out(py, self.recipe.dtype())
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.recipe.ndim()
    }

    #[getter]
    fn size(&self) -> i64 {
        self.recipe.size()
    }

    #[getter]
    fn nbytes(&self) -> i64 {
        self.recipe.size() * self.recipe.dtype().dtype.itemsize() as i64
    }

    /// The id of the array; nothing is read to work it out.
    #[getter]
    fn data_id(&self, py: Python<'_>) -> PyResult<String> {
        self.recipe
            .data_id()
            .map(|id| id.to_string())
            .map_err(|e| to_py(py, e))
    }

    fn __len__(&self) -> PyResult<usize> {
        match self.recipe.shape().first() {
            Some(&n) => Ok(n as usize),
            None => Err(PyTypeError::new_err("len() of unsized object")),
        }
    }

    fn __bool__(&self, py: Python<'_>) -> PyResult<bool> {
        let size = self.recipe.size();
        if size != 1 {
            let msg = format!(
                "The truth value of an array of {size} elements is ambiguous. \
                 Use a.any() or a.all() on the loaded array."
            );
            return Err(PyValueError::new_err(msg));
        }
        self.data(py)?.is_truthy()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let shape = PyTuple::new(py, self.recipe.shape())?.repr()?;
        let dtype = dtype_out(py, self.recipe.dtype())?.str()?;
        Ok(format!("LazyArray(shape={shape}, dtype={dtype})"))
    }

    fn __getitem__<'py>(&self, py: Python<'py>, key: &Bound<'py, PyAny>) -> PyResult<Py<PyAny>> {
        if let Some(array) = self.cache.get(py) {
            return Ok(array.bind(py).get_item(key)?.unbind());
        }
        match self.spans(key)? {
            Some(spans) => Ok(Py::new(py, LazyArray::of(self.recipe.slice(&spans)))?.into_any()),
            None => Ok(self.data(py)?.get_item(key)?.unbind()),
        }
    }

    #[getter(T)]
    fn transposed(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.transpose(py, &PyTuple::empty(py))
    }

    #[pyo3(signature = (*axes))]
    fn transpose(&self, py: Python<'_>, axes: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        if let Some(array) = self.cache.get(py) {
            return Ok(array.bind(py).call_method1("transpose", axes)?.unbind());
        }
        match self.axes(axes) {
            Some(order) => {
                let recipe = self.recipe.transpose(&order).map_err(|e| to_py(py, e))?;
                Ok(Py::new(py, LazyArray::of(recipe))?.into_any())
            }
            None => Ok(self.data(py)?.call_method1("transpose", axes)?.unbind()),
        }
    }

    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let data = self.data(py)?;
        if dtype.is_none() && copy != Some(true) {
            return Ok(data.clone());
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("dtype", dtype)?;
        kwargs.set_item("copy", copy)?;
        numpy(py)?.getattr("array")?.call((data,), Some(&kwargs))
    }

    /// A lazy array pickles as the array it holds, read once.
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let rebuild = py.import("daso3._engine")?.getattr("lazy_filled")?;
        PyTuple::new(
            py,
            [rebuild, PyTuple::new(py, [self.data(py)?])?.into_any()],
        )
    }
}

/// A lazy array already holding `array`, which becomes read-only.
#[pyfunction]
pub fn lazy_filled(py: Python<'_>, array: &Bound<'_, PyAny>) -> PyResult<LazyArray> {
    let out = LazyArray::of(memory_recipe(array)?);
    array.getattr("flags")?.setattr("writeable", false)?;
    let _ = out.cache.set(py, array.clone().unbind());
    Ok(out)
}

/// Lazy arrays laid end to end along `axis`, reading nothing.
#[pyfunction]
#[pyo3(signature = (arrays, axis=0))]
pub fn lazy_concat(
    py: Python<'_>,
    arrays: Vec<Bound<'_, LazyArray>>,
    axis: i64,
) -> PyResult<LazyArray> {
    let recipes: Vec<&Recipe> = arrays.iter().map(|a| &a.get().recipe).collect();
    let dtypes = arrays
        .iter()
        .map(|a| dtype_out(py, a.get().recipe.dtype()))
        .collect::<PyResult<Vec<_>>>()?;
    let promoted = match dtypes.is_empty() {
        true => None,
        false => Some(sample_dtype(
            &numpy(py)?
                .getattr("result_type")?
                .call1(PyTuple::new(py, dtypes)?)?,
        )?),
    };
    daso3_core::lazy::join::concat(&recipes, axis, promoted)
        .map(LazyArray::of)
        .map_err(|e| to_py(py, e))
}

/// How many stored members fills have read so far.
#[pyfunction]
pub fn lazy_reads() -> usize {
    fill::reads()
}
