//! The host of a fill: what the engine cannot read or convert itself, read
//! through dascore's readers and converted with numpy, on the calling thread.

use daso3_core::error::Error;
use daso3_core::kernels::dense::Dense;
use daso3_core::kernels::jobs;
use daso3_core::kernels::ops::{Float, Step};
use daso3_core::lazy::fill::{self, Dest, Host, Place, Prepared, Readers, Strided};
use daso3_core::lazy::jobs::{Read, Task};
use daso3_core::lazy::recipe::Recipe;
use daso3_core::lazy::source::Source;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySlice, PyTuple};

use super::dascore::array_source;
use super::memory::Holder;
use crate::buffer::layout;
use crate::convert::{dtype_out, numpy};
use crate::errors::to_py;

/// Reads members through dascore: stored arrays by their FiberIO, and
/// conversions the engine does not make with numpy.
struct PyHost;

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
            let holder = memory.region().as_any().downcast_ref::<Holder>();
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
    place: &mut Place<'_>,
) -> PyResult<()> {
    let (ptr, shape, strides, _) = layout(array)?;
    // SAFETY: numpy's layout of an array the caller holds through the call.
    let call = || {
        place(i, unsafe {
            Strided::new(ptr as *const u8, &shape, &strides)
        })
    };
    py.detach(call).map_err(|e| to_py(py, e, None))
}

impl Host for PyHost {
    fn read(&mut self, task: &Task<'_>, place: &mut Place<'_>) -> Result<(), Error> {
        Python::attach(|py| {
            let Source::Stored(_) = task.reads[0].source else {
                let read = &task.reads[0];
                let array = converted(unconverted(py, read)?, read)?;
                return place_array(py, 0, &array, place);
            };
            read_resource(py, task, place)
        })
        .map_err(crate::errors::host)
    }
}

/// Read the stored members of one resource through dascore's
/// `_open_array_reader`, which opens it once.
fn read_resource(py: Python<'_>, task: &Task<'_>, place: &mut Place<'_>) -> PyResult<()> {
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
    crate::py::within(&open.call1((&sources[0],))?, |load| {
        for (i, (read, source)) in task.reads.iter().zip(&sources).enumerate() {
            let array = converted(load.call1((source,))?, read)?;
            place_array(py, i, &array, place)?;
        }
        Ok(())
    })
}

/// Fill a new array with what a recipe describes, read-only once full;
/// stored members of a native kernel's formats read by the engine, the
/// formats judged from the members the recipe's window reads.
pub(super) fn filled<'py>(py: Python<'py>, recipe: &Recipe) -> PyResult<Bound<'py, PyAny>> {
    let prepared = prepared(py, recipe)?;
    let formats = prepared.stored().map(|s| (&*s.format, &*s.version));
    let readers = crate::io::natives(py, formats)?;
    run(py, recipe, &prepared, &readers)
}

/// The array a recipe describes, filled into an engine buffer with the
/// interpreter released, and the leading `steps` that leave one of its
/// axes whole run on it in jobs, each job filling and computing its slab
/// on the pool (`kernels::jobs`); with how many steps ran. No numpy array
/// is made for it. Stored members of a native kernel's formats are read by
/// the engine; where the host reads any, the array is filled whole, the
/// rest through dascore on this thread, and no step is run.
pub fn fill_running(
    py: Python<'_>,
    recipe: &Recipe,
    steps: &[Step],
    float: Option<Float>,
) -> PyResult<(usize, Dense)> {
    let prepared = prepared(py, recipe)?;
    let formats = prepared.stored().map(|s| (&*s.format, &*s.version));
    let readers = crate::io::natives(py, formats)?;
    let free = jobs::free_axis(steps, recipe.ndim());
    if let (Some(float), Some((axis, n))) = (float, free) {
        let leading = &steps[..n];
        let ran = py.detach(|| jobs::run(recipe, &prepared, &readers, leading, axis, float));
        if let Some(dense) = ran.map_err(|e| to_py(py, e, None))? {
            return Ok((n, dense));
        }
    }
    let dense = py.detach(|| prepared.dense(&mut PyHost, &readers));
    Ok((0, dense.map_err(|e| to_py(py, e, None))?))
}

/// Fill a new array with what a recipe describes, stored members `readers`
/// claims read by the engine.
pub fn filled_with<'py>(
    py: Python<'py>,
    recipe: &Recipe,
    readers: &dyn Readers,
) -> PyResult<Bound<'py, PyAny>> {
    run(py, recipe, &prepared(py, recipe)?, readers)
}

/// A recipe checked, the interpreter released meanwhile.
fn prepared(py: Python<'_>, recipe: &Recipe) -> PyResult<Prepared> {
    py.detach(|| fill::prepare(recipe))
        .map_err(|e| to_py(py, e, None))
}

/// A new array filled with a checked recipe's samples, read-only once full.
fn run<'py>(
    py: Python<'py>,
    recipe: &Recipe,
    prepared: &Prepared,
    readers: &dyn Readers,
) -> PyResult<Bound<'py, PyAny>> {
    let shape = PyTuple::new(py, recipe.shape())?;
    let out = numpy(py)?
        .getattr("empty")?
        .call1((shape, dtype_out(py, recipe.dtype())?))?;
    let (ptr, _, _, _) = layout(&out)?;
    let len: usize = out.getattr("nbytes")?.extract()?;
    // SAFETY: the new array is C-contiguous, aligned for its dtype, and no
    // one else holds it until the fill returns.
    let dest = unsafe { Dest::new(ptr as *mut u8, len) };
    py.detach(|| prepared.run_with(&dest, &mut PyHost, readers))
        .map_err(|e| to_py(py, e, None))?;
    out.getattr("flags")?.setattr("writeable", false)?;
    Ok(out)
}
