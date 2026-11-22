//! The host of a fill: what the engine cannot read or convert itself, read
//! through dascore's readers and converted with numpy, on the calling thread.

use daso3_core::io::kernels::Natives;
use daso3_core::lazy::error::Error;
use daso3_core::lazy::fill::{self, Dest, Fail, Host, Readers, Strided};
use daso3_core::lazy::jobs::{Read, Task};
use daso3_core::lazy::recipe::Recipe;
use daso3_core::lazy::source::Source;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySlice, PyTuple};

use super::dascore::array_source;
use super::memory::{Holder, layout_of};
use super::to_py;
use crate::convert::{dtype_out, numpy};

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

/// Fill a new array with what a recipe describes, read-only once full;
/// stored members of a native kernel's formats read by the engine.
pub(super) fn filled<'py>(py: Python<'py>, recipe: &Recipe) -> PyResult<Bound<'py, PyAny>> {
    // judging the kernels takes a while, and only files need them
    if !recipe.reads_files() {
        return filled_with(py, recipe, &Natives::default());
    }
    let natives = crate::io::natives(py)?;
    filled_with(py, recipe, &natives)
}

/// Fill a new array with what a recipe describes, stored members `readers`
/// claims read by the engine.
pub fn filled_with<'py>(
    py: Python<'py>,
    recipe: &Recipe,
    readers: &dyn Readers,
) -> PyResult<Bound<'py, PyAny>> {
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
    let result = py.detach(|| prepared.run_with(&dest, &mut PyHost, readers));
    match result {
        Ok(()) => {}
        Err(Fail::Engine(e)) => return Err(to_py(py, e)),
        Err(Fail::Host(e)) => return Err(e),
    }
    out.getattr("flags")?.setattr("writeable", false)?;
    Ok(out)
}
