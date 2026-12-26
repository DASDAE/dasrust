//! `dasrust.stream`: the crate's live stream, with Python's patches in and
//! out. One thread reads the source (`dasrust._helpers.feed`), and one writes
//! what is saved.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::task::Poll;
use std::thread::JoinHandle;
use std::time::Duration;

use dasrust::{Attrs, Data, Patch, Spool, Value};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyUserWarning};
use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyByteArray, PyBytes, PyDict, PyTuple};

use crate::errors::host;
use crate::lazy::{LazyArray, memory_recipe};
use crate::manager::Manager;
use crate::patch::{from_dascore, new_patch};
use crate::rust_api::patch::{raised, value_in, value_out};

/// A length of time as Python states one, in seconds.
struct Seconds(f64);

impl<'py> FromPyObject<'_, 'py> for Seconds {
    type Error = PyErr;

    fn extract(value: Borrowed<'_, 'py, PyAny>) -> PyResult<Seconds> {
        let float = python!(value.py(), "dascore.utils.time", "to_float")?;
        Ok(Seconds(float.call1((value,))?.extract()?))
    }
}

/// The last packets of live data, as ordinary spools.
///
/// Parameters
/// ----------
/// source
///     Patches, or messages that each hold one in DASCore's Arrow format: any
///     iterable, read in a thread of its own until it ends. Leave it out to
///     give them with `push`.
/// keep
///     How long the samples are kept, counted back from the newest one of any
///     channel: seconds, a timedelta or a quantity of time.
///
/// Notes
/// -----
/// See `docs/streaming.md`.
#[pyfunction]
#[pyo3(signature = (source=None, *, keep))]
pub fn stream(source: Option<&Bound<'_, PyAny>>, keep: Bound<'_, PyAny>) -> PyResult<Py<Stream>> {
    let py = keep.py();
    let keep: Seconds = keep.extract()?;
    let inner = dasrust::Stream::new(keep.0).map_err(|e| raised(py, e))?;
    let writer = Mutex::default();
    let stream = Py::new(py, Stream { inner, writer })?;
    if let Some(source) = source {
        let packets = source
            .try_iter()
            .map_err(|e| match e.is_instance_of::<PyTypeError>(py) {
                true => PyTypeError::new_err(
                    "source must be iterable. For a function that returns the next message, write \
                 dc.stream(iter(function, None), keep=...).",
                ),
                false => e,
            })?;
        python!(py, "dasrust._helpers", "feed")?.call1((&stream, packets))?;
    }
    Ok(stream)
}

/// The last packets of live data (`dasrust.stream`).
#[pyclass(frozen, module = "dasrust._engine")]
pub struct Stream {
    inner: dasrust::Stream,
    /// The thread that writes what is saved.
    writer: Mutex<Option<JoinHandle<()>>>,
}

#[pymethods]
impl Stream {
    /// Add a packet: a patch, or the bytes of one in DASCore's Arrow format.
    ///
    /// Any thread may call this, and it never waits.
    fn push(&self, packet: &Bound<'_, PyAny>) -> PyResult<()> {
        push(&self.inner, packet)
    }

    /// All that is kept now: a patch for each channel and stretch without a gap.
    fn spool<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let spool = py.detach(|| self.inner.spool());
        spool_out(py, spool)
    }

    /// Iterate over complete windows as they pass: a spool for each.
    ///
    /// Parameters
    /// ----------
    /// time
    ///     The length of a window: seconds, a timedelta or a quantity of time.
    /// overlap
    ///     How far each window reaches into the one before.
    /// wait
    ///     How long after a window's end it is given, so that late packets are
    ///     in it: the longest a sample takes to arrive.
    #[pyo3(
        signature = (time, overlap=None, *, wait=Seconds(10.0)),
        text_signature = "($self, time, overlap=None, *, wait=10)"
    )]
    fn windows(
        &self,
        py: Python<'_>,
        time: Seconds,
        overlap: Option<Seconds>,
        wait: Seconds,
    ) -> PyResult<Windows> {
        let overlap = overlap.map_or(0.0, |o| o.0);
        let inner = self.inner.windows(time.0, overlap, wait.0);
        let inner = inner.map_err(|e| raised(py, e))?;
        Ok(Windows { inner, lost: 0 })
    }

    /// Write all that comes in to a folder, a file for each `time` of data.
    ///
    /// `dc.spool(folder).update()` reads those written so far.
    #[pyo3(
        signature = (folder, time=Seconds(60.0)),
        text_signature = "($self, folder, time=60)"
    )]
    fn save(slf: &Bound<'_, Stream>, folder: PathBuf, time: Seconds) -> PyResult<()> {
        let (py, this) = (slf.py(), slf.get());
        // (Python's error names the folder)
        let exists = [("exist_ok", true)].into_py_dict(py)?;
        python!(py, "os", "makedirs")?.call((&folder,), Some(&exists))?;
        let mut batches = this.inner.batches(time.0).map_err(|e| raised(py, e))?;
        let writer = spawn(&this.inner, move |_| {
            batches.try_for_each(|batch| Python::attach(|py| write(py, batch, &folder)))
        });
        *this.writer.lock().expect("no thread panics here") = Some(writer);
        // a thread that is writing as the interpreter ends would crash it
        python!(py, "atexit", "register")?.call1((slf.getattr("close")?,))?;
        Ok(())
    }

    /// End the stream, once what is saved is written.
    ///
    /// An error that ended it before, in the source or in `save`, is raised,
    /// once.
    fn close(slf: &Bound<'_, Stream>) -> PyResult<()> {
        let (py, this) = (slf.py(), slf.get());
        let mut ended = this.inner.close();
        let writer = this.writer.lock().expect("no thread panics here").take();
        if let Some(writer) = writer {
            python!(py, "atexit", "unregister")?.call1((slf.getattr("close")?,))?;
            // (a panic is caught and ends the stream, in `spawn`)
            let _ = py.detach(|| writer.join());
            ended = ended.and(this.inner.close());
        }
        ended.map_err(|e| raised(py, e))
    }

    /// End the stream as its source has: with an error or without. What comes
    /// after the stream was closed changes nothing.
    #[pyo3(signature = (error=None))]
    fn _end(&self, error: Option<Bound<'_, PyAny>>) {
        if self.inner.is_closed() {
            return;
        }
        match error {
            Some(error) => self.inner.fail(host(PyErr::from_value(error)).into()),
            // (an error that ended it just now is not for the source)
            None => self.inner.close().unwrap_or_else(|e| self.inner.fail(e)),
        }
    }

    fn __enter__(slf: Py<Stream>) -> Py<Stream> {
        slf
    }

    #[pyo3(signature = (kind, *_rest))]
    fn __exit__(
        slf: &Bound<'_, Stream>,
        kind: Bound<'_, PyAny>,
        _rest: Bound<'_, PyTuple>,
    ) -> PyResult<()> {
        let closed = Stream::close(slf);
        // an error under way is the one to raise
        if kind.is_none() { closed } else { Ok(()) }
    }
}

/// The windows of a stream, as they pass (`Stream.windows`).
#[pyclass(module = "dasrust._engine")]
pub struct Windows {
    inner: dasrust::Windows,
    /// The windows lost that were warned of.
    lost: u64,
}

#[pymethods]
impl Windows {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let window = loop {
            // an interrupt is looked for ten times a second
            let next = py.detach(|| self.inner.next_within(Duration::from_millis(100)));
            match next {
                Poll::Ready(window) => break window,
                Poll::Pending => py.check_signals()?,
            }
        };
        let lost = self.inner.lost() - std::mem::replace(&mut self.lost, self.inner.lost());
        if lost > 0 {
            let message = format!(
                "Up to {lost} windows were passed over: their samples had left the stream before the \
                 loop asked for them. Give `dc.stream` a longer `keep`, or do less in the loop."
            );
            warn(py, &message)?;
        }
        window.map(|spool| spool_out(py, spool)).transpose()
    }
}

/// Runs work in a thread of its own, which ends the stream where it fails.
fn spawn(
    stream: &dasrust::Stream,
    work: impl FnOnce(&dasrust::Stream) -> PyResult<()> + Send + 'static,
) -> JoinHandle<()> {
    let stream = stream.clone();
    std::thread::spawn(move || {
        let done = catch_unwind(AssertUnwindSafe(|| work(&stream)));
        let panicked = |_| Err(PyRuntimeError::new_err("A thread of the stream panicked."));
        if let Err(e) = done.unwrap_or_else(panicked) {
            stream.fail(host(e).into());
        }
        // its packets are Python's arrays: a thread that is not attached would
        // leave them until the next call of this library
        Python::try_attach(|_| drop(stream));
    })
}

fn warn(py: Python<'_>, message: &str) -> PyResult<()> {
    let category = py.get_type::<PyUserWarning>();
    python!(py, "dasrust._helpers", "warn")?.call1((message, category))?;
    Ok(())
}

fn push(stream: &dasrust::Stream, packet: &Bound<'_, PyAny>) -> PyResult<()> {
    let py = packet.py();
    let message = match (packet.cast::<PyBytes>(), packet.cast::<PyByteArray>()) {
        (Ok(bytes), _) => Some(bytes.as_bytes().to_vec()),
        (_, Ok(bytes)) => Some(bytes.to_vec()),
        _ => None,
    };
    let kept = match message {
        Some(message) => py.detach(|| stream.push_bytes(message)),
        None => {
            let patch = patch_in(packet)?;
            py.detach(|| stream.push(patch))
        }
    };
    if !kept.map_err(|e| raised(py, e))? {
        warn(
            py,
            "Packets are left out of the stream: they are older than all it keeps, or dated more \
             than ten minutes after this computer's clock.",
        )?;
    }
    Ok(())
}

/// A Python patch as the stream holds it: its samples where they are.
fn patch_in(packet: &Bound<'_, PyAny>) -> PyResult<Patch> {
    let py = packet.py();
    if !packet.is_instance(python!(py, "dascore", "Patch")?)? {
        let message = format!(
            "A stream takes patches, or messages as bytes, not {}. Make patches of them first, \
             as in dc.stream(map(decode, messages), keep=...).",
            packet.get_type().name()?
        );
        return Err(PyTypeError::new_err(message));
    }
    let patch = match packet.is_instance(python!(py, "dasrust", "Patch")?)? {
        true => packet.clone(),
        false => from_dascore(packet)?,
    };
    let coords = (*patch.getattr("coords")?.cast::<Manager>()?.get().inner).clone();
    let array = python!(py, "numpy", "asarray")?.call1((patch.getattr("data")?,))?;
    let data = Data::lazy(memory_recipe(&array)?).map_err(|e| raised(py, e))?;
    let mut attrs = Attrs::new();
    let dumped = patch.getattr("attrs")?.call_method0("model_dump")?;
    for (name, value) in dumped.cast::<PyDict>()?.iter() {
        attrs.insert(&name.extract::<String>()?, attr_in(&value)?);
    }
    Patch::new(data, coords, attrs).map_err(|e| raised(py, e))
}

/// An attr's value; a number of numpy's as a plain one, and a quantity as its
/// text, as the reader of the Arrow format gives them.
fn attr_in(value: &Bound<'_, PyAny>) -> PyResult<Value> {
    let py = value.py();
    if let Some(held) = value_in(value)? {
        return Ok(held);
    }
    let plain = match value.is_instance(python!(py, "numpy", "generic")?)? {
        true => value.call_method0("item")?,
        false => python!(py, "dascore.units", "get_quantity_str")?.call1((value,))?,
    };
    value_in(&plain)?.ok_or_else(|| {
        PyTypeError::new_err(format!("A stream does not take attrs like {value:?}."))
    })
}

/// A spool of the crate's as Python's, its samples read when asked for.
fn spool_out<'py>(py: Python<'py>, spool: dasrust::Result<Spool>) -> PyResult<Bound<'py, PyAny>> {
    let patches = py.detach(|| spool?.iter().collect::<dasrust::Result<Vec<Patch>>>());
    let patches = patches.map_err(|e| raised(py, e))?;
    let patches = patches.iter().map(|p| patch_out(py, p));
    let patches = patches.collect::<PyResult<Vec<_>>>()?;
    python!(py, "dasrust", "spool")?.call1((patches,))
}

fn patch_out<'py>(py: Python<'py>, patch: &Patch) -> PyResult<Bound<'py, PyAny>> {
    let attrs = PyDict::new(py);
    for (name, value) in patch.attrs().iter() {
        attrs.set_item(name, value_out(py, value)?)?;
    }
    let recipe = patch.data().recipe().map_err(|e| raised(py, e))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("data", LazyArray::lazy(py, recipe, true)?)?;
    kwargs.set_item("coords", Manager::from_core(py, patch.coords().clone())?)?;
    kwargs.set_item("dims", PyTuple::new(py, patch.dims())?)?;
    kwargs.set_item("attrs", attrs)?;
    new_patch(&kwargs)
}

/// Writes a file of its own name, which starts with a dot until the file is
/// whole: a spool of the folder passes over such.
fn write(py: Python<'_>, batch: dasrust::Result<Spool>, folder: &Path) -> PyResult<()> {
    let spool = spool_out(py, batch)?;
    let start = spool.get_item(0)?.call_method1("get_coord", ("time",))?;
    let start = start.call_method0("min")?;
    let start = start.call_method1("astype", ("M8[s]",))?.to_string();
    let id = python!(py, "uuid", "uuid4")?.call0()?.getattr("hex")?;
    let name = format!("{}_{id}.h5", start.replace(':', "-"));
    let part = folder.join(format!(".{name}"));
    python!(py, "dasrust", "write")?.call1((spool, &part, "DASDAE"))?;
    Ok(std::fs::rename(part, folder.join(name))?)
}
