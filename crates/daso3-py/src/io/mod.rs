//! The native readers' bindings: HDF5 values as h5py gives them, whether a
//! dascore reader is the engine's to stand in for, the native-reader
//! switch, the kernels' patches as `PatchMeta` and their stamps, and the IO
//! functions.

pub mod attrs;
pub mod eligible;
pub mod format;
pub mod h5;
pub mod ingest;
pub mod meta;
pub mod provider;
pub mod read;
pub mod row;
pub mod scan;
pub mod stamp;
pub mod switch;

use daso3_core::io::kernels::{self, Natives};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// dascore's reader of a format and version (`FiberIO.manager.get_fiberio`).
pub fn fiberio<'py>(
    py: Python<'py>,
    format: impl IntoPyObject<'py>,
    version: impl IntoPyObject<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let kw = PyDict::new(py);
    kw.set_item("format", format)?;
    kw.set_item("version", version)?;
    let manager = python!(py, "dascore.io.core", "FiberIO")?.getattr("manager")?;
    manager.call_method("get_fiberio", (), Some(&kw))
}

/// Whether a dascore reader is one a native kernel reads: a built-in of a
/// format and version a kernel stands for.
pub fn kernel_io(io: &Bound<'_, PyAny>) -> PyResult<bool> {
    let format: String = io.getattr("name")?.extract()?;
    let version: String = io.getattr("version")?.extract()?;
    if kernels::kernel(&format, &version).is_none() {
        return Ok(false);
    }
    Ok(matches!(
        eligible::step(io)?,
        daso3_core::io::detect::steps::Step::Native { .. }
    ))
}

/// The kernels a fill reads stored members of these formats and versions
/// with here: none with native readers off, else each whose dascore reader
/// is a built-in, judged once per format and version.
pub fn natives<'a>(
    py: Python<'_>,
    formats: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> PyResult<Natives> {
    // each pair as given once, before any is uppercased
    let mut given: Vec<(&str, &str)> = vec![];
    for pair in formats {
        if !given.contains(&pair) {
            given.push(pair);
        }
    }
    let mut pairs: Vec<(String, String)> = vec![];
    for (format, version) in given {
        let pair = (format.to_uppercase(), version.to_string());
        if !pairs.contains(&pair) && kernels::kernel(format, version).is_some() {
            pairs.push(pair);
        }
    }
    if pairs.is_empty() || !switch::enabled(py)? {
        return Ok(Natives::default());
    }
    let mut found = vec![];
    for (format, version) in pairs {
        if kernel_io(&fiberio(py, &format, &version)?)? {
            found.push((format, version));
        }
    }
    Ok(Natives::new(found))
}

/// For the tests: how many files the DASDAE kernel decoded and how many
/// windows native kernels read, so far.
#[pyfunction]
pub fn native_counts() -> (usize, usize) {
    (kernels::decoded(), kernels::reads())
}

/// For the tests: each native built-in's class and the default snap the
/// engine holds for it.
#[pyfunction]
pub fn default_snaps(py: Python<'_>) -> PyResult<Vec<(&'static str, Bound<'_, PyAny>)>> {
    use daso3_core::io::readers;
    readers::natives()
        .map(|class| {
            let snap = readers::default_snap(class).expect("a native built-in");
            Ok((class, eligible::snap_object(py, snap)?))
        })
        .collect()
}

/// For the tests: each dascore constant the kernels hold a copy of, by its
/// qualified name: a dict's items in order, or a sequence's members.
#[pyfunction]
pub fn kernel_constants() -> Vec<(&'static str, Vec<Vec<&'static str>>)> {
    use daso3_core::io::kernels::found::Constant;
    kernels::constants()
        .map(|(name, c)| {
            let values = match c {
                Constant::Map(m) => m.iter().map(|(k, v)| vec![*k, *v]).collect(),
                Constant::Names(n) => n.iter().map(|x| vec![*x]).collect(),
            };
            (*name, values)
        })
        .collect()
}
