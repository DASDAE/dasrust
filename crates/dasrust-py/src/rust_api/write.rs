//! The Rust API's writes: patches rebuilt as the patch hooks rebuild one,
//! or read from a file, written with the options named, each set by its
//! builder method.

use std::path::PathBuf;

use dasrust::{Mseed, MseedEncoding, Patch, Sac, Spool};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::patch::{patch_in, raised};

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(write_mseed, m)?)?;
    m.add_function(wrap_pyfunction!(write_sac, m)?)?;
    m.add_function(wrap_pyfunction!(write_sac_files, m)?)?;
    Ok(())
}

/// A patch, or for a path the first one the Rust API reads there.
fn given(source: &Bound<'_, PyAny>) -> PyResult<Patch> {
    match source.extract::<PathBuf>() {
        Ok(path) => {
            let patches = dasrust::read(path).map_err(|e| raised(source.py(), e))?;
            let first = patches.into_iter().next();
            first.ok_or_else(|| PyValueError::new_err("a file of no patch"))
        }
        Err(_) => patch_in(source),
    }
}

/// `patch.write_mseed(path, options)`, or of a spool where `source` is a
/// list.
#[pyfunction]
#[pyo3(signature = (source, path, **options))]
fn write_mseed(
    source: &Bound<'_, PyAny>,
    path: PathBuf,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    let options = mseed_options(options)?;
    let out = match source.extract::<Vec<Bound<'_, PyAny>>>() {
        Ok(patches) => {
            let patches = patches.iter().map(given).collect::<PyResult<Vec<_>>>()?;
            Spool::new(patches).and_then(|spool| spool.write_mseed(path, &options))
        }
        Err(_) => given(source)?.write_mseed(path, &options),
    };
    out.map_err(|e| raised(source.py(), e))
}

/// `patch.write_sac(path, options)`.
#[pyfunction]
#[pyo3(signature = (source, path, **options))]
fn write_sac(
    source: &Bound<'_, PyAny>,
    path: PathBuf,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    let out = given(source)?.write_sac(path, &sac_options(options)?);
    out.map_err(|e| raised(source.py(), e))
}

/// `patch.write_sac_files(dir, options)`.
#[pyfunction]
#[pyo3(signature = (source, dir, **options))]
fn write_sac_files(
    source: &Bound<'_, PyAny>,
    dir: PathBuf,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<PathBuf>> {
    let out = given(source)?.write_sac_files(dir, &sac_options(options)?);
    out.map_err(|e| raised(source.py(), e))
}

fn mseed_options(options: Option<&Bound<'_, PyDict>>) -> PyResult<Mseed> {
    let mut out = Mseed::default();
    for (name, value) in options.into_iter().flatten() {
        out = match name.extract::<String>()?.as_str() {
            "version" => out.version(value.extract()?),
            "encoding" => out.encoding(encoding(&value.extract::<String>()?)?),
            "record_length" => out.record_length(value.extract()?),
            "publication_version" => out.publication_version(value.extract()?),
            "round_times" => out.round_times(value.extract()?),
            _ => return Err(no_option(&name)),
        };
    }
    Ok(out)
}

fn sac_options(options: Option<&Bound<'_, PyDict>>) -> PyResult<Sac> {
    let mut out = Sac::default();
    for (name, value) in options.into_iter().flatten() {
        out = match name.extract::<String>()?.as_str() {
            "version" => out.version(value.extract()?),
            "round_times" => out.round_times(value.extract()?),
            "round_samples" => out.round_samples(value.extract()?),
            _ => return Err(no_option(&name)),
        };
    }
    Ok(out)
}

fn encoding(name: &str) -> PyResult<MseedEncoding> {
    Ok(match name {
        "auto" => MseedEncoding::Auto,
        "steim1" => MseedEncoding::Steim1,
        "steim2" => MseedEncoding::Steim2,
        "int32" => MseedEncoding::Int32,
        _ => return Err(PyTypeError::new_err(format!("no encoding {name}"))),
    })
}

fn no_option(name: &Bound<'_, PyAny>) -> PyErr {
    PyTypeError::new_err(format!("no option {name}"))
}
