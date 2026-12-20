//! Directory spools of the Rust API: a directory opened as a Rust spool,
//! put through selects as the `spool` hook puts a memory spool, and its
//! members given back as `read` gives a file's patches, with what the open
//! scanned and skipped.

use std::path::PathBuf;

use dasrust::{Open, Spool};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use super::patch::raised;
use super::read::{data_out, patch_out};
use super::spool::{members_of, stepped};

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(open_spool, m)?)?;
    Ok(())
}

/// A directory opened as a Rust spool, its index where `map_dir` (dascore's
/// `directory_index_map_dir`) or `index_path` puts it, and updated where
/// `update`, then put through `steps`, each `(queries, samples)`, then through `after`, as the
/// `spool` hook takes them: how many members it holds (`len`), each loaded
/// where `members` (else none), after they were all loaded once where
/// `again`, the files the root spool skipped as (path,
/// why), and how many files it scanned; and, where `answers` names how (as
/// the `spool` hook's `members`), its members as the `spool` hook gives
/// them. A refusal is raised.
#[pyfunction]
#[pyo3(signature = (directory, steps, members, map_dir=None, after=None, answers=None, update=false, index_path=None, again=false))]
#[allow(clippy::too_many_arguments)]
fn open_spool<'py>(
    py: Python<'py>,
    directory: PathBuf,
    steps: &Bound<'py, PyList>,
    members: bool,
    map_dir: Option<PathBuf>,
    after: Option<&Bound<'py, PyList>>,
    answers: Option<&str>,
    update: bool,
    index_path: Option<PathBuf>,
    again: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mut how = Open::default();
    (how.map_dir, how.index_path) = (map_dir, index_path);
    let opened = py.detach(|| {
        let opened = Spool::open_with(&directory, &how)?;
        match update {
            true => opened.update(),
            false => Ok(opened),
        }
    });
    let opened = opened.map_err(|e| raised(py, e))?;
    let spool = stepped(py, opened.clone(), steps, false, after)?;
    let out = PyDict::new(py);
    out.set_item("len", spool.len().map_err(|e| raised(py, e))?)?;
    let made = PyList::empty(py);
    if again {
        py.detach(|| spool.load_all()).map_err(|e| raised(py, e))?;
    }
    if members {
        let loaded = py.detach(|| spool.load_all()).map_err(|e| raised(py, e))?;
        for patch in &loaded {
            let one = patch_out(py, patch)?;
            one.set_item("data", data_out(py, patch.data())?)?;
            made.append(one)?;
        }
    }
    out.set_item("members", made)?;
    if let Some(by) = answers {
        out.set_item("answers", members_of(py, &spool, by)?.1)?;
    }
    let skipped: Vec<(String, String)> = (opened.skipped().map_err(|e| raised(py, e))?)
        .into_iter()
        .map(|s| (s.path.display().to_string(), s.why))
        .collect();
    out.set_item("skipped", skipped)?;
    out.set_item("scanned", opened.scanned())?;
    Ok(out)
}
