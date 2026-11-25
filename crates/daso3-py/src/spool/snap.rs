//! `Spool.snap_coords`: each patch snapped alone as it loads. The rows a
//! snap moves state the snapped coordinate, read from their sources now;
//! the view is a one-part union of the rows, which snaps each patch it
//! loads.

use std::collections::HashMap;
use std::sync::Arc;

use daso3_core::catalog::union::Origin;
use daso3_core::coords::Coord;
use daso3_core::plan::derived::identity;
use daso3_core::plan::snapping;
use daso3_core::relation::Def;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::chunk::read_coords;
use super::union::{of_parts, token, trimmed};
use super::{backend, state};
use crate::errors::{dascore, to_py};

/// Lazily snap each patch alone, as `Patch.snap_coords` does as it loads.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#snap_coords>.
#[pyfunction]
#[pyo3(signature = (spool, *coords, reverse = false, step = None, max_shift = None))]
pub fn spool_snap_coords<'py>(
    spool: &Bound<'py, PyAny>,
    coords: Vec<String>,
    reverse: bool,
    step: Option<Bound<'py, PyAny>>,
    max_shift: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let s = state(spool)?;
    let rows = s.get().framed_rows(py)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("reverse", reverse)?;
    kwargs.set_item("step", &step)?;
    kwargs.set_item("max_shift", &max_shift)?;
    let every = reverse || step.is_some();
    let names = match coords.is_empty() {
        true => snapping::dims(&rows),
        false => coords.clone(),
    };
    let limit = crate::py::max_index_runs(py)?;
    let quiet = python!(py, "dascore.utils.misc", "suppress_warnings")?;
    let warning = py.get_type::<pyo3::exceptions::PyUserWarning>();
    let mut snapped: HashMap<(usize, Arc<str>), Def> = HashMap::new();
    let frame = s.get().frame(py)?;
    let columns = frame.getattr("columns")?;
    for dim in &names {
        let column = format!("{dim}_step");
        if !columns.contains(&column)? {
            let msg = format!("Coordinate '{dim}' is not a dimension of this spool.");
            return Err(dascore(py, "CoordError", msg));
        }
        // the steps are read as floats, which refuses a column of objects
        // holding times
        let steps = frame.get_item(&column)?;
        if steps.getattr("dtype")?.str()?.to_str()? == "object" {
            python!(py, "dascore.utils.time", "to_float")?
                .call1((steps.call_method0("to_numpy")?,))?;
        }
        for i in snapping::moving(&rows, dim, every) {
            // a row planning recovers no coordinate of is refused as
            // dascore's snap of nothing is
            let manager = read_coords(py, s.get(), &rows, i, dim, false)?;
            let manager = manager.unwrap_or_else(|| py.None().into_bound(py));
            // warned as the patches load
            let done = crate::py::within(&quiet.call1((&warning,))?, |_| {
                manager.call_method("snap", (dim,), Some(&kwargs))
            })?;
            let done = done.get_item(0)?;
            let done = done.cast::<crate::manager::Manager>()?;
            let entries = &done.get().inner.entries;
            let Some(entry) = entries.iter().find(|e| *e.name == **dim) else {
                continue;
            };
            let def = match &entry.coord {
                Coord::Numeric(c) => Def::of_numeric(c, limit).map_err(|e| to_py(py, e, None))?,
                Coord::Text(t) => Def::of_text(t, &t.store.descr()),
            };
            snapped.insert((i, Arc::from(dim.as_str())), def);
        }
    }
    let dims = trimmed(py, s.get(), &rows)?;
    let cands = s.get().engine(py, |v| v.ordered())?;
    let rel = identity(&rows, &cands, &dims, &token(), &snapped);
    let origins = (0..rows.len()).map(|row| Origin { part: 0, row }).collect();
    let snap = PyTuple::new(
        py,
        [PyTuple::new(py, &coords)?.into_any(), kwargs.into_any()],
    )?;
    let parts = vec![(s.unbind(), rows)];
    let out = of_parts(
        &spool.get_type(),
        rel,
        parts,
        origins,
        Some(snap.unbind()),
        true,
        PyDict::new(py),
    )?;
    backend::keep(spool, out)
}
