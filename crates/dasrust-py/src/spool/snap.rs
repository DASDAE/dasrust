//! `Spool.snap_coords`: each patch snapped alone as it loads. The rows a
//! snap moves state the snapped coordinate, and what lies along it where it
//! turns round, read from their sources now;
//! the view is a one-part union of the rows, which snaps each patch it
//! loads.

use std::collections::HashMap;
use std::sync::Arc;

use dasrust_core::coords::Coord;
use dasrust_core::index::union::Origin;
use dasrust_core::plan::derived::identity;
use dasrust_core::plan::snapping;
use dasrust_core::relation::Def;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::chunk::read_coords;
use super::state;
use super::union::{of_parts, token};
use crate::errors::{Raised, dascore};
use crate::py::{Maybe, none};

/// The refusal of a step of a spool that only dascore takes, with how to
/// take it there.
pub(super) fn left_to_dascore(what: &str, step: &str) -> PyErr {
    pyo3::exceptions::PyNotImplementedError::new_err(format!(
        "dasrust does not {what}. Take this step with dascore: \
         dasrust.spool(list(dascore.spool(list(spool)).{step}))."
    ))
}

/// The names a snap's `(names, options)` gives a patch of these dimensions:
/// those it has, none naming every one; None where it leaves it as it is.
pub(super) fn names<'py>(
    snap: &Bound<'py, PyTuple>,
    dims: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyTuple>>> {
    let given: Vec<String> = snap.get_item(0)?.extract()?;
    let mut held = vec![];
    for name in &given {
        if dims.contains(name)? {
            held.push(name);
        }
    }
    let some = given.is_empty() || !held.is_empty();
    some.then(|| PyTuple::new(snap.py(), held)).transpose()
}

/// Lazily snap each patch alone, as `Patch.snap_coords` does as it loads.
/// `shared` is left to dascore.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#snap_coords>.
#[pyfunction]
#[pyo3(signature = (
    spool, *coords, reverse = false, step = None, max_shift = None, shared = Maybe::Omitted
))]
pub fn spool_snap_coords<'py>(
    spool: &Bound<'py, PyAny>,
    coords: Vec<String>,
    reverse: bool,
    step: Option<Bound<'py, PyAny>>,
    max_shift: Option<Bound<'py, PyAny>>,
    shared: Maybe<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    if matches!(shared, Maybe::Given(x) if !x.is(false.into_pyobject(py)?)) {
        let step = "snap_coords(\"time\", shared=True)";
        return Err(left_to_dascore("snap patches onto one shared grid", step));
    }
    let spool = &super::labels::cut(spool)?;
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
    let warning = py.get_type::<pyo3::exceptions::PyUserWarning>();
    let mut snapped: HashMap<(usize, Arc<str>), Def> = HashMap::new();
    let frame = s.get().frame(py)?;
    let columns = frame.getattr("columns")?;
    for dim in &names {
        let column = format!("{dim}_step");
        let has = |i| rows.has_dim(i, dim);
        if !columns.contains(&column)? || (!rows.is_empty() && !(0..rows.len()).any(has)) {
            let msg = format!("Coordinate '{dim}' is not a dimension of this spool.");
            return Err(dascore(py, "CoordError", msg));
        }
        // the steps are read as floats, which refuses a column of objects
        // holding times
        let stating = snapping::stating(&rows, dim);
        let mut steps = frame.get_item(&column)?;
        if stating.len() < rows.len() {
            steps = steps.getattr("iloc")?.get_item(stating.clone())?;
            steps = steps.call_method0("infer_objects")?;
        }
        if steps.getattr("dtype")?.str()?.to_str()? == "object" {
            python!(py, "dascore.utils.time", "to_float")?
                .call1((steps.call_method0("to_numpy")?,))?;
        }
        for i in stating {
            if !snapping::moving(&rows, dim, i, every) {
                continue;
            }
            let riders = snapping::riders(&rows, dim, i, reverse);
            // a row planning recovers no coordinate of is refused as
            // dascore's snap of nothing is
            let manager = read_coords(py, s.get(), &rows, i, dim, !riders.is_empty())?;
            let manager = manager.unwrap_or_else(|| none(py));
            // warned as the patches load
            let done = crate::py::within(
                &crate::helpers::suppress_warnings(warning.as_any())?,
                |_| manager.call_method("snap", (dim,), Some(&kwargs)),
            )?;
            let done = done.get_item(0)?;
            let done = done.cast::<crate::manager::Manager>()?;
            for entry in &done.get().inner.entries {
                let own = entry.name == *dim;
                if !own && !riders.iter().any(|r| **r == *entry.name) {
                    continue;
                }
                let def = match &entry.coord {
                    Coord::Numeric(c) => Def::of_numeric(c, limit).raised(py)?,
                    Coord::Text(t) => Def::of_text(t),
                };
                // a rider of no label states what it did
                if own || def.len != Some(0) {
                    snapped.insert((i, entry.name.as_str().into()), def);
                }
            }
        }
    }
    let dims = s.get().residuals(py)?.trimmed_by(&rows);
    let cands = s.get().engine(py, |v| v.ordered())?;
    let rel = identity(
        &rows,
        &cands,
        &dims,
        &token(),
        &snapped,
        &Default::default(),
    );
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
    super::keep(spool, out)
}
