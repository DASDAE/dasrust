//! `chunk`: the caller's arguments refused or resolved as dascore's
//! `build_chunk_plan` does, the plan the engine makes, and its outputs
//! assembled from their members when a row loads: each member read through
//! the spool it came from, trimmed to its slice, and the members laid end
//! to end with the engine's lazy join, labelled on their stretch's grid.

mod args;
mod assembly;
mod collapse;
mod layout;
mod merge;
mod reads;

use std::sync::OnceLock;

use dasrust_core::assemble::{self, Merge};
use dasrust_core::catalog::residual::Residuals;
use dasrust_core::plan::output::Stretch;
use dasrust_core::relation::defs::Bound as End;
use pyo3::PyTraverseError;
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyString, PyTuple};

// the spool's items the parts name, as `super::...`
use super::{
    Held, Source, State, backend, chunk_plan, fill, indexed, load, report, residuals, spool_of,
    state, union,
};
use crate::convert::numpy;

pub(super) use args::merge_plan;
pub use args::{Fill, Options, Rows, plan_chunk, spool_chunk, spool_chunk_plan};
pub use assembly::load_output;
pub(super) use assembly::{assembled, on_grid};
pub(super) use collapse::{Frames, Over, over, presented, unemptied};
pub use layout::layout_id;
pub(super) use merge::merged_coord;
pub use merge::{assembly_coords, assembly_join, assembly_patch, spool_concatenate};
pub(super) use reads::{Reads, read_coord, read_coords};

/// A plan's outputs, and what assembles each from its members: the
/// engine's plan, the spool its members load through, the selections they
/// take after, and the options they merge with.
#[pyclass(frozen, module = "dasrust._engine")]
pub struct Planned {
    pub plan: assemble::Planned,
    /// The spool the plan was made over, whose rows the members are.
    pub parent: Py<State>,
    /// Selections a member takes once its parent loads it: a collapsed
    /// plan's own view's.
    pub outer: Residuals,
    /// The merge's options, for a chunk.
    pub merge: Option<Merge>,
    /// For explicit windows' pieces, which never collapse: the dimensions
    /// besides the plan's they cut, each member trimmed to its row there.
    pub windows: Option<Vec<String>>,
    /// For a cut, the attrs it states on its outputs, as their rows do.
    pub stamps: Vec<String>,
    /// `outer` and `merge` as dascore takes them, made once.
    pub held: (OnceLock<Py<PyTuple>>, OnceLock<Py<PyDict>>),
}

#[pymethods]
impl Planned {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.parent)?;
        residuals::visit(&visit, self.outer.sole_values())?;
        if let Some(m) = &self.merge {
            residuals::visit(&visit, m.sole_values())?;
        }
        visit.call(self.held.0.get())?;
        visit.call(self.held.1.get())
    }
}

impl Planned {
    /// Whether the plan is a fill's, its outputs' gaps filled.
    pub fn fills(&self) -> bool {
        self.merge.as_ref().is_some_and(|m| m.fill.is_some())
    }

    /// `outer` as dascore takes it, made once and only given to dascore's
    /// reads.
    pub fn outer_py<'a, 'py>(&'a self, py: Python<'py>) -> PyResult<&'a Bound<'py, PyTuple>> {
        if self.held.0.get().is_none() {
            let _ = self
                .held
                .0
                .set(residuals::as_tuple(py, &self.outer)?.unbind());
        }
        Ok(self.held.0.get().expect("the tuple made").bind(py))
    }

    /// The merge's options as dascore takes them, none for none; made once
    /// and only given to dascore's reads.
    pub fn merge_py<'a, 'py>(&'a self, py: Python<'py>) -> PyResult<&'a Bound<'py, PyDict>> {
        if self.held.1.get().is_none() {
            let made = residuals::merge_dict(py, self.merge.as_ref())?.unbind();
            let _ = self.held.1.set(made);
        }
        Ok(self.held.1.get().expect("the dict made").bind(py))
    }

    /// The attrs its outputs state as a cut stated them: its own, and
    /// those of the spool it plans over.
    pub fn stamped(&self, py: Python<'_>) -> Vec<String> {
        let mut out = self.parent.get().stamped(py);
        out.extend(
            self.stamps
                .iter()
                .filter(|x| !out.contains(x))
                .cloned()
                .collect::<Vec<_>>(),
        );
        out
    }
}

/// A bound as the Python value a selection takes.
pub(super) fn value_of<'py>(
    py: Python<'py>,
    b: &End,
    time: Option<bool>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = numpy(py)?;
    Ok(match b {
        End::Num(x) => np.getattr("float64")?.call1((*x,))?,
        End::Ticks(t) => match time {
            Some(true) => np.getattr("datetime64")?.call1((*t, "ns"))?,
            None => np.getattr("int64")?.call1((*t,))?,
            Some(false) => np.getattr("timedelta64")?.call1((*t, "ns"))?,
        },
        End::Str(s) => PyString::new(py, s).into_any(),
    })
}

/// A stretch slice as dascore's `_{dim}_stretch` spec states it.
pub(super) fn spec<'py>(py: Python<'py>, s: &Stretch) -> PyResult<Option<Bound<'py, PyAny>>> {
    Ok(match s {
        Stretch::Labels => Some(PyString::new(py, "labels").into_any()),
        Stretch::Exact {
            grid,
            first,
            size,
            dtype,
        } => Some(
            (
                grid.origin,
                grid.num,
                grid.den,
                grid.count,
                grid.phase,
                *first,
                *size,
                &**dtype,
            )
                .into_pyobject(py)?
                .into_any(),
        ),
        Stretch::Float {
            grid,
            first,
            size,
            dtype,
        } => {
            let np = numpy(py)?;
            let f = |x: f64| np.getattr("float64")?.call1((x,));
            Some(
                PyTuple::new(
                    py,
                    [
                        f(grid.origin)?,
                        f(grid.step)?,
                        PyInt::new(py, 0).into_any(),
                        PyInt::new(py, grid.count).into_any(),
                        PyInt::new(py, 0).into_any(),
                        PyInt::new(py, *first).into_any(),
                        PyInt::new(py, *size).into_any(),
                        PyString::new(py, dtype).into_any(),
                    ],
                )?
                .into_any(),
            )
        }
    })
}
