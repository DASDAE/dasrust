//! `split`: the spool's rows in windows of a size, or in a count of
//! spools, each a view of its own rows. As dascore's generator, nothing is
//! checked or counted until the first spool is asked for.

use std::sync::Mutex;

use pyo3::PyTraverseError;
use pyo3::exceptions::PyValueError;
use pyo3::gc::PyVisit;
use pyo3::prelude::*;

use super::{spool_of, state, with_ids};
use crate::convert::numpy;
use crate::errors::dascore;
use dasrust_core::catalog::positions::Positions;
use dasrust_core::pool::locked;

/// What a split has left to give.
enum Left {
    Unstarted,
    /// The first spool is being found, which a second caller may not wait
    /// for, as a generator already executing refuses it.
    Starting,
    /// The spool's positions, the steps of windows over its kept rows and
    /// over those dascore's positions count, and how many were given.
    Windows {
        positions: Positions,
        steps: (usize, usize),
        given: usize,
    },
    Done,
}

/// The spools a split gives, one at a time. It holds the spool and the
/// arguments, which a cycle may run through (a split kept on its spool),
/// so the collector sees and clears them.
#[pyclass(module = "dasrust._engine")]
pub struct Split {
    spool: Option<Py<PyAny>>,
    size: Option<Py<PyAny>>,
    count: Option<Py<PyAny>>,
    left: Mutex<Left>,
}

impl Split {
    /// The windows over the spool's rows, their step found as dascore's is:
    /// a count's is `int(np.ceil(len / count))`, a size's is the size; a
    /// step past every row takes them all.
    fn start(&self, py: Python<'_>, spool: &Bound<'_, PyAny>) -> PyResult<Left> {
        let (name, given) = match (&self.size, &self.count) {
            (Some(x), None) => ("size", x.bind(py)),
            (None, Some(x)) => ("count", x.bind(py)),
            _ => {
                let msg = "Spool.split requires exactly one of size or count.";
                return Err(dascore(py, "ParameterError", msg));
            }
        };
        if given.le(0)? {
            let msg = format!("Spool.split requires a positive size or count, got {given}.");
            return Err(dascore(py, "ParameterError", msg));
        }
        let float = python!(py, "builtins", "float")?.call1((given,))?;
        if !float.call_method0("is_integer")?.is_truthy()? {
            let msg = format!("Spool.split requires {name} to be a whole number, got {given}.");
            return Err(dascore(py, "ParameterError", msg));
        }
        let int = python!(py, "builtins", "int")?;
        let step_of = |length: usize| -> PyResult<usize> {
            let step = match self.count {
                Some(_) => numpy(py)?
                    .getattr("ceil")?
                    .call1((length.into_pyobject(py)?.div(given)?,))?,
                None => given.clone(),
            };
            Ok(int.call1((step,))?.extract().unwrap_or(usize::MAX))
        };
        step_of(spool.len()?)?;
        if spool.len()? == 0 {
            return Ok(Left::Done);
        }
        let s = state(spool)?;
        let positions = s.get().engine(py, |v| v.positions())?;
        let steps = (
            step_of(positions.kept().len())?,
            step_of(positions.counted())?,
        );
        Ok(Left::Windows {
            positions,
            steps,
            given: 0,
        })
    }
}

#[pymethods]
impl Split {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let Some(spool) = self.spool.as_ref().map(|s| s.bind(py)) else {
            return Ok(None);
        };
        let starting = {
            let mut left = locked(&self.left);
            match *left {
                Left::Unstarted => {
                    *left = Left::Starting;
                    true
                }
                Left::Starting => return Err(PyValueError::new_err("generator already executing")),
                _ => false,
            }
        };
        if starting {
            let left = self.start(py, spool).inspect_err(|_| {
                *locked(&self.left) = Left::Done;
            })?;
            *locked(&self.left) = left;
        }
        let picked = {
            let mut left = locked(&self.left);
            match &mut *left {
                Left::Windows {
                    positions,
                    steps,
                    given,
                } if given.saturating_mul(steps.0) < positions.kept().len() => {
                    let k = *given;
                    *given += 1;
                    let window = |step: usize| {
                        move |n: usize| {
                            let start = k.saturating_mul(step).min(n);
                            Ok::<_, PyErr>((start..start.saturating_add(step).min(n)).collect())
                        }
                    };
                    positions.window(window(steps.0), window(steps.1), false)?
                }
                _ => {
                    *left = Left::Done;
                    return Ok(None);
                }
            }
        };
        let s = state(spool)?;
        let member = s.get().derive(py, with_ids(s.get(), picked), None);
        Ok(Some(spool_of(spool, member)?.unbind()))
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.spool)?;
        visit.call(&self.size)?;
        visit.call(&self.count)
    }

    fn __clear__(&mut self) {
        (self.spool, self.size, self.count) = (None, None, None);
    }
}

/// Yield sub-patches based on specified parameters.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#split>.
#[pyfunction]
#[pyo3(signature = (spool, size = None, count = None))]
pub fn spool_split(
    spool: &Bound<'_, PyAny>,
    size: Option<Bound<'_, PyAny>>,
    count: Option<Bound<'_, PyAny>>,
) -> Split {
    let keep = |x: Option<Bound<'_, PyAny>>| x.filter(|x| !x.is_none()).map(Bound::unbind);
    Split {
        spool: Some(spool.clone().unbind()),
        size: keep(size),
        count: keep(count),
        left: Mutex::new(Left::Unstarted),
    }
}
