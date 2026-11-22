//! `split`: the spool's rows in windows of a size, or in a count of
//! spools, each a view of its own rows. As dascore's generator, nothing is
//! checked or counted until the first spool is asked for.

use std::sync::Mutex;

use pyo3::prelude::*;

use super::{spool_of, state, with_ids};
use crate::errors::dascore;

/// What a split has left to give.
enum Left {
    Unstarted,
    Windows {
        ids: Vec<i64>,
        step: usize,
        at: usize,
    },
    Done,
}

/// The spools a split gives, one at a time.
#[pyclass(module = "daso3._engine")]
pub struct Split {
    spool: Py<PyAny>,
    size: Option<Py<PyAny>>,
    count: Option<Py<PyAny>>,
    left: Mutex<Left>,
}

/// `ceil(x)` as numpy's gives it, as a whole count.
fn ceil(x: f64) -> usize {
    x.ceil() as usize
}

impl Split {
    /// The windows over the spool's rows, checked as dascore checks them.
    fn start(&self, py: Python<'_>) -> PyResult<Left> {
        let given = match (&self.size, &self.count) {
            (Some(x), None) | (None, Some(x)) => x.bind(py),
            _ => {
                let msg = "Spool.split requires either spool_count or spool_size.";
                return Err(dascore(py, "ParameterError", msg));
            }
        };
        if given.le(0)? {
            let msg = format!("Spool.split requires a positive size or count, got {given}.");
            return Err(dascore(py, "ParameterError", msg));
        }
        let value: f64 = given.extract()?;
        let spool = self.spool.bind(py);
        if spool.len()? == 0 {
            return Ok(Left::Done);
        }
        let s = state(spool)?;
        let ids = s.get().engine(py, |v| v.ordered_ids())?;
        let step = match self.count {
            Some(_) => ceil(ids.len() as f64 / value),
            None => ceil(value),
        };
        Ok(Left::Windows { ids, step, at: 0 })
    }
}

#[pymethods]
impl Split {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let started = matches!(
            *self.left.lock().unwrap_or_else(|e| e.into_inner()),
            Left::Unstarted
        );
        if started {
            let left = self.start(py).inspect_err(|_| {
                *self.left.lock().unwrap_or_else(|e| e.into_inner()) = Left::Done;
            })?;
            *self.left.lock().unwrap_or_else(|e| e.into_inner()) = left;
        }
        let picked = {
            let mut left = self.left.lock().unwrap_or_else(|e| e.into_inner());
            match &mut *left {
                Left::Windows { ids, step, at } if *at < ids.len() => {
                    let end = (*at + *step).min(ids.len());
                    let picked = ids[*at..end].to_vec();
                    *at = end;
                    picked
                }
                _ => {
                    *left = Left::Done;
                    return Ok(None);
                }
            }
        };
        let spool = self.spool.bind(py);
        let s = state(spool)?;
        let member = s.get().derive(py, with_ids(s.get(), picked), None);
        Ok(Some(spool_of(spool, member)?.unbind()))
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
        spool: spool.clone().unbind(),
        size: keep(size),
        count: keep(count),
        left: Mutex::new(Left::Unstarted),
    }
}
