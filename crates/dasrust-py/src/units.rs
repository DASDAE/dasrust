//! Unit strings answered in Rust: the units core reads them as dascore
//! does through pint (`docs/design/units.md`) where the installed pint and
//! dascore are the releases its table was made from, as found once at
//! import. Under any other release, and for every value the core leaves
//! alone, dascore's own helpers answer.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use dasrust_core::io::readers;
use dasrust_core::units::{self as core, num::Num};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::py::{none, obj};

/// Whether the installed pint and dascore are the core's, as found at import.
static RELEASES: OnceLock<bool> = OnceLock::new();
/// Whether the core answers at all; the tests turn it off.
static ENABLED: AtomicBool = AtomicBool::new(true);

/// Find, once, whether the installed pint and dascore are the releases the
/// core's table is of: dascore the pin (found first, by
/// `io::eligible::check_pin`), and the pin the table's dascore. A pint
/// without a version is another release.
pub fn check(py: Python<'_>) -> PyResult<()> {
    if RELEASES.get().is_none() {
        let pint = py.import("pint")?;
        let version = pint
            .getattr("__version__")
            .and_then(|v| v.extract::<String>());
        let dascore = crate::io::eligible::pinned() && readers::pin() == core::DASCORE;
        let _ = RELEASES.set(version.is_ok_and(|v| v == core::PINT) && dascore);
    }
    Ok(())
}

fn on() -> bool {
    RELEASES.get().copied().unwrap_or(false) && ENABLED.load(Ordering::Relaxed)
}

/// A units argument the core can read: `Some(None)` for None, the text of
/// a `str`; None for any other value, which dascore reads.
pub fn given<'a>(value: &'a Bound<'_, PyAny>) -> Option<Option<&'a str>> {
    if value.is_none() {
        return Some(None);
    }
    if !value.is_exact_instance_of::<pyo3::types::PyString>() {
        return None;
    }
    value
        .cast::<pyo3::types::PyString>()
        .ok()?
        .to_str()
        .ok()
        .map(Some)
}

/// dascore's spelling of a unit string; None where the core leaves it.
pub fn spelled(text: Option<&str>) -> Option<Option<Arc<str>>> {
    let Some(text) = text else {
        return Some(None);
    };
    let found = on().then(|| core::spelled(text))??;
    Some(found.map(Arc::from))
}

/// dascore's `units_match`; None where the core leaves it.
pub fn matched(a: Option<&str>, b: Option<&str>) -> Option<bool> {
    on().then(|| core::matched(a, b))?
}

/// dascore's `conversion_factors(given, to)` as Python numbers, `Some(None)`
/// where there is nothing to convert; None where the core leaves it.
pub fn factors<'py>(
    py: Python<'py>,
    given: Option<&str>,
    to: Option<&str>,
) -> PyResult<Option<Option<[Bound<'py, PyAny>; 3]>>> {
    let Some(found) = on().then(|| core::factors(given, to)).flatten() else {
        return Ok(None);
    };
    let Some([a, b, c]) = found else {
        return Ok(Some(None));
    };
    Ok(Some(Some([number(py, a)?, number(py, b)?, number(py, c)?])))
}

/// dascore's simplest units of a unit string; None where the core leaves it.
pub fn simplest(text: Option<&str>) -> Option<Option<String>> {
    on().then(|| core::simplest(text))?
}

/// A core number as the Python int or float pint gives.
fn number(py: Python<'_>, value: Num) -> PyResult<Bound<'_, PyAny>> {
    match value {
        Num::Int(v) => obj(py, v),
        Num::Float(v) => obj(py, v),
    }
}

/// For the tests: `(answered, answer)`, the core's own answer whatever the
/// releases. `op` is `spelled`, `matched`, `factors` or `simplest`, of `a`
/// (and `b`); `on` answers whether calls reach the core, `enable` or
/// `disable` sends them there or to dascore, and `table` answers the pint
/// and dascore releases the table is of.
#[pyfunction]
#[pyo3(signature = (op, a=None, b=None))]
pub fn units_core<'py>(
    py: Python<'py>,
    op: &str,
    a: Option<&str>,
    b: Option<&str>,
) -> PyResult<Bound<'py, PyTuple>> {
    let text = |s: Option<String>| s.map_or_else(|| Ok(none(py)), |s| obj(py, s));
    let answer = match op {
        "on" => Some(obj(py, on())?),
        "table" => Some(PyTuple::new(py, [core::PINT, core::DASCORE])?.into_any()),
        "enable" | "disable" => {
            ENABLED.store(op == "enable", Ordering::Relaxed);
            Some(obj(py, on())?)
        }
        "spelled" => a.and_then(core::spelled).map(text).transpose()?,
        "matched" => core::matched(a, b).map(|m| obj(py, m)).transpose()?,
        "factors" => match core::factors(a, b) {
            None => None,
            Some(None) => Some(none(py)),
            Some(Some(f)) => {
                let f = f.map(|n| number(py, n));
                let [x, y, z] = f;
                Some(PyTuple::new(py, [x?, y?, z?])?.into_any())
            }
        },
        "simplest" => core::simplest(a).map(text).transpose()?,
        _ => return Err(PyValueError::new_err(format!("no units op {op:?}"))),
    };
    let answered = obj(py, answer.is_some())?;
    PyTuple::new(py, [answered, answer.unwrap_or_else(|| none(py))])
}
