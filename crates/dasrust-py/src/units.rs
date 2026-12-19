//! Unit strings answered in Rust: the units core reads them as dascore
//! does through pint (`docs/design/units.md`) where the installed pint and
//! dascore are the releases its table was made from, as found once at
//! import, and dascore's registry is still the one the table holds
//! (`follow`). Under any other release or registry, and for every value
//! the core leaves alone, dascore's own helpers answer.

mod follow;
mod held;

pub use held::{Held, Reading, hold, reading};

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use dasrust_core::io::readers;
use dasrust_core::units::registry::Reads;
use dasrust_core::units::{self as core, num::Num};
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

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

/// The core's answer where it gives one and the registry dascore holds
/// is the table's as far as the answer read it.
fn answer<T>(py: Python<'_>, ask: impl FnOnce(&mut Reads) -> Option<T>) -> Option<T> {
    if !on() {
        return None;
    }
    let mut reads = Reads::default();
    let found = ask(&mut reads)?;
    follow::follows(py, &reads).then_some(found)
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

/// dascore's spelling of a unit string, whether it reads back as the
/// units the string reads as, and whether pint hashes their quantity
/// (`core::Spelling`); None where the core leaves it.
pub fn spelled(py: Python<'_>, text: &str) -> Option<Option<(Arc<str>, bool, bool)>> {
    let found = answer(py, |reads| core::spelling(text, reads))?;
    Some(found.map(|s| (Arc::from(s.shown), s.back, s.hashes)))
}

/// Whether calls reach the core: the releases are the table's, and the
/// registry dascore holds is as dascore built it.
pub fn live(py: Python<'_>) -> bool {
    answer(py, |_| Some(())).is_some()
}

/// The quantity dascore holds for a coordinate's unit string: dascore's
/// reading of it, but where the core found dascore's registry the table's
/// and it now reads the string otherwise, the table's. A coordinate made
/// since reads its units through dascore (`edge::units`), which hold the
/// quantity, so a unit string unheld was read as the table reads it, and
/// pint keeps a quantity's units by name, as this one is made.
pub fn quantity<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyAny>> {
    if RELEASES.get() == Some(&true)
        && follow::found()
        && !agrees(py, text)
        && let Some(Some((magnitude, units))) = core::quantity(text, &mut Reads::default())
    {
        let ureg = python!(py, "dascore.units", "get_registry")?.call0()?;
        let named = PyDict::new(py);
        for (name, exponent) in units {
            named.set_item(&*name, number(py, exponent)?)?;
        }
        let units = ureg.call_method1(intern!(py, "UnitsContainer"), (named,))?;
        return ureg.call_method1(intern!(py, "Quantity"), (number(py, magnitude)?, units));
    }
    python!(py, "dascore.units", "get_quantity")?.call1((text,))
}

/// Whether dascore's registry reads a unit string as the table does, as
/// far as calls reach the core.
pub fn agrees(py: Python<'_>, text: &str) -> bool {
    answer(py, |reads| core::quantity(text, reads)).is_some()
}

/// Whether pint hashes the quantity of a unit string without a float
/// overflowing, as the core finds it following dascore's registry
/// (`core::Spelling`); false where the core leaves the string.
pub fn hashes(py: Python<'_>, text: &str) -> bool {
    answer(py, |reads| core::spelling(text, reads)).is_some_and(|s| s.is_some_and(|s| s.hashes))
}

/// dascore's `units_match`; None where the core leaves it.
pub fn matched(py: Python<'_>, a: Option<&str>, b: Option<&str>) -> Option<bool> {
    answer(py, |reads| core::matched(a, b, reads))
}

/// dascore's `conversion_factors(given, to)` as Python numbers, `Some(None)`
/// where there is nothing to convert; None where the core leaves it.
pub fn factors<'py>(
    py: Python<'py>,
    given: Option<&str>,
    to: Option<&str>,
) -> PyResult<Option<Option<[Bound<'py, PyAny>; 3]>>> {
    let Some(found) = answer(py, |reads| core::factors(given, to, reads)) else {
        return Ok(None);
    };
    let Some([a, b, c]) = found else {
        return Ok(Some(None));
    };
    Ok(Some(Some([number(py, a)?, number(py, b)?, number(py, c)?])))
}

/// dascore's simplest units of a unit string; None where the core leaves it.
pub fn simplest(py: Python<'_>, text: Option<&str>) -> Option<Option<String>> {
    answer(py, |reads| core::simplest(text, reads))
}

/// A core number as the Python int or float pint gives.
fn number(py: Python<'_>, value: Num) -> PyResult<Bound<'_, PyAny>> {
    match value {
        Num::Int(v) => obj(py, v),
        Num::Float(v) => obj(py, v),
    }
}

/// For the tests: `(answered, answer)`, the core's own answer whatever the
/// releases and the registry, or with `gated` the answer a call gets.
/// `op` is `spelled`, `matched`, `factors` or `simplest`, of `a` (and
/// `b`); `on` answers whether calls reach the core (the releases are the
/// table's, and the registry as dascore built it), `enable` or `disable`
/// sends them there or to dascore, and `table` answers the pint and
/// dascore releases the table is of.
#[pyfunction]
#[pyo3(signature = (op, a=None, b=None, *, gated=false))]
pub fn units_core<'py>(
    py: Python<'py>,
    op: &str,
    a: Option<&str>,
    b: Option<&str>,
    gated: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    let text = |s: Option<String>| s.map_or_else(|| Ok(none(py)), |s| obj(py, s));
    let ask = |reads: &mut Reads| -> Option<PyResult<Bound<'py, PyAny>>> {
        Some(match op {
            "spelled" => text(core::spelled(a?, reads)?),
            "matched" => obj(py, core::matched(a, b, reads)?),
            "factors" => match core::factors(a, b, reads)? {
                None => Ok(none(py)),
                Some(f) => {
                    let each = f.map(|n| number(py, n));
                    each.into_iter()
                        .collect::<PyResult<Vec<_>>>()
                        .and_then(|f| PyTuple::new(py, f))
                        .map(Bound::into_any)
                }
            },
            _ => text(core::simplest(a, reads)?),
        })
    };
    let answer = match op {
        "on" => Some(obj(py, live(py))?),
        "table" => Some(PyTuple::new(py, [core::PINT, core::DASCORE])?.into_any()),
        "enable" | "disable" => {
            ENABLED.store(op == "enable", Ordering::Relaxed);
            Some(obj(py, on())?)
        }
        "spelled" | "matched" | "factors" | "simplest" if gated => answer(py, ask).transpose()?,
        "spelled" | "matched" | "factors" | "simplest" => ask(&mut Reads::default()).transpose()?,
        _ => return Err(PyValueError::new_err(format!("no units op {op:?}"))),
    };
    let answered = obj(py, answer.is_some())?;
    PyTuple::new(py, [answered, answer.unwrap_or_else(|| none(py))])
}
