//! The units dascore holds for a coordinate.
//!
//! dascore keeps the quantity a units argument reads as, and spells it only
//! for `unit_str`; the engine keeps the spelling. Not every spelling reads
//! back as the same quantity: `nmile` (nanomile) is spelled `nmi` (nautical
//! mile), and `mm*km` reads back in the other order. So the quantity is
//! held here, keyed by the spelling's allocation, which every coordinate
//! made from it shares. Each entry keeps a weak reference to the spelling,
//! so the allocation is not reused while the entry stands, and entries
//! whose coordinates are gone are dropped as the table grows.

use std::sync::{Arc, Mutex, PoisonError, Weak};

use dasrust_core::units::{self as core, num::Num};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use pyo3::types::PyTuple;
use rustc_hash::FxHashMap;

use crate::py::{none, obj};

struct Table {
    entries: FxHashMap<usize, (Weak<str>, Py<PyAny>)>,
    /// The size at which the entries of dropped coordinates are pruned.
    limit: usize,
}

static HELD: Mutex<Table> = Mutex::new(Table {
    entries: FxHashMap::with_hasher(rustc_hash::FxBuildHasher),
    limit: 64,
});

fn key(units: &Arc<str>) -> usize {
    Arc::as_ptr(units).cast::<u8>() as usize
}

/// Hold the quantity a spelling's units argument read as.
pub fn hold(py: Python<'_>, units: &Arc<str>, quantity: Py<PyAny>) {
    let mut table = HELD
        .lock_py_attached(py)
        .unwrap_or_else(PoisonError::into_inner);
    if table.entries.len() >= table.limit {
        table.entries.retain(|_, (weak, _)| weak.strong_count() > 0);
        table.limit = (2 * table.entries.len()).max(64);
    }
    table
        .entries
        .insert(key(units), (Arc::downgrade(units), quantity));
}

/// The quantities dascore keeps for unit strings that pint has hashed, by
/// address. pint converts a quantity to base units to hash it, which is
/// slow, and the files of a directory name the same few units.
static HASHED: Mutex<FxHashMap<usize, Py<PyAny>>> =
    Mutex::new(FxHashMap::with_hasher(rustc_hash::FxBuildHasher));

/// Whether pint has hashed this very quantity, read of a string.
pub fn known(py: Python<'_>, quantity: &Bound<'_, PyAny>) -> bool {
    let hashed = HASHED
        .lock_py_attached(py)
        .unwrap_or_else(PoisonError::into_inner);
    hashed.contains_key(&(quantity.as_ptr() as usize))
}

/// Keep a quantity read of a string as one that pint has hashed.
pub fn know(py: Python<'_>, quantity: &Bound<'_, PyAny>) {
    let mut hashed = HASHED
        .lock_py_attached(py)
        .unwrap_or_else(PoisonError::into_inner);
    let kept = || quantity.clone().unbind();
    hashed
        .entry(quantity.as_ptr() as usize)
        .or_insert_with(kept);
}

/// The quantity held for a coordinate's unit string.
pub fn held<'py>(py: Python<'py>, units: &Arc<str>) -> Option<Bound<'py, PyAny>> {
    let table = HELD
        .lock_py_attached(py)
        .unwrap_or_else(PoisonError::into_inner);
    (table.entries.get(&key(units))).map(|(_, quantity)| quantity.bind(py).clone())
}

/// The quantity dascore holds for a coordinate's unit string, None for no
/// units: the one held, else dascore's reading of the string.
pub fn quantity<'py>(py: Python<'py>, units: Option<&Arc<str>>) -> PyResult<Bound<'py, PyAny>> {
    let Some(units) = units else {
        return Ok(none(py));
    };
    match held(py, units) {
        Some(quantity) => Ok(quantity),
        None => python!(py, "dascore.units", "get_quantity")?.call1((&**units,)),
    }
}

/// For the tests: `(answered, answer)`, what the units core of the Rust API
/// says for `op`, one of `spelled`, `matched`, `factors` and `simplest`, of
/// `a` (and `b`), which is to be what dascore says.
#[pyfunction]
#[pyo3(signature = (op, a=None, b=None))]
pub fn units_core<'py>(
    py: Python<'py>,
    op: &str,
    a: Option<&str>,
    b: Option<&str>,
) -> PyResult<Bound<'py, PyTuple>> {
    let text = |s: Option<String>| s.map_or_else(|| Ok(none(py)), |s| obj(py, s));
    let number = |value: Num| match value {
        Num::Int(v) => obj(py, v),
        Num::Float(v) => obj(py, v),
    };
    let answer = match op {
        "spelled" => a.and_then(core::spelled).map(text),
        "matched" => core::matched(a, b).map(|same| obj(py, same)),
        "factors" => core::factors(a, b).map(|found| match found {
            None => Ok(none(py)),
            Some([mult1, add, mult2]) => {
                let found = [number(mult1)?, number(add)?, number(mult2)?];
                Ok(PyTuple::new(py, found)?.into_any())
            }
        }),
        "simplest" => core::simplest(a).map(text),
        _ => return Err(PyValueError::new_err(format!("no units op {op:?}"))),
    };
    let answer = answer.transpose()?;
    let answered = obj(py, answer.is_some())?;
    PyTuple::new(py, [answered, answer.unwrap_or_else(|| none(py))])
}
