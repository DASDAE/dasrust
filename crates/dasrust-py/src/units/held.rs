//! The units dascore holds for a coordinate, where its unit string reads
//! back as other units.
//!
//! dascore keeps the quantity a units argument reads as, and spells it
//! only for `unit_str`; the engine keeps the spelling. Most spellings read
//! back as the same quantity, but some do not: `nmile` (nanomile) is
//! spelled `nmi` (nautical mile), `mm*km` reads back in the other order,
//! and `m/m` reads back with an int magnitude. For those the argument is
//! held here, keyed by the spelling's allocation, which every coordinate
//! made from it shares. Each entry keeps a weak reference to the spelling,
//! so the allocation is not reused while the entry stands, and entries
//! whose coordinates are gone are dropped as the table grows. Units read
//! through dascore are held as its quantity, so they keep what they were
//! made as whatever the registry becomes; a unit string the core read
//! reads as the table reads it (`units::quantity`).

use std::sync::{Arc, Mutex, PoisonError, Weak};

use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use pyo3::types::PyString;
use rustc_hash::FxHashMap;

use crate::py::none;

/// What a units argument read as, where its spelling reads otherwise.
pub enum Held {
    /// A unit string, which the core can read again.
    Text(Arc<str>),
    /// Any other units argument, as dascore's `get_quantity` read it.
    Quantity(Py<PyAny>),
}

struct Table {
    entries: FxHashMap<usize, (Weak<str>, Held)>,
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

/// Hold what a spelling's units argument read as.
pub fn hold(py: Python<'_>, units: &Arc<str>, held: Held) {
    let mut table = HELD
        .lock_py_attached(py)
        .unwrap_or_else(PoisonError::into_inner);
    if table.entries.len() >= table.limit {
        table.entries.retain(|_, (weak, _)| weak.strong_count() > 0);
        table.limit = (2 * table.entries.len()).max(64);
    }
    table
        .entries
        .insert(key(units), (Arc::downgrade(units), held));
}

/// The units dascore holds for a coordinate's unit string.
pub enum Reading<'a> {
    /// The spelling, which reads back as the units it was made from (None
    /// for no units).
    Spelled(Option<&'a str>),
    /// What the spelling was made from, which reads otherwise.
    Held(Held),
}

/// What a coordinate's unit string reads as.
pub fn reading<'a>(py: Python<'_>, units: Option<&'a Arc<str>>) -> Reading<'a> {
    let Some(units) = units else {
        return Reading::Spelled(None);
    };
    let table = HELD
        .lock_py_attached(py)
        .unwrap_or_else(PoisonError::into_inner);
    match table.entries.get(&key(units)) {
        Some((_, Held::Text(text))) => Reading::Held(Held::Text(text.clone())),
        Some((_, Held::Quantity(q))) => Reading::Held(Held::Quantity(q.clone_ref(py))),
        None => Reading::Spelled(Some(units)),
    }
}

impl Reading<'_> {
    /// The unit string the core reads them from; None for a quantity,
    /// which only dascore reads.
    pub fn text(&self) -> Option<Option<&str>> {
        match self {
            Reading::Spelled(text) => Some(*text),
            Reading::Held(Held::Text(text)) => Some(Some(text)),
            Reading::Held(Held::Quantity(_)) => None,
        }
    }

    /// The units argument they were read from, as a coordinate is made
    /// again from them.
    pub fn value<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(match self {
            Reading::Spelled(text) => text.into_pyobject(py)?.into_any(),
            Reading::Held(Held::Text(text)) => PyString::new(py, text).into_any(),
            Reading::Held(Held::Quantity(q)) => q.bind(py).clone(),
        })
    }

    /// The quantity dascore holds for them, as they were made
    /// (`units::quantity`).
    pub fn quantity<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self {
            Reading::Held(Held::Quantity(q)) => Ok(q.bind(py).clone()),
            Reading::Held(Held::Text(text)) => super::quantity(py, text),
            Reading::Spelled(Some(text)) => super::quantity(py, text),
            Reading::Spelled(None) => {
                python!(py, "dascore.units", "get_quantity")?.call1((none(py),))
            }
        }
    }

    /// The units argument a coordinate made again from them is given: the
    /// unit string, but their quantity where dascore's registry has
    /// changed since and could read the string otherwise.
    pub fn given<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self.text() {
            Some(Some(text)) if !super::agrees(py, text) => self.quantity(py),
            _ => self.value(py),
        }
    }
}
