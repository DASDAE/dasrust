//! Whether a dascore reader is the engine's to stand in for: its class one
//! of dascore's built-ins, and the installed dascore the pinned commit,
//! checked once at import. Methods replaced on a built-in are not followed,
//! nor the default snap a replaced metadata method states;
//! `daso3.native_readers(False)` reads every format through dascore.

use std::sync::{Mutex, OnceLock};

use daso3_core::io::detect::steps::Step;
use daso3_core::io::readers::{self, DefaultSnap, Role};
use daso3_core::pool::locked;
use pyo3::prelude::*;
use pyo3::types::{PyTuple, PyType};

/// Whether the installed dascore is the pin, as found at import.
static PINNED: OnceLock<bool> = OnceLock::new();
/// A reader class met so far: its role, and a native built-in's default
/// snap.
struct Met {
    class: Py<PyType>,
    role: Option<Role>,
    snap: Option<DefaultSnap>,
}

static ROLES: Mutex<Vec<Met>> = Mutex::new(Vec::new());

/// Check that the installed dascore is the pinned commit; where it is not,
/// every format reads through dascore, with a warning saying so.
pub fn check_pin(py: Python<'_>) -> PyResult<()> {
    let version: String = py.import("dascore")?.getattr("__version__")?.extract()?;
    let pinned = *PINNED.get_or_init(|| readers::is_pin(&version));
    if pinned {
        return Ok(());
    }
    let msg = format!(
        "daso3 reads every format through dascore's readers: dascore {version} is \
         not the commit daso3 was written against ({}).",
        readers::pin()
    );
    let category = py.get_type::<pyo3::exceptions::PyUserWarning>();
    PyErr::warn(py, &category, &std::ffi::CString::new(msg)?, 1)
}

/// The engine's step for one reader of detection's order.
pub fn step(io: &Bound<'_, PyAny>) -> PyResult<Step> {
    Ok(match role(&io.get_type())? {
        Some(Role::Detect(detector)) => Step::Native {
            name: io.getattr("name")?.extract()?,
            version: io.getattr("version")?.extract()?,
            detector,
        },
        Some(Role::RuledOut) => Step::RuledOut,
        None => Step::Python,
    })
}

/// A reader class's role: a built-in's, the class dascore's module defines
/// at its name when first met; None for any other class, and for every
/// class off the pin.
fn role(cls: &Bound<'_, PyType>) -> PyResult<Option<Role>> {
    if !PINNED.get().copied().unwrap_or(false) {
        return Ok(None);
    }
    if let Some(met) = locked(&ROLES).iter().find(|m| m.class.is(cls)) {
        return Ok(met.role);
    }
    let module: String = cls.getattr("__module__")?.extract()?;
    let name: String = cls.getattr("__qualname__")?.extract()?;
    let qualified = format!("{module}.{name}");
    let found = match readers::builtin(&qualified) {
        Some(role) => {
            let defined = python!(cls.py(), "sys", "modules")?
                .get_item(&module)
                .and_then(|m| m.getattr(&name));
            defined.is_ok_and(|d| d.is(cls)).then_some(role)
        }
        None => None,
    };
    locked(&ROLES).push(Met {
        class: cls.clone().unbind(),
        role: found,
        snap: found.and_then(|_| readers::default_snap(&qualified)),
    });
    Ok(found)
}

/// The snap a reader reads with unless told otherwise (`_default_snap`): a
/// native built-in's as its own metadata method states it, whatever
/// replaces the method; any other reader's as dascore finds it.
pub fn default_snap<'py>(io: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let (py, cls) = (io.py(), io.get_type());
    role(&cls)?;
    let native = locked(&ROLES)
        .iter()
        .find(|m| m.class.is(&cls))
        .and_then(|m| m.snap);
    match native {
        Some(snap) => snap_object(py, snap),
        None => python!(py, "dascore.io.core", "_default_snap")?.call1((cls,)),
    }
}

/// A default snap as dascore's metadata methods state one.
pub fn snap_object(py: Python<'_>, snap: DefaultSnap) -> PyResult<Bound<'_, PyAny>> {
    Ok(match snap {
        DefaultSnap::Unset => py.None().into_bound(py),
        DefaultSnap::All => true.into_pyobject(py)?.to_owned().into_any(),
        DefaultSnap::Names(names) => PyTuple::new(py, names)?.into_any(),
    })
}

/// `_resolve_snap(io, snap, snap_dims)`, a native built-in's default its
/// own.
pub fn resolve_snap<'py>(
    io: &Bound<'py, PyAny>,
    snap: &Bound<'py, PyAny>,
    snap_dims: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    if snap.is_none() && snap_dims.is_none_or(|x| x.is_none()) {
        return default_snap(io);
    }
    let resolve = python!(io.py(), "dascore.io.core", "_resolve_snap")?;
    match snap_dims {
        Some(dims) => resolve.call1((io, snap, dims)),
        None => resolve.call1((io, snap)),
    }
}
