//! Whether a dascore reader is the engine's to stand in for: its class one
//! of dascore's built-ins, and the installed dascore the pinned release,
//! checked once at import. Methods replaced on a built-in are not followed;
//! `dasrust.native_readers(False)` reads every format through dascore.

use std::sync::{Mutex, OnceLock};

use dasrust_core::io::detect::steps::Step;
use dasrust_core::io::readers::{self, Role};
use dasrust_core::pool::locked;
use pyo3::prelude::*;
use pyo3::types::PyType;

/// The dascore release the engine was written against, as the package's
/// `[project].dependencies` pins it (read at build time, `build.rs`).
pub const PIN: &str = env!("DASRUST_DASCORE_PIN");

/// Whether the installed dascore is the pin, as found at import.
static PINNED: OnceLock<bool> = OnceLock::new();
/// A reader class met so far, and its role.
struct Met {
    class: Py<PyType>,
    role: Option<Role>,
}

static ROLES: Mutex<Vec<Met>> = Mutex::new(Vec::new());

/// Whether a dascore version is the pinned release, compared as PEP 440
/// versions: an equal release however spelled, or a build of it with a
/// local part (`1.0.0b1+local`), as the requirement's `==` matches; a
/// `.dev`, `.post` or any other release, or no version, is not.
fn is_pin(py: Python<'_>, version: &str) -> PyResult<bool> {
    let parse = python!(py, "packaging.version", "Version")?;
    let installed = match parse.call1((version,)) {
        Ok(installed) => installed,
        Err(e) if e.is_instance_of::<pyo3::exceptions::PyValueError>(py) => return Ok(false),
        Err(e) => return Err(e),
    };
    parse
        .call1((installed.getattr("public")?,))?
        .eq(parse.call1((PIN,))?)
}

/// Check that the installed dascore is the pinned release; where it is not,
/// every format reads through dascore, with a warning saying so.
pub fn check_pin(py: Python<'_>) -> PyResult<()> {
    let version: String = py.import("dascore")?.getattr("__version__")?.extract()?;
    let pinned = match PINNED.get() {
        Some(pinned) => *pinned,
        None => {
            let found = is_pin(py, &version)?;
            *PINNED.get_or_init(|| found)
        }
    };
    if pinned {
        return Ok(());
    }
    let msg = format!(
        "dasrust reads every format through dascore's readers: dascore {version} is \
         not the release dasrust was written against ({}).",
        PIN
    );
    let category = py.get_type::<pyo3::exceptions::PyUserWarning>();
    PyErr::warn(py, &category, &std::ffi::CString::new(msg)?, 1)
}

/// Whether the installed dascore is the pin, as found at import.
pub fn pinned() -> bool {
    PINNED.get().copied().unwrap_or(false)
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
    if !pinned() {
        return Ok(None);
    }
    if let Some(met) = locked(&ROLES).iter().find(|m| m.class.is(cls)) {
        return Ok(met.role);
    }
    let module: String = cls.getattr("__module__")?.extract()?;
    let name: String = cls.getattr("__qualname__")?.extract()?;
    let format: String = cls.getattr("name")?.extract()?;
    let version: String = cls.getattr("version")?.extract()?;
    let found =
        match readers::builtin(&format, &version).filter(|_| module.starts_with("dascore.io.")) {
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
    });
    Ok(found)
}

/// The snap a reader reads with unless told otherwise, as dascore's
/// `_default_snap` finds it from the metadata method the class holds.
pub fn default_snap<'py>(io: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    python!(io.py(), "dasrust._borrowed", "_default_snap")?.call1((io.get_type(),))
}
