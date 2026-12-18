//! The native-reader switch: a dasrust setting, held in a context variable
//! so a block of code (a parity test, or a workaround) can read through
//! dascore's readers alone.

use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyDict;

static VAR: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

fn var(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    VAR.get_or_try_init(py, || {
        let kwargs = PyDict::new(py);
        kwargs.set_item("default", true)?;
        python!(py, "contextvars", "ContextVar")?
            .call(("dasrust_native_readers",), Some(&kwargs))
            .map(Bound::unbind)
    })
    .map(|v| v.bind(py))
}

/// Whether native readers are on here.
pub fn enabled(py: Python<'_>) -> PyResult<bool> {
    var(py)?.call_method0("get")?.is_truthy()
}

/// Native readers on or off for a block of code: `with
/// dasrust.native_readers(False): ...` reads every format through dascore.
#[pyclass(frozen, module = "dasrust._engine", name = "native_readers")]
pub struct NativeReaders {
    on: bool,
}

#[pymethods]
impl NativeReaders {
    #[new]
    #[pyo3(signature = (enabled = true))]
    fn new(enabled: bool) -> NativeReaders {
        NativeReaders { on: enabled }
    }

    fn __enter__(slf: Bound<'_, Self>) -> PyResult<Bound<'_, Self>> {
        let token = var(slf.py())?.call_method1("set", (slf.get().on,))?;
        crate::py::open_block(slf.as_any(), token)?;
        Ok(slf)
    }

    fn __exit__(
        slf: &Bound<'_, Self>,
        _kind: &Bound<'_, PyAny>,
        _value: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        // the token of this context's latest block, which only it can reset
        if let Some(token) = crate::py::close_block(slf.as_any())? {
            var(slf.py())?.call_method1("reset", (token,))?;
        }
        Ok(false)
    }
}
