//! The array namespace of dasrust arrays: numpy's functions, called on views
//! of the arrays they are given, the arrays they make wrapped as dasrust's.
//! dascore names a backend by its namespace's package, so this is `dasrust`.

use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyModule, PyTuple};

use super::{unwrapped, wrapped};

/// numpy's namespace, or one of its submodules (`fft`, `linalg`), seen as
/// dasrust's: one object per module, so two arrays' namespaces are one.
#[pyclass(frozen, module = "dasrust")]
pub struct Namespace {
    module: Py<PyModule>,
    name: String,
    /// The callables already handed out, by name.
    found: Py<PyDict>,
}

static TOP: PyOnceLock<Py<Namespace>> = PyOnceLock::new();
static FFT: PyOnceLock<Py<Namespace>> = PyOnceLock::new();
static LINALG: PyOnceLock<Py<Namespace>> = PyOnceLock::new();

impl Namespace {
    fn of<'py>(
        py: Python<'py>,
        cell: &'static PyOnceLock<Py<Namespace>>,
        module: &str,
        name: &str,
    ) -> PyResult<Bound<'py, Namespace>> {
        cell.get_or_try_init(py, || {
            Py::new(
                py,
                Namespace {
                    module: py.import(module)?.unbind(),
                    name: name.to_string(),
                    found: PyDict::new(py).unbind(),
                },
            )
        })
        .map(|x| x.bind(py).clone())
    }

    /// The namespace of every dasrust array.
    pub fn top(py: Python<'_>) -> PyResult<Bound<'_, Namespace>> {
        Namespace::of(py, &TOP, "numpy", "dasrust")
    }
}

#[pymethods]
impl Namespace {
    #[getter(__name__)]
    fn name(&self) -> &str {
        &self.name
    }

    /// numpy's name: a function forwarding to it, a submodule as dasrust's,
    /// anything else (dtypes, constants) as numpy holds it.
    fn __getattr__<'py>(slf: &Bound<'py, Self>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let me = slf.get();
        let found = me.found.bind(py);
        if let Some(held) = found.get_item(name)? {
            return Ok(held);
        }
        let out = match (me.name.as_str(), name) {
            ("dasrust", "fft") => Namespace::of(py, &FFT, "numpy.fft", "dasrust.fft")?.into_any(),
            ("dasrust", "linalg") => {
                Namespace::of(py, &LINALG, "numpy.linalg", "dasrust.linalg")?.into_any()
            }
            _ => {
                let value = me.module.bind(py).getattr(name)?;
                let plain = value.is_instance_of::<pyo3::types::PyType>() || !value.is_callable();
                match plain {
                    true => value,
                    false => Bound::new(py, Forward::of(value))?.into_any(),
                }
            }
        };
        found.set_item(name, &out)?;
        Ok(out)
    }

    fn __repr__(&self) -> String {
        format!("<namespace '{}' (numpy's, over dasrust arrays)>", self.name)
    }
}

/// A numpy callable, given views of the dasrust arrays it is passed, its
/// arrays wrapped as dasrust's.
#[pyclass(frozen, module = "dasrust")]
pub struct Forward {
    func: Py<PyAny>,
}

impl Forward {
    pub fn of(func: Bound<'_, PyAny>) -> Forward {
        Forward {
            func: func.unbind(),
        }
    }
}

#[pymethods]
impl Forward {
    #[pyo3(signature = (*args, **kwargs))]
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let args = args
            .iter()
            .map(|x| unwrapped(&x))
            .collect::<PyResult<Vec<_>>>()?;
        let given = match kwargs {
            None => None,
            Some(kwargs) => {
                let out = PyDict::new(py);
                for (key, value) in kwargs.iter() {
                    out.set_item(key, unwrapped(&value)?)?;
                }
                Some(out)
            }
        };
        wrapped(
            self.func
                .bind(py)
                .call(PyTuple::new(py, args)?, given.as_ref())?,
        )
    }

    #[getter(__name__)]
    fn name<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.func.bind(py).getattr("__name__")
    }

    #[getter(__doc__)]
    fn doc<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.func.bind(py).getattr("__doc__")
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "<dasrust forward of {}>",
            self.func.bind(py).repr()?
        ))
    }
}
