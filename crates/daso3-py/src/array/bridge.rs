//! The kernels the daso3 backend runs, registered under its name through
//! dascore's `register_kernel`: for each of dascore's operations that
//! computes, a bridge that runs the kernel dascore runs on numpy data, on
//! a view of the data, and wraps what it makes. Nothing is converted, so
//! no `NumpyFallbackWarning` is raised; the kernel's own warnings are.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyType};

use super::{unwrapped, wrapped};

/// dascore's numpy kernel of an operation, run on views of daso3 arrays.
#[pyclass(frozen, module = "daso3")]
pub struct Bridge {
    owner: Py<PyType>,
}

impl Bridge {
    pub fn of(owner: &Bound<'_, PyType>) -> Bridge {
        Bridge {
            owner: owner.clone().unbind(),
        }
    }

    /// dascore's numpy kernel of the processor's class, on a view.
    pub fn run<'py>(
        &self,
        processor: &Bound<'py, PyAny>,
        data: &Bound<'py, PyAny>,
        plan: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = processor.py();
        let kernel = processor
            .get_type()
            .call_method1(pyo3::intern!(py, "kernel_for"), ("numpy",))?;
        let view = unwrapped(data)?;
        let out = kernel.call((processor, &view), plan)?;
        // handed back unchanged still says "nothing to do"
        match out.is(&view) {
            true => Ok(data.clone()),
            false => wrapped(out),
        }
    }
}

#[pymethods]
impl Bridge {
    #[pyo3(signature = (processor, data, **plan))]
    fn __call__<'py>(
        &self,
        processor: &Bound<'py, PyAny>,
        data: &Bound<'py, PyAny>,
        plan: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.run(processor, data, plan)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!("<daso3 bridge of {}>", self.owner.bind(py).name()?))
    }
}

/// Register the daso3 backend's kernel for every operation of dascore's
/// that computes: a bridge to its numpy kernel. Operations defined later,
/// or outside dascore, run as dascore's `numpy_fallback` setting says.
#[pyfunction]
pub fn register_kernels(py: Python<'_>) -> PyResult<()> {
    let base = python!(py, "dascore.core.processor", "PatchProcessor")?;
    let register = python!(py, "dascore.core.processor", "register_kernel")?;
    let computes = python!(py, "dascore.core.processor", "_computes")?;
    let dascores = python!(py, "dascore.core.processor", "_is_dascores")?;
    let every = python!(py, "dascore.core.processor", "_subclasses")?;
    for cls in every.call1((base,))?.try_iter()? {
        let cls = cls?.cast_into::<PyType>()?;
        let ours = dascores.call1((&cls,))?.is_truthy()?;
        if !ours || !computes.call1((&cls,))?.is_truthy()? {
            continue;
        }
        register
            .call1((&cls, "daso3"))?
            .call1((Bridge::of(&cls),))?;
    }
    Ok(())
}
