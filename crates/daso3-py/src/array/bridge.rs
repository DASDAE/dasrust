//! The kernels the daso3 backend runs, registered under its name through
//! dascore's `register_kernel`: for each of dascore's operations that
//! computes, a bridge that runs the kernel dascore runs on numpy data, on
//! a view of the data, and wraps what it makes. Nothing is converted, so
//! no `NumpyFallbackWarning` is raised; the kernel's own warnings are. The
//! operations the engine computes get its kernel instead (`kernels`). The
//! views daso3's patch takes of unread data (selections, transposes,
//! squeezes, new axes) compose on the recipe here too, reading nothing.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple, PyType};

use super::kernels::{Kernel, op_for};
use super::pending::Pending;
use super::{Array, unwrapped, wrapped};
use crate::lazy::LazyArray;
use daso3_core::lazy::recipe::Recipe;

/// The operations whose kernel takes a view of the data, which composes on
/// an unread recipe: those daso3's patch runs on lazy data unread, and
/// dropping private coordinates, which a concatenation does to each member.
const VIEWS: [(&str, &str); 7] = [
    ("dascore.proc.coords", "_Query"),
    ("dascore.proc.coords", "Isel"),
    ("dascore.proc.coords", "Sel"),
    ("dascore.proc.coords", "Transpose"),
    ("dascore.proc.coords", "Squeeze"),
    ("dascore.proc.coords", "AppendDims"),
    ("dascore.proc.coords", "DropPrivateCoords"),
];

/// dascore's numpy kernel of an operation, run on views of daso3 arrays.
#[pyclass(frozen, module = "daso3")]
pub struct Bridge {
    owner: Py<PyType>,
    /// Whether the kernel takes a view, composed on an unread recipe.
    views: bool,
}

impl Bridge {
    pub fn of(owner: &Bound<'_, PyType>) -> Bridge {
        let named = |m: &str, n: &str| {
            owner.module().is_ok_and(|x| x == m) && owner.qualname().is_ok_and(|x| x == n)
        };
        Bridge {
            owner: owner.clone().unbind(),
            views: VIEWS.iter().any(|(m, n)| named(m, n)),
        }
    }

    /// The recipe of unread values, for a kernel that takes a view.
    fn unread(&self, data: &Bound<'_, PyAny>) -> Option<Recipe> {
        let array = data.cast::<Array>().ok().filter(|_| self.views)?;
        let pending = array.get().pending(data.py())?;
        pending.unread().map(|recipe| recipe.slice(&[]))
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
        // a view of unread values is taken of a lazy array of their recipe,
        // which composes it, reading nothing
        let chained = data
            .cast::<Array>()
            .is_ok_and(|a| a.get().pending(py).is_some());
        let unread = self.unread(data);
        let view = match unread {
            Some(recipe) => LazyArray::lazy(py, recipe)?.into_bound(py),
            None => {
                daso3_core::kernels::count::BRIDGED.add(1);
                unwrapped(data)?
            }
        };
        let out = kernel.call((processor, &view), plan)?;
        // handed back unchanged still says "nothing to do"
        if out.is(&view) {
            return Ok(data.clone());
        }
        if let Ok(lazy) = out.cast::<LazyArray>()
            && !lazy.get().is_filled(py)
        {
            let recipe = lazy.get().recipe().slice(&[]);
            return Ok(Bound::new(py, Pending::of_recipe(py, recipe)?)?.into_any());
        }
        let out = wrapped(out)?;
        if !chained {
            return Ok(out);
        }
        // made from pending values, what it made is pending too, so the
        // engine steps after it chain again; values handed back with what
        // dascore reconciles them by (dropna's kept labels) too
        let pending = |made: &Bound<'py, Array>| -> PyResult<Bound<'py, PyAny>> {
            Ok(Bound::new(py, Pending::held(made)?)?.into_any())
        };
        if let Ok(made) = out.cast::<Array>() {
            return pending(made);
        }
        if let Ok(parts) = out.cast::<PyTuple>()
            && let Ok(first) = parts.get_item(0)
            && let Ok(made) = first.cast::<Array>()
        {
            let mut items: Vec<Bound<'py, PyAny>> = parts.iter().collect();
            items[0] = pending(made)?;
            return Ok(PyTuple::new(py, items)?.into_any());
        }
        Ok(out)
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

/// What the daso3 backend's kernels have done: `computed` steps the engine
/// ran, `bridged` operations dascore's numpy kernels ran.
#[pyfunction]
pub fn kernel_counts(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let out = PyDict::new(py);
    for (name, n) in daso3_core::kernels::count::counts() {
        out.set_item(name, n)?;
    }
    Ok(out)
}

/// Register the daso3 backend's kernel for every operation of dascore's
/// that computes: the engine's where it has one, else a bridge to its
/// numpy kernel. Operations defined later, or outside dascore, run as
/// dascore's `numpy_fallback` setting says.
#[pyfunction]
pub fn register_kernels(py: Python<'_>) -> PyResult<()> {
    let base = python!(py, "dascore.core.processor", "PatchProcessor")?;
    let register = python!(py, "dascore.core.processor", "register_kernel")?;
    let computes = python!(py, "dascore.core.processor", "_computes")?;
    let dascores = python!(py, "dascore.core.processor", "_is_dascores")?;
    let every = python!(py, "dascore.core.processor", "_subclasses")?;
    for cls in every.call1((base,))?.try_iter()? {
        let cls = cls?.cast_into::<PyType>()?;
        if !dascores.call1((&cls,))?.is_truthy()? {
            continue;
        }
        // an engine kernel may answer for a class that inherits its kernel
        let engine = op_for(&cls);
        if engine.is_none() && !computes.call1((&cls,))?.is_truthy()? {
            continue;
        }
        let kernel = match engine {
            Some(op) => Bound::new(py, Kernel::new(py, op, &cls)?)?.into_any(),
            None => Bound::new(py, Bridge::of(&cls))?.into_any(),
        };
        register.call1((&cls, "daso3"))?.call1((kernel,))?;
    }
    Ok(())
}
