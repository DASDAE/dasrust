//! dascore's examples, their patches converted to dasrust's.

use pyo3::exceptions::PyAttributeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple, PyType};

use crate::patch::from_dascore;
use crate::py::Maybe;

/// A dascore patch or memory spool as dasrust's, in a tuple too; anything
/// else as it is.
fn converted<'py>(value: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    if let Ok(items) = value.cast::<PyTuple>() {
        let items = items.iter().map(converted).collect::<PyResult<Vec<_>>>()?;
        return Ok(PyTuple::new(py, items)?.into_any());
    }
    if value.is_instance(python!(py, "dascore", "Patch")?)? {
        return from_dascore(&value);
    }
    if value.is_instance(python!(py, "dascore", "Spool")?)? {
        return crate::io::read::converted(py, &value);
    }
    Ok(value)
}

/// One of dascore's example functions, giving dasrust patches.
#[pyclass(frozen, dict, module = "dasrust.examples")]
pub struct Example {
    function: Py<PyAny>,
}

#[pymethods]
impl Example {
    #[pyo3(signature = (*args, **kwargs))]
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let function = self.function.bind(py);
        let examples = py.import("dascore.examples")?;
        if function.is(examples.getattr("random_directory_spool")?) {
            return directory_example(py, args, kwargs.cloned());
        }
        converted(function.call(args, kwargs)?)
    }
}

/// `random_directory_spool(path=None, **kwargs)`, its files indexed by
/// dasrust alone.
fn directory_example<'py>(
    py: Python<'py>,
    args: &Bound<'py, PyTuple>,
    kwargs: Option<Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let examples = py.import("dascore.examples")?;
    // the arguments bound as dascore's signature binds them, refused alike
    let function = examples.getattr("random_directory_spool")?;
    let bound = python!(py, "inspect", "signature")?
        .call1((&function,))?
        .call_method("bind", args, kwargs.as_ref())?
        .getattr("arguments")?;
    let path = bound.get_item("path").ok();
    let kwargs = match bound.get_item("kwargs") {
        Ok(k) => k.cast_into::<PyDict>()?,
        Err(_) => PyDict::new(py),
    };
    let made = examples.getattr("random_spool")?.call((), Some(&kwargs))?;
    let path = examples
        .getattr("spool_to_directory")?
        .call1((made, path))?;
    python!(py, "dasrust", "spool")?.call1((path,))
}

/// Load one of dascore's example patches, as a dasrust patch.
///
/// See <https://dascore.org/api/dascore/examples/get_example_patch.html>.
#[pyfunction]
#[pyo3(
    signature = (*args, **kwargs),
    text_signature = "(example_name='random_das', **kwargs)"
)]
pub fn get_example_patch<'py>(
    py: Python<'py>,
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let found = python!(py, "dascore.examples", "get_example_patch")?;
    from_dascore(&found.call(args, kwargs)?)
}

/// Load one of dascore's example spools, as a dasrust spool: a registry file
/// or another existing path spooled by dasrust, a memory spool's patches
/// converted, and a directory example's files indexed by dasrust.
///
/// See <https://dascore.org/api/dascore/examples/get_example_spool.html>.
#[pyfunction]
#[pyo3(
    signature = (example_name=Maybe::Omitted, **kwargs),
    text_signature = "(example_name='random_das', **kwargs)"
)]
pub fn get_example_spool<'py>(
    py: Python<'py>,
    example_name: Maybe<'py>,
    kwargs: Option<Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let name = example_name.or("random_das".into_pyobject(py)?.into_any());
    let examples = py.import("dascore.examples")?;
    let spool = python!(py, "dasrust", "spool")?;
    let registry = python!(py, "dasrust._borrowed", "get_registry_df")?
        .call0()?
        .get_item("name")?
        .getattr("values")?;
    if registry.contains(&name)? {
        let cache = python!(py, "dascore", "get_config")?
            .call0()?
            .getattr("downloader_cache_dir")?
            .str()?;
        let path = python!(py, "dasrust._borrowed", "_fetch_cached")?.call1((&name, cache))?;
        let format = python!(py, "dasrust", "get_format")?.call1((&path,))?;
        if format.get_item(0)?.ne("DASDAE")? {
            return spool.call1((path,));
        }
        // a registry file's legacy pickles are trusted, its hash checked again
        let fetched = python!(py, "dasrust._borrowed", "get_fetcher")?
            .call0()?
            .call_method1("fetch", (&name,))?;
        let path = python!(py, "pathlib", "Path")?.call1((fetched,))?;
        let allow = PyDict::new(py);
        allow.set_item("allow_dasdae_format_unpickle", true)?;
        let context = python!(py, "dascore", "config_context")?.call((), Some(&allow))?;
        return crate::py::within(&context, |_| {
            spool.call1((python!(py, "dasrust", "read")?.call1((path,))?,))
        });
    }
    let spools = examples.getattr("EXAMPLE_SPOOLS")?;
    if !spools.contains(&name)? {
        let path = python!(py, "pathlib", "Path")?.call1((&name,))?;
        if path.call_method0("exists")?.is_truthy()? {
            return spool.call1((&name,));
        }
        // dascore's error for a name it does not know
        let dascore = python!(py, "dascore.examples", "get_example_spool")?;
        return dascore.call((&name,), kwargs.as_ref());
    }
    let function = spools.get_item(&name)?;
    if function.is(examples.getattr("random_directory_spool")?) {
        return directory_example(py, &PyTuple::empty(py), kwargs);
    }
    crate::io::read::converted(py, &function.call((), kwargs.as_ref())?)
}

/// The public names of dascore's examples other than the two dasrust defines.
const PUBLIC: [&str; 34] = [
    "EXAMPLE_INVENTORIES",
    "EXAMPLE_PATCHES",
    "EXAMPLE_SPOOLS",
    "chirp",
    "deformation_rate_event_1",
    "delta_patch",
    "dispersion_event",
    "diverse_spool",
    "example_event_1",
    "example_event_2",
    "experimental_note",
    "febus_dss_mine_1",
    "febus_dss_mine_2",
    "forge_dss",
    "forge_dts",
    "get_example_inventory",
    "inventory_patch_pair",
    "nd_patch",
    "patch_with_null",
    "plane_wave",
    "random_das_inventory",
    "random_directory_spool",
    "random_patch",
    "random_patch_lat_lon",
    "random_patch_xyz",
    "random_spool",
    "ricker_moveout",
    "sin_wave_patch",
    "sparse_dss_spool",
    "spool_to_directory",
    "tunnel_inventory",
    "tunnel_inventory_files",
    "wacky_dim_coord_patch",
    "write_tunnel_inventory",
];

/// A public name of dascore's examples: a function gives dasrust patches,
/// anything else is dascore's own. No other name is forwarded.
#[pyfunction]
pub fn example<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    if !PUBLIC.contains(&name) {
        let msg = format!("module 'dasrust.examples' has no attribute '{name}'");
        return Err(PyAttributeError::new_err(msg));
    }
    let found = py.import("dascore.examples")?.getattr(name)?;
    if !found.is_callable() || found.is_instance_of::<PyType>() {
        return Ok(found);
    }
    let out = Bound::new(
        py,
        Example {
            function: found.clone().unbind(),
        },
    )?;
    python!(py, "functools", "update_wrapper")?.call1((&out, &found))?;
    Ok(out.into_any())
}
