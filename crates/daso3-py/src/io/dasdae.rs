//! The DASDAE kernel's metadata as daso3 `PatchMeta` objects: coordinates
//! from the engine, attrs decoded by dascore's own attr decoding and
//! validated by the class the group names, as dascore's reader builds them.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use daso3_core::io::h5::{Decline, File};
use daso3_core::io::kernels::dasdae::{self, Snap};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

use super::h5::value_out;
use crate::manager::Manager;

const ATTR_PREFIX: &str = "_attrs_";

/// How a read or scan's `snap` reads for the kernel, None where declined.
fn snap_of(snap: &Bound<'_, PyAny>) -> PyResult<Option<Snap>> {
    if snap.is_none() {
        return Ok(Some(Snap::Default));
    }
    if snap.is_instance_of::<pyo3::types::PyBool>() && !snap.is_truthy()? {
        return Ok(Some(Snap::Off));
    }
    Ok(None)
}

/// The patches of a DASDAE file, as dascore's `get_metadata` gives them (of
/// `keys` only, where given), or None where the kernel declines the file.
pub fn metadata<'py>(
    py: Python<'py>,
    file: &File,
    keys: Option<&HashSet<String>>,
    snap: &Bound<'py, PyAny>,
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    let Some(snap) = snap_of(snap)? else {
        return Ok(None);
    };
    let shift = dasdae::Shift {
        max_shift: python!(py, "dascore", "get_config")?
            .call0()?
            .getattr("max_shift")?
            .extract()?,
        limit: crate::py::max_index_runs(py)?,
    };
    let mut spelled: HashMap<String, Option<Arc<str>>> = HashMap::new();
    let mut units = |text: &str| -> Result<Option<Arc<str>>, Decline> {
        if let Some(found) = spelled.get(text) {
            return Ok(found.clone());
        }
        let out = crate::edge::units(&PyString::new(py, text))
            .map_err(|e| Decline::new(e.to_string()))?;
        spelled.insert(text.to_string(), out.clone());
        Ok(out)
    };
    let groups = match dasdae::metadata(file, keys, snap, shift, &mut units) {
        Ok(groups) => groups,
        Err(_) => return Ok(None),
    };
    let mut out = vec![];
    for group in groups {
        match patch_meta(py, group) {
            Ok(Some(meta)) => out.push(meta),
            Ok(None) => return Ok(None),
            // dascore's reader raises on this group: its error is dascore's
            Err(_) => return Ok(None),
        }
    }
    Ok(Some(out))
}

/// One group's `PatchMeta`, as `_get_metadata_from_group` builds it.
fn patch_meta<'py>(py: Python<'py>, group: dasdae::Group) -> PyResult<Option<Bound<'py, PyAny>>> {
    let attrs = PyDict::new(py);
    for (name, value) in &group.attrs {
        let Some(value) = value_out(py, value)? else {
            return Ok(None);
        };
        attrs.set_item(name, value)?;
    }
    let decode = python!(py, "dascore.io.dasdae.utils", "_decode_attr_value")?;
    let unbyte = python!(py, "dascore.utils.misc", "unbyte")?;
    let np = crate::convert::numpy(py)?;
    let ndarray = np.getattr("ndarray")?;
    let info = PyDict::new(py);
    for (name, value) in attrs.iter() {
        let name: String = name.extract()?;
        let Some(key) = name.strip_prefix(ATTR_PREFIX) else {
            continue;
        };
        let kwargs = PyDict::new(py);
        kwargs.set_item("legacy", false)?;
        let mut value = decode.call((&attrs, key, value), Some(&kwargs))?;
        if value.is_instance(&ndarray)? && value.getattr("shape")?.len()? == 0 {
            value = np.getattr("atleast_1d")?.call1((value,))?.get_item(0)?;
        }
        info.set_item(key, unbyte.call1((value,))?)?;
    }
    info.set_item("_snapped_dims", group.snapped.join(","))?;
    let stored = info.get_item("origin_id")?;
    if let Some(stored) = stored.filter(|x| x.is_truthy().unwrap_or(false)) {
        info.set_item("_stored_origin_id", stored)?;
    }
    let tag = attrs.get_item("__attrs_class__")?;
    let tag = match tag {
        Some(t) => unbyte.call1((t,))?,
        None => py.None().into_bound(py),
    };
    let tag = if tag.is_truthy()? {
        tag
    } else {
        py.None().into_bound(py)
    };
    let kwargs = PyDict::new(py);
    kwargs.set_item("default", python!(py, "dascore.core.attrs", "PatchAttrs")?)?;
    let cls = python!(py, "dascore.models.registry", "resolve_tagged_model")?
        .call((tag,), Some(&kwargs))?;
    let patch_attrs = cls.call_method1("from_dict", (info,))?;
    let coords = Manager::from_core(py, group.coords)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("key", &group.key)?;
    let source = python!(py, "dascore.core.source", "ArraySource")?.call((), Some(&kwargs))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("attrs", patch_attrs)?;
    kwargs.set_item("coords", coords)?;
    kwargs.set_item("dims", pyo3::types::PyTuple::new(py, &group.dims)?)?;
    kwargs.set_item("dtype", &group.dtype)?;
    kwargs.set_item("source", source)?;
    let meta = python!(py, "daso3.core.patch", "PatchMeta")?.call((), Some(&kwargs))?;
    Ok(Some(meta))
}
