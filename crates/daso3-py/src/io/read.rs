//! `read`: a native kernel's file read as dascore's `FiberIO.read` reads
//! it (selection, attr filters, ids, the reader's array windows), its data
//! filled by the engine at once, or left to fill when asked for (a spool
//! row's read); every other file read by dascore, its patches converted.

use std::collections::HashSet;
use std::sync::Arc;

use daso3_core::coords::numeric::CoordDType;
use daso3_core::io::h5::File;
use daso3_core::io::kernels::Natives;
use daso3_core::lazy::block::Block;
use daso3_core::lazy::recipe::Recipe;
use daso3_core::lazy::source::{OnChange, Source, Stored};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use super::format::{Detected, detect, local_file, open, unknown};
use super::{kernel_io, meta, natives, switch};
use crate::convert::dtype_in;
use crate::lazy::LazyArray;

/// dascore's read, its patches as daso3's.
fn dascore_read<'py>(
    py: Python<'py>,
    args: (&Bound<'py, PyAny>, &Bound<'py, PyAny>, &Bound<'py, PyAny>),
    kwargs: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let spool = python!(py, "dascore", "read")?.call(args, Some(kwargs))?;
    converted(py, &spool)
}

/// A dascore spool as a daso3 memory spool of its patches converted.
pub fn converted<'py>(py: Python<'py>, spool: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let patches = spool
        .try_iter()?
        .map(|p| crate::patch::from_dascore(&p?))
        .collect::<PyResult<Vec<_>>>()?;
    python!(py, "daso3", "spool")?.call1((PyList::new(py, patches)?,))
}

/// Read a fiber file: natively where a kernel reads it, else by dascore.
/// See <https://dascore.org/api/dascore/io/core/read.html>.
#[pyfunction]
#[pyo3(signature = (path, file_format=None, file_version=None, time=None, distance=None, snap=None, **kwargs))]
#[allow(clippy::too_many_arguments)]
pub fn read<'py>(
    py: Python<'py>,
    path: Bound<'py, PyAny>,
    file_format: Option<Bound<'py, PyAny>>,
    file_version: Option<Bound<'py, PyAny>>,
    time: Option<Bound<'py, PyAny>>,
    distance: Option<Bound<'py, PyAny>>,
    snap: Option<Bound<'py, PyAny>>,
    kwargs: Option<Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let none = || py.None().into_bound(py);
    let (file_format, file_version) = (
        file_format.unwrap_or_else(none),
        file_version.unwrap_or_else(none),
    );
    let select = kwargs.unwrap_or_else(|| PyDict::new(py));
    let all = select.copy()?;
    all.set_item("time", time.unwrap_or_else(none))?;
    all.set_item("distance", distance.unwrap_or_else(none))?;
    all.set_item("snap", snap.unwrap_or_else(none))?;
    match attempt(py, &path, &file_format, &file_version, &all, false)? {
        Attempt::Read(out) => Ok(out),
        Attempt::Dascore(format, version) => dascore_read(py, (&path, &format, &version), &all),
    }
}

/// What a read of a path came to: natively read, or dascore's to read
/// with this format and version.
pub enum Attempt<'py> {
    Read(Bound<'py, PyAny>),
    Dascore(Bound<'py, PyAny>, Bound<'py, PyAny>),
}

/// `dascore.read(path, file_format, file_version, **all)` natively, where a
/// kernel reads the file; `later` leaves each patch's data to fill when
/// asked for, as a read under `reading_lazily` does.
pub fn attempt<'py>(
    py: Python<'py>,
    path: &Bound<'py, PyAny>,
    file_format: &Bound<'py, PyAny>,
    file_version: &Bound<'py, PyAny>,
    all: &Bound<'py, PyDict>,
    later: bool,
) -> PyResult<Attempt<'py>> {
    let given = || Attempt::Dascore(file_format.clone(), file_version.clone());
    if !switch::enabled(py)? {
        return Ok(given());
    }
    let source = python!(py, "dascore.utils.downloader", "resolve_example_uri")?.call1((path,))?;
    let lazy = python!(py, "dascore.utils.array_api", "lazy_read_backend")?.call0()?;
    let Some(local) = local_file(&source)?.filter(|_| lazy.is_none()) else {
        return Ok(given());
    };
    let Some(file) = open(py, &local) else {
        return Ok(given());
    };
    // the reader: the format and version given, else detected
    let (format, version) = if file_format.is_truthy()? && file_version.is_truthy()? {
        (file_format.clone(), file_version.clone())
    } else {
        let none = py.None().into_bound(py);
        match detect(py, &file, &local, file_format, file_version, &none)? {
            Detected::Format(f, v) => (
                f.into_pyobject(py)?.into_any(),
                v.into_pyobject(py)?.into_any(),
            ),
            Detected::Unknown => return Err(unknown(&source)?),
            Detected::Dascore => return Ok(given()),
        }
    };
    let manager = python!(py, "dascore.io.core", "FiberIO")?.getattr("manager")?;
    let kw = PyDict::new(py);
    kw.set_item("format", &format)?;
    kw.set_item("version", &version)?;
    let io = manager.call_method("get_fiberio", (), Some(&kw))?;
    if !kernel_io(&io)? {
        return Ok(Attempt::Dascore(format, version));
    }
    Ok(
        match native_read(py, &io, &file, &source, &version, all, later)? {
            Some(out) => Attempt::Read(out),
            None => Attempt::Dascore(format, version),
        },
    )
}

/// `FiberIO.read` of a file a kernel reads, its data filled now or left to
/// fill `later`, or None where the kernel declines.
fn native_read<'py>(
    py: Python<'py>,
    io: &Bound<'py, PyAny>,
    file: &Arc<File>,
    source: &Bound<'py, PyAny>,
    version: &Bound<'py, PyAny>,
    given: &Bound<'py, PyDict>,
    later: bool,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let core = py.import("dascore.io.core")?;
    // what FiberIO.read is handed, as dascore's read hands it
    let select = given.copy()?;
    select.set_item("file_version", version)?;
    select.set_item("_pre_cast", true)?;
    let pop = |name: &str, default: Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> {
        Ok(match select.get_item(name)? {
            Some(v) => {
                select.del_item(name)?;
                v
            }
            None => default,
        })
    };
    let none = py.None().into_bound(py);
    let false_ = false.into_pyobject(py)?.to_owned().into_any();
    let snap = pop("snap", none.clone())?;
    let samples = pop("samples", false_.clone())?;
    let key = pop("source_patch_key", "".into_pyobject(py)?.into_any())?;
    let snap_dims = pop("snap_dims", none.clone())?;
    let snap = core
        .getattr("_resolve_snap")?
        .call1((io, snap, snap_dims))?;
    let wanted =
        python!(py, "dascore.core.summary", "normalize_source_patch_keys")?.call1((key,))?;
    let relative = pop("relative", false_)?;
    let identity = core.getattr("source_identity")?.call1((source,))?;
    let keys: Option<HashSet<String>> = if wanted.is_truthy()? {
        Some(
            wanted
                .try_iter()?
                .map(|k| k?.extract())
                .collect::<PyResult<_>>()?,
        )
    } else {
        None
    };
    let Some(patches) = meta::metadata(py, io, file, keys.as_ref(), &snap)? else {
        return Ok(None);
    };
    let count = patches.len();
    let array_source = python!(py, "dascore.core.source", "ArraySource")?;
    let key_of = |p: &Bound<'py, PyAny>, i: usize| -> PyResult<String> {
        let s = p.getattr("_source")?;
        let s = if s.is_none() {
            array_source.call0()?
        } else {
            s
        };
        let k: String = s.getattr("key")?.extract()?;
        Ok(if k.is_empty() { i.to_string() } else { k })
    };
    let mut indices = vec![];
    for (i, p) in patches.iter().enumerate() {
        if keys
            .as_ref()
            .is_none_or(|k| k.contains(&key_of(p, i).unwrap_or_default()))
        {
            indices.push(i);
        }
    }
    let chosen = PyList::empty(py);
    for &i in &indices {
        chosen.append(core.getattr("_validate_metadata")?.call1((&patches[i],))?)?;
    }
    core.getattr("_check_snap_names")?
        .call1((&chosen, &snap, io))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("indices", &indices)?;
    kwargs.set_item("describe", true)?;
    kwargs.set_item("snap", &snap)?;
    kwargs.set_item(
        "default_snap",
        core.getattr("_default_snap")?.call1((io.get_type(),))?,
    )?;
    kwargs.set_item("identity", &identity)?;
    let all = PyList::new(py, &patches)?;
    let name = io.getattr("name")?;
    let version = io.getattr("version")?;
    let chosen = core
        .getattr("_stamp_source_ids")?
        .call((&all, &name, &version, source), Some(&kwargs))?;
    let replace = python!(py, "dataclasses", "replace")?;
    let pd = py.import("pandas")?;
    let filter_df = python!(py, "dascore.utils.pd", "filter_df")?;
    let windows_of = python!(py, "dascore.io.utils", "selection_windows")?;
    let has_select = select.len() > 0;
    let mut selected = vec![];
    for (index, patch) in indices.iter().zip(chosen.try_iter()?) {
        let patch = patch?;
        let source = patch.getattr("_source")?;
        let source = if source.is_none() {
            array_source.call0()?
        } else {
            source
        };
        let own: String = source.getattr("key")?.extract()?;
        let key = if !own.is_empty() {
            own
        } else if count > 1 {
            index.to_string()
        } else {
            String::new()
        };
        let coord_map = patch.getattr("coords")?.getattr("coord_map")?;
        let queries = PyDict::new(py);
        for (name, value) in select.iter() {
            if coord_map.contains(&name)?
                && coord_map
                    .get_item(&name)?
                    .getattr("ndim")?
                    .extract::<usize>()?
                    == 1
                && !value.is_none()
            {
                queries.set_item(name, value)?;
            }
        }
        let flat = if has_select {
            patch.getattr("attrs")?.call_method0("flat_dump")?
        } else {
            PyDict::new(py).into_any()
        };
        let attr_queries = PyDict::new(py);
        let is_scalar = pd.getattr("api")?.getattr("types")?.getattr("is_scalar")?;
        for (name, value) in select.iter() {
            let null = is_scalar.call1((&value,))?.is_truthy()?
                && pd.getattr("isna")?.call1((&value,))?.is_truthy()?;
            if flat.contains(&name)? && !null {
                attr_queries.set_item(name, value)?;
            }
        }
        if attr_queries.len() > 0 {
            let frame = pd
                .getattr("DataFrame")?
                .call1((PyList::new(py, [&flat])?,))?;
            let kept = filter_df.call((frame,), Some(&attr_queries))?.get_item(0)?;
            if !kept.is_truthy()? {
                continue;
            }
        }
        let kw = queries.copy()?;
        kw.set_item("relative", &relative)?;
        kw.set_item("samples", &samples)?;
        let found = patch
            .getattr("coords")?
            .call_method("select_indexers", (), Some(&kw))?;
        let (coords, indexers) = (found.get_item(0)?, found.get_item(1)?);
        if !coords.getattr("size")?.is_truthy()? && queries.len() > 0 {
            continue;
        }
        let found = windows_of.call1((patch.getattr("coords")?, &indexers))?;
        let (windows, residual) = (found.get_item(0)?, found.get_item(1)?);
        let dims: Vec<String> = patch.getattr("dims")?.extract()?;
        let slice_all = python!(py, "builtins", "slice")?.call1((py.None(),))?;
        let narrowing = dims
            .iter()
            .map(|d| {
                Ok(match indexers.get_item(d) {
                    Ok(x) => x,
                    Err(_) => slice_all.clone(),
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let kw = PyDict::new(py);
        kw.set_item("key", &key)?;
        let narrowed = replace
            .call((&source,), Some(&kw))?
            .call_method1("narrow", (PyTuple::new(py, narrowing)?,))?;
        selected.push((patch, coords, narrowed, windows, residual, queries, key));
    }
    // every window of the read, filled at once, or each left to fill later
    // where it is one window of the stored array
    // the kernels, judged only where a window fills now
    let mut kernels: Option<Natives> = None;
    let np = crate::convert::numpy(py)?;
    let mut recipes = vec![];
    for (patch, _, narrowed, windows, _, _, key) in &selected {
        let windows: Vec<(i64, i64)> = windows.extract()?;
        let dtype = dtype_in(&np.getattr("dtype")?.call1((patch.getattr("dtype")?,))?)?;
        let recipe = stored(file, (&name, &version), key, narrowed, &windows, dtype)?;
        let loadable = narrowed.getattr("loadable")?.is_truthy()?;
        if later && !loadable {
            python!(py, "dascore.utils.array_api", "decide_fallback")?.call1((
                format!(
                    "A {} patch cannot be read lazily here: it selects samples which are \
                     not next to each other, or the format names no stored array to read \
                     later",
                    name.str()?
                ),
                "it was read into memory",
            ))?;
        }
        recipes.push((recipe, later && loadable));
    }
    let mut arrays = vec![];
    for (recipe, lazy) in recipes {
        arrays.push(if lazy {
            LazyArray::lazy(py, recipe)?.into_bound(py)
        } else {
            let readers = match kernels {
                Some(ref n) => n,
                None => {
                    let found = natives(py)?;
                    found.hold(file.clone());
                    kernels.insert(found)
                }
            };
            crate::lazy::filled_with(py, &recipe, readers)?
        });
    }
    let apply = python!(py, "dascore.utils.misc", "_apply_union_indexers")?;
    let attrs_of = core.getattr("_selected_read_attrs")?;
    let context = python!(py, "dascore.utils.identity", "operation_context")?;
    let out = PyList::empty(py);
    for ((patch, coords, narrowed, _, residual, queries, _), data) in
        selected.into_iter().zip(arrays)
    {
        let lazy = data.is_instance_of::<LazyArray>();
        let data = if lazy {
            data
        } else {
            apply.call1((&residual, data))?
        };
        let kw = PyDict::new(py);
        kw.set_item("coords", patch.getattr("coords")?)?;
        kw.set_item("new_coords", &coords)?;
        kw.set_item("relative", &relative)?;
        kw.set_item("samples", &samples)?;
        let attrs = attrs_of.call(
            (
                patch.getattr("attrs")?,
                patch.getattr("_source")?,
                &narrowed,
                &queries,
            ),
            Some(&kw),
        )?;
        let ctx = context.call0()?;
        ctx.call_method0("__enter__")?;
        let kw = PyDict::new(py);
        kw.set_item("coords", &coords)?;
        kw.set_item("attrs", attrs)?;
        let made = patch
            .call_method("update", (), Some(&kw))
            .and_then(|m| m.call_method1("to_patch", (data,)));
        ctx.call_method1("__exit__", (py.None(), py.None(), py.None()))?;
        let made = made?;
        // a patch read to fill later keeps where its file is from anywhere
        let narrowed = if later {
            narrowed.call_method0("anchored")?
        } else {
            narrowed
        };
        made.setattr("_source", &narrowed)?;
        out.append(made)?;
    }
    Ok(Some(python!(py, "daso3", "spool")?.call1((out,))?))
}

/// The recipe of one window of a patch's stored array: the file as its
/// metadata were read from it, a patch's own source.
fn stored<'py>(
    file: &File,
    reader: (&Bound<'py, PyAny>, &Bound<'py, PyAny>),
    key: &str,
    narrowed: &Bound<'py, PyAny>,
    windows: &[(i64, i64)],
    dtype: CoordDType,
) -> PyResult<Recipe> {
    let shape: Vec<i64> = windows.iter().map(|(a, z)| z - a).collect();
    let extent: Vec<i64> = narrowed.getattr("extent")?.extract()?;
    let extent = if extent.len() == windows.len() {
        extent
    } else {
        windows.iter().map(|w| w.1).collect()
    };
    // the file wherever the process is when the data are read
    let path = std::fs::canonicalize(&file.path).unwrap_or_else(|_| file.path.clone());
    let stored = Stored {
        path: path.to_string_lossy().as_ref().into(),
        format: reader.0.extract::<String>()?.as_str().into(),
        version: reader.1.extract::<String>()?.as_str().into(),
        key: key.into(),
        origin_id: narrowed
            .getattr("origin_id")?
            .extract::<String>()?
            .as_str()
            .into(),
        dtype: dtype.clone(),
        layout: None,
        stat: Some(file.stat),
        on_change: OnChange::Refuse,
    };
    let ndim = shape.len();
    let mut block = Block::empty(
        shape.clone(),
        dtype,
        Arc::from(vec![Source::Stored(stored)]),
        Arc::from(vec![]),
    );
    block.source = vec![0];
    block.cast = vec![None];
    block.out_start = vec![0; ndim];
    block.out_stop = shape;
    block.src_axis = (0..ndim as i64).collect();
    block.src_start = windows.iter().map(|w| w.0).collect();
    block.src_extent = extent;
    Ok(Recipe::new(block))
}
