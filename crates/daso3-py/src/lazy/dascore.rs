//! dascore's recipes, sources and lazy arrays as the engine's recipes, and
//! the engine's stored windows as dascore's `ArraySource`.

use std::collections::HashMap;
use std::sync::Arc;

use daso3_core::coords::numeric::CoordDType;
use daso3_core::lazy::block::Block;
use daso3_core::lazy::error::{Error, Kind};
use daso3_core::lazy::jobs::Read;
use daso3_core::lazy::recipe::Recipe;
use daso3_core::lazy::source::{Constant, Layout, OnChange, Source, Stat, Stored};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySlice, PyTuple};

use super::{sample_dtype, to_py};
use crate::convert::{dtype_out, num_in, numpy};

/// The columns of dascore's recipe frame that place a member, one row per
/// member and output axis (`dascore.lazy.block.AXIS_FIELDS`).
const AXIS_FIELDS: [&str; 5] = [
    "out_start",
    "out_stop",
    "src_axis",
    "src_start",
    "src_extent",
];

/// The dascore recipe a source, a lazy array with nothing pending, or a
/// recipe is.
fn dascore_recipe<'py>(data: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = data.py();
    let recipe = python!(py, "dascore.lazy.recipe", "Recipe")?;
    if data.is_instance(python!(py, "dascore.core.source", "ArraySource")?)? {
        return recipe.call_method1("from_source", (data,));
    }
    if data.is_instance(python!(py, "dascore.lazy.array", "LazyArray")?)? {
        if data.getattr("chain")?.len()? > 0 {
            let msg = "daso3 holds lazy arrays with no operations pending.";
            return Err(to_py(py, Error::new(Kind::Parameter, msg)));
        }
        return data.getattr("recipe");
    }
    if !data.is_instance(recipe)? {
        let msg = format!(
            "A LazyArray reads an array, a recipe or a source, not {}.",
            data.repr()?
        );
        return Err(PyTypeError::new_err(msg));
    }
    Ok(data.clone())
}

/// A column of a frame as a list, `dtype` and `na_value` as pandas'
/// `to_numpy` takes them.
fn column<'py>(
    frame: &Bound<'py, PyAny>,
    name: &str,
    dtype: &str,
    na_value: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let kwargs = PyDict::new(frame.py());
    kwargs.set_item("dtype", dtype)?;
    if let Some(value) = na_value {
        kwargs.set_item("na_value", value)?;
    }
    frame
        .get_item(name)?
        .call_method("to_numpy", (), Some(&kwargs))?
        .call_method0("tolist")
}

/// The recipe of a dascore recipe, source or lazy array, read off its
/// frame: the placement of each member on each axis, and each member's
/// source from its first row.
pub(super) fn recipe_of(data: &Bound<'_, PyAny>) -> PyResult<Recipe> {
    let py = data.py();
    if let Some(recipe) = source_recipe(data)? {
        return Ok(recipe);
    }
    let found = dascore_recipe(data)?;
    let frame = found.call_method0("to_frame")?;
    let ndim: isize = found.getattr("ndim")?.extract()?;
    let rows = frame
        .getattr("iloc")?
        .get_item(PySlice::new(py, 0, isize::MAX, ndim))?;
    let shape: Vec<i64> = found.getattr("shape")?.extract()?;
    // The dtype numpy allocates, which gives a zero-width text dtype a width.
    let empty = numpy(py)?.getattr("empty")?;
    let dtype = sample_dtype(
        &empty
            .call1((0, found.getattr("dtype")?))?
            .getattr("dtype")?,
    )?;
    let axes = AXIS_FIELDS
        .iter()
        .map(|name| column(&frame, name, "int64", None)?.extract())
        .collect::<PyResult<Vec<Vec<i64>>>>()?;
    let texts =
        |name: &str| -> PyResult<Vec<String>> { column(&rows, name, "object", None)?.extract() };
    let (uri, path) = (texts("base_uri")?, texts("path")?);
    let path: Vec<String> = uri.into_iter().zip(path).map(|(a, b)| a + &b).collect();
    let (format, version) = (texts("format")?, texts("version")?);
    let (key, origin_id, stored) = (texts("key")?, texts("origin_id")?, texts("dtype")?);
    let (offsets, cast) = (texts("offsets")?, texts("cast")?);
    let chunk_rows: Vec<i64> = column(&rows, "chunk_rows", "int64", None)?.extract()?;
    let nullable = |name: &str| column(&rows, name, "object", Some(py.None().into_bound(py)));
    let mtime: Vec<Option<i64>> = nullable("mtime_ns")?.extract()?;
    let size: Vec<Option<u64>> = nullable("size_bytes")?.extract()?;
    let filled: Vec<bool> = column(&rows, "filled", "bool", None)?.extract()?;
    let values: Vec<Bound<'_, PyAny>> = column(&rows, "value", "object", None)?.extract()?;
    let mut dtypes: HashMap<String, CoordDType> = HashMap::new();
    let mut parse = |text: &str| -> PyResult<CoordDType> {
        if let Some(d) = dtypes.get(text) {
            return Ok(d.clone());
        }
        let d = sample_dtype(&numpy(py)?.getattr("dtype")?.call1((text,))?)?;
        dtypes.insert(text.to_string(), d.clone());
        Ok(d)
    };
    let mut sources: Vec<Source> = vec![];
    let mut seen = HashMap::new();
    let mut casts: Vec<CoordDType> = vec![];
    let mut cast_codes: HashMap<String, u32> = HashMap::new();
    let mut block_sources = vec![];
    let mut block_casts = vec![];
    for m in 0..path.len() {
        let dtype = parse(&stored[m])?;
        let source = if filled[m] {
            let value = num_in(&values[m])?;
            Source::Constant(Constant { value, dtype })
        } else {
            let offsets: Vec<i64> = offsets[m]
                .split_whitespace()
                .map(|x| x.parse().unwrap_or(0))
                .collect();
            let layout = (!offsets.is_empty()).then(|| Layout {
                offsets,
                chunk_rows: chunk_rows[m],
            });
            let stat = match (mtime[m], size[m]) {
                (Some(mtime_ns), Some(size)) => Some(Stat { mtime_ns, size }),
                _ => None,
            };
            Source::Stored(Stored {
                path: path[m].as_str().into(),
                format: format[m].as_str().into(),
                version: version[m].as_str().into(),
                key: key[m].as_str().into(),
                origin_id: origin_id[m].as_str().into(),
                dtype,
                layout,
                stat,
                on_change: OnChange::Refuse,
            })
        };
        // Every field apart, and a value by its type and repr, so 1, 1.0
        // and True are three values and no two fields run together.
        let value = values[m].get_type().name()?.to_string() + &values[m].repr()?.to_string();
        let name = (
            filled[m],
            (&path[m], &format[m], &version[m], &key[m], &origin_id[m]),
            (&stored[m], &offsets[m], chunk_rows[m], mtime[m], size[m]),
            value,
        );
        let code = *seen.entry(name).or_insert_with(|| {
            sources.push(source);
            (sources.len() - 1) as u32
        });
        block_sources.push(code);
        block_casts.push(if cast[m].is_empty() {
            None
        } else {
            let text = cast[m].clone();
            if !cast_codes.contains_key(&text) {
                casts.push(parse(&text)?);
                cast_codes.insert(text.clone(), (casts.len() - 1) as u32);
            }
            Some(cast_codes[&text])
        });
    }
    let mut block = Block::empty(shape, dtype, Arc::from(sources), Arc::from(casts));
    let [out_start, out_stop, src_axis, src_start, src_extent] =
        <[Vec<i64>; 5]>::try_from(axes).map_err(|_| PyTypeError::new_err("five axis columns"))?;
    block.source = block_sources;
    block.cast = block_casts;
    (block.out_start, block.out_stop, block.src_axis) = (out_start, out_stop, src_axis);
    (block.src_start, block.src_extent) = (src_start, src_extent);
    Ok(Recipe::new(block))
}

/// The recipe of one stored source read off its fields, as its frame would
/// state it; None for any other input, which goes through the frame.
fn source_recipe(data: &Bound<'_, PyAny>) -> PyResult<Option<Recipe>> {
    let py = data.py();
    let source = if data.is_instance(python!(py, "dascore.core.source", "ArraySource")?)? {
        data.clone()
    } else {
        return Ok(None);
    };
    let path = source.getattr("path")?;
    let dtype = source.getattr("dtype")?;
    let text_kind = matches!(
        dtype.getattr("kind")?.extract::<String>()?.as_str(),
        "U" | "S"
    );
    if source.getattr("filled")?.is_truthy()?
        || !path.is_instance_of::<pyo3::types::PyString>()
        || text_kind
    {
        return Ok(None);
    }
    let text = |name: &str| -> PyResult<Arc<str>> {
        Ok(Arc::from(
            source.getattr(name)?.extract::<String>()?.as_str(),
        ))
    };
    let shape: Vec<i64> = source.getattr("shape")?.extract()?;
    let windows: Vec<(i64, i64)> = source.getattr("windows")?.extract()?;
    let extent: Vec<i64> = source.getattr("extent")?.extract()?;
    let offsets: Vec<i64> = source.getattr("offsets")?.extract()?;
    let chunk_rows: i64 = source.getattr("chunk_rows")?.extract()?;
    let stat = match (
        source.getattr("mtime_ns")?.extract::<Option<i64>>()?,
        source.getattr("size_bytes")?.extract::<Option<u64>>()?,
    ) {
        (Some(mtime_ns), Some(size)) => Some(Stat { mtime_ns, size }),
        _ => None,
    };
    let dtype = sample_dtype(&dtype)?;
    let stored = Stored {
        path: text("path")?,
        format: text("format")?,
        version: text("version")?,
        key: text("key")?,
        origin_id: text("origin_id")?,
        dtype: dtype.clone(),
        layout: (!offsets.is_empty()).then_some(Layout {
            offsets,
            chunk_rows,
        }),
        stat,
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
    Ok(Some(Recipe::new(block)))
}

/// dascore's `ArraySource` for what one member reads.
pub(super) fn array_source<'py>(
    py: Python<'py>,
    read: &Read<'_>,
    stored: &Stored,
) -> PyResult<Bound<'py, PyAny>> {
    let class = python!(py, "dascore.core.source", "ArraySource")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("path", &*stored.path)?;
    kwargs.set_item("format", &*stored.format)?;
    kwargs.set_item("version", &*stored.version)?;
    kwargs.set_item("key", &*stored.key)?;
    kwargs.set_item("origin_id", &*stored.origin_id)?;
    kwargs.set_item("windows", PyTuple::new(py, &read.windows)?)?;
    let shape: Vec<i64> = read.windows.iter().map(|(a, z)| z - a).collect();
    kwargs.set_item("shape", PyTuple::new(py, shape)?)?;
    kwargs.set_item("dtype", dtype_out(py, &stored.dtype)?)?;
    kwargs.set_item("extent", PyTuple::new(py, &read.extent)?)?;
    if let Some(layout) = &stored.layout {
        kwargs.set_item("offsets", PyTuple::new(py, &layout.offsets)?)?;
        kwargs.set_item("chunk_rows", layout.chunk_rows)?;
    }
    if let Some(stat) = stored.stat {
        kwargs.set_item("mtime_ns", stat.mtime_ns)?;
        kwargs.set_item("size_bytes", stat.size)?;
    }
    class.call((), Some(&kwargs))
}
