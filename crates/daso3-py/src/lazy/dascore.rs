//! dascore's recipes, sources and lazy arrays as the engine's recipes, and
//! the engine's stored windows as dascore's `ArraySource`.

use std::collections::HashMap;
use std::sync::Arc;

use daso3_core::coords::numeric::CoordDType;
use daso3_core::error::Error;
use daso3_core::lazy::block::Block;
use daso3_core::lazy::jobs::Read;
use daso3_core::lazy::recipe::Recipe;
use daso3_core::lazy::source::{Constant, Layout, OnChange, Source, Stat, Stored};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use super::sample_dtype;
use crate::convert::{dtype_out, num_in, numpy};
use crate::errors::to_py;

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
            return Err(to_py(py, Error::parameter(msg), None));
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

/// The values a dictionary-encoded source column (`_Column`) gives the
/// source rows `rows`.
fn coded<'py>(column: &Bound<'py, PyAny>, rows: &[usize]) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let values = column.getattr("values")?;
    let codes: Vec<usize> = column.getattr("codes")?.call_method0("tolist")?.extract()?;
    rows.iter().map(|&r| values.get_item(codes[r])).collect()
}

/// The recipe of a dascore recipe, source or lazy array, read off its
/// storage (`Recipe._block`): the placement of each member on each axis,
/// each source its members read decoded once, and their casts.
pub(super) fn recipe_of(data: &Bound<'_, PyAny>) -> PyResult<Recipe> {
    let py = data.py();
    if let Some(recipe) = source_recipe(data, None)? {
        return Ok(recipe);
    }
    let found = dascore_recipe(data)?;
    let block = found.call_method0("_block")?;
    let shape: Vec<i64> = found.getattr("shape")?.extract()?;
    // The dtype numpy allocates, which gives a zero-width text dtype a width.
    let empty = numpy(py)?.getattr("empty")?;
    let dtype = sample_dtype(
        &empty
            .call1((0, found.getattr("dtype")?))?
            .getattr("dtype")?,
    )?;
    let placed = block.getattr("axes")?;
    let axes = AXIS_FIELDS
        .iter()
        .map(|name| {
            placed
                .get_item(name)?
                .call_method1("reshape", (-1,))?
                .call_method0("tolist")?
                .extract()
        })
        .collect::<PyResult<Vec<Vec<i64>>>>()?;
    let members = block.getattr("members")?;
    let sources = members.getattr("sources")?;
    let source_row: Vec<usize> = members
        .getattr("source_row")?
        .call_method0("tolist")?
        .extract()?;
    // the source rows the members read, in order of first reading
    let mut used: Vec<usize> = vec![];
    let mut at: HashMap<usize, usize> = HashMap::new();
    for &r in &source_row {
        at.entry(r).or_insert_with(|| {
            used.push(r);
            used.len() - 1
        });
    }
    let texts = |name: &str| -> PyResult<Vec<String>> {
        let column = sources.getattr(name)?;
        if ["path", "origin_id"].contains(&name) {
            return column
                .call_method1("at", (PyList::new(py, &used)?,))?
                .extract();
        }
        coded(&column, &used)?
            .iter()
            .map(|x| Ok(x.str()?.to_string()))
            .collect()
    };
    let numbers = |name: &str| -> PyResult<Vec<Option<i64>>> {
        coded(&sources.getattr(name)?, &used)?
            .iter()
            .map(|x| x.extract())
            .collect()
    };
    let uri = texts("base_uri")?;
    let path: Vec<String> = uri
        .into_iter()
        .zip(texts("path")?)
        .map(|(a, b)| a + &b)
        .collect();
    let (format, version) = (texts("format")?, texts("version")?);
    let (key, origin_id, stored) = (texts("key")?, texts("origin_id")?, texts("dtype")?);
    let offsets = texts("offsets")?;
    let (chunk_rows, mtime) = (numbers("chunk_rows")?, numbers("mtime_ns")?);
    let size = numbers("size_bytes")?;
    let filled_all: Vec<bool> = sources
        .getattr("filled")?
        .call_method0("tolist")?
        .extract()?;
    let filled: Vec<bool> = used.iter().map(|&r| filled_all[r]).collect();
    let values = coded(&sources.getattr("value")?, &used)?;
    let mut dtypes: HashMap<String, CoordDType> = HashMap::new();
    let mut parse = |text: &str| -> PyResult<CoordDType> {
        if let Some(d) = dtypes.get(text) {
            return Ok(d.clone());
        }
        let d = sample_dtype(&numpy(py)?.getattr("dtype")?.call1((text,))?)?;
        dtypes.insert(text.to_string(), d.clone());
        Ok(d)
    };
    // the table holds each distinct source once (`_sources_of_columns`)
    let mut out_sources: Vec<Source> = vec![];
    for u in 0..used.len() {
        let dtype = parse(&stored[u])?;
        out_sources.push(if filled[u] {
            Source::Constant(Constant {
                value: num_in(&values[u])?,
                dtype,
            })
        } else {
            let offsets: Vec<i64> = offsets[u]
                .split_whitespace()
                .map(|x| x.parse().unwrap_or(0))
                .collect();
            let layout = (!offsets.is_empty()).then(|| Layout {
                offsets,
                chunk_rows: chunk_rows[u].unwrap_or(0),
            });
            let stat = match (mtime[u], size[u]) {
                (Some(mtime_ns), Some(size)) => Some(Stat {
                    mtime_ns,
                    size: size as u64,
                }),
                _ => None,
            };
            Source::Stored(Stored {
                path: path[u].as_str().into(),
                format: format[u].as_str().into(),
                version: version[u].as_str().into(),
                key: key[u].as_str().into(),
                origin_id: origin_id[u].as_str().into(),
                dtype,
                layout,
                stat,
                on_change: OnChange::Refuse,
            })
        });
    }
    // each member's cast: its text, none where empty
    let cast = members.getattr("cast")?;
    let every: Vec<usize> = (0..source_row.len()).collect();
    let mut casts: Vec<CoordDType> = vec![];
    let mut cast_codes: HashMap<String, u32> = HashMap::new();
    let mut block_casts = vec![];
    for text in coded(&cast, &every)? {
        let text = text.str()?.to_string();
        block_casts.push(if text.is_empty() {
            None
        } else {
            if !cast_codes.contains_key(&text) {
                casts.push(parse(&text)?);
                cast_codes.insert(text.clone(), (casts.len() - 1) as u32);
            }
            Some(cast_codes[&text])
        });
    }
    let mut out = Block::empty(shape, dtype, Arc::from(out_sources), Arc::from(casts));
    let [out_start, out_stop, src_axis, src_start, src_extent] =
        <[Vec<i64>; 5]>::try_from(axes).map_err(|_| PyTypeError::new_err("five axis columns"))?;
    out.source = source_row.iter().map(|r| at[r] as u32).collect();
    out.cast = block_casts;
    (out.out_start, out.out_stop, out.src_axis) = (out_start, out_stop, src_axis);
    (out.src_start, out.src_extent) = (src_start, src_extent);
    Ok(Recipe::new(out))
}

/// The recipe of one stored source read off its fields, as its frame would
/// state it; None for any other input, which goes through the frame.
/// The recipe of an `ArraySource`, read by plain reads at `found`'s
/// offsets where it records none (the engine found them itself) while the
/// file keeps the stat they were found at.
pub(super) fn source_recipe(
    data: &Bound<'_, PyAny>,
    found: Option<(Layout, Stat)>,
) -> PyResult<Option<Recipe>> {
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
    // offsets the engine found hold while the file is as it was found; a
    // file changed since is read as it is now, as a source stating no stat
    // is
    let (layout, stat, on_change) = match (offsets.is_empty(), found) {
        (false, _) => (
            Some(Layout {
                offsets,
                chunk_rows,
            }),
            stat,
            OnChange::Refuse,
        ),
        (true, Some((layout, at))) => (Some(layout), Some(at), OnChange::Reread),
        (true, None) => (None, stat, OnChange::Refuse),
    };
    let dtype = sample_dtype(&dtype)?;
    let stored = Stored {
        path: text("path")?,
        format: text("format")?,
        version: text("version")?,
        key: text("key")?,
        origin_id: text("origin_id")?,
        dtype: dtype.clone(),
        layout,
        stat,
        on_change,
    };
    let starts = windows.iter().map(|w| w.0).collect();
    Ok(Some(Recipe::of_source(
        Source::Stored(stored),
        shape,
        starts,
        extent,
    )))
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
