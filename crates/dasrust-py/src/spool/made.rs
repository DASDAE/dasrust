//! A file row's patch made from what its index row states, as its file's
//! read makes it, opening nothing (the core's `catalog::made`). What the
//! rows of a run do not state (the attrs class, a one-patch file's key and
//! each attr's Python type, beside the coordinates' order) is taken from its
//! first row's read. A run whose first read warned or dropped attrs its
//! class does not hold reads every row from its file. A later row is made
//! where its file's stat is still the row's, and the run's key hashed with
//! its place gives the row's ids.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::Array;
use dasrust_core::catalog::made::{self, Laid};
use dasrust_core::coords::Coord;
use dasrust_core::io::kernels::found::Named;
use dasrust_core::lazy::source::Layout;
use dasrust_core::manager::CoordManager;
use dasrust_core::relation::{AttrValues, Kind, Relation};
use dasrust_core::values::ids::read::Ids;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PyTuple};

use crate::io::{row, stamp};
use crate::manager::Manager;

/// The runs of a base.
pub type Runs = made::Runs<Template>;

/// What a run's rows do not state, as its first row's read gave it.
pub struct Template {
    class: Py<PyAny>,
    laid: Laid,
    /// The read's key, where the rows store none.
    key: String,
    /// Each attr's type in the read.
    types: HashMap<String, Py<PyAny>>,
}

/// What an index row states of its file's patch, its file at `path`, read
/// under the decode's `max_shift`.
pub struct Row<'a> {
    of: made::Row<'a>,
    path: PathBuf,
    shown: String,
    max_shift: f64,
}

impl<'a> Row<'a> {
    /// Row `i` of a base's relation; None where a read of it is never made
    /// from its row.
    pub fn of(
        rel: &'a Relation,
        i: usize,
        (path, shown): (PathBuf, String),
        max_shift: f64,
    ) -> Option<Row<'a>> {
        Some(Row {
            of: made::Row::of(rel, i)?,
            path,
            shown,
            max_shift,
        })
    }

    /// Whether the row's file is still what its row measured (the stat
    /// check, as the fill makes it).
    pub fn unchanged(&self, py: Python<'_>) -> PyResult<bool> {
        let stat = self.of.stat;
        super::indexed::unchanged(py, &self.path, stat.mtime_ns, stat.size as i64)
    }

    /// Whether it is, or has only grown, so a patch is made from its row.
    pub fn holds(&self, py: Python<'_>) -> PyResult<bool> {
        let (format, stat) = (self.of.reader.0, self.of.stat);
        super::indexed::holds(py, &self.path, format, stat.mtime_ns, stat.size as i64)
    }
}

/// Whether a row's run is decided: its rows made, or read from their files.
pub fn decided(runs: &Runs, row: &Row<'_>) -> bool {
    runs.decided(&row.of)
}

/// The template a row's run is made with, where it is kept.
pub fn kept(runs: &Runs, row: &Row<'_>) -> Option<Arc<Template>> {
    runs.kept(&row.of)
}

/// The patch of a row whose run is kept, made from its row and cut to
/// `trim` as its read is; None where its file is read.
pub fn patch<'py>(
    py: Python<'py>,
    runs: &Runs,
    row: &Row<'_>,
    trim: &Bound<'py, PyDict>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(template) = kept(runs, row) else {
        return Ok(None);
    };
    if !row.holds(py)? {
        return Ok(None);
    }
    match row::under(py, row.max_shift, || parts(py, runs, &template, row, trim))? {
        Some(parts) => row::patch_of(py, parts).map(Some),
        None => Ok(None),
    }
}

/// What a row's read from its file, `read` cut to `trim`, tells its run:
/// the first gives the template, the second keeps it where the row made
/// with it equals the read.
pub fn learn<'py>(
    py: Python<'py>,
    runs: &Runs,
    row: &Row<'_>,
    (read, found): (&Bound<'py, PyAny>, &row::Read),
    trim: &Bound<'py, PyDict>,
) -> PyResult<()> {
    runs.learn(
        &row.of,
        || template(py, row, read, found),
        |t| {
            let made = || parts(py, runs, t, row, trim);
            match row::under(py, row.max_shift, made)? {
                Some(made) => same(py, &made, read),
                None => Ok(false),
            }
        },
    )
}

/// A run's template from its first row's read; None where its rows read
/// their files: the read warned or drops attrs its class does not hold, a
/// coordinate lies on more than one dimension, or an attr its reader
/// converts for units is an extra stated as a float, whose type tells
/// whether the file stated its units.
fn template<'py>(
    py: Python<'py>,
    row: &Row<'_>,
    read: &Bound<'py, PyAny>,
    found: &row::Read,
) -> PyResult<Option<Template>> {
    if found.warned || found.drops_unheld {
        return Ok(None);
    }
    let attrs = read.getattr("attrs")?;
    let class = attrs.get_type().into_any();
    let manager = read.getattr("coords")?;
    let Ok(manager) = manager.cast::<Manager>() else {
        return Ok(None);
    };
    let inner = &manager.get().inner;
    if inner
        .entries
        .iter()
        .any(|e| matches!(e.coord, Coord::Text(_)))
    {
        return Ok(None);
    }
    let Some(laid) = Laid::of(inner) else {
        return Ok(None);
    };
    let mut types = HashMap::new();
    for (name, value) in attrs
        .call_method0("model_dump")?
        .cast_into::<PyDict>()?
        .iter()
    {
        types.insert(
            name.extract::<String>()?,
            value.get_type().into_any().unbind(),
        );
    }
    let fields = class.getattr("model_fields")?;
    let (rel, attrs) = (row.of.rel, &row.of.attrs);
    let stated: Vec<&str> = attrs.iter().map(|&k| &*rel.attrs[k].name).collect();
    // a value the row leaves out may have been dropped with a warning, which
    // the update gave (docs/deviations.md)
    for &name in found.converted.iter().filter(|n| stated.contains(n)) {
        let float = types.get(name).is_some_and(|t| {
            let t = t.bind(py);
            t.is(py.get_type::<pyo3::types::PyFloat>())
                || python!(py, "numpy", "float64").is_ok_and(|f| t.is(f))
        });
        if float && !fields.contains(name)? {
            return Ok(None);
        }
    }
    let key = read.getattr("_source")?.getattr("key")?.extract()?;
    Ok(Some(Template {
        class: class.unbind(),
        laid,
        key,
        types,
    }))
}

/// Where a row's read is from, and the ids it gives (`_stamp_source_ids`).
pub struct Placed {
    pub ids: Ids,
    reader: (String, String),
    place: stamp::Place,
    source_key: String,
}

/// A row's place and ids with its run's template; None where ids are off,
/// the reader is not a kernel's, or the place no longer hashes to the row's
/// ids.
pub fn placed(py: Python<'_>, t: &Template, row: &Row<'_>) -> PyResult<Option<Placed>> {
    let ids_on = crate::py::ids_enabled(py)?;
    let Ok(io) = crate::io::fiberio(py, row.of.reader.0, row.of.reader.1) else {
        return Ok(None);
    };
    if !ids_on || !crate::io::kernel_io(&io)? {
        return Ok(None);
    }
    let reader: (String, String) = (
        io.getattr("name")?.extract()?,
        io.getattr("version")?.extract()?,
    );
    let (key, at) = row.of.hashed(&t.key);
    let source_key = match row.of.key {
        "" => &t.key,
        key => key,
    };
    let Ok(canonical) = dasrust_core::path::canonical(&row.path) else {
        return Ok(None);
    };
    let place = stamp::Place {
        path: canonical.to_string_lossy().into_owned(),
        stat: row.of.stat,
    };
    let snap = crate::io::ingest::snap_names(&crate::io::eligible::default_snap(&io)?)?;
    let at = (at, (&snap, &snap), row.max_shift);
    let named = (reader.0.as_str(), reader.1.as_str());
    let ids = stamp::ids(&place, named, key, &stamp::Stated::default(), at);
    if !row.of.states(&ids.origin_id, &ids.data_id) {
        return Ok(None);
    }
    Ok(Some(Placed {
        ids,
        reader,
        place,
        source_key: source_key.to_string(),
    }))
}

/// The coordinates, attrs and source of `row`'s patch made with its run's
/// template, cut to `trim`; None where the row cannot state them.
fn parts<'py>(
    py: Python<'py>,
    runs: &Runs,
    t: &Template,
    row: &Row<'_>,
    trim: &Bound<'py, PyDict>,
) -> PyResult<Option<[Bound<'py, PyAny>; 3]>> {
    let Some(placed) = placed(py, t, row)? else {
        return Ok(None);
    };
    let Some(manager) = coords(py, runs, t, row)? else {
        return Ok(None);
    };
    let Some(attrs) = attrs(py, t, row, &placed.ids)? else {
        return Ok(None);
    };
    let shape: Vec<i64> = match manager.shape() {
        Ok(s) => s.iter().map(|&n| n as i64).collect(),
        Err(_) => return Ok(None),
    };
    let coords = Manager::from_core(py, manager)?.into_bound(py).into_any();
    let Some(queries) = row::queries(py, &attrs, &coords, trim)? else {
        return Ok(None);
    };
    let path = match Path::new(&row.shown).is_absolute() {
        true => row.shown.clone(),
        false => placed.place.path,
    };
    let (r, i) = (&row.of.rel.rows, row.of.i);
    let dtype = r.dtype.is_valid(i).then(|| r.dtype.value(i));
    let dtype = crate::convert::numpy(py)?
        .getattr("dtype")?
        .call1((dtype,))?;
    let layout = row.of.side.data_offsets.as_deref().map(|text| {
        let offsets = text
            .split_whitespace()
            .filter_map(|x| x.parse().ok())
            .collect();
        let chunk_rows = row.of.side.data_chunk_rows.unwrap_or(0);
        let extent = shape.iter().map(|&n| n as u64).collect();
        (
            Layout {
                offsets,
                chunk_rows,
            },
            extent,
        )
    });
    let named = Named::Dataset(placed.source_key, layout);
    let reader = (placed.reader.0.as_str(), placed.reader.1.as_str());
    let source = stamp::source(
        py,
        (row.of.stat, reader),
        &path,
        &named,
        (0, 1),
        (&shape, &dtype),
        &placed.ids.data_id,
    )?;
    row::cut_to(py, [coords, attrs, source], &queries)
}

/// The row's coordinates in the read's order; None where one does not
/// rebuild from its def.
pub fn coords(
    py: Python<'_>,
    runs: &Runs,
    t: &Template,
    row: &Row<'_>,
) -> PyResult<Option<CoordManager>> {
    runs.coords(&row.of, &t.laid, |col, coord| {
        super::indexed::at_stored_unit(py, col, row.of.i, &col.name, coord)
    })
}

/// The row's attrs and ids, each value of the type the run's read gives
/// it, validated by the read's class; None where the read gave one no type.
pub fn attrs<'py>(
    py: Python<'py>,
    t: &Template,
    row: &Row<'_>,
    ids: &Ids,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let out = stamp::update(py, ids)?;
    for &k in &row.of.attrs {
        let a = &row.of.rel.attrs[k];
        if out.contains(&*a.name)? {
            continue;
        }
        let Some(kind) = t.types.get(&*a.name) else {
            return Ok(None);
        };
        let i = row.of.i;
        let value = match &a.values {
            AttrValues::Num(v) => v.value(i).into_pyobject(py)?.into_any(),
            AttrValues::Str(v) => v.value(i).into_pyobject(py)?.into_any(),
            AttrValues::Bool(v) => PyBool::new(py, v.value(i)).to_owned().into_any(),
            AttrValues::Ticks(v) => {
                let unit = match a.kind {
                    Kind::Time => "datetime64",
                    _ => "timedelta64",
                };
                crate::convert::numpy(py)?
                    .getattr(unit)?
                    .call1((v.value(i), "ns"))?
            }
        };
        let kind = kind.bind(py);
        let value = match value.get_type().is(kind) {
            true => value,
            false => kind.call1((value,))?,
        };
        out.set_item(&*a.name, value)?;
    }
    let class = t.class.bind(py);
    Ok(Some(class.call_method1("model_validate", (out,))?))
}

/// Whether the parts made from a row are the patch its file's read gave:
/// its coordinates equal, and its coordinates' names and scalars in order,
/// source and attrs each of the same type and value.
fn same(py: Python<'_>, made: &[Bound<'_, PyAny>; 3], read: &Bound<'_, PyAny>) -> PyResult<bool> {
    let [coords, attrs, source] = made;
    let theirs = (
        read.getattr("coords")?,
        read.getattr("attrs")?,
        read.getattr("_source")?,
    );
    if !coords.eq(&theirs.0)? {
        return Ok(false);
    }
    let ours = described(py, coords, attrs, source)?;
    alike(&ours, &described(py, &theirs.0, &theirs.1, &theirs.2)?)
}

/// What `same` compares of a patch's parts, as a list.
fn described<'py>(
    py: Python<'py>,
    coords: &Bound<'py, PyAny>,
    attrs: &Bound<'py, PyAny>,
    source: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let out = PyList::empty(py);
    out.append(coords.getattr("dims")?)?;
    for name in python!(py, "builtins", "list")?
        .call1((coords.call_method0("keys")?,))?
        .try_iter()?
    {
        let name = name?;
        let coord = coords.call_method1("get_coord", (&name,))?;
        out.append(name)?;
        for field in [
            "data_id",
            "step",
            "units",
            "dtype",
            "shape",
            "evenly_sampled",
        ] {
            out.append(coord.getattr(field)?)?;
        }
        for call in ["min", "max"] {
            out.append(coord.call_method0(call)?)?;
        }
    }
    out.append(python!(py, "dataclasses", "asdict")?.call1((source,))?)?;
    out.append(attrs.call_method0("model_dump")?)?;
    Ok(out.into_any())
}

/// Whether two values are of one type and equal, NaN alike, through dicts
/// and sequences.
fn alike(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<bool> {
    if !a.get_type().is(b.get_type()) {
        return Ok(false);
    }
    if let (Ok(a), Ok(b)) = (a.cast::<PyDict>(), b.cast::<PyDict>()) {
        if a.len() != b.len() {
            return Ok(false);
        }
        for (k, x) in a.iter() {
            match b.get_item(&k)? {
                Some(y) if alike(&x, &y)? => {}
                _ => return Ok(false),
            }
        }
        return Ok(true);
    }
    if a.is_instance_of::<PyTuple>() || a.is_instance_of::<PyList>() {
        if a.len()? != b.len()? {
            return Ok(false);
        }
        for (x, y) in a.try_iter()?.zip(b.try_iter()?) {
            if !alike(&x?, &y?)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    let nan = |x: &Bound<'_, PyAny>| x.ne(x).unwrap_or(false);
    Ok(a.eq(b).unwrap_or(false) || (nan(a) && nan(b)))
}
