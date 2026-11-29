//! A file row's patch made from what its index row states, as its file's
//! read makes it, opening nothing. The row states the values: attrs,
//! coordinates, ids, the data's dtype and layout. What it does not state
//! (the attrs class, the coordinates' order and steps' types, a one-patch
//! file's key, each attr's Python type) the reader's code path sets, so it
//! is taken from the first row of a run read from its file: a run is the
//! rows of a base alike in all that picks a path. The run's second row read
//! from its file is made from its row too, and the two compared; a run
//! whose rows differ, or whose first read warned or dropped attrs its class
//! does not hold, reads every row from its file. A later row is made where its
//! file's stat is still the row's, its coordinates rebuild from their defs,
//! and the run's key hashed with its place gives the row's ids.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use arrow_array::Array;
use daso3_core::catalog::replay::row_coord;
use daso3_core::coords::Coord;
use daso3_core::coords::run::Run;
use daso3_core::io::kernels::found::Named;
use daso3_core::lazy::source::{Layout, Stat};
use daso3_core::manager::{CoordManager, Entry};
use daso3_core::pool::locked;
use daso3_core::relation::side::SideRow;
use daso3_core::relation::{AttrValues, Kind, Relation};
use daso3_core::values::ids::read::Ids;
use daso3_core::values::{Num, NumTy};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PyTuple};

use crate::io::{row, stamp};
use crate::manager::Manager;

/// The runs of a base, by key.
#[derive(Default)]
pub struct Runs(Mutex<HashMap<String, Made>>);

/// What a run's rows are made with.
#[derive(Clone)]
enum Made {
    /// A template from the first row's read (that row's id), which another
    /// row's read checks.
    Learned(Arc<Template>, i64),
    /// A template the second row's read confirmed: its rows are made.
    Kept(Arc<Template>),
    /// Its rows read their files.
    File,
}

/// What a run's rows do not state, as its first row's read gave it.
pub struct Template {
    class: Py<PyAny>,
    /// Each coordinate in the read's order, the dims it lies on, and its
    /// step's type as the read holds it.
    coords: Vec<(String, Vec<String>, Option<NumTy>)>,
    /// The read's key, where the rows store none.
    key: String,
    /// Each attr's type in the read.
    types: HashMap<String, Py<PyAny>>,
}

/// The formats whose reads say what their rows cannot: DASDAE's class,
/// history, ids and key are its file's; TDMS, GDR and SEG-Y warn of a file's
/// header disagreeing with itself on every read.
const FROM_FILES: [&str; 4] = ["DASDAE", "TDMS", "GDR_DAS", "segy"];

/// What an index row states of its file's patch, for a run.
pub struct Row<'a> {
    rel: &'a Relation,
    i: usize,
    path: PathBuf,
    shown: String,
    reader: (&'a str, &'a str),
    key: &'a str,
    stat: Stat,
    side: SideRow,
    /// The decode's `max_shift`.
    max_shift: f64,
    /// The attr columns the row states, by position.
    attrs: Vec<usize>,
    run: String,
}

impl<'a> Row<'a> {
    /// Row `i` of a base's relation, the file at `path` read as `reader`
    /// with `key`; None where a read of it is never made from its row:
    /// `FROM_FILES`', hive folders' (their attrs stand over the file's), or
    /// attrs the row leaves out.
    pub fn of(
        py: Python<'_>,
        rel: &'a Relation,
        i: usize,
        (path, shown): (PathBuf, String),
        reader: (&'a str, &'a str),
        key: &'a str,
        max_shift: f64,
    ) -> PyResult<Option<Row<'a>>> {
        let r = &rel.rows;
        let side = rel.side.get(r.patch_row.value(i));
        let complete = !r.attrs_complete.is_valid(i) || r.attrs_complete.value(i);
        let stated = r.mtime_ns.is_valid(i) && r.size_bytes.is_valid(i);
        let hive = side.path_attrs.as_deref().is_some_and(|a| !a.is_empty());
        let file_only = FROM_FILES.iter().any(|f| reader.0.eq_ignore_ascii_case(f));
        if file_only || !complete || !stated || hive {
            return Ok(None);
        }
        let stat = Stat {
            mtime_ns: r.mtime_ns.value(i),
            size: r.size_bytes.value(i) as u64,
        };
        let attrs: Vec<usize> = attr_columns(py, rel)?
            .into_iter()
            .filter(|&k| rel.attrs[k].values.is_valid(i))
            .collect();
        let text = |a| text_at(a, i);
        let positional = !key.is_empty() && key.chars().all(|c| c.is_ascii_digit());
        let mut run = String::new();
        let _ = write!(
            run,
            "{}\0{}\0{}\0{}\0{:?}\0{:?}\0{}\0{}",
            reader.0,
            reader.1,
            text(&r.dims),
            text(&r.dtype),
            side.attr_dtypes,
            side.attr_defaults,
            if key.is_empty() {
                0
            } else {
                1 + positional as u8
            },
            side.data_offsets.is_some(),
        );
        // a step, which can pick a reader's path (a sparse channel map)
        for c in rel.coords.iter().filter(|c| c.held(i)) {
            let exact = c.exact.is_valid(i) && c.exact.value(i);
            let (dims, dtype, units) = (text(&c.dims), text(&c.dtype), text(&c.units));
            let step = &rel.defs.get(c.def.value(i)).step;
            let _ = write!(
                run,
                "\0{}|{dims}|{:?}|{dtype}|{units}|{exact}|{step:?}",
                c.name, c.family
            );
        }
        for &k in &attrs {
            let _ = write!(run, "\0{}|{:?}", rel.attrs[k].name, rel.attrs[k].kind);
        }
        Ok(Some(Row {
            rel,
            i,
            path,
            shown,
            reader,
            key,
            stat,
            side,
            max_shift,
            attrs,
            run,
        }))
    }

    /// Whether the row's file is still what its row measured (the stat
    /// check, as the fill makes it).
    pub fn unchanged(&self, py: Python<'_>) -> PyResult<bool> {
        let (mtime_ns, size) = (self.stat.mtime_ns, self.stat.size as i64);
        super::indexed::unchanged(py, &self.path, mtime_ns, size)
    }

    /// The row's id in its base.
    fn id(&self) -> i64 {
        self.rel.rows.patch_row.value(self.i)
    }

    /// The row's text attr `name`, where it states one.
    fn text(&self, name: &str) -> Option<&'a str> {
        let (rel, i): (&'a Relation, usize) = (self.rel, self.i);
        let named = rel.attrs.iter().filter(|a| &*a.name == name);
        named.into_iter().find_map(|a| match &a.values {
            AttrValues::Str(v) if v.is_valid(i) && !v.value(i).is_empty() => Some(v.value(i)),
            _ => None,
        })
    }
}

/// Row `i`'s text, empty where null.
fn text_at(a: &arrow_array::StringArray, i: usize) -> &str {
    if a.is_valid(i) { a.value(i) } else { "" }
}

/// The attr columns a row's patch holds: not envelopes, sources or
/// structure (`_attrs_from_row`).
pub(super) fn attr_columns(py: Python<'_>, rel: &Relation) -> PyResult<Vec<usize>> {
    static SKIPPED: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let skipped = match SKIPPED.get() {
        Some(s) => s,
        None => {
            let mut names = vec![];
            for set in [
                python!(py, "dascore.utils.patch_assembly", "_SOURCE_COLUMNS")?,
                python!(py, "dascore.io.index.schema", "RESERVED_ATTR_COLUMNS")?,
            ] {
                for name in set.try_iter()? {
                    names.push(name?.extract()?);
                }
            }
            SKIPPED.get_or_init(|| names)
        }
    };
    let envelope = |name: &str| {
        ["_min", "_max", "_step", "_units"].iter().any(|end| {
            name.strip_suffix(end)
                .is_some_and(|c| rel.coords.iter().any(|x| &*x.name == c))
        })
    };
    Ok((0..rel.attrs.len())
        .filter(|&k| {
            let name = &*rel.attrs[k].name;
            !name.starts_with('_') && !envelope(name) && !skipped.iter().any(|s| s == name)
        })
        .collect())
}

impl Runs {
    fn get(&self, run: &str) -> Option<Made> {
        locked(&self.0).get(run).cloned()
    }

    fn set(&self, run: &str, to: Made) {
        locked(&self.0).insert(run.to_string(), to);
    }
}

/// Whether a row's run is decided: its rows made, or read from their files.
pub fn decided(runs: &Runs, row: &Row<'_>) -> bool {
    matches!(runs.get(&row.run), Some(Made::Kept(_) | Made::File))
}

/// The template a row's run is made with, where it is kept.
pub fn kept(runs: &Runs, row: &Row<'_>) -> Option<Arc<Template>> {
    match runs.get(&row.run) {
        Some(Made::Kept(t)) => Some(t),
        _ => None,
    }
}

/// The patch of a row whose run is kept, made from its row and cut to
/// `trim` as its read is; None where its file is read.
pub fn patch<'py>(
    py: Python<'py>,
    runs: &Runs,
    row: &Row<'_>,
    trim: &Bound<'py, PyDict>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(Made::Kept(template)) = runs.get(&row.run) else {
        return Ok(None);
    };
    if !row.unchanged(py)? {
        return Ok(None);
    }
    match row::under(py, row.max_shift, || parts(py, &template, row, trim))? {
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
    let next = match runs.get(&row.run) {
        None => match template(py, row, read, found)? {
            Some(t) => Made::Learned(Arc::new(t), row.id()),
            None => Made::File,
        },
        Some(Made::Learned(t, first)) if first != row.id() => {
            match row::under(py, row.max_shift, || parts(py, &t, row, trim))? {
                Some(made) if same(py, &made, read)? => Made::Kept(t),
                _ => Made::File,
            }
        }
        Some(_) => return Ok(()),
    };
    runs.set(&row.run, next);
    Ok(())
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
    let mut coords = vec![];
    for e in &manager.get().inner.entries {
        let Coord::Numeric(c) = &e.coord else {
            return Ok(None);
        };
        if e.dims.len() != 1 {
            return Ok(None);
        }
        coords.push((e.name.clone(), e.dims.clone(), c.step.map(Num::ty)));
    }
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
    let stated: Vec<&str> = row.attrs.iter().map(|&k| &*row.rel.attrs[k].name).collect();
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
        coords,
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
    let ids_on = python!(py, "dascore.utils.identity", "ids_enabled")?
        .call0()?
        .is_truthy()?;
    let Ok(io) = crate::io::fiberio(py, row.reader.0, row.reader.1) else {
        return Ok(None);
    };
    if !ids_on || !crate::io::kernel_io(&io)? {
        return Ok(None);
    }
    let reader: (String, String) = (
        io.getattr("name")?.extract()?,
        io.getattr("version")?.extract()?,
    );
    // the read's key and ordinal for its ids, and its source's key
    let (key, at, source_key) = match row.key {
        "" => (t.key.as_str(), 0, t.key.as_str()),
        k if k.chars().all(|c| c.is_ascii_digit()) => ("", k.parse().unwrap_or(0), k),
        k => (k, 0, k),
    };
    let Ok(canonical) = std::fs::canonicalize(&row.path) else {
        return Ok(None);
    };
    let place = stamp::Place {
        path: canonical.to_string_lossy().into_owned(),
        stat: row.stat,
    };
    let snap = crate::io::ingest::snap_names(&crate::io::eligible::default_snap(&io)?)?;
    let at = (at, (&snap, &snap), row.max_shift);
    let named = (reader.0.as_str(), reader.1.as_str());
    let ids = stamp::ids(&place, named, key, &stamp::Stated::default(), at);
    let stated = (row.text("origin_id"), row.text("data_id"));
    if stated != (Some(ids.origin_id.as_str()), Some(ids.data_id.as_str())) {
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
    t: &Template,
    row: &Row<'_>,
    trim: &Bound<'py, PyDict>,
) -> PyResult<Option<[Bound<'py, PyAny>; 3]>> {
    let Some(placed) = placed(py, t, row)? else {
        return Ok(None);
    };
    let Some(manager) = coords(py, t, row)? else {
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
    let r = &row.rel.rows;
    let dtype = r.dtype.is_valid(row.i).then(|| r.dtype.value(row.i));
    let dtype = crate::convert::numpy(py)?
        .getattr("dtype")?
        .call1((dtype,))?;
    let layout = row.side.data_offsets.as_deref().map(|text| {
        let offsets = text
            .split_whitespace()
            .filter_map(|x| x.parse().ok())
            .collect();
        let chunk_rows = row.side.data_chunk_rows.unwrap_or(0);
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
        (row.stat, reader),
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
pub fn coords(py: Python<'_>, t: &Template, row: &Row<'_>) -> PyResult<Option<CoordManager>> {
    let (rel, i) = (row.rel, row.i);
    let held = rel.coords.iter().filter(|c| c.held(i)).count();
    if held != t.coords.len() {
        return Ok(None);
    }
    let mut entries = vec![];
    for (name, dims, step) in &t.coords {
        let Some(col) = rel.coords_named(name).find(|c| c.held(i)) else {
            return Ok(None);
        };
        if !col.dims.is_valid(i) || col.dims.value(i) != dims.join(",") {
            return Ok(None);
        }
        let def = rel.defs.get(col.def.value(i));
        let Some(coord) = row_coord(col, i, def) else {
            return Ok(None);
        };
        let Some(coord) = super::indexed::at_stored_unit(py, col, i, name, coord)? else {
            return Ok(None);
        };
        // a float's labels rebuild only from its grid's own terms
        let float = coord.num_dtype().is_float();
        if float
            && !matches!((def.float_grid(), coord.runs()), (Some(g), [Run::Float(r)]) if g.same(r))
        {
            return Ok(None);
        }
        // the step's type as the reader holds it, which the row does not say
        let coord = match (*step, coord.step.map(Num::ty)) {
            (Some(like), Some(own)) if like == own => coord,
            (Some(like), Some(_)) => match coord.stepped_as(like) {
                Some(c) => Arc::new(c),
                None => return Ok(None),
            },
            (None, None) => coord,
            _ => return Ok(None),
        };
        entries.push(Entry {
            name: name.clone(),
            dims: dims.clone(),
            coord: Coord::Numeric(coord),
        });
    }
    let r = &rel.rows;
    let dims: Vec<String> = match r.dims.is_valid(i) {
        true => r.dims.value(i).split(',').map(String::from).collect(),
        false => return Ok(None),
    };
    Ok(CoordManager::new(dims, entries, false).ok())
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
    for &k in &row.attrs {
        let a = &row.rel.attrs[k];
        if out.contains(&*a.name)? {
            continue;
        }
        let Some(kind) = t.types.get(&*a.name) else {
            return Ok(None);
        };
        let i = row.i;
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
