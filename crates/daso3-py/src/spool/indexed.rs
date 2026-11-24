//! A chunk's output merged from what its members' index rows state, as
//! dascore's assembler merges a plan of files (`_merge_from_index`): the
//! coordinates and attrs from the rows, the data one lazy recipe of the
//! stored windows, no member read as a patch. The index holds no history,
//! so the output states none. Where a row cannot state its member, dascore
//! loads every member as a patch instead, and so does the caller.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use arrow_array::{Array, StringArray};
use daso3_core::assemble::Mode;
use daso3_core::catalog::replay::row_coord;
use daso3_core::coords::concat;
use daso3_core::coords::index::{Span, sliced};
use daso3_core::coords::numeric::{CoordDType, NumericCoord};
use daso3_core::coords::select::{Bound as End, Chosen, Indexer, select_range};
use daso3_core::ids::{blake, json::Json, read::derive};
use daso3_core::index::base::Directory;
use daso3_core::lazy::chunk::{Kept, Layouts, Stats, Stores};
use daso3_core::lazy::columns::{Coded, Ints, Texts};
use daso3_core::lazy::laid::Laid;
use daso3_core::lazy::recipe::Recipe;
use daso3_core::lazy::rows::Rows;
use daso3_core::lazy::source::{Layout, OnChange, Stat};
use daso3_core::plan::chunk::Member;
use daso3_core::relation::defs::Bound as Edge;
use daso3_core::relation::{AttrValues, CoordCol, Family, Kind, Relation, Resolver};
use daso3_core::values::Num;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySet, PyTuple};

use super::chunk::{Planned, merged_coord};
use super::{Source, State};
use crate::convert::{dtype_in, numpy};
use crate::lazy::LazyArray;

/// dascore's marker of a stat nobody measured (`NO_STAT`).
const NO_STAT: i64 = i64::MIN;

/// One member as its row states it: its coordinates along its row's
/// dimensions, the samples of its stored array each keeps, and that
/// array's shape.
struct Sized {
    coords: Vec<Arc<NumericCoord>>,
    spans: Vec<(i64, i64)>,
    extent: Vec<i64>,
}

/// Output `output` of a chunk plan merged from its members' rows, or None
/// where dascore merges it from loaded patches.
pub fn merged<'py>(
    py: Python<'py>,
    planned: &Planned,
    output: usize,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let plan = &planned.plan;
    if plan.mode != Mode::Chunk || plan.members[output].len() < 2 {
        return Ok(None);
    }
    let members: Vec<&Member> = plan
        .order(output)
        .iter()
        .map(|&k| &plan.members[output][k])
        .collect();
    let (rel, dim) = (&*plan.rows, plan.dim.as_str());
    let Some(located) = directories(py, planned, &members) else {
        return Ok(None);
    };
    let (dirs, index_rows): (Vec<Arc<Directory>>, Vec<i64>) = located.into_iter().unzip();
    if !streams(rel, dim, &members) || !loadable(py, planned, &members)? {
        return Ok(None);
    }
    let ids = python!(py, "dascore.utils.identity", "ids_enabled")?
        .call0()?
        .is_truthy()?;
    if !stated(rel, dim, &members, ids) {
        return Ok(None);
    }
    // a coordinate riding another dimension anywhere in an index is one the
    // rows cannot rebuild (`associated_coord_names`)
    for (k, dir) in dirs.iter().enumerate() {
        let seen = dirs[..k].iter().any(|d| Arc::ptr_eq(d, dir));
        if !seen && dir.has_riders().map_err(|e| host(py, e))? {
            return Ok(None);
        }
    }
    let mut sized = vec![];
    for m in &members {
        match size(py, planned, m)? {
            Some(s) => sized.push(s),
            None => return Ok(None),
        }
    }
    let Some(attrs) = attrs(py, rel, &members)? else {
        return Ok(None);
    };
    let dims: Vec<&str> = row_dims(rel, members[0].row);
    let Some(axis) = dims.iter().position(|d| *d == dim) else {
        return Ok(None);
    };
    let Some(data) = recipe(py, (&dirs, &index_rows), rel, &members, &sized, axis)? else {
        return Ok(None);
    };
    let Some(coords) = coords(py, planned, &dims, axis, &sized)? else {
        return Ok(None);
    };
    let offsets: Vec<i64> = sized
        .iter()
        .scan(0, |at, s| {
            let here = *at;
            *at += s.spans[axis].1 - s.spans[axis].0;
            Some(here)
        })
        .collect();
    let merge = planned.merge.bind(py);
    let split = python!(py, "dascore.utils.patch", "_split_coord_merge_kwargs")?.call1((merge,))?;
    let (attr_kwargs, coord_kwargs) = (
        split.get_item(0)?.cast_into::<PyDict>()?,
        split.get_item(1)?.cast_into::<PyDict>()?,
    );
    let layout = python!(py, "dascore.utils.patch", "merge_layout")?.call1((
        dim,
        offsets,
        coord_kwargs.get_item("conflict")?,
    ))?;
    attr_kwargs.set_item("drop_attrs", PyTuple::empty(py))?;
    attr_kwargs.set_item("merge_params", &layout)?;
    let mut merged = python!(py, "dascore.utils.attrs", "combine_patch_attrs")?
        .call((PyList::new(py, &attrs)?,), Some(&attr_kwargs))?;
    if ids {
        let kwargs = result_ids(py, rel, &members, &sized, &layout)?;
        merged = merged.call_method("update", (), Some(&kwargs))?;
    }
    merged = restated(py, rel, members[0].row, merged)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("data", LazyArray::lazy(py, data)?)?;
    kwargs.set_item("coords", coords)?;
    kwargs.set_item("attrs", merged)?;
    kwargs.set_item("dims", PyList::new(py, &dims)?)?;
    crate::patch::new_patch(&kwargs).map(Some)
}

/// The index each member's file is in, and its row there; None where a
/// member is not a row of a directory's index.
fn directories(
    py: Python<'_>,
    planned: &Planned,
    members: &[&Member],
) -> Option<Vec<(Arc<Directory>, i64)>> {
    let rows = &planned.plan.rows.rows;
    let parent = planned.parent.get();
    members
        .iter()
        .map(|m| located(py, parent, rows.patch_row.value(m.row)))
        .collect()
}

/// The index row `id` of a state is, with the index: its own, or through a
/// union, its part's, where the part loads it under no selections of its
/// own.
fn located(py: Python<'_>, s: &State, id: i64) -> Option<(Arc<Directory>, i64)> {
    match &s.source {
        Source::Directory(dir) => Some((dir.clone(), id)),
        Source::Union(u) => {
            let origin = u.origins.get(usize::try_from(id - 1).ok()?)?;
            let (part, rows) = u.parts.get(origin.part)?;
            let part = part.get();
            if !part.residuals.bind(py).is_empty() {
                return None;
            }
            located(py, part, rows.rows.patch_row.value(origin.row))
        }
        _ => None,
    }
}

fn host(py: Python<'_>, e: daso3_core::error::Error) -> PyErr {
    crate::errors::to_py(py, e, None)
}

fn row_dims(rel: &Relation, i: usize) -> Vec<&str> {
    match rel.rows.dims.is_valid(i) {
        true => rel
            .rows
            .dims
            .value(i)
            .split(',')
            .filter(|d| !d.is_empty())
            .collect(),
        false => vec![],
    }
}

fn text(a: &StringArray, i: usize) -> Option<&str> {
    (a.is_valid(i) && !a.value(i).is_empty()).then(|| a.value(i))
}

/// Two envelope ends as a frame column counts them apart, a NaN alike.
fn same(a: &Option<Edge>, b: &Option<Edge>) -> bool {
    match (a, b) {
        (Some(Edge::Num(x)), Some(Edge::Num(y))) => x == y || (x.is_nan() && y.is_nan()),
        _ => a == b,
    }
}

/// Whether the members vary along the plan's dimension alone, each
/// stating how many samples it spans there (`_get_varying_dim`,
/// `_estimate_merge_samples`): dascore merges only those from rows.
fn streams(rel: &Relation, dim: &str, members: &[&Member]) -> bool {
    let ends = |d: &str, m: &Member| -> (Option<Edge>, Option<Edge>) {
        if d == dim {
            return (Some(m.lo.clone()), Some(m.hi.clone()));
        }
        match rel.coords_named(d).find(|c| c.held(m.row)) {
            Some(c) => (c.lo.get(m.row), c.hi.get(m.row)),
            None => (None, None),
        }
    };
    let varying: Vec<&str> = row_dims(rel, members[0].row)
        .into_iter()
        .filter(|d| {
            let first = ends(d, members[0]);
            members[1..].iter().any(|m| {
                let these = ends(d, m);
                !same(&these.0, &first.0) || !same(&these.1, &first.1)
            })
        })
        .collect();
    varying == [dim] && members.iter().all(|m| counted(m))
}

/// Whether a member's range states a count of samples: a step that
/// divides it into a finite, non-negative number.
fn counted(m: &Member) -> bool {
    let ratio = match (&m.lo, &m.hi, &m.step) {
        (Edge::Num(lo), Edge::Num(hi), Some(Edge::Num(s))) => (hi - lo) / s,
        (Edge::Ticks(lo), Edge::Ticks(hi), Some(Edge::Ticks(s))) => {
            (*hi as f64 - *lo as f64) / *s as f64
        }
        _ => return false,
    };
    ratio.is_finite() && ratio.round() + 1.0 >= 0.0
}

/// Whether each member reads as a window of a file's stored array
/// (`_can_load_member_from_index`, `_array_read_info`): a file row with a
/// reader, a key that names its patch, and either cut by the plan with its
/// source's own range beside it, or whole under selections that only a
/// value range on the plan's dimension makes.
fn loadable(py: Python<'_>, planned: &Planned, members: &[&Member]) -> PyResult<bool> {
    let (plan, rel) = (&planned.plan, &*planned.plan.rows);
    let parent = planned.parent.get();
    let mut taken: Vec<Bound<'_, PyAny>> = planned.outer.bind(py).iter().collect();
    if !plan.raw {
        taken.extend(parent.residuals.bind(py).iter());
    }
    let mut whole = true;
    for r in &taken {
        let samples = r.get_item(1)?.is_truthy()?;
        let relative = r.get_item(2)?.is_truthy()?;
        let mut names = r.get_item(0)?.cast_into::<PyDict>()?.keys().into_iter();
        let other = names.any(|n| n.extract::<String>().is_ok_and(|n| n != plan.dim));
        whole &= !(samples || relative || other);
    }
    let mut readers: HashMap<(&str, &str), bool> = HashMap::new();
    for m in members {
        let i = m.row;
        if rel.rows.resolver.value(i) != Resolver::File as u8 {
            return Ok(false);
        }
        let kept = match m.modified {
            true => plan.ranged.as_ref().is_some_and(|r| r[i]),
            false => whole && !rel.rows.modified.value(i),
        };
        let r = &rel.rows;
        let (Some(path), Some(format), Some(version)) = (
            text(&r.source_path, i),
            text(&r.source_format, i),
            text(&r.source_version, i),
        ) else {
            return Ok(false);
        };
        let key = text(&r.source_patch_key, i).unwrap_or("");
        let positional = !key.is_empty() && key.chars().all(|c| c.is_ascii_digit());
        if !kept || path.contains("://") || positional {
            return Ok(false);
        }
        let known = match readers.get(&(format, version)) {
            Some(&known) => known,
            None => {
                let known = crate::io::fiberio(py, format, version).is_ok();
                *readers.entry((format, version)).or_insert(known)
            }
        };
        if !known {
            return Ok(false);
        }
    }
    Ok(true)
}

/// A text attr column `name`, where the rows have one.
fn texts<'a>(rel: &'a Relation, name: &'a str) -> Option<&'a StringArray> {
    rel.attrs_named(name).find_map(|a| match &a.values {
        AttrValues::Str(v) => Some(v),
        _ => None,
    })
}

/// Row `i`'s value of a text attr column, where it states one.
fn held(column: Option<&StringArray>, i: usize) -> Option<&str> {
    column.and_then(|v| text(v, i))
}

/// Whether each row states what the merge needs of its member
/// (`_meta_from_index`): its origin where ids are kept, every attr, and,
/// for a member the plan cuts, the id of the array it is cut from.
fn stated(rel: &Relation, dim: &str, members: &[&Member], ids: bool) -> bool {
    let (origins, data) = (texts(rel, "origin_id"), texts(rel, "data_id"));
    let complete = &rel.rows.attrs_complete;
    members.iter().all(|m| {
        let i = m.row;
        let cut = m.modified && row_dims(rel, i).contains(&dim);
        let attrs = !complete.is_valid(i) || complete.value(i);
        // a row a trim made untrue states no id
        let named = held(data, i).is_some() && !rel.rows.forgot.value(i);
        attrs && !(ids && (held(origins, i).is_none() || (cut && !named)))
    })
}

/// A row's coordinate counted in the unit its file counts datetimes in
/// (`coord_at_stored_unit`): a row holds nanoseconds, so another unit is
/// recounted; None where the row names no unit.
fn at_stored_unit(
    py: Python<'_>,
    col: &CoordCol,
    i: usize,
    name: &str,
    coord: Arc<NumericCoord>,
) -> PyResult<Option<Arc<NumericCoord>>> {
    if !matches!(col.family, Family::Time | Family::Dur) {
        return Ok(Some(coord));
    }
    let Some(dtype) = text(&col.dtype, i) else {
        return Ok(None);
    };
    if matches!(dtype, "datetime64[ns]" | "timedelta64[ns]") {
        return Ok(Some(coord));
    }
    let row = PyDict::new(py);
    row.set_item(format!("_{name}_coord_dtype"), dtype)?;
    let recounted = python!(py, "dascore.utils.patch_assembly", "coord_at_stored_unit")?
        .call1((crate::coord::Coord::new(coord), row, name))?;
    Ok(match crate::public::coord_in(&recounted)? {
        Some(daso3_core::coords::Coord::Numeric(c)) => Some(c),
        _ => None,
    })
}

/// A member's coordinates and windows from its row (`_sized_meta`): each
/// dimension's evenly sampled coordinate, and on the plan's dimension, for
/// a member the plan cuts, the samples of its source the cut selects
/// (`_trim_window`); None where the row cannot state one.
fn size(py: Python<'_>, planned: &Planned, m: &Member) -> PyResult<Option<Sized>> {
    let (plan, i) = (&planned.plan, m.row);
    let rel = &*plan.rows;
    let mut out = Sized {
        coords: vec![],
        spans: vec![],
        extent: vec![],
    };
    for d in row_dims(rel, i) {
        let Some(col) = rel.coords_named(d).find(|c| c.held(i)) else {
            return Ok(None);
        };
        let whole = row_coord(col, i, rel.defs.get(col.def.value(i)));
        let Some(whole) = whole
            .map(|c| at_stored_unit(py, col, i, d, c))
            .transpose()?
            .flatten()
        else {
            return Ok(None);
        };
        let Ok(n) = whole.len() else {
            return Ok(None);
        };
        let (coord, span) = if d == plan.dim {
            // a range converted from the file's own units is not on its grid
            let own = text(&col.units, i);
            let converted = m
                .units
                .as_deref()
                .is_some_and(|u| own.is_some_and(|o| o != u));
            if converted || plan.restated[i] {
                return Ok(None);
            }
            match plan.window(m) {
                Some((lo, hi)) => match cut(&whole, col.family, (&lo, &hi)) {
                    Some(found) => found,
                    None => return Ok(None),
                },
                None => (whole, (0, n as i64)),
            }
        } else {
            (whole, (0, n as i64))
        };
        out.coords.push(coord);
        out.spans.push(span);
        out.extent.push(n as i64);
    }
    Ok(Some(out))
}

/// The samples of a source's coordinate a cut's bounds select, as
/// `Patch.select` keeps them; None where they keep none.
fn cut(
    whole: &Arc<NumericCoord>,
    family: Family,
    (lo, hi): (&Edge, &Edge),
) -> Option<(Arc<NumericCoord>, (i64, i64))> {
    let end = |b: &Edge| match b {
        Edge::Ticks(t) => Some(End::Value(Num::ns(*t, family == Family::Dur))),
        Edge::Num(x) => Some(End::Value(Num::PyFloat(*x))),
        Edge::Str(_) => None,
    };
    let n = whole.len().ok()?;
    let (coord, span) = match select_range(whole, (end(lo)?, end(hi)?), false, None).ok()? {
        (Chosen::Same, _) => (whole.clone(), (0, n as i64)),
        (Chosen::Index, Indexer::Slice(s)) => {
            let span = Span::of_slice(n, s.start, s.stop, s.step).ok()?;
            (sliced(whole, s).ok()?, (span.start, span.stop))
        }
        _ => return None,
    };
    (span.0 < span.1 && span.1 - span.0 == coord.len().ok()? as i64).then_some((coord, span))
}

/// The attrs each distinct row states (`_attrs_from_row`), in the order
/// first met, the first member's first; None where they state more than
/// one data unit, which dascore's merge converts loaded members to.
fn attrs<'py>(
    py: Python<'py>,
    rel: &Relation,
    members: &[&Member],
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    // what a row holds that is not an attr: envelopes, sources, structure
    let mut skip: HashSet<String> = HashSet::new();
    for c in &rel.coords {
        for end in ["min", "max", "step", "units"] {
            skip.insert(format!("{}_{end}", c.name));
        }
    }
    for set in [
        python!(py, "dascore.utils.patch_assembly", "_SOURCE_COLUMNS")?,
        python!(py, "dascore.io.index.schema", "RESERVED_ATTR_COLUMNS")?,
    ] {
        for name in set.try_iter()? {
            skip.insert(name?.extract()?);
        }
    }
    let columns: Vec<usize> = (0..rel.attrs.len())
        .filter(|&k| {
            let name = &*rel.attrs[k].name;
            !name.starts_with('_') && !skip.contains(name)
        })
        .collect();
    // rows stating the same attrs fold as one
    let mut seen: HashMap<String, ()> = HashMap::new();
    let mut out = vec![];
    for m in members {
        let i = m.row;
        let side = rel.side.get(rel.rows.patch_row.value(i));
        let mut key = String::new();
        for &k in &columns {
            let a = &rel.attrs[k];
            if a.values.is_valid(i) {
                let _ = write!(key, "{k}:");
                let _ = match &a.values {
                    AttrValues::Num(v) => write!(key, "{}", v.value(i).to_bits()),
                    AttrValues::Str(v) => write!(key, "{:?}", v.value(i)),
                    AttrValues::Bool(v) => write!(key, "{}", v.value(i)),
                    AttrValues::Ticks(v) => write!(key, "{}", v.value(i)),
                };
                key.push(';');
            }
        }
        let _ = write!(
            key,
            "|{:?}|{:?}|{:?}",
            rel.rows.dims.is_valid(i).then(|| rel.rows.dims.value(i)),
            side.attr_dtypes,
            side.attr_defaults
        );
        if seen.insert(key, ()).is_none() {
            out.push(row_attrs(py, rel, i, &columns, &side)?);
        }
    }
    let units = PySet::empty(py)?;
    for a in &out {
        units.add(a.getattr("data_units")?)?;
    }
    Ok((units.len() == 1).then_some(out))
}

/// The attrs row `i` states, validated as dascore's base attrs.
fn row_attrs<'py>(
    py: Python<'py>,
    rel: &Relation,
    i: usize,
    columns: &[usize],
    side: &daso3_core::relation::side::SideRow,
) -> PyResult<Bound<'py, PyAny>> {
    let np = numpy(py)?;
    let found = PyDict::new(py);
    for &k in columns {
        let a = &rel.attrs[k];
        if !a.values.is_valid(i) || found.contains(&*a.name)? {
            continue;
        }
        let value = match &a.values {
            AttrValues::Num(v) if v.value(i).is_nan() => continue,
            AttrValues::Num(v) => v.value(i).into_pyobject(py)?.into_any(),
            AttrValues::Str(v) if v.value(i).is_empty() => continue,
            AttrValues::Str(v) => v.value(i).into_pyobject(py)?.into_any(),
            AttrValues::Bool(v) => pyo3::types::PyBool::new(py, v.value(i))
                .to_owned()
                .into_any(),
            AttrValues::Ticks(v) if v.value(i) == daso3_core::values::NAT => continue,
            AttrValues::Ticks(v) => {
                let name = match a.kind {
                    Kind::Time => "datetime64",
                    _ => "timedelta64",
                };
                np.getattr(name)?.call1((v.value(i), "ns"))?
            }
        };
        found.set_item(&*a.name, value)?;
    }
    let loads = python!(py, "json", "loads")?;
    // numbers in the dtype the file stated them in
    if let Some(dtypes) = side.attr_dtypes.as_deref().filter(|x| !x.is_empty()) {
        let numbers = PyTuple::new(
            py,
            [
                py.get_type::<pyo3::types::PyInt>().into_any(),
                py.get_type::<pyo3::types::PyFloat>().into_any(),
                np.getattr("number")?,
            ],
        )?;
        for (name, dtype) in loads.call1((dtypes,))?.cast_into::<PyDict>()?.iter() {
            if let Some(value) = found.get_item(&name)?
                && value.is_instance(&numbers)?
            {
                let typed = np.getattr("dtype")?.call1((dtype,))?.getattr("type")?;
                found.set_item(&name, typed.call1((value,))?)?;
            }
        }
    }
    let out = PyDict::new(py);
    if let Some(defaults) = side.attr_defaults.as_deref().filter(|x| !x.is_empty()) {
        out.update(
            loads
                .call1((defaults,))?
                .cast_into::<PyDict>()?
                .as_mapping(),
        )?;
    }
    out.update(found.as_mapping())?;
    out.set_item("dims", PyTuple::new(py, row_dims(rel, i))?)?;
    python!(py, "dascore", "PatchAttrs")?.call_method1("from_dict", (out,))
}

/// The members' stored windows laid end to end along `axis` as one lazy
/// recipe, made only where their files are still what the index measured
/// (`_recipe`, `_sources_unchanged`): members of one index keep only their
/// rows of it (`index_rows`), read when the array is filled, and those of
/// several, their rows' columns. Either reads a file as it is when filled,
/// as dascore's merge does. None where a member's array is not one the
/// engine holds lazily, its axes differ from the first's, or a file changed.
fn recipe(
    py: Python<'_>,
    (dirs, index_rows): (&[Arc<Directory>], &[i64]),
    rel: &Relation,
    members: &[&Member],
    sized: &[Sized],
    axis: usize,
) -> PyResult<Option<Recipe>> {
    let r = &rel.rows;
    let first = row_dims(rel, members[0].row);
    let shape = |s: &Sized| -> Vec<i64> { s.spans.iter().map(|(a, z)| z - a).collect() };
    let rest = |s: &Sized| {
        let mut out = shape(s);
        out.remove(axis);
        out
    };
    let ids = texts(rel, "data_id");
    let mut dtypes: HashMap<&str, Option<CoordDType>> = HashMap::new();
    let mut checked: HashMap<&str, bool> = HashMap::new();
    let (mut paths, mut each) = (vec![], vec![]);
    let (mut layouts, mut stats) = (vec![], vec![]);
    // members of one index keep its rows, read when filled
    let one = dirs.iter().all(|d| Arc::ptr_eq(d, &dirs[0]));
    for ((m, s), dir) in members.iter().zip(sized).zip(dirs) {
        let i = m.row;
        if row_dims(rel, i) != first || rest(s) != rest(&sized[0]) {
            return Ok(None);
        }
        let Some(named) = text(&r.dtype, i) else {
            return Ok(None);
        };
        if !dtypes.contains_key(named) {
            let dtype = dtype_in(&numpy(py)?.getattr("dtype")?.call1((named,))?)?;
            let lazy = !matches!(dtype.dtype.kind(), 'O' | 'U' | 'S');
            dtypes.insert(named, lazy.then_some(dtype));
        }
        let Some(dtype) = dtypes[named].clone() else {
            return Ok(None);
        };
        let stored = text(&r.source_path, i).expect("a file row states its path");
        let path = dir.file_path(stored);
        let recorded = (
            r.mtime_ns.is_valid(i).then(|| r.mtime_ns.value(i)),
            r.size_bytes.is_valid(i).then(|| r.size_bytes.value(i)),
        );
        let (Some(mtime_ns), Some(size)) = recorded else {
            return Ok(None);
        };
        if !*checked
            .entry(stored)
            .or_insert_with(|| unchanged(&path, mtime_ns, size))
        {
            return Ok(None);
        }
        each.push(dtype);
        if one {
            continue;
        }
        let side = rel.side.get(r.patch_row.value(i));
        let offsets = side.data_offsets.as_deref().unwrap_or("");
        let offsets: Option<Vec<i64>> =
            offsets.split_whitespace().map(|x| x.parse().ok()).collect();
        let layout = offsets.filter(|x| !x.is_empty()).map(|offsets| Layout {
            offsets,
            chunk_rows: side.data_chunk_rows.unwrap_or(0),
        });
        stats.push(layout.as_ref().map(|_| Stat {
            mtime_ns,
            size: size as u64,
        }));
        layouts.push(layout);
        paths.push(path.to_string_lossy().into_owned());
    }
    let rows: Vec<usize> = members.iter().map(|m| m.row).collect();
    let column = |a: &StringArray| Texts::of(rows.iter().map(|&i| text(a, i).unwrap_or("")));
    let kept = match one {
        true => Kept::Index(Rows {
            index: dirs[0].clone(),
            len: members.len(),
            row: Ints::of(index_rows),
            dtype: Coded::of(each.iter().cloned()),
        }),
        false => Kept::Columns(Box::new(Stores {
            len: members.len(),
            path: Texts::of(paths.iter().map(String::as_str)),
            format: column(&r.source_format),
            version: column(&r.source_version),
            key: column(&r.source_patch_key),
            origin_id: Texts::of(rows.iter().map(|&i| held(ids, i).unwrap_or(""))),
            dtype: Coded::of(each.iter().cloned()),
            layouts: Layouts::of(layouts.iter().map(Option::as_ref)),
            stats: Stats::of(stats.into_iter()),
            on_change: Coded::same(OnChange::Reread),
            plain: vec![],
        })),
    };
    let ndim = first.len();
    let along = |column: &dyn Fn(&Sized, usize) -> i64, a: usize| {
        Ints::of(&sized.iter().map(|s| column(s, a)).collect::<Vec<_>>())
    };
    let (dtype, cast) = cast_chain(py, &each)?;
    let laid = Laid {
        axis,
        widths: shape(&sized[0]),
        lengths: sized
            .iter()
            .map(|s| s.spans[axis].1 - s.spans[axis].0)
            .collect(),
        start: (0..ndim).map(|a| along(&|s, a| s.spans[a].0, a)).collect(),
        extent: (0..ndim).map(|a| along(&|s, a| s.extent[a], a)).collect(),
        source: Ints::Affine { start: 0, step: 1 },
        cast,
        kept,
        dtype,
    };
    Ok(Some(laid.recipe()))
}

/// The dtype members of these dtypes join at, and each one's cast: none
/// where they agree, else each promoted a member at a time, rounded where
/// that chain first rounds it, as dascore's streaming buffer promotes
/// (`_cast_chain`).
fn cast_chain(
    py: Python<'_>,
    each: &[CoordDType],
) -> PyResult<(CoordDType, Coded<Option<CoordDType>>)> {
    if each.iter().all(|d| *d == each[0]) {
        return Ok((each[0].clone(), Coded::same(None)));
    }
    let given = each
        .iter()
        .map(|d| crate::convert::dtype_out(py, d))
        .collect::<PyResult<Vec<_>>>()?;
    let found = python!(py, "dascore.utils.patch_assembly", "_cast_chain")?.call1((given,))?;
    let chain = found.get_item(0)?;
    let dtype = dtype_in(&chain.get_item(chain.len()? - 1)?)?;
    let via = found
        .get_item(1)?
        .try_iter()?
        .map(|x| {
            let x = x?;
            match x.is_none() {
                true => Ok(None),
                false => dtype_in(&x).map(Some),
            }
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok((dtype, Coded::of(via)))
}

/// Whether a file is still the size and age the index measured
/// (`scan_unit_stats`); a directory's own stat does not say.
fn unchanged(path: &std::path::Path, mtime_ns: i64, size: i64) -> bool {
    if mtime_ns == NO_STAT || size == NO_STAT {
        return false;
    }
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    let since = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok());
    meta.is_file()
        && since.is_some_and(|t| t.as_nanos() == mtime_ns as u128)
        && meta.len() == size as u64
}

/// The output's coordinates: the members' along the plan's dimension
/// joined (`_get_merged_coord`), every other the first member's, which
/// the others state alike; None where one does not.
fn coords<'py>(
    py: Python<'py>,
    planned: &Planned,
    dims: &[&str],
    axis: usize,
    sized: &[Sized],
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let first = &sized[0];
    for s in &sized[1..] {
        for (k, coord) in s.coords.iter().enumerate() {
            if k != axis && !same_coord(coord, &first.coords[k]) {
                return Ok(None);
            }
        }
    }
    let parts = sized.iter().map(|s| s.coords[axis].clone());
    let get_manager = python!(py, "daso3._engine", "get_coord_manager")?;
    let manager = |along: Arc<NumericCoord>, s: &Sized| -> PyResult<Bound<'py, PyAny>> {
        let given = PyDict::new(py);
        for (k, d) in dims.iter().enumerate() {
            let coord = if k == axis {
                along.clone()
            } else {
                s.coords[k].clone()
            };
            given.set_item(*d, crate::coord::Coord::new(coord))?;
        }
        get_manager.call1((given, PyTuple::new(py, dims)?))
    };
    let joinable: Vec<Arc<NumericCoord>> = parts.filter(|c| !c.degenerate()).collect();
    match concat::concat(&joinable) {
        Ok(joined) => manager(joined, first).map(Some),
        // labels that do not join as segments merge by their values
        Err(_) => {
            let managers = sized
                .iter()
                .map(|s| manager(s.coords[axis].clone(), s))
                .collect::<PyResult<Vec<_>>>()?;
            let merge = planned.merge.bind(py);
            let split =
                python!(py, "dascore.utils.patch", "_split_coord_merge_kwargs")?.call1((merge,))?;
            let kwargs = split.get_item(1)?.cast_into::<PyDict>()?;
            merged_coord(py, &planned.plan.dim, &managers, &kwargs).map(Some)
        }
    }
}

/// Whether two coordinates hold the same labels, as a dimension the merge
/// does not run along must.
fn same_coord(a: &Arc<NumericCoord>, b: &Arc<NumericCoord>) -> bool {
    Arc::ptr_eq(a, b) || daso3_core::coords::query::equal(a, b).unwrap_or(false)
}

/// The ids of the merge (`result_ids`): its data derived from each
/// member's, a cut member's the window of its array it keeps, laid out as
/// the merge lays them; its origin the members' folded.
fn result_ids<'py>(
    py: Python<'py>,
    rel: &Relation,
    members: &[&Member],
    sized: &[Sized],
    layout: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let (stored, origins) = (texts(rel, "data_id"), texts(rel, "origin_id"));
    let window = python!(py, "dascore.utils.identity", "window_data_id")?;
    let mut parents: Vec<String> = vec![];
    for (m, s) in members.iter().zip(sized) {
        let base = held(stored, m.row).unwrap_or("");
        let whole = s.spans.iter().zip(&s.extent).all(|(w, &n)| *w == (0, n));
        parents.push(match whole || base.is_empty() {
            true => base.to_string(),
            false => window
                .call1((base, s.spans.clone(), s.extent.clone()))?
                .extract()?,
        });
    }
    let data_id = match parents.iter().all(|p| !p.is_empty()) {
        true => {
            let operation: String = python!(py, "dascore.utils.identity", "merge_operation")?
                .call1((layout,))?
                .extract()?;
            let inputs: Vec<&str> = parents.iter().map(String::as_str).collect();
            derive(&inputs, &operation)
        }
        false => python!(py, "dascore.utils.identity", "new_id")?
            .call0()?
            .extract()?,
    };
    // the distinct origins in the order first met
    let mut distinct: Vec<&str> = vec![];
    for m in members {
        if let Some(o) = held(origins, m.row)
            && !distinct.contains(&o)
        {
            distinct.push(o);
        }
    }
    let origin_id = match distinct[..] {
        [] => String::new(),
        [one] => one.to_string(),
        _ => blake::h(
            "origin-fold",
            Json::List(distinct.iter().map(|x| Json::str(*x)).collect()),
        ),
    };
    let out = PyDict::new(py);
    out.set_item("origin_id", origin_id)?;
    out.set_item("data_id", data_id)?;
    Ok(out)
}

/// The merged attrs with the defaults the first member's attrs class
/// declares restated where the merge dropped them (`_assemble`).
fn restated<'py>(
    py: Python<'py>,
    rel: &Relation,
    i: usize,
    attrs: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let side = rel.side.get(rel.rows.patch_row.value(i));
    let Some(defaults) = side.attr_defaults.as_deref().filter(|x| !x.is_empty()) else {
        return Ok(attrs);
    };
    let defaults = python!(py, "json", "loads")?
        .call1((defaults,))?
        .cast_into::<PyDict>()?;
    let present = attrs.call_method0("model_dump")?;
    let missing = PyDict::new(py);
    for (k, v) in defaults.iter() {
        if !present.contains(&k)? {
            missing.set_item(k, v)?;
        }
    }
    if missing.is_empty() {
        return Ok(attrs);
    }
    attrs.call_method("update", (), Some(&missing))
}
