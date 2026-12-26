//! A chunk's output merged from what its members' index rows state, as
//! dascore's assembler merges a plan of files (`_merge_from_index`): the
//! coordinates and attrs from the rows, the data one lazy recipe of the
//! stored windows (text read now, as dascore reads it), no member read as
//! a patch. The index holds no history, so the output states none. Where a
//! row cannot state its member, dascore loads every member as a patch
//! instead, and so does the caller; but where only the view's selections
//! keep dascore from its rows, members whose runs make them from their rows
//! merge from the rows as their patches would (`made`).

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use arrow_array::{Array, StringArray};
use dasrust_core::catalog::made::attr_columns;
use dasrust_core::catalog::replay::{Selection, row_coord};
use dasrust_core::coords::concat;
use dasrust_core::coords::index::{Span, sliced};
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::select::{Bound as End, Chosen, Indexer, select_range};
use dasrust_core::index::base::Directory;
use dasrust_core::io::kernels::own_keys;
use dasrust_core::lazy::chunk::{Kept, Stores};
use dasrust_core::lazy::columns::{Coded, Ints};
use dasrust_core::lazy::laid::Laid;
use dasrust_core::values::ids::{blake, read::derive};

use dasrust_core::lazy::rows::Rows;
use dasrust_core::lazy::source::{Layout, OnChange, Stat, Stored, grown, stat_of};
use dasrust_core::manager::CoordManager;
use dasrust_core::plan::output::{Member, Mode};
use dasrust_core::relation::defs::Bound as Edge;
use dasrust_core::relation::{AttrValues, CoordCol, Family, Kind, Relation, Resolver};
use dasrust_core::values::{CoordDType, DType, Num};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use super::chunk::{Planned, merged_coord};
use super::made::{self, Placed, Template};
use super::{Source, State};
use crate::convert::{dtype_in, numpy};
use crate::coord::Coord;
use crate::errors::Raised;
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

/// The members of an output merged as dascore merges them loaded, each
/// made from its row with its run's template, in the output's order.
struct Templated<'a> {
    template: Arc<Template>,
    rows: Vec<made::Row<'a>>,
    placed: Vec<Placed>,
    coords: Vec<CoordManager>,
}

/// Output `output` of a chunk plan merged from its members' rows, or None
/// where dascore merges it from loaded patches and the rows cannot say what
/// those patches hold; the members loaded on the way are in `learned`.
pub fn merged<'py>(
    py: Python<'py>,
    planned: &Planned,
    output: usize,
    learned: &mut Vec<Bound<'py, PyAny>>,
    backend: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let plan = &planned.plan;
    if plan.mode != Mode::Chunk || plan.members[output].len() < 2 {
        return Ok(None);
    }
    // pieces cut on other dimensions too load one at a time
    if planned.windows.as_ref().is_some_and(|w| !w.is_empty()) {
        return Ok(None);
    }
    let members: Vec<&Member> = plan
        .order_on_grid(output)
        .iter()
        .map(|&k| &plan.members[output][k])
        .collect();
    let (rel, dim) = (&*plan.rows, plan.dim.as_str());
    let Some(located) = directories(planned, &members) else {
        return Ok(None);
    };
    let (dirs, index_rows): (Vec<Arc<Directory>>, Vec<i64>) = located.into_iter().unzip();
    if !streams(rel, dim, &members) {
        return Ok(None);
    }
    let ids = crate::py::ids_enabled(py)?;
    // members the view cut merge as dascore merges them loaded
    let read = match loadable(py, planned, &members)? {
        None => return Ok(None),
        Some(true) => None,
        Some(false) => match templated(py, planned, output, ids, learned)? {
            Some(t) => Some(t),
            None => return Ok(None),
        },
    };
    if read.is_none() && !stated(rel, dim, &members, ids) {
        return Ok(None);
    }
    // a coordinate riding another dimension anywhere in an index is one the
    // rows cannot rebuild (`associated_coord_names`)
    for (k, dir) in dirs.iter().enumerate() {
        let seen = dirs[..k].iter().any(|d| Arc::ptr_eq(d, dir));
        if !seen && dir.has_riders().raised(py)? {
            return Ok(None);
        }
    }
    let mut sized = vec![];
    for (k, m) in members.iter().enumerate() {
        match size(py, planned, m, read.as_ref().map(|x| &x.coords[k]))? {
            Some(s) => sized.push(s),
            None => return Ok(None),
        }
    }
    let Some(attrs) = attrs(py, rel, &members, &planned.stamped(py), read.as_ref())? else {
        return Ok(None);
    };
    let dims: Vec<&str> = row_dims(rel, members[0].row);
    let Some(axis) = dims.iter().position(|d| *d == dim) else {
        return Ok(None);
    };
    // a float stretch's grid is the index route's to judge
    if read.is_some() && sized[0].coords[axis].num_dtype().is_float() {
        return Ok(None);
    }
    let Some(data) = data(
        py,
        (&dirs, &index_rows),
        rel,
        &members,
        &sized,
        axis,
        backend,
    )?
    else {
        return Ok(None);
    };
    let grid = match ids {
        true => stretch_held(py, planned, output, &members, &sized, axis)?,
        false => None,
    };
    let Some(coords) = coords(py, (planned, output), &dims, axis, &sized, grid)? else {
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
    let merge = planned.merge_py(py)?;
    let split = python!(py, "dasrust._borrowed", "_split_coord_merge_kwargs")?.call1((merge,))?;
    let (attr_kwargs, coord_kwargs) = (
        split.get_item(0)?.cast_into::<PyDict>()?,
        split.get_item(1)?.cast_into::<PyDict>()?,
    );
    let layout = python!(py, "dasrust._borrowed", "merge_layout")?.call1((
        dim,
        offsets,
        coord_kwargs.get_item("conflict")?,
    ))?;
    attr_kwargs.set_item("drop_attrs", PyTuple::empty(py))?;
    attr_kwargs.set_item("merge_params", &layout)?;
    let mut merged = python!(py, "dasrust._borrowed", "combine_patch_attrs")?
        .call((PyList::new(py, &attrs)?,), Some(&attr_kwargs))?;
    if ids {
        let kwargs = result_ids(py, rel, &members, &sized, &layout)?;
        merged = merged.call_method("update", (), Some(&kwargs))?;
    }
    merged = restated(py, rel, members[0].row, merged)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("data", data)?;
    kwargs.set_item("coords", coords)?;
    kwargs.set_item("attrs", merged)?;
    kwargs.set_item("dims", PyList::new(py, &dims)?)?;
    crate::patch::new_patch(&kwargs).map(Some)
}

/// The index each member's file is in, and its row there; None where a
/// member is not a row of a directory's index.
fn directories(planned: &Planned, members: &[&Member]) -> Option<Vec<(Arc<Directory>, i64)>> {
    let rows = &planned.plan.rows.rows;
    let parent = planned.parent.get();
    members
        .iter()
        .map(|m| located(parent, rows.patch_row.value(m.row)))
        .collect()
}

/// Whether a member of output `output` is a file whose size or age is no
/// longer what its row recorded (`sources_unchanged`, not strict), and
/// which has not only grown: its
/// samples are not the ones the plan numbered. Each member of an index is
/// measured on its own.
pub fn changed(py: Python<'_>, planned: &Planned, output: usize) -> PyResult<bool> {
    let r = &planned.plan.rows.rows;
    let parent = planned.parent.get();
    for m in &planned.plan.members[output] {
        let i = m.row;
        // a member of no index, in memory or another plan's, is not measured
        let Some((dir, _)) = located(parent, r.patch_row.value(i)) else {
            continue;
        };
        let stated = (r.mtime_ns.is_valid(i), r.size_bytes.is_valid(i));
        let Some(stored) = text(&r.source_path, i).filter(|_| stated == (true, true)) else {
            continue;
        };
        let path = dir.file_path(stored);
        let format = text(&r.source_format, i).unwrap_or("");
        if !holds(
            py,
            &path,
            format,
            r.mtime_ns.value(i),
            r.size_bytes.value(i),
        )? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The index row `id` of a state is, with the index: its own, or through a
/// union, its part's, where the part loads it under no selections of its
/// own.
fn located(s: &State, id: i64) -> Option<(Arc<Directory>, i64)> {
    match &s.source {
        Source::Directory(dir) => Some((dir.clone(), id)),
        Source::Union(u) => {
            let origin = u.origins.get(usize::try_from(id - 1).ok()?)?;
            let (part, rows) = u.parts.get(origin.part)?;
            let part = part.get();
            if !part.residuals.is_empty() {
                return None;
            }
            located(part, rows.rows.patch_row.value(origin.row))
        }
        _ => None,
    }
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
pub(super) fn streams(rel: &Relation, dim: &str, members: &[&Member]) -> bool {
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
/// reader and a key that names its patch; and true where each is either cut
/// by the plan with its source's own range beside it, or whole under
/// selections that only a value range on the plan's dimension makes, false
/// where the view's selections keep dascore from that. None where a member
/// is no such window.
fn loadable(py: Python<'_>, planned: &Planned, members: &[&Member]) -> PyResult<Option<bool>> {
    let (plan, rel) = (&planned.plan, &*planned.plan.rows);
    let parent = planned.parent.get();
    let mut taken: Vec<&Selection> = planned.outer.log().iter().collect();
    if !plan.raw {
        taken.extend(parent.residuals.log());
    }
    let mut whole = true;
    for r in &taken {
        let other = r.coords.iter().any(|(n, _)| **n != *plan.dim);
        whole &= !(r.samples || r.relative || other);
    }
    let mut readers: HashMap<(&str, &str), bool> = HashMap::new();
    let mut ranged = true;
    for m in members {
        let i = m.row;
        if rel.rows.resolver.value(i) != Resolver::File as u8 {
            return Ok(None);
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
            return Ok(None);
        };
        let key = text(&r.source_patch_key, i).unwrap_or("");
        let positional = !key.is_empty() && key.chars().all(|c| c.is_ascii_digit());
        if path.contains("://") || positional {
            return Ok(None);
        }
        ranged &= kept;
        let known = match readers.get(&(format, version)) {
            Some(&known) => known,
            None => {
                let known = crate::io::fiberio(py, format, version).is_ok();
                *readers.entry((format, version)).or_insert(known)
            }
        };
        if !known {
            return Ok(None);
        }
    }
    Ok(Some(ranged))
}

/// Where dascore merges members only as patches because the view's
/// selections cut some (`_with_source_range`), the members made from their
/// rows as those patches are: a directory's view cut only by value ranges,
/// stated without units, on dimensions every member has, nothing selected
/// after the plan, ids on, and every member's run one its rows are made
/// with, whose rows hash to their ids and rebuild their coordinates. A run
/// not yet decided learns from the members loaded in plan order, as the
/// patch route loads them, until it is; those are kept in `learned` for that
/// route. None where the rows cannot say.
fn templated<'a, 'py>(
    py: Python<'py>,
    planned: &'a Planned,
    output: usize,
    ids: bool,
    learned: &mut Vec<Bound<'py, PyAny>>,
) -> PyResult<Option<Templated<'a>>> {
    let (plan, parent) = (&planned.plan, planned.parent.get());
    let rel = &*plan.rows;
    let Source::Directory(dir) = &parent.source else {
        return Ok(None);
    };
    if plan.raw || !ids || !planned.outer.is_empty() {
        return Ok(None);
    }
    let in_plan = &plan.members[output];
    // each selection on a dimension every member holds, as one plain
    // value range (`_value_residuals_on` of it alone)
    for (sel, given) in parent.residuals.iter() {
        if sel.samples || sel.relative {
            return Ok(None);
        }
        for ((name, _), g) in sel.coords.iter().zip(given) {
            let held = in_plan
                .iter()
                .all(|m| row_dims(rel, m.row).contains(&&**name));
            if !held || !g.plain {
                return Ok(None);
            }
        }
    }
    // a changed file loads as the patch route loads it, member by member
    let mut rows = vec![];
    for m in in_plan {
        match super::load::made_row(py, dir, rel, m.row)? {
            Some(row) if row.holds(py)? => rows.push(row),
            _ => return Ok(None),
        }
    }
    let runs = &parent.runs;
    while learned.len() < in_plan.len() && !rows.iter().all(|r| made::decided(runs, r)) {
        let i = in_plan[learned.len()].row;
        learned.push(super::load::patch(py, parent, rel, i)?);
    }
    let Some(template) = made::kept(runs, &rows[0]) else {
        return Ok(None);
    };
    let one = |r: &made::Row<'_>| made::kept(runs, r).is_some_and(|t| Arc::ptr_eq(&t, &template));
    if !rows.iter().all(one) {
        return Ok(None);
    }
    let order = plan.order_on_grid(output);
    let mut rows: Vec<Option<made::Row<'a>>> = rows.into_iter().map(Some).collect();
    let rows: Vec<made::Row<'a>> = order.iter().filter_map(|&k| rows[k].take()).collect();
    let (mut placed, mut coords) = (vec![], vec![]);
    for row in &rows {
        let (Some(p), Some(c)) = (
            made::placed(py, &template, row)?,
            made::coords(py, runs, &template, row)?,
        ) else {
            return Ok(None);
        };
        placed.push(p);
        coords.push(c);
    }
    Ok(Some(Templated {
        template,
        rows,
        placed,
        coords,
    }))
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
pub(super) fn at_stored_unit(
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
    let recounted = python!(py, "dasrust._borrowed", "coord_at_stored_unit")?.call1((
        Coord::new(coord),
        row,
        name,
    ))?;
    Ok(match crate::public::coord_in(&recounted)? {
        Some(dasrust_core::coords::Coord::Numeric(c)) => Some(c),
        _ => None,
    })
}

/// A member's coordinates and windows from its row (`_sized_meta`): each
/// dimension's evenly sampled coordinate, and on the plan's dimension, for
/// a member the plan cuts, the samples of its source the cut selects
/// (`_trim_window`); None where the row cannot state one. With `read`, the
/// coordinates its read gives, and on another dimension the view cut, the
/// samples its row's envelope there keeps.
fn size(
    py: Python<'_>,
    planned: &Planned,
    m: &Member,
    read: Option<&CoordManager>,
) -> PyResult<Option<Sized>> {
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
        let whole = match read {
            Some(read) => read.entries.iter().find_map(|e| match &e.coord {
                dasrust_core::coords::Coord::Numeric(c) if e.name == d => Some(c.clone()),
                _ => None,
            }),
            None => row_coord(col, i, rel.defs.get(col.def.value(i)))
                .map(|c| at_stored_unit(py, col, i, d, c))
                .transpose()?
                .flatten(),
        };
        let Some(whole) = whole else {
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
        } else if read.is_some() && rel.rows.modified.value(i) {
            match (col.lo.get(i), col.hi.get(i)) {
                (Some(lo), Some(hi)) => match cut(&whole, col.family, (&lo, &hi)) {
                    Some(found) => found,
                    None => return Ok(None),
                },
                _ => (whole, (0, n as i64)),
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
/// first met, the first member's first; with `read`, as each member's read
/// gives them. None where their data units differ, however alike the
/// quantities (`units_match`): dascore's merge converts loaded members.
fn attrs<'py>(
    py: Python<'py>,
    rel: &Relation,
    members: &[&Member],
    stamped: &[String],
    read: Option<&Templated<'_>>,
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    // what a cut states on the output, not its members
    let columns: Vec<usize> = attr_columns(rel)
        .into_iter()
        .filter(|&k| !stamped.iter().any(|s| *s == *rel.attrs[k].name))
        .collect();
    // rows stating the same attrs fold as one
    let mut seen: HashMap<String, ()> = HashMap::new();
    let mut out = vec![];
    for (at, m) in members.iter().enumerate() {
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
        if seen.insert(key, ()).is_some() {
            continue;
        }
        let Some(read) = read else {
            out.push(row_attrs(py, rel, i, &columns, &side)?);
            continue;
        };
        match made::attrs(py, &read.template, &read.rows[at], &read.placed[at].ids)? {
            Some(a) => out.push(a),
            None => return Ok(None),
        }
    }
    let units_match = python!(py, "dascore.units", "units_match")?;
    let Some(first) = out.first() else {
        return Ok(None);
    };
    let units = first.getattr("data_units")?;
    for attrs in &out[1..] {
        if !units_match
            .call1((attrs.getattr("data_units")?, &units))?
            .is_truthy()?
        {
            return Ok(None);
        }
    }
    Ok(Some(out))
}

/// The attrs row `i` states, validated as dascore's base attrs.
fn row_attrs<'py>(
    py: Python<'py>,
    rel: &Relation,
    i: usize,
    columns: &[usize],
    side: &dasrust_core::relation::side::SideRow,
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
            AttrValues::Ticks(v) if v.value(i) == dasrust_core::values::NAT => continue,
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

/// The members' stored windows laid end to end along `axis`, read only
/// where their sources are still what the index measured (`_recipe`,
/// `_sources_unchanged`): one lazy recipe, whose members of one index keep
/// only their rows of it (`index_rows`), read when the array is filled, and
/// those of several, their rows' columns; or where a member holds text,
/// which the engine does not hold lazily, the array dascore's recipe reads
/// now (`Recipe.load`). A lazy member reads its file as it is when filled,
/// as dascore's merge does. None where a member's axes differ from the
/// first's, a source changed, or a file did not hold what its row states.
fn data<'py>(
    py: Python<'py>,
    (dirs, index_rows): (&[Arc<Directory>], &[i64]),
    rel: &Relation,
    members: &[&Member],
    sized: &[Sized],
    axis: usize,
    backend: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let r = &rel.rows;
    let first = row_dims(rel, members[0].row);
    let shape = |s: &Sized| -> Vec<i64> { s.spans.iter().map(|(a, z)| z - a).collect() };
    let rest = |s: &Sized| {
        let mut out = shape(s);
        out.remove(axis);
        out
    };
    let ids = texts(rel, "data_id");
    let mut dtypes: HashMap<&str, CoordDType> = HashMap::new();
    let mut checked: HashMap<&str, bool> = HashMap::new();
    let mut sources = vec![];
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
            dtypes.insert(named, dtype);
        }
        let dtype = dtypes[named].clone();
        let stored = text(&r.source_path, i).expect("a file row states its path");
        let path = dir.file_path(stored);
        let recorded = (
            r.mtime_ns.is_valid(i).then(|| r.mtime_ns.value(i)),
            r.size_bytes.is_valid(i).then(|| r.size_bytes.value(i)),
        );
        let (Some(mtime_ns), Some(size)) = recorded else {
            return Ok(None);
        };
        let fresh = match checked.get(stored) {
            Some(&fresh) => fresh,
            None => {
                let format = text(&r.source_format, i).unwrap_or("");
                let fresh = holds(py, &path, format, mtime_ns, size)?;
                checked.insert(stored, fresh);
                fresh
            }
        };
        if !fresh {
            return Ok(None);
        }
        let side = rel.side.get(r.patch_row.value(i));
        let offsets = side.data_offsets.as_deref().unwrap_or("");
        let offsets: Option<Vec<i64>> =
            offsets.split_whitespace().map(|x| x.parse().ok()).collect();
        let layout = offsets.filter(|x| !x.is_empty()).map(|offsets| Layout {
            offsets,
            chunk_rows: side.data_chunk_rows.unwrap_or(0),
        });
        let source = Stored {
            path: Arc::from(path.to_string_lossy().as_ref()),
            format: Arc::from(text(&r.source_format, i).unwrap_or("")),
            version: Arc::from(text(&r.source_version, i).unwrap_or("")),
            key: Arc::from(text(&r.source_patch_key, i).unwrap_or("")),
            origin_id: Arc::from(held(ids, i).unwrap_or("")),
            dtype,
            stat: layout.as_ref().map(|_| Stat {
                mtime_ns,
                size: size as u64,
            }),
            layout,
            on_change: OnChange::Reread,
            plain: None,
        };
        sources.push(source);
    }
    let ndim = first.len();
    // dascore's reader, and a backend's recipe through it, finds no array
    // by a key its kernel alone gives
    let own = (sources.iter()).any(|s| own_keys(&s.format, &s.version));
    if backend.is_some() && !own {
        let dtypes = sources
            .iter()
            .map(|s| crate::convert::dtype_out(py, &s.dtype))
            .collect::<PyResult<Vec<_>>>()?;
        let (dtype, casts) = cast_chain(py, dtypes)?;
        return recipe_data(py, &sources, sized, axis, &dtype, &casts, backend);
    }
    let first = sources[0].dtype.clone();
    let text = sources
        .iter()
        .any(|s| matches!(s.dtype.dtype.kind(), 'O' | 'U' | 'S'));
    // members joined take numpy's dtype of their join, in native byte order
    let native =
        !first.big_endian && !matches!(&first.dtype, DType::Opaque(o) if o.descr.starts_with('>'));
    let alike = sources.iter().all(|s| s.dtype == first) && (native || sources.len() == 1);
    let (dtype, cast) = match alike && !text {
        true => (first, Coded::same(None)),
        false => {
            // promoted a member at a time, each rounded where that chain
            // first rounds it, as dascore's streaming buffer promotes
            let each = sources
                .iter()
                .map(|s| crate::convert::dtype_out(py, &s.dtype))
                .collect::<PyResult<Vec<_>>>()?;
            let (dtype, casts) = cast_chain(py, each)?;
            if text && own {
                return Ok(None);
            }
            if text {
                return recipe_data(py, &sources, sized, axis, &dtype, &casts, None);
            }
            let via = casts
                .try_iter()?
                .map(|x| {
                    let x = x?;
                    match x.is_none() {
                        true => Ok(None),
                        false => dtype_in(&x).map(Some),
                    }
                })
                .collect::<PyResult<Vec<_>>>()?;
            (dtype_in(&dtype)?, Coded::of(via))
        }
    };
    // members of one index keep only its rows, read when filled; rows a
    // pickle carries keep their columns
    let kept = match dirs
        .iter()
        .all(|d| Arc::ptr_eq(d, &dirs[0]) && d.detached.is_none())
    {
        true => Kept::Index(Rows {
            index: dirs[0].clone(),
            len: sources.len(),
            row: Ints::of(index_rows),
            dtype: Coded::of(sources.iter().map(|s| s.dtype.clone())),
        }),
        false => Kept::Columns(Box::new(Stores::of(&sources.iter().collect::<Vec<_>>()))),
    };
    let along = |column: &dyn Fn(&Sized, usize) -> i64, a: usize| {
        Ints::of(&sized.iter().map(|s| column(s, a)).collect::<Vec<_>>())
    };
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
    // dascore's merge of no backend holds the values, read
    LazyArray::lazy(py, laid.recipe(), true).map(|a| Some(a.into_bound(py)))
}

/// The dtype members placed in order promote to, and the dtype each first
/// rounds at on the way (`_cast_chain`).
pub(super) fn cast_chain<'py>(
    py: Python<'py>,
    dtypes: Vec<Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let found = python!(py, "dasrust._borrowed", "_cast_chain")?.call1((dtypes,))?;
    let chain = found.get_item(0)?;
    Ok((chain.get_item(chain.len()? - 1)?, found.get_item(1)?))
}

/// The members' windows as a backend's recipe or read through dascore's
/// readers; None where a file did not hold the array its row states.
fn recipe_data<'py>(
    py: Python<'py>,
    sources: &[Stored],
    sized: &[Sized],
    axis: usize,
    dtype: &Bound<'py, PyAny>,
    casts: &Bound<'py, PyAny>,
    backend: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let class = python!(py, "dascore.io", "ArraySource")?;
    let mut listed = vec![];
    for (source, s) in sources.iter().zip(sized) {
        let kwargs = PyDict::new(py);
        kwargs.set_item("path", &*source.path)?;
        kwargs.set_item("format", &*source.format)?;
        kwargs.set_item("version", &*source.version)?;
        kwargs.set_item("key", &*source.key)?;
        kwargs.set_item("origin_id", &*source.origin_id)?;
        kwargs.set_item("windows", PyTuple::new(py, &s.spans)?)?;
        let shape: Vec<i64> = s.spans.iter().map(|(a, z)| z - a).collect();
        kwargs.set_item("shape", PyTuple::new(py, shape)?)?;
        kwargs.set_item("dtype", crate::convert::dtype_out(py, &source.dtype)?)?;
        kwargs.set_item("extent", PyTuple::new(py, &s.extent)?)?;
        if let Some(layout) = &source.layout {
            kwargs.set_item("offsets", PyTuple::new(py, &layout.offsets)?)?;
            kwargs.set_item("chunk_rows", layout.chunk_rows)?;
        }
        if let Some(stat) = source.stat {
            kwargs.set_item("mtime_ns", stat.mtime_ns)?;
            kwargs.set_item("size_bytes", stat.size)?;
        }
        listed.push(class.call((), Some(&kwargs))?);
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("axis", axis)?;
    kwargs.set_item("dtype", dtype)?;
    kwargs.set_item("cast_via", casts)?;
    let recipe = python!(py, "dascore.extensions", "Recipe")?.call_method(
        "from_sources",
        (listed,),
        Some(&kwargs),
    )?;
    let data = match backend {
        Some(backend) => backend.call_method1("from_recipe", (&recipe,)),
        None => recipe.call_method0("load"),
    };
    match data {
        Ok(array) => Ok(Some(array)),
        Err(e)
            if e.is_instance(
                py,
                python!(py, "dascore.exceptions", "InvalidFiberIOError")?,
            ) || e.is_instance(py, python!(py, "dascore.exceptions", "ParameterError")?) =>
        {
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

/// Whether a source still holds what the index lists of it: it is unchanged,
/// or may only have grown.
pub(super) fn holds(
    py: Python<'_>,
    path: &std::path::Path,
    format: &str,
    mtime_ns: i64,
    size: i64,
) -> PyResult<bool> {
    let then = Stat {
        mtime_ns,
        size: size as u64,
    };
    Ok(unchanged(py, path, mtime_ns, size)?
        || (size != NO_STAT && stat_of(path).is_some_and(|now| grown(format, then, now))))
}

/// Whether a source is still what the index measured (`scan_unit_stats`):
/// a file its size and age, a directory-format unit the manifest of its
/// members dascore lists.
pub(super) fn unchanged(
    py: Python<'_>,
    path: &std::path::Path,
    mtime_ns: i64,
    size: i64,
) -> PyResult<bool> {
    if mtime_ns == NO_STAT || size == NO_STAT {
        return Ok(false);
    }
    let Ok(meta) = std::fs::metadata(path) else {
        return Ok(false);
    };
    if meta.is_dir() {
        let found: (Option<i64>, Option<i64>) =
            python!(py, "dasrust._borrowed", "scan_unit_stats")?
                .call1((path,))?
                .extract()?;
        return Ok(found == (Some(mtime_ns), Some(size)));
    }
    let since = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok());
    Ok(meta.is_file()
        && since.is_some_and(|t| t.as_nanos() == mtime_ns as u128)
        && meta.len() == size as u64)
}

/// The output's coordinates: the members' along the plan's dimension
/// joined (`_get_merged_coord`), every other the first member's, which
/// the others state alike; None where one does not.
fn coords<'py>(
    py: Python<'py>,
    (planned, output): (&Planned, usize),
    dims: &[&str],
    axis: usize,
    sized: &[Sized],
    grid: Option<Bound<'py, PyAny>>,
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
    let get_manager = python!(py, "dasrust._engine", "get_coord_manager")?;
    // the merged dimension's coordinate after the others, as the merge
    // orders them (`merge_coord_managers`)
    let manager = |along: Bound<'py, PyAny>, s: &Sized| -> PyResult<Bound<'py, PyAny>> {
        let given = PyDict::new(py);
        for (k, d) in dims.iter().enumerate().filter(|(k, _)| *k != axis) {
            given.set_item(*d, Coord::new(s.coords[k].clone()))?;
        }
        given.set_item(dims[axis], along)?;
        get_manager.call1((given, PyTuple::new(py, dims)?))
    };
    let coord = |c: Arc<NumericCoord>| Ok::<_, PyErr>(Bound::new(py, Coord::new(c))?.into_any());
    // members whose files hold the stretch's grid join to it
    if let Some(grid) = grid {
        return manager(grid, first).map(Some);
    }
    let joinable: Vec<Arc<NumericCoord>> = parts.filter(|c| !c.degenerate()).collect();
    let units: Vec<_> = joinable.iter().map(|c| c.units.as_ref()).collect();
    let same_units = crate::request::same_units(py, &units)?;
    match concat::concat(&joinable, same_units) {
        Ok(joined) => manager(coord(joined)?, first).map(Some),
        // labels that do not join as segments merge by their values
        Err(_) => {
            let managers = sized
                .iter()
                .map(|s| manager(coord(s.coords[axis].clone())?, s))
                .collect::<PyResult<Vec<_>>>()?;
            let merge = planned.merge_py(py)?;
            let split =
                python!(py, "dasrust._borrowed", "_split_coord_merge_kwargs")?.call1((merge,))?;
            let kwargs = split.get_item(1)?.cast_into::<PyDict>()?;
            let down = planned.plan.descends(output);
            merged_coord(py, &planned.plan.dim, &managers, &kwargs, down).map(Some)
        }
    }
}

/// The output's grid where every member's file holds its float stretch's
/// grid over the samples it keeps (`_stretch_held`; asked only where ids
/// are on): the rows rebuild a float grid only to the last place, so where
/// each file's coordinate id confirms the grid, the members join to the
/// grid itself, as the files' own labels do when loaded as patches. None
/// at the first member it does not confirm.
fn stretch_held<'py>(
    py: Python<'py>,
    planned: &Planned,
    output: usize,
    members: &[&Member],
    sized: &[Sized],
    axis: usize,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let plan = &planned.plan;
    let spec = match &plan.stretches[output] {
        Some(s) => super::chunk::spec(py, s)?,
        None => None,
    };
    let Some(spec) = spec.filter(|s| s.is_instance_of::<PyTuple>()) else {
        return Ok(None);
    };
    if !sized[0].coords[axis].num_dtype().is_float() {
        return Ok(None);
    }
    let units = Bound::new(py, Coord::new(sized[0].coords[axis].clone()))?.getattr("units")?;
    let held = python!(py, "dasrust._borrowed", "_held_grid")?;
    let mut at = 0;
    for (m, s) in members.iter().zip(sized) {
        let col = plan.rows.coords_named(&plan.dim).find(|c| c.held(m.row));
        let id = col.and_then(|c| plan.rows.defs.get(c.def.value(m.row)).data_id());
        let (start, size) = (s.spans[axis].0, s.extent[axis]);
        if held.call1((&spec, at - start, size, &units, id))?.is_none() {
            return Ok(None);
        }
        at += s.spans[axis].1 - start;
    }
    if at != spec.get_item(6)?.extract::<i64>()? {
        return Ok(None);
    }
    python!(py, "dasrust._borrowed", "stretch_coordinate")?
        .call1((spec, units))
        .map(Some)
}

/// Whether two coordinates hold the same labels, as a dimension the merge
/// does not run along must.
fn same_coord(a: &Arc<NumericCoord>, b: &Arc<NumericCoord>) -> bool {
    Arc::ptr_eq(a, b) || dasrust_core::coords::query::equal(a, b).unwrap_or(false)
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
    let window = python!(py, "dascore.extensions", "window_data_id")?;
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
            let operation: String = python!(py, "dascore.extensions", "merge_operation")?
                .call1((layout,))?
                .extract()?;
            let inputs: Vec<&str> = parents.iter().map(String::as_str).collect();
            derive(&inputs, &operation)
        }
        false => python!(py, "uuid", "uuid4")?
            .call0()?
            .getattr("hex")?
            .extract()?,
    };
    let origin_id = blake::folded(members.iter().filter_map(|m| held(origins, m.row)));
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
