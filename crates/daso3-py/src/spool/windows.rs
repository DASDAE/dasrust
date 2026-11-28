//! `select` with explicit windows: each window's piece of each patch,
//! unjoined (dascore's `ExplicitSelectCatalog`), planned as a chunk plan
//! of one member per piece. The plan is built at once, and a failure kept
//! until the pieces are first asked for.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::Array;
use daso3_core::assemble::{self, Mode};
use daso3_core::catalog::replay::indexed_coord;
use daso3_core::catalog::view::{Memory, Spec, View};
use daso3_core::coords::Coord;
use daso3_core::plan::chunk::Conflict;
use daso3_core::plan::derived;
use daso3_core::plan::windows::{self, Dim};
use daso3_core::relation::Family;
use daso3_core::relation::defs::Bound as End;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::chunk::{Over, Planned, presented, unemptied, value_of};
use super::union::token;
use super::{Source, State, spool_of, state};
use crate::errors::dascore;

/// The explicit windows a selection's coordinates hold, parsed as dascore
/// parses them; None where it holds none.
pub fn of<'py>(
    py: Python<'py>,
    names: &super::select::Names,
    (attrs, coords): (Option<&Bound<'py, PyAny>>, Option<&Bound<'py, PyAny>>),
    kwargs: &Bound<'py, PyDict>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let looks = python!(py, "dascore.utils.explicit_ranges", "looks_explicit")?;
    // the names `_coords` tags, and the values it maps, of any mapping
    let tagged: HashSet<String> = python!(py, "dascore.utils.pd", "selector_spec_names")?
        .call1((coords,))?
        .extract()?;
    let raw = kwargs.copy()?;
    let mapping = python!(py, "collections.abc", "Mapping")?;
    if let Some(c) = coords
        && c.is_instance(mapping)?
    {
        for item in c.call_method0("items")?.try_iter()? {
            let (k, v): (Bound<'py, PyAny>, Bound<'py, PyAny>) = item?.extract()?;
            raw.set_item(k.str()?, v)?;
        }
    }
    let mut possible = false;
    for (k, v) in raw.iter() {
        let name: String = k.str()?.extract()?;
        let coordinate = tagged.contains(&name)
            || (names.coords.contains(&name) && !names.attrs.contains(&name));
        let empty = v.cast::<pyo3::types::PyList>().is_ok_and(|l| l.is_empty())
            || v.cast::<PyTuple>().is_ok_and(|t| t.is_empty());
        possible |= coordinate && !empty && looks.call1((&v,))?.is_truthy()?;
    }
    if !possible {
        return Ok(None);
    }
    let call = PyDict::new(py);
    call.set_item("_attrs", attrs)?;
    call.set_item("_coords", coords)?;
    call.set_item("kwargs", kwargs)?;
    let resolved = python!(py, "dascore.utils.pd", "resolve_selector_namespaces")?
        .call((names.attr_set(py)?, names.coord_set(py)?), Some(&call))?;
    let found = python!(py, "dascore.utils.explicit_ranges", "explicit_windows")?
        .call1((resolved.get_item(1)?,))?
        .cast_into::<PyDict>()?;
    Ok((!found.is_empty()).then_some(found))
}

/// The spool's other selectors applied, then each window's pieces.
pub fn select<'py>(
    spool: &Bound<'py, PyAny>,
    (attrs, coords): (Option<&Bound<'py, PyAny>>, Option<&Bound<'py, PyAny>>),
    (samples, relative): (bool, bool),
    kwargs: &Bound<'py, PyDict>,
    found: Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    if samples || relative {
        let msg = "Explicit ranges require samples=False and relative=False.";
        return Err(dascore(py, "ParameterError", msg));
    }
    let names: Vec<String> = found.keys().extract()?;
    let given = pyo3::types::PySet::new(py, &names)?;
    let others = python!(py, "dascore.utils.pd", "drop_selector_names")?.call1((coords, given))?;
    let rest = PyDict::new(py);
    for (k, v) in kwargs.iter() {
        if !names.contains(&k.extract::<String>()?) {
            rest.set_item(k, v)?;
        }
    }
    rest.set_item("_attrs", attrs)?;
    rest.set_item("_coords", others)?;
    let base = spool.call_method("select", (), Some(&rest))?;
    let s = state(&base)?;
    match s.get().check(py).and_then(|()| planned(py, &s, &found)) {
        Ok(out) => spool_of(&base, out),
        Err(e) => {
            let mut out = s.get().derive(py, s.get().view.spec.clone(), None);
            out.failed = Some(e.value(py).clone().into_any().unbind());
            spool_of(&base, out)
        }
    }
}

/// The open ends of a window on a dimension of this family, and its name
/// among dascore's.
fn family_name(family: Family) -> &'static str {
    match family {
        Family::Time => "datetime",
        Family::Dur => "timedelta",
        _ => "number",
    }
}

/// A bound `_absolute_bounds` gives, as the frame states it.
fn end_of(x: &Bound<'_, PyAny>, family: Family) -> PyResult<End> {
    Ok(match family {
        Family::Time | Family::Dur => {
            let unit = if family == Family::Time {
                "M8[ns]"
            } else {
                "m8[ns]"
            };
            End::Ticks(
                x.call_method1("astype", (unit,))?
                    .call_method1("astype", ("int64",))?
                    .extract()?,
            )
        }
        _ => End::Num(x.extract()?),
    })
}

/// One windowed dimension over the rows: its family checked, each window
/// put in each row's units (`_window_edges`).
pub(super) fn dim<'py>(
    py: Python<'py>,
    rel: &daso3_core::relation::Relation,
    name: &str,
    ranges: &Bound<'py, PyAny>,
) -> PyResult<Dim> {
    let rows: Vec<Bound<'py, PyAny>> = ranges
        .getattr("rows")?
        .try_iter()?
        .collect::<PyResult<_>>()?;
    let mut families = vec![];
    let mut units: Vec<String> = vec![];
    let mut unit = vec![];
    for i in 0..rel.len() {
        let held = rel
            .coords_named(name)
            .find(|c| c.held(i) && !c.lo.is_blank(i));
        unit.push(match held {
            Some(c) => {
                if !families.contains(&c.family) {
                    families.push(c.family);
                }
                let u = if c.units.is_valid(i) {
                    c.units.value(i)
                } else {
                    ""
                };
                let at = units.iter().position(|x| x == u).unwrap_or_else(|| {
                    units.push(u.to_string());
                    units.len() - 1
                });
                Some(at)
            }
            None => None,
        });
    }
    if families.len() > 1 || families.contains(&Family::Str) {
        let msg = format!(
            "Windows on {} need it to hold numbers, datetimes or timedeltas.",
            pyo3::types::PyString::new(py, name).repr()?
        );
        return Err(dascore(py, "ParameterError", msg));
    }
    let family = families.first().copied().unwrap_or(Family::Num);
    let open = python!(py, "dascore.utils.chunk_plan", "_OPEN")?.get_item(family_name(family))?;
    let (start, stop) = (open.get_item(0)?, open.get_item(1)?);
    let absolute = python!(py, "dascore.utils.chunk_plan", "_absolute_bounds")?;
    let mut ends = vec![];
    for u in units.iter() {
        let mut out = vec![];
        for r in &rows {
            let b = absolute.call1((r, &start, u.as_str(), &stop))?;
            out.push((
                end_of(&b.get_item(0)?, family)?,
                end_of(&b.get_item(1)?, family)?,
            ));
        }
        ends.push(out);
    }
    let spans = rows
        .iter()
        .map(|r| Ok(r.get_item(0)?.is_none() && r.get_item(1)?.is_none()))
        .collect::<PyResult<_>>()?;
    Ok(Dim {
        name: Arc::from(name),
        unit,
        ends,
        spans,
    })
}

/// Each piece's bounds on a coordinate, where it cuts its row.
pub(super) type Cuts = Vec<Option<(End, End)>>;

/// The dimensions a cut narrows.
pub(super) type Dims = HashSet<String>;

/// Whether row `i` holds `name` as a dimension.
fn is_dim(rel: &daso3_core::relation::Relation, i: usize, name: &str) -> bool {
    let dims = &rel.rows.dims;
    dims.is_valid(i) && dims.value(i).split(',').any(|d| d == name)
}

/// The pieces' plan over the rows `s` presents (`window_plan`).
fn planned(py: Python<'_>, s: &Bound<'_, State>, found: &Bound<'_, PyDict>) -> PyResult<State> {
    let names: Vec<String> = found.keys().extract()?;
    let (over, mut reads) = unemptied(py, s, presented(py, s, &names[0])?)?;
    let made = pieces(py, s.get(), over, &mut reads, &names, found, |_, _, _| {
        Ok(())
    })?;
    let policed = daso3_core::plan::chunk::policed(&made.cut, &made.over.cands, &names[0]);
    let plan = windows::plan(&made.cut, &names[0], &made.first, policed);
    let at = (&made.over, made.rows.as_slice());
    let trims = (names[0].as_str(), made.later(), &made.trimmed);
    layer(py, s, at, trims, made.cut.clone(), plan, Layer::default())
}

/// Each window's pieces of the rows `over` holds, cut to the samples each
/// row holds there.
pub(super) struct Pieces {
    pub over: Over,
    pub names: Vec<String>,
    pub pieces: Vec<windows::Piece>,
    /// The row each piece is cut from.
    pub rows: Vec<usize>,
    /// One row per piece, its envelope narrowed on the windowed dimensions
    /// but the first.
    pub cut: daso3_core::relation::Relation,
    /// Each piece's bounds on the first dimension, where it cuts its row.
    pub first: Cuts,
    /// The dimensions a cut narrows.
    pub trimmed: Dims,
}

impl Pieces {
    /// The windowed dimensions besides the first a piece is cut on.
    pub fn later(&self) -> Vec<String> {
        let mut out = self.names.clone();
        out.remove(0);
        out.retain(|x| self.trimmed.contains(x));
        out
    }
}

/// The windows `found` holds paired with the rows of `over` they reach,
/// `own` given the pairs before they are cut to their samples, each piece
/// then cut to what its row holds, read where the index has no grid.
pub(super) fn pieces(
    py: Python<'_>,
    s: &State,
    over: Over,
    reads: &mut super::chunk::Reads,
    names: &[String],
    found: &Bound<'_, PyDict>,
    own: impl FnOnce(&daso3_core::relation::Relation, &[Dim], &mut Vec<windows::Piece>) -> PyResult<()>,
) -> PyResult<Pieces> {
    let rel = over.rel.clone();
    if names.len() > 1 {
        for x in names {
            let off = (0..rel.len())
                .any(|i| windows::envelope(&rel, x, i).is_some() && !is_dim(&rel, i, x));
            if off {
                let msg = format!(
                    "{} is non-dimensional on some patches; window it alone.",
                    pyo3::types::PyString::new(py, x).repr()?
                );
                return Err(dascore(py, "ParameterError", msg));
            }
        }
    }
    let mut dims = vec![];
    for x in names {
        dims.push(dim(
            py,
            &rel,
            x,
            &found.get_item(x)?.expect("a parsed window"),
        )?);
    }
    let count = dims[0].spans.len();
    let mut pieces = windows::pieces(&rel, &dims, count);
    own(&rel, &dims, &mut pieces)?;
    // each cut is the samples its row holds, read where the index has no grid
    let mut coords: HashMap<(usize, usize), Option<Coord>> = HashMap::new();
    let mut selected: Vec<String> = vec![];
    for r in s.residuals.bind(py).iter() {
        for n in r.get_item(0)?.cast_into::<PyDict>()?.keys() {
            selected.push(n.extract()?);
        }
    }
    // a selection sharing no dimension with the coordinate leaves it whole
    let dims_of = |i: usize, n: &str| -> Vec<String> {
        let col = rel
            .coords_named(n)
            .find(|c| c.held(i) && c.dims.is_valid(i));
        col.map_or(vec![], |c| {
            c.dims.value(i).split(',').map(String::from).collect()
        })
    };
    let unselected = |i: usize, x: &str| {
        let on = dims_of(i, x);
        !selected
            .iter()
            .any(|n| dims_of(i, n).iter().any(|d| on.contains(d)))
    };
    let mut keep = vec![true; pieces.len()];
    for (d, x) in names.iter().enumerate() {
        for (k, p) in pieces.iter_mut().enumerate() {
            let Some((lo, hi)) = p.cuts[d].clone() else {
                continue;
            };
            let coord = match coords.get(&(d, p.row)) {
                Some(c) => c.clone(),
                None => {
                    // a file's grid of integers or ticks the index holds exactly
                    let held = (matches!(s.source, Source::Directory(_)) && unselected(p.row, x))
                        .then(|| indexed_coord(&rel, p.row, x))
                        .flatten();
                    let c = match held {
                        Some(c) => Some(Coord::Numeric(c)),
                        None => reads.coord(py, s, &rel, p.row, x)?,
                    };
                    coords.insert((d, p.row), c.clone());
                    c
                }
            };
            let Some(Coord::Numeric(coord)) = coord else {
                let path = rel
                    .rows
                    .source_path
                    .is_valid(p.row)
                    .then(|| rel.rows.source_path.value(p.row));
                let msg = format!(
                    "No {} labels in {}: coordinate metadata is unavailable.",
                    pyo3::types::PyString::new(py, x).repr()?,
                    path.into_pyobject(py)?.repr()?
                );
                return Err(dascore(py, "MissingPatchError", msg));
            };
            // the step of the coordinate as it loads, which the row may not state
            let step = coord.step.map(|n| n.as_f64());
            let labels = coord
                .labels()
                .map_err(|e| crate::errors::to_py(py, e, None))?;
            match windows::on_samples(labels, step, &lo, &hi) {
                Some(cut) => p.cuts[d] = Some(cut),
                None => keep[k] = false,
            }
        }
    }
    let pieces: Vec<_> = pieces
        .into_iter()
        .zip(keep)
        .filter(|(_, k)| *k)
        .map(|(p, _)| p)
        .collect();
    // a dimension no piece cuts keeps its identity
    let rows: Vec<usize> = pieces.iter().map(|p| p.row).collect();
    let changed = |d: usize, p: &windows::Piece| {
        p.cuts[d]
            .clone()
            .filter(|c| Some(c) != windows::envelope(&rel, &names[d], p.row).as_ref())
    };
    let mut cut = rel.take(&rows);
    let mut trimmed: HashSet<String> = HashSet::new();
    for (d, x) in names.iter().enumerate() {
        // a cut on a dimension, the plan's being its members', or on what
        // a coordinate off the dimensions rides, cuts all on it
        let is_dim = |i: usize| is_dim(&rel, i, x);
        // where it states no step, the samples it keeps are not followed
        // onto the others: they keep their ranges
        let stepped = |i: usize| {
            let step = rel
                .coords_named(x)
                .find(|c| c.held(i))
                .and_then(|c| c.step.get(i));
            step.is_some_and(|b| !matches!(b, End::Num(v) if v.is_nan()))
        };
        let mine = |p: &windows::Piece| changed(d, p).filter(|_| d > 0 || !is_dim(p.row));
        let along: Vec<_> = pieces
            .iter()
            .map(|p| mine(p).filter(|_| stepped(p.row)))
            .collect();
        let alone: Vec<_> = pieces
            .iter()
            .map(|p| mine(p).filter(|_| !stepped(p.row)))
            .collect();
        if along.iter().any(Option::is_some) {
            let (cuts, dims) = on_dimension(py, s, &rel, x, &rows, &along)?;
            for (coord, held) in cuts {
                cut = windows::narrowed(cut, &coord, &held);
            }
            trimmed.extend(dims);
        }
        if alone.iter().any(Option::is_some) {
            cut = windows::narrowed(cut, x, &alone);
            if pieces
                .iter()
                .zip(&alone)
                .any(|(p, a)| a.is_some() && is_dim(p.row))
            {
                trimmed.insert(x.clone());
            }
        }
    }
    let first = pieces.iter().map(|p| changed(0, p)).collect();
    Ok(Pieces {
        over,
        names: names.to_vec(),
        pieces,
        rows,
        cut,
        first,
        trimmed,
    })
}

/// What a layer of pieces' plan holds beyond its plan: how its members
/// merge, and what it stamps on its outputs.
#[derive(Default)]
pub(super) struct Layer {
    pub conflict: Option<Conflict>,
    pub merge: Option<Py<PyDict>>,
    pub stamps: Vec<String>,
}

/// The spool state of a plan over rows of `over`, `rel` being them as the
/// plan reads them: the dimensions besides the plan's each member is
/// trimmed to its row on, and those whose identities trims made stale.
pub(super) fn layer(
    py: Python<'_>,
    s: &Bound<'_, State>,
    (over, rows): (&Over, &[usize]),
    (name, trims, stale): (&str, Vec<String>, &Dims),
    rel: daso3_core::relation::Relation,
    plan: daso3_core::plan::chunk::Plan,
    with: Layer,
) -> PyResult<State> {
    let name = name.to_string();
    let conflict = with.conflict.unwrap_or(Conflict::Raise);
    let pick = |v: &[bool]| rows.iter().map(|&i| v[i]).collect::<Vec<_>>();
    let ranged = over.ranged.as_deref().map(pick);
    let parents = derived::Parents {
        rel: &over.index,
        rows: rows.iter().map(|&i| over.index_rows[i]).collect(),
    };
    let mut stale: HashSet<String> = stale.clone();
    stale.extend(over.trimmed(py, s.get())?);
    let outputs = derived::chunked(
        (&rel, &parents),
        &plan,
        &name,
        &stale,
        ranged.as_deref(),
        &token(),
        conflict,
    );
    let mut members = vec![vec![]; plan.outputs.len()];
    let at: HashMap<i64, usize> = plan
        .outputs
        .iter()
        .enumerate()
        .map(|(j, o)| (o.id, j))
        .collect();
    for m in plan.members {
        members[at[&m.output]].push(m);
    }
    let source = Planned {
        plan: assemble::Planned {
            mode: Mode::Chunk,
            count: None,
            conflict,
            rows: Arc::new(rel),
            dim: name,
            raw: false,
            ranged,
            origins: rows.iter().map(|&i| over.origins[i].clone()).collect(),
            restated: pick(&over.restated),
            stretches: plan.outputs.iter().map(|o| o.stretch.clone()).collect(),
            members,
        },
        parent: s.clone().unbind(),
        outer: PyTuple::empty(py).unbind(),
        merge: with.merge.unwrap_or_else(|| PyDict::new(py).unbind()),
        windows: Some(trims),
        stamps: with.stamps,
    };
    let view = View::new(Arc::new(Memory::of(outputs)), Spec::default());
    Ok(State::new(
        view,
        Source::Plan(super::Held::new(py, source)?),
        PyTuple::empty(py).unbind(),
    ))
}

/// What `cuts` cuts on the dimension `name` lies on, as each row's
/// coordinates load: by coordinate on it, each piece's ends where its row
/// is cut; and the dimensions cut.
fn on_dimension(
    py: Python<'_>,
    s: &State,
    rel: &daso3_core::relation::Relation,
    name: &str,
    rows: &[usize],
    cuts: &[Option<(End, End)>],
) -> PyResult<(Vec<(String, Cuts)>, Dims)> {
    let mut out: Vec<(String, Cuts)> = vec![];
    let mut dims = HashSet::new();
    for (k, cut) in cuts.iter().enumerate() {
        let Some((lo, hi)) = cut else {
            continue;
        };
        // a row with no coordinate riding the dimension is cut as it stands
        let rides = |c: &daso3_core::relation::CoordCol| {
            let i = rows[k];
            &*c.name != name
                && c.held(i)
                && c.dims.is_valid(i)
                && c.dims.value(i).split(',').any(|d| d == name)
        };
        let own = |c: &daso3_core::relation::CoordCol| {
            c.held(rows[k]) && c.dims.is_valid(rows[k]) && c.dims.value(rows[k]) == name
        };
        if !rel.coords.iter().any(rides) && rel.coords_named(name).any(own) {
            match out.iter_mut().find(|(n, _)| n == name) {
                Some((_, held)) => held[k] = cut.clone(),
                None => {
                    let mut held = vec![None; cuts.len()];
                    held[k] = cut.clone();
                    out.push((name.to_string(), held));
                }
            }
            dims.insert(name.to_string());
            continue;
        }
        let Some(manager) = super::chunk::read_coords(py, s, rel, rows[k], name, true)? else {
            continue;
        };
        let time = matches!(lo, End::Ticks(_)).then(|| {
            rel.coords_named(name)
                .any(|c| c.held(rows[k]) && c.family == Family::Time)
        });
        let ranges = PyDict::new(py);
        let ends = [value_of(py, lo, time)?, value_of(py, hi, time)?];
        ranges.set_item(name, PyTuple::new(py, ends)?)?;
        let selected = manager
            .call_method("select", (), Some(&ranges))?
            .get_item(0)?;
        let selected = selected.cast::<crate::manager::Manager>()?;
        let entries = &selected.get().inner.entries;
        let Some(on) = entries.iter().find(|e| e.name == name).map(|e| &e.dims) else {
            continue;
        };
        dims.extend(on.iter().cloned());
        for e in entries.iter().filter(|e| e.dims == *on) {
            let Coord::Numeric(c) = &e.coord else {
                continue;
            };
            let at = match out.iter().position(|(n, _)| *n == e.name) {
                Some(at) => at,
                None => {
                    out.push((e.name.clone(), vec![None; cuts.len()]));
                    out.len() - 1
                }
            };
            out[at].1[k] = windows::extent(c);
        }
    }
    Ok((out, dims))
}
