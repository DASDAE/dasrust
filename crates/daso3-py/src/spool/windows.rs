//! `select` with explicit windows: each window's piece of each patch,
//! unjoined (dascore's `ExplicitSelectCatalog`), planned as a chunk plan
//! of one member per piece. The plan is built at once, and a failure kept
//! until the pieces are first asked for.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::Array;
use daso3_core::assemble::{self, Merge, Mode};
use daso3_core::catalog::residual::Residuals;
use daso3_core::catalog::view::{Memory, Spec, View};
use daso3_core::coords::Coord;
use daso3_core::error::Result as CoreResult;
use daso3_core::plan::chunk::Conflict;
use daso3_core::plan::derived;
use daso3_core::plan::pieces::{self, PiecesHost, Selected};
use daso3_core::plan::windows::{self, Dim};
use daso3_core::relation::Family;
use daso3_core::relation::defs::Bound as End;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::chunk::{Over, Planned, presented, unemptied, value_of};
use super::union::token;
use super::{Source, State, spool_of, state};
use crate::errors::{dascore, host, to_py};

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
pub(super) type Cuts = pieces::Cuts;

/// The dimensions a cut narrows.
pub(super) type Dims = HashSet<String>;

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
/// then cut to what its row holds (`pieces::cut`), read where the index has
/// no grid.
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
    pieces::dimensional(&rel, names).map_err(|e| to_py(py, e, None))?;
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
    let mut cut = windows::pieces(&rel, &dims, count);
    own(&rel, &dims, &mut cut)?;
    let selected: Vec<&str> = s.residuals.names().collect();
    let files = matches!(s.source, Source::Directory(_));
    let mut sources = Sources {
        py,
        s,
        rel: &rel,
        reads,
    };
    let made = pieces::cut(&rel, names, cut, (&selected, files), &mut sources);
    let made = made.map_err(|e| to_py(py, e, None))?;
    Ok(Pieces {
        over,
        names: names.to_vec(),
        pieces: made.pieces,
        rows: made.rows,
        cut: made.cut,
        first: made.first,
        trimmed: made.trimmed,
    })
}

/// The sources a cut reads labels from where the index holds no grid of
/// them, through the spool the rows load from.
struct Sources<'a, 'py> {
    py: Python<'py>,
    s: &'a State,
    rel: &'a daso3_core::relation::Relation,
    reads: &'a mut super::chunk::Reads,
}

impl PiecesHost for Sources<'_, '_> {
    fn coord(&mut self, row: usize, name: &str) -> CoreResult<Option<Coord>> {
        self.reads
            .coord(self.py, self.s, self.rel, row, name)
            .map_err(host)
    }

    fn riders(
        &mut self,
        row: usize,
        name: &str,
        ends: (&End, &End),
    ) -> CoreResult<Option<Selected>> {
        self.selected(row, name, ends).map_err(host)
    }
}

impl Sources<'_, '_> {
    /// Row `row`'s coordinates as it loads, selected on `name` to the ends
    /// given; None where it holds no `name`.
    fn selected(
        &self,
        row: usize,
        name: &str,
        (lo, hi): (&End, &End),
    ) -> PyResult<Option<Selected>> {
        let py = self.py;
        let Some(manager) = super::chunk::read_coords(py, self.s, self.rel, row, name, true)?
        else {
            return Ok(None);
        };
        let time = matches!(lo, End::Ticks(_)).then(|| {
            self.rel
                .coords_named(name)
                .any(|c| c.held(row) && c.family == Family::Time)
        });
        let ranges = PyDict::new(py);
        let ends = [value_of(py, lo, time)?, value_of(py, hi, time)?];
        ranges.set_item(name, PyTuple::new(py, ends)?)?;
        let selected = manager
            .call_method("select", (), Some(&ranges))?
            .get_item(0)?;
        let selected = selected.cast::<crate::manager::Manager>()?;
        let entries = selected.get().inner.entries.iter();
        let held = entries.map(|e| (e.name.clone(), e.dims.clone(), e.coord.clone()));
        Ok(Some(held.collect()))
    }
}

/// What a layer of pieces' plan holds beyond its plan: how its members
/// merge, and what it stamps on its outputs.
#[derive(Default)]
pub(super) struct Layer {
    pub conflict: Option<Conflict>,
    pub merge: Option<Merge>,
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
    stale.extend(over.trimmed(&s.get().residuals));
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
        outer: Residuals::default(),
        merge: with.merge,
        windows: Some(trims),
        stamps: with.stamps,
        held: Default::default(),
    };
    let view = View::new(Arc::new(Memory::of(outputs)), Spec::default());
    Ok(State::new(
        view,
        Source::Plan(super::Held::new(py, source)?),
        Residuals::default(),
    ))
}
