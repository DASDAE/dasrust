//! `select` with explicit windows: each window's piece of each patch,
//! unjoined (dascore's `ExplicitSelectCatalog`), planned as a chunk plan
//! of one member per piece. The plan is built at once, and a failure kept
//! until the pieces are first asked for.

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::Array;
use dasrust_core::assemble::collapse::on_segments;
use dasrust_core::assemble::{self, Merge};
use dasrust_core::catalog::residual::Residuals;
use dasrust_core::catalog::view::{Memory, Spec, View};
use dasrust_core::plan::along::Origin;
use dasrust_core::plan::derived;
use dasrust_core::plan::output::{Conflict, Mode};
use dasrust_core::plan::pieces;
use dasrust_core::plan::windows::{self, Dim};
use dasrust_core::relation::Family;
use dasrust_core::relation::defs::Bound as End;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::chunk::{Over, Planned, presented, read_coord};
use super::report::PyUnits;
use super::union::token;
use super::{Source, State, spool_of, state};
use crate::errors::{Raised, dascore, host};

/// The explicit windows a selection's coordinates hold, parsed as dascore
/// parses them; None where it holds none.
pub fn of<'py>(
    py: Python<'py>,
    names: &super::select::Names,
    (attrs, coords): (Option<&Bound<'py, PyAny>>, Option<&Bound<'py, PyAny>>),
    kwargs: &Bound<'py, PyDict>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let looks = python!(py, "dasrust._borrowed", "looks_explicit")?;
    // the names `_coords` tags, and the values it maps, of any mapping
    let tagged: HashSet<String> = python!(py, "dascore.extensions", "selector_spec_names")?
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
    let resolved = python!(py, "dascore.extensions", "resolve_selector_namespaces")?
        .call((names.attr_set(py)?, names.coord_set(py)?), Some(&call))?;
    let found = parsed(&resolved.get_item(1)?.cast_into::<PyDict>()?)?;
    Ok((!found.is_empty()).then_some(found))
}

/// The explicit windows among coordinate selectors, malformed ones refused.
pub fn parsed<'py>(coords: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    let py = coords.py();
    let ranges = PyDict::new(py);
    for (k, v) in coords.iter() {
        if !super::labels::names_labels(&v)? {
            ranges.set_item(k, v)?;
        }
    }
    let found = python!(py, "dasrust._borrowed", "explicit_windows")?.call1((ranges,))?;
    Ok(found.cast_into::<PyDict>()?)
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
    let others =
        python!(py, "dascore.extensions", "drop_selector_names")?.call1((coords, given))?;
    let rest = PyDict::new(py);
    for (k, v) in kwargs.iter() {
        if !names.contains(&k.extract::<String>()?) {
            rest.set_item(k, v)?;
        }
    }
    rest.set_item("_attrs", attrs)?;
    rest.set_item("_coords", others)?;
    let base = super::labels::cut(&spool.call_method("select", (), Some(&rest))?)?;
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
    rel: &dasrust_core::relation::Relation,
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
    let open = python!(py, "dasrust._borrowed", "_OPEN")?.get_item(family_name(family))?;
    let (start, stop) = (open.get_item(0)?, open.get_item(1)?);
    let absolute = python!(py, "dasrust._borrowed", "_absolute_bounds")?;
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

/// The dimensions a cut narrows.
pub(super) type Dims = HashSet<String>;

/// The pieces' plan over the rows `s` presents (`window_plan`).
fn planned(py: Python<'_>, s: &Bound<'_, State>, found: &Bound<'_, PyDict>) -> PyResult<State> {
    let names: Vec<String> = found.keys().extract()?;
    let mut over = presented(py, s, &names[0])?;
    let kept: Vec<bool> = over
        .rel
        .rows
        .emptied
        .iter()
        .map(|x| x != Some(true))
        .collect();
    over.keep(&kept);
    let made = pieces(py, s.get(), over, &names, found, |_, _, _| Ok(()))?;
    let (over, made) = (made.over, made.cut);
    let policed = dasrust_core::plan::police::policed(&over.columns, &names[0]);
    let origins = vec![Origin::Source; made.rows.len()];
    let plan = windows::plan(&made.rel, (&names[0], &origins), &made.first, policed);
    let at = (&over, made.rows.as_slice());
    let trims = (names[0].as_str(), made.later(), &made.trimmed);
    layer(py, s, at, trims, made.rel, plan, Layer::default())
}

/// Each window's pieces of the rows `over` holds, cut to the samples each
/// row holds there.
pub(super) struct Pieces {
    pub over: Over,
    pub cut: pieces::Cut,
}

/// The windows `found` holds paired with the rows of `over` they reach,
/// `own` given the pairs before they are cut to their samples, each piece
/// then cut to what its row holds (`pieces::cut`), read where the index has
/// no grid.
pub(super) fn pieces(
    py: Python<'_>,
    s: &State,
    over: Over,
    names: &[String],
    found: &Bound<'_, PyDict>,
    own: impl FnOnce(
        &dasrust_core::relation::Relation,
        &[Dim],
        &mut Vec<windows::Piece>,
    ) -> PyResult<()>,
) -> PyResult<Pieces> {
    let rel = over.rel.clone();
    pieces::dimensional(&rel, names).raised(py)?;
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
    let selected = over.trimmed(s.residuals(py)?);
    // the segments of a row stand together, and load the same labels
    let mut last = None;
    let mut read = |row: usize, name: &str| {
        let at = (rel.rows.patch_row.value(row), name.to_string());
        match &last {
            Some((held, found)) if at == *held => Ok(Option::clone(found)),
            _ => {
                let found = read_coord(py, s, &over, row, name).map_err(host)?;
                last = Some((at, found.clone()));
                Ok(found)
            }
        }
    };
    let host = (&mut read as pieces::Read<'_>, &mut PyUnits { py } as _);
    let made = pieces::cut(&rel, names, cut, &selected, host);
    let made = made.raised(py)?;
    Ok(Pieces { over, cut: made })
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
    rel: dasrust_core::relation::Relation,
    plan: dasrust_core::plan::output::Plan,
    with: Layer,
) -> PyResult<State> {
    let name = name.to_string();
    let conflict = with.conflict.unwrap_or(Conflict::Raise);
    let pick = |v: &[bool]| rows.iter().map(|&i| v[i]).collect::<Vec<_>>();
    let ranged = over.ranged.as_deref().map(pick);
    let origins: Vec<_> = rows.iter().map(|&i| over.origins[i].clone()).collect();
    let parents = derived::Parents {
        rel: &over.index,
        rows: rows.iter().map(|&i| over.index_rows[i]).collect(),
    };
    let mut stale: HashSet<String> = stale.clone();
    stale.extend(over.trimmed(s.get().residuals(py)?));
    let kept = ranged.as_deref();
    let outputs = derived::outputs(
        (
            &on_segments(&rel, &name, &origins, kept.filter(|_| over.raw)),
            &parents,
        ),
        &plan,
        &name,
        (&stale, &stale),
        kept,
        &token(),
        conflict,
    )
    .raised(py)?;
    let members = plan.members_by_output();
    let source = Planned {
        plan: assemble::Planned {
            mode: Mode::Chunk,
            count: None,
            conflict,
            rows: Arc::new(rel),
            dim: name,
            raw: over.raw,
            ranged,
            origins,
            restated: pick(&over.restated),
            stretches: plan.outputs.iter().map(|o| o.stretch.clone()).collect(),
            members,
            left_unstepped: false,
            left_moved: false,
        },
        parent: over.parent.clone_ref(py),
        outer: over.outer.clone(),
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
