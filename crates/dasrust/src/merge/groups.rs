//! The groups of a merge: the members that join where their labels along the
//! dimension line up. Each is planned as a spool of it alone, so that no
//! patch decides anything about members it can never join, and the plans are
//! put together as one of all.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use dasrust_core::assemble::over::Over;
use dasrust_core::error::{Error as CoreError, Kind};
use dasrust_core::plan::cells::{Key, distinct, frame_columns, values};
use dasrust_core::plan::framing::group_names;
use dasrust_core::plan::output::{Member, Output, Plan};
use dasrust_core::plan::police::policed;
use dasrust_core::relation::coords::Envelope;
use dasrust_core::relation::defs::{Bound, Def};
use dasrust_core::relation::{CoordCol, Family, Relation};
use dasrust_core::values::DType;
use dasrust_core::values::text::py_repr;

use super::plan::KINDS;
use crate::coords::of_bytes;
use crate::error::{Error, Result};
use crate::spool::{Held, Spool, Texts};

/// The rows of a merge along `dim`, group by group, the groups in the order
/// of their first rows: a group's are alike in what `names` part members by,
/// in their dimensions, and in the labels of each dimension but `dim`. Those
/// that lack the dimension, which `on_missing_dim` refuses or leaves out,
/// come first, as one. `stale` names the dimensions a selection cuts. No rows
/// hold no names to judge `names` by, and have no groups.
pub(super) fn groups(
    over: &Over<()>,
    parent: &Spool,
    (dim, names): (&str, Option<&[String]>),
    stale: &[String],
) -> Result<Vec<Vec<usize>>> {
    let rel = &over.working;
    if rel.is_empty() {
        return Ok(vec![]);
    }
    let columns = frame_columns(rel, &over.cands);
    let texts: Vec<String> = (names.iter().copied().flatten())
        .filter(|name| of_text(&over.rel, name))
        .cloned()
        .collect();
    // a name of neither kind is refused as no column
    let attrs = names.map(|names| {
        let attr = |name: &&String| columns.contains(name) || !texts.contains(name);
        names.iter().filter(attr).cloned().collect::<Vec<_>>()
    });
    let mut keys = vec![values(rel, "dims", false)];
    for name in group_names(attrs.as_deref(), &KINDS.map(String::from), &columns)? {
        keys.push(values(rel, &name, false));
    }
    if !texts.is_empty() {
        keys.push(told_apart(over, parent, (dim, &texts), stale)?);
    }
    for (c, col) in rel
        .coords
        .iter()
        .enumerate()
        .filter(|(_, c)| *c.name != *dim)
    {
        let across = |i: usize| col.held(i) && rel.has_dim(i, &col.name);
        if (0..rel.len()).any(across) {
            let labels = |i| across(i).then(|| rel.identity(c, i)).flatten();
            let key = |i| labels(i).map_or(Key::Missing, Key::Str);
            keys.push((0..rel.len()).map(key).collect());
        }
    }
    let mut out: BTreeMap<Option<usize>, Vec<usize>> = BTreeMap::new();
    for (i, code) in distinct(&keys, rel.len()).1.into_iter().enumerate() {
        let stated = |c: &CoordCol| c.held(i) && !c.lo.is_blank(i) && !c.hi.is_blank(i);
        let along = rel.has_dim(i, dim) && rel.coords_named(dim).any(stated);
        out.entry(along.then_some(code)).or_default().push(i);
    }
    Ok(out.into_values().collect())
}

/// The rows to plan along `dim`, those that hold the same one label of
/// another dimension all as the first of them does. A range of one label
/// states a step too, which says nothing of it, but would part it from the
/// label alone (#76).
pub(super) fn lone_labels(rel: &Arc<Relation>, dim: &str) -> Arc<Relation> {
    let mut out = rel.clone();
    for (c, col) in rel.coords.iter().enumerate() {
        let across = |&i: &usize| *col.name != *dim && col.held(i) && rel.has_dim(i, &col.name);
        let mut alone: HashMap<u32, Option<Arc<str>>> = HashMap::new();
        for i in (0..rel.len()).filter(across) {
            let def = col.def.value(i);
            let label = || without_step(col, i, rel.defs.get(def));
            alone.entry(def).or_insert_with(label);
        }
        if alone.values().all(Option::is_none) {
            continue;
        }
        let (mut firsts, mut codes, mut ends) = (HashMap::new(), vec![], vec![]);
        for i in (0..rel.len()).filter(across) {
            let label = alone[&col.def.value(i)].clone();
            let Some(label) = label.or_else(|| rel.identity(c, i)) else {
                continue;
            };
            let first: usize = *firsts.entry(label).or_insert(i);
            if col.def.value(first) != col.def.value(i) {
                codes.push((i, col.def.value(first)));
                let (lo, hi, step) = (col.lo.get(first), col.hi.get(first), col.step.get(first));
                ends.push((i, Envelope { lo, hi, step }));
            }
        }
        let col = &mut Arc::make_mut(&mut out).coords[c];
        col.recode(&codes);
        col.restate(&ends);
    }
    out
}

/// What identifies the one label of a range without the range's step; None
/// for any other coordinate.
fn without_step(col: &CoordCol, i: usize, def: &Def) -> Option<Arc<str>> {
    let label = (col.lo.get(i)).filter(|lo| col.hi.get(i).as_ref() == Some(lo))?;
    // (a step of 0 is of several labels alike)
    (col.step.get(i)).filter(|step| ![Bound::Num(0.0), Bound::Ticks(0)].contains(step))?;
    let dtype = DType::named(def.dtype.as_deref()?)?;
    let label = label.number(col.family, None, false)?.cast(dtype.num_ty()?);
    let coord = of_bytes(dtype, label.array_bytes()?.1, &[1], def.units.as_deref()).ok()?;
    Some(format!("fp:{}", coord.numeric()?.id().ok()?).into())
}

/// Whether some row holds text of a coordinate's name, or a range a plan
/// forgot, whose members tell.
fn of_text(rel: &Relation, name: &str) -> bool {
    let text = |c: &CoordCol, i| c.held(i) && (c.family == Family::Str || c.lo.is_null(i));
    rel.coords_named(name)
        .any(|c| (0..rel.len()).any(|i| text(c, i)))
}

/// The plans of the groups, each beside its rows, as one plan of all the
/// rows: the stretches in the order of their first labels, each with its
/// outputs in its own.
pub(super) fn together(over: &Over<()>, dim: &str, plans: Vec<(Vec<usize>, Plan)>) -> Plan {
    let rel = &over.working;
    // labels of several families are in no order, so each goes by itself
    let families = rel.families(dim, &(0..rel.len()).collect::<Vec<_>>());
    let mut order = vec![];
    for (g, (_, plan)) in plans.iter().enumerate() {
        for (j, (output, (low, row))) in plan.outputs.iter().zip(&plan.places).enumerate() {
            let family = families.iter().position(|f| *f == output.family);
            order.push(((family, low, row), g, j));
        }
    }
    order.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    let mut out = Plan {
        policed: policed(rel, &over.cands, dim),
        ..Plan::default()
    };
    let mut fed: Vec<Vec<Vec<Member>>> = plans.iter().map(|p| p.1.members_by_output()).collect();
    let carried: Vec<Vec<Option<usize>>> = (plans.iter())
        .map(|(_, plan)| {
            let own = |c| plan.policed.iter().position(|held| held == c);
            out.policed.iter().map(own).collect()
        })
        .collect();
    for (_, g, j) in order {
        let (rows, plan) = &plans[g];
        let (id, output) = (out.outputs.len() as i64, &plan.outputs[j]);
        // (a column that no row of the group states is carried)
        let carries = |k: &Option<usize>| k.is_none_or(|k| output.carried[k]);
        out.outputs.push(Output {
            id,
            first: rows[output.first],
            carried: carried[g].iter().map(carries).collect(),
            ..output.clone()
        });
        let members = std::mem::take(&mut fed[g][j]).into_iter();
        out.members.extend(members.map(|m| Member {
            output: id,
            row: rows[m.row],
            ..m
        }));
    }
    out
}

/// A row's labels of a text coordinate; None where it holds none.
type Labels = Option<Arc<[Box<[u8]>]>>;

/// The rows of a merge along `dim` told apart by the labels of these text
/// coordinates, all of a row's as one, those holding none together.
fn told_apart(
    over: &Over<()>,
    parent: &Spool,
    (dim, names): (&str, &[String]),
    stale: &[String],
) -> Result<Vec<Key>> {
    let rel = &over.rel;
    let along =
        |col: &CoordCol, i: usize| col.held(i) && col.dims.value(i).split(',').any(|d| d == dim);
    let mut coords: Vec<(&str, Vec<&CoordCol>)> = vec![];
    for name in names {
        let cols: Vec<&CoordCol> = rel.coords_named(name).collect();
        if (cols.iter()).any(|c| (0..rel.len()).any(|i| along(c, i))) {
            return Err(ungrouped(name, &format!("lies along {}", py_repr(dim))));
        }
        coords.push((name, cols));
    }
    // the members of a collapse's rows are cut by where each lies in its
    // output
    let apart = if over.raw { stale } else { &[] };
    let mut texts = Texts::of(parent, rel, apart);
    let mut codes = HashMap::new();
    let mut out = vec![];
    for i in 0..rel.len() {
        let mut key: Vec<Labels> = vec![];
        // (one without the dimension is refused or left out, by its policy)
        let merged = rel.coords_named(dim).any(|c| c.held(i));
        for (name, cols) in coords.iter().filter(|_| merged) {
            key.push(match texts.get((name, cols), i)? {
                Held::None => None,
                Held::One(label) => Some([label.as_bytes().into()].into()),
                Held::Text(text) => Some(text.labels.clone()),
                Held::Numbers => return Err(ungrouped(name, "holds no text")),
            });
        }
        let next = codes.len() as i64;
        out.push(Key::Ticks(*codes.entry(key).or_insert(next), false));
    }
    Ok(out)
}

/// The refusal of a coordinate no merge groups by.
fn ungrouped(name: &str, why: &str) -> Error {
    let message = format!(
        "Cannot group by the coordinate {}, which {why}.",
        py_repr(name)
    );
    CoreError::text(Kind::InvalidSpoolQuery, message).into()
}
