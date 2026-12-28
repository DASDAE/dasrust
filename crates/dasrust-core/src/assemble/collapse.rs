//! A plan's members as the rows a re-plan of its dimension plans over
//! (`planned.collapse_working_df`): each its source row with the
//! dimension's envelope its window, in the units the plan states it in,
//! restricted to the outputs a view presents and its selections replayed.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::{Array, BooleanArray, Float64Array, Int64Array, StringArray};

use super::Planned;
use crate::catalog::replay::{Selection, unclipped};
use crate::catalog::view::{Memory, Spec, View};
use crate::error::Result;
use crate::plan::along::Origin;
use crate::plan::output::Member;
use crate::plan::planner::OnGrid;
use crate::relation::defs::{Bound, Def, RunRow, Terms};
use crate::relation::{Bounds, CoordCol, Family, Relation};

/// The rows a re-plan of a plan's dimension plans over, and what is known
/// of each: per row, where its samples count from; whether its envelope is
/// in units the plan restated; and, where the plan tracks it, whether it
/// keeps its source's own range.
pub struct Members {
    pub rel: Arc<Relation>,
    pub cands: Arc<Relation>,
    pub origins: Vec<Origin>,
    pub restated: Vec<bool>,
    pub ranged: Option<Vec<bool>>,
    /// Each row's output in the plan, which states its runs.
    pub outputs: Vec<usize>,
}

/// The members of the outputs `presented` holds, in plan order, each
/// trimmed to its window, with a view's selection `log` replayed onto them.
pub fn members(plan: &Planned, presented: &Relation, log: &[Selection]) -> Result<Members> {
    let present: HashSet<i64> = presented.rows.patch_row.values().iter().copied().collect();
    let mut picked: Vec<usize> = vec![];
    let mut windows: Vec<&Member> = vec![];
    let mut outputs: Vec<usize> = vec![];
    for (output, held) in plan.members.iter().enumerate() {
        if !present.contains(&(output as i64 + 1)) {
            continue;
        }
        for m in held {
            picked.push(m.row);
            windows.push(m);
            outputs.push(output);
        }
    }
    let (mut members, moved) = trimmed(plan.rows.take(&picked), &plan.dim, &windows);
    let own = picked.iter().map(|&i| plan.restated[i]);
    let restated: Vec<bool> = own.zip(moved).map(|(own, moved)| own || moved).collect();
    // a frame of members is ordered as it stands, which says where each
    // row the selections keep came from
    members.rows.ordinal = Int64Array::from_iter_values(0..members.len() as i64);
    let view = View::new(Arc::new(Memory::of(members)), Spec::default());
    let cands = view.ordered()?;
    let origin_of = |k: usize| {
        let own = windows[k].segment.as_ref();
        own.unwrap_or(&plan.origins[picked[k]])
    };
    let rel = match log {
        [] => cands.clone(),
        _ => Arc::new(replayed(&cands, &plan.dim, origin_of, log)),
    };
    let at: Vec<usize> = (0..rel.len())
        .map(|j| rel.rows.ordinal.value(j) as usize)
        .collect();
    let from: Vec<usize> = at.iter().map(|&k| picked[k]).collect();
    let restated: Vec<bool> = at.iter().map(|&k| restated[k]).collect();
    let ranged: Option<Vec<bool>> = plan
        .ranged
        .as_ref()
        .map(|r| from.iter().map(|&i| r[i]).collect());
    // a source's range places the samples where it states a step; else a
    // member cut from a segment counts from the segment's first label
    let origins = (0..rel.len())
        .map(|j| {
            let mut held = rel.coords_named(&plan.dim).filter(|c| c.held(j));
            let stepped = (held.next()).is_some_and(|c| rel.defs.get(c.def.value(j)).exact);
            match (
                &windows[at[j]].segment,
                ranged.as_ref().is_some_and(|r| r[j]),
            ) {
                (_, true) if stepped => Origin::Source,
                (Some(o), _) => o.clone(),
                (None, _) => plan.origins[from[j]].clone(),
            }
        })
        .collect();
    Ok(Members {
        outputs: at.iter().map(|&k| outputs[k]).collect(),
        rel,
        cands,
        origins,
        restated,
        ranged,
    })
}

/// The grid of the segment a member was cut from and that segment's ends,
/// where its source states another grid, or none.
fn segment_of(own: &Def, origin: &Origin) -> Option<(OnGrid, (i64, i64))> {
    let Origin::Label(Bound::Ticks(first), Some(grid)) = origin else {
        return None;
    };
    let stated = own.terms.map(|(num, den, _)| (num, den));
    if stated == Some((grid.num, grid.den)) {
        return None;
    }
    let span = i128::from(grid.count - 1) * i128::from(grid.num).abs();
    let last = (span + i128::from(grid.first_phase())) / i128::from(grid.den);
    let last = i64::try_from(i128::from(*first) + last).ok()?;
    Some((OnGrid::of(grid, *first)?, (*first, last)))
}

/// The definition `own` with the labels of one grid in place of its own.
fn on_grid(own: &Def, grid: Terms, (lo, hi): (i64, i64), step: Option<Bound>) -> Def {
    Def {
        len: Some(grid.count),
        exact: true,
        min: Some(Bound::Ticks(lo)),
        max: Some(Bound::Ticks(hi)),
        step,
        terms: Some((grid.num, grid.den, grid.phase)),
        run_count: Some(1),
        runs: vec![],
        ..own.clone()
    }
}

/// The rows of a collapse with those keeping their source's range on the
/// segments they were cut from, where these were read: the riders of a
/// member are described by what its window keeps of its segment
/// (`_trim_to_member_windows`).
pub fn on_segments<'a>(
    rel: &'a Relation,
    name: &str,
    origins: &[Origin],
    ranged: Option<&[bool]>,
) -> Cow<'a, Relation> {
    let Some(ranged) = ranged else {
        return Cow::Borrowed(rel);
    };
    let mut out = Cow::Borrowed(rel);
    let named = |(_, c): &(usize, &CoordCol)| &*c.name == name;
    for (at, col) in rel.coords.iter().enumerate().filter(named) {
        let mut told = vec![];
        for j in (0..rel.len()).filter(|&j| ranged[j] && rel.rows.modified.value(j) && col.held(j))
        {
            let own = rel.defs.get(col.def.value(j));
            if let Some((grid, (lo, hi))) = segment_of(own, &origins[j]) {
                let part = grid.part(lo.into(), hi.into());
                let def = on_grid(own, part, (lo, hi), col.step.get(j));
                told.push((j, Arc::make_mut(&mut out.to_mut().defs).own(def)));
            }
        }
        if !told.is_empty() {
            out.to_mut().coords[at].recode(&told);
        }
    }
    out
}

/// The members with a view's selections replayed onto them, each on the
/// grid of its segment where its source states another, or none, as where a
/// selection thinned it (`_with_segment_grids`).
fn replayed<'a>(
    cands: &Relation,
    name: &str,
    origin: impl Fn(usize) -> &'a Origin,
    log: &[Selection],
) -> Relation {
    let mut rel = cands.clone();
    let mut defs = rel.defs.clone();
    let mut was: HashMap<(Family, i64), u32> = HashMap::new();
    for col in rel.coords.iter_mut().filter(|c| &*c.name == name) {
        let mut told = vec![];
        for j in (0..cands.len()).filter(|&j| col.held(j)) {
            let own = defs.get(col.def.value(j));
            let member = cands.rows.ordinal.value(j);
            let (Some(Bound::Ticks(lo)), Some(Bound::Ticks(hi))) = (col.lo.get(j), col.hi.get(j))
            else {
                continue;
            };
            let Some((grid, _)) = segment_of(own, origin(member as usize)) else {
                continue;
            };
            let def = on_grid(
                own,
                grid.part(lo.into(), hi.into()),
                (lo, hi),
                col.step.get(j),
            );
            was.insert((col.family, member), col.def.value(j));
            told.push((j, Arc::make_mut(&mut defs).own(def)));
        }
        col.recode(&told);
    }
    rel.defs = defs;
    let mut out = unclipped(rel, log);
    if was.is_empty() {
        return out;
    }
    // a member still loads by its source's labels
    let from = out.rows.ordinal.values().iter().enumerate();
    for col in out.coords.iter_mut().filter(|c| &*c.name == name) {
        let own = |(j, k): (usize, &i64)| {
            let code = was.get(&(col.family, *k))?;
            col.held(j).then_some((j, *code))
        };
        let told: Vec<(usize, u32)> = from.clone().filter_map(own).collect();
        col.recode(&told);
    }
    out
}

/// The member rows `rows` (one per member, in member order) with the
/// dimension's envelope and step each window's and marked where a window
/// cut it. A row whose source spells the dimension in other units than
/// the plan states the window in takes the plan's units; which rows did
/// is returned, as their source's labels no longer place the window.
pub fn trimmed(mut rel: Relation, name: &str, windows: &[&Member]) -> (Relation, Vec<bool>) {
    let n = rel.len();
    let modified: Vec<bool> = (0..n)
        .map(|k| rel.rows.modified.value(k) || windows[k].modified)
        .collect();
    rel.rows.modified = BooleanArray::from(modified);
    let mut restated = vec![false; n];
    for col in rel.coords.iter_mut().filter(|c| &*c.name == name) {
        let held = |k: usize| col.held(k);
        // a row stating no ends has none to restate
        let stated = |k: usize| held(k) && !col.lo.is_blank(k);
        let pick = |b: &Bounds, end: fn(&Member) -> Option<&Bound>| -> Bounds {
            match b {
                Bounds::Num(a) => Bounds::Num(Float64Array::from_iter((0..n).map(|k| {
                    match end(windows[k]) {
                        Some(Bound::Num(x)) if stated(k) => Some(*x),
                        _ => a.is_valid(k).then(|| a.value(k)),
                    }
                }))),
                Bounds::Ticks(a) => {
                    Bounds::Ticks(Int64Array::from_iter((0..n).map(|k| {
                        match end(windows[k]) {
                            Some(Bound::Ticks(x)) if stated(k) => Some(*x),
                            _ => a.is_valid(k).then(|| a.value(k)),
                        }
                    })))
                }
                other => other.clone(),
            }
        };
        let own = |k: usize| col.units.is_valid(k).then(|| col.units.value(k));
        let moved: Vec<bool> = (0..n)
            .map(|k| {
                held(k)
                    && windows[k]
                        .units
                        .as_deref()
                        .is_some_and(|u| own(k).is_some_and(|o| o != u))
            })
            .collect();
        let lo = pick(&col.lo, |m| Some(&m.lo));
        let hi = pick(&col.hi, |m| Some(&m.hi));
        // a segment of a row's runs keeps its run's step
        let step = pick(&col.step, |m| m.step.as_ref());
        let units: StringArray = (0..n)
            .map(|k| {
                if moved[k] {
                    windows[k].units.as_deref()
                } else {
                    own(k)
                }
            })
            .collect();
        // whole numbers that other units put between two are floats
        let between = |k: usize| {
            let mut told = [&lo, &hi, &step].into_iter().filter_map(|b| b.get(k));
            told.any(|b| matches!(b, Bound::Num(x) if x.fract().abs() > 0.0))
        };
        let ints = |d: &str| d.starts_with("int") || d.starts_with("uint");
        let dtype: StringArray = (0..n)
            .map(|k| {
                let own = col.dtype.is_valid(k).then(|| col.dtype.value(k));
                own.map(|d| match moved[k] && ints(d) && between(k) {
                    true => "float64",
                    false => d,
                })
            })
            .collect();
        col.lo = lo;
        col.hi = hi;
        col.step = step;
        col.units = units;
        col.dtype = dtype;
        for (k, m) in moved.into_iter().enumerate() {
            restated[k] |= m;
        }
    }
    (rel, restated)
}

/// The rows as planning numbers them: by position, as a frame of members
/// carries no row ids of its own (`_ensure_patch_row`).
pub fn numbered(rel: &Relation) -> Relation {
    let mut out = rel.clone();
    out.rows.patch_row = Int64Array::from_iter_values(0..rel.len() as i64);
    out
}

/// The rows listing along `name` the runs they reach of the outputs holding
/// them, each at its row of `index` (None where it is gone): a re-plan cuts
/// a member where its output's seams are, a concatenation's segments say, or
/// a chunk's not at all, nor one stating a step, which is one segment.
pub fn with_output_runs(
    mut rel: Relation,
    name: &str,
    (index, rows): (&Relation, &[Option<usize>]),
) -> Relation {
    let mut defs = rel.defs.clone();
    for col in rel.coords.iter_mut().filter(|c| &*c.name == name) {
        let mut told = vec![];
        for j in (0..rows.len()).filter(|&j| col.held(j)) {
            let own = defs.get(col.def.value(j));
            let output = rows[j].and_then(|k| {
                let c = index.coords_named(name).find(|c| c.held(k))?;
                Some(index.defs.get(c.def.value(k)))
            });
            let ends = col.lo.get(j).zip(col.hi.get(j));
            let reached = |r: &&RunRow| ends.as_ref().is_some_and(|(lo, hi)| r.reaches(lo, hi));
            let all = output.map_or(&[][..], |d| &d.runs);
            let one = !all.is_empty() && !col.step.is_blank(j);
            let reached = all.iter().filter(|_| !one).filter(reached);
            let runs: Vec<RunRow> = reached.cloned().collect();
            let run_count = output.and_then(|d| d.run_count).filter(|_| !one);
            if own.runs != runs || own.run_count.unwrap_or(1) != run_count.unwrap_or(1) {
                let mut def = own.clone();
                (def.runs, def.run_count) = (runs, run_count);
                told.push((j, Arc::make_mut(&mut defs).own(def)));
            }
        }
        col.recode(&told);
    }
    rel.defs = defs;
    rel
}
