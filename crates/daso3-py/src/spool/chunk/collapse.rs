//! The rows a plan plans over: the presented rows, or, where it re-plans
//! a plan's own dimension, that plan's members (`collapse_working_df`).

use std::collections::HashMap;
use std::sync::Arc;

use daso3_core::assemble::{Mode, collapse};
use daso3_core::plan::along::Origin;
use daso3_core::plan::chunk::Conflict;
use daso3_core::plan::derived;
use daso3_core::relation::Relation;
use daso3_core::relation::defs::RunRow;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::reads::Reads;
use super::report::enveloped;
use super::union::{trimmed, trimmed_by};
use super::{Source, State};
use crate::errors::to_py;

/// What a plan along a dimension plans over and its members load through.
pub struct Over {
    pub rel: Arc<Relation>,
    pub cands: Arc<Relation>,
    pub(super) parent: Py<State>,
    /// The selections members take after their parent loads them.
    pub(super) outer: Py<PyTuple>,
    /// The rows are a collapsed plan's members.
    pub(super) raw: bool,
    /// Per row of `rel`: where planning counts its samples from.
    pub starts: Vec<Origin>,
    pub ranged: Option<Vec<bool>>,
    /// Per row of `rel`: as a member, where it states its samples count
    /// from.
    pub origins: Vec<Origin>,
    pub restated: Vec<bool>,
    /// The relation holding each row's runs, and its row there
    /// (`_index_row`): a collapse's members' are their outputs'.
    pub index: Arc<Relation>,
    pub index_rows: Vec<Option<usize>>,
}

impl Over {
    /// The rows a mask keeps.
    fn keeping(self, keep: &[bool]) -> Over {
        if keep.iter().all(|k| *k) {
            return self;
        }
        let positions: Vec<usize> = (0..keep.len()).filter(|&i| keep[i]).collect();
        self.taking(&positions)
    }

    /// The rows at these positions, a row as often as it is named.
    pub fn taking(self, positions: &[usize]) -> Over {
        fn pick<T: Clone>(v: &[T], at: &[usize]) -> Vec<T> {
            at.iter().map(|&i| v[i].clone()).collect()
        }
        Over {
            rel: Arc::new(self.rel.take(positions)),
            starts: pick(&self.starts, positions),
            ranged: self.ranged.as_deref().map(|r| pick(r, positions)),
            origins: pick(&self.origins, positions),
            restated: pick(&self.restated, positions),
            index_rows: pick(&self.index_rows, positions),
            ..self
        }
    }

    /// The dimensions the selections the rows load under trim: a
    /// collapse's members load under their plan's selections, then the
    /// view's (`_member_residuals`).
    pub fn trimmed(
        &self,
        py: Python<'_>,
        s: &State,
    ) -> PyResult<std::collections::HashSet<String>> {
        match self.raw {
            true => trimmed_by(self.outer.bind(py), &self.rel),
            false => trimmed(py, s, &self.rel),
        }
    }

    /// The relation a row's coordinates load from, and its row there, for
    /// each of `rows`: a collapse's member reads the output holding it
    /// (`_read_coord` by `_index_row`), any other row itself.
    pub(super) fn read_at(&self, rows: &[usize]) -> (&Relation, Vec<(usize, usize)>) {
        if !self.raw {
            return (&self.rel, rows.iter().map(|&i| (i, i)).collect());
        }
        let at = rows.iter().filter_map(|&i| Some((i, self.index_rows[i]?)));
        (&self.index, at.collect())
    }

    /// Where the rows find their coordinates' runs.
    pub(super) fn parents(&self) -> derived::Parents<'_> {
        derived::Parents {
            rel: &self.index,
            rows: self.index_rows.clone(),
        }
    }

    /// The runs of `name` each row is cut at, as its index row holds them;
    /// none where it holds fewer than two.
    pub(super) fn index_runs(&self, name: &str) -> HashMap<usize, Vec<RunRow>> {
        let index = &self.index;
        (0..self.rel.len())
            .map(|j| {
                let held = self.index_rows[j].and_then(|k| {
                    let c = index.coords_named(name).find(|c| c.held(k))?;
                    Some(index.defs.get(c.def.value(k)).runs.clone())
                });
                (j, held.unwrap_or_default())
            })
            .collect()
    }
}

/// Per row, whether its first label on `name` still places its samples: a
/// selection on other dimensions marks the rows it cuts trimmed but leaves
/// their labels on `name` their source's own; a plan's output counts too,
/// as a selection's envelope ends on the samples it keeps
/// (`with_untrimmed_origins`).
fn untrimmed(py: Python<'_>, s: &State, rel: &Relation, name: &str) -> PyResult<Vec<bool>> {
    let whole = !s.residuals.bind(py).is_empty() && !trimmed(py, s, rel)?.contains(name);
    Ok(vec![whole; rel.len()])
}

/// The rows' origins as a plan's members state them: their own, and,
/// where the plan's selections withhold every row's range, the start of
/// each row that keeps it and states none, not even an unplaced one
/// (`_with_grid_origins`).
fn member_origins(origins: Vec<Origin>, ranged: &Option<Vec<bool>>, kept: &[bool]) -> Vec<Origin> {
    match ranged {
        Some(_) => origins,
        None => origins
            .into_iter()
            .zip(kept)
            .map(|(o, &k)| match o {
                Origin::Unknown if k => Origin::Source,
                o => o,
            })
            .collect(),
    }
}

/// Whether every selection is one plain value range on `name`, which a
/// row's trim can stand for (`_value_residuals_on`).
fn value_ranges_on(py: Python<'_>, residuals: &Bound<'_, PyTuple>, name: &str) -> PyResult<bool> {
    if residuals.is_empty() {
        return Ok(true);
    }
    python!(py, "dascore.io.index.planned", "_value_residuals_on")?
        .call1((residuals, name))?
        .is_truthy()
}

/// The rows a plan along `name` plans over: a plan's own members where
/// it re-plans its dimension (`collapse`), else the presented rows; and
/// what it read from their sources to tell.
pub fn over(py: Python<'_>, s: &Bound<'_, State>, name: &str) -> PyResult<(Over, Reads)> {
    let over = match collapse(py, s.get(), name)? {
        Some(c) => c,
        None => presented(py, s, name)?,
    };
    unemptied(py, s, over)
}

/// The rows without those a selection emptied, which hold nothing to plan.
pub fn unemptied(py: Python<'_>, s: &Bound<'_, State>, over: Over) -> PyResult<(Over, Reads)> {
    let (mut selected, mut known) = (vec![], vec![]);
    for r in s.get().residuals.bind(py).iter() {
        for n in r.get_item(0)?.cast_into::<PyDict>()?.keys() {
            let n: String = n.extract()?;
            if !selected.contains(&n) {
                if enveloped(py, s.get(), &n)? {
                    known.push(n.clone());
                }
                selected.push(n);
            }
        }
    }
    let known: Vec<&str> = known.iter().map(String::as_str).collect();
    let mut keep = daso3_core::plan::emptied::kept(&over.rel, &known);
    // one stating no step on a selected coordinate is judged by its labels
    let mut reads = Reads::default();
    let selected: Vec<&str> = selected.iter().map(String::as_str).collect();
    for (i, n) in daso3_core::plan::emptied::stepless(&over.rel, &selected) {
        let (from, at) = over.read_at(&[i]);
        if let (true, Some(&(_, k))) = (keep[i], at.first())
            && let Some(c) = reads.coord(py, s.get(), from, k, n)?
            && c.length().map_err(|e| to_py(py, e, None))? == 0
        {
            keep[i] = false;
        }
    }
    Ok((over.keeping(&keep), reads))
}

/// The presented rows a plan plans over, as their view states them.
pub fn presented(py: Python<'_>, s: &Bound<'_, State>, name: &str) -> PyResult<Over> {
    let rel = s.get().framed_rows(py)?;
    let cands = s.get().engine(py, |v| v.ordered())?;
    let enveloped = enveloped(py, s.get(), name)?;
    let whole: Vec<bool> = (0..rel.len())
        .map(|i| !rel.rows.modified.value(i))
        .collect();
    let ranged = value_ranges_on(py, s.get().residuals.bind(py), name)?.then(|| whole.clone());
    let starts: Vec<Origin> = untrimmed(py, s.get(), &rel, name)?
        .into_iter()
        .map(|u| match enveloped || u {
            true => Origin::Source,
            false => Origin::Unknown,
        })
        .collect();
    Ok(Over {
        origins: member_origins(starts.clone(), &ranged, &whole),
        starts,
        restated: vec![false; rel.len()],
        ranged,
        index: rel.clone(),
        index_rows: (0..rel.len()).map(Some).collect(),
        rel,
        cands,
        parent: s.clone().unbind(),
        outer: PyTuple::empty(py).unbind(),
        raw: false,
    })
}

/// The relation a re-chunk along a plan's own dimension plans over: the
/// plan's members, each its source row trimmed to its window, restricted
/// to the outputs the view presents, the view's selections replayed onto
/// them (`collapse_working_df`). With them, the spool they load through
/// and the view's selections, which each member then takes.
fn collapse(py: Python<'_>, s: &State, name: &str) -> PyResult<Option<Over>> {
    let Source::Plan(planned) = &s.source else {
        return Ok(None);
    };
    let plan = &planned.plan;
    if plan.dim != name {
        return Ok(None);
    }
    // a concatenation that dropped or picked among conflicting attrs has
    // members still holding them all, so it plans over its outputs
    if plan.mode == Mode::Concat && plan.conflict != Conflict::Raise {
        return Ok(None);
    }
    // a fill adds samples its members do not hold, and pieces leave out
    // samples their sources do, which a plan over them would get wrong
    if planned.windows.is_some() || planned.merge.bind(py).contains("fill_value")? {
        return Ok(None);
    }
    // members load under sample or relative selections, the view's or
    // those the plan's members take, which bare member rows would drop
    let outer = planned.outer.bind(py);
    for r in outer.iter() {
        if r.get_item(1)?.is_truthy()? || r.get_item(2)?.is_truthy()? {
            return Ok(None);
        }
    }
    if s.local(py)? || planned.parent.get().local(py)? {
        return Ok(None);
    }
    let presented = s.engine(py, |v| v.realized())?;
    // a selection on a coordinate riding the dimension, in any output or
    // member, trims it as the outputs load, which their members' envelopes
    // do not say, so the plan is made over the outputs (`collapse_working_df`)
    use arrow_array::Array;
    let rides_in = |rel: &Relation, n: &str| {
        rel.coords_named(n).any(|c| {
            (0..rel.len()).any(|i| {
                c.held(i) && c.dims.is_valid(i) && c.dims.value(i).split(',').any(|d| d == name)
            })
        })
    };
    for r in s.residuals.bind(py).iter() {
        for n in r.get_item(0)?.cast_into::<PyDict>()?.keys() {
            let n: String = n.extract()?;
            let rides = rides_in(&presented, &n) || rides_in(&plan.rows, &n);
            if n != name && rides {
                return Ok(None);
            }
        }
    }
    let m =
        collapse::members(plan, &presented, &s.view.spec.log).map_err(|e| to_py(py, e, None))?;
    // members load from their sources under the selections the plan's
    // members took, its parent's or those carried, then the view's
    // (`_member_residuals`); those withhold the members' own ranges
    let taken = if plan.raw {
        planned.outer.bind(py)
    } else {
        planned.parent.get().residuals.bind(py)
    };
    let under = taken.add(s.residuals.bind(py))?.cast_into::<PyTuple>()?;
    let whole: Vec<bool> = (0..m.rel.len())
        .map(|j| !m.rel.rows.modified.value(j))
        .collect();
    let kept = m.ranged.clone().unwrap_or_else(|| whole.clone());
    let ranged = value_ranges_on(py, &under, name)?.then_some(kept.clone());
    // each member's runs are its output's
    let at = presented.positions();
    let index_rows = m
        .outputs
        .iter()
        .map(|&o| at.get(&(o as i64 + 1)).copied())
        .collect();
    Ok(Some(Over {
        index: presented,
        index_rows,
        rel: m.rel,
        cands: m.cands,
        parent: planned.parent.clone_ref(py),
        outer: under.unbind(),
        raw: true,
        starts: m.starts,
        origins: member_origins(m.origins, &ranged, &kept),
        ranged,
        restated: m.restated,
    }))
}
