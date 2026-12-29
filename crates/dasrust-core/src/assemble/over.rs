//! What a plan along a dimension plans over: the rows a spool presents,
//! or, where it re-plans a plan's own dimension, that plan's members
//! (`collapse_working_df`); and, per row, where its samples count from.

use std::collections::HashSet;
use std::sync::Arc;

use super::Planned;
use super::collapse::{members, numbered, on_segments, with_output_runs};
use crate::catalog::replay::Selection;
use crate::catalog::replay::hints::hintable;
use crate::catalog::residual::Residuals;
use crate::catalog::view::View;
use crate::error::Result;
use crate::plan::along::Origin;
use crate::plan::cells::frame_columns;
use crate::plan::derived;
use crate::plan::output::{Conflict, Mode, Plan};
use crate::relation::Relation;

/// What a plan along a dimension plans over and its members load through:
/// `parent` is the spool they load from, the bindings' own.
pub struct Over<P> {
    /// The rows as they are kept, which members load by and outputs state.
    pub rel: Arc<Relation>,
    /// The same rows as they are planned: cut to what only their sources
    /// tell (`Frames`), a collapse's members listing their outputs' runs.
    pub working: Arc<Relation>,
    pub cands: Arc<Relation>,
    /// The columns of the rows' frame (`frame_columns`), which keeps them
    /// whichever rows are left out.
    pub columns: Vec<String>,
    pub parent: P,
    /// The selections members take after their parent loads them.
    pub outer: Residuals,
    /// The rows are a collapsed plan's members.
    pub raw: bool,
    /// Per row: it keeps its source's own range (`Planned::ranged`).
    pub ranged: Option<Vec<bool>>,
    /// Per row: where its samples count from.
    pub origins: Vec<Origin>,
    /// Per row: its envelope is in units a plan restated.
    pub restated: Vec<bool>,
    /// The relation each row's coordinates are read from, and its row there
    /// (`_index_row`): a collapse's members' are their outputs'.
    pub index: Arc<Relation>,
    pub index_rows: Vec<Option<usize>>,
}

impl<P> Over<P> {
    /// The same rows, loading through `parent`.
    pub fn through<Q>(self, parent: Q) -> Over<Q> {
        Over {
            rel: self.rel,
            working: self.working,
            cands: self.cands,
            columns: self.columns,
            parent,
            outer: self.outer,
            raw: self.raw,
            ranged: self.ranged,
            origins: self.origins,
            restated: self.restated,
            index: self.index,
            index_rows: self.index_rows,
        }
    }

    /// Leave out the rows a mask does not keep.
    pub fn keep(&mut self, keep: &[bool]) {
        if keep.contains(&false) {
            let positions: Vec<usize> = (0..keep.len()).filter(|&i| keep[i]).collect();
            self.take(&positions);
        }
    }

    /// Take the rows at these positions, a row as often as it is named.
    pub fn take(&mut self, positions: &[usize]) {
        fn pick<T: Clone>(v: &mut Vec<T>, at: &[usize]) {
            *v = at.iter().map(|&i| v[i].clone()).collect();
        }
        self.rel = Arc::new(self.rel.take(positions));
        self.working = Arc::new(self.working.take(positions));
        if let Some(ranged) = &mut self.ranged {
            pick(ranged, positions);
        }
        pick(&mut self.origins, positions);
        pick(&mut self.restated, positions);
        pick(&mut self.index_rows, positions);
    }

    /// The dimensions the selections the rows load under trim: a
    /// collapse's members load under their plan's selections, then the
    /// view's (`_member_residuals`); other rows under the view's.
    pub fn trimmed(&self, view: &Residuals) -> HashSet<String> {
        match self.raw {
            true => self.outer.trimmed_by(&self.rel),
            false => view.trimmed_by(&self.rel),
        }
    }

    /// A plan of these rows along `dim` as a spool of its outputs keeps it,
    /// and the outputs' rows, `stale` naming the dimensions whose
    /// identities no longer describe what loads; `count` is a
    /// concatenation's.
    pub fn planned(
        &self,
        plan: &Plan,
        (dim, stale): (&str, &HashSet<String>),
        (count, conflict): (Option<usize>, Conflict),
        token: &str,
    ) -> Result<(Planned, Relation)> {
        let parents = derived::Parents {
            rel: &self.index,
            rows: self.index_rows.clone(),
        };
        let ranged = self.ranged.as_deref();
        let rel = on_segments(&self.rel, dim, &self.origins, ranged.filter(|_| self.raw));
        let trimmed = (stale, &HashSet::new());
        let outputs = derived::outputs(
            (&rel, &parents),
            plan,
            dim,
            trimmed,
            ranged,
            token,
            conflict,
        )?;
        let planned = Planned {
            mode: plan.mode,
            count,
            conflict,
            rows: self.rel.clone(),
            dim: dim.to_string(),
            raw: self.raw,
            ranged: self.ranged.clone(),
            origins: self.origins.clone(),
            restated: self.restated.clone(),
            stretches: plan.outputs.iter().map(|o| o.stretch.clone()).collect(),
            members: plan.members_by_output(),
            left_unstepped: false,
            left_moved: false,
        };
        Ok((planned, outputs))
    }
}

/// The presented rows a plan along `name` plans over, `rel` as their view
/// frames them and `cands` its candidates, under the view's `residuals`:
/// the samples of each count from its source's first label, whatever a
/// selection left of them (`with_untrimmed_origins`).
pub fn presented<P>(
    (rel, cands): (Arc<Relation>, Arc<Relation>),
    residuals: &Residuals,
    name: &str,
    parent: P,
) -> Over<P> {
    let n = rel.len();
    let whole = || (0..n).map(|i| !rel.rows.modified.value(i)).collect();
    Over {
        ranged: residuals.value_ranges_on(name).then(whole),
        origins: vec![Origin::Source; n],
        restated: vec![false; n],
        index: rel.clone(),
        index_rows: (0..n).map(Some).collect(),
        working: rel.clone(),
        columns: frame_columns(&rel, &cands),
        rel,
        cands,
        parent,
        outer: Residuals::default(),
        raw: false,
    }
}

/// Whether the rows of a view under the selections `log` keep their
/// untrimmed envelopes along `name` (`_source_envelopes`): a selection a
/// reader may be told of, or a relative one, names it, and `view` tells its
/// reads their envelopes.
pub fn enveloped(view: &View, log: &[Selection], name: &str) -> Result<bool> {
    let relative = |s: &Selection| s.relative && s.coords.iter().any(|(n, _)| &**n == name);
    let named = hintable(log).contains(&name) || log.iter().any(relative);
    Ok(named && view.tells_envelopes(log)?)
}

/// A view of a plan's outputs, as a re-chunk along the plan's own
/// dimension reads it: the plan; whether it is pieces of explicit windows,
/// or a fill; the selections its members take after their parent loads
/// them, and its parent's; the view's selections and their log.
pub struct Collapsing<'a> {
    pub plan: &'a Planned,
    pub pieces: bool,
    pub fills: bool,
    pub outer: &'a Residuals,
    pub parent: &'a Residuals,
    pub view: &'a Residuals,
    pub log: &'a [Selection],
}

impl Collapsing<'_> {
    /// Whether a re-chunk along `name` may plan over the plan's members
    /// rather than its outputs, as far as the plan and its selections tell.
    pub fn eligible(&self, name: &str) -> bool {
        let plan = self.plan;
        // a concatenation that dropped or picked among conflicting attrs
        // has members still holding them all, so it plans over its outputs
        let mixed = plan.mode == Mode::Concat && plan.conflict != Conflict::Raise;
        // a fill adds samples its members do not hold, and pieces leave
        // out samples their sources do, which a plan over them would get
        // wrong; members load under sample or relative selections, the
        // view's or those the plan's members take, which bare member rows
        // would drop; and labels cut the outputs as they load
        let local = self.outer.local() || self.view.local() || self.parent.local();
        let whole = !local && !self.view.by_label();
        plan.dim == name && !mixed && !self.pieces && !self.fills && whole
    }

    /// The relation a re-chunk along `name` plans over, an `eligible` one
    /// whose view presents the outputs `presented` holds: the plan's
    /// members, each its source row trimmed to its window, restricted to
    /// the outputs presented, the view's selections replayed onto them
    /// (`collapse_working_df`); with the selections each member then
    /// takes. None where the plan is made over the outputs instead: a
    /// selection on a coordinate riding the dimension trims them as they
    /// load, which their members' envelopes do not say; one of times goes by
    /// the outputs' labels, which their members' may be a tick off; and
    /// members of no step were joined where they overlapped, which their
    /// trims no longer do, unless a concatenation trimmed none and no
    /// selection along the dimension, the view's or one `before` an output's
    /// plan, cuts them.
    pub fn collapsed(
        &self,
        name: &str,
        presented: Arc<Relation>,
        before: bool,
    ) -> Result<Option<Over<()>>> {
        let plan = self.plan;
        let rides_in = |rel: &Relation, n: &str| {
            rel.coords_named(n)
                .any(|c| (0..rel.len()).any(|i| c.held(i) && c.lies_on(i, name)))
        };
        let riders = || self.view.names().filter(|n| *n != name);
        if riders().any(|n| rides_in(&presented, n) || rides_in(&plan.rows, n)) {
            return Ok(None);
        }
        let cut = before || self.view.names().any(|n| n == name);
        if plan.unstepped() && (plan.mode != Mode::Concat || cut) {
            return Ok(None);
        }
        if self.view.names().any(|n| n == name) && plan.moves_times() {
            return Ok(None);
        }
        let m = members(plan, &presented, self.log)?;
        // members load from their sources under the selections the plan's
        // members took, its parent's or those carried, then the view's
        // (`_member_residuals`); those withhold the members' own ranges
        let taken = match plan.raw {
            true => self.outer,
            false => self.parent,
        };
        let under = taken.then(self.view);
        let whole = || {
            (0..m.rel.len())
                .map(|j| !m.rel.rows.modified.value(j))
                .collect()
        };
        let kept: Vec<bool> = m.ranged.unwrap_or_else(whole);
        let at = presented.positions();
        let index_rows: Vec<Option<usize>> = m
            .outputs
            .iter()
            .map(|&o| at.get(&(o as i64 + 1)).copied())
            .collect();
        let working = with_output_runs(numbered(&m.rel), name, (&presented, &index_rows));
        Ok(Some(Over {
            index: presented,
            index_rows,
            working: Arc::new(working),
            rel: m.rel,
            columns: frame_columns(&plan.rows, &m.cands),
            cands: m.cands,
            parent: (),
            ranged: under.value_ranges_on(name).then_some(kept),
            outer: under,
            raw: true,
            origins: m.origins,
            restated: m.restated,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::replay::Sel;
    use crate::catalog::residual::Given;
    use crate::coords::exact_grid::ExactGrid;
    use crate::plan::output::{Member, Stretch};
    use crate::relation::codec::tests::numeric;
    use crate::relation::defs::{Bound, RunRow};
    use crate::relation::{Bounds, Family, strings};

    /// One value selection on each of `names`, plain or bearing units.
    fn on(names: &[&str], plain: bool, samples: bool) -> Residuals {
        let sel = Selection {
            coords: names.iter().map(|&n| (Arc::from(n), Sel::Opaque)).collect(),
            samples,
            relative: false,
            bare: vec![plain; names.len()],
        };
        let given = names
            .iter()
            .map(|_| Given {
                plain,
                all: false,
                value: Arc::new(()),
            })
            .collect();
        Residuals::new(vec![(sel, given)])
    }

    /// Two rows along `x`, the second marked trimmed.
    fn rows() -> Arc<Relation> {
        let mut rel = numeric(&[
            (1, 0, &[("x", 0.0, 4.0, 1.0, 5)]),
            (2, 1, &[("x", 5.0, 9.0, 1.0, 5)]),
        ]);
        rel.rows.modified = arrow_array::BooleanArray::from(vec![false, true]);
        Arc::new(rel)
    }

    /// A plan of the two rows, one member an output.
    fn plan(mode: Mode, conflict: Conflict) -> Planned {
        let member = |row: usize, lo: f64, hi: f64| Member {
            output: row as i64 + 1,
            row,
            lo: Bound::Num(lo),
            hi: Bound::Num(hi),
            step: Some(Bound::Num(1.0)),
            modified: false,
            units: None,
            segment: None,
            record: None,
        };
        Planned {
            mode,
            count: None,
            conflict,
            rows: rows(),
            dim: "x".into(),
            raw: false,
            ranged: None,
            origins: vec![Origin::Source; 2],
            restated: vec![false; 2],
            stretches: vec![None; 2],
            members: vec![vec![member(0, 0.0, 4.0)], vec![member(1, 5.0, 9.0)]],
            left_unstepped: false,
            left_moved: false,
        }
    }

    #[test]
    fn presented_rows_count_from_their_sources_first_labels() {
        let over = |r: &Residuals| presented((rows(), rows()), r, "x", ());
        // plain ranges on the dimension alone leave each untrimmed row its range
        for (under, ranged) in [
            (on(&["x"], true, false), Some(vec![true, false])),
            (Residuals::default(), Some(vec![true, false])),
            (on(&["x"], false, false), None),
            (on(&["y"], true, false), None),
        ] {
            let over = over(&under);
            assert_eq!(over.ranged, ranged);
            assert_eq!(over.origins, [Origin::Source, Origin::Source]);
            assert!(!over.raw && over.outer.is_empty());
            assert_eq!(over.index_rows, [Some(0), Some(1)]);
        }
    }

    #[test]
    fn rows_taken_keep_what_is_known_of_each() {
        let mut over = presented((rows(), rows()), &Residuals::default(), "x", ());
        over.take(&[1, 1, 0]);
        for rel in [&over.rel, &over.working] {
            assert_eq!(rel.rows.patch_row.values(), &[2, 2, 1]);
        }
        assert_eq!(over.ranged, Some(vec![false, false, true]));
        assert_eq!(over.index_rows, [Some(1), Some(1), Some(0)]);
        over.keep(&[true, false, true]);
        assert_eq!(over.working.rows.patch_row.values(), &[2, 1]);
        assert_eq!(over.origins.len(), 2);
        let trimmed = over.trimmed(&on(&["x", "y"], true, false));
        assert_eq!(trimmed, HashSet::from(["x".to_string(), "y".to_string()]));
    }

    /// A view of `plan` under these selections, pieces or a fill.
    fn of<'a>(
        plan: &'a Planned,
        (outer, parent, view): (&'a Residuals, &'a Residuals, &'a Residuals),
        (pieces, fills): (bool, bool),
    ) -> Collapsing<'a> {
        Collapsing {
            plan,
            pieces,
            fills,
            outer,
            parent,
            view,
            log: &[],
        }
    }

    #[test]
    fn a_rechunk_plans_over_the_members_only_where_they_say_what_loads() {
        let (none, plain) = (Residuals::default(), on(&["x"], true, false));
        let chunk = plan(Mode::Chunk, Conflict::Raise);
        let plainly = (&none, &none, &plain);
        assert!(of(&chunk, plainly, (false, false)).eligible("x"));
        assert!(!of(&chunk, plainly, (false, false)).eligible("y"));
        assert!(!of(&chunk, (&none, &none, &none), (true, false)).eligible("x"));
        assert!(!of(&chunk, (&none, &none, &none), (false, true)).eligible("x"));
        let samples = on(&["x"], true, true);
        for held in [
            (&samples, &none, &none),
            (&none, &samples, &none),
            (&none, &none, &samples),
        ] {
            assert!(!of(&chunk, held, (false, false)).eligible("x"));
        }
        let concat = |c| plan(Mode::Concat, c);
        let raised = concat(Conflict::Raise);
        assert!(of(&raised, (&none, &none, &none), (false, false)).eligible("x"));
        let dropped = concat(Conflict::Drop);
        assert!(!of(&dropped, (&none, &none, &none), (false, false)).eligible("x"));
    }

    #[test]
    fn a_grid_moves_the_times_it_holds_no_label_for() {
        let mut chunk = plan(Mode::Chunk, Conflict::Raise);
        let grid = ExactGrid::new(0, 7, 2, 9, 0, 0).unwrap();
        let (first, size, dtype) = (0, 9, Arc::from("datetime64[ns]"));
        let stretch = Stretch::Exact {
            grid,
            first,
            size,
            dtype,
        };
        chunk.stretches[1] = Some(stretch);
        for (lo, hi, moves) in [(3, 28, false), (4, 28, true), (3, 27, true)] {
            let member = &mut chunk.members[1][0];
            (member.lo, member.hi) = (Bound::Ticks(lo), Bound::Ticks(hi));
            assert_eq!(chunk.moves_times(), moves);
        }
    }

    #[test]
    fn collapsed_members_take_the_plans_selections_then_the_views() {
        let plan = plan(Mode::Concat, Conflict::Raise);
        let (parent, view) = (on(&["x"], true, false), on(&["w", "x"], false, false));
        let none = Residuals::default();
        let c = of(&plan, (&none, &parent, &view), (false, false));
        let presented = numeric(&[(2, 0, &[("x", 5.0, 9.0, 1.0, 5)])]);
        let presented = Arc::new(presented);
        let over = c.collapsed("x", presented, false).unwrap().unwrap();
        // the second output's one member, its runs at the output's row
        assert_eq!(over.rel.len(), 1);
        assert!(over.raw);
        assert_eq!(over.index_rows, [Some(0)]);
        assert_eq!(over.outer.names().collect::<Vec<_>>(), ["x", "w", "x"]);
        // a unit-bearing range withholds the members' own ranges
        assert_eq!(over.ranged, None);
        // a selection on what rides the dimension plans over the outputs
        let mut riding = numeric(&[(2, 0, &[("x", 5.0, 9.0, 1.0, 5), ("y", 0.0, 1.0, 1.0, 2)])]);
        let y = riding.coords.iter_mut().find(|c| &*c.name == "y").unwrap();
        y.dims = strings([Some("x")]);
        let on_y = on(&["y"], true, false);
        let c = Collapsing { view: &on_y, ..c };
        assert!(c.collapsed("x", Arc::new(riding), false).unwrap().is_none());
    }

    #[test]
    fn members_of_no_step_are_planned_over_only_where_nothing_cut_them() {
        let (none, ranged) = (Residuals::default(), on(&["x"], true, false));
        let mut chunk = plan(Mode::Chunk, Conflict::Raise);
        let mut concat = plan(Mode::Concat, Conflict::Raise);
        let given = |p: &Planned, view: &Residuals, before| {
            let c = of(p, (&none, &none, view), (false, false));
            c.collapsed("x", rows(), before).unwrap().is_some()
        };
        assert!(given(&chunk, &ranged, true));
        chunk.members[0][0].step = None;
        assert!(!given(&chunk, &none, false));
        assert!(given(&concat, &ranged, true));
        concat.members[0][0].step = None;
        assert!(given(&concat, &none, false));
        assert!(!given(&concat, &none, true) && !given(&concat, &ranged, false));
    }

    #[test]
    fn a_raw_plans_members_load_under_what_it_carried_from_their_outputs() {
        let mut plan = plan(Mode::Concat, Conflict::Raise);
        plan.raw = true;
        let (outer, parent, view) = (
            on(&["x"], true, false),
            on(&["w"], true, false),
            on(&["x"], true, false),
        );
        let c = of(&plan, (&outer, &parent, &view), (false, false));
        let over = c.collapsed("x", in_runs(), false).unwrap().unwrap();
        // the carried selections, not the parent's, then the view's: plain
        // ranges on the dimension, so the members keep theirs
        assert_eq!(over.outer.names().collect::<Vec<_>>(), ["x", "x"]);
        assert_eq!(over.ranged, Some(vec![true, false]));
        assert_eq!(over.rel.rows.patch_row.values(), &[1, 2]);
        assert_eq!(over.index_rows, [Some(1), Some(0)]);
        // the dimensions they trim are their own selections', whatever the
        // view's
        let none = Residuals::default();
        assert_eq!(over.trimmed(&none), HashSet::from(["x".to_string()]));
    }

    /// The outputs of `plan` in reverse, each stating three runs.
    fn in_runs() -> Arc<Relation> {
        let mut presented = numeric(&[
            (2, 0, &[("x", 5.0, 9.0, 1.0, 5)]),
            (1, 1, &[("x", 0.0, 4.0, 1.0, 5)]),
        ]);
        let run = |count, lo, hi| RunRow {
            count,
            min: Some(Bound::Num(lo)),
            max: Some(Bound::Num(hi)),
            step: None,
            grid: None,
        };
        let defs = Arc::make_mut(&mut presented.defs);
        for (k, def) in defs.items.iter_mut().enumerate() {
            let k = k as i64;
            def.runs = vec![run(k + 2, 0.0, 6.0), run(1, 7.0, 7.0), run(3, 8.0, 9.0)];
            def.run_count = Some(3);
        }
        Arc::new(presented)
    }

    #[test]
    fn members_of_no_step_are_planned_by_the_runs_they_reach() {
        let none = Residuals::default();
        let runs = |rel: &Relation, i: usize| -> Vec<i64> {
            let col = rel.coords_named("x").next().unwrap();
            let def = rel.defs.get(col.def.value(i));
            def.runs.iter().map(|r| r.count).collect()
        };
        for (step, reached) in [
            // of their outputs', and are kept by their own
            (None, [vec![3], vec![2, 1, 3]]),
            // one stating a step is one segment
            (Some(Bound::Num(1.0)), [vec![], vec![]]),
        ] {
            let mut plan = plan(Mode::Concat, Conflict::Raise);
            plan.members
                .iter_mut()
                .for_each(|m| m[0].step = step.clone());
            Arc::make_mut(&mut plan.rows).coords[0].step =
                Bounds::of(Family::Num, vec![step.clone(); 2]);
            let c = of(&plan, (&none, &none, &none), (false, false));
            let over = c.collapsed("x", in_runs(), false).unwrap().unwrap();
            for (i, reached) in reached.into_iter().enumerate() {
                assert_eq!(runs(&over.working, i), reached);
                assert!(runs(&over.rel, i).is_empty());
            }
        }
    }
}
