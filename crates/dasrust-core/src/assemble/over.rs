//! What a plan along a dimension plans over: the rows a spool presents,
//! or, where it re-plans a plan's own dimension, that plan's members
//! (`collapse_working_df`); and, per row, where its samples count from.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::Array;

use super::Planned;
use super::collapse::members;
use crate::catalog::replay::Selection;
use crate::catalog::residual::Residuals;
use crate::catalog::view::View;
use crate::error::{Error, Result};
use crate::plan::along::Origin;
use crate::plan::output::Conflict;
use crate::plan::output::Mode;
use crate::plan::{derived, emptied};
use crate::relation::Relation;
use crate::relation::defs::RunRow;

/// What a plan along a dimension plans over and its members load through:
/// `parent` is the spool they load from, the bindings' own.
pub struct Over<P> {
    pub rel: Arc<Relation>,
    pub cands: Arc<Relation>,
    pub parent: P,
    /// The selections members take after their parent loads them.
    pub outer: Residuals,
    /// The rows are a collapsed plan's members.
    pub raw: bool,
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

impl<P> Over<P> {
    /// The same rows, loading through `parent`.
    pub fn through<Q>(self, parent: Q) -> Over<Q> {
        Over {
            rel: self.rel,
            cands: self.cands,
            parent,
            outer: self.outer,
            raw: self.raw,
            starts: self.starts,
            ranged: self.ranged,
            origins: self.origins,
            restated: self.restated,
            index: self.index,
            index_rows: self.index_rows,
        }
    }

    /// The rows a mask keeps.
    pub fn keeping(self, keep: &[bool]) -> Over<P> {
        if keep.iter().all(|k| *k) {
            return self;
        }
        let positions: Vec<usize> = (0..keep.len()).filter(|&i| keep[i]).collect();
        self.taking(&positions)
    }

    /// The rows at these positions, a row as often as it is named.
    pub fn taking(self, positions: &[usize]) -> Over<P> {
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
    /// view's (`_member_residuals`); other rows under the view's.
    pub fn trimmed(&self, view: &Residuals) -> HashSet<String> {
        match self.raw {
            true => self.outer.trimmed_by(&self.rel),
            false => view.trimmed_by(&self.rel),
        }
    }

    /// The relation a row's coordinates load from, and its row there, for
    /// each of `rows`: a collapse's member reads the output holding it
    /// (`_read_coord` by `_index_row`), any other row itself.
    pub fn read_at(&self, rows: &[usize]) -> (&Relation, Vec<(usize, usize)>) {
        if !self.raw {
            return (&self.rel, rows.iter().map(|&i| (i, i)).collect());
        }
        let at = rows.iter().filter_map(|&i| Some((i, self.index_rows[i]?)));
        (&self.index, at.collect())
    }

    /// Where the rows find their coordinates' runs.
    pub fn parents(&self) -> derived::Parents<'_> {
        derived::Parents {
            rel: &self.index,
            rows: self.index_rows.clone(),
        }
    }

    /// The runs of `name` each row is cut at, as its index row holds them;
    /// none where it holds fewer than two.
    pub fn index_runs(&self, name: &str) -> HashMap<usize, Vec<RunRow>> {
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
fn untrimmed(residuals: &Residuals, rel: &Relation, name: &str) -> Vec<bool> {
    let whole = !residuals.is_empty() && !residuals.trimmed_by(rel).contains(name);
    vec![whole; rel.len()]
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

/// The presented rows a plan along `name` plans over, `rel` as their view
/// frames them and `cands` its candidates, under the view's `residuals`;
/// `enveloped` where the frame keeps `name`'s untrimmed envelopes.
pub fn presented<P>(
    (rel, cands): (Arc<Relation>, Arc<Relation>),
    residuals: &Residuals,
    (name, enveloped): (&str, bool),
    parent: P,
) -> Over<P> {
    let whole: Vec<bool> = (0..rel.len())
        .map(|i| !rel.rows.modified.value(i))
        .collect();
    let ranged = residuals.value_ranges_on(name).then(|| whole.clone());
    let starts: Vec<Origin> = untrimmed(residuals, &rel, name)
        .into_iter()
        .map(|u| match enveloped || u {
            true => Origin::Source,
            false => Origin::Unknown,
        })
        .collect();
    Over {
        origins: member_origins(starts.clone(), &ranged, &whole),
        starts,
        restated: vec![false; rel.len()],
        ranged,
        index: rel.clone(),
        index_rows: (0..rel.len()).map(Some).collect(),
        rel,
        cands,
        parent,
        outer: Residuals::default(),
        raw: false,
    }
}

/// Whether a plan along `name` places a trimmed row by its untrimmed
/// envelope (`_source_envelopes`): a selection a reader may be told of, or
/// a relative one, names it, and `view` tells its reads their envelopes.
pub fn enveloped(view: &View, residuals: &Residuals, name: &str) -> Result<bool> {
    let relative = |s: &Selection| s.relative && s.coords.iter().any(|(n, _)| &**n == name);
    let named = residuals.hintable_names().contains(&name) || residuals.log().iter().any(relative);
    Ok(named && view.tells_envelopes()?)
}

/// The rows without those `view`'s selections emptied, which hold nothing
/// to plan (`_drop_emptied`): those `emptied::kept` drops, and each row a
/// selection trimmed on a coordinate stating no step that `empty(row,
/// name)` finds holding no labels as it loads, `row` one of `over.rel`'s.
pub fn unemptied<P, E: From<Error>>(
    over: Over<P>,
    view: &View,
    residuals: &Residuals,
    mut empty: impl FnMut(usize, &str) -> std::result::Result<bool, E>,
) -> std::result::Result<Over<P>, E> {
    let mut selected: Vec<&str> = vec![];
    for name in residuals.names() {
        if !selected.contains(&name) {
            selected.push(name);
        }
    }
    let mut known = vec![];
    for &name in &selected {
        if enveloped(view, residuals, name)? {
            known.push(name);
        }
    }
    let mut keep = emptied::kept(&over.rel, &known);
    for (i, name) in emptied::stepless(&over.rel, &selected) {
        if keep[i] && empty(i, name)? {
            keep[i] = false;
        }
    }
    Ok(over.keeping(&keep))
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
        // would drop
        let local = self.outer.local() || self.view.local() || self.parent.local();
        plan.dim == name && !mixed && !self.pieces && !self.fills && !local
    }

    /// The relation a re-chunk along `name` plans over, an `eligible` one
    /// whose view presents the outputs `presented` holds: the plan's
    /// members, each its source row trimmed to its window, restricted to
    /// the outputs presented, the view's selections replayed onto them
    /// (`collapse_working_df`); with the selections each member then
    /// takes. None where a selection on a coordinate riding the dimension
    /// trims the outputs as they load, which their members' envelopes do
    /// not say, so the plan is made over the outputs.
    pub fn collapsed(&self, name: &str, presented: Arc<Relation>) -> Result<Option<Over<()>>> {
        let plan = self.plan;
        let rides_in = |rel: &Relation, n: &str| {
            rel.coords_named(n).any(|c| {
                (0..rel.len()).any(|i| {
                    c.held(i) && c.dims.is_valid(i) && c.dims.value(i).split(',').any(|d| d == name)
                })
            })
        };
        for n in self.view.names() {
            if n != name && (rides_in(&presented, n) || rides_in(&plan.rows, n)) {
                return Ok(None);
            }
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
        let whole: Vec<bool> = (0..m.rel.len())
            .map(|j| !m.rel.rows.modified.value(j))
            .collect();
        let kept = m.ranged.clone().unwrap_or_else(|| whole.clone());
        let ranged = under.value_ranges_on(name).then_some(kept.clone());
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
            parent: (),
            outer: under,
            raw: true,
            starts: m.starts,
            origins: member_origins(m.origins, &ranged, &kept),
            ranged,
            restated: m.restated,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::replay::Sel;
    use crate::catalog::residual::Given;
    use crate::plan::output::Member;
    use crate::relation::codec::tests::numeric;
    use crate::relation::defs::Bound;
    use crate::relation::strings;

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
        }
    }

    #[test]
    fn presented_rows_start_where_their_selections_leave_them() {
        let over = |r: &Residuals, enveloped| presented((rows(), rows()), r, ("x", enveloped), ());
        // a plain range on the dimension: each row keeps its range, unplaced
        let plain = over(&on(&["x"], true, false), false);
        assert_eq!(plain.ranged, Some(vec![true, false]));
        assert_eq!(plain.starts, [Origin::Unknown, Origin::Unknown]);
        assert_eq!(plain.origins, plain.starts);
        // a selection elsewhere leaves the dimension's labels the sources'
        let elsewhere = over(&on(&["y"], true, false), false);
        assert_eq!(elsewhere.ranged, None);
        assert_eq!(elsewhere.starts, [Origin::Source, Origin::Source]);
        // none at all: unplaced, but a row its trim leaves whole states its start
        let none = over(&Residuals::default(), false);
        assert_eq!(none.starts, [Origin::Unknown, Origin::Unknown]);
        assert_eq!(none.ranged, Some(vec![true, false]));
        let units = over(&on(&["x"], false, false), false);
        assert_eq!(units.origins, [Origin::Source, Origin::Unknown]);
        // envelopes the frame keeps place every row
        let kept = over(&on(&["x"], true, false), true);
        assert_eq!(kept.starts, [Origin::Source, Origin::Source]);
        assert!(!kept.raw && kept.outer.is_empty());
        assert_eq!(kept.index_rows, [Some(0), Some(1)]);
    }

    #[test]
    fn rows_taken_keep_what_is_known_of_each() {
        let over = presented((rows(), rows()), &Residuals::default(), ("x", false), ());
        let taken = over.taking(&[1, 1, 0]);
        assert_eq!(taken.rel.rows.patch_row.values(), &[2, 2, 1]);
        assert_eq!(taken.ranged, Some(vec![false, false, true]));
        assert_eq!(taken.index_rows, [Some(1), Some(1), Some(0)]);
        let kept = taken.keeping(&[true, false, true]);
        assert_eq!(kept.rel.rows.patch_row.values(), &[2, 1]);
        assert_eq!(kept.read_at(&[1]).1, [(1, 1)]);
        assert!(kept.index_runs("x").values().all(Vec::is_empty));
        let trimmed = kept.trimmed(&on(&["x", "y"], true, false));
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
    fn collapsed_members_take_the_plans_selections_then_the_views() {
        let plan = plan(Mode::Concat, Conflict::Raise);
        let (parent, view) = (on(&["x"], true, false), on(&["w", "x"], false, false));
        let none = Residuals::default();
        let c = of(&plan, (&none, &parent, &view), (false, false));
        let presented = numeric(&[(2, 0, &[("x", 5.0, 9.0, 1.0, 5)])]);
        let over = c.collapsed("x", Arc::new(presented)).unwrap().unwrap();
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
        assert!(c.collapsed("x", Arc::new(riding)).unwrap().is_none());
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
        // the outputs presented in reverse, each its own runs
        let mut presented = numeric(&[
            (2, 0, &[("x", 5.0, 9.0, 1.0, 5)]),
            (1, 1, &[("x", 0.0, 4.0, 1.0, 5)]),
        ]);
        let run = |count| RunRow {
            count,
            min: None,
            max: None,
            step: None,
        };
        let defs = Arc::make_mut(&mut presented.defs);
        for (k, def) in defs.items.iter_mut().enumerate() {
            def.runs = vec![run(k as i64 + 2), run(1)];
        }
        let over = c.collapsed("x", Arc::new(presented)).unwrap().unwrap();
        // the carried selections, not the parent's, then the view's: plain
        // ranges on the dimension, so the members keep theirs
        assert_eq!(over.outer.names().collect::<Vec<_>>(), ["x", "x"]);
        assert_eq!(over.ranged, Some(vec![true, false]));
        assert_eq!(over.rel.rows.patch_row.values(), &[1, 2]);
        assert_eq!(over.index_rows, [Some(1), Some(0)]);
        // they read their coordinates and runs at their outputs' rows
        let (at, rows) = over.read_at(&[0, 1]);
        assert_eq!(at.rows.patch_row.values(), &[2, 1]);
        assert_eq!(rows, [(0, 1), (1, 0)]);
        assert_eq!(over.parents().rows, over.index_rows);
        let runs = over.index_runs("x");
        assert_eq!(runs[&0].iter().map(|r| r.count).collect::<Vec<_>>(), [3, 1]);
        assert_eq!(runs[&1].iter().map(|r| r.count).collect::<Vec<_>>(), [2, 1]);
        // the dimensions they trim are their own selections', whatever the
        // view's
        let none = Residuals::default();
        assert_eq!(over.trimmed(&none), HashSet::from(["x".to_string()]));
    }
}
