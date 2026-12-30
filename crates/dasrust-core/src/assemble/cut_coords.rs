//! The coordinates a view's selections cut, stated as its patches load them
//! (dascore's `with_cut_coords`). A row keeps the identities of its source's
//! coordinates, which say nothing of the samples a selection leaves, and
//! rows are planned together by those identities. So a cut coordinate takes
//! the identity of the labels left, where the row tells them, its patch is
//! at hand or its source was read already. A file is read for it only where
//! a plan's labels of no step are cut again.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use super::frames::{Frames, Sources, no_labels};
use crate::catalog::live::definition;
use crate::catalog::replay::{Sel, known};
use crate::catalog::residual::Residuals;
use crate::coords::Coord;
use crate::coords::build::labelled;
use crate::manager::CoordManager;
use crate::plan::derived::JOINED;
use crate::relation::coords::Envelope;
use crate::relation::defs::Defs;
use crate::relation::{Def, Relation, text_at};

/// Rows holding equal coordinates along a dimension, which one selection
/// cuts alike.
struct Alike {
    rows: Vec<usize>,
    /// The columns of the coordinates they hold along it, and its own.
    on: Vec<usize>,
    own: Option<usize>,
    /// What each loads as, by its column, where that is known.
    loads: HashMap<usize, Def>,
}

/// A row's coordinate stated anew.
struct Told {
    row: usize,
    column: usize,
    /// Its definition, cut to what is left.
    code: u32,
    /// The envelope of the labels left, where they are known.
    left: Option<Envelope>,
}

impl<P, S: Sources> Frames<P, S> {
    /// State the coordinates the view's selections cut on other dimensions
    /// than `planned` as they load. A dimension whose labels nothing at hand
    /// tells shares its identity only with the same cut of an equal source;
    /// a coordinate riding it is unknown to the plan then, for loading to
    /// compare; what the outputs state of one is their members' affair.
    /// The labels of a plan's row which states no identity of them are read
    /// then, where another row's have the same ends, which tell neither.
    pub fn beside(&mut self, planned: &str) -> Result<(), S::Error> {
        self.cut_beside(planned)?;
        if self.sources.shares()? {
            return Ok(());
        }
        let rel = self.over.working.clone();
        let (mut defs, mut told) = (rel.defs.clone(), vec![]);
        for (c, col) in rel.coords.iter().enumerate() {
            let there = |i: &usize| rel.has_dim(*i, &col.name) && col.only_labels(*i);
            let nameless = |i: &usize| there(i) && rel.identity(c, *i).is_none();
            let (n, name) = (rel.len(), &*col.name);
            if name == planned || !(0..n).any(|i| nameless(&i)) {
                continue;
            }
            let ends = |i: usize| {
                format!(
                    "{:?}",
                    (&rel.rows.dims.value(i), col.lo.get(i), col.hi.get(i))
                )
            };
            let mut rows: HashMap<String, usize> = HashMap::new();
            for i in (0..n).filter(there) {
                *rows.entry(ends(i)).or_default() += 1;
            }
            // those a plan joined are alike in whatever pieces it did
            let mut alike: HashMap<Arc<str>, Arc<str>> = HashMap::new();
            for row in (0..n).filter(|i| nameless(i) && rows[&ends(*i)] > 1) {
                let read = self.read(row, name, true)?;
                let Some(coord) = read.filter(|x| !no_labels(x)) else {
                    continue;
                };
                let def = definition(&coord, usize::MAX)?;
                let of = rel.defs.get(col.def.value(row));
                let left = match &coord {
                    Coord::Numeric(x) if of.key.starts_with(JOINED) => {
                        let whole = labelled(x.labels()?, def.units.clone(), 1)?;
                        let first = alike.entry(definition(&whole, 1)?.key);
                        of.cut_to(first.or_insert_with(|| def.key.clone()))
                    }
                    _ => of.cut_to(&def.key),
                };
                told.push(Told {
                    row,
                    column: c,
                    code: Arc::make_mut(&mut defs).own(left),
                    left: None,
                });
            }
        }
        if !told.is_empty() {
            self.state(&told, defs);
        }
        Ok(())
    }

    /// The coordinates the selections cut there, as `beside` states them.
    fn cut_beside(&mut self, planned: &str) -> Result<(), S::Error> {
        let rel = self.over.working.clone();
        let axes = cut_axes(&rel, planned, &self.residuals);
        if axes.is_empty() {
            return Ok(());
        }
        let mut defs = rel.defs.clone();
        let (mut dimensions, mut riders) = (vec![], vec![]);
        let mut unknown: Vec<Vec<usize>> = vec![vec![]; rel.coords.len()];
        for (axis, rows) in axes {
            for (c, col) in rel.coords.iter().enumerate() {
                let wide = |i: usize| {
                    let dims = text_at(&col.dims, i);
                    let on = |dim: &str| dims.split(',').any(|d| d == dim);
                    dims != axis && on(&axis) && !on(planned)
                };
                unknown[c].extend(rows.iter().filter(|&&i| col.held(i) && wide(i)));
            }
            let mut cuts = alike(&rel, &rows, &axis);
            for a in &mut cuts {
                a.loads = self.loads(a.rows[0], &axis, &a.on)?;
            }
            let marks: Vec<_> = (cuts.iter())
                .map(|a| mark(&rel, a, &self.residuals))
                .collect();
            share(&mut cuts, &marks);
            for (a, mark) in cuts.iter().zip(marks) {
                for &c in &a.on {
                    let (left, own) = (a.loads.get(&c), Some(c) == a.own);
                    let key = match (left, own) {
                        (Some(def), _) => def.key.clone(),
                        (None, true) => match &mark {
                            Some(mark) => mark.clone(),
                            None => continue,
                        },
                        (None, false) => {
                            unknown[c].extend(&a.rows);
                            continue;
                        }
                    };
                    let of = rel.defs.get(rel.coords[c].def.value(a.rows[0]));
                    let code = Arc::make_mut(&mut defs).own(of.cut_to(&key));
                    let told = |&row: &usize| Told {
                        row,
                        column: c,
                        code,
                        left: left.map(Envelope::of),
                    };
                    let out = if own { &mut dimensions } else { &mut riders };
                    out.extend(a.rows.iter().map(told));
                }
            }
        }
        self.state(&dimensions, defs);
        let working = Arc::make_mut(&mut self.over.working);
        restate(working, &riders);
        for (c, rows) in unknown.iter().enumerate() {
            working.forget(c, rows);
        }
        Ok(())
    }

    /// State these on the rows planned over and on those their members load
    /// from.
    fn state(&mut self, told: &[Told], defs: Arc<Defs>) {
        for rel in [&mut self.over.working, &mut self.over.rel] {
            let rel = Arc::make_mut(rel);
            rel.defs = defs.clone();
            restate(rel, told);
        }
    }

    /// What row `i` loads of the coordinates in the columns `on`, all those
    /// it holds along `axis`: as the row tells them, where it tells each one
    /// the selections go by; else as its patch at hand, or its source where
    /// the plan read it, does. The labels of a plan's row which state no step
    /// along `axis` are read where nothing else tells them.
    fn loads(
        &mut self,
        i: usize,
        axis: &str,
        on: &[usize],
    ) -> Result<HashMap<usize, Def>, S::Error> {
        let rel = self.over.working.clone();
        let named = |c: usize| &*rel.coords[c].name;
        let mut out = HashMap::new();
        if followed(&self.residuals) {
            let told = |c: usize| definition(&Coord::Numeric(known(&rel, c, i)?), usize::MAX).ok();
            out.extend(on.iter().filter_map(|&c| Some((c, told(c)?))));
        }
        // one a selection cut under a plan, read since, tells what the
        // others the row states still hold
        let mut lens = out.values().map(|d: &Def| d.len);
        let first = lens.next();
        let agree = lens.all(|n| Some(n) == first);
        let by = |c: usize| named(c) == axis || self.residuals.names().any(|n| n == named(c));
        let sure = agree && on.iter().all(|&c| !by(c) || out.contains_key(&c));
        if !sure {
            out.clear();
        }
        if let (true, Some(at)) = (out.len() < on.len(), self.over.index_rows[i]) {
            let read = (!sure).then(|| self.read_of(at)).flatten();
            let read = match read {
                None if agree => self.sources.at_hand(&self.over.index, at)?,
                read => read,
            };
            for &c in on {
                let held = read.as_ref().and_then(|m| m.entry(named(c)));
                let held = held.filter(|e| !no_labels(&e.coord) && !out.contains_key(&c));
                let def = held.and_then(|e| definition(&e.coord, usize::MAX).ok());
                out.extend(def.map(|def| (c, def)));
            }
        }
        // the ends of a plan's labels don't tell which of them it still holds
        let own = on.iter().copied().find(|&c| named(c) == axis);
        let own = own.filter(|&c| !out.contains_key(&c) && rel.coords[c].step.is_blank(i));
        if let Some(c) = own
            && !self.sources.shares()?
        {
            let read = self.read(i, axis, true)?.filter(|x| !no_labels(x));
            out.extend(read.and_then(|x| Some((c, definition(&x, usize::MAX).ok()?))));
        }
        Ok(out)
    }

    /// The coordinates the plan read of the source at row `at` of its index.
    fn read_of(&self, at: usize) -> Option<Arc<CoordManager>> {
        let mut read = self.residuals.names().map(|n| (at, n.to_string()));
        read.find_map(|place| self.held.get(&place)?.clone())
    }
}

/// The dimensions but `planned` on which a coordinate the selections name
/// lies alone, each with the rows they may cut there.
fn cut_axes(rel: &Relation, planned: &str, residuals: &Residuals) -> BTreeMap<String, Vec<usize>> {
    let mut out: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let named: HashSet<&str> = residuals.names().collect();
    let rows = &rel.rows;
    let cut = |i: &usize| rows.modified.value(*i) || rows.forgot.value(*i);
    let cut: Vec<usize> = match named.is_empty() {
        true => vec![],
        false => (0..rel.len()).filter(cut).collect(),
    };
    for col in rel.coords.iter().filter(|c| named.contains(&*c.name)) {
        for &i in cut.iter().filter(|&&i| col.held(i)) {
            let axis = text_at(&col.dims, i);
            if axis.is_empty() || axis == planned || axis.contains(',') {
                continue;
            }
            match out.get_mut(axis) {
                Some(rows) => rows.push(i),
                None => {
                    out.insert(axis.to_string(), vec![i]);
                }
            }
        }
    }
    for rows in out.values_mut() {
        rows.sort_unstable();
        rows.dedup();
    }
    out
}

/// The rows by the coordinates they hold along `axis`; one a coordinate of
/// which states no identity is like no other.
fn alike(rel: &Relation, rows: &[usize], axis: &str) -> Vec<Alike> {
    let mut seen: HashMap<Vec<(usize, u32)>, usize> = HashMap::new();
    let mut out: Vec<Alike> = vec![];
    for &i in rows {
        let columns = rel.coords.iter().enumerate();
        let there = columns.filter(|(_, c)| c.held(i) && text_at(&c.dims, i) == axis);
        let held: Vec<(usize, u32)> = there.map(|(c, x)| (c, x.def.value(i))).collect();
        let on: Vec<usize> = held.iter().map(|(c, _)| *c).collect();
        let sure = on.iter().all(|&c| rel.identity(c, i).is_some());
        match seen.get(&held).filter(|_| sure) {
            Some(&at) => out[at].rows.push(i),
            None => {
                seen.insert(held, out.len());
                let own = on.iter().copied().find(|&c| *rel.coords[c].name == *axis);
                out.push(Alike {
                    rows: vec![i],
                    on,
                    own,
                    loads: HashMap::new(),
                });
            }
        }
    }
    out
}

/// Whether the rows tell what each selection leaves: samples picked one by
/// one they do not follow.
fn followed(residuals: &Residuals) -> bool {
    let picked = |x: &Sel| matches!(x, Sel::Opaque);
    !(residuals.log().iter()).any(|s| s.samples && s.coords.iter().any(|(_, x)| picked(x)))
}

/// What identifies the cut of a dimension nothing tells the labels of: its
/// source's coordinate, and those riding it whose values a selection goes
/// by, a coordinate of no identity by the range it spans. None where the
/// dimension itself states none.
fn mark(rel: &Relation, a: &Alike, residuals: &Residuals) -> Option<Arc<str>> {
    let (i, own) = (a.rows[0], a.own?);
    let mut parts = vec![rel.identity(own, i)?.to_string()];
    let valued = residuals.log().iter().filter(|s| !s.samples);
    let valued: HashSet<&str> = valued
        .flat_map(|s| s.coords.iter().map(|(n, _)| &**n))
        .collect();
    let by = |c: &&usize| **c != own && valued.contains(&*rel.coords[**c].name);
    for &c in a.on.iter().filter(by) {
        let col = &rel.coords[c];
        let ends = || format!("{:?}", (col.lo.get(i), col.hi.get(i)));
        let id = rel.identity(c, i).map_or_else(ends, |id| id.to_string());
        parts.push(format!("{}={id}", col.name));
    }
    Some(Arc::from(format!("cut:{}", parts.join("|"))))
}

/// Let cuts marked alike state one identity, made for each or for none: one
/// source may be in memory and in a file, where its cut is not told.
/// Nothing says that cuts of no mark are equal.
fn share(cuts: &mut [Alike], marks: &[Option<Arc<str>>]) {
    let mut marked: HashMap<&Option<Arc<str>>, Vec<usize>> = HashMap::new();
    for (k, mark) in marks.iter().enumerate() {
        marked.entry(mark).or_default().push(k);
    }
    for (mark, group) in marked {
        let load = |k: &usize| cuts[*k].loads.get(&cuts[*k].own?).cloned();
        let made: Vec<Def> = group.iter().filter_map(load).collect();
        if made.is_empty() || made.len() == group.len() {
            continue;
        }
        for k in group {
            let Some(own) = cuts[k].own else { continue };
            if mark.is_some() {
                cuts[k].loads.entry(own).or_insert_with(|| made[0].clone());
            } else {
                cuts[k].loads.remove(&own);
            }
        }
    }
}

/// State these coordinates on the rows.
fn restate(rel: &mut Relation, told: &[Told]) {
    for (c, col) in rel.coords.iter_mut().enumerate() {
        let here = || told.iter().filter(|t| t.column == c);
        col.recode(&here().map(|t| (t.row, t.code)).collect::<Vec<_>>());
        let left = here().filter_map(|t| Some((t.row, t.left.clone()?)));
        col.restate(&left.collect::<Vec<_>>());
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::BooleanArray;

    use super::*;
    use crate::assemble::over::presented;
    use crate::catalog::replay::Selection;
    use crate::catalog::residual::Given;
    use crate::error::{Error, Result as CoreResult};
    use crate::manager::build::of_coords;
    use crate::relation::codec::tests::numeric;
    use crate::relation::defs::Bound;
    use crate::relation::{Bounds, Family, strings};
    use crate::values::Column;

    /// The labels each row loads of `d` where its patch is at hand, and ten
    /// times those of `r`, which rides it.
    struct Patches {
        labels: Vec<Option<Vec<f64>>>,
        /// Whether the rows are of no plan's, of which files may be read.
        shares: bool,
    }

    impl Sources for Patches {
        type Error = Error;

        fn coords(
            &mut self,
            rel: &Relation,
            i: usize,
            _: &str,
            _: bool,
        ) -> CoreResult<Option<Arc<CoordManager>>> {
            assert!(!self.shares, "no file is read");
            self.at_hand(rel, i)
        }

        fn at_hand(&mut self, _: &Relation, i: usize) -> CoreResult<Option<Arc<CoordManager>>> {
            let of = |labels: &Vec<f64>| {
                let times = |by: f64| labels.iter().map(|x| x * by).collect();
                let coord = |by: f64| labelled(&Column::f64s(times(by)), None, 256);
                let held = vec![("d", None, coord(1.0)?), ("r", Some("d"), coord(10.0)?)];
                of_coords(held, &["d"], 256).map(Arc::new)
            };
            self.labels[i].as_ref().map(of).transpose()
        }

        fn cut_before(&self, rel: &Relation, _: &str) -> CoreResult<Vec<bool>> {
            Ok(vec![false; rel.len()])
        }

        fn shares(&self) -> CoreResult<bool> {
            Ok(self.shares)
        }
    }

    /// Rows a range on `d` left 2 to 5 of: each source's greatest label of
    /// it, its step where it has one, and its identity; `r`, of no step,
    /// rides it, and `t` is another dimension.
    fn frames(
        sources: &[(f64, Option<f64>, &str)],
        at_hand: Vec<Option<Vec<f64>>>,
    ) -> Frames<(), Patches> {
        let nan = f64::NAN;
        let held: Vec<_> = (sources.iter().enumerate())
            .map(|(k, &(hi, step, _))| {
                let t = k as f64 * 10.0;
                [
                    ("t", t, t + 9.0, 1.0, 10),
                    ("d", 0.0, hi, step.unwrap_or(nan), hi as i64 + 1),
                    ("r", 0.0, hi * 10.0, nan, hi as i64 + 1),
                ]
            })
            .collect();
        let rows: Vec<_> = (held.iter().enumerate())
            .map(|(k, held)| (k as i64 + 1, k as i64, held.as_slice()))
            .collect();
        let mut rel = numeric(&rows);
        let n = sources.len();
        rel.rows.dims = strings(vec![Some("t,d"); n]);
        rel.rows.modified = BooleanArray::from(vec![true; n]);
        rel.coords[2].dims = strings(vec![Some("d"); n]);
        rel.coords[2].step = Bounds::of(Family::Num, vec![None; n]);
        let steps = sources.iter().map(|s| s.1.map(Bound::Num));
        rel.coords[1].step = Bounds::of(Family::Num, steps);
        let left = (Bound::Num(2.0), Bound::Num(5.0));
        let ends: Vec<_> = (0..n).map(|i| (i, left.clone())).collect();
        rel.coords[1].restate_ends(&ends);
        let defs = Arc::make_mut(&mut rel.defs);
        for (k, (_, step, id)) in sources.iter().enumerate() {
            defs.items[3 * k + 1].key = Arc::from(format!("fp:{id}"));
            defs.items[3 * k + 2].key = Arc::from(format!("fp:rider of {id}"));
            for of in [1 + step.is_some() as usize, 2] {
                let def = &mut defs.items[3 * k + of];
                (def.step, def.exact) = (None, false);
            }
        }
        let residuals = Residuals::new(vec![range("d", false)]);
        let rel = Arc::new(rel);
        let over = presented((rel.clone(), rel), &residuals, "t", ());
        let shares = true;
        let labels = at_hand;
        Frames::new(over, &residuals, Patches { labels, shares })
    }

    /// A selection of `name`, by samples or a range of values.
    fn range(name: &str, samples: bool) -> (Selection, Vec<Given>) {
        let positions = Sel::Samples(Some(2), Some(6));
        let sel = Selection {
            coords: vec![(name.into(), if samples { positions } else { Sel::Opaque })],
            samples,
            relative: false,
            bare: vec![true],
        };
        let given = Given {
            plain: !samples,
            all: false,
            value: Arc::new(()),
        };
        (sel, vec![given])
    }

    /// Each row's identity of the coordinate in a column.
    fn ids(rel: &Relation, column: usize) -> Vec<Arc<str>> {
        let id = |i| rel.identity(column, i).unwrap();
        (0..rel.len()).map(id).collect()
    }

    fn ends(rel: &Relation, column: usize, i: usize) -> (Option<Bound>, Option<Bound>) {
        (rel.coords[column].lo.get(i), rel.coords[column].hi.get(i))
    }

    #[test]
    fn equal_labels_left_of_two_sources_share_an_identity() {
        let mut frames = frames(
            &[(9.0, Some(1.0), "a"), (19.0, Some(1.0), "b")],
            vec![None; 2],
        );
        frames.beside("t").unwrap();
        let (planned, base) = (&frames.over.working, &frames.over.rel);
        let found = ids(planned, 1);
        assert!(found[0] == found[1] && found[0].starts_with("fp:"));
        assert_eq!(ids(base, 1), found);
        // a load still reads by what its source holds
        let of = |i| base.defs.get(base.coords[1].def.value(i)).data_id();
        assert_eq!([of(0), of(1)], [Some("a"), Some("b")]);
        // nothing tells what is left of the rider; its outputs state it as
        // before
        assert_eq!(planned.unknown("r"), [true, true]);
        assert_eq!(base.unknown("r"), [false, false]);
    }

    #[test]
    fn a_cut_nothing_tells_is_named_by_what_is_cut() {
        let sources = [(9.0, None, "a"), (9.0, None, "a"), (9.0, None, "b")];
        let mut cut = frames(&sources, vec![None; 3]);
        cut.beside("t").unwrap();
        let found = ids(&cut.over.working, 1);
        assert_eq!(found[..2], ["cut:fp:a".into(), "cut:fp:a".into()]);
        assert_eq!(&*found[2], "cut:fp:b");
        // with the riders whose values a selection goes by
        for (samples, mark) in [(false, "cut:fp:a|r=fp:rider of a"), (true, "cut:fp:a")] {
            let mut cut = frames(&sources, vec![None; 3]);
            cut.residuals = Residuals::new(vec![range("r", samples)]);
            cut.beside("t").unwrap();
            assert_eq!(&*ids(&cut.over.working, 1)[0], mark);
        }
        // the planned dimension keeps its source's identity
        let mut along = frames(&sources, vec![None; 3]);
        along.beside("d").unwrap();
        assert_eq!(&*ids(&along.over.working, 1)[0], "fp:a");
    }

    #[test]
    fn coordinates_of_a_row_that_disagree_tell_nothing() {
        let stated = |ends: (f64, f64)| {
            let mut cut = frames(&[(9.0, Some(1.0), "a")], vec![Some(vec![3.0])]);
            cut.residuals = Residuals::new(vec![range("r", false)]);
            let rel = Arc::make_mut(&mut cut.over.working);
            let ten = || Some(Bound::Num(10.0));
            rel.coords[2].step = Bounds::of(Family::Num, [ten()]);
            rel.coords[2].restate_ends(&[(0, (Bound::Num(ends.0), Bound::Num(ends.1)))]);
            let def = &mut Arc::make_mut(&mut rel.defs).items[2];
            (def.step, def.exact) = (ten(), true);
            cut.beside("t").unwrap();
            let planned = &cut.over.working;
            (ids(planned, 1).remove(0), planned.unknown("r"))
        };
        // four labels of each
        let (id, unknown) = stated((20.0, 50.0));
        assert!(id.starts_with("fp:") && unknown == [false]);
        // four of the dimension, two of what rides it
        let (id, unknown) = stated((20.0, 30.0));
        assert_eq!(&*id, "cut:fp:a|r=fp:rider of a");
        assert_eq!(unknown, [true]);
    }

    #[test]
    fn labels_a_plan_does_not_identify_are_read() {
        let sources = [(9.0, None, "a"); 4];
        let (one, two) = (vec![2.0, 3.0, 5.0], vec![2.0, 4.0, 5.0]);
        let labels = [one.clone(), two, one, vec![]].map(Some).to_vec();
        let mut plan = frames(&sources, labels);
        plan.residuals = Residuals::default();
        let defs = |plan: &mut Frames<(), Patches>| {
            for rel in [&mut plan.over.working, &mut plan.over.rel] {
                for def in &mut Arc::make_mut(&mut Arc::make_mut(rel).defs).items {
                    def.key = Arc::from(def.key.replace("fp:", "sum:"));
                }
            }
        };
        defs(&mut plan);
        // of a view of no plan nothing is read
        plan.beside("t").unwrap();
        let id = |plan: &Frames<_, _>, i| plan.over.rel.identity(1, i);
        assert_eq!(id(&plan, 0), None);
        plan.sources.shares = false;
        plan.beside("t").unwrap();
        let found = [0, 1, 2].map(|i| id(&plan, i).unwrap());
        assert!(found[0].starts_with("fp:") && found[0] == found[2] && found[0] != found[1]);
        // one the selections emptied names none
        assert_eq!(id(&plan, 3), None);
        assert_eq!(id(&plan, 0), plan.over.working.identity(1, 0));
    }

    #[test]
    fn a_patch_at_hand_tells_for_the_same_cut_of_a_file() {
        let sources = [(9.0, None, "a"), (9.0, None, "a"), (9.0, None, "b")];
        let left = vec![Some(vec![3.0, 4.0, 4.5]), None, None];
        let mut cut = frames(&sources, left);
        cut.beside("t").unwrap();
        let (planned, base) = (&cut.over.working, &cut.over.rel);
        let found = ids(planned, 1);
        assert!(found[0] == found[1] && found[0].starts_with("fp:"));
        assert_eq!(&*found[2], "cut:fp:b");
        let num = |lo: f64, hi: f64| (Some(Bound::Num(lo)), Some(Bound::Num(hi)));
        for i in [0, 1] {
            assert_eq!(ends(planned, 1, i), num(3.0, 4.5));
            assert_eq!(ends(base, 1, i), num(3.0, 4.5));
        }
        assert_eq!(ends(base, 1, 2), num(2.0, 5.0));
        // its rider is known where the patch itself is
        assert_eq!(planned.unknown("r"), [false, true, true]);
        assert_eq!(ends(planned, 2, 0), num(30.0, 45.0));
        assert_eq!(ends(base, 2, 0), num(0.0, 90.0));
    }
}
