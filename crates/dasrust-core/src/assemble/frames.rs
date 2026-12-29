//! The rows a plan is made over, cut to what only their sources tell
//! (`Spool._plan_frames`). The index holds the ends of a coordinate with no
//! step and the runs of an uneven one, not which labels a selection keeps
//! of either: such a row is read, once for rows holding equal coordinates,
//! as it loads.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use arrow_array::BooleanArray;

use super::over::Over;
use crate::catalog::residual::Residuals;
use crate::coords::Coord;
use crate::coords::numeric::NumericCoord;
use crate::coords::run::Run;
use crate::error::{Error, Kind, Result as CoreResult};
use crate::manager::CoordManager;
use crate::plan::emptied;
use crate::plan::labels::stepless_rows;
use crate::plan::unseen::unseen;
use crate::relation::defs::{RunRow, Terms};
use crate::relation::{Def, Relation, unread_runs};
use crate::values::Column;
use crate::values::text::py_repr;

/// What the spool planned over tells of its rows.
pub trait Sources {
    type Error: From<Error>;

    /// Row `i`'s coordinates as it loads, at least `name`, of no labels
    /// where the selections leave none; None where its source no longer
    /// tells. `told` where the plan says it read them.
    fn coords(
        &mut self,
        rel: &Relation,
        i: usize,
        name: &str,
        told: bool,
    ) -> Result<Option<Arc<CoordManager>>, Self::Error>;

    /// Row `i`'s coordinates as it loads, where no file is read for them;
    /// None where one is, or where loading refuses the selections.
    fn at_hand(
        &mut self,
        rel: &Relation,
        i: usize,
    ) -> Result<Option<Arc<CoordManager>>, Self::Error>;

    /// Per row, whether it is the output of a plan made after a selection
    /// cut `name`: one of no step states it as that selection left it
    /// stated (`cut_before_plans`).
    fn cut_before(&self, rel: &Relation, name: &str) -> Result<Vec<bool>, Self::Error>;

    /// Whether rows stating equal coordinates load equal ones, as a plan's
    /// outputs may not.
    fn shares(&self) -> Result<bool, Self::Error>;
}

/// How a plan takes its rows along a dimension.
#[derive(Clone, Copy, PartialEq)]
pub enum Taken {
    /// In one piece.
    Whole,
    /// Cut between their segments, as the index states them.
    Segments,
    /// Cut so, each segment on its exact grid: those whose steps the index
    /// rounds are read.
    Exact,
}

/// Why a row's coordinate is read.
#[derive(Clone, Copy, PartialEq)]
enum Why {
    /// The index holds not all its runs.
    Capped,
    /// Only its labels tell what a selection keeps.
    Unseen,
    /// The index rounds a run's step.
    Rounded,
}

/// The rows of a plan, and what was read of their sources.
pub struct Frames<P, S> {
    pub over: Over<P>,
    pub sources: S,
    pub(super) residuals: Residuals,
    /// What was read of each coordinate, by the row it was read at and its
    /// name.
    pub(super) held: HashMap<(usize, String), Option<Arc<CoordManager>>>,
    /// Where it was read for rows holding equal ones.
    alike: HashMap<Vec<Arc<str>>, (usize, String)>,
}

impl<P, S: Sources> Frames<P, S> {
    /// The rows of `over`, which the view's `residuals` select.
    pub fn new(over: Over<P>, residuals: &Residuals, sources: S) -> Self {
        Frames {
            over,
            sources,
            residuals: residuals.clone(),
            held: HashMap::new(),
            alike: HashMap::new(),
        }
    }

    /// The dimensions the selections the rows load under trim, whose
    /// identities no longer describe what loads.
    pub fn stale(&self) -> HashSet<String> {
        self.over.trimmed(&self.residuals)
    }

    /// Row `i`'s coordinate `name` as it loads, read at most once, `told`
    /// where the plan says it read it.
    pub(super) fn read(
        &mut self,
        i: usize,
        name: &str,
        told: bool,
    ) -> Result<Option<Coord>, S::Error> {
        let Some(at) = self.over.index_rows[i] else {
            return Ok(None);
        };
        let place = (at, name.to_string());
        if !self.held.contains_key(&place) {
            let index = &self.over.index;
            let shared = (self.sources.shares()?).then(|| source(index, at, name, &self.residuals));
            let first = match shared.flatten() {
                Some(key) => self.alike.entry(key).or_insert(place.clone()).clone(),
                None => place.clone(),
            };
            let found = match self.held.get(&first) {
                Some(found) => found.clone(),
                None => self.sources.coords(index, at, name, told)?,
            };
            self.held.insert(place.clone(), found);
        }
        Ok(named(self.held[&place].as_deref(), name))
    }

    /// Leave out the rows the selections emptied, which hold nothing to
    /// plan along `planned` (`_drop_emptied`): one holding a selected
    /// coordinate of no step is judged by its labels, but along `planned`
    /// where `cut` is to tell it, as in a report. `enveloped` tells the names
    /// whose untrimmed first labels the rows keep besides.
    pub fn unemptied(
        &mut self,
        planned: &str,
        cut: bool,
        mut enveloped: impl FnMut(&str) -> Result<bool, S::Error>,
    ) -> Result<(), S::Error> {
        let (mut selected, mut known) = (vec![], vec![]);
        let residuals = self.residuals.clone();
        for name in residuals.names() {
            if !selected.contains(&name) {
                selected.push(name);
                known.extend((name != planned && enveloped(name)?).then_some(name));
            }
        }
        let along = (planned, self.over.origins.as_slice());
        let along = selected.contains(&planned).then_some(along);
        let mut keep = emptied::kept(&self.over.working, along, &known);
        let marked = self.over.working.rows.emptied.clone();
        for (i, name) in emptied::stepless(&self.over.working, &selected) {
            let told = cut && name == planned;
            if !told && !marked.value(i) && self.read(i, name, true)?.is_some_and(|c| no_labels(&c))
            {
                keep[i] = false;
            }
        }
        self.over.keep(&keep);
        Ok(())
    }

    /// Give each row whose labels along `name` only its source tells the
    /// ends, step and runs it loads with (`_with_runs`): one a selection cut
    /// where its runs place no label, one of more runs than the index holds,
    /// and one whose steps it rounds. Of the last two only those a selection
    /// cut are read for rows taken whole.
    pub fn cut(&mut self, name: &str, taken: Taken) -> Result<(), S::Error> {
        let whole = taken == Taken::Whole;
        let rel = self.over.working.clone();
        let capped = unread_runs(&rel, name).into_iter();
        let capped = capped.filter(|&i| !whole || rel.rows.modified.value(i));
        let mut rows: BTreeMap<usize, Why> = capped.map(|i| (i, Why::Capped)).collect();
        if taken != Taken::Segments {
            let rounded = rounded(&rel, name).into_iter();
            let rounded = rounded.filter(|&i| !whole || rel.rows.modified.value(i));
            rows.extend(rounded.map(|i| (i, Why::Rounded)));
        }
        let planned = self.sources.cut_before(&self.over.index, name)?;
        let at = &self.over.index_rows;
        let before = |i: usize| at[i].is_some_and(|k| planned[k]);
        let cut = unseen(&rel, name, (&self.residuals, self.over.raw), before);
        rows.extend(cut.into_iter().map(|i| (i, Why::Unseen)));
        if rows.is_empty() {
            return Ok(());
        }
        let (mut keep, mut told) = (vec![true; rel.len()], vec![]);
        for (i, why) in rows {
            let unseen = why == Why::Unseen;
            match self.read(i, name, unseen)? {
                // patches overlap in it, whose segments only the index tells apart
                Some(Coord::Numeric(coord))
                    if why == Why::Rounded && !(coord.sorted()? || coord.reverse_sorted()?) => {}
                Some(coord) if no_labels(&coord) => keep[i] = false,
                Some(Coord::Numeric(coord)) => told.push((i, coord, why)),
                Some(_) => {}
                None if unseen => return Err(unavailable(name).into()),
                None => {}
            }
        }
        self.restate(name, &told, whole)?;
        self.over.keep(&keep);
        Ok(())
    }

    /// The labels of the rows a run of no step is left in, by row, each as
    /// it loads (`with_labels`), whose dtype the row then states: an earlier
    /// plan may have converted what its members store.
    pub fn labels(&mut self, name: &str) -> Result<HashMap<usize, Column>, S::Error> {
        let mut out = HashMap::new();
        for i in stepless_rows(&self.over.working, name) {
            if let Some(Coord::Numeric(coord)) = self.read(i, name, true)? {
                out.insert(i, coord.labels()?.clone());
            }
        }
        if out.is_empty() {
            return Ok(out);
        }
        let rel = Arc::make_mut(&mut self.over.working);
        for col in rel.coords.iter_mut().filter(|c| *c.name == *name) {
            let own = col.dtype.iter().map(|x| x.map(String::from));
            let read = |i| out.get(&i).map(|x: &Column| x.dtype().to_string());
            col.dtype = (own.enumerate())
                .map(|(i, own)| read(i).filter(|_| col.held(i)).or(own))
                .collect();
        }
        Ok(out)
    }

    /// The planned rows defined along `name` by the coordinates read for
    /// them, each with why it was; one read for its runs, as a collapse's
    /// member that no selection cut, may be a part of what was read, and
    /// takes only those. A row left in one piece is marked trimmed, as its
    /// segments are where rows are cut into them.
    fn restate(
        &mut self,
        name: &str,
        told: &[(usize, Arc<NumericCoord>, Why)],
        whole: bool,
    ) -> CoreResult<()> {
        let raw = self.over.raw;
        let rel = Arc::make_mut(&mut self.over.working);
        let mut defs = rel.defs.clone();
        let mut modified: Vec<bool> = rel.rows.modified.values().iter().collect();
        for col in rel.coords.iter_mut().filter(|c| &*c.name == name) {
            let (mut parts, mut owned) = (vec![], vec![]);
            for (i, coord, why) in told.iter().filter(|t| col.held(t.0)) {
                let own = defs.get(col.def.value(*i));
                let read = loaded(coord, own)?;
                let runs_only = *why == Why::Rounded || (raw && *why == Why::Capped);
                let (def, to) = match runs_only {
                    true => {
                        let mut def = own.clone();
                        (def.runs, def.run_count) = (read.runs, read.run_count);
                        (def, &mut parts)
                    }
                    false => (read, &mut owned),
                };
                to.push((*i, Arc::make_mut(&mut defs).own(def)));
                modified[*i] |= whole;
            }
            col.recode(&parts);
            col.redefine(&owned, &defs);
        }
        rel.defs = defs;
        rel.rows.modified = BooleanArray::from(modified);
        Ok(())
    }
}

/// The definition of a coordinate as a row loads it, listing its runs, be
/// it one, under the identity the row states; the order of its labels is
/// what the index says of its source's, and an exact grid states itself only
/// where a step cannot.
fn loaded(coord: &NumericCoord, own: &Def) -> CoreResult<Def> {
    let mut def = Def::of_numeric(coord, usize::MAX)?;
    def.key = own.key.clone();
    if def.runs.is_empty() {
        def.runs.push(RunRow {
            count: def.len.unwrap_or(0),
            min: def.min.clone(),
            max: def.max.clone(),
            step: def.step.clone().filter(|_| def.exact),
            grid: None,
        });
    }
    // (a grid on a coarse time unit floors a finer one)
    if coord.num_dtype().tick_scale() == Some(1) {
        for (row, run) in def.runs.iter_mut().zip(coord.runs()) {
            if let Run::Exact(g) = run {
                row.grid = Some(Terms::of(g, g.count));
            }
        }
    }
    def.terms = def.terms.filter(|t| t.1 > 1);
    def.direction = own.direction;
    Ok(def)
}

/// The rows of which a run states a step rounded off its spacing.
fn rounded(rel: &Relation, name: &str) -> Vec<usize> {
    let of = |i: usize| rel.coords_named(name).find(|c| c.held(i));
    let runs = |i| of(i).map(|c| &rel.defs.get(c.def.value(i)).runs);
    (0..rel.len())
        .filter(|&i| runs(i).is_some_and(|r| r.iter().any(|r| !r.exact())))
        .collect()
}

/// What tells apart the coordinates row `i`'s `name` is cut with, of a view
/// with these selections (`cut_source`): the identities of those lying
/// where it lies, and, on each dimension a selected coordinate lies on, of
/// all of them where one states no step. None where one has no identity.
fn source(rel: &Relation, i: usize, name: &str, residuals: &Residuals) -> Option<Vec<Arc<str>>> {
    let held: Vec<_> = rel.coords.iter().filter(|c| c.held(i)).collect();
    let on = |name: &str| {
        let c = held.iter().find(|c| &*c.name == name)?;
        Some(c.dims.value(i))
    };
    let mut axes = vec![on(name)?];
    for axis in residuals.names().filter_map(on) {
        let mut there = held.iter().filter(|c| c.dims.value(i) == axis);
        if !axes.contains(&axis) && there.any(|c| c.step.is_blank(i)) {
            axes.push(axis);
        }
    }
    let mut key: Vec<Arc<str>> = vec![name.into()];
    for c in held.iter().filter(|c| axes.contains(&c.dims.value(i))) {
        let id = &rel.defs.get(c.def.value(i)).key;
        if !id.starts_with("fp:") {
            return None;
        }
        key.extend([c.name.clone(), c.dims.value(i).into(), id.clone()]);
    }
    Some(key)
}

/// A coordinate among those read of a source.
fn named(coords: Option<&CoordManager>, name: &str) -> Option<Coord> {
    Some(coords?.entry(name)?.coord.clone())
}

/// Whether a coordinate holds no labels.
pub(super) fn no_labels(coord: &Coord) -> bool {
    coord.shape().contains(&0)
}

fn unavailable(name: &str) -> Error {
    let message = format!(
        "Cannot tell which {} labels a selection keeps: a patch's coordinate metadata is \
         unavailable.",
        py_repr(name)
    );
    Error::text(Kind::MissingPatch, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assemble::over::presented;
    use crate::catalog::replay::{Sel, Selection};
    use crate::catalog::residual::Given;
    use crate::manager::build::of_coords;
    use crate::relation::codec::tests::numeric;
    use crate::relation::defs::Bound;
    use crate::relation::{CoordCol, Family};
    use crate::values::Store;

    /// Sources which tell these labels of every row, or nothing.
    struct Told {
        labels: Option<Vec<f64>>,
        shares: bool,
        /// Each row asked for, and whether the plan was to say it was read.
        asked: Vec<(usize, bool)>,
    }

    impl Sources for Told {
        type Error = Error;

        fn coords(
            &mut self,
            _: &Relation,
            i: usize,
            _: &str,
            told: bool,
        ) -> CoreResult<Option<Arc<CoordManager>>> {
            self.asked.push((i, told));
            let of = |labels: &Vec<f64>| {
                let store = Store::from_column(&Column::f64s(labels.clone()), vec![labels.len()]);
                let coord = NumericCoord::from_labels(Arc::new(store), None)?;
                let held = vec![("x", None, Coord::Numeric(Arc::new(coord)))];
                of_coords(held, &["x"], usize::MAX).map(Arc::new)
            };
            self.labels.as_ref().map(of).transpose()
        }

        fn at_hand(&mut self, _: &Relation, _: usize) -> CoreResult<Option<Arc<CoordManager>>> {
            Ok(None)
        }

        fn cut_before(&self, rel: &Relation, _: &str) -> CoreResult<Vec<bool>> {
            Ok(vec![false; rel.len()])
        }

        fn shares(&self) -> CoreResult<bool> {
            Ok(self.shares)
        }
    }

    /// Three rows along `x` which a range cut, two of equal labels of no
    /// step, the third even.
    fn frames(labels: Option<&[f64]>, shares: bool) -> Frames<(), Told> {
        let nan = f64::NAN;
        let mut rel = numeric(&[
            (1, 0, &[("x", 1.0, 8.0, nan, 5)]),
            (2, 1, &[("x", 1.0, 8.0, nan, 5)]),
            (3, 2, &[("x", 1.0, 8.0, 1.0, 9)]),
        ]);
        rel.rows.modified = BooleanArray::from(vec![true; 3]);
        for def in &mut Arc::make_mut(&mut rel.defs).items[..2] {
            (def.key, def.step, def.exact) = ("fp:odd".into(), None, false);
        }
        let sel = Selection {
            coords: vec![(Arc::from("x"), Sel::Opaque)],
            samples: false,
            relative: false,
            bare: vec![true],
        };
        let given = Given {
            plain: true,
            all: false,
            value: Arc::new(()),
        };
        let residuals = Residuals::new(vec![(sel, vec![given])]);
        let rel = Arc::new(rel);
        let sources = Told {
            labels: labels.map(<[f64]>::to_vec),
            shares,
            asked: vec![],
        };
        let over = presented((rel.clone(), rel), &residuals, "x", ());
        Frames::new(over, &residuals, sources)
    }

    /// The ends and number of runs each planned row states.
    fn stated(rel: &Relation) -> Vec<(Option<Bound>, Option<Bound>, usize)> {
        let col = &rel.coords[0];
        let one = |i| {
            let runs = rel.defs.get(col.def.value(i)).runs.len();
            (col.lo.get(i), col.hi.get(i), runs)
        };
        (0..rel.len()).map(one).collect()
    }

    #[test]
    fn rows_of_no_step_are_judged_by_their_labels() {
        let mut empty = frames(Some(&[]), true);
        empty.unemptied("x", false, |_| Ok(false)).unwrap();
        assert_eq!(empty.over.working.rows.patch_row.values(), &[3]);
        // one read tells two rows holding equal coordinates
        assert_eq!(empty.sources.asked, [(0, true)]);
        let mut apart = frames(Some(&[2.0, 5.0]), false);
        apart.unemptied("x", false, |_| Ok(false)).unwrap();
        assert_eq!(apart.over.working.len(), 3);
        assert_eq!(apart.sources.asked, [(0, true), (1, true)]);
        // a source which no longer tells leaves its row
        let mut gone = frames(None, true);
        gone.unemptied("x", false, |_| Ok(false)).unwrap();
        assert_eq!(gone.over.working.len(), 3);
    }

    #[test]
    fn cut_rows_state_the_labels_their_sources_tell() {
        let mut cut = frames(Some(&[2.0, 3.0, 4.0, 7.0]), true);
        cut.cut("x", Taken::Segments).unwrap();
        let num = |x: f64| Some(Bound::Num(x));
        let rows = stated(&cut.over.working);
        assert_eq!(
            rows[..2],
            [(num(2.0), num(7.0), 1), (num(2.0), num(7.0), 1)]
        );
        assert_eq!(rows[2], (num(1.0), num(8.0), 0));
        // the rows members load by keep what the index says
        assert_eq!(stated(&cut.over.rel)[0], (num(1.0), num(8.0), 0));
        assert_eq!(cut.sources.asked, [(0, true)]);
        // and a run of no step its labels, read once for all
        let labels = cut.labels("x").unwrap();
        assert_eq!(labels.len(), 2);
        assert_eq!(labels[&0], Column::f64s(vec![2.0, 3.0, 4.0, 7.0]));
        assert_eq!(cut.sources.asked.len(), 1);
        // none left: the row goes
        let mut empty = frames(Some(&[]), true);
        empty.cut("x", Taken::Segments).unwrap();
        assert_eq!(empty.over.working.rows.patch_row.values(), &[3]);
        let told = frames(None, true)
            .cut("x", Taken::Segments)
            .unwrap_err()
            .to_string();
        assert!(told.contains("Cannot tell which 'x' labels a selection keeps"));
    }

    #[test]
    fn rows_of_more_runs_than_the_index_lists_are_read_where_they_are_cut() {
        let capped = |labels: Option<&[f64]>, modified: bool| {
            let mut frames = frames(labels, true);
            let rel = Arc::make_mut(&mut frames.over.working);
            Arc::make_mut(&mut rel.defs).items[2].run_count = Some(70);
            rel.rows.modified = BooleanArray::from(vec![false, false, modified]);
            frames
        };
        let asked = |modified: bool, taken: Taken| {
            let mut frames = capped(Some(&[2.0, 5.0]), modified);
            frames.cut("x", taken).unwrap();
            let trimmed = frames.over.working.rows.modified.value(2);
            (frames.sources.asked, trimmed)
        };
        // into segments, or in one piece where a selection cut it
        assert_eq!(asked(false, Taken::Segments), (vec![(2, false)], false));
        assert_eq!(asked(false, Taken::Whole), (vec![], false));
        assert_eq!(asked(true, Taken::Whole), (vec![(2, false)], true));
        // a source which no longer tells leaves it whole
        let mut gone = capped(None, false);
        gone.cut("x", Taken::Segments).unwrap();
        assert_eq!(gone.over.working.len(), 3);
    }

    #[test]
    fn a_collapses_member_none_cut_takes_the_runs_alone() {
        let rows = |cut: bool| {
            let mut raw = frames(Some(&[2.0, 3.0, 4.0, 7.0]), true);
            raw.over.raw = true;
            if !cut {
                raw.residuals = Residuals::default();
            }
            let rel = Arc::make_mut(&mut raw.over.working);
            Arc::make_mut(&mut rel.defs).items[2].run_count = Some(70);
            raw.cut("x", Taken::Segments).unwrap();
            stated(&raw.over.working)
        };
        let num = |x: f64| Some(Bound::Num(x));
        let whole = |runs| (num(1.0), num(8.0), runs);
        assert_eq!(rows(false), [whole(0), whole(0), whole(1)]);
        let left = (num(2.0), num(7.0), 1);
        assert_eq!(rows(true), [left.clone(), left, whole(1)]);
    }

    #[test]
    fn a_row_of_rounded_steps_is_read_once_in_silence_and_takes_the_grids() {
        use crate::coords::exact_grid::ExactGrid;
        use crate::coords::run::Run;
        use crate::values::{CoordDType, DType, TimeTy};

        /// Samples 0 to 3 and 6 to 9 at three samples in ten ticks, or 2 to 5.
        struct Split {
            overlap: bool,
            asked: Vec<bool>,
        }

        impl Split {
            fn coord(&self) -> NumericCoord {
                let time = DType::Time(TimeTy::ns(false));
                let then = if self.overlap { 2 } else { 6 };
                let part = |first| {
                    let grid = ExactGrid::new(0, 10, 3, 20, 0, 0).unwrap();
                    Run::Exact(grid.sliced(first, 1, 4).unwrap())
                };
                let dtype = Some(CoordDType::native(time.clone()));
                crate::coords::build::from_runs(vec![part(0), part(then)], dtype, None, None)
                    .unwrap()
            }
        }

        impl Sources for Split {
            type Error = Error;

            fn coords(
                &mut self,
                _: &Relation,
                _: usize,
                _: &str,
                told: bool,
            ) -> CoreResult<Option<Arc<CoordManager>>> {
                self.asked.push(told);
                let held = vec![("x", None, Coord::Numeric(Arc::new(self.coord())))];
                of_coords(held, &["x"], usize::MAX).map(Arc::new).map(Some)
            }

            fn at_hand(&mut self, _: &Relation, _: usize) -> CoreResult<Option<Arc<CoordManager>>> {
                Ok(None)
            }

            fn cut_before(&self, rel: &Relation, _: &str) -> CoreResult<Vec<bool>> {
                Ok(vec![false; rel.len()])
            }

            fn shares(&self) -> CoreResult<bool> {
                Ok(false)
            }
        }

        for (taken, overlap, read, gridded) in [
            (Taken::Exact, false, vec![false], true),
            (Taken::Segments, false, vec![], false),
            (Taken::Whole, false, vec![], false),
            // the segments of patches that overlap are told by the index alone
            (Taken::Exact, true, vec![false], false),
        ] {
            let source = Split {
                overlap,
                asked: vec![],
            };
            let def = Def::of_numeric(&source.coord(), usize::MAX).unwrap();
            assert!(def.runs.iter().all(|r| !r.exact() && r.grid.is_none()));
            let mut rel = numeric(&[(1, 0, &[("x", 0.0, 9.0, 1.0, 8)])]);
            let mut defs = crate::relation::defs::Defs::default();
            let code = defs.code(def);
            let col = &rel.coords[0];
            let texts = |a: &arrow_array::StringArray| vec![Some(Arc::from(a.value(0)))];
            let time = vec![Some(Arc::from("datetime64[ns]"))];
            let (dims, name) = (texts(&col.dims), col.name.clone());
            let col = CoordCol::of_defs(name, Family::Time, vec![Some(code)], dims, time, &defs);
            (rel.coords, rel.defs) = (vec![col], Arc::new(defs));
            let rel = Arc::new(rel);
            let none = Residuals::default();
            let over = presented((rel.clone(), rel), &none, "x", ());
            let mut frames = Frames::new(over, &none, source);
            frames.cut("x", taken).unwrap();
            assert_eq!(frames.sources.asked, read);
            let rel = &frames.over.working;
            let runs = &rel.defs.get(rel.coords[0].def.value(0)).runs;
            let grids: Vec<_> = runs
                .iter()
                .map(|r| r.grid.map(|g| (g.num, g.den)))
                .collect();
            assert_eq!(grids, vec![gridded.then_some((10, 3)); 2]);
        }
    }
}
