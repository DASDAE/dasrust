//! The selection log replayed onto a relation's envelopes, as dascore
//! replays its residuals onto its frame (`patch_local_adjusted_envelopes`).
//!
//! A row states what its patch holds once loaded and cut. An absolute range
//! drops the rows it holds none of, and cuts those a bound falls inside; a
//! relative range and a sample range may cut every row. Then each row's cuts
//! along a dimension are taken together, in the order given (`kept`): every
//! coordinate on it takes the samples they leave, where the row tells its
//! labels, and one the row does not tell is held with no range. A range that
//! ends in a hole between runs ends at the runs it reaches.

pub mod codec;
pub mod hints;
mod kept;
pub mod labels;
pub mod loaded;
mod rebuild;
mod runs;

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::{Array, BooleanArray};

use crate::catalog::pred::{CoordRange, Span, overlaps};
use crate::relation::defs::{Bound, RunRow, Terms};
use crate::relation::{CoordCol, Relation, text_at};
use crate::values::TimeTy;
use kept::{Cut, Kept, Shared};

pub use rebuild::{Window, extremes, known, row_coord, stored_coord, stored_window};

/// One coordinate's part of a selection.
#[derive(Clone, Debug)]
pub enum Sel {
    /// A value range, both ends inclusive.
    Range(CoordRange),
    /// Sample positions, Python's slice rules, stop excluded.
    Samples(Option<i64>, Option<i64>),
    /// Bounds relative to each row's ends.
    Relative(Rel, Rel),
    /// Labels of a text coordinate, by which the patch is cut.
    Labels,
    /// A selector the envelopes cannot follow; left to the patch.
    Opaque,
}

/// One end of a relative range.
#[derive(Clone, Debug)]
pub enum Rel {
    Open,
    /// A percent of the row's extent, from its start.
    Percent(f64),
    /// An offset from the start, or from the end where it is negative.
    Offset(Offset),
    /// One no row can resolve; left to the patch.
    Unresolved,
}

/// A relative end's offset, in what each row's family adds.
#[derive(Clone, Debug)]
pub struct Offset {
    /// The number it was given as, of which a time coordinate reads the
    /// sign alone where it is infinite.
    pub given: f64,
    pub amount: Amount,
}

/// What an offset is.
#[derive(Clone, Debug)]
pub enum Amount {
    /// A number: added to a numeric coordinate as it is, to a time one as
    /// seconds (`ticks`, where they convert).
    Number { num: f64, ticks: Option<i64> },
    /// A duration in the unit it was given in, which whole numbers take
    /// for theirs.
    Duration(i64, TimeTy),
    /// A quantity: in seconds' nanoseconds for a time coordinate, and its
    /// magnitude in each stored unit it converts to for a numeric one.
    Quantity {
        ticks: Option<i64>,
        by_unit: Vec<(Arc<str>, f64)>,
    },
}

/// One selection call: its coordinates, in the order given.
#[derive(Clone, Debug)]
pub struct Selection {
    pub coords: Vec<(Arc<str>, Sel)>,
    pub samples: bool,
    pub relative: bool,
    /// Whether each coordinate's value is a tuple of bounds without units,
    /// which a reader may be told (`_is_reader_hintable`).
    pub bare: Vec<bool>,
}

impl Selection {
    /// Whether it trims rows nothing marks as trimmed.
    fn cuts_unmarked(&self) -> bool {
        self.samples || self.coords.iter().any(|(_, s)| matches!(s, Sel::Opaque))
    }

    /// The positions of its coordinates in the calls it is made of where it is
    /// taken apart: each its own, but where they count samples those lying
    /// along the same dimensions one, which is refused.
    pub fn calls(&self, along: impl Fn(&str) -> HashSet<String>) -> Vec<Vec<usize>> {
        let mut out: Vec<Vec<usize>> = vec![];
        for (k, (name, _)) in self.coords.iter().enumerate() {
            let on = |at: &&mut Vec<usize>| along(&self.coords[at[0]].0) == along(name);
            match out.iter_mut().filter(|_| self.samples).find(on) {
                Some(at) => at.push(k),
                None => out.push(vec![k]),
            }
        }
        out
    }

    /// Its coordinates at the positions `at`, selected in one call.
    pub fn only(&self, at: &[usize]) -> Selection {
        Selection {
            coords: at.iter().map(|&k| self.coords[k].clone()).collect(),
            bare: at.iter().map(|&k| self.bare[k]).collect(),
            ..*self
        }
    }

    /// The coordinates it names, in the order given.
    fn names(&self) -> impl Iterator<Item = &str> {
        self.coords.iter().map(|(n, _)| &**n)
    }
}

/// Runs read from sources, by coordinate name and row.
pub type SourceRuns = HashMap<Arc<str>, HashMap<usize, Vec<RunRow>>>;

/// Replay the selections onto the rows; then narrow the rows they cut to the
/// runs they reach, and blank what a trim leaves untrue. `runs` holds, by
/// name and row, the runs read from the sources of rows whose definitions
/// the index stores without them.
pub fn replay(rel: Relation, log: &[Selection], runs: &SourceRuns) -> Relation {
    replayed(rel, log, Some(runs))
}

/// The selections replayed as a re-plan's members take their view's
/// (`collapse_working_df`): their envelopes not narrowed to their runs.
pub fn unclipped(rel: Relation, log: &[Selection]) -> Relation {
    replayed(rel, log, None)
}

/// The rows, each cut to the samples between two labels of `name` where
/// `windows` gives it some. Where the row does not place them, as none lies
/// between the labels, or a selection cut the dimension first (one of those
/// `trimmed`), the coordinates riding the dimension are unknown.
pub fn windowed(
    mut rel: Relation,
    name: &str,
    windows: &[Option<(Bound, Bound)>],
    trimmed: &HashSet<String>,
) -> Relation {
    let mut left = Left::of(rel.coords.len());
    for (i, window) in windows.iter().enumerate() {
        let column = rel
            .coords
            .iter()
            .position(|c| *c.name == *name && c.held(i));
        let (Some((lo, hi)), Some(column)) = (window, column) else {
            continue;
        };
        let col = &rel.coords[column];
        let range = CoordRange {
            family: col.family,
            native: Span {
                lo: Some(lo.clone()),
                hi: Some(hi.clone()),
                ..Span::default()
            },
            by_unit: None,
            times: None,
        };
        let inside = reached(col, i, &range);
        let sel = Sel::Range(range);
        let cut = Cut {
            column,
            sel: &sel,
            samples: false,
        };
        let on = dimensions(&rel, i, &[cut]).pop();
        let Some((axis, on)) = on.filter(|(x, _)| !x.contains(',')) else {
            continue;
        };
        let kept = match inside {
            Some(false) => continue,
            Some(true) if !trimmed.contains(axis) => kept::kept(&rel, i, axis, &on, &[cut]),
            _ => Kept {
                empty: true,
                ..Kept::default()
            },
        };
        let kept = match kept.empty {
            // it cut the others too, by samples nothing here names
            true => Kept {
                ends: vec![(column, (lo.clone(), hi.clone()))],
                holed: on.iter().copied().filter(|&c| c != column).collect(),
                ..Kept::default()
            },
            false => kept,
        };
        left.take(&rel, i, (axis, &on), kept);
    }
    left.state(&mut rel);
    rel
}

fn replayed(mut rel: Relation, log: &[Selection], clip: Option<&SourceRuns>) -> Relation {
    let (mut keep, cuts) = met(&rel, log);
    let (trimmed, emptied) = apply(&mut rel, &mut keep, &cuts);
    mark(&mut rel, log, trimmed, emptied);
    if let Some(read) = clip {
        runs::clip(&mut rel, &mut keep, log, read);
    }
    let mut rel = rel.filter(&keep);
    labels::state(&mut rel, log);
    rel
}

/// Make each kept row's cuts, and tell the rows a range trimmed, and those
/// left no label. One a range left none is not kept; positions alone leave
/// it presented.
fn apply(rel: &mut Relation, keep: &mut [bool], cuts: &[Vec<Cut<'_>>]) -> (Vec<bool>, Vec<bool>) {
    let n = rel.len();
    let (mut trimmed, mut emptied) = (vec![false; n], vec![false; n]);
    let mut left = Left::of(rel.coords.len());
    let mut shared = Shared::of(rel);
    for i in 0..n {
        if !keep[i] || cuts[i].is_empty() {
            continue;
        }
        for (axis, on) in dimensions(rel, i, &cuts[i]) {
            let here = cuts[i].iter().filter(|x| on.contains(&x.column));
            let kept = shared.kept(i, axis, &on, &here.copied().collect::<Vec<_>>());
            trimmed[i] |= kept.trimmed;
            emptied[i] |= kept.empty;
            keep[i] &= !kept.gone;
            left.take(rel, i, (axis, &on), kept);
        }
    }
    left.state(rel);
    (trimmed, emptied)
}

/// The rows the selections keep by their envelopes, and each one's cuts in
/// the order `Patch.select` makes them. A range is judged on the envelope
/// its row had before any selection, as a bound of an earlier range can lie
/// just past a label it keeps. A selection of ranges cuts a row where a
/// bound of any falls inside it, or where positions may have cut it before.
fn met<'a>(rel: &Relation, log: &'a [Selection]) -> (Vec<bool>, Vec<Vec<Cut<'a>>>) {
    let n = rel.len();
    let (mut keep, mut cuts) = (vec![true; n], vec![vec![]; n]);
    let mut placed = false;
    for selection in log {
        let samples = selection.samples;
        if selection.relative && !samples {
            let r = &rel.rows;
            for (i, keep) in keep.iter_mut().enumerate() {
                let sized = r.data_size.is_valid(i) && !r.forgot.value(i);
                *keep &= !(sized && r.data_size.value(i) == 0);
            }
        }
        let mut coords: Vec<&(Arc<str>, Sel)> = selection.coords.iter().collect();
        coords.sort_by(|a, b| a.0.cmp(&b.0));
        let mut cut = vec![placed || samples || selection.relative; n];
        let mut parts: Vec<(usize, &Sel)> = vec![];
        for (name, sel) in coords {
            let named = rel.coords.iter().enumerate();
            for (column, col) in named.filter(|(_, c)| c.name == *name) {
                if samples || !matches!(sel, Sel::Labels | Sel::Opaque) {
                    parts.push((column, sel));
                }
                let Sel::Range(range) = sel else { continue };
                for i in (0..n).filter(|&i| col.held(i)) {
                    match reached(col, i, range) {
                        Some(inside) => cut[i] |= inside,
                        None => keep[i] = false,
                    }
                }
            }
        }
        for (column, sel) in parts {
            let held = |i: usize| rel.coords[column].held(i);
            for i in (0..n).filter(|&i| cut[i] && held(i)) {
                cuts[i].push(Cut {
                    column,
                    sel,
                    samples,
                });
            }
        }
        placed |= samples;
    }
    (keep, cuts)
}

/// Whether a range cuts into a row, None where the row holds nothing of it.
fn reached(col: &CoordCol, i: usize, range: &CoordRange) -> Option<bool> {
    let units = col.units.is_valid(i).then(|| col.units.value(i));
    let span = range.span_for(col.family, units)?;
    overlaps(col, i, span).then(|| cuts_into(col, i, span))
}

/// Whether a range's bound lies strictly inside a row's envelope.
fn cuts_into(col: &CoordCol, i: usize, span: &Span) -> bool {
    let lo = span.lo.as_ref().and_then(|b| col.lo.cmp_at(i, b));
    let hi = span.hi.as_ref().and_then(|b| col.hi.cmp_at(i, b));
    lo == Some(Ordering::Less) || hi == Some(Ordering::Greater)
}

/// The dimensions a row's cuts lie on, each with the columns of every
/// coordinate the row holds along it.
fn dimensions<'a>(rel: &'a Relation, i: usize, cuts: &[Cut<'_>]) -> Vec<(&'a str, Vec<usize>)> {
    let dims = |c: usize| {
        let col = &rel.coords[c];
        (col.held(i) && col.dims.is_valid(i)).then(|| col.dims.value(i))
    };
    let mut out: Vec<(&str, Vec<usize>)> = vec![];
    for axis in cuts.iter().filter_map(|x| dims(x.column)) {
        if !out.iter().any(|(x, _)| *x == axis) {
            let on = (0..rel.coords.len()).filter(|&c| dims(c) == Some(axis));
            out.push((axis, on.collect()));
        }
    }
    out
}

/// What the cuts leave of the rows' coordinates, each by its column.
struct Left {
    ends: Vec<Vec<(usize, (Bound, Bound))>>,
    grids: Vec<Vec<(usize, Terms)>>,
    /// The rows left with no label.
    none: Vec<Vec<usize>>,
    /// The rows cut by samples the index cannot place on the coordinate.
    lost: Vec<Vec<usize>>,
    /// Those which keep its ends, but maybe not each label between.
    holed: Vec<Vec<usize>>,
}

impl Left {
    fn of(columns: usize) -> Left {
        Left {
            ends: vec![vec![]; columns],
            grids: vec![vec![]; columns],
            none: vec![vec![]; columns],
            lost: vec![vec![]; columns],
            holed: vec![vec![]; columns],
        }
    }

    /// What row `i` keeps along the dimension `axis`, whose coordinates are
    /// in the columns `on`.
    fn take(&mut self, rel: &Relation, i: usize, (axis, on): (&str, &[usize]), kept: Kept) {
        let named = |c: usize, dim: &str| &*rel.coords[c].name == dim;
        if kept.empty {
            on.iter().for_each(|&c| self.none[c].push(i));
        } else if !kept.whole {
            let told = |c: usize| kept.ends.iter().any(|(x, _)| *x == c);
            let lost = on.iter().filter(|&&c| !named(c, axis) && !told(c));
            lost.for_each(|&c| self.lost[c].push(i));
        }
        if axis.contains(',') && !kept.whole {
            // it cuts several dimensions, by samples no row says
            for (c, col) in rel.coords.iter().enumerate().filter(|(_, x)| x.held(i)) {
                let of = axis
                    .split(',')
                    .find(|d| col.dims.is_valid(i) && col.dims.value(i) == *d);
                match of.map(|dim| named(c, dim)) {
                    Some(true) => self.holed[c].push(i),
                    Some(false) => self.lost[c].push(i),
                    None => {}
                }
            }
        }
        kept.holed.iter().for_each(|&c| self.holed[c].push(i));
        for (c, ends) in kept.ends {
            self.ends[c].push((i, ends));
        }
        for (c, grid) in kept.grids {
            self.grids[c].push((i, grid));
        }
    }

    fn state(self, rel: &mut Relation) {
        for (c, ends) in self.ends.into_iter().enumerate() {
            if !ends.is_empty() {
                rel.coords[c].restate_ends(&ends);
            }
        }
        for (c, grids) in self.grids.into_iter().enumerate() {
            if !grids.is_empty() {
                rel.coords[c].restate_grids(&grids);
            }
        }
        for (c, holed) in self.holed.into_iter().enumerate() {
            if !holed.is_empty() {
                rel.coords[c].incomplete(&holed);
            }
        }
        for (c, (none, lost)) in self.none.into_iter().zip(self.lost).enumerate() {
            if !none.is_empty() {
                rel.blank(c, &none);
            }
            rel.forget(c, &lost);
        }
    }
}

/// Mark the rows cut and those left empty. A row cut states no size or data
/// id, nor does any where a selection cuts rows without marking them.
fn mark(rel: &mut Relation, log: &[Selection], mut trimmed: Vec<bool>, emptied: Vec<bool>) {
    for name in log.iter().filter(|s| s.relative).flat_map(Selection::names) {
        // labels held narrower than their ends are rounded that far
        let held = |i: usize| rel.coords_named(name).find(|c| c.held(i));
        for (i, trimmed) in trimmed.iter_mut().enumerate() {
            let narrow = |c: &CoordCol| matches!(text_at(&c.dtype, i), "float16" | "float32");
            *trimmed |= held(i).map_or(rel.coords_named(name).next().is_none(), narrow);
        }
    }
    let ranged = !log.iter().all(|s| s.samples);
    let unmarked = log.iter().any(Selection::cuts_unmarked);
    let flags = |a: &BooleanArray, more: &dyn Fn(usize) -> bool| {
        (0..a.len()).map(|i| Some(a.value(i) || more(i))).collect()
    };
    let rows = &mut rel.rows;
    rows.modified = flags(&rows.modified, &|i| ranged && trimmed[i]);
    rows.forgot = flags(&rows.forgot, &|i| unmarked || rows.modified.value(i));
    rows.emptied = flags(&rows.emptied, &|i| emptied[i]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::live::{Member, relation};
    use crate::coords::Coord;
    use crate::coords::build::{Snap, Step, from_data, labelled, sampled};
    use crate::coords::index::stored;
    use crate::manager::build::of_coords;
    use crate::relation::Family;
    use crate::relation::codec::tests::numeric;
    use crate::values::{Column, CoordDType, DType, Num};

    /// `n` numbers from `start`, `step` apart.
    pub(super) fn grid(start: f64, step: f64, n: usize) -> Coord {
        sampled(Num::f64(start), Step::Num(Num::f64(step)), n, None).unwrap()
    }

    /// `n` times `step` milliseconds apart from 1970, counted in `unit`.
    fn times(unit: &str, step: i64, n: usize) -> Coord {
        let of = |name: &str| DType::named(name).unwrap().num_ty().unwrap();
        let first = Num::ns(0, false).cast(of(unit));
        let delta = of(&unit.replace("datetime", "timedelta"));
        let step = Num::ns(step * 1_000_000, true).cast(delta);
        sampled(first, Step::Num(step), n, None).unwrap()
    }

    /// Times at these milliseconds of 1970, in runs of one a millisecond.
    fn runs(ms: &[i64]) -> Coord {
        let labels = ms.iter().map(|x| Num::ns(x * 1_000_000, false));
        let dtype = DType::named("datetime64[ns]").unwrap();
        let labels = Column::from_nums(&dtype, labels).unwrap();
        let store = Arc::new(stored(&labels, &CoordDType::native(dtype)));
        let step = Step::Num(Num::ns(1_000_000, true));
        let coord = from_data(store, Some(step), Snap::Exact, None, None, 256);
        coord.unwrap().into()
    }

    /// Numbers as they are given.
    fn uneven(labels: &[f64]) -> Coord {
        labelled(&Column::f64s(labels.to_vec()), None, 256).unwrap()
    }

    /// The row of a patch along `x`, every other coordinate riding it.
    pub(super) fn row(coords: Vec<(&str, Coord)>) -> Relation {
        let on = |name: &str| (name != "x").then_some("x");
        let entries = coords.into_iter().map(|(name, c)| (name, on(name), c));
        let coords = of_coords(entries.collect(), &["x"], 256).unwrap();
        let member = Member {
            path: "a",
            key: "",
            coords: &coords,
            dtype: "<f8",
            attrs: &[],
        };
        relation(&[member], 256).unwrap()
    }

    fn range(name: &str, lo: Option<Bound>, hi: Option<Bound>) -> Selection {
        let family = match lo.as_ref().or(hi.as_ref()) {
            Some(Bound::Ticks(_)) => Family::Time,
            _ => Family::Num,
        };
        let range = CoordRange {
            family,
            native: Span {
                lo,
                hi,
                ..Span::default()
            },
            by_unit: None,
            times: None,
        };
        chosen(name, Sel::Range(range))
    }

    fn from(name: &str, lo: f64, hi: f64) -> Selection {
        range(name, Some(Bound::Num(lo)), Some(Bound::Num(hi)))
    }

    pub(super) fn samples(name: &str, lo: Option<i64>, hi: Option<i64>) -> Selection {
        Selection {
            samples: true,
            ..chosen(name, Sel::Samples(lo, hi))
        }
    }

    pub(super) fn chosen(name: &str, sel: Sel) -> Selection {
        Selection {
            coords: vec![(name.into(), sel)],
            samples: false,
            relative: false,
            bare: vec![true],
        }
    }

    pub(super) fn after(rel: &Relation, log: &[Selection]) -> Relation {
        replay(rel.clone(), log, &SourceRuns::new())
    }

    /// The ends the one row left states of a coordinate.
    pub(super) fn ends(rel: &Relation, name: &str) -> Option<(Bound, Bound)> {
        let col = rel.coords_named(name).next().unwrap();
        Some((col.lo.get(0)?, col.hi.get(0)?))
    }

    pub(super) fn nums(lo: f64, hi: f64) -> Option<(Bound, Bound)> {
        Some((Bound::Num(lo), Bound::Num(hi)))
    }

    fn ms(x: i64) -> Bound {
        Bound::Ticks(x * 1_000_000)
    }

    #[test]
    fn every_coordinate_takes_the_samples_a_range_keeps() {
        for unit in ["datetime64[ns]", "datetime64[us]", "datetime64[ms]"] {
            for (step, kept) in [(1, (2, 4)), (-1, (-4, -2))] {
                let t = times(unit, step, 8);
                let rel = row(vec![("x", grid(0.0, 0.5, 8)), ("t", t)]);
                let out = after(&rel, &[from("x", 0.6, 2.2)]);
                assert_eq!(ends(&out, "x"), nums(1.0, 2.0));
                let kept = (ms(kept.0), ms(kept.1));
                assert_eq!(ends(&out, "t"), Some(kept), "{unit} by {step} ms");
                assert!(out.rows.modified.value(0) && !out.rows.emptied.value(0));
            }
        }
    }

    #[test]
    fn a_rider_of_unknown_labels_keeps_its_range_only_while_nothing_cuts_it() {
        let rel = row(vec![
            ("x", grid(0.0, 0.5, 4)),
            ("y", uneven(&[0.0, 3.0, 4.0, 9.0])),
        ]);
        let whole = after(&rel, &[from("x", -1.0, 5.0)]);
        assert_eq!(ends(&whole, "y"), nums(0.0, 9.0));
        assert!(!whole.rows.modified.value(0));
        assert_eq!(ends(&after(&rel, &[from("x", 0.6, 2.0)]), "y"), None);
        // a range of the rider is all that is known of it, and leaves the
        // dimension's own range as it is
        let out = after(&rel, &[from("y", 1.0, 5.0)]);
        assert_eq!(ends(&out, "y"), nums(1.0, 5.0));
        assert_eq!(ends(&out, "x"), nums(0.0, 1.5));
        // a selection of both keeps both
        let mut both = from("x", 0.6, 9.0);
        both.coords.extend(from("y", -1.0, 9.5).coords);
        let out = after(&rel, &[from("y", 1.0, 5.0), both]);
        assert_eq!(ends(&out, "x"), nums(1.0, 1.5));
    }

    #[test]
    fn positions_count_from_the_samples_left() {
        let rel = row(vec![("x", grid(0.0, 0.5, 8)), ("y", grid(9.0, -1.0, 8))]);
        let log = [from("x", 0.6, 3.0), samples("y", Some(1), Some(-1))];
        let out = after(&rel, &log);
        assert_eq!(ends(&out, "x"), nums(1.5, 2.5));
        assert_eq!(ends(&out, "y"), nums(4.0, 6.0));
        // positions that leave none keep the row, until a range meets it
        let mut log = vec![from("x", 0.6, 3.0), samples("x", Some(6), None)];
        let out = after(&rel, &log);
        assert!(out.rows.emptied.value(0));
        assert_eq!((ends(&out, "x"), ends(&out, "y")), (None, None));
        log.push(from("x", 0.0, 9.0));
        assert_eq!(after(&rel, &log).len(), 0);
    }

    #[test]
    fn a_cut_nothing_in_a_row_names_may_leave_holes_between_its_ends() {
        let rel = row(vec![
            ("x", grid(0.0, 0.5, 8)),
            ("told", grid(9.0, -1.0, 8)),
            ("untold", uneven(&[0.0, 3.0, 4.0, 9.0, 2.0, 5.0, 7.0, 6.0])),
        ]);
        let complete = |rel: &Relation, name: &str| {
            let col = rel.coords_named(name).next().unwrap();
            col.complete.value(0)
        };
        let x = |cut: Selection| complete(&after(&rel, &[cut]), "x");
        assert!(complete(&rel, "x") && x(from("x", 0.6, 2.0)) && x(from("told", 3.5, 7.0)));
        assert!(x(samples("x", Some(1), Some(-1))) && !x(from("untold", 1.0, 5.0)));
        // and a cut of labels known by their ends alone
        let odd = row(vec![("x", uneven(&[0.0, 3.0, 4.0, 9.0]))]);
        assert!(complete(&after(&odd, &[from("x", 1.0, 5.0)]), "x"));
        assert!(!complete(&after(&odd, &[samples("x", Some(1), None)]), "x"));
    }

    #[test]
    fn positions_slice_what_is_left_as_python_does() {
        let rel = row(vec![("x", grid(0.0, 1.0, 7))]);
        let every = [None, Some(-7), Some(-2), Some(0), Some(1), Some(3), Some(9)];
        // samples 0 to 4, 2 to 6 and 3 alone, which an earlier cut left
        for (lo, hi) in [(0, 5), (2, 7), (3, 4)] {
            let left: Vec<i64> = (lo..hi).collect();
            let n = hi - lo;
            let at = |end: Option<i64>, open: i64| match end.unwrap_or(open) {
                k if k < 0 => (n + k).max(0) as usize,
                k => k.min(n) as usize,
            };
            for (start, stop) in every.iter().flat_map(|a| every.map(|b| (*a, b))) {
                let kept = left.get(at(start, 0)..at(stop, n)).unwrap_or(&[]);
                let kept = kept.first().zip(kept.last());
                let earlier = samples("x", Some(lo), Some(hi));
                let out = after(&rel, &[earlier, samples("x", start, stop)]);
                let expected = kept.and_then(|(a, b)| nums(*a as f64, *b as f64));
                assert_eq!(ends(&out, "x"), expected, "{lo}..{hi} [{start:?}:{stop:?}]");
                assert_eq!(out.rows.emptied.value(0), expected.is_none());
            }
        }
    }

    #[test]
    fn rows_of_one_definition_keep_what_each_states_of_it() {
        let x: &[_] = &[("x", 0.0, 9.0, 1.0, 10)];
        let mut rel = numeric(&[(1, 0, x), (2, 1, x), (3, 2, x)]);
        let one = rel.coords[0].def.value(0);
        rel.coords[0].recode(&[(1, one), (2, one)]);
        // the second holds the later half of it
        rel.coords[0].restate_ends(&[(1, (Bound::Num(5.0), Bound::Num(9.0)))]);
        let out = after(&rel, &[samples("x", Some(1), Some(3))]);
        let ends = |i: usize| (out.coords[0].lo.get(i), out.coords[0].hi.get(i));
        let nums = |lo: f64, hi: f64| (Some(Bound::Num(lo)), Some(Bound::Num(hi)));
        assert_eq!(
            [0, 1, 2].map(ends),
            [nums(1.0, 2.0), nums(6.0, 7.0), nums(1.0, 2.0)]
        );
    }

    #[test]
    fn a_range_is_judged_on_the_ends_a_row_had_first() {
        let rel = row(vec![("x", grid(0.0, 1.0, 10))]);
        // the first bound lies past the last label it keeps
        let out = after(&rel, &[from("x", 0.0, 4.9), from("x", 4.0, 9.0)]);
        assert_eq!(ends(&out, "x"), nums(4.0, 4.0));
        assert_eq!(after(&rel, &[from("x", 9.5, 12.0)]).len(), 0);
        assert_eq!(after(&rel, &[from("x", 4.2, 4.8)]).len(), 0);
    }

    #[test]
    fn a_range_ends_at_the_runs_it_reaches() {
        let rel = row(vec![("x", runs(&[0, 1, 2, 7, 8, 9]))]);
        let from = |lo: i64, hi: i64| range("x", Some(Bound::Ticks(lo)), Some(Bound::Ticks(hi)));
        // half a millisecond past a label, and in the hole between the runs
        let out = after(&rel, &[from(500_000, 5_000_000)]);
        assert_eq!(ends(&out, "x"), Some((ms(1), ms(2))));
        assert_eq!(after(&rel, &[from(3_000_000, 6_000_000)]).len(), 0);
    }
}
