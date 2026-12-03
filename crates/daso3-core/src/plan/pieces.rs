//! Explicit windows' pieces cut to the samples their rows hold
//! (`window_plan`): each piece's bounds on a dimension moved to the first
//! and last labels its row holds inside them, read from the index where it
//! holds a file's grid exactly and from the caller otherwise; pieces that
//! keep no sample dropped; and the rows narrowed to their pieces, through
//! the coordinates riding a cut dimension where any does.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::Array;

use crate::catalog::replay::indexed_coord;
use crate::coords::Coord;
use crate::error::{Arg, Error, Kind, Result};
use crate::manager::CoordManager;
use crate::plan::windows::{Piece, envelope, extent, narrowed, on_samples};
use crate::relation::Relation;
use crate::relation::defs::Bound;

/// Bounds per piece, None where a piece leaves its row whole.
pub type Cuts = Vec<Option<(Bound, Bound)>>;

/// Cuts by coordinate.
type ByCoord = Vec<(String, Cuts)>;

/// What cutting pieces asks of its caller, which reads the sources.
pub trait PiecesHost {
    /// Row `row`'s coordinate `name` as it loads; None where it holds none.
    fn coord(&mut self, row: usize, name: &str) -> Result<Option<Coord>>;
    /// Row `row`'s coordinates as it loads, selected on `name` to
    /// `(lo, hi)`; None where the row holds no `name` to select on.
    fn riders(
        &mut self,
        row: usize,
        name: &str,
        ends: (&Bound, &Bound),
    ) -> Result<Option<Arc<CoordManager>>>;
}

/// Windows' pieces, cut to the samples their rows hold.
pub struct Cut {
    /// The windowed coordinates, the first the one the plan is along.
    pub names: Vec<String>,
    pub pieces: Vec<Piece>,
    /// The row each piece is cut from.
    pub rows: Vec<usize>,
    /// One row per piece, its envelope narrowed on the windowed dimensions
    /// but the first.
    pub rel: Relation,
    /// Each piece's bounds on the first dimension, where it cuts its row.
    pub first: Cuts,
    /// The dimensions a cut narrows.
    pub trimmed: HashSet<String>,
}

impl Cut {
    /// The windowed dimensions besides the first a piece is cut on.
    pub fn later(&self) -> Vec<String> {
        let names = self.names[1..].iter();
        names
            .filter(|x| self.trimmed.contains(*x))
            .cloned()
            .collect()
    }
}

/// Whether row `i` holds `name` as a dimension.
fn is_dim(rel: &Relation, i: usize, name: &str) -> bool {
    let dims = &rel.rows.dims;
    dims.is_valid(i) && dims.value(i).split(',').any(|d| d == name)
}

/// Refuse windows on several coordinates, one of which some row holds off
/// its dimensions: such a one is windowed alone.
pub fn dimensional(rel: &Relation, names: &[String]) -> Result<()> {
    if names.len() < 2 {
        return Ok(());
    }
    for x in names {
        let off = (0..rel.len()).any(|i| envelope(rel, x, i).is_some() && !is_dim(rel, i, x));
        if off {
            let msg = "{!r} is non-dimensional on some patches; window it alone.";
            return Err(Error::new(Kind::Parameter, msg, vec![Arg::Str(x.clone())]));
        }
    }
    Ok(())
}

/// The `pieces` of windows on `names` over `rel`, each cut on every
/// dimension to the samples its row holds there. `selected` are the
/// coordinates the view's selections name, which leave a coordinate
/// sharing none of their dimensions whole; where `files` (a directory's
/// rows), a grid of integers or ticks the index holds exactly is read
/// from it.
pub fn cut(
    rel: &Relation,
    names: &[String],
    pieces: Vec<Piece>,
    (selected, files): (&[&str], bool),
    host: &mut dyn PiecesHost,
) -> Result<Cut> {
    let mut pieces = pieces;
    let mut coords: HashMap<(usize, usize), Option<Coord>> = HashMap::new();
    let dims_of = |i: usize, n: &str| -> Vec<String> {
        let col = rel
            .coords_named(n)
            .find(|c| c.held(i) && c.dims.is_valid(i));
        col.map_or(vec![], |c| {
            c.dims.value(i).split(',').map(String::from).collect()
        })
    };
    let unselected = |i: usize, x: &str| {
        let on = dims_of(i, x);
        !selected
            .iter()
            .any(|n| dims_of(i, n).iter().any(|d| on.contains(d)))
    };
    let mut keep = vec![true; pieces.len()];
    for (d, x) in names.iter().enumerate() {
        for (k, p) in pieces.iter_mut().enumerate() {
            let Some((lo, hi)) = p.cuts[d].clone() else {
                continue;
            };
            let coord = match coords.get(&(d, p.row)) {
                Some(c) => c.clone(),
                None => {
                    let held = (files && unselected(p.row, x))
                        .then(|| indexed_coord(rel, p.row, x))
                        .flatten();
                    let c = match held {
                        Some(c) => Some(Coord::Numeric(c)),
                        None => host.coord(p.row, x)?,
                    };
                    coords.insert((d, p.row), c.clone());
                    c
                }
            };
            let Some(Coord::Numeric(coord)) = coord else {
                let path = &rel.rows.source_path;
                let mut args = vec![Arg::Str(x.clone())];
                let at = match path.is_valid(p.row) {
                    true => {
                        args.push(Arg::Str(path.value(p.row).to_string()));
                        "{!r}"
                    }
                    false => "None",
                };
                let msg = format!("No {{!r}} labels in {at}: coordinate metadata is unavailable.");
                return Err(Error::new(Kind::MissingPatch, msg, args));
            };
            // the step of the coordinate as it loads, which the row may not state
            let step = coord.step.map(|n| n.as_f64());
            match on_samples(coord.labels()?, step, &lo, &hi) {
                Some(cut) => p.cuts[d] = Some(cut),
                None => keep[k] = false,
            }
        }
    }
    let pieces: Vec<Piece> = pieces
        .into_iter()
        .zip(keep)
        .filter(|(_, k)| *k)
        .map(|(p, _)| p)
        .collect();
    // a dimension no piece cuts keeps its identity
    let rows: Vec<usize> = pieces.iter().map(|p| p.row).collect();
    let changed = |d: usize, p: &Piece| {
        p.cuts[d]
            .clone()
            .filter(|c| Some(c) != envelope(rel, &names[d], p.row).as_ref())
    };
    let mut cut = rel.take(&rows);
    let mut trimmed: HashSet<String> = HashSet::new();
    for (d, x) in names.iter().enumerate() {
        // a cut on a dimension, the plan's being its members', or on what
        // a coordinate off the dimensions rides, cuts all on it
        let is_dim = |i: usize| is_dim(rel, i, x);
        // where it states no step, the samples it keeps are not followed
        // onto the others: they keep their ranges
        let stepped = |i: usize| {
            let step = rel
                .coords_named(x)
                .find(|c| c.held(i))
                .and_then(|c| c.step.get(i));
            step.is_some_and(|b| !matches!(b, Bound::Num(v) if v.is_nan()))
        };
        let mine = |p: &Piece| changed(d, p).filter(|_| d > 0 || !is_dim(p.row));
        let along: Cuts = pieces
            .iter()
            .map(|p| mine(p).filter(|_| stepped(p.row)))
            .collect();
        let alone: Cuts = pieces
            .iter()
            .map(|p| mine(p).filter(|_| !stepped(p.row)))
            .collect();
        if along.iter().any(Option::is_some) {
            let (cuts, dims) = on_dimension(rel, x, &rows, &along, host)?;
            for (coord, held) in cuts {
                cut = narrowed(cut, &coord, &held);
            }
            trimmed.extend(dims);
        }
        if alone.iter().any(Option::is_some) {
            cut = narrowed(cut, x, &alone);
            let on_dim = pieces.iter().zip(&alone);
            if on_dim
                .into_iter()
                .any(|(p, a)| a.is_some() && is_dim(p.row))
            {
                trimmed.insert(x.clone());
            }
        }
    }
    let first = pieces.iter().map(|p| changed(0, p)).collect();
    Ok(Cut {
        names: names.to_vec(),
        pieces,
        rows,
        rel: cut,
        first,
        trimmed,
    })
}

/// What `cuts` cuts on the dimension `name` lies on, as each row's
/// coordinates load: by coordinate on it, each piece's ends where its row
/// is cut; and the dimensions cut.
fn on_dimension(
    rel: &Relation,
    name: &str,
    rows: &[usize],
    cuts: &Cuts,
    host: &mut dyn PiecesHost,
) -> Result<(ByCoord, HashSet<String>)> {
    let mut out: ByCoord = vec![];
    let mut dims = HashSet::new();
    let put = |out: &mut ByCoord, coord: &str, k: usize, ends| {
        let at = match out.iter().position(|(n, _)| n == coord) {
            Some(at) => at,
            None => {
                out.push((coord.to_string(), vec![None; cuts.len()]));
                out.len() - 1
            }
        };
        out[at].1[k] = ends;
    };
    for (k, cut) in cuts.iter().enumerate() {
        let Some((lo, hi)) = cut else {
            continue;
        };
        let i = rows[k];
        // a row with no coordinate riding the dimension is cut as it stands
        let rides = |c: &crate::relation::CoordCol| {
            &*c.name != name
                && c.held(i)
                && c.dims.is_valid(i)
                && c.dims.value(i).split(',').any(|d| d == name)
        };
        let own = |c: &crate::relation::CoordCol| {
            c.held(i) && c.dims.is_valid(i) && c.dims.value(i) == name
        };
        if !rel.coords.iter().any(rides) && rel.coords_named(name).any(own) {
            put(&mut out, name, k, cut.clone());
            dims.insert(name.to_string());
            continue;
        }
        let Some(selected) = host.riders(i, name, (lo, hi))? else {
            continue;
        };
        let entries = &selected.entries;
        let Some(on) = entries.iter().find(|e| e.name == name).map(|e| &e.dims) else {
            continue;
        };
        dims.extend(on.iter().cloned());
        for e in entries.iter().filter(|e| e.dims == *on) {
            if let Coord::Numeric(c) = &e.coord {
                put(&mut out, &e.name, k, extent(c.as_ref()));
            }
        }
    }
    Ok((out, dims))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coords::build::labelled;
    use crate::manager::Entry;
    use crate::relation::codec::tests::{Held, numeric};
    use crate::relation::{Bounds, Family, strings};
    use crate::values::Column;

    fn coord(labels: &[f64]) -> Coord {
        labelled(&Column::f64s(labels.to_vec()), None, usize::MAX).unwrap()
    }

    /// Rows' labels as their sources hold them, and what a riders'
    /// selection gives; each read and selection asked, with its bounds.
    #[derive(Default)]
    struct Sources {
        labels: HashMap<(usize, String), Vec<f64>>,
        selected: Option<Arc<CoordManager>>,
        reads: HashMap<(usize, String), usize>,
        riders: Vec<(usize, String, Bound, Bound)>,
    }

    impl Sources {
        fn of(labels: &[(usize, &str, Vec<f64>)]) -> Sources {
            let labels = labels
                .iter()
                .map(|(i, n, v)| ((*i, n.to_string()), v.clone()));
            Sources {
                labels: labels.collect(),
                ..Sources::default()
            }
        }

        fn read(&self) -> Vec<(usize, &str, usize)> {
            let mut out: Vec<_> = self
                .reads
                .iter()
                .map(|((i, n), k)| (*i, n.as_str(), *k))
                .collect();
            out.sort();
            out
        }
    }

    impl PiecesHost for Sources {
        fn coord(&mut self, row: usize, name: &str) -> Result<Option<Coord>> {
            *self.reads.entry((row, name.to_string())).or_default() += 1;
            Ok(self.labels.get(&(row, name.to_string())).map(|v| coord(v)))
        }

        fn riders(
            &mut self,
            row: usize,
            name: &str,
            (lo, hi): (&Bound, &Bound),
        ) -> Result<Option<Arc<CoordManager>>> {
            self.riders
                .push((row, name.to_string(), lo.clone(), hi.clone()));
            Ok(self.selected.clone())
        }
    }

    fn num(lo: f64, hi: f64) -> Option<(Bound, Bound)> {
        Some((Bound::Num(lo), Bound::Num(hi)))
    }

    fn piece(window: usize, row: usize, lo: f64, hi: f64) -> Piece {
        let cuts = vec![num(lo, hi)];
        Piece { window, row, cuts }
    }

    fn names(of: &[&str]) -> Vec<String> {
        of.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn pieces_move_to_the_samples_their_rows_hold() {
        let rel = numeric(&[
            (1, 0, &[("x", 0.0, 4.0, 1.0, 5)]),
            (2, 1, &[("x", 5.0, 9.0, 1.0, 5)]),
        ]);
        let mut sources = Sources::of(&[
            (0, "x", vec![0.0, 1.0, 2.0, 3.0, 4.0]),
            (1, "x", vec![5.0, 7.0, 9.0]),
        ]);
        let pieces = vec![
            piece(0, 0, 0.5, 2.5),
            piece(0, 1, 5.5, 6.5),
            piece(1, 1, 6.0, 9.0),
            piece(1, 0, 3.5, 4.0),
            piece(2, 0, -1.0, 5.0),
        ];
        let made = cut(&rel, &names(&["x"]), pieces, (&[], false), &mut sources).unwrap();
        // the piece between 5 and 7 holds no sample of row 1
        assert_eq!(made.rows, [0, 1, 0, 0]);
        let ends: Vec<_> = made.pieces.iter().map(|p| p.cuts[0].clone()).collect();
        assert_eq!(
            ends,
            [num(1.0, 2.0), num(7.0, 9.0), num(4.0, 4.0), num(0.0, 4.0)]
        );
        // the first dimension's cuts, where a piece cuts its row
        assert_eq!(
            made.first,
            [num(1.0, 2.0), num(7.0, 9.0), num(4.0, 4.0), None]
        );
        // each row's labels are read once
        assert_eq!(sources.read(), [(0, "x", 1), (1, "x", 1)]);
        assert!(made.trimmed.is_empty() && sources.riders.is_empty());
    }

    #[test]
    fn a_row_without_labels_is_refused() {
        let mut rel = numeric(&[(1, 0, &[("x", 0.0, 4.0, 1.0, 5)])]);
        let refused = |rel: &Relation| {
            let made = cut(
                rel,
                &names(&["x"]),
                vec![piece(0, 0, 0.0, 1.0)],
                (&[], false),
                &mut Sources::default(),
            );
            let Err(err) = made else { panic!("no labels") };
            assert_eq!(err.kind, Kind::MissingPatch);
            err
        };
        let err = refused(&rel);
        assert_eq!(
            err.template,
            "No {!r} labels in {!r}: coordinate metadata is unavailable."
        );
        assert!(matches!(&err.args[..], [Arg::Str(x), Arg::Str(p)] if x == "x" && p == "f1.h5"));
        rel.rows.source_path = strings([None::<&str>]);
        let err = refused(&rel);
        assert_eq!(
            err.template,
            "No {!r} labels in None: coordinate metadata is unavailable."
        );
        assert!(matches!(&err.args[..], [Arg::Str(x)] if x == "x"));
    }

    #[test]
    fn several_windowed_coordinates_must_each_be_dimensions() {
        let mut rel = numeric(&[(1, 0, &[("x", 0.0, 4.0, 1.0, 5), ("y", 0.0, 1.0, 1.0, 2)])]);
        let both = names(&["x", "y"]);
        assert!(dimensional(&rel, &both).is_ok());
        rel.rows.dims = strings([Some("x")]);
        assert!(dimensional(&rel, &both[1..]).is_ok());
        let Err(err) = dimensional(&rel, &both) else {
            panic!("y is no dimension")
        };
        assert_eq!(err.kind, Kind::Parameter);
        assert_eq!(
            err.template,
            "{!r} is non-dimensional on some patches; window it alone."
        );
        assert!(matches!(&err.args[..], [Arg::Str(y)] if y == "y"));
    }

    #[test]
    fn a_directory_row_reads_an_exact_integer_grid_from_the_index() {
        let mut rel = numeric(&[(1, 0, &[("x", 0.0, 9.0, 1.0, 10)])]);
        rel.coords[0].dtype = strings([Some("int64")]);
        let all: Vec<f64> = (0..10).map(f64::from).collect();
        let pieces = || vec![piece(0, 0, 2.5, 6.5)];
        let x = names(&["x"]);
        for (selected, files, reads) in [
            (&[][..], true, false),
            // a selection on another dimension leaves the grid the index's
            (&["y"][..], true, false),
            // one sharing its dimension changes what loads
            (&["x"][..], true, true),
            // and a memory row holds no index grid
            (&[][..], false, true),
        ] {
            let mut sources = Sources::of(&[(0, "x", all.clone())]);
            let made = cut(&rel, &x, pieces(), (selected, files), &mut sources).unwrap();
            assert_eq!(made.pieces[0].cuts[0], num(3.0, 6.0));
            assert_eq!(!sources.reads.is_empty(), reads, "{selected:?} {files}");
        }
        // Unknown coordinate dimensions establish no shared selection dimension.
        rel.coords[0].dims = strings([None::<&str>]);
        let mut sources = Sources::default();
        let made = cut(&rel, &x, pieces(), (&["x"], true), &mut sources).unwrap();
        assert_eq!(made.pieces[0].cuts[0], num(3.0, 6.0));
        assert!(sources.reads.is_empty());
    }

    /// A row along `x` and `y`, `x` riding `y` too where `riding`, cut on
    /// both, `y` to 2.5..=6.5, with its sources' labels.
    fn two(riding: bool) -> (Relation, Vec<Piece>, Sources) {
        let held: &[Held<'_>] = &[("x", 0.0, 4.0, 1.0, 5), ("y", 0.0, 9.0, 1.0, 10)];
        let mut rel = numeric(&[(1, 0, held)]);
        if riding {
            rel.coords[0].dims = strings([Some("x,y")]);
        }
        let window = Piece {
            window: 0,
            row: 0,
            cuts: vec![num(0.0, 4.0), num(2.5, 6.5)],
        };
        let sources = Sources::of(&[
            (0, "x", vec![0.0, 1.0, 2.0, 3.0, 4.0]),
            (0, "y", (0..10).map(f64::from).collect()),
        ]);
        (rel, vec![window], sources)
    }

    fn ends(rel: &Relation, name: &str) -> Option<(Bound, Bound)> {
        let c = rel.coords_named(name).next().unwrap();
        Some((c.lo.get(0)?, c.hi.get(0)?))
    }

    #[test]
    fn a_later_dimension_cut_narrows_the_row_through_what_rides_it() {
        let xy = names(&["x", "y"]);
        // the row's own dimension, which nothing rides, is cut as it stands
        let (rel, window, mut sources) = two(false);
        let made = cut(&rel, &xy, window, (&[], false), &mut sources).unwrap();
        assert_eq!(ends(&made.rel, "y"), num(3.0, 6.0));
        assert_eq!(ends(&made.rel, "x"), num(0.0, 4.0));
        assert!(made.rel.rows.modified.value(0));
        assert_eq!(made.trimmed, HashSet::from(["y".to_string()]));
        assert_eq!(made.later(), ["y"]);
        assert!(sources.riders.is_empty());
        // a coordinate riding it: the row is read selected to the samples
        // kept, and each coordinate along the same dimensions takes them
        let (rel, window, mut sources) = two(true);
        let along = |name: &str, dims: &[&str], labels: &[f64]| Entry {
            name: name.into(),
            dims: names(dims),
            coord: coord(labels),
        };
        sources.selected = Some(Arc::new(CoordManager {
            dims: names(&["x", "y"]),
            scalar: false,
            entries: vec![
                along("y", &["y"], &[3.0, 4.0, 5.0, 6.0]),
                along("x", &["y"], &[10.0, 11.0, 12.0, 13.0]),
                along("z", &["x"], &[7.0]),
            ],
        }));
        let made = cut(&rel, &xy, window, (&[], false), &mut sources).unwrap();
        let asked = (0, "y".to_string(), Bound::Num(3.0), Bound::Num(6.0));
        assert_eq!(sources.riders, [asked]);
        assert_eq!(ends(&made.rel, "x"), num(10.0, 13.0));
        assert_eq!(ends(&made.rel, "y"), num(3.0, 6.0));
        assert_eq!(made.trimmed, HashSet::from(["y".to_string()]));
        // a row holding no coordinate to select on is left as it stands
        let (rel, window, mut sources) = two(true);
        let made = cut(&rel, &xy, window, (&[], false), &mut sources).unwrap();
        assert_eq!(sources.riders.len(), 1);
        assert_eq!(ends(&made.rel, "y"), num(0.0, 9.0));
        assert!(made.trimmed.is_empty());
    }

    #[test]
    fn a_dimension_stating_no_step_is_narrowed_alone() {
        let xy = names(&["x", "y"]);
        for step in [None, Some(Bound::Num(f64::NAN))] {
            let (mut rel, window, mut sources) = two(true);
            rel.coords[1].step = Bounds::of(Family::Num, [step]);
            let made = cut(&rel, &xy, window, (&[], false), &mut sources).unwrap();
            // nothing riding it is selected: its samples are not followed
            assert!(sources.riders.is_empty());
            assert_eq!(ends(&made.rel, "y"), num(3.0, 6.0));
            assert_eq!(ends(&made.rel, "x"), num(0.0, 4.0));
            assert_eq!(made.trimmed, HashSet::from(["y".to_string()]));
        }
    }

    #[test]
    fn an_unstepped_rider_cut_does_not_mark_a_dimension_trimmed() {
        let mut rel = numeric(&[(1, 0, &[("x", 0.0, 4.0, 1.0, 5), ("y", 0.0, 4.0, 1.0, 5)])]);
        rel.rows.dims = strings([Some("y")]);
        rel.coords[0].dims = strings([Some("y")]);
        rel.coords[0].step = Bounds::of(Family::Num, [None]);
        let mut sources = Sources::of(&[(0, "x", vec![0.0, 1.0, 2.0, 3.0, 4.0])]);
        let made = cut(
            &rel,
            &names(&["x"]),
            vec![piece(0, 0, 1.0, 3.0)],
            (&[], false),
            &mut sources,
        )
        .unwrap();
        assert_eq!(ends(&made.rel, "x"), num(1.0, 3.0));
        assert_eq!(ends(&made.rel, "y"), num(0.0, 4.0));
        assert!(made.trimmed.is_empty());
        assert!(sources.riders.is_empty());
    }

    #[test]
    fn stepped_rider_windows_follow_the_dimension_the_rider_names() {
        let mut rel = numeric(&[(
            1,
            0,
            &[
                ("x", 0.0, 4.0, 1.0, 5),
                ("y", 10.0, 14.0, 1.0, 5),
                ("scalar", 99.0, 99.0, 0.0, 1),
            ],
        )]);
        rel.rows.dims = strings([Some("y")]);
        rel.coords[0].dims = strings([Some("y")]);
        rel.coords[2].dims = strings([Some("")]);
        let entry = |name: &str, dims: &[&str], labels: &[f64]| Entry {
            name: name.into(),
            dims: names(dims),
            coord: coord(labels),
        };
        let mut sources = Sources::of(&[(0, "x", vec![0.0, 1.0, 2.0, 3.0, 4.0])]);
        sources.selected = Some(Arc::new(CoordManager {
            dims: names(&["y"]),
            scalar: false,
            entries: vec![
                entry("scalar", &[], &[99.0]),
                entry("x", &["y"], &[1.0, 2.0, 3.0]),
                entry("y", &["y"], &[11.0, 12.0, 13.0]),
            ],
        }));
        let made = cut(
            &rel,
            &names(&["x"]),
            vec![piece(0, 0, 1.0, 3.0)],
            (&[], false),
            &mut sources,
        )
        .unwrap();
        assert_eq!(ends(&made.rel, "x"), num(1.0, 3.0));
        assert_eq!(ends(&made.rel, "y"), num(11.0, 13.0));
        assert_eq!(ends(&made.rel, "scalar"), num(99.0, 99.0));
        assert_eq!(made.trimmed, HashSet::from(["y".to_string()]));
        assert_eq!(
            sources.riders,
            [(0, "x".to_string(), Bound::Num(1.0), Bound::Num(3.0))]
        );
    }
}
