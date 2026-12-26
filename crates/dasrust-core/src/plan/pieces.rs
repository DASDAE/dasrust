//! Explicit windows' pieces cut to the samples their rows hold
//! (`window_plan`): each piece's bounds on a dimension moved to the first
//! and last labels its row holds inside them, read from the index where it
//! holds a file's grid exactly and from the caller otherwise; pieces that
//! keep no sample dropped; and the rows cut to their pieces, with every
//! coordinate on a cut dimension.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use arrow_array::{Array, BooleanArray};

use crate::catalog::replay::{indexed_coord, windowed};
use crate::coords::Coord;
use crate::coords::numeric::NumericCoord;
use crate::error::{Arg, Error, Kind, Result};
use crate::plan::along::Units;
use crate::plan::windows::{Piece, Samples, envelope};
use crate::relation::defs::Bound;
use crate::relation::{Relation, text_at};

/// Bounds per piece, None where a piece leaves its row whole.
pub type Cuts = Vec<Option<(Bound, Bound)>>;

/// Reads a row's coordinate as it loads; None where it holds none.
pub type Read<'a> = &'a mut dyn FnMut(usize, &str) -> Result<Option<Coord>>;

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

/// The dimensions row `i`'s coordinate `name` lies on.
fn dims_of<'a>(rel: &'a Relation, i: usize, name: &'a str) -> impl Iterator<Item = &'a str> {
    let held = rel.coords_named(name).find(|c| c.held(i));
    held.map_or("", |c| text_at(&c.dims, i)).split(',')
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

/// The coordinate `name` of row `i`, or a refusal where no source tells it.
fn told(rel: &Relation, i: usize, name: &str, read: Read<'_>) -> Result<Arc<NumericCoord>> {
    if let Some(Coord::Numeric(coord)) = read(i, name)? {
        return Ok(coord);
    }
    let path = &rel.rows.source_path;
    let mut args = vec![Arg::Str(name.to_string())];
    let at = match path.is_valid(i) {
        true => {
            args.push(Arg::Str(path.value(i).to_string()));
            "{!r}"
        }
        false => "None",
    };
    let msg = format!("No {{!r}} labels in {at}: coordinate metadata is unavailable.");
    Err(Error::new(Kind::MissingPatch, msg, args))
}

/// The bounds `asked` of a row stating them in units of its own, moved to
/// the first and last of its labels inside them; None where none is.
fn on_samples(
    coord: Arc<NumericCoord>,
    mut asked: Vec<(Bound, Bound)>,
    stated: &str,
    units: &mut dyn Units,
) -> Result<Vec<Option<(Bound, Bound)>>> {
    let other = |own: &Arc<str>| **own != *stated && !stated.is_empty();
    let own = coord.units.clone().filter(other);
    if let Some(own) = &own {
        respelled(asked.iter_mut(), (stated, own), units)?;
    }
    let labels = Samples::of(coord)?;
    let mut held = vec![];
    for (lo, hi) in &asked {
        held.push(labels.inside(lo, hi)?);
    }
    if let Some(own) = &own {
        respelled(held.iter_mut().flatten(), (own, stated), units)?;
    }
    Ok(held)
}

/// Bounds of numbers told in one unit, told in another.
fn respelled<'a>(
    bounds: impl Iterator<Item = &'a mut (Bound, Bound)>,
    (from, to): (&str, &str),
    units: &mut dyn Units,
) -> Result<()> {
    let ends = bounds.flat_map(|(lo, hi)| [lo, hi]);
    let mut numbers: Vec<&mut f64> = ends
        .filter_map(|end| match end {
            Bound::Num(x) => Some(x),
            _ => None,
        })
        .collect();
    let values: Vec<f64> = numbers.iter().map(|x| **x).collect();
    let values = units.convert(&values, from, to)?;
    numbers.iter_mut().zip(values).for_each(|(x, y)| **x = y);
    Ok(())
}

/// The `pieces` of windows on `names` over `rel`, each cut on every
/// dimension to the samples its row holds there. The view's selections cut
/// the dimensions `selected`, and leave the others whole; where `files` (a
/// directory's rows), a grid of integers or ticks the index holds exactly
/// is read from it.
pub fn cut(
    rel: &Relation,
    names: &[String],
    pieces: Vec<Piece>,
    (selected, files): (&HashSet<String>, bool),
    (read, units): (Read<'_>, &mut dyn Units),
) -> Result<Cut> {
    let mut pieces = pieces;
    let unselected = |i: usize, x: &str| !dims_of(rel, i, x).any(|d| selected.contains(d));
    let mut keep = vec![true; pieces.len()];
    for (d, x) in names.iter().enumerate() {
        let mut asked: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for k in (0..pieces.len()).filter(|&k| pieces[k].cuts[d].is_some()) {
            asked.entry(pieces[k].row).or_default().push(k);
        }
        for (i, of) in asked {
            let indexed = (files && unselected(i, x)).then(|| indexed_coord(rel, i, x));
            let coord = match indexed.flatten() {
                Some(coord) => coord,
                None => told(rel, i, x, read)?,
            };
            let col = rel.coords_named(x).find(|c| c.held(i));
            let stated = col.map_or("", |c| text_at(&c.units, i));
            let bounds = of.iter().filter_map(|&k| pieces[k].cuts[d].clone());
            let held = on_samples(coord, bounds.collect(), stated, units)?;
            for (k, cut) in of.into_iter().zip(held) {
                keep[k] &= cut.is_some();
                pieces[k].cuts[d] = cut;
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
        // the plan cuts its own dimension, by its members' windows
        let mine = |p: &Piece| changed(d, p).filter(|_| d > 0 || !is_dim(rel, p.row, x));
        let cuts: Cuts = pieces.iter().map(mine).collect();
        cut = windowed(cut, x, &cuts, selected);
        for k in (0..rows.len()).filter(|&k| cuts[k].is_some()) {
            let whole = |d: &&str| envelope(&cut, d, k) == envelope(rel, d, rows[k]);
            let parts = dims_of(rel, rows[k], x).filter(|d| !whole(d));
            trimmed.extend(parts.map(String::from));
        }
        let modified = (0..rows.len()).map(|k| cut.rows.modified.value(k) || cuts[k].is_some());
        cut.rows.modified = BooleanArray::from_iter(modified.map(Some));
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

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::coords::build::labelled;
    use crate::relation::codec::tests::{Held, numeric};
    use crate::relation::{Bounds, Family, strings};
    use crate::values::Column;

    fn coord(labels: &[f64], units: Option<&str>) -> Coord {
        let units = units.map(Arc::from);
        labelled(&Column::f64s(labels.to_vec()), units, usize::MAX).unwrap()
    }

    /// Rows' labels as their sources hold them, in `units` of their own, and
    /// how often each is read.
    #[derive(Default)]
    struct Sources {
        labels: HashMap<(usize, String), Vec<f64>>,
        units: Option<&'static str>,
        reads: BTreeMap<(usize, String), usize>,
    }

    /// What converts metres and centimetres.
    struct Metric;

    impl Units for Metric {
        fn base(&mut self, _unit: &str) -> Result<String> {
            Ok("m".to_string())
        }

        fn convert(&mut self, values: &[f64], from: &str, to: &str) -> Result<Vec<f64>> {
            let by = match (from, to) {
                ("m", "cm") => 100.0,
                ("cm", "m") => 0.01,
                other => panic!("{other:?} are not converted"),
            };
            Ok(values.iter().map(|x| x * by).collect())
        }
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
    }

    /// The windows' pieces, of rows whose dimensions `selected` a selection
    /// cut, and which are a directory's where `files`.
    fn made(
        rel: &Relation,
        names: &[&str],
        pieces: Vec<Piece>,
        (selected, files): (&[&str], bool),
        sources: &mut Sources,
    ) -> Result<Cut> {
        let names: Vec<String> = names.iter().map(|x| x.to_string()).collect();
        let selected = selected.iter().map(|x| x.to_string()).collect();
        let mut read = |row: usize, name: &str| {
            let place = (row, name.to_string());
            *sources.reads.entry(place.clone()).or_default() += 1;
            let labels = sources.labels.get(&place);
            Ok(labels.map(|v| coord(v, sources.units)))
        };
        let host = (&mut read as Read<'_>, &mut Metric as _);
        cut(rel, &names, pieces, (&selected, files), host)
    }

    fn num(lo: f64, hi: f64) -> Option<(Bound, Bound)> {
        Some((Bound::Num(lo), Bound::Num(hi)))
    }

    fn piece(window: usize, row: usize, lo: f64, hi: f64) -> Piece {
        let cuts = vec![num(lo, hi)];
        Piece { window, row, cuts }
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
        let made = made(&rel, &["x"], pieces, (&[], false), &mut sources).unwrap();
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
        let once = [((0, "x".to_string()), 1), ((1, "x".to_string()), 1)];
        assert_eq!(sources.reads, BTreeMap::from(once));
        assert!(made.trimmed.is_empty());
    }

    #[test]
    fn bounds_meet_labels_in_other_units() {
        let mut rel = numeric(&[(1, 0, &[("x", 5.0, 9.0, 1.0, 5)])]);
        rel.coords[0].units = strings([Some("m")]);
        let labels = vec![500.0, 600.0, 700.0, 800.0, 900.0];
        let mut sources = Sources::of(&[(0, "x", labels)]);
        sources.units = Some("cm");
        let pieces = || vec![piece(0, 0, 5.0, 7.5), piece(1, 0, 7.2, 7.9)];
        let cut = made(&rel, &["x"], pieces(), (&[], false), &mut sources).unwrap();
        assert_eq!(cut.first, [num(5.0, 7.0)]);
        // where one of the two states none, they are taken as they stand
        rel.coords[0].units = strings([None::<&str>]);
        let cut = made(&rel, &["x"], pieces(), (&[], false), &mut sources).unwrap();
        assert!(cut.rows.is_empty());
    }

    #[test]
    fn a_row_without_labels_is_refused() {
        let mut rel = numeric(&[(1, 0, &[("x", 0.0, 4.0, 1.0, 5)])]);
        let refused = |rel: &Relation| {
            let window = vec![piece(0, 0, 0.0, 1.0)];
            let made = made(rel, &["x"], window, (&[], false), &mut Sources::default());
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
        let both = ["x".to_string(), "y".to_string()];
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
            let made = made(&rel, &["x"], pieces(), (selected, files), &mut sources).unwrap();
            assert_eq!(made.pieces[0].cuts[0], num(3.0, 6.0));
            assert_eq!(!sources.reads.is_empty(), reads, "{selected:?} {files}");
        }
        // Unknown coordinate dimensions establish no shared selection dimension.
        rel.coords[0].dims = strings([None::<&str>]);
        let mut sources = Sources::default();
        let made = made(&rel, &["x"], pieces(), (&["x"], true), &mut sources).unwrap();
        assert_eq!(made.pieces[0].cuts[0], num(3.0, 6.0));
        assert!(sources.reads.is_empty());
    }

    /// A row along `x` and `y`, of ten samples a step apart, `r` beside `y`,
    /// ten times its labels.
    fn row() -> (Relation, Sources) {
        let held: &[Held<'_>] = &[
            ("x", 0.0, 4.0, 1.0, 5),
            ("y", 0.0, 9.0, 1.0, 10),
            ("r", 0.0, 90.0, 10.0, 10),
        ];
        let mut rel = numeric(&[(1, 0, held)]);
        rel.rows.dims = strings([Some("x,y")]);
        rel.coords[2].dims = strings([Some("y")]);
        let labels = |n: usize, by: f64| (0..n).map(|k| k as f64 * by).collect();
        let sources = Sources::of(&[
            (0, "x", labels(5, 1.0)),
            (0, "y", labels(10, 1.0)),
            (0, "r", labels(10, 10.0)),
        ]);
        (rel, sources)
    }

    fn ends(rel: &Relation, name: &str) -> Option<(Bound, Bound)> {
        envelope(rel, name, 0)
    }

    fn trimmed(names: &[&str]) -> HashSet<String> {
        names.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn a_later_dimension_is_cut_with_what_rides_it() {
        let cuts = vec![num(0.0, 4.0), num(2.5, 6.5)];
        let window = || {
            let (window, row, cuts) = (0, 0, cuts.clone());
            vec![Piece { window, row, cuts }]
        };
        let (rel, mut sources) = row();
        let xy = ["x", "y"];
        let cut = made(&rel, &xy, window(), (&[], false), &mut sources).unwrap();
        assert_eq!(ends(&cut.rel, "y"), num(3.0, 6.0));
        assert_eq!(ends(&cut.rel, "r"), num(30.0, 60.0));
        assert_eq!(ends(&cut.rel, "x"), num(0.0, 4.0));
        assert!(cut.rel.rows.modified.value(0));
        assert_eq!(cut.trimmed, trimmed(&["y"]));
        assert_eq!(cut.later(), ["y"]);
        assert!(!sources.reads.contains_key(&(0, "r".to_string())));
        // where the row does not say which samples these are, as it states
        // no step or a selection cut it before, the rider is unknown
        let mut bare = rel.clone();
        bare.coords[1].step = Bounds::of(Family::Num, [None]);
        for (rel, selected) in [(&bare, &[][..]), (&rel, &["y"][..])] {
            let cut = made(rel, &xy, window(), (selected, false), &mut sources).unwrap();
            assert_eq!(ends(&cut.rel, "y"), num(3.0, 6.0));
            assert_eq!(cut.rel.unknown("r"), [true]);
            assert_eq!(cut.trimmed, trimmed(&["y"]));
        }
    }

    #[test]
    fn windows_off_the_dimensions_cut_the_one_they_lie_on() {
        let window = || vec![piece(0, 0, 25.0, 60.0)];
        let (rel, mut sources) = row();
        let cut = made(&rel, &["r"], window(), (&[], false), &mut sources).unwrap();
        assert_eq!(ends(&cut.rel, "r"), num(30.0, 60.0));
        assert_eq!(ends(&cut.rel, "y"), num(3.0, 6.0));
        assert_eq!(cut.trimmed, trimmed(&["y"]));
        // one of no step says nothing of the samples along it
        let mut bare = rel;
        bare.coords[2].step = Bounds::of(Family::Num, [None]);
        let cut = made(&bare, &["r"], window(), (&[], false), &mut sources).unwrap();
        assert_eq!(ends(&cut.rel, "r"), num(30.0, 60.0));
        assert_eq!(ends(&cut.rel, "y"), num(0.0, 9.0));
        assert!(cut.trimmed.is_empty());
    }
}
