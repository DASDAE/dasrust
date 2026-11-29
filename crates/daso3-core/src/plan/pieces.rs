//! Explicit windows' pieces cut to the samples their rows hold
//! (`window_plan`): each piece's bounds on a dimension moved to the first
//! and last labels its row holds inside them, read from the index where it
//! holds a file's grid exactly and from the caller otherwise; pieces that
//! keep no sample dropped; and the rows narrowed to their pieces, through
//! the coordinates riding a cut dimension where any does.

use std::collections::{HashMap, HashSet};

use arrow_array::Array;

use crate::catalog::replay::indexed_coord;
use crate::coords::Coord;
use crate::error::{Error, Kind, Result};
use crate::plan::windows::{Piece, envelope, extent, narrowed, on_samples};
use crate::relation::Relation;
use crate::relation::defs::Bound;
use crate::values::text::py_repr;

/// Bounds per piece, None where a piece leaves its row whole.
pub type Cuts = Vec<Option<(Bound, Bound)>>;

/// A row's coordinates a selection kept: each by name, with its
/// dimensions.
pub type Selected = Vec<(String, Vec<String>, Coord)>;

/// Cuts by coordinate.
type ByCoord = Vec<(String, Cuts)>;

/// What cutting pieces asks of its caller, which reads the sources.
pub trait PiecesHost {
    /// Row `row`'s coordinate `name` as it loads; None where it holds none.
    fn coord(&mut self, row: usize, name: &str) -> Result<Option<Coord>>;
    /// Row `row`'s coordinates as it loads, selected on `name` to
    /// `(lo, hi)`: each by name, with its dimensions; None where the row
    /// holds no `name` to select on.
    fn riders(
        &mut self,
        row: usize,
        name: &str,
        ends: (&Bound, &Bound),
    ) -> Result<Option<Selected>>;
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
            let msg = format!(
                "{} is non-dimensional on some patches; window it alone.",
                py_repr(x)
            );
            return Err(Error::text(Kind::Parameter, msg));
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
                let path = match path.is_valid(p.row) {
                    true => py_repr(path.value(p.row)),
                    false => "None".to_string(),
                };
                let msg = format!(
                    "No {} labels in {path}: coordinate metadata is unavailable.",
                    py_repr(x)
                );
                return Err(Error::text(Kind::MissingPatch, msg));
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
        let Some(entries) = host.riders(i, name, (lo, hi))? else {
            continue;
        };
        let Some(on) = entries.iter().find(|e| e.0 == name).map(|e| e.1.clone()) else {
            continue;
        };
        dims.extend(on.iter().cloned());
        for (coord, along, c) in &entries {
            if *along == on
                && let Coord::Numeric(c) = c
            {
                put(&mut out, coord, k, extent(c));
            }
        }
    }
    Ok((out, dims))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coords::build::labelled;
    use crate::relation::codec::tests::numeric;
    use crate::values::Column;

    /// Rows' labels as their sources hold them, the riders' selections
    /// asked of them, and what each gives: by coordinate, its dimensions
    /// and labels.
    #[derive(Default)]
    struct Sources {
        labels: HashMap<(usize, String), Vec<f64>>,
        riders: Vec<(usize, String)>,
        selected: Vec<(String, Vec<String>, Vec<f64>)>,
    }

    impl PiecesHost for Sources {
        fn coord(&mut self, row: usize, name: &str) -> Result<Option<Coord>> {
            let Some(v) = self.labels.get(&(row, name.to_string())) else {
                return Ok(None);
            };
            labelled(&Column::f64s(v.clone()), None, usize::MAX).map(Some)
        }

        fn riders(
            &mut self,
            row: usize,
            name: &str,
            _: (&Bound, &Bound),
        ) -> Result<Option<Selected>> {
            self.riders.push((row, name.to_string()));
            if self.selected.is_empty() {
                return Ok(None);
            }
            let coord = |v: &Vec<f64>| labelled(&Column::f64s(v.clone()), None, usize::MAX);
            let held = self
                .selected
                .iter()
                .map(|(n, d, v)| Ok((n.clone(), d.clone(), coord(v)?)));
            held.collect::<Result<_>>().map(Some)
        }
    }

    /// Two rows along `x`, 0..=4 and 5..=9.
    fn rows() -> Relation {
        numeric(&[
            (1, 0, &[("x", 0.0, 4.0, 1.0, 5)]),
            (2, 1, &[("x", 5.0, 9.0, 1.0, 5)]),
        ])
    }

    fn piece(window: usize, row: usize, lo: f64, hi: f64) -> Piece {
        Piece {
            window,
            row,
            cuts: vec![Some((Bound::Num(lo), Bound::Num(hi)))],
        }
    }

    #[test]
    fn pieces_move_to_the_samples_their_rows_hold() {
        let rel = rows();
        let mut sources = Sources::default();
        sources
            .labels
            .insert((0, "x".into()), vec![0.0, 1.0, 2.0, 3.0, 4.0]);
        sources.labels.insert((1, "x".into()), vec![5.0, 7.0, 9.0]);
        let names = vec!["x".to_string()];
        let pieces = vec![
            piece(0, 0, 0.5, 2.5),
            piece(0, 1, 5.5, 6.5),
            piece(1, 1, 6.0, 9.0),
        ];
        let made = cut(&rel, &names, pieces, (&[], false), &mut sources).unwrap();
        // the piece between 5 and 7 holds no sample of row 1
        assert_eq!(made.rows, [0, 1]);
        let ends: Vec<_> = made
            .pieces
            .iter()
            .map(|p| p.cuts[0].clone().unwrap())
            .collect();
        assert_eq!(
            ends,
            [
                (Bound::Num(1.0), Bound::Num(2.0)),
                (Bound::Num(7.0), Bound::Num(9.0))
            ]
        );
        // the first dimension's cuts are kept apart, where a piece cuts its row
        assert_eq!(made.first[0], Some((Bound::Num(1.0), Bound::Num(2.0))));
        assert_eq!(made.first[1], Some((Bound::Num(7.0), Bound::Num(9.0))));
        assert!(made.trimmed.is_empty() && sources.riders.is_empty());
    }

    #[test]
    fn a_row_without_labels_is_refused() {
        let rel = rows();
        let names = vec!["x".to_string()];
        let err = cut(
            &rel,
            &names,
            vec![piece(0, 0, 0.0, 1.0)],
            (&[], false),
            &mut Sources::default(),
        );
        let Err(err) = err else { panic!("no labels") };
        assert_eq!(err.kind, Kind::MissingPatch);
        assert_eq!(
            err.template,
            "No 'x' labels in 'f1.h5': coordinate metadata is unavailable."
        );
    }

    #[test]
    fn several_windowed_coordinates_must_each_be_dimensions() {
        let mut rel = numeric(&[(1, 0, &[("x", 0.0, 4.0, 1.0, 5), ("y", 0.0, 1.0, 1.0, 2)])]);
        let names = vec!["x".to_string(), "y".to_string()];
        assert!(dimensional(&rel, &names).is_ok());
        assert!(dimensional(&rel, &names[..1]).is_ok());
        rel.rows.dims = crate::relation::strings([Some("x")]);
        let Err(err) = dimensional(&rel, &names) else {
            panic!("y is no dimension")
        };
        assert_eq!(err.kind, Kind::Parameter);
        assert_eq!(
            err.template,
            "'y' is non-dimensional on some patches; window it alone."
        );
    }

    #[test]
    fn a_later_dimension_cut_narrows_the_row_through_what_rides_it() {
        let held: &[crate::relation::codec::tests::Held<'_>] =
            &[("x", 0.0, 4.0, 1.0, 5), ("y", 0.0, 9.0, 1.0, 10)];
        let rel = numeric(&[(1, 0, held)]);
        let mut sources = Sources::default();
        sources
            .labels
            .insert((0, "x".into()), vec![0.0, 1.0, 2.0, 3.0, 4.0]);
        sources
            .labels
            .insert((0, "y".into()), (0..10).map(f64::from).collect());
        let names = vec!["x".to_string(), "y".to_string()];
        let window = Piece {
            window: 0,
            row: 0,
            cuts: vec![
                Some((Bound::Num(0.0), Bound::Num(4.0))),
                Some((Bound::Num(2.5), Bound::Num(6.5))),
            ],
        };
        let made = cut(
            &rel,
            &names,
            vec![window.clone()],
            (&[], false),
            &mut sources,
        )
        .unwrap();
        // the row's own dimension, which nothing rides, is cut as it stands
        let y = made.rel.coords_named("y").next().unwrap();
        assert_eq!(
            (y.lo.get(0), y.hi.get(0)),
            (Some(Bound::Num(3.0)), Some(Bound::Num(6.0)))
        );
        assert!(made.rel.rows.modified.value(0));
        assert_eq!(made.trimmed, HashSet::from(["y".to_string()]));
        assert_eq!(made.later(), ["y"]);
        assert!(sources.riders.is_empty());
        // a coordinate riding it: the row is read selected, and each one
        // along the same dimensions takes the samples kept
        let mut riding = rel.clone();
        let x = riding.coords.iter_mut().find(|c| &*c.name == "x").unwrap();
        x.dims = crate::relation::strings([Some("x,y")]);
        sources.selected = vec![
            ("y".into(), vec!["y".into()], vec![3.0, 4.0, 5.0, 6.0]),
            ("x".into(), vec!["y".into()], vec![10.0, 11.0]),
        ];
        let made = cut(&riding, &names, vec![window], (&[], false), &mut sources).unwrap();
        assert_eq!(sources.riders, [(0, "y".to_string())]);
        let x = made.rel.coords_named("x").next().unwrap();
        assert_eq!(
            (x.lo.get(0), x.hi.get(0)),
            (Some(Bound::Num(10.0)), Some(Bound::Num(11.0)))
        );
        assert_eq!(made.trimmed, HashSet::from(["y".to_string()]));
    }
}
