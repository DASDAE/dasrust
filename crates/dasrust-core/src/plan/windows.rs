//! Explicit windows (`Spool.select` with `(n, 2)` arrays): window `w` of
//! every windowed dimension pairs with each row it reaches on all of them,
//! and each pair's piece is cut to the samples the row holds there
//! (`window_plan`). Pieces come window by window, rows in order; each is
//! one output of a chunk plan, its row's other dimensions narrowed in the
//! piece's own row.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{Array, BooleanArray};

use crate::coords::numeric::NumericCoord;
use crate::plan::along::Origin;
use crate::plan::output::{Member, Output, Plan};
use crate::plan::planner::{Members, OnGrid, carry_grids};
use crate::relation::defs::{Bound, Terms};
use crate::relation::{Bounds, Family, Relation};
use crate::values::tolerance::GRID_SNAP_RTOL;
use crate::values::{Column, Num, NumTy};

/// One windowed dimension, its windows in each row's units.
pub struct Dim {
    pub name: Arc<str>,
    /// Per row, its units' code into `ends`; None where it lacks the
    /// dimension.
    pub unit: Vec<Option<usize>>,
    /// Per units code, per window: inclusive bounds, an open end at the
    /// edge of its family.
    pub ends: Vec<Vec<(Bound, Bound)>>,
    /// Per window: open at both ends, spanning the dimension.
    pub spans: Vec<bool>,
}

/// A window's piece of a row: per dimension, the bounds it is cut to,
/// None where the row lacks the dimension or the window spans it.
#[derive(Clone, Debug)]
pub struct Piece {
    pub window: usize,
    pub row: usize,
    pub cuts: Vec<Option<(Bound, Bound)>>,
}

/// Row `i`'s envelope on `name`.
pub fn envelope(rel: &Relation, name: &str, i: usize) -> Option<(Bound, Bound)> {
    let c = rel.coords_named(name).find(|c| c.held(i))?;
    Some((c.lo.get(i)?, c.hi.get(i)?))
}

/// The pieces of `count` windows reaching rows on every dimension, each
/// cut to the row's envelope.
pub fn pieces(rel: &Relation, dims: &[Dim], count: usize) -> Vec<Piece> {
    let envelopes: Vec<Vec<Option<(Bound, Bound)>>> = dims
        .iter()
        .map(|d| (0..rel.len()).map(|i| envelope(rel, &d.name, i)).collect())
        .collect();
    let mut out = vec![];
    for window in 0..count {
        'rows: for row in 0..rel.len() {
            let mut cuts = vec![];
            for (d, env) in dims.iter().zip(&envelopes) {
                let (Some(u), Some((elo, ehi))) = (d.unit[row], &env[row]) else {
                    if !d.spans[window] {
                        continue 'rows;
                    }
                    cuts.push(None);
                    continue;
                };
                let (lo, hi) = &d.ends[u][window];
                if !(lo <= ehi && hi >= elo) {
                    continue 'rows;
                }
                let cut = (lo.clone().max(elo.clone()), hi.clone().min(ehi.clone()));
                cuts.push((!d.spans[window]).then_some(cut));
            }
            out.push(Piece { window, row, cuts });
        }
    }
    out
}

/// A label as the frame states it, None for a null one.
fn stated(x: Num) -> Option<Bound> {
    match x {
        Num::Time(..) => x.ns_ticks().map(Bound::Ticks),
        _ if x.is_null() => None,
        _ => Some(Bound::Num(x.cast(NumTy::F64).as_f64())),
    }
}

/// A coordinate's least and greatest labels as the frame states them.
pub fn extent(coord: &NumericCoord) -> Option<(Bound, Bound)> {
    Some((stated(coord.min().ok()?)?, stated(coord.max().ok()?)?))
}

/// The first and last of `labels` inside `lo..=hi`, None where none is;
/// floats of a coordinate with `step` taken to rounding (`_sample_bounds`).
pub fn on_samples(
    labels: &Column,
    step: Option<f64>,
    lo: &Bound,
    hi: &Bound,
) -> Option<(Bound, Bound)> {
    let margin = step
        .filter(|s| s.is_finite() && *s != 0.0)
        .map_or(0.0, |s| s.abs() * GRID_SNAP_RTOL);
    let widened = |b: &Bound, by: f64| match b {
        Bound::Num(x) => Bound::Num(x + by),
        other => other.clone(),
    };
    let (lo, hi) = (widened(lo, -margin), widened(hi, margin));
    let mut ends: Option<(Bound, Bound)> = None;
    for k in 0..labels.len() {
        let Some(label) = stated(labels.get(k)) else {
            continue;
        };
        if label < lo || label > hi {
            continue;
        }
        ends = Some(match ends {
            None => (label.clone(), label),
            Some((a, b)) => (a.min(label.clone()), b.max(label)),
        });
    }
    ends
}

/// The rows with `name`'s envelope narrowed where `cuts` gives bounds,
/// each such row marked cut.
pub fn narrowed(mut rel: Relation, name: &str, cuts: &[Option<(Bound, Bound)>]) -> Relation {
    let n = rel.len();
    for col in rel.coords.iter_mut().filter(|c| &*c.name == name) {
        let pick = |b: &Bounds, end: fn(&(Bound, Bound)) -> &Bound| {
            let family = col.family;
            Bounds::of(
                family,
                (0..n).map(|k| match &cuts[k] {
                    Some(c) if col.held(k) => Some(end(c).clone()),
                    _ => b.get(k),
                }),
            )
        };
        let (lo, hi) = (pick(&col.lo, |c| &c.0), pick(&col.hi, |c| &c.1));
        (col.lo, col.hi) = (lo, hi);
    }
    let modified = (0..n).map(|k| rel.rows.modified.value(k) || cuts[k].is_some());
    rel.rows.modified = BooleanArray::from_iter(modified.map(Some));
    rel
}

/// A plan of one output per row of `rel`, each a piece cut to `cuts` on
/// `name` where given, else its row's, and holding whatever its row holds
/// besides (`_pieces_plan`); `origins` says where each row's samples count
/// from.
pub fn plan(
    rel: &Relation,
    (name, origins): (&str, &[Origin]),
    cuts: &[Option<(Bound, Bound)>],
    policed: Vec<String>,
) -> Plan {
    let mut out = Plan {
        policed,
        ..Default::default()
    };
    let carried = vec![true; out.policed.len()];
    for (k, cut) in cuts.iter().enumerate() {
        let held = rel.coords_named(name).find(|c| c.held(k));
        let text = |a: &arrow_array::StringArray| a.is_valid(k).then(|| Arc::from(a.value(k)));
        let (lo, hi) = cut
            .clone()
            .or_else(|| envelope(rel, name, k))
            .unwrap_or((Bound::Num(f64::NAN), Bound::Num(f64::NAN)));
        let step = held.and_then(|c| c.step.get(k));
        let r = &rel.rows;
        let modified = r.modified.value(k) || cut.is_some();
        out.outputs.push(Output {
            id: k as i64,
            family: held.map_or(Family::Num, |c| c.family),
            first: k,
            lo: Some(lo.clone()),
            hi: Some(hi.clone()),
            step: step.clone(),
            grid: None,
            float: None,
            stretch: None,
            dtype: text(&r.dtype).unwrap_or_else(|| Arc::from("")),
            coord_dtype: held.and_then(|c| text(&c.dtype)),
            units: held.and_then(|c| text(&c.units)),
            carried: carried.clone(),
            size: (!modified && r.data_size.is_valid(k) && !r.forgot.value(k))
                .then(|| r.data_size.value(k)),
            new_dim: false,
            runs: vec![],
            key: None,
        });
        out.members.push(Member {
            output: k as i64,
            row: k,
            lo,
            hi,
            step,
            modified,
            units: None,
            segment: None,
            record: None,
        });
    }
    let grids = sliced_grids(rel, (name, origins), &out.members);
    for (o, grid) in out.outputs.iter_mut().zip(grids) {
        o.grid = grid;
    }
    out
}

/// Each piece's slice of its row's exact grid on `name`, where the row says
/// where its samples start (`_carry_grids`); only times state one.
fn sliced_grids(
    rel: &Relation,
    (name, origins): (&str, &[Origin]),
    members: &[Member],
) -> Vec<Option<Terms>> {
    let ticks = |(lo, hi): (Bound, Bound)| match (lo, hi) {
        (Bound::Ticks(a), Bound::Ticks(b)) => Some((a as i128, b as i128)),
        _ => None,
    };
    let mut rows = HashMap::new();
    for (k, origin) in origins.iter().enumerate() {
        let Some(col) = rel.coords_named(name).find(|c| c.held(k)) else {
            continue;
        };
        let def = rel.defs.get(col.def.value(k));
        let least = match origin {
            _ if !rel.rows.modified.value(k) => col.lo.get(k),
            Origin::Source => def.min.clone(),
            Origin::Label(b) => Some(b.clone()),
            Origin::Unplaced => None,
        };
        if let (Some(grid), Some(Bound::Ticks(least))) = (def.grid(), least) {
            rows.insert(rel.rows.patch_row.value(k), OnGrid::of(&grid, least));
        }
    }
    // each piece is its one member's output
    let on: Vec<(usize, (i128, i128))> = members
        .iter()
        .enumerate()
        .filter_map(|(k, m)| Some((k, ticks((m.lo.clone(), m.hi.clone()))?)))
        .collect();
    let picked = Members {
        out: on.iter().map(|&(k, _)| members[k].output).collect(),
        pid: on
            .iter()
            .map(|&(k, _)| rel.rows.patch_row.value(members[k].row))
            .collect(),
        lo: on.iter().map(|&(_, (lo, _))| lo).collect(),
        hi: on.iter().map(|&(_, (_, hi))| hi).collect(),
    };
    let mut out = vec![None; members.len()];
    let grids = carry_grids(&rows, &picked, &picked.out, &picked.lo, &picked.hi);
    for (&(k, _), grid) in on.iter().zip(grids) {
        out[k] = grid;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_envelopes_ignore_null_labels_and_input_order() {
        let labels = Column::f64s(vec![f64::NAN, 4.0, 1.0, 3.0, 2.0]);
        assert_eq!(
            on_samples(&labels, None, &Bound::Num(1.0), &Bound::Num(4.0)),
            Some((Bound::Num(1.0), Bound::Num(4.0)))
        );
        assert_eq!(
            on_samples(&labels, None, &Bound::Num(5.0), &Bound::Num(6.0)),
            None
        );
        assert_eq!(
            on_samples(
                &Column::f64s(vec![f64::NAN]),
                None,
                &Bound::Num(0.0),
                &Bound::Num(1.0)
            ),
            None
        );
        let ticks = Column::times(
            vec![crate::values::NAT, 4, 1, 3, 2],
            crate::values::TimeTy::ns(false),
        );
        assert_eq!(
            on_samples(&ticks, Some(1e12), &Bound::Ticks(2), &Bound::Ticks(3)),
            Some((Bound::Ticks(2), Bound::Ticks(3)))
        );
    }

    #[test]
    fn rounding_margin_uses_only_a_finite_nonzero_step() {
        let labels = Column::f64s(vec![0.0, 1.0, 2.0]);
        let near = Bound::Num(1.0 + GRID_SNAP_RTOL / 2.0);
        for step in [Some(1.0), Some(-1.0)] {
            assert_eq!(
                on_samples(&labels, step, &near, &near),
                Some((Bound::Num(1.0), Bound::Num(1.0)))
            );
            let outside = Bound::Num(1.0 + 2.0 * GRID_SNAP_RTOL);
            assert_eq!(on_samples(&labels, step, &outside, &outside), None);
        }
        for step in [None, Some(0.0), Some(f64::NAN), Some(f64::INFINITY)] {
            assert_eq!(on_samples(&labels, step, &near, &near), None);
        }
    }

    #[test]
    fn narrowing_preserves_absence_in_other_tick_families() {
        use crate::relation::CoordCol;
        use crate::relation::codec::tests::numeric;
        let mut rel = numeric(&[
            (1, 0, &[("x", 0.0, 4.0, 1.0, 5)]),
            (2, 1, &[("x", 0.0, 4.0, 1.0, 5)]),
        ]);
        let base = rel.defs.get(rel.coords[0].def.value(0)).clone();
        rel.coords.clear();
        for (row, family, dtype) in [
            (0, Family::Time, "datetime64[ns]"),
            (1, Family::Dur, "timedelta64[ns]"),
        ] {
            let mut def = base.clone();
            def.key = Arc::from(format!("sum:{dtype}"));
            def.family = family;
            def.dtype = Some(Arc::from(dtype));
            def.min = Some(Bound::Ticks(0));
            def.max = Some(Bound::Ticks(4));
            def.step = Some(Bound::Ticks(1));
            let mut codes = vec![None; 2];
            codes[row] = Some(Arc::make_mut(&mut rel.defs).code(def));
            let dims = codes.iter().map(|c| c.map(|_| Arc::from("x"))).collect();
            let dtypes = codes.iter().map(|c| c.map(|_| Arc::from(dtype))).collect();
            rel.coords.push(CoordCol::of_defs(
                Arc::from("x"),
                family,
                codes,
                dims,
                dtypes,
                &rel.defs,
            ));
        }
        let cut = Some((Bound::Ticks(1), Bound::Ticks(3)));
        let narrowed = narrowed(rel, "x", &[cut.clone(), cut]);
        for (row, col) in narrowed.coords.iter().enumerate() {
            assert_eq!(col.lo.get(row), Some(Bound::Ticks(1)));
            assert_eq!(col.hi.get(row), Some(Bound::Ticks(3)));
            assert_eq!(col.lo.get(1 - row), None);
            assert_eq!(col.hi.get(1 - row), None);
        }
    }
}
