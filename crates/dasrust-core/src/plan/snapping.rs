//! The rows a spool's `snap_coords` restates (`Spool.snap_coords`): those
//! holding a dimension whose step they state none of, or a descending one,
//! and every row holding it where a step or a reversal is asked for; a
//! snap changes only their labels. One that turns a dimension round turns
//! the coordinates along it too.

use std::sync::Arc;

use arrow_array::Array;

use crate::relation::defs::Bound;
use crate::relation::{CoordCol, Relation};

/// The dimensions the rows hold, sorted.
pub fn dims(rel: &Relation) -> Vec<String> {
    let r = &rel.rows.dims;
    let mut out: Vec<String> = (0..rel.len())
        .filter(|&i| r.is_valid(i))
        .flat_map(|i| r.value(i).split(','))
        .filter(|d| !d.is_empty())
        .map(str::to_string)
        .collect();
    out.sort();
    out.dedup();
    out
}

/// The rows holding `dim` as a dimension, stating its labels.
pub fn stating(rel: &Relation, dim: &str) -> Vec<usize> {
    let states = |i: usize| (rel.coords_named(dim)).any(|c| c.held(i) && !c.lo.is_null(i));
    let has = |&i: &usize| rel.has_dim(i, dim) && states(i);
    (0..rel.len()).filter(has).collect()
}

/// Whether a snap moves the labels along `dim` of row `i`; with `every`, it
/// does.
pub fn moving(rel: &Relation, dim: &str, i: usize, every: bool) -> bool {
    let c = rel.coords_named(dim).find(|c| c.held(i));
    moves(c.and_then(|c| c.step.get(i)).as_ref(), every)
}

/// The other coordinates along `dim` alone that a snap turns round with it
/// in row `i`, to run up or, `reverse`, down; all of them where the row
/// doesn't tell which way it runs.
pub fn riders(rel: &Relation, dim: &str, i: usize, reverse: bool) -> Vec<Arc<str>> {
    let way = rel.coords_named(dim).find(|c| c.held(i)).and_then(|c| {
        let step = c.step.get(i).as_ref().and_then(sign);
        step.or(rel.defs.get(c.def.value(i)).direction)
    });
    if way == Some(if reverse { -1 } else { 1 }) {
        return vec![];
    }
    let rides = |c: &&CoordCol| *c.name != *dim && c.dims.is_valid(i) && c.dims.value(i) == dim;
    let on = rel.coords.iter().filter(|c| c.held(i)).filter(rides);
    on.map(|c| c.name.clone()).collect()
}

/// The sign of a step, None for one that is no number.
fn sign(step: &Bound) -> Option<i64> {
    match step {
        Bound::Num(x) if x.is_nan() => None,
        Bound::Num(x) => Some((*x > 0.0) as i64 - (*x < 0.0) as i64),
        Bound::Ticks(t) => Some(t.signum()),
        Bound::Str(_) => None,
    }
}

/// Whether a snap moves the labels of a coordinate stating this step.
fn moves(step: Option<&Bound>, every: bool) -> bool {
    match step {
        _ if every => true,
        Some(Bound::Num(x)) => x.is_nan() || *x < 0.0,
        Some(Bound::Ticks(t)) => *t < 0,
        Some(Bound::Str(_)) => false,
        None => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_step_or_a_descending_one_moves() {
        let ok = [
            Bound::Num(1.0),
            Bound::Num(0.0),
            Bound::Num(-0.0),
            Bound::Ticks(5),
            Bound::Ticks(0),
        ];
        let not = [Bound::Num(-1.0), Bound::Num(f64::NAN), Bound::Ticks(-5)];
        assert!(
            ok.iter()
                .all(|s| !moves(Some(s), false) && moves(Some(s), true))
        );
        assert!(not.iter().all(|s| moves(Some(s), false)));
        assert!(moves(None, false));
    }

    #[test]
    fn a_row_states_the_dimensions_it_holds() {
        use crate::relation::codec::tests::numeric;
        use crate::relation::strings;
        let at = ("x", 0.0, 4.0, 1.0, 5);
        let mut rel = numeric(&[(1, 0, &[at]), (2, 1, &[at]), (3, 2, &[])]);
        rel.rows.dims = strings([Some("y,x"), Some("xs"), Some("x")]);
        // the second holds a coordinate of the name, the third no labels
        assert_eq!(stating(&rel, "x"), [0]);
    }

    #[test]
    fn a_turn_takes_what_lies_along_the_dimension_alone() {
        use crate::relation::codec::tests::numeric;
        use crate::relation::strings;
        let mut rel = numeric(&[
            (1, 0, &[("x", 0.0, 4.0, 1.0, 5), ("r", 0.0, 8.0, 2.0, 5)]),
            (2, 1, &[("x", 0.0, 4.0, -1.0, 5), ("r", 0.0, 8.0, 2.0, 5)]),
            (3, 2, &[("x", 0.0, 4.0, -1.0, 5), ("r", 0.0, 8.0, 2.0, 5)]),
        ]);
        let r = rel.coords.iter_mut().find(|c| &*c.name == "r").unwrap();
        r.dims = strings([Some("x"), Some("x"), Some("x,y")]);
        let turned = |i, reverse| riders(&rel, "x", i, reverse).len();
        assert_eq!([turned(0, false), turned(0, true)], [0, 1]);
        assert_eq!([turned(1, false), turned(1, true)], [1, 0]);
        assert_eq!([turned(2, false), turned(2, true)], [0, 0]);
    }
}
