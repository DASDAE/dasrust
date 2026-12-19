//! The rows a spool's `snap_coords` restates (`Spool.snap_coords`): those
//! holding a dimension whose step they state none of, or a descending one,
//! and every row holding it where a step or a reversal is asked for; a
//! snap changes only their labels.

use arrow_array::Array;

use crate::relation::Relation;
use crate::relation::defs::Bound;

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

/// The rows holding `dim` as a dimension whose labels a snap moves; with
/// `every`, all of them.
pub fn moving(rel: &Relation, dim: &str, every: bool) -> Vec<usize> {
    let r = &rel.rows.dims;
    let step = |i: usize| {
        rel.coords_named(dim)
            .find(|c| c.held(i))
            .and_then(|c| c.step.get(i))
    };
    (0..rel.len())
        .filter(|&i| r.is_valid(i) && holds(r.value(i), dim) && moves(step(i).as_ref(), every))
        .collect()
}

/// Whether a row's dims name `dim`.
fn holds(dims: &str, dim: &str) -> bool {
    dims.split(',').any(|d| d == dim)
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
    fn a_dimension_is_named_whole() {
        assert!(holds("time,distance", "time") && holds("distance", "distance"));
        assert!(!holds("times,distance", "time") && !holds("", "time"));
    }
}
