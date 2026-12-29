//! The rows whose labels along a dimension only their sources tell
//! (`unseen_cuts`). The index holds the ends of a coordinate with no step,
//! and its runs; a row a selection cut then states the selection's bounds,
//! or what it held before, not the ends of what it keeps.

use crate::catalog::replay::known;
use crate::catalog::residual::Residuals;
use crate::relation::defs::{Bound, RunRow};
use crate::relation::{Family, Relation, text_at};

/// The rows of `rel` a selection of `residuals` cut along `name`, one of
/// their dimensions, where neither a step nor their runs place the labels
/// kept; `before` tells the rows of a plan made after such a cut, and `raw`
/// whether the rows are a plan's members, parts of what is read for them.
pub fn unseen(
    rel: &Relation,
    name: &str,
    (residuals, raw): (&Residuals, bool),
    mut before: impl FnMut(usize) -> bool,
) -> Vec<usize> {
    let mut out = vec![];
    let read = !raw && residuals.iter().next().is_some();
    // text has no runs to place
    let named = rel.coords.iter().enumerate();
    for (c, col) in named.filter(|(_, c)| &*c.name == name && c.family != Family::Str) {
        for i in (0..rel.len()).filter(|&i| col.held(i)) {
            let blank = col.step.is_blank(i);
            // the step of floats joined, say, does not tell them to the bit
            let float = !blank && text_at(&col.dtype, i).starts_with("float");
            let stepless = blank || (float && read && known(rel, c, i).is_none());
            let (ranged, blind) = cut(rel, (name, i), residuals, stepless);
            let blind = blind || (blank && before(i));
            if !(ranged || blind) || !rel.has_dim(i, name) || col.lo.is_blank(i) {
                continue;
            }
            let (Some(lo), Some(hi)) = (col.lo.get(i), col.hi.get(i)) else {
                continue;
            };
            let runs = &rel.defs.get(col.def.value(i)).runs;
            if blind || (ranged && !placed(runs, &lo, &hi)) {
                out.push(i);
            }
        }
    }
    out.sort_unstable();
    out
}

/// Whether a range cut row `i`'s labels of `name`, and whether some other
/// selection did which its runs do not follow. A selection by samples or
/// relative ones marks no row it cuts.
fn cut(
    rel: &Relation,
    (name, i): (&str, usize),
    residuals: &Residuals,
    stepless: bool,
) -> (bool, bool) {
    let modified = rel.rows.modified.value(i);
    let (mut ranged, mut blind) = (false, false);
    for (s, given) in residuals.iter() {
        let local = s.samples || s.relative;
        for ((other, _), value) in s.coords.iter().zip(given) {
            if local && value.all {
                continue;
            }
            if &**other == name {
                match local {
                    true => blind |= stepless,
                    false => ranged |= stepless && modified,
                }
            } else if let Some(c) = rel.coords_named(other).find(|c| c.held(i)) {
                let unplaced = stepless || c.step.is_blank(i);
                blind |= c.lies_on(i, name) && unplaced && (modified || local);
            }
        }
    }
    (ranged, blind)
}

/// Whether a row's runs say which labels a range from `lo` to `hi` keeps:
/// each it cuts places its labels, and one left alone states its step true.
fn placed(runs: &[RunRow], lo: &Bound, hi: &Bound) -> bool {
    let kept: Vec<&RunRow> = runs.iter().filter(|r| r.reaches(lo, hi)).collect();
    let whole = |r: &RunRow| r.min.as_ref() >= Some(lo) && r.max.as_ref() <= Some(hi);
    let alone = matches!(kept[..], [one] if !one.exact());
    !runs.is_empty() && !alone && kept.iter().all(|r| whole(r) || r.places())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::catalog::replay::{Sel, Selection};
    use crate::catalog::residual::Given;
    use crate::relation::codec::tests::numeric;

    fn run(count: i64, (min, max): (i64, i64), step: Option<i64>) -> RunRow {
        RunRow {
            count,
            min: Some(Bound::Ticks(min)),
            max: Some(Bound::Ticks(max)),
            step: step.map(Bound::Ticks),
            grid: None,
        }
    }

    #[test]
    fn runs_place_what_a_range_cuts_by_steps_of_whole_ticks() {
        let range = |a, b| (Bound::Ticks(a), Bound::Ticks(b));
        let says = |runs: &[RunRow], (lo, hi): (Bound, Bound)| placed(runs, &lo, &hi);
        let even = [run(4, (0, 30), Some(10)), run(3, (100, 120), Some(10))];
        assert!(says(&even, range(5, 110)) && says(&even, range(5, 25)));
        // in a hole between the two nothing is left to place
        assert!(says(&even, range(50, 60)));
        assert!(!says(&[], range(5, 110)));
        // a run with no step, or a rounded one, only where it is left whole
        for odd in [run(4, (0, 30), None), run(4, (0, 30), Some(9))] {
            let runs = [odd, run(3, (100, 120), Some(10))];
            assert!(says(&runs, range(0, 110)) && !says(&runs, range(5, 110)));
        }
        // and a rounded step is no spacing for the one run left
        let rounded = [run(4, (0, 30), Some(9)), run(3, (100, 120), Some(10))];
        assert!(!says(&rounded, range(0, 30)) && says(&rounded, range(100, 120)));
    }

    /// Two trimmed rows, stepless along `x`, the first with an even `y` on it.
    fn rows() -> Relation {
        let nan = f64::NAN;
        let mut rel = numeric(&[
            (1, 0, &[("x", 0.0, 4.0, nan, 5), ("y", 0.0, 4.0, 1.0, 5)]),
            (2, 1, &[("x", 5.0, 9.0, nan, 5)]),
        ]);
        rel.rows.modified = arrow_array::BooleanArray::from(vec![true, true]);
        for col in rel.coords.iter_mut().filter(|c| &*c.name == "y") {
            col.dims = crate::relation::strings([Some("x"), None]);
        }
        rel
    }

    fn one(name: &str, (samples, relative): (bool, bool), all: bool) -> Residuals {
        let sel = Selection {
            coords: vec![(Arc::from(name), Sel::Opaque)],
            samples,
            relative,
            bare: vec![true],
        };
        let value = Arc::new(());
        Residuals::new(vec![(
            sel,
            vec![Given {
                plain: true,
                all,
                value,
            }],
        )])
    }

    #[test]
    fn rows_a_selection_cut_unseen() {
        let rel = rows();
        let of = |r: &Residuals| unseen(&rel, "x", (r, false), |_| false);
        assert!(of(&Residuals::default()).is_empty());
        assert_eq!(of(&one("x", (false, false), false)), [0, 1]);
        // what rides the dimension, where it is held
        assert_eq!(of(&one("y", (false, false), false)), [0]);
        for local in [(true, false), (false, true)] {
            assert_eq!(of(&one("x", local, false)), [0, 1]);
            assert!(of(&one("x", local, true)).is_empty());
        }
        assert_eq!(
            unseen(&rel, "x", (&Residuals::default(), false), |i| i == 1),
            [1]
        );
        assert!(
            unseen(&rel, "y", (&one("y", (true, false), false), false), |_| {
                true
            })
            .is_empty()
        );
    }

    #[test]
    fn floats_a_step_apart_are_seen_only_where_the_row_tells_them() {
        let steps = [("x", 0.0, 0.4, 0.1, 5)];
        let mut rel = numeric(&[(1, 0, &steps), (2, 1, &[("x", 0.0, 2.0, 0.5, 5)])]);
        rel.rows.modified = arrow_array::BooleanArray::from(vec![true, true]);
        rel.coords[0].dtype = crate::relation::strings([Some("float64"); 2]);
        let range = one("x", (false, false), false);
        let of = |r: &Residuals, raw| unseen(&rel, "x", (r, raw), |_| false);
        assert_eq!(of(&range, false), [0]);
        assert!(of(&range, true).is_empty());
        assert!(of(&Residuals::default(), false).is_empty());
    }
}
