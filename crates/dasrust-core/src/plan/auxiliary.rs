//! The coordinates a plan's outputs hold off their dimensions, described
//! from their members (`planned._aux_coord_info`): each envelope the
//! members' joined, cut to the samples each member's window keeps, an
//! identity only where the values provably survive assembly.

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::Array;

use super::derived::Stated;
use super::output::Conflict;
use crate::catalog::pred::{CoordRange, Span};
use crate::catalog::replay::{Sel, windowed};
use crate::coords::float_grid::FloatTerms;
use crate::error::{Error, Result};
use crate::relation::defs::{Bound, Def, Terms};
use crate::relation::{Bounds, CoordCol, Family, Relation};

/// One member of an output, as the description reads it.
pub struct Fed {
    pub row: usize,
    /// Its window along the plan's dimension, where its row was cut.
    pub window: Option<(Bound, Bound)>,
    /// The units the window is stated in.
    pub units: Option<Arc<str>>,
    pub modified: bool,
    /// Its row keeps its source's range along the plan's dimension
    /// (`_{dim}_src_low`): a member an earlier plan cut from its source,
    /// stating its riders whole, whose samples count from that range.
    pub ranged: bool,
}

/// A coordinate an output holds off its dimensions.
pub struct Held {
    pub name: Arc<str>,
    pub family: Family,
    pub dims: Arc<str>,
    pub def: Def,
}

/// What one member states of a coordinate.
#[derive(Clone, Default)]
struct Cell {
    lo: Option<Bound>,
    hi: Option<Bound>,
    step: Option<Bound>,
    key: Option<Arc<str>>,
    units: Option<Arc<str>>,
    grid: Option<Terms>,
    /// Its source's float grid, and the grid's length.
    float: Option<(FloatTerms, i64)>,
    /// The dtype its labels are stored in.
    dtype: Option<Arc<str>>,
    windowed: bool,
    family: Option<Family>,
    /// The member holds the coordinate as a rider of unknown range.
    unknown: bool,
}

/// Row `i`'s bound, NaN read as none.
fn bound(b: &Bounds, i: usize) -> Option<Bound> {
    b.get(i)
        .filter(|x| !matches!(x, Bound::Num(v) if v.is_nan()))
}

/// The lesser (or greater) of two bounds of one kind; None where they do
/// not compare.
fn extreme(a: Option<Bound>, b: Option<Bound>, least: bool) -> Option<Option<Bound>> {
    use std::cmp::Ordering;
    let (Some(x), Some(y)) = (&a, &b) else {
        return Some(a.or(b));
    };
    let order = match (x, y) {
        (Bound::Num(x), Bound::Num(y)) => x.partial_cmp(y)?,
        (Bound::Ticks(x), Bound::Ticks(y)) => x.cmp(y),
        (Bound::Str(x), Bound::Str(y)) => x.cmp(y),
        _ => return None,
    };
    let first = if least {
        order != Ordering::Greater
    } else {
        order != Ordering::Less
    };
    Some(Some(if first { x.clone() } else { y.clone() }))
}

/// The distinct values a set of cells states, nulls left out, to the
/// second: whether they agree is all that is asked of them.
fn distinct<T: PartialEq + Clone>(values: impl Iterator<Item = Option<T>>) -> Vec<T> {
    let mut out: Vec<T> = vec![];
    for v in values.flatten() {
        if !out.contains(&v) {
            out.push(v);
        }
        if out.len() > 1 {
            break;
        }
    }
    out
}

/// The coordinate's column of a shown family holding row `i`.
fn column<'a>(
    rel: &'a Relation,
    families: &[Family],
    name: &'a str,
    i: usize,
) -> Option<&'a CoordCol> {
    rel.coords_named(name)
        .find(|c| c.held(i) && families.contains(&c.family))
}

/// What row `i` states of a coordinate; `lost` is whether it holds it
/// unknown.
fn cell(rel: &Relation, c: &CoordCol, i: usize, lost: bool) -> Cell {
    let def = rel.defs.get(c.def.value(i));
    let (lo, hi) = (bound(&c.lo, i), bound(&c.hi, i));
    // a zero step is kept only between equal ends, the one sample they name
    let step = bound(&c.step, i).filter(|s| !matches!(s, Bound::Num(x) if *x == 0.0) || lo == hi);
    Cell {
        lo,
        hi,
        step,
        // only a value identity is a key the members can share; a summary
        // states none (the frame's `_{name}_def_key`)
        key: def.data_id().map(|_| def.key.clone()),
        units: c.units.is_valid(i).then(|| Arc::from(c.units.value(i))),
        grid: def.grid(),
        float: def.float.zip(def.len),
        dtype: c.dtype.is_valid(i).then(|| Arc::from(c.dtype.value(i))),
        windowed: false,
        family: Some(c.family),
        unknown: lost,
    }
}

impl Cell {
    /// The rider unknown: no range, step or identity.
    fn unknown(self) -> Cell {
        Cell {
            lo: None,
            hi: None,
            step: None,
            key: None,
            unknown: true,
            ..self
        }
    }

    /// The rider as a window left it, whose ends these are.
    fn cut(self, lo: Option<Bound>, hi: Option<Bound>) -> Cell {
        Cell {
            windowed: (&lo, &hi) != (&self.lo, &self.hi) && lo.is_some(),
            lo,
            hi,
            ..self
        }
    }
}

/// The windows cutting the members' riders along the plan's dimension.
struct Windows<'a> {
    /// Per member, in the outputs' order: its window, where its source
    /// states the dimension in the window's units, which alone places its
    /// samples.
    of: Vec<Option<&'a (Bound, Bound)>>,
    /// The members' rows cut to them, and whether each holds a sample of
    /// its own; None where the parent's selections trimmed the dimension
    /// first, or no rider lies on it.
    cut: Option<(Relation, Vec<bool>)>,
}

impl<'a> Windows<'a> {
    fn new(rel: &Relation, members: &[&'a Fed], dim: &str, trimmed: bool) -> Windows<'a> {
        let along = |i: usize| rel.coords_named(dim).find(|d| d.held(i));
        let of: Vec<_> = members
            .iter()
            .map(|f| {
                let own = along(f.row).and_then(|d| rel.defs.get(d.def.value(f.row)).units.clone());
                let same = f.units.is_none() || own.is_none() || own == f.units;
                f.window.as_ref().filter(|_| same)
            })
            .collect();
        let rides = |c: &CoordCol| {
            &*c.name != dim && (0..rel.len()).any(|i| c.held(i) && c.lies_on(i, dim))
        };
        let any = of.iter().any(Option::is_some) && rel.coords.iter().any(rides);
        let cut = (any && !trimmed).then(|| {
            let rows: Vec<usize> = members.iter().map(|f| f.row).collect();
            let bare = Relation {
                attrs: vec![],
                ..rel.clone()
            };
            let mut rows = bare.take(&rows);
            let ranges: Vec<Option<Sel>> = (0..of.len())
                .map(|k| {
                    let (lo, hi) = of[k]?;
                    Some(Sel::Range(CoordRange {
                        family: along(members[k].row)?.family,
                        native: Span {
                            lo: Some(lo.clone()),
                            hi: Some(hi.clone()),
                        },
                        by_unit: None,
                        times: None,
                    }))
                })
                .collect();
            whole(&mut rows, dim, members);
            windowed(rows, dim, &ranges)
        });
        Windows { of, cut }
    }

    /// Member `k`'s rider, held by its row `i` in the column `c`, cut to
    /// the samples its window keeps (`_trim_to_member_windows`).
    fn trim(
        &self,
        cell: Cell,
        k: usize,
        (rel, dim): (&Relation, &str),
        c: &CoordCol,
        i: usize,
    ) -> Cell {
        let Some((lo, hi)) = self.of[k].filter(|_| c.lies_on(i, dim)) else {
            return cell;
        };
        let alone = c.dims.value(i) == dim;
        let Some((cut, kept)) = &self.cut else {
            // the parent's selections cut the row first, so the samples of
            // a window that moves it are none its envelopes place
            let own = rel.coords_named(dim).find(|d| d.held(i));
            let ends = own.map(|d| (d.lo.get(i), d.hi.get(i)));
            let moved = ends.is_some_and(|x| x != (Some(lo.clone()), Some(hi.clone())));
            return match moved && alone {
                true => cell.unknown(),
                false => cell,
            };
        };
        if cell.lo.is_none() {
            return cell;
        }
        // a window holding no sample of the row loses its riders on that
        // dimension alone, else leaves their envelopes as they are
        if !kept[k] {
            return match alone {
                true => cell.unknown(),
                false => cell,
            };
        }
        let named = |x: &&CoordCol| x.held(k) && x.family == c.family;
        match cut.coords_named(&c.name).find(named) {
            Some(x) if cut.unknown_at(&c.name, k) => {
                cell.cut(bound(&x.lo, k), bound(&x.hi, k)).unknown()
            }
            Some(x) => cell.cut(bound(&x.lo, k), bound(&x.hi, k)),
            None => cell,
        }
    }
}

/// The members' rows an earlier plan cut from their sources, whose samples
/// count from their sources' ranges, their definitions' own.
fn whole(rows: &mut Relation, dim: &str, members: &[&Fed]) {
    let defs = rows.defs.clone();
    for col in rows.coords.iter_mut().filter(|c| &*c.name == dim) {
        let ranged = (0..members.len()).filter(|&k| members[k].ranged && col.held(k));
        let ends: Vec<_> = ranged
            .filter_map(|k| {
                let def = defs.get(col.def.value(k));
                Some((k, (def.min.clone()?, def.max.clone()?)))
            })
            .collect();
        if !ends.is_empty() {
            col.restate_ends(&ends);
        }
    }
}

/// The step a rider joined end to end along a concatenation keeps: one
/// shared step, each member continuing the one before exactly; an end a
/// step past an i64 is refused, as pandas' addition refuses it.
fn joined_step(cells: &[Cell]) -> Result<Option<Bound>> {
    let Some(step) = cells.first().and_then(|c| c.step.clone()) else {
        return Ok(None);
    };
    for c in cells {
        if c.step.as_ref() != Some(&step) {
            return Ok(None);
        }
    }
    let past = || Error::overflow("Overflow in int64 addition");
    for w in cells.windows(2) {
        let follows = match (&w[0].hi, &w[0].lo, &w[1].lo, &w[1].hi, &step) {
            (
                Some(Bound::Ticks(ahi)),
                Some(Bound::Ticks(alo)),
                Some(Bound::Ticks(blo)),
                Some(Bound::Ticks(bhi)),
                Bound::Ticks(s),
            ) => {
                if *s >= 0 {
                    ahi.checked_add(*s).ok_or_else(past)? == *blo
                } else {
                    alo.checked_add(*s).ok_or_else(past)? == *bhi
                }
            }
            (
                Some(Bound::Num(ahi)),
                Some(Bound::Num(alo)),
                Some(Bound::Num(blo)),
                Some(Bound::Num(bhi)),
                Bound::Num(s),
            ) => {
                if *s >= 0.0 {
                    *blo == ahi + s
                } else {
                    *bhi == alo + s
                }
            }
            _ => false,
        };
        if !follows {
            return Ok(None);
        }
    }
    Ok(Some(step))
}

/// The coordinates each output holds off its dimensions. `outputs` gives
/// each output's dimensions and members; `dim` is the plan's dimension,
/// `trimmed` the dimensions the parent's selections trim; `filled`, a
/// fill's samples held and size by output. A rider's step past an i64,
/// which dascore's plan refuses, is returned beside them.
pub fn aux(
    rel: &Relation,
    outputs: &[(Option<Arc<str>>, Vec<Fed>)],
    dim: &str,
    trimmed: &HashSet<String>,
    (concat, conflict): (bool, Conflict),
    filled: Option<&[(f64, f64)]>,
) -> (Vec<Vec<Held>>, Option<Error>) {
    let mut out: Vec<Vec<Held>> = outputs.iter().map(|_| vec![]).collect();
    let mut refused = None;
    let mut names: Vec<Arc<str>> = vec![];
    for c in &rel.coords {
        // a private coordinate is no catalog's to state; the plan's own
        // coordinate is stated where it is no dimension of the output
        if !c.name.starts_with('_') && !names.contains(&c.name) {
            names.push(c.name.clone());
        }
    }
    let members: Vec<&Fed> = outputs.iter().flat_map(|(_, fed)| fed).collect();
    let windows = Windows::new(rel, &members, dim, trimmed.contains(dim));
    for name in names {
        let families = rel.shown(&name);
        // the dims a row states it on, the first row's standing in for an
        // output whose members state none or disagree (`_dims_by_output`)
        let dims_at = |i: usize| -> Option<Arc<str>> {
            let c = rel.coords_named(&name).find(|c| c.held(i))?;
            Some(Arc::from(if c.dims.is_valid(i) {
                c.dims.value(i)
            } else {
                ""
            }))
        };
        let Some(first) = (0..rel.len()).find_map(dims_at) else {
            continue;
        };
        let lost = rel.unknown(&name);
        let mut from = 0;
        for (j, (out_dims, fed)) in outputs.iter().enumerate() {
            let first_member = from;
            from += fed.len();
            let is_dim = out_dims
                .as_deref()
                .is_some_and(|d| d.split(',').any(|x| x == &*name));
            if is_dim || fed.is_empty() {
                continue;
            }
            // a scalar's dims are stated, as none
            let stated = distinct(fed.iter().map(|f| {
                let c = rel.coords_named(&name).find(|c| c.held(f.row))?;
                c.dims
                    .is_valid(f.row)
                    .then(|| Arc::<str>::from(c.dims.value(f.row)))
            }));
            let dims = match stated.len() {
                1 => stated[0].clone(),
                _ => first.clone(),
            };
            let rides = dims.split(',').any(|d| d == dim);
            let stale = dims.split(',').any(|d| trimmed.contains(d));
            let cells: Vec<Cell> = (first_member..from)
                .map(|k| {
                    let i = members[k].row;
                    let Some(c) = column(rel, &families, &name, i) else {
                        return Cell::default();
                    };
                    windows.trim(cell(rel, c, i, lost[i]), k, (rel, dim), c, i)
                })
                .collect();
            let held = |c: &Cell| c.lo.is_some() || c.key.is_some() || c.unknown;
            if !cells.iter().any(held) {
                continue;
            }
            // a member holding the rider unknown leaves its output's unknown
            let unknown = cells.iter().any(|c| c.unknown);
            let fold = |least: bool, pick: fn(&Cell) -> Option<Bound>| {
                cells
                    .iter()
                    .try_fold(None, |acc, c| extreme(acc, pick(c), least))
                    .flatten()
            };
            let (mut lo, mut hi) = match unknown {
                true => (None, None),
                false => (fold(true, |c| c.lo.clone()), fold(false, |c| c.hi.clone())),
            };
            let single = fed.len() == 1;
            let modified = fed.iter().any(|f| f.modified);
            let all_null = lo.is_none() && hi.is_none() && !unknown;
            let keys = distinct(cells.iter().map(|c| c.key.clone()));
            let windowed = cells.iter().any(|c| c.windowed);
            // windows of the plan's own coordinate hold parts of its source's
            let mut keep = keys.len() == 1 && !stale && !windowed && !unknown && &*name != dim;
            if rides {
                keep &= (single && !modified) || all_null;
            }
            let steps = distinct(cells.iter().map(|c| c.step.clone()));
            // a lone member's rider keeps the grid its row states, and so
            // its step, as do members stating one rider of another
            // dimension alike, though not the values its identity
            // describes; a fractional grid's whole-tick step restates no
            // labels
            let fractional = cells.iter().any(|c| c.grid.is_some_and(|g| g.den > 1));
            let alike = single || {
                let ends =
                    |pick: fn(&Cell) -> Option<Bound>| distinct(cells.iter().map(pick)).len();
                !rides && ends(|c| c.lo.clone()).max(ends(|c| c.hi.clone())) == 1
            };
            let bare = !(rides && (stale || concat))
                && steps.len() == 1
                && alike
                && !keep
                && !fractional
                && !unknown;
            let mut step = if rides && concat {
                match joined_step(&cells) {
                    Ok(step) => step.filter(|_| !stale),
                    Err(e) => {
                        refused.get_or_insert(e);
                        None
                    }
                }
            } else {
                ((keep || bare) && steps.len() == 1).then(|| steps[0].clone())
            };
            let units = distinct(cells.iter().map(|c| c.units.clone()));
            let mut unit = (units.len() == 1).then(|| units[0].clone());
            let stating = cells.iter().filter(|c| c.lo.is_some() || c.hi.is_some());
            let families = distinct(stating.map(|c| c.family));
            if units.len() > 1 || families.len() > 1 {
                // spellings of one coordinate, or instants beside durations,
                // share no envelope
                lo = None;
                hi = None;
                step = None;
            }
            if conflict != Conflict::Raise && !concat {
                let lacking = !cells.iter().all(held);
                let ends = |c: &Cell| (c.lo.clone(), c.hi.clone(), c.key.clone(), c.units.clone());
                let differs = cells.iter().any(|c| ends(c) != ends(&cells[0]));
                let settled = if rides { lacking } else { lacking || differs };
                if settled {
                    let gone = !held(&cells[0]) || conflict == Conflict::Drop || rides;
                    if gone {
                        continue;
                    }
                    lo = cells[0].lo.clone();
                    hi = cells[0].hi.clone();
                    keep = false;
                    step = None;
                    unit = cells[0].units.clone();
                }
            }
            if rides && let Some(filled) = filled {
                // a filled sample gives a rider NaN or NaT, and no label
                let (held, size) = filled[j];
                let fills = |d: &str| {
                    ["float", "complex", "datetime64", "timedelta64"]
                        .iter()
                        .any(|k| d.starts_with(k))
                };
                let lacks = fed.iter().any(|f| {
                    rel.coords_named(&name)
                        .find(|c| c.held(f.row))
                        .is_some_and(|c| c.dtype.is_valid(f.row) && !fills(c.dtype.value(f.row)))
                });
                if held < size && lacks {
                    continue;
                }
                if held.is_nan() || held <= 0.0 {
                    (lo, hi) = (None, None);
                }
                if held.is_nan() || size.is_nan() || held < size {
                    step = None;
                }
            }
            let key = keep
                .then(|| cells.iter().find_map(|c| c.key.clone()))
                .flatten();
            let grid = keep.then(|| cells.iter().find_map(|c| c.grid)).flatten();
            // members alike state one float grid, though a window cut its
            // samples
            let shared = alike && cells.iter().all(|c| c.float == cells[0].float);
            let float = cells.iter().find_map(|c| c.float);
            let float = float.filter(|_| keep || shared);
            let dtypes = distinct(cells.iter().map(|c| c.dtype.clone()));
            // the family the stated values are of, output by output
            let family = cells
                .iter()
                .find(|c| c.lo.is_some() || c.hi.is_some())
                .and_then(|c| c.family)
                .unwrap_or(Family::Num);
            let def = if lo.is_none() && hi.is_none() {
                Stated::held(key, unit)
            } else {
                Stated {
                    family,
                    dtype: dtypes.first().filter(|_| dtypes.len() == 1).cloned(),
                    units: unit,
                    lo,
                    hi,
                    step,
                    key,
                    grid,
                    float,
                }
                .def_of(!bare)
            };
            out[j].push(Held {
                name: name.clone(),
                family: def.family,
                dims: dims.clone(),
                def,
            });
        }
    }
    (out, refused)
}

#[cfg(test)]
mod tests {
    use arrow_array::Float64Array;

    use super::*;

    #[test]
    fn bounds_keep_zero_but_not_nan() {
        let values = Bounds::Num(Float64Array::from(vec![Some(0.0), Some(f64::NAN), None]));
        assert_eq!(bound(&values, 0), Some(Bound::Num(0.0)));
        assert_eq!(bound(&values, 1), None);
        assert_eq!(bound(&values, 2), None);
    }

    #[test]
    fn extrema_ignore_absent_bounds() {
        let (low, high) = (Some(Bound::Num(-2.0)), Some(Bound::Num(5.0)));
        assert_eq!(extreme(low.clone(), high.clone(), true), Some(low.clone()));
        assert_eq!(extreme(high.clone(), low.clone(), false), Some(high));
        assert_eq!(extreme(None, low.clone(), true), Some(low.clone()));
        assert_eq!(extreme(low, None, false), Some(Some(Bound::Num(-2.0))));
        assert_eq!(extreme(None, None, true), Some(None));
        assert_eq!(
            extreme(Some(Bound::Num(0.0)), Some(Bound::Ticks(0)), true),
            None
        );
    }

    fn fed(row: usize) -> Fed {
        Fed {
            row,
            window: None,
            units: None,
            modified: false,
            ranged: false,
        }
    }

    fn riders() -> Relation {
        use crate::relation::codec::tests::numeric;
        use crate::relation::strings;
        let mut rel = numeric(&[
            (
                1,
                0,
                &[
                    ("x", 0.0, 4.0, 1.0, 5),
                    ("z", 0.0, 0.0, 1.0, 1),
                    ("rider", 10.0, 18.0, 2.0, 5),
                    ("_private", 7.0, 7.0, 0.0, 1),
                ],
            ),
            (2, 1, &[("x", 0.0, 4.0, 1.0, 5), ("z", 0.0, 0.0, 1.0, 1)]),
        ]);
        rel.rows.dims = strings([Some("x,z"), Some("x,z")]);
        rel.coords
            .iter_mut()
            .find(|c| &*c.name == "rider")
            .unwrap()
            .dims = strings([Some("x"), None]);
        rel
    }

    #[test]
    fn riders_keep_their_envelope_without_private_coordinates() {
        let rel = riders();
        assert!(column(&rel, &[Family::Num], "rider", 0).is_some());
        assert!(column(&rel, &[Family::Num], "rider", 1).is_none());
        assert!(column(&rel, &[Family::Time], "rider", 0).is_none());
        let outputs = vec![
            (Some(Arc::from("x,z")), vec![fed(0)]),
            (Some(Arc::from("x,z")), vec![fed(1)]),
        ];
        let (held, refused) = aux(
            &rel,
            &outputs,
            "x",
            &HashSet::new(),
            (false, Conflict::Raise),
            None,
        );
        assert!(refused.is_none());
        assert_eq!(held.len(), 2);
        assert_eq!(held[0].len(), 1);
        assert_eq!(&*held[0][0].name, "rider");
        assert_eq!(&*held[0][0].dims, "x");
        let def = &held[0][0].def;
        assert_eq!(def.min, Some(Bound::Num(10.0)));
        assert_eq!(def.max, Some(Bound::Num(18.0)));
        assert_eq!(def.step, Some(Bound::Num(2.0)));
        assert_eq!(def.len, Some(5));
        assert!(def.data_id().is_none());
        assert!(held[1].is_empty());
    }

    fn rider_def() -> Def {
        let rel = riders();
        let c = column(&rel, &[Family::Num], "rider", 0).unwrap();
        let mut def = rel.defs.get(c.def.value(0)).clone();
        def.key = Arc::from("fp:rider");
        def
    }

    fn with_riders(states: Vec<(usize, &str, Def)>) -> Relation {
        let mut rel = riders();
        rel.coords.retain(|c| &*c.name != "rider");
        for family in [Family::Num, Family::Time, Family::Dur] {
            let mut codes = vec![None; rel.len()];
            let mut dims = vec![None; rel.len()];
            let mut dtypes = vec![None; rel.len()];
            for (row, on, def) in states.iter().filter(|s| s.2.family == family) {
                codes[*row] = Some(Arc::make_mut(&mut rel.defs).code(def.clone()));
                dims[*row] = Some(Arc::from(*on));
                dtypes[*row] = def.dtype.clone();
            }
            if codes.iter().any(Option::is_some) {
                rel.coords.push(CoordCol::of_defs(
                    Arc::from("rider"),
                    family,
                    codes,
                    dims,
                    dtypes,
                    &rel.defs,
                ));
            }
        }
        rel
    }

    fn described(
        rel: &Relation,
        members: Vec<Fed>,
        dim: &str,
        trimmed: &[&str],
        mode: (bool, Conflict),
    ) -> Vec<Held> {
        let outputs = [(Some(Arc::from("x,z")), members)];
        let trimmed = trimmed.iter().map(|s| String::from(*s)).collect();
        let (mut held, refused) = aux(rel, &outputs, dim, &trimmed, mode, None);
        assert!(refused.is_none());
        held.pop().unwrap()
    }

    #[test]
    fn identity_survives_only_unchanged_rider_values() {
        let rel = with_riders(vec![(0, "x", rider_def())]);
        let mode = (false, Conflict::Raise);
        let whole = described(&rel, vec![fed(0)], "x", &[], mode);
        assert_eq!(whole[0].def.data_id(), Some("rider"));
        assert_eq!(whole[0].def.step, Some(Bound::Num(2.0)));
        for (modified, trimmed, window) in [
            (true, false, false),
            (false, true, false),
            (false, false, true),
        ] {
            let mut member = fed(0);
            member.modified = modified;
            member.window = window.then_some((Bound::Num(1.0), Bound::Num(3.0)));
            let held = described(
                &rel,
                vec![member],
                "x",
                if trimmed { &["x"] } else { &[] },
                mode,
            );
            let def = &held[0].def;
            assert!(def.data_id().is_none());
            assert_eq!(def.min, Some(Bound::Num(if window { 12.0 } else { 10.0 })));
            assert_eq!(def.max, Some(Bound::Num(if window { 16.0 } else { 18.0 })));
            assert_eq!(def.step, (!trimmed).then_some(Bound::Num(2.0)));
        }
        let mut unknown = rider_def();
        unknown.key = Arc::from("sum:unknown");
        (unknown.min, unknown.max, unknown.step, unknown.len) = (None, None, None, None);
        let rel = with_riders(vec![(0, "x", unknown)]);
        let held = described(&rel, vec![fed(0)], "x", &[], mode);
        assert_eq!(held.len(), 1);
        assert!(held[0].def.min.is_none() && held[0].def.max.is_none());
        assert!(held[0].def.step.is_none() && held[0].def.data_id().is_none());
    }

    #[test]
    fn blind_windows_only_erase_one_dimensional_riders() {
        for dims in ["x", "x,z"] {
            let mut def = rider_def();
            if dims == "x,z" {
                def.exact = false;
                def.step = None;
            }
            let rel = with_riders(vec![(0, dims, def)]);
            let mut member = fed(0);
            member.window = Some((Bound::Num(1.0), Bound::Num(3.0)));
            let held = described(&rel, vec![member], "x", &["x"], (false, Conflict::Raise));
            assert_eq!(held[0].def.min, (dims != "x").then_some(Bound::Num(10.0)));
            assert_eq!(held[0].def.max, (dims != "x").then_some(Bound::Num(18.0)));
            assert!(held[0].def.step.is_none());
        }
    }

    #[test]
    fn window_units_and_each_members_dimensions_control_trimming() {
        let mut multidimensional = rider_def();
        multidimensional.key = Arc::from("fp:multidimensional");
        multidimensional.exact = false;
        multidimensional.step = None;
        let mut rel = with_riders(vec![(0, "x", rider_def()), (1, "x,z", multidimensional)]);
        let x = rel.coords.iter_mut().find(|c| &*c.name == "x").unwrap();
        let mut def = rel.defs.get(x.def.value(0)).clone();
        def.key = Arc::from("sum:x-meters");
        def.units = Some(Arc::from("m"));
        let code = Arc::make_mut(&mut rel.defs).code(def);
        *x = CoordCol::of_defs(
            Arc::from("x"),
            Family::Num,
            vec![Some(code); 2],
            vec![Some(Arc::from("x")); 2],
            vec![Some(Arc::from("float64")); 2],
            &rel.defs,
        );
        for (units, low) in [(None, 12.0), (Some("m"), 12.0), (Some("s"), 10.0)] {
            let mut member = fed(0);
            member.units = units.map(Arc::from);
            member.window = Some((Bound::Num(1.0), Bound::Num(3.0)));
            let held = described(&rel, vec![member], "x", &[], (false, Conflict::Raise));
            assert_eq!(held[0].def.min, Some(Bound::Num(low)));
        }
        let held = described(&rel, vec![fed(1)], "x", &[], (false, Conflict::Raise));
        assert_eq!(&*held[0].dims, "x,z");
    }

    #[test]
    fn changed_exact_tick_riders_keep_only_reconstructible_steps() {
        for (num, den, hi, step, expected) in [(3, 2, 16, 1, None), (-2, 1, 18, -2, Some(-2))] {
            let mut def = rider_def();
            def.family = Family::Time;
            def.dtype = Some(Arc::from("datetime64[ns]"));
            def.min = Some(Bound::Ticks(10));
            def.max = Some(Bound::Ticks(hi));
            def.step = Some(Bound::Ticks(step));
            def.terms = Some((num, den, 0));
            let rel = with_riders(vec![(0, "x", def)]);
            let mut member = fed(0);
            member.modified = true;
            let held = described(&rel, vec![member], "x", &[], (false, Conflict::Raise));
            assert_eq!(held[0].def.step, expected.map(Bound::Ticks));
            assert!(held[0].def.data_id().is_none());
        }
    }

    #[test]
    fn joining_riders_requires_contiguous_labels_but_not_for_other_dimensions() {
        for (dim, concat, second_low, expected) in [
            ("x", false, 10.0, None),
            ("z", false, 10.0, Some(2.0)),
            ("z", true, 10.0, Some(2.0)),
            ("z", false, 12.0, None),
            ("x", true, 20.0, Some(2.0)),
            ("x", true, 22.0, None),
        ] {
            let mut first = rider_def();
            first.key = Arc::from("sum:first");
            let mut second = first.clone();
            second.key = Arc::from("sum:second");
            second.min = Some(Bound::Num(second_low));
            second.max = Some(Bound::Num(second_low + 8.0));
            let rel = with_riders(vec![(0, "x", first), (1, "x", second)]);
            let held = described(
                &rel,
                vec![fed(0), fed(1)],
                dim,
                &[],
                (concat, Conflict::Raise),
            );
            assert_eq!(
                held[0].def.step,
                expected.map(Bound::Num),
                "{dim}/{concat}/{second_low}"
            );
        }
    }

    #[test]
    fn incompatible_units_and_tick_families_have_no_shared_envelope() {
        for (units, families) in [(false, false), (true, false), (false, true)] {
            let mut first = rider_def();
            first.family = Family::Time;
            first.dtype = Some(Arc::from("datetime64[ns]"));
            first.min = Some(Bound::Ticks(10));
            first.max = Some(Bound::Ticks(18));
            first.step = Some(Bound::Ticks(2));
            first.units = Some(Arc::from("s"));
            let mut second = first.clone();
            second.key = Arc::from("fp:other");
            if units {
                second.units = Some(Arc::from("ms"));
            }
            if families {
                second.family = Family::Dur;
                second.dtype = Some(Arc::from("timedelta64[ns]"));
            }
            let rel = with_riders(vec![(0, "x", first), (1, "x", second)]);
            let held = described(
                &rel,
                vec![fed(0), fed(1)],
                "x",
                &[],
                (false, Conflict::Raise),
            );
            assert_eq!(
                held[0].def.min,
                (!(units || families)).then_some(Bound::Ticks(10))
            );
            assert_eq!(
                held[0].def.max,
                (!(units || families)).then_some(Bound::Ticks(18))
            );
            assert!(held[0].def.step.is_none());
            assert_eq!(held[0].def.units.as_deref(), (!units).then_some("s"));
        }
    }

    #[test]
    fn conflicts_apply_to_stacking_but_not_concatenation() {
        let mut second = rider_def();
        second.key = Arc::from("fp:other");
        second.min = Some(Bound::Num(20.0));
        second.max = Some(Bound::Num(28.0));
        let rel = with_riders(vec![(0, "x", rider_def()), (1, "x", second)]);
        for (concat, conflict, high) in [
            (false, Conflict::Raise, Some(28.0)),
            (false, Conflict::KeepFirst, Some(18.0)),
            (false, Conflict::Drop, None),
            (true, Conflict::Drop, Some(28.0)),
        ] {
            let held = described(&rel, vec![fed(0), fed(1)], "z", &[], (concat, conflict));
            if let Some(high) = high {
                assert_eq!(held[0].def.max, Some(Bound::Num(high)));
            } else {
                assert!(held.is_empty());
            }
        }
    }

    #[test]
    fn boundless_values_keep_identity_but_partial_envelopes_do_not() {
        // Restating a carried summary may withhold either endpoint while keeping its key.
        for (lo, hi, kept) in [(None, None, true), (None, Some(18.0), false)] {
            let mut def = rider_def();
            def.min = lo.map(Bound::Num);
            def.max = hi.map(Bound::Num);
            def.step = None;
            def.exact = false;
            let rel = with_riders(vec![(0, "x", def)]);
            let mut member = fed(0);
            member.modified = true;
            let held = described(&rel, vec![member], "x", &[], (false, Conflict::Raise));
            assert_eq!(held[0].def.min, lo.map(Bound::Num));
            assert_eq!(held[0].def.max, hi.map(Bound::Num));
            assert_eq!(held[0].def.data_id(), kept.then_some("rider"));
        }
    }

    #[test]
    fn partial_tick_envelopes_keep_their_family_and_reject_mixed_families() {
        let mut first = rider_def();
        first.family = Family::Time;
        first.dtype = Some(Arc::from("datetime64[ns]"));
        first.min = Some(Bound::Ticks(10));
        first.max = None;
        first.step = None;
        first.exact = false;
        let mut second = first.clone();
        second.key = Arc::from("fp:duration");
        second.family = Family::Dur;
        second.dtype = Some(Arc::from("timedelta64[ns]"));
        second.min = None;
        second.max = Some(Bound::Ticks(18));
        let rel = with_riders(vec![(0, "x", first), (1, "x", second)]);
        let one = described(&rel, vec![fed(0)], "x", &[], (false, Conflict::Raise));
        assert_eq!(one[0].family, Family::Time);
        assert_eq!(one[0].def.min, Some(Bound::Ticks(10)));
        assert_eq!(one[0].def.max, None);
        let both = described(
            &rel,
            vec![fed(0), fed(1)],
            "x",
            &[],
            (false, Conflict::Raise),
        );
        assert!(both[0].def.min.is_none() && both[0].def.max.is_none());
    }
}
