//! The coordinates a plan's outputs hold off their dimensions, described
//! from their members (`planned._aux_coord_info`): each envelope the
//! members' joined, cut to the samples each member's window keeps, an
//! identity only where the values provably survive assembly.

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::{Array, Float64Array, Int64Array};

use super::derived::Stated;
use super::output::Conflict;
use crate::catalog::pred::{CoordRange, Span};
use crate::catalog::replay::{Sel, Selection, replay};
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

/// The distinct values a set of cells states, nulls left out.
fn distinct<T: PartialEq + Clone>(values: impl Iterator<Item = Option<T>>) -> Vec<T> {
    let mut out: Vec<T> = vec![];
    for v in values.flatten() {
        if !out.contains(&v) {
            out.push(v);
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

/// How a window on the plan's dimension cuts a member's rider.
#[derive(Clone, Copy)]
enum Cut<'a> {
    /// The rider is not cut, or not placed on the window.
    No,
    /// Its samples are cut to the window on this dimension.
    On(&'a str),
    /// The parent's selections trimmed the dimension first, so a window
    /// that moves the member states its riders unknown.
    Blind(&'a str),
}

/// What row `i` states of a coordinate, cut to the samples a window on
/// the plan's dimension keeps where the coordinate rides it: the row
/// replayed through a selection of the window (`_trim_to_member_windows`).
/// `lost` is whether the row holds it unknown.
fn cell(rel: &Relation, families: &[Family], name: &str, fed: &Fed, cut: Cut, lost: bool) -> Cell {
    let i = fed.row;
    let Some(c) = column(rel, families, name, i) else {
        return Cell::default();
    };
    let def = rel.defs.get(c.def.value(i));
    let mut out = Cell {
        lo: bound(&c.lo, i),
        hi: bound(&c.hi, i),
        step: bound(&c.step, i).filter(|s| !matches!(s, Bound::Num(x) if *x == 0.0)),
        // only a value identity is a key the members can share; a summary
        // states none (the frame's `_{name}_def_key`)
        key: def.data_id().map(|_| def.key.clone()),
        units: c.units.is_valid(i).then(|| Arc::from(c.units.value(i))),
        grid: def.grid(),
        windowed: false,
        family: Some(c.family),
        unknown: lost,
    };
    let alone = |dim: &str| c.dims.is_valid(i) && c.dims.value(i) == dim;
    if let (Cut::Blind(dim), Some(window)) = (cut, &fed.window) {
        let moved = rel.coords_named(dim).find(|d| d.held(i)).is_some_and(|d| {
            (d.lo.get(i).as_ref(), d.hi.get(i).as_ref()) != (Some(&window.0), Some(&window.1))
        });
        if moved && alone(dim) {
            return unknown(out);
        }
    }
    let (Cut::On(dim), Some((lo, hi))) = (cut, &fed.window) else {
        return out;
    };
    let alone = alone(dim);
    if out.lo.is_none() {
        return out;
    }
    let Some(family) = rel.coords_named(dim).find(|d| d.held(i)).map(|d| d.family) else {
        return out;
    };
    let selection = Selection {
        coords: vec![(
            Arc::from(dim),
            Sel::Range(CoordRange {
                family,
                native: Span {
                    lo: Some(lo.clone()),
                    hi: Some(hi.clone()),
                },
                by_unit: None,
                times: None,
            }),
        )],
        samples: false,
        relative: false,
        bare: vec![true],
    };
    let mut one = rel.take(&[i]);
    if fed.ranged {
        whole(&mut one, dim);
    }
    // a window holding no sample of the row leaves its envelopes as they are
    // a window holding no sample of the row loses its riders on that
    // dimension alone, else leaves its envelopes as they are
    let Some(trimmed) = replay(one.clone(), &one, &[selection], &Default::default())
        .ok()
        .filter(|t| !t.is_empty())
    else {
        return if alone { unknown(out) } else { out };
    };
    if let Some(t) = trimmed
        .coords_named(name)
        .find(|x| x.held(0) && x.family == c.family)
    {
        let (lo, hi) = (bound(&t.lo, 0), bound(&t.hi, 0));
        out.windowed = (lo != out.lo || hi != out.hi) && lo.is_some();
        out.unknown = trimmed.unknown(name)[0];
        if out.unknown {
            (out.step, out.key) = (None, None);
        }
        out.lo = lo;
        out.hi = hi;
    }
    out
}

/// A cell stating its rider unknown: no range, step or identity.
fn unknown(cell: Cell) -> Cell {
    Cell {
        lo: None,
        hi: None,
        step: None,
        key: None,
        unknown: true,
        ..cell
    }
}

/// A lone row's envelope along `dim` widened to its source's range, its
/// definition's, which the window's samples count from.
fn whole(one: &mut Relation, dim: &str) {
    for col in one
        .coords
        .iter_mut()
        .filter(|c| &*c.name == dim && c.held(0))
    {
        let def = one.defs.get(col.def.value(0));
        match (&mut col.lo, &mut col.hi, &def.min, &def.max) {
            (Bounds::Num(lo), Bounds::Num(hi), Some(Bound::Num(a)), Some(Bound::Num(b))) => {
                *lo = Float64Array::from(vec![*a]);
                *hi = Float64Array::from(vec![*b]);
            }
            (
                Bounds::Ticks(lo),
                Bounds::Ticks(hi),
                Some(Bound::Ticks(a)),
                Some(Bound::Ticks(b)),
            ) => {
                *lo = Int64Array::from(vec![*a]);
                *hi = Int64Array::from(vec![*b]);
            }
            _ => {}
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
        for (j, (out_dims, fed)) in outputs.iter().enumerate() {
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
            let cells: Vec<Cell> = fed
                .iter()
                .map(|f| {
                    // the window places a rider's samples only where the
                    // source states the dimension in the window's units
                    let same = f.units.is_none() || {
                        let own = rel
                            .coords_named(dim)
                            .find(|d| d.held(f.row))
                            .and_then(|d| rel.defs.get(d.def.value(f.row)).units.clone());
                        own.is_none() || own.as_deref() == f.units.as_deref()
                    };
                    // windows cut a member's rider unless the parent's
                    // selections already cut its row along the dimension
                    let on = dims_at(f.row).is_some_and(|d| d.split(',').any(|x| x == dim));
                    let cut = match (on && same, trimmed.contains(dim)) {
                        (false, _) => Cut::No,
                        (true, false) => Cut::On(dim),
                        (true, true) => Cut::Blind(dim),
                    };
                    cell(rel, &families, &name, f, cut, lost[f.row])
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
            let mut keep = keys.len() == 1 && !stale && !windowed && !unknown;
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
                    dtype: None,
                    units: unit,
                    lo,
                    hi,
                    step,
                    key,
                    grid,
                    float: None,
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
