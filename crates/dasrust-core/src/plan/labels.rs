//! The labels of rows stating no step along a plan's dimension
//! (`chunk_plan.with_labels`, `_labelled`, `_inferred_steps`). The index
//! holds only such a coordinate's ends, so a plan cutting windows reads
//! each row's labels from its source; a row holds the ones inside its
//! envelope, its envelope narrows to them, and one holding none goes.

use std::collections::HashMap;

use super::along::{self, Item, Read, Units};
use crate::coords::build::labelled;
use crate::coords::lattice::Label;
use crate::coords::summary::summary;
use crate::error::Result;
use crate::relation::Relation;
use crate::relation::defs::Bound;
use crate::values::{Column, DType, FloatTy, Num};

/// The rows stating no step along `name`, on one of their dimensions,
/// whose envelopes state their ends, and those a run of no step is left
/// in: the rows a plan reads the labels of.
pub fn stepless_rows(rel: &Relation, name: &str) -> Vec<usize> {
    let mut out = vec![];
    for col in rel.coords_named(name) {
        for i in (0..rel.len()).filter(|&i| col.held(i) && !col.lo.is_null(i)) {
            let def = rel.defs.get(col.def.value(i));
            let stepless = match def.runs.is_empty() {
                true => col.step.is_blank(i),
                false => along::segments(col, def, i).any(|(run, _)| run.step.is_none()),
            };
            if stepless && rel.has_dim(i, name) {
                out.push(i);
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// One row's labels inside its envelope: ascending in the frame's numbers,
/// and as stored, in the order they load, which may be the same.
#[derive(Clone, Debug)]
pub struct Held<T> {
    pub sorted: Vec<T>,
    pub stored: Vec<(T, Num)>,
    pub ascending: bool,
    pub dtype: DType,
}

impl<T: Label> Held<T> {
    /// The labels from `lo` to `hi`, in the order they load.
    fn within(&self, lo: T, hi: T) -> impl Iterator<Item = Num> {
        let mut near = &self.stored[..];
        if self.ascending {
            // their two ends are found, with no look at the labels outside
            near = &near[near.partition_point(|x| x.0 < lo)..];
            near = &near[..near.partition_point(|x| x.0 <= hi)];
        }
        let inside = near.iter().filter(move |(v, _)| lo <= *v && *v <= hi);
        inside.map(|(_, x)| *x)
    }
}

/// A label in the frame's numbers: ticks for times (and counted integers),
/// a float else.
fn frame_number<T: Label>(x: Num) -> Option<T> {
    if x.is_null() {
        return None;
    }
    Some(match T::TICKS {
        true => T::from_i64(x.ns_ticks()?),
        false => T::from_f64(x.as_f64()),
    })
}

/// Items, and beside each its labels, where read.
pub type Labelled<T> = (Vec<Item>, Vec<Option<Held<T>>>);

/// The items, each stating no step holding the labels read for its row
/// inside its envelope (`with_labels`): the envelope narrowed to them, an
/// item holding none left out. Each item's labels, where read, beside it.
/// They are chosen in the row's own units, then respelled as the plan
/// spells them, so none is lost to the rounding.
pub fn narrowed<T: Label>(
    items: &[Item],
    read: &Read,
    labels: &HashMap<usize, Column>,
    units: &mut dyn Units,
) -> Result<Labelled<T>> {
    let mut out = (vec![], vec![]);
    for item in items {
        let found = labels.get(&item.pos).filter(|_| item.env.step.is_nan());
        let Some(column) = found else {
            out.0.push(*item);
            out.1.push(None);
            continue;
        };
        let (lo, hi) = along::ends::<T>(&item.own);
        let mut stored: Vec<(T, Num)> = column
            .nums()
            .filter_map(|x| Some((frame_number::<T>(x)?, x)))
            .filter(|(v, _)| lo <= *v && *v <= hi)
            .collect();
        let order = |a: &T, b: &T| a.partial_cmp(b).expect("labels compare");
        let mut sorted: Vec<T> = stored.iter().map(|x| x.0).collect();
        sorted.sort_by(order);
        let (Some(&first), Some(&last)) = (sorted.first(), sorted.last()) else {
            continue;
        };
        let (mut ends, mut dtype) = ((first, last), column.dtype());
        if let (Some((from, _)), Some(to)) = (&read.from[item.pos], &read.units[item.pos]) {
            // the envelope converts its ends in float64, the labels in the
            // width they are stored in
            let converted = units.convert(&[first.f(), last.f()], from, to)?;
            ends = (T::from_f64(converted[0]), T::from_f64(converted[1]));
            let values: Vec<f64> = stored.iter().map(|x| x.1.as_f64()).collect();
            let narrow = |x: f64| match dtype {
                DType::Float(FloatTy::F32) => f64::from(x as f32),
                _ => x,
            };
            let values = units.convert(&values, from, to)?.into_iter().map(narrow);
            stored = values.map(|x| (T::from_f64(x), Num::f64(x))).collect();
            sorted = stored.iter().map(|x| x.0).collect();
            sorted.sort_by(order);
            dtype = DType::Float(FloatTy::F64);
        }
        let mut item = *item;
        if let Some(ticks) = item.env.ticks.as_mut().filter(|_| T::TICKS) {
            (ticks.0, ticks.1) = (ends.0.as_i128() as i64, ends.1.as_i128() as i64);
        }
        (item.env.lo, item.env.hi) = (ends.0.f(), ends.1.f());
        out.0.push(item);
        let ascending = stored.is_sorted_by(|a, b| a.0 <= b.0);
        out.1.push(Some(Held {
            sorted,
            stored,
            ascending,
            dtype,
        }));
    }
    Ok(out)
}

/// A member's first and last label in its window `[start, end)`, from its
/// row's `first` (`_labelled`); None where it holds none.
pub fn placed<T: Label>(held: &Held<T>, first: T, start: T, end: T) -> Option<(T, T)> {
    let from = if first > start { first } else { start };
    let a = held.sorted.partition_point(|x| *x < from);
    let b = held.sorted.partition_point(|x| *x < end);
    (a < b).then(|| (held.sorted[a], held.sorted[b - 1]))
}

/// The step an output's members' labels infer, as the index states the
/// step of the patch that loads (`_inferred_steps`): each member's labels
/// from `lo` to `hi`, in the order they load, joined.
pub fn inferred_step<T: Label>(members: &[(&Held<T>, T, T)], time: bool) -> Option<Bound> {
    // joined as numpy joins them, in the dtype their dtypes promote to
    let dtype = DType::promote_all(members.iter().map(|(held, ..)| &held.dtype))?;
    let mut values = vec![];
    for (held, lo, hi) in members {
        values.extend(held.within(*lo, *hi));
    }
    let column = Column::from_nums(&dtype, values)?;
    let coord = labelled(&column, None, usize::MAX).ok()?;
    let step = summary(coord.numeric()?, 0).ok()?.step?;
    if step.is_null() {
        return None;
    }
    Some(match time {
        true => Bound::Ticks(step.ns_ticks()?),
        false => Bound::Num(step.as_f64()),
    })
}
