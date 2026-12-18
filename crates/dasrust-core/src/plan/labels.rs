//! The labels of rows stating no step along a plan's dimension
//! (`chunk_plan.with_labels`, `_labelled`, `_inferred_steps`). The index
//! holds only such a coordinate's ends, so a plan cutting windows reads
//! each row's labels from its source; a row holds the ones inside its
//! envelope, its envelope narrows to them, and one holding none goes.

use std::collections::HashMap;

use arrow_array::Array;

use super::along::Item;
use crate::coords::build::labelled;
use crate::coords::lattice::Label;
use crate::coords::summary::summary;
use crate::relation::Relation;
use crate::relation::defs::{Bound, RunRow};
use crate::values::{Column, DType, Num};

/// The rows stating no step along `name`, on one of their dimensions,
/// whose envelopes state their ends: those a plan reads the labels of. A
/// row of several runs a plan cuts into its runs, each with its own step
/// (`runs`, read from sources where the index does not hold them).
pub fn stepless_rows(
    rel: &Relation,
    name: &str,
    cut: bool,
    runs: &HashMap<usize, Vec<RunRow>>,
) -> Vec<usize> {
    let mut out = vec![];
    for col in rel.coords_named(name) {
        for i in (0..rel.len()).filter(|&i| col.held(i)) {
            let structural =
                rel.rows.dims.is_valid(i) && rel.rows.dims.value(i).split(',').any(|d| d == name);
            let stepless = match col.step.get(i) {
                None => true,
                Some(Bound::Num(x)) => x.is_nan(),
                Some(_) => false,
            };
            let def = rel.defs.get(col.def.value(i));
            let several = def.run_count.unwrap_or(1) > 1
                || def.runs.len() > 1
                || runs.get(&i).is_some_and(|r| r.len() > 1);
            let read = structural && stepless && !(cut && several);
            if read && col.lo.get(i).is_some() {
                out.push(i);
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// One row's labels inside its envelope: ascending in the frame's numbers,
/// and as stored, in the order they load.
#[derive(Clone, Debug)]
pub struct Held<T> {
    pub sorted: Vec<T>,
    pub stored: Vec<(T, Num)>,
    pub dtype: DType,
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

/// Labels read for a row, and, where they were converted to the plan's
/// units, the envelope their ends convert to: chosen in the row's own
/// units, so none is lost to the conversion's rounding.
pub struct Read {
    pub labels: Column,
    pub converted: Option<(f64, f64)>,
}

/// The items with each row stating no step holding the labels read for it
/// (`with_labels`): its envelope narrowed to the ones inside it, a row
/// holding none left out. Each item's labels, where read, beside it.
pub fn narrowed<T: Label>(
    items: &[Item],
    labels: &HashMap<usize, Read>,
) -> (Vec<Item>, Vec<Option<Held<T>>>) {
    let mut out = (vec![], vec![]);
    for item in items {
        let stepless = item.env.step.is_nan() && item.env.ticks.is_none_or(|t| t.2.is_none());
        let found = labels.get(&item.pos).filter(|_| stepless && !item.segment);
        let Some(read) = found else {
            out.0.push(*item);
            out.1.push(None);
            continue;
        };
        let column = &read.labels;
        let (lo, hi) = super::along::ends::<T>(&item.env);
        let stored: Vec<(T, Num)> = column
            .nums()
            .filter_map(|x| Some((frame_number::<T>(x)?, x)))
            .filter(|(v, _)| read.converted.is_some() || (lo <= *v && *v <= hi))
            .collect();
        if stored.is_empty() {
            continue;
        }
        let mut sorted: Vec<T> = stored.iter().map(|x| x.0).collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).expect("labels compare"));
        let mut item = *item;
        let (first, last) = match read.converted {
            Some((a, b)) => (T::from_f64(a), T::from_f64(b)),
            None => (sorted[0], sorted[sorted.len() - 1]),
        };
        match &mut item.env.ticks {
            Some(ticks) if T::TICKS => {
                ticks.0 = first.as_i128() as i64;
                ticks.1 = last.as_i128() as i64;
            }
            _ => {}
        }
        item.env.lo = first.f();
        item.env.hi = last.f();
        out.0.push(item);
        out.1.push(Some(Held {
            sorted,
            stored,
            dtype: column.dtype(),
        }));
    }
    out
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
        let inside = held.stored.iter().filter(|(v, _)| lo <= v && v <= hi);
        values.extend(inside.map(|(_, x)| *x));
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
