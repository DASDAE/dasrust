//! Envelope ends as owned values a selection rewrites, and the ends every
//! presented column held before one.

use std::collections::HashMap;

use arrow_array::{Float64Array, Int64Array, StringArray};

use super::State;
use crate::relation::Bounds;
use crate::relation::defs::Bound;

/// A column's ends after this step, as owned values.
pub enum Ends {
    Num(Vec<Option<f64>>),
    Ticks(Vec<Option<i64>>),
    Str(Vec<Option<String>>),
}

impl Ends {
    pub fn of(b: &Bounds) -> Ends {
        match b {
            Bounds::Num(a) => Ends::Num(a.iter().collect()),
            Bounds::Ticks(a) => Ends::Ticks(a.iter().collect()),
            Bounds::Str(a) => Ends::Str(a.iter().map(|x| x.map(str::to_string)).collect()),
        }
    }

    pub fn set(&mut self, i: usize, b: &Bound) {
        match (self, b) {
            (Ends::Num(v), Bound::Num(x)) => v[i] = Some(*x),
            (Ends::Ticks(v), Bound::Ticks(x)) => v[i] = Some(*x),
            (Ends::Str(v), Bound::Str(x)) => v[i] = Some(x.to_string()),
            _ => {}
        }
    }

    pub fn clear(&mut self, i: usize) {
        match self {
            Ends::Num(v) => v[i] = None,
            Ends::Ticks(v) => v[i] = None,
            Ends::Str(v) => v[i] = None,
        }
    }

    pub fn finish(self) -> Bounds {
        match self {
            Ends::Num(v) => Bounds::Num(Float64Array::from(v)),
            Ends::Ticks(v) => Bounds::Ticks(Int64Array::from(v)),
            Ends::Str(v) => Bounds::Str(StringArray::from(v)),
        }
    }
}

/// Row `i`'s value of a bound column, None where null.
pub fn get(b: &Bounds, i: usize) -> Option<Bound> {
    if b.is_null(i) {
        return None;
    }
    Some(match b {
        Bounds::Num(a) => Bound::Num(a.value(i)),
        Bounds::Ticks(a) => Bound::Ticks(a.value(i)),
        Bounds::Str(a) => Bound::Str(a.value(i).into()),
    })
}

/// Every presented column's ends, keyed by the row's position before any
/// selection.
pub struct Snapshot {
    /// (column, source position) -> (lo, hi)
    ends: HashMap<(usize, usize), (Option<Bound>, Option<Bound>)>,
}

impl Snapshot {
    pub fn of(state: &State) -> Snapshot {
        let mut ends = HashMap::new();
        for (c, col) in state.rel.coords.iter().enumerate() {
            if !state.shows(col) {
                continue;
            }
            for i in 0..state.len() {
                if col.held(i) {
                    ends.insert((c, state.at[i]), (get(&col.lo, i), get(&col.hi, i)));
                }
            }
        }
        Snapshot { ends }
    }

    /// A column's ends for a row, by its position before any selection;
    /// None where the row was not there.
    pub fn get(&self, column: usize, at: usize) -> Option<&(Option<Bound>, Option<Bound>)> {
        self.ends.get(&(column, at))
    }
}
