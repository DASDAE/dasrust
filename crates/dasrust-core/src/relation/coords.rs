//! Coordinate envelope columns: one per coordinate name and value family,
//! null where a row lacks that coordinate in that family.

use std::cmp::Ordering;
use std::sync::Arc;

use arrow_array::{Array, BooleanArray, Float64Array, Int64Array, StringArray, UInt32Array};

use super::defs::{Bound, Def, Defs, Terms};
use super::{ints, strings, take};

/// What a coordinate's values are, as the index tells them apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Family {
    /// Numbers, held as float64 as the index stores them.
    Num,
    /// Absolute times, in nanoseconds.
    Time,
    /// Durations, in nanoseconds.
    Dur,
    Str,
}

impl Family {
    /// The index's `value_kind`.
    pub fn kind(self) -> &'static str {
        match self {
            Family::Num => "num",
            Family::Time | Family::Dur => "time",
            Family::Str => "str",
        }
    }

    /// The family of an index `value_kind` and `is_relative`.
    pub fn of(kind: &str, relative: Option<bool>) -> Option<Family> {
        Some(match kind {
            "num" => Family::Num,
            "time" if relative == Some(true) => Family::Dur,
            "time" => Family::Time,
            "str" => Family::Str,
            _ => return None,
        })
    }
}

/// A family's envelope values.
#[derive(Clone, Debug)]
pub enum Bounds {
    Num(Float64Array),
    Ticks(Int64Array),
    Str(StringArray),
}

impl Bounds {
    fn take(&self, i: &UInt32Array) -> Bounds {
        match self {
            Bounds::Num(a) => Bounds::Num(take(a, i)),
            Bounds::Ticks(a) => Bounds::Ticks(take(a, i)),
            Bounds::Str(a) => Bounds::Str(take(a, i)),
        }
    }

    pub fn is_null(&self, i: usize) -> bool {
        match self {
            Bounds::Num(a) => a.is_null(i),
            Bounds::Ticks(a) => a.is_null(i),
            Bounds::Str(a) => a.is_null(i),
        }
    }

    /// Whether row `i` states nothing: null, or a NaN or NaT a frame reads
    /// as null.
    pub fn is_blank(&self, i: usize) -> bool {
        match self {
            Bounds::Num(a) => a.is_null(i) || a.value(i).is_nan(),
            Bounds::Ticks(a) => a.is_null(i) || a.value(i) == crate::values::NAT,
            Bounds::Str(a) => a.is_null(i),
        }
    }

    /// Row `i`'s value against a bound of its family; none where null,
    /// NaN or of another family.
    pub fn cmp_at(&self, i: usize, b: &Bound) -> Option<Ordering> {
        if self.is_null(i) {
            return None;
        }
        match (self, b) {
            (Bounds::Num(a), Bound::Num(x)) => a.value(i).partial_cmp(x),
            (Bounds::Ticks(a), Bound::Ticks(x)) => Some(a.value(i).cmp(x)),
            (Bounds::Str(a), Bound::Str(x)) => Some(a.value(i).cmp(&**x)),
            _ => None,
        }
    }

    /// Row `i`'s value, None where null.
    pub fn get(&self, i: usize) -> Option<Bound> {
        if self.is_null(i) {
            return None;
        }
        Some(match self {
            Bounds::Num(a) => Bound::Num(a.value(i)),
            Bounds::Ticks(a) => Bound::Ticks(a.value(i)),
            Bounds::Str(a) => Bound::Str(a.value(i).into()),
        })
    }

    /// Row `i`'s text, None where null or of another family.
    pub fn text(&self, i: usize) -> Option<&str> {
        match self {
            Bounds::Str(a) if a.is_valid(i) => Some(a.value(i)),
            _ => None,
        }
    }

    /// A family's column of values, null where a value is of another.
    pub fn of(family: Family, values: impl IntoIterator<Item = Option<Bound>>) -> Bounds {
        let values = values.into_iter();
        match family {
            Family::Num => Bounds::Num(Float64Array::from_iter(values.map(|b| match b {
                Some(Bound::Num(x)) => Some(x),
                _ => None,
            }))),
            Family::Time | Family::Dur => {
                Bounds::Ticks(Int64Array::from_iter(values.map(|b| match b {
                    Some(Bound::Ticks(x)) => Some(x),
                    _ => None,
                })))
            }
            Family::Str => Bounds::Str(StringArray::from_iter(values.map(|b| match b {
                Some(Bound::Str(x)) => Some(x),
                _ => None,
            }))),
        }
    }

    /// The values, null where `mask` is set.
    pub fn nulled(&self, mask: &[bool]) -> Bounds {
        let keep = |a: &dyn Array, i: usize| !mask[i] && a.is_valid(i);
        match self {
            Bounds::Num(a) => Bounds::Num(
                (0..a.len())
                    .map(|i| keep(a, i).then(|| a.value(i)))
                    .collect(),
            ),
            Bounds::Ticks(a) => Bounds::Ticks(
                (0..a.len())
                    .map(|i| keep(a, i).then(|| a.value(i)))
                    .collect(),
            ),
            Bounds::Str(a) => Bounds::Str(
                (0..a.len())
                    .map(|i| keep(a, i).then(|| a.value(i)))
                    .collect(),
            ),
        }
    }
}

/// The least and greatest label of a coordinate, and the step of a range.
#[derive(Clone, Debug)]
pub struct Envelope {
    pub lo: Option<Bound>,
    pub hi: Option<Bound>,
    pub step: Option<Bound>,
}

impl Envelope {
    pub fn of(def: &Def) -> Envelope {
        Envelope {
            lo: def.min.clone(),
            hi: def.max.clone(),
            step: def.step.clone().filter(|_| def.exact),
        }
    }
}

/// One coordinate name in one family.
#[derive(Clone, Debug)]
pub struct CoordCol {
    pub name: Arc<str>,
    pub family: Family,
    /// The definition each row holds; null where the row lacks it.
    pub def: UInt32Array,
    /// The dims it lies on, comma joined.
    pub dims: StringArray,
    /// The dtype the source states it in.
    pub dtype: StringArray,
    pub units: StringArray,
    pub len: Int64Array,
    /// The row holds every label its definition has between `lo` and `hi`.
    pub complete: BooleanArray,
    pub lo: Bounds,
    pub hi: Bounds,
    /// One grid's step; null for anything else.
    pub step: Bounds,
    /// An exact tick grid's terms: step numerator, denominator and phase.
    pub num: Int64Array,
    pub den: Int64Array,
    pub phase: Int64Array,
}

impl CoordCol {
    pub fn take(&self, i: &UInt32Array) -> CoordCol {
        CoordCol {
            name: self.name.clone(),
            family: self.family,
            def: take(&self.def, i),
            dims: take(&self.dims, i),
            dtype: take(&self.dtype, i),
            units: take(&self.units, i),
            len: take(&self.len, i),
            complete: take(&self.complete, i),
            lo: self.lo.take(i),
            hi: self.hi.take(i),
            step: self.step.take(i),
            num: take(&self.num, i),
            den: take(&self.den, i),
            phase: take(&self.phase, i),
        }
    }

    /// Whether it lies on `dim` in row `i`, alone or with others.
    pub fn lies_on(&self, i: usize, dim: &str) -> bool {
        super::listed(&self.dims, i, dim)
    }

    /// Whether row `i` holds this coordinate in this family.
    pub fn held(&self, i: usize) -> bool {
        self.def.is_valid(i)
    }

    /// Whether rows `i` and `j` state the same of it.
    pub fn alike(&self, i: usize, j: usize) -> bool {
        let text = |a: &StringArray| super::text_at(a, i) == super::text_at(a, j);
        let ends = [&self.lo, &self.hi, &self.step];
        self.def.value(i) == self.def.value(j)
            && text(&self.dtype)
            && text(&self.units)
            && ends.iter().all(|b| b.get(i) == b.get(j))
    }

    /// Row `i`'s exact grid (`_{name}_grid`): its definition's, or the
    /// samples a selection kept of it.
    pub fn grid(&self, i: usize) -> Option<Terms> {
        let term = |a: &Int64Array| a.is_valid(i).then(|| a.value(i));
        let (num, den) = (term(&self.num)?, term(&self.den)?);
        Terms::stated(num, den, term(&self.phase)?, term(&self.len)?)
    }

    /// One of its columns of bounds, given others in some rows.
    fn with<'a>(
        &self,
        bounds: &Bounds,
        rows: impl Iterator<Item = (&'a usize, Option<&'a Bound>)>,
    ) -> Bounds {
        let mut out: Vec<Option<Bound>> = (0..self.def.len()).map(|i| bounds.get(i)).collect();
        for (i, bound) in rows {
            out[*i] = bound.cloned();
        }
        Bounds::of(self.family, out)
    }

    /// Give rows other ends.
    pub fn restate_ends(&mut self, rows: &[(usize, (Bound, Bound))]) {
        let lo = self.with(&self.lo, rows.iter().map(|(i, e)| (i, Some(&e.0))));
        let hi = self.with(&self.hi, rows.iter().map(|(i, e)| (i, Some(&e.1))));
        (self.lo, self.hi) = (lo, hi);
    }

    /// Give rows other envelopes, of the labels left of those their
    /// definitions describe.
    pub fn restate(&mut self, rows: &[(usize, Envelope)]) {
        if rows.is_empty() {
            return;
        }
        let lo = self.with(&self.lo, rows.iter().map(|(i, e)| (i, e.lo.as_ref())));
        let hi = self.with(&self.hi, rows.iter().map(|(i, e)| (i, e.hi.as_ref())));
        let step = self.with(&self.step, rows.iter().map(|(i, e)| (i, e.step.as_ref())));
        (self.lo, self.hi, self.step) = (lo, hi, step);
    }

    /// Whether only its labels say what row `i` holds: text, or several of
    /// no step.
    pub fn only_labels(&self, i: usize) -> bool {
        let (lo, hi) = (self.lo.get(i), self.hi.get(i));
        lo.is_some() && (self.family == Family::Str || (self.step.is_blank(i) && lo != hi))
    }

    /// Give rows other definitions, whose labels theirs still describe.
    pub fn recode(&mut self, rows: &[(usize, u32)]) {
        if rows.is_empty() {
            return;
        }
        let mut codes: Vec<Option<u32>> = self.def.iter().collect();
        for &(i, code) in rows {
            codes[i] = Some(code);
        }
        self.def = UInt32Array::from(codes);
    }

    /// Give rows other definitions, with the ends, step and grid those
    /// state of their labels.
    pub fn redefine(&mut self, rows: &[(usize, u32)], defs: &Defs) {
        if rows.is_empty() {
            return;
        }
        self.recode(rows);
        let n = self.def.len();
        let mut told = vec![None; n];
        for &(i, code) in rows {
            told[i] = Some(code);
        }
        let (name, blank) = (self.name.clone(), vec![None; n]);
        let new = CoordCol::of_defs(name, self.family, told.clone(), blank.clone(), blank, defs);
        let ints = |new: &Int64Array, old: &Int64Array| -> Int64Array {
            let of = |i: usize| if told[i].is_some() { new } else { old };
            let value = |i: usize| of(i).is_valid(i).then(|| of(i).value(i));
            (0..n).map(value).collect()
        };
        let bounds = |new: &Bounds, old: &Bounds| {
            let value = |i: usize| if told[i].is_some() { new } else { old }.get(i);
            Bounds::of(self.family, (0..n).map(value))
        };
        let of = |i: usize| {
            if told[i].is_some() {
                &new.complete
            } else {
                &self.complete
            }
        };
        let complete = |i: usize| of(i).is_valid(i).then(|| of(i).value(i));
        *self = CoordCol {
            len: ints(&new.len, &self.len),
            complete: (0..n).map(complete).collect(),
            lo: bounds(&new.lo, &self.lo),
            hi: bounds(&new.hi, &self.hi),
            step: bounds(&new.step, &self.step),
            num: ints(&new.num, &self.num),
            den: ints(&new.den, &self.den),
            phase: ints(&new.phase, &self.phase),
            ..self.clone()
        };
    }

    /// Mark rows which may miss a label between their ends.
    pub fn incomplete(&mut self, rows: &[usize]) {
        let mut complete: Vec<Option<bool>> = self.complete.iter().collect();
        rows.iter().for_each(|&i| complete[i] = Some(false));
        self.complete = BooleanArray::from(complete);
    }

    /// Give rows the exact grids of the samples they keep.
    pub fn restate_grids(&mut self, grids: &[(usize, Terms)]) {
        let column = |a: &Int64Array, pick: fn(&Terms) -> i64| {
            let mut out: Vec<Option<i64>> = a.iter().collect();
            for (i, g) in grids {
                out[*i] = Some(pick(g));
            }
            ints(out)
        };
        self.num = column(&self.num, |g| g.num);
        self.den = column(&self.den, |g| g.den);
        self.phase = column(&self.phase, |g| g.phase);
        self.len = column(&self.len, |g| g.count);
    }
}

impl CoordCol {
    /// A column whose rows hold these definitions, each row's envelope
    /// its definition's.
    pub fn of_defs(
        name: Arc<str>,
        family: Family,
        def: Vec<Option<u32>>,
        dims: Vec<Option<Arc<str>>>,
        dtype: Vec<Option<Arc<str>>>,
        defs: &Defs,
    ) -> CoordCol {
        let held: Vec<Option<&Def>> = def.iter().map(|c| c.map(|c| defs.get(c))).collect();
        let bound = |pick: &dyn Fn(&Def) -> Option<Bound>| {
            Bounds::of(family, held.iter().map(|d| d.and_then(pick)))
        };
        let term = |i: usize| {
            ints(
                held.iter()
                    .map(|d| d.and_then(|d| d.terms.map(|t| [t.0, t.1, t.2][i]))),
            )
        };
        CoordCol {
            name,
            family,
            def: UInt32Array::from(def),
            dims: strings(dims),
            dtype: strings(dtype),
            units: strings(held.iter().map(|d| d.and_then(|d| d.units.clone()))),
            len: ints(held.iter().map(|d| d.and_then(|d| d.len))),
            complete: held.iter().map(|d| d.map(|_| true)).collect(),
            lo: bound(&|d| d.min.clone()),
            hi: bound(&|d| d.max.clone()),
            // the relation states the step of a range only
            step: bound(&|d| if d.exact { d.step.clone() } else { None }),
            num: term(0),
            den: term(1),
            phase: term(2),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn families_by_kind_and_relative() {
        assert_eq!(Family::of("num", None), Some(Family::Num));
        assert_eq!(Family::of("time", Some(true)), Some(Family::Dur));
        assert_eq!(Family::of("time", None), Some(Family::Time));
        assert_eq!(Family::of("str", None), Some(Family::Str));
        assert_eq!(Family::of("bool", None), None);
    }

    #[test]
    fn kinds_and_blanks_as_the_index_reads_them() {
        let kinds: Vec<_> = [Family::Num, Family::Time, Family::Dur, Family::Str]
            .map(Family::kind)
            .into();
        assert_eq!(kinds, ["num", "time", "time", "str"]);
        let nums = Bounds::Num(Float64Array::from(vec![Some(1.0), Some(f64::NAN), None]));
        assert_eq!(
            (0..3).map(|i| nums.is_blank(i)).collect::<Vec<_>>(),
            [false, true, true]
        );
        let ticks = Bounds::Ticks(Int64Array::from(vec![
            Some(1),
            Some(crate::values::NAT),
            None,
        ]));
        assert_eq!(
            (0..3).map(|i| ticks.is_blank(i)).collect::<Vec<_>>(),
            [false, true, true]
        );
    }

    #[test]
    fn rows_compare_with_bounds_of_their_own_family() {
        let nums = Bounds::Num(Float64Array::from(vec![Some(1.0), None]));
        assert_eq!(nums.cmp_at(0, &Bound::Num(2.0)), Some(Ordering::Less));
        assert_eq!(nums.cmp_at(1, &Bound::Num(2.0)), None);
        assert_eq!(nums.cmp_at(0, &Bound::Ticks(2)), None);
        let texts = Bounds::Str(StringArray::from(vec![Some("a"), Some("b")]));
        assert_eq!(
            texts.cmp_at(1, &Bound::Str(Arc::from("a"))),
            Some(Ordering::Greater)
        );
        let kept = texts.nulled(&[true, false]);
        assert!(kept.is_null(0));
        assert_eq!(kept.get(1), Some(Bound::Str(Arc::from("b"))));
    }
}
