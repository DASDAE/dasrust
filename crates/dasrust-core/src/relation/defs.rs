//! The defs table: one row per distinct coordinate definition a relation's
//! rows reference, as the index's `coord_defs` and `coord_runs` hold them.
//! A trim overrides a row's envelope and keeps its definition, so the
//! untrimmed envelope is the definition's.

use std::cmp::Ordering;
use std::sync::Arc;

use rustc_hash::FxHashMap;

use super::coords::Family;
use crate::coords::exact_grid::ExactGrid;
use crate::coords::float_grid::{FloatGrid, FloatTerms};
use crate::values::{DType, FloatTy, Num, TimeTy};

/// An envelope end or step, in its family's storage.
#[derive(Clone, Debug, PartialEq)]
pub enum Bound {
    Num(f64),
    Ticks(i64),
    Str(Arc<str>),
}

impl Bound {
    /// The bound as a number of a coordinate's family: ticks as
    /// nanoseconds, a number cast to the stored numeric dtype given.
    pub fn number(&self, family: Family, dtype: Option<&DType>, step: bool) -> Option<Num> {
        Some(match (self, family) {
            (Bound::Ticks(t), Family::Time | Family::Dur) => {
                Num::Time(*t, TimeTy::ns(step || family == Family::Dur))
            }
            (Bound::Num(x), Family::Num) => match dtype {
                Some(DType::Int(ty)) => Num::Int(*x as i128, *ty),
                Some(DType::Float(FloatTy::F32)) => {
                    Num::Float(FloatTy::F32.round(*x), FloatTy::F32)
                }
                _ => Num::f64(*x),
            },
            _ => return None,
        })
    }
}

impl PartialOrd for Bound {
    /// Bounds of one family by value; none for two families, or a NaN.
    fn partial_cmp(&self, other: &Bound) -> Option<Ordering> {
        match (self, other) {
            (Bound::Num(x), Bound::Num(y)) => x.partial_cmp(y),
            (Bound::Ticks(x), Bound::Ticks(y)) => Some(x.cmp(y)),
            (Bound::Str(x), Bound::Str(y)) => Some(x.cmp(y)),
            _ => None,
        }
    }
}

impl Bound {
    /// The greater bound; this one where they do not compare.
    pub fn max(self, other: Bound) -> Bound {
        if self < other { other } else { self }
    }

    /// Its ticks, or the whole number it is, where a double holds each one.
    pub fn whole(&self) -> Option<i64> {
        let exact = |x: f64| x.fract() == 0.0 && x.abs() < 2.0f64.powi(53);
        match self {
            Bound::Ticks(x) => Some(*x),
            Bound::Num(x) if exact(*x) => Some(*x as i64),
            _ => None,
        }
    }

    /// The lesser bound; this one where they do not compare.
    pub fn min(self, other: Bound) -> Bound {
        if self > other { other } else { self }
    }
}

/// One run of a definition of several.
#[derive(Clone, Debug, PartialEq)]
pub struct RunRow {
    pub count: i64,
    pub min: Option<Bound>,
    pub max: Option<Bound>,
    pub step: Option<Bound>,
    /// The exact grid its labels count on, where its coordinate was read:
    /// the index states only a rounded step.
    pub grid: Option<Terms>,
}

impl RunRow {
    /// Whether its step, if it states one, is its labels' true spacing, not
    /// a rounded one (`_exact`).
    pub fn exact(&self) -> bool {
        let whole = |b: &Option<Bound>| b.as_ref().and_then(Bound::whole);
        match (whole(&self.min), whole(&self.max), whole(&self.step)) {
            (Some(min), Some(max), Some(step)) => {
                let span = i128::from(max) - i128::from(min);
                i128::from(self.count - 1) * i128::from(step).abs() == span
            }
            _ => true,
        }
    }

    /// Whether it says where each of its labels is, to the tick (`_places`).
    pub fn places(&self) -> bool {
        matches!(self.step, Some(Bound::Ticks(_))) && self.exact()
    }

    /// Whether its ends leave room for a label from `lo` to `hi`.
    pub fn reaches(&self, lo: &Bound, hi: &Bound) -> bool {
        self.max.as_ref() >= Some(lo) && self.min.as_ref() <= Some(hi)
    }

    /// Its first and last labels from `lo` to `hi` (`_inside`), None where
    /// it holds none. A bound stands in for a label it does not place.
    pub fn inside(&self, lo: &Bound, hi: &Bound) -> Option<(Bound, Bound)> {
        let (min, max) = (self.min.clone()?, self.max.clone()?);
        let (lo, hi) = (min.clone().max(lo.clone()), max.min(hi.clone()));
        if let (Bound::Ticks(first), Some(Bound::Ticks(step))) = (min, &self.step)
            && let (Bound::Ticks(lo), Bound::Ticks(hi)) = (&lo, &hi)
            && lo <= hi
            && *step != 0
            && self.exact()
        {
            let (first, step) = (i128::from(first), i128::from(*step).abs());
            let at = |x: &i64| i128::from(*x) - first;
            let lo = first + (at(lo) + step - 1).div_euclid(step) * step;
            let hi = first + at(hi).div_euclid(step) * step;
            return (lo <= hi).then_some((Bound::Ticks(lo as i64), Bound::Ticks(hi as i64)));
        }
        (lo <= hi).then_some((lo, hi))
    }
}

/// One coordinate definition.
#[derive(Clone, Debug, PartialEq)]
pub struct Def {
    /// `fp:<data_id>` for value identity, `sum:<hash>` for a summary.
    pub key: Arc<str>,
    pub family: Family,
    pub dtype: Option<Arc<str>>,
    pub len: Option<i64>,
    pub units: Option<Arc<str>>,
    pub exact: bool,
    pub min: Option<Bound>,
    pub max: Option<Bound>,
    pub step: Option<Bound>,
    /// Step numerator, denominator and origin offset of an exact tick grid.
    pub terms: Option<(i64, i64, i64)>,
    /// A float grid's own terms, which rebuild its labels bit for bit.
    pub float: Option<FloatTerms>,
    pub run_count: Option<i64>,
    /// Ordering of labels without a grid step: -1, 0, or 1.
    pub direction: Option<i64>,
    /// The runs, of a member of a joined output those of the output it
    /// reaches, `run_count` counting all of them.
    pub runs: Vec<RunRow>,
}

/// An exact grid's terms as the index states them, its origin left to
/// the envelope: label `k` is `origin + (phase + k * num) // den`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Terms {
    pub num: i64,
    pub den: i64,
    /// The index's `origin_offset`.
    pub phase: i64,
    pub count: i64,
}

impl Terms {
    /// The terms, where an envelope's ends and step cannot state them.
    pub fn stated(num: i64, den: i64, phase: i64, count: i64) -> Option<Terms> {
        (den != 1 || phase != 0 || num < 0).then_some(Terms {
            num,
            den,
            phase,
            count,
        })
    }

    /// The phase of the grid's first label, which descending is its last
    /// position's; in i128, where the product can pass an i64 though the
    /// labels do not.
    pub fn first_phase(&self) -> i64 {
        let last = i128::from(self.num.min(0)) * i128::from(self.count - 1);
        (last + i128::from(self.phase)).rem_euclid(i128::from(self.den)) as i64
    }

    /// The terms of a grid, its count given.
    pub fn of(grid: &ExactGrid, count: i64) -> Terms {
        let narrow = |x: i128| x as i64;
        Terms {
            num: narrow(grid.num),
            den: narrow(grid.den),
            phase: narrow(grid.phase),
            count,
        }
    }
}

impl Def {
    /// The exact grid the definition states where its envelope cannot.
    pub fn grid(&self) -> Option<Terms> {
        let (num, den, phase) = self.terms?;
        Terms::stated(num, den, phase, self.len?)
    }

    /// Whether it states one run of several labels and no step for them,
    /// so nothing can size an array along it without reading the labels.
    pub fn one_run_of_no_step(&self) -> bool {
        let stepped = self.step.is_some() || self.terms.is_some() || self.float.is_some();
        !stepped && self.min != self.max && self.run_count == Some(1)
    }

    /// The float grid the definition records for its labels.
    pub fn float_grid(&self) -> Option<FloatGrid> {
        let dtype = DType::named(self.dtype.as_deref()?)?;
        self.float?.grid(self.len?, &dtype)
    }

    /// The coordinate's data id, where the key names its values.
    pub fn data_id(&self) -> Option<&str> {
        let id = self.key.strip_prefix("fp:")?;
        Some(id.split_once(CUT).map_or(id, |(own, _)| own))
    }

    /// The definition where a selection left other labels of it, which `left`
    /// identifies: a load still goes by the labels of its source.
    pub fn cut_to(&self, left: &str) -> Def {
        let own = self.key.split_once(CUT).map_or(&*self.key, |(own, _)| own);
        Def {
            key: Arc::from(format!("{own}{CUT}{left}")),
            ..self.clone()
        }
    }

    /// What identifies the labels there are: the key, or what `cut_to` said.
    pub fn identity(&self) -> Arc<str> {
        let left = self.key.split_once(CUT).map(|(_, left)| Arc::from(left));
        left.unwrap_or_else(|| self.key.clone())
    }
}

/// What stands in a key between a source's labels and those left of them.
const CUT: &str = " cut to ";

/// The definitions, with the code of the last of each key. A key that names
/// no labels says nothing of the runs: definitions of one may tell others.
#[derive(Clone, Debug, Default)]
pub struct Defs {
    pub items: Vec<Def>,
    codes: FxHashMap<Arc<str>, u32>,
}

impl Defs {
    /// The code of a definition, adding it where the last of its key is of
    /// other labels: where the key does not name them, any that differs.
    pub fn code(&mut self, def: Def) -> u32 {
        if let Some(&code) = self.codes.get(&def.key)
            && (def.data_id().is_some() || *self.get(code) == def)
        {
            return code;
        }
        let code = self.items.len() as u32;
        self.codes.insert(def.key.clone(), code);
        self.items.push(def);
        code
    }

    pub fn get(&self, code: u32) -> &Def {
        &self.items[code as usize]
    }

    /// The code of a definition of its own, whatever others its key names.
    pub fn own(&mut self, def: Def) -> u32 {
        self.items.push(def);
        self.items.len() as u32 - 1
    }

    /// Whether any definition holds several runs.
    pub fn holds_runs(&self) -> bool {
        self.items.iter().any(|d| d.run_count.unwrap_or(0) > 1)
    }
}

mod of_coords {
    use super::*;
    use crate::coords::float_grid::{FloatTerms, Linspace};
    use crate::coords::numeric::NumericCoord;
    use crate::coords::string::StringCoord;
    use crate::coords::summary::summary;
    use crate::error::Result;
    use crate::values::num::convert_ticks;
    use crate::values::{DType, Num, TimeTy};

    /// A number as its stored bound: nanoseconds for a time, a float
    /// otherwise, none for NaN, which SQLite stores as NULL.
    fn stored(value: Num) -> Option<Bound> {
        match value {
            Num::Time(t, ty) => convert_ticks(t, ty, TimeTy::ns(ty.delta)).map(Bound::Ticks),
            v => {
                let x = v.as_f64();
                (!x.is_nan()).then_some(Bound::Num(real(x)))
            }
        }
    }

    /// A float as the index states it: -0.0 as 0.0, as SQLite before 3.55.0
    /// stores an integral REAL, and dascore on every SQLite
    /// (`_plain_float`).
    fn real(x: f64) -> f64 {
        x + 0.0
    }

    /// A float grid's terms as the index stores them, in REAL columns.
    fn stored_terms(terms: FloatTerms) -> FloatTerms {
        let grid = Linspace {
            origin: real(terms.grid.origin),
            step: real(terms.grid.step),
            ..terms.grid
        };
        FloatTerms { grid, ..terms }
    }

    impl Def {
        /// The definition a numeric coordinate states, as dascore's
        /// index records it; runs kept up to `limit`.
        pub fn of_numeric(coord: &NumericCoord, limit: usize) -> Result<Def> {
            let s = summary(coord, limit)?;
            // dascore's summary holds times in nanoseconds (`to_datetime64`)
            if let Some(past) = [s.min, s.max]
                .into_iter()
                .find(|x| x.is_time() && x.ns_ticks().is_none())
            {
                return Err(crate::coords::exact_grid::past_ns(past));
            }
            let dtype = coord.dtype.name();
            let family = match coord.num_dtype() {
                DType::Time(t) if t.delta => Family::Dur,
                DType::Time(_) => Family::Time,
                _ => Family::Num,
            };
            let numeric = !matches!(coord.num_dtype(), DType::Bool);
            let bound = |v: Num| if numeric { stored(v) } else { None };
            let runs = s
                .runs
                .unwrap_or_default()
                .into_iter()
                .map(|(count, lo, hi, step)| RunRow {
                    count: count as i64,
                    min: bound(lo),
                    max: bound(hi),
                    step: step.and_then(bound),
                    grid: None,
                })
                .collect();
            let step = s.step.and_then(bound);
            // the index stores terms as SQLite integers, which refuse more
            let int = |x: i128| {
                i64::try_from(x).map_err(|_| {
                    crate::error::Error::overflow(
                        "Python int too large to convert to SQLite INTEGER",
                    )
                })
            };
            let terms = s
                .terms
                .map(|(n, d, p)| -> Result<_> { Ok((int(n)?, int(d)?, int(p)?)) });
            Ok(Def {
                key: Arc::from(format!("fp:{}", s.data_id)),
                family,
                dtype: Some(Arc::from(dtype)),
                len: Some(s.len as i64),
                units: coord.units.clone(),
                exact: s.step.is_some(),
                min: bound(s.min),
                max: bound(s.max),
                step,
                terms: terms.transpose()?,
                float: s.float.map(stored_terms),
                run_count: Some(s.run_count as i64),
                direction: s.direction,
                runs,
            })
        }

        /// The definition a text coordinate states, "None" for the ends of
        /// no labels, as dascore's index does.
        pub fn of_text(coord: &StringCoord) -> Def {
            let end = |at: Option<usize>| {
                let text = at.map_or("None".into(), |i| coord.text(i));
                Some(Bound::Str(Arc::from(text)))
            };
            Def {
                key: Arc::from(format!("fp:{}", coord.data_id())),
                family: Family::Str,
                dtype: Some(Arc::from(coord.store().descr())),
                len: Some(coord.shape().first().copied().unwrap_or(1) as i64),
                units: None,
                exact: false,
                min: end(coord.min()),
                max: end(coord.max()),
                step: None,
                terms: None,
                float: None,
                run_count: None,
                direction: None,
                runs: vec![],
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relation::codec::tests::numeric;

    #[test]
    fn definitions_are_shared_only_where_their_labels_are() {
        let rel = numeric(&[(1, 0, &[("x", 0.0, 4.0, 1.0, 5)])]);
        let def = rel.defs.get(0).clone();
        let holed = |count| {
            let run = |count, first: f64| RunRow {
                count,
                min: Some(Bound::Num(first)),
                max: Some(Bound::Num(first + count as f64 - 1.0)),
                step: Some(Bound::Num(1.0)),
                grid: None,
            };
            Def {
                run_count: Some(2),
                runs: vec![run(count, 0.0), run(4 - count, count as f64 + 1.0)],
                ..def.clone()
            }
        };
        let mut defs = Defs::default();
        let codes = [holed(1), holed(1), holed(2), def.clone(), def.clone()].map(|d| defs.code(d));
        assert_eq!(codes, [0, 0, 1, 2, 2]);
        assert_eq!(defs.items, [holed(1), holed(2), def.clone()]);
        // a key of labels: the first tells them, however it does
        let named = |def| Def {
            key: "fp:labels".into(),
            ..def
        };
        assert_eq!([named(holed(1)), named(def)].map(|d| defs.code(d)), [3, 3]);
    }

    #[test]
    fn bounds_of_two_families_do_not_compare() {
        let (num, ticks) = (Bound::Num(1.0), Bound::Ticks(5));
        assert_eq!(num.partial_cmp(&ticks), None);
        // the greater or lesser is this one where they do not compare
        assert_eq!(num.clone().max(ticks.clone()), num);
        assert_eq!(ticks.clone().min(num.clone()), ticks);
        assert_eq!(Bound::Num(2.0).max(Bound::Num(3.0)), Bound::Num(3.0));
        assert!(
            Bound::Str(Arc::from("a"))
                .number(Family::Str, None, false)
                .is_none()
        );
        assert!(ticks.number(Family::Num, None, false).is_none());
    }

    #[test]
    fn a_run_places_its_labels_only_by_a_step_of_whole_ticks() {
        let run = |count, (min, max), step| RunRow {
            count,
            min: Some(Bound::Ticks(min)),
            max: Some(Bound::Ticks(max)),
            step,
            grid: None,
        };
        let ends = |a, b| Some((Bound::Ticks(a), Bound::Ticks(b)));
        for step in [10, -10] {
            let even = run(4, (0, 30), Some(Bound::Ticks(step)));
            assert!(even.exact() && even.places());
            assert_eq!(
                even.inside(&Bound::Ticks(1), &Bound::Ticks(29)),
                ends(10, 20)
            );
            assert_eq!(
                even.inside(&Bound::Ticks(-5), &Bound::Ticks(99)),
                ends(0, 30)
            );
            assert_eq!(even.inside(&Bound::Ticks(11), &Bound::Ticks(19)), None);
        }
        // a third of ten ticks, rounded: a bound stands in for a label
        let rounded = run(4, (0, 10), Some(Bound::Ticks(3)));
        assert!(!rounded.exact() && !rounded.places());
        assert_eq!(
            rounded.inside(&Bound::Ticks(1), &Bound::Ticks(9)),
            ends(1, 9)
        );
        let stepless = run(4, (0, 10), None);
        assert!(stepless.exact() && !stepless.places());
        assert_eq!(stepless.inside(&Bound::Ticks(11), &Bound::Ticks(12)), None);
        let floats = RunRow {
            count: 3,
            min: Some(Bound::Num(0.0)),
            max: Some(Bound::Num(1.0)),
            step: Some(Bound::Num(0.4)),
            grid: None,
        };
        assert!(floats.exact() && !floats.places());
    }

    #[test]
    fn a_cut_definition_names_its_source_and_what_is_left() {
        let run = numeric(&[(1, 0, &[("x", 0.0, 9.0, 1.0, 10)])]);
        let whole = Def {
            key: Arc::from("fp:abc"),
            ..run.defs.get(0).clone()
        };
        assert_eq!(
            (whole.data_id(), &*whole.identity()),
            (Some("abc"), "fp:abc")
        );
        let cut = whole.cut_to("fp:def");
        assert_eq!((cut.data_id(), &*cut.identity()), (Some("abc"), "fp:def"));
        // cut again, it is still one of the source's
        assert_eq!(cut.cut_to("cut:ghi").key, whole.cut_to("cut:ghi").key);
    }

    #[test]
    fn numbers_take_the_stored_dtype() {
        let int = DType::Int(crate::values::IntTy::I32);
        let got = Bound::Num(3.0).number(Family::Num, Some(&int), false);
        assert!(matches!(got, Some(Num::Int(3, t)) if t == crate::values::IntTy::I32));
        let f32 = DType::Float(FloatTy::F32);
        let got = Bound::Num(0.1).number(Family::Num, Some(&f32), false);
        assert!(matches!(got, Some(Num::Float(x, FloatTy::F32)) if x == f64::from(0.1f32)));
        let got = Bound::Ticks(5).number(Family::Dur, None, false);
        assert!(matches!(got, Some(Num::Time(5, t)) if t.delta));
        // an instant's step is a duration
        let got = Bound::Ticks(5).number(Family::Time, None, true);
        assert!(matches!(got, Some(Num::Time(5, t)) if t.delta));
    }

    #[test]
    fn equal_bounds_keep_this_one() {
        // which of two equal zeros is kept shows in its sign
        let (zero, negative) = (Bound::Num(0.0), Bound::Num(-0.0));
        assert!(
            matches!(zero.clone().max(negative.clone()), Bound::Num(x) if x.is_sign_positive())
        );
        assert!(matches!(zero.min(negative), Bound::Num(x) if x.is_sign_positive()));
    }

    #[test]
    fn only_one_run_of_several_labels_without_a_step_has_none() {
        let labels = Def {
            key: Arc::from("sum:a"),
            family: Family::Num,
            dtype: Some(Arc::from("float64")),
            len: Some(3),
            units: None,
            exact: false,
            min: Some(Bound::Num(0.0)),
            max: Some(Bound::Num(5.0)),
            step: None,
            terms: None,
            float: None,
            run_count: Some(1),
            direction: Some(1),
            runs: vec![],
        };
        assert!(labels.one_run_of_no_step());
        let but = |change: fn(&mut Def)| {
            let mut def = labels.clone();
            change(&mut def);
            def.one_run_of_no_step()
        };
        assert!(!but(|d| d.step = Some(Bound::Num(2.5))));
        assert!(!but(|d| d.terms = Some((1, 3, 0))));
        // one label needs no step, and each of several runs has its own
        assert!(!but(|d| d.max = d.min.clone()));
        assert!(!but(|d| d.run_count = Some(2)));
        assert!(!but(|d| d.run_count = None));
    }

    #[test]
    fn terms_stated_only_where_an_envelope_cannot_state_them() {
        let stated = |num, den, phase| Terms::stated(num, den, phase, 3).is_some();
        assert!(!stated(1, 1, 0));
        assert!(!stated(0, 1, 0));
        assert!(stated(1, 2, 0));
        assert!(stated(1, 1, 1));
        assert!(stated(-1, 1, 0));
    }

    #[test]
    fn a_definition_states_its_grids_and_id() {
        let def = Def {
            key: Arc::from("fp:abc"),
            family: Family::Num,
            dtype: Some(Arc::from("float64")),
            len: Some(4),
            units: None,
            exact: true,
            min: None,
            max: None,
            step: None,
            terms: Some((1, 3, 2)),
            float: None,
            run_count: None,
            direction: None,
            runs: vec![],
        };
        assert_eq!(def.data_id(), Some("abc"));
        let grid = def.grid().expect("stated terms");
        assert_eq!((grid.num, grid.den, grid.phase, grid.count), (1, 3, 2, 4));
        assert!(def.float_grid().is_none());
        let floats = Def {
            float: Some(FloatTerms {
                grid: crate::coords::float_grid::Linspace {
                    origin: 0.5,
                    step: 0.25,
                    count: 4,
                },
                first: 0,
                stride: 1,
            }),
            ..def.clone()
        };
        let grid = floats.float_grid().expect("float terms");
        assert_eq!(
            (grid.count, grid.origin.as_f64(), grid.step.as_f64()),
            (4, 0.5, 0.25)
        );
        let summary = Def {
            key: Arc::from("sum:abc"),
            terms: Some((1, 1, 0)),
            ..def
        };
        assert_eq!((summary.data_id(), summary.grid()), (None, None));
    }

    #[test]
    fn a_descending_first_phase_past_an_i64() {
        // -(5e18 + 1) * 2 passes an i64; its remainder by 1000 does not
        let terms = Terms::stated(-5_000_000_000_000_000_001, 1_000, 0, 3).expect("stated");
        assert_eq!(terms.first_phase(), 998);
        let ascending = Terms::stated(7, 3, 2, 5).expect("stated");
        assert_eq!(ascending.first_phase(), 2);
    }
}
