//! The defs table: one row per distinct coordinate definition a relation's
//! rows reference, as the index's `coord_defs` and `coord_runs` hold them.
//! A trim overrides a row's envelope and keeps its definition, so the
//! untrimmed envelope is the definition's.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::Arc;

use super::coords::Family;
use crate::coords::exact_grid::ExactGrid;
use crate::coords::float_grid::FloatGrid;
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
    pub runs: Vec<RunRow>,
}

/// A float grid's terms as the index states them (`grid_origin`,
/// `grid_step`, `grid_count`, `grid_first`, `grid_stride`): the first label
/// and step of the grid the labels are spaced on and its length, and where
/// the labels start in it and how far apart they are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloatTerms {
    pub origin: f64,
    pub step: f64,
    pub count: i64,
    pub first: i64,
    pub stride: i64,
}

impl FloatTerms {
    /// The terms of a float grid of float32 or float64 labels whose terms
    /// compute as the dtype's own scalars would (`_float_grid_terms`):
    /// numpy scalars of the dtype or Python numbers beside one, each held
    /// exactly by it, and a length it counts exactly to; None otherwise.
    pub fn of(grid: &FloatGrid, dtype: &DType) -> Option<FloatTerms> {
        let ty = match dtype {
            DType::Float(ty @ (FloatTy::F32 | FloatTy::F64)) => *ty,
            _ => return None,
        };
        let own = |x: &Num| match x {
            Num::PyInt(_) | Num::PyFloat(_) => Some(false),
            Num::Float(_, t) if *t == ty => Some(true),
            _ => None,
        };
        let (a, b) = (own(&grid.origin)?, own(&grid.step)?);
        // Python numbers alone compute as float64, or as int64 if both are ints
        let python_float =
            matches!(grid.origin, Num::PyFloat(_)) || matches!(grid.step, Num::PyFloat(_));
        if !(a || b || (ty == FloatTy::F64 && python_float)) {
            return None;
        }
        let held = |x: f64| ty == FloatTy::F64 || f64::from(x as f32) == x;
        let (origin, step) = (grid.origin.as_f64(), grid.step.as_f64());
        let count = grid.parent.unwrap_or(grid.count);
        let mant = if ty == FloatTy::F32 { 24 } else { 53 };
        let counted = 0 < count && count <= 1i64 << mant;
        (counted && held(origin) && held(step)).then_some(FloatTerms {
            origin,
            step,
            count,
            first: grid.k0,
            stride: grid.stride,
        })
    }

    /// The grid of `count` labels of `dtype` these terms state (`float_grid`).
    pub fn grid(&self, count: i64, dtype: &DType) -> Option<FloatGrid> {
        let DType::Float(ty) = dtype else {
            return None;
        };
        let num = |x: f64| Num::Float(x, *ty);
        let parent = Some(self.count);
        FloatGrid::new(
            num(self.origin),
            num(self.step),
            count,
            self.first,
            parent,
            self.stride,
        )
        .ok()
    }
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

    /// The float grid the definition records for its labels.
    pub fn float_grid(&self) -> Option<FloatGrid> {
        let dtype = DType::named(self.dtype.as_deref()?)?;
        self.float?.grid(self.len?, &dtype)
    }

    /// The coordinate's data id, where the key names its values.
    pub fn data_id(&self) -> Option<&str> {
        self.key.strip_prefix("fp:")
    }
}

/// The definitions, with their codes by key.
#[derive(Clone, Debug, Default)]
pub struct Defs {
    pub items: Vec<Def>,
    codes: HashMap<Arc<str>, u32>,
}

impl Defs {
    /// The code of a definition, adding it where new.
    pub fn code(&mut self, def: Def) -> u32 {
        if let Some(&code) = self.codes.get(&def.key) {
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

    /// Whether any definition holds several runs.
    pub fn holds_runs(&self) -> bool {
        self.items.iter().any(|d| d.run_count.unwrap_or(0) > 1)
    }
}

mod of_coords {
    use super::*;
    use crate::coords::numeric::NumericCoord;
    use crate::coords::string::StringCoord;
    use crate::coords::summary::summary;
    use crate::error::Result;
    use crate::values::num::convert_ticks;
    use crate::values::{DType, Num, TimeTy};

    /// A number as a family's stored bound: nanoseconds for times, a
    /// float otherwise, none for NaN, which SQLite stores as NULL.
    fn stored(value: Num, family: Family) -> Option<Bound> {
        match (family, value) {
            (Family::Time | Family::Dur, Num::Time(t, ty)) => {
                convert_ticks(t, ty, TimeTy::ns(ty.delta)).map(Bound::Ticks)
            }
            (Family::Num, v) => {
                let x = v.as_f64();
                (!x.is_nan()).then_some(Bound::Num(x))
            }
            _ => None,
        }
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
            let bound = |v: Num| if numeric { stored(v, family) } else { None };
            let runs = s
                .runs
                .unwrap_or_default()
                .into_iter()
                .map(|(count, lo, hi, step)| RunRow {
                    count: count as i64,
                    min: bound(lo),
                    max: bound(hi),
                    step: step.and_then(|x| match family {
                        Family::Num => bound(x),
                        _ => stored(x, Family::Dur),
                    }),
                })
                .collect();
            let step = s.step.and_then(|x| match family {
                Family::Num => bound(x),
                _ => stored(x, Family::Dur),
            });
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
                float: s.float,
                run_count: Some(s.run_count as i64),
                runs,
            })
        }

        /// The definition a text coordinate states.
        pub fn of_text(coord: &StringCoord, dtype: &str) -> Def {
            Def {
                key: Arc::from(format!("fp:{}", coord.data_id())),
                family: Family::Str,
                dtype: Some(Arc::from(dtype)),
                len: Some(coord.shape().first().copied().unwrap_or(1) as i64),
                units: None,
                exact: false,
                min: coord.min().map(|i| Bound::Str(Arc::from(coord.text(i)))),
                max: coord.max().map(|i| Bound::Str(Arc::from(coord.text(i)))),
                step: None,
                terms: None,
                float: None,
                run_count: None,
                runs: vec![],
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_descending_first_phase_past_an_i64() {
        // -(5e18 + 1) * 2 passes an i64; its remainder by 1000 does not
        let terms = Terms::stated(-5_000_000_000_000_000_001, 1_000, 0, 3).expect("stated");
        assert_eq!(terms.first_phase(), 998);
        let ascending = Terms::stated(7, 3, 2, 5).expect("stated");
        assert_eq!(ascending.first_phase(), 2);
    }
}
