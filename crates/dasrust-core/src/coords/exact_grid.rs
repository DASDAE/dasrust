//! Exact grids: evenly sampled labels counted in whole ticks (nanoseconds
//! for time, the integers themselves otherwise), with a step that may be
//! any fraction of a tick. Label `k` is `origin + floor((phase + k*num) / den)`,
//! the floor of its ideal position, so a 1024 Hz grid never drifts.

use crate::err;
use crate::error::{Error, Result};
use crate::values::exact::{divmod, floor_div, gcd};
use crate::values::tolerance::NS_PER_S;
use crate::values::{Column, DType, Frac, IntTy, Num, TimeTy};

/// One exact grid, normalized as `Grid.__post_init__` normalizes it:
/// `0 <= phase < den`, and origin, step and phase share no common factor
/// with the denominator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExactGrid {
    pub origin: i128,
    pub num: i128,
    pub den: i128,
    pub phase: i128,
    pub count: i64,
}

/// `_check_grid`'s refusal of a grid whose labels, or the arithmetic
/// reaching them, do not fit `dtype`; its terms as Python prints them.
pub fn past_range(
    count: impl std::fmt::Display,
    num: impl std::fmt::Display,
    den: i128,
    origin: i128,
    dtype: &str,
) -> Error {
    err!(
        Coord,
        "A grid of {} samples with step {}/{} ticks from {} exceeds the {} range.",
        count.to_string(),
        num.to_string(),
        den,
        origin,
        dtype
    )
}

impl ExactGrid {
    /// The grid these terms describe, normalized; `k0` folds into the
    /// origin and phase.
    pub fn new(
        origin: i128,
        num: i128,
        den: i128,
        count: i64,
        k0: i128,
        phase: i128,
    ) -> Result<ExactGrid> {
        if count < 0 {
            return Err(err!(Coord, "A run cannot hold {} samples.", count));
        }
        let (whole, phase) = divmod(phase + k0 * num, den);
        // Reduced by the common divisor of all three terms, never of the
        // step alone, which would move the origin by a fraction of a tick.
        let common = gcd(gcd(num, den), phase).max(1);
        Ok(ExactGrid {
            origin: origin + whole,
            num: num / common,
            den: den / common,
            phase: phase / common,
            count,
        })
    }

    /// The step as a fraction of a tick.
    pub fn step_ticks(&self) -> Frac {
        Frac::new(self.num, self.den)
    }

    /// The ideal position of the first sample, in ticks.
    pub fn ideal_origin(&self) -> Frac {
        Frac::new(self.origin * self.den + self.phase, self.den)
    }

    /// The first and last label, in ticks; None past an i128.
    pub fn end_ticks(&self) -> Option<(i128, i128)> {
        let last = ((self.count - 1).max(0) as i128)
            .checked_mul(self.num)?
            .checked_add(self.phase)?;
        Some((
            self.origin.checked_add(floor_div(self.phase, self.den))?,
            self.origin.checked_add(floor_div(last, self.den))?,
        ))
    }

    /// The label of sample `k`, in ticks; `k` may lie outside the run.
    pub fn tick(&self, k: i128) -> i128 {
        let (whole, part) = divmod(self.num, self.den);
        self.origin + k * whole + floor_div(self.phase + k * part, self.den)
    }

    /// The labels at these indices, as `dtype`.
    pub fn labels(&self, indices: &[i64], dtype: &DType) -> Result<Column> {
        let ticks = indices.iter().map(|k| self.tick(*k as i128));
        ticks_as(ticks, dtype)
    }

    /// The run of the samples `first, first + stride, ...` (count of them).
    pub fn sliced(&self, first: i128, stride: i128, count: i64) -> Result<ExactGrid> {
        let (whole, phase) = divmod(self.phase + first * self.num, self.den);
        // a step past an i128 is held at its limit, as a window's stride
        // is: it only steps a slice of one sample
        ExactGrid::new(
            self.origin + whole,
            self.num.saturating_mul(stride),
            self.den,
            count,
            0,
            phase,
        )
    }

    /// The same grid at another length.
    pub fn resized(&self, count: i64) -> Result<ExactGrid> {
        self.sliced(0, 1, count)
    }

    /// The sample each label tick maps to. Forward: the first index whose
    /// label is at or past the tick in the run's direction; otherwise the
    /// last index whose label is at or before it.
    pub fn index_of(&self, tick: i128, forward: bool) -> i128 {
        let (num, den) = (self.num, self.den);
        let rel = (tick - self.origin) * den - self.phase;
        if forward == (num > 0) {
            // label >= tick  <=>  ideal >= tick
            if num > 0 {
                -floor_div(-rel, num)
            } else {
                floor_div(rel, num)
            }
        } else if num > 0 {
            // label <= tick  <=>  ideal < tick + 1
            -floor_div(-(rel + den), num) - 1
        } else {
            floor_div(rel + den, num) + 1
        }
    }

    /// The whole-tick spacing between labels: a Python int, or nanoseconds
    /// for time even where the labels are coarser.
    /// A time step past an int64 of nanoseconds is numpy's OverflowError.
    pub fn step(&self, dtype: &DType) -> Result<Num> {
        let tick = self.step_ticks().round();
        Ok(match dtype {
            DType::Time(_) => {
                let tick = i64::try_from(tick).map_err(|_| super::lattice::overflow())?;
                Num::ns(tick, true)
            }
            _ => Num::PyInt(tick),
        })
    }

    /// The exact spacing in coordinate units, seconds for time.
    pub fn step_exact(&self, dtype: &DType) -> Frac {
        let scale = if dtype.is_time() { NS_PER_S } else { 1 };
        Frac::new(self.num, self.den * scale)
    }

    /// Refuse a grid whose labels, or the arithmetic reaching them, do not
    /// fit its dtype (`_check_grid`).
    pub fn check(&self, dtype: &DType) -> Result<()> {
        self.check_named(dtype, dtype.to_string())
    }

    /// `check`, naming the dtype as the coordinate states it.
    pub fn check_named(&self, dtype: &DType, name: String) -> Result<()> {
        let ty = match dtype {
            DType::Int(t) => *t,
            _ => IntTy::I64,
        };
        let wraps = self
            .end_ticks()
            .is_none_or(|(first, last)| first.min(last) < ty.min() || first.max(last) > ty.max());
        let too_long = (self.count as i128)
            .checked_mul(self.den)
            .is_none_or(|x| x >= 1i128 << 63);
        if too_long || wraps {
            return Err(past_range(
                self.count,
                self.num,
                self.den,
                self.origin,
                &name,
            ));
        }
        Ok(())
    }

    /// The offset of the grid's origin past its first label as `dtype`
    /// floors it, in `1/den` ticks (`_grid_terms`).
    pub fn terms(&self, dtype: &DType) -> Result<(i128, i128, i128)> {
        let first = to_tick(self.labels(&[0], dtype)?.get(0))?;
        Ok((
            self.num,
            self.den,
            (self.origin - first) * self.den + self.phase,
        ))
    }
}

/// Labels of `dtype` from ticks (`_ticks_as`). Time grids count
/// nanoseconds, so a coarser unit floors each label from its nanosecond
/// one; the floor of a floor is the floor, so a grid found in microseconds
/// keeps every microsecond label.
fn ticks_as(ticks: impl Iterator<Item = i128>, dtype: &DType) -> Result<Column> {
    let wrapped = ticks.map(|t| IntTy::I64.wrap(t) as i64).collect();
    let ticks = match dtype {
        DType::Time(t) if t.unit != crate::values::TimeUnit::Ns => {
            Column::times(wrapped, TimeTy::ns(t.delta))
        }
        _ => Column::i64s(wrapped),
    };
    let msg = "An exact grid needs a numeric dtype.";
    ticks.cast(dtype).ok_or_else(|| Error::coord(msg))
}

/// A time in nanoseconds, refusing one a nanosecond time cannot represent
/// (`to_int`'s check).
pub(crate) fn ns_of(ticks: i64, ty: TimeTy, value: Num) -> Result<i128> {
    let wide = ty.attos().map(|a| ticks as i128 * a / 1_000_000_000);
    match wide {
        Some(ns) if ticks != crate::values::NAT && !IntTy::I64.holds(ns) => Err(past_ns(value)),
        _ => Ok(value.ns_ticks().map(i128::from).unwrap_or(i64::MIN as i128)),
    }
}

/// dascore's refusal of a time nanoseconds cannot hold, shown as `shown`.
pub fn past_ns(shown: impl Into<crate::error::Arg>) -> Error {
    Error::new(
        crate::error::Kind::TimeOverflow,
        "{} is outside the range a nanosecond time can represent (about 1677-09-21 to 2262-04-11, or 292 years as a duration).",
        vec![shown.into()],
    )
}

/// A tick from a label: nanoseconds for time, the integer itself, or a
/// whole float (`_to_tick`).
pub fn to_tick(value: Num) -> Result<i128> {
    match value {
        Num::Time(ticks, ty) => ns_of(ticks, ty, value),
        Num::Float(x, _) | Num::PyFloat(x) => {
            if x.fract() != 0.0 || !x.is_finite() {
                return Err(err!(
                    Coord,
                    "An integer coordinate cannot hold the non-integer value {}.",
                    value
                ));
            }
            Ok(x as i128)
        }
        Num::Bool(b) => Ok(b as i128),
        Num::Int(v, _) | Num::PyInt(v) => Ok(v),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(origin: i128, num: i128, den: i128, count: i64, phase: i128) -> ExactGrid {
        ExactGrid::new(origin, num, den, count, 0, phase).unwrap()
    }

    #[test]
    fn no_run_holds_fewer_than_no_samples() {
        let err = ExactGrid::new(0, 1, 1, -1, 0, 0).unwrap_err();
        assert!(err.to_string().contains("A run cannot hold {} samples."));
    }

    fn labels(g: &ExactGrid) -> Vec<i128> {
        (0..g.count as i128).map(|k| g.tick(k)).collect()
    }

    const GRIDS: [(i128, i128, i128, i64, i128); 6] = [
        (0, 1, 1, 10, 0),
        (5, 3, 2, 9, 1),
        (-7, 976_563, 1, 4, 0),
        (0, 1_953_125, 2, 11, 1),
        (100, -7, 3, 8, 2),
        (3, 0, 1, 4, 0),
    ];

    /// Each label is the floor of its ideal position.
    #[test]
    fn labels_are_floors() {
        for (origin, num, den, count, phase) in GRIDS {
            let g = grid(origin, num, den, count, phase);
            for k in 0..count as i128 {
                let ideal = Frac::new(origin * den + phase + k * num, den);
                assert_eq!(g.tick(k), ideal.floor(), "{g:?} {k}");
            }
        }
    }

    /// Normalizing never moves a label.
    #[test]
    fn normalizing_keeps_labels() {
        let raw = |origin: i128, num: i128, den: i128, k: i128, phase: i128| {
            origin + floor_div(phase + k * num, den)
        };
        for (origin, num, den, count, phase) in
            [(0, 6, 4, 7, 2), (1, 9, 3, 5, 7), (-4, 10, 6, 6, 13)]
        {
            let g = grid(origin, num, den, count, phase);
            assert!(0 <= g.phase && g.phase < g.den);
            for k in 0..count as i128 {
                assert_eq!(g.tick(k), raw(origin, num, den, k, phase));
            }
        }
    }

    /// `index_of` inverts the labels in both directions.
    #[test]
    fn index_of_inverts_labels() {
        for (origin, num, den, count, phase) in GRIDS {
            let g = grid(origin, num, den, count, phase);
            if g.num == 0 {
                continue;
            }
            for k in 0..count as i128 {
                let tick = g.tick(k);
                // with a step of a tick or more, every label is distinct
                assert_eq!(g.index_of(tick, true), k, "{g:?} {k}");
                assert_eq!(g.index_of(tick, false), k, "{g:?} {k}");
            }
        }
    }

    /// Between labels, forward finds the next sample and backward the last.
    #[test]
    fn index_of_between_labels() {
        let g = grid(0, 3, 1, 5, 0);
        assert_eq!(g.index_of(4, true), 2);
        assert_eq!(g.index_of(4, false), 1);
        let down = grid(10, -3, 1, 5, 0);
        assert_eq!(down.index_of(6, true), 2);
        assert_eq!(down.index_of(6, false), 1);
    }

    /// Slicing a slice is one slice.
    #[test]
    fn sliced_composes() {
        for (origin, num, den, count, phase) in GRIDS {
            let g = grid(origin, num, den, count, phase);
            let once = g.sliced(1, 2, 3).unwrap().sliced(1, 1, 2).unwrap();
            let direct = g.sliced(3, 2, 2).unwrap();
            assert_eq!(labels(&once), labels(&direct));
            assert_eq!(
                labels(&g.sliced(1, 2, 3).unwrap()),
                vec![g.tick(1), g.tick(3), g.tick(5)]
            );
        }
    }

    #[test]
    fn steps() {
        let g = grid(0, 1_953_125, 2, 3, 0);
        assert!(matches!(g.step(&DType::I64), Ok(Num::PyInt(976_562))));
        assert_eq!(g.step_exact(&DType::ns(false)), Frac::new(1, 1024));
    }

    #[test]
    fn check_refuses_overflow() {
        let g = grid(i64::MAX as i128 - 5, 1, 1, 10, 0);
        assert!(g.check(&DType::I64).is_err());
        let g = grid(0, 1, 1, 200, 0);
        assert!(g.check(&DType::Int(IntTy::I8)).is_err());
        assert!(grid(0, 1, 1, 100, 0).check(&DType::Int(IntTy::I8)).is_ok());
        // a last label past an i128, which would wrap back inside the range
        assert!(grid(0, 1 << 126, 1, 5, 0).check(&DType::I64).is_err());
        // a one-sample slice's step past an i128 is held at its limit
        let far = grid(0, 1, 1, 2, 0).sliced(0, 1 << 124, 1).unwrap();
        let far = far.sliced(0, 16, 1).unwrap();
        assert_eq!((far.num, labels(&far)), (i128::MAX, vec![0]));
    }

    #[test]
    fn coarse_time_floors() {
        let us = DType::parse("<M8[us]").unwrap().0;
        let g = grid(0, 1500, 1, 3, 0);
        let column = g.labels(&[-1, 0, 1, 2], &us).unwrap();
        assert_eq!(
            column,
            Column::times(
                vec![-2, 0, 1, 3],
                match us {
                    DType::Time(t) => t,
                    _ => unreachable!(),
                }
            )
        );
    }
}
