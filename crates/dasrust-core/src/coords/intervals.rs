//! Half-open windows over a range (`dascore.utils.chunk.get_intervals`),
//! with numpy's `arange` arithmetic.

use crate::coords::numbers::{is_python_float, num_less, ratio, search, whole, zero};
use crate::error::{Error, Kind};
use crate::values::tolerance::GRID_SNAP_RTOL;
use crate::values::{Num, NumError};

/// Why `get_intervals` made no windows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Refusal {
    /// `ParameterError`: the overlap is at least the length.
    Overlap,
    /// `ValueError`: numpy's arange could not count its length.
    Arange,
    /// `ValueError`: more windows than numpy can number.
    TooLong,
    /// `ValueError`: more windows' bytes than numpy can address.
    TooBig,
    /// `MemoryError`: the windows' array could not be allocated: its
    /// length, and whether it holds float32.
    Memory(i64, bool),
    /// `ValueError`: a time range's count wrapped past an i64, as numpy's
    /// C arithmetic wraps it.
    Negative,
    /// numpy's refusal of the arithmetic.
    Num(NumError),
}

impl From<NumError> for Refusal {
    fn from(error: NumError) -> Refusal {
        Refusal::Num(error)
    }
}

/// The refusal of windows that each reach a whole length into the one before.
pub const OVERLAP: &str = "Cant chunk when overlap is greater than or equal to chunk size";

impl Refusal {
    /// The error dascore or numpy raises for it.
    pub fn error(self) -> Error {
        let (kind, message) = match self {
            Refusal::Num(e) => return e.into(),
            Refusal::Overlap => (Kind::Parameter, OVERLAP.to_string()),
            Refusal::Arange => (Kind::Value, "arange: cannot compute length".to_string()),
            Refusal::TooLong => (Kind::Value, "Maximum allowed size exceeded".to_string()),
            Refusal::Negative => (
                Kind::Value,
                "negative dimensions are not allowed".to_string(),
            ),
            Refusal::TooBig => (
                Kind::Value,
                "array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum \
                 possible size."
                    .to_string(),
            ),
            Refusal::Memory(length, float) => {
                let dtype = if float { "float64" } else { "int64" };
                (
                    Kind::Memory,
                    format!(
                        "Unable to allocate an array with shape ({length},) and data type {dtype}"
                    ),
                )
            }
        };
        Error::text(kind, message)
    }
}

/// The length of numpy's arange, refused where numpy refuses it: one it
/// cannot count, number or address, or allocate (`float` says the range
/// holds float64, else int64 or time).
fn arange_length(value: f64, float: bool) -> Result<usize, Refusal> {
    if value.is_nan() {
        return Err(Refusal::Arange);
    }
    let value = value.ceil();
    // numpy bounds the length either way before an empty range is empty
    if value.abs() > i64::MAX as f64 {
        return Err(Refusal::TooLong);
    }
    if value <= 0.0 {
        return Ok(0);
    }
    let length = value as i64;
    if length > i64::MAX / 8 {
        return Err(Refusal::TooBig);
    }
    // numpy allocates the whole range before any window is kept
    usize::try_from(length)
        .ok()
        .filter(|&count| Vec::<u64>::new().try_reserve_exact(count).is_ok())
        .ok_or(Refusal::Memory(length, float))
}

/// `np.arange(start, stop, step)` of numbers, rising or falling.
pub fn between(start: Num, stop: Num, step: Num) -> Result<Vec<Num>, Error> {
    arange(start, stop, step, false, Num::f64(f64::INFINITY)).map_err(Refusal::error)
}

/// `np.arange(start, stop, step)`, numpy's arithmetic included, up to
/// the first value past `reach`: int64 for whole bounds (a time range
/// counting its length in whole ticks, an integer one by float division),
/// else float64. Its length and second value come from scalar arithmetic,
/// where a Python number takes the other's kind (float32 bounds count in
/// float32), and the rest fill from its first two values. Only the values
/// `get_intervals` keeps are made, where numpy made the whole range first.
fn arange(start: Num, stop: Num, step: Num, time: bool, reach: Num) -> Result<Vec<Num>, Refusal> {
    let mut out: Vec<Num> = vec![];
    // the values grow fallibly: a range numpy could allocate may still
    // not fit beside them, which is numpy's MemoryError too
    let mut push = |value: Num, length: usize, float: bool| -> Result<bool, Refusal> {
        out.try_reserve(1)
            .map_err(|_| Refusal::Memory(length as i64, float))?;
        out.push(value);
        Ok(num_less(reach, value))
    };
    if start.is_int() && stop.is_int() && step.is_int() {
        let (a, b, s) = (whole(start), whole(stop), whole(step));
        let length = if time {
            // numpy's datetime_arange, in its C int64, which wraps (a step
            // of a length less its overlap is negative once that wraps too)
            let span = b.wrapping_sub(a);
            let length = if s > 0 && b > a {
                span.wrapping_add(s - 1) / s
            } else if s < 0 && b < a {
                span.wrapping_add(s + 1) / s
            } else {
                0
            };
            if length < 0 {
                return Err(Refusal::Negative);
            }
            arange_length(length as f64, false)?
        } else {
            arange_length((b.wrapping_sub(a) as f64) / (s as f64), false)?
        };
        for i in 0..length as i64 {
            if push(Num::i64(a.wrapping_add(i.wrapping_mul(s))), length, false)? {
                break;
            }
        }
        return Ok(out);
    }
    let length = arange_length(ratio((stop - start)?, step), true)?;
    let (a, b) = (start.as_f64(), (start + step)?.as_f64());
    for i in 0..length {
        let value = match i {
            0 => a,
            1 => b,
            _ => a + (i as f64) * (b - a),
        };
        if push(Num::f64(value), length, true)? {
            break;
        }
    }
    Ok(out)
}

/// The last whole multiple of the distance between windows' starts that is
/// not past `low`, one a rounding past it as `low`'s: where the windows over
/// a range from `low` begin that all start at such multiples. `low` where
/// they do not advance.
pub fn aligned(low: Num, length: Num, overlap: Option<Num>) -> Result<Num, NumError> {
    let hop = match overlap {
        Some(overlap) => (length - overlap)?,
        None => length,
    };
    if !hop.gt(zero(hop)) {
        return Ok(low);
    }
    if let (Some(low), Some(hop)) = (low.int_value(), hop.int_value()) {
        return Ok(Num::i64((low.div_euclid(hop) * hop) as i64));
    }
    let count = low.as_f64() / hop.as_f64();
    let near = count.round();
    let same = (count - near).abs() <= f64::max(1e-9, 4.0 * f64::EPSILON * near.abs());
    Ok(Num::f64(
        if same { near } else { count.floor() } * hop.as_f64(),
    ))
}

/// Each window's start and end, and whether numpy holds them as floats.
pub type Windows = (Vec<Num>, Vec<Num>, bool);

/// Half-open windows over `[start, stop]` (`dascore.utils.chunk.get_intervals`).
///
/// `step` and `tail` are None where null; `time` says the numbers are
/// nanoseconds, which numpy ranges in whole ticks. None where the length
/// is shorter than a step or than the data (dascore's `ChunkError`, which
/// skips the stretch).
#[expect(clippy::too_many_arguments)]
pub fn get_intervals(
    start: Num,
    stop: Num,
    length: Num,
    overlap: Option<Num>,
    step: Option<Num>,
    keep_partials: bool,
    tail: Option<Num>,
    time: bool,
) -> Result<Option<Windows>, Refusal> {
    let overlap = match overlap {
        Some(x) if x.truthy() => x,
        _ => zero(length),
    };
    // the range and its ends are floats if anything they are made of is
    let float = [start, stop, length, overlap].iter().any(|x| !x.is_int());
    let step = step.unwrap_or_else(|| zero(length));
    let tail = tail.unwrap_or(step);
    if overlap.ge(length) {
        return Err(Refusal::Overlap);
    }
    if length.lt(step) {
        return Ok(None);
    }
    let top = if is_python_float(step) {
        (stop + (step * Num::PyFloat(GRID_SNAP_RTOL))?)?
    } else {
        stop
    };
    if ((top - start)? + tail)?.lt(length) && !keep_partials {
        return Ok(None);
    }
    let reach = if overlap.gt(zero(overlap)) {
        (top - overlap)?
    } else {
        top
    };
    let reference = arange(
        start,
        ((stop + length)? - overlap)?,
        (length - overlap)?,
        time,
        reach,
    )?;
    let at = search(&reference, reach, true, num_less).max(1);
    let mut starts = reference;
    starts.truncate(at);
    let mut ends: Vec<Num> = Vec::new();
    ends.try_reserve_exact(starts.len())
        .map_err(|_| Refusal::Memory(starts.len() as i64, float))?;
    for x in &starts {
        ends.push((*x + length)?);
    }
    if !keep_partials {
        let full = search(&ends, (top + tail)?, true, num_less);
        starts.truncate(full);
        ends.truncate(full);
    }
    Ok(Some((starts, ends, float)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Seeded integer stretches: start, stop, length and overlap.
    fn cases() -> impl Iterator<Item = (i64, i64, i64, i64)> {
        let mut state: u64 = 0x5eed;
        let mut next = move |n: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) % n) as i64
        };
        (0..500).map(move |_| {
            let start = next(200) - 100;
            let stop = start + next(300);
            let length = 1 + next(40);
            (start, stop, length, next(length as u64))
        })
    }

    fn windows(start: i64, stop: i64, length: i64, overlap: i64, partial: bool) -> Vec<(i64, i64)> {
        let int = |x: i64| Num::PyInt(x.into());
        let made = get_intervals(
            int(start),
            int(stop),
            int(length),
            Some(int(overlap)),
            Some(int(1)),
            partial,
            None,
            false,
        );
        let Ok(Some((starts, ends, float))) = made else {
            return vec![];
        };
        assert!(!float, "whole bounds make whole windows");
        let whole = |x: &Num| x.int_value().expect("an integer") as i64;
        starts
            .iter()
            .map(whole)
            .zip(ends.iter().map(whole))
            .collect()
    }

    #[test]
    fn a_wrapped_time_step_ranges_as_numpy_does() {
        // a length less an overlap that wraps an int64 steps down
        let ticks = |a, b, s| {
            let made = arange(
                Num::i64(a),
                Num::i64(b),
                Num::i64(s),
                true,
                Num::i64(i64::MAX),
            );
            made.expect("a range")
                .iter()
                .map(|x| x.int_value())
                .collect::<Vec<_>>()
        };
        assert_eq!(ticks(10, 0, -3), [10, 7, 4, 1].map(Some));
        assert_eq!(ticks(0, 10, -3), []);
        assert_eq!(ticks(0, 10, 3), [0, 3, 6, 9].map(Some));
        assert_eq!(ticks(0, 9, 3), [0, 3, 6].map(Some));
        assert_eq!(ticks(9, 0, -3), [9, 6, 3].map(Some));
        assert_eq!(ticks(4, 4, 3), []);
        assert_eq!(ticks(4, 4, -3), []);
    }

    #[test]
    fn arange_refuses_lengths_as_numpy_does() {
        let refused = |value: f64| arange_length(value, true).expect_err("refused").error();
        let said = |value: f64| refused(value).template;
        assert!(said(f64::NAN).contains("arange: cannot compute length"));
        for value in [f64::INFINITY, f64::NEG_INFINITY, 1e19, -1e19] {
            assert!(said(value).contains("Maximum allowed size exceeded"));
        }
        assert!(said(2e18).contains("array is too big;"));
        assert!(said(1e17).contains(
            "Unable to allocate an array with shape (100000000000000000,) and data type float64"
        ));
        assert_eq!(refused(1e17).kind, Kind::Memory);
        assert_eq!(arange_length(-1e18, true), Ok(0));
        assert_eq!(arange_length(2.5, false), Ok(3));
    }

    #[test]
    fn windows_partition_a_stretch_without_overlap() {
        for (start, stop, length, _) in cases() {
            let w = windows(start, stop, length, 0, true);
            assert_eq!(w[0].0, start);
            assert!(w.iter().all(|(a, z)| z - a == length));
            assert!(w.windows(2).all(|p| p[1].0 == p[0].1), "contiguous");
            let (last, end) = *w.last().expect("a window");
            assert!(last <= stop && stop < end, "every sample in one window");
        }
    }

    #[test]
    fn overlapping_windows_hop_by_length_less_overlap() {
        for (start, stop, length, overlap) in cases() {
            let w = windows(start, stop, length, overlap, true);
            assert!(w.windows(2).all(|p| p[1].0 - p[0].0 == length - overlap));
            let (last, end) = *w.last().expect("a window");
            assert!(
                w.len() == 1 || last <= stop - overlap,
                "no window only of overlap"
            );
            assert!(stop < end, "the last sample in a window");
        }
    }

    #[test]
    fn full_windows_end_within_a_step_of_the_stretch() {
        for (start, stop, length, _) in cases() {
            for (a, z) in windows(start, stop, length, 0, false) {
                assert!(
                    start <= a && z <= stop + 1,
                    "a full window ends by stop + step"
                );
            }
        }
    }
    #[test]
    fn aligned_windows_start_at_multiples_of_their_distance() {
        for (start, _, length, overlap) in cases() {
            let hop = length - overlap;
            let edge = aligned(Num::i64(start), Num::i64(length), Some(Num::i64(overlap)));
            let edge = edge.unwrap().int_value().expect("an integer") as i64;
            assert!(edge % hop == 0 && edge <= start && start < edge + hop);
        }
        let float = |low, length| aligned(Num::f64(low), Num::f64(length), None).unwrap();
        assert_eq!(float(0.3, 0.1).as_f64(), 3.0 * 0.1);
        assert_eq!(float(-0.25, 0.1).as_f64(), -3.0 * 0.1);
        let still = aligned(Num::i64(7), Num::i64(3), Some(Num::i64(3)));
        assert_eq!(still.unwrap().int_value(), Some(7));
    }

    #[test]
    fn the_i64_length_boundary_is_addressable_before_size_refusal() {
        let boundary = i64::MAX as f64;
        assert_eq!(arange_length(boundary, true), Err(Refusal::TooBig));
        assert_eq!(arange_length(-boundary, true), Ok(0));
    }

    #[test]
    fn mixed_numeric_aranges_keep_float_values_and_fractional_steps() {
        for (start, stop, step, expected) in [
            (Num::i64(0), Num::f64(4.5), Num::i64(2), vec![0.0, 2.0, 4.0]),
            (
                Num::i64(0),
                Num::i64(2),
                Num::f64(0.5),
                vec![0.0, 0.5, 1.0, 1.5],
            ),
        ] {
            let values = arange(start, stop, step, false, stop).unwrap();
            assert!(values.iter().all(|v| !v.is_int()));
            assert_eq!(
                values.iter().map(|v| v.as_f64()).collect::<Vec<_>>(),
                expected
            );
        }
    }

    #[test]
    fn a_full_window_includes_exactly_the_last_sample_and_rejects_short_tails() {
        assert_eq!(windows(0, 4, 5, 0, false), [(0, 5)]);
        assert_eq!(windows(0, 3, 5, 0, false), []);
        assert_eq!(windows(0, 3, 5, 0, true), [(0, 5)]);
        assert_eq!(windows(0, 8, 5, 0, false), [(0, 5)]);
        assert_eq!(windows(0, 8, 5, 0, true), [(0, 5), (5, 10)]);
    }

    #[test]
    fn integer_arange_excludes_its_stop_even_before_a_reach_cut() {
        let values = arange(Num::i64(0), Num::i64(5), Num::i64(3), false, Num::i64(5)).unwrap();
        assert_eq!(
            values.iter().map(|n| n.int_value()).collect::<Vec<_>>(),
            [Some(0), Some(3)]
        );
    }

    #[test]
    fn zero_overlap_uses_the_lengths_integer_kind() {
        for overlap in [0.0, -0.0] {
            let (starts, _, float) = get_intervals(
                Num::i64(0),
                Num::i64(10),
                Num::i64(5),
                Some(Num::f64(overlap)),
                Some(Num::i64(1)),
                true,
                None,
                false,
            )
            .unwrap()
            .unwrap();
            assert!(!float);
            assert!(starts.iter().all(|n| n.is_int()));
        }
    }

    #[test]
    fn a_short_offset_stretch_is_absent_rather_than_an_empty_window_array() {
        let made = get_intervals(
            Num::i64(10),
            Num::i64(13),
            Num::i64(5),
            None,
            Some(Num::i64(1)),
            false,
            None,
            false,
        )
        .unwrap();
        assert!(made.is_none());
        assert_eq!(windows(10, 14, 5, 0, false), [(10, 15)]);
    }
    #[test]
    fn negative_overlap_leaves_gaps_between_windows() {
        assert_eq!(windows(0, 10, 3, -5, true), [(0, 3), (8, 11)]);
    }
}
