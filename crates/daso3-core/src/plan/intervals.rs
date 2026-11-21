//! Half-open windows over a range (`dascore.utils.chunk.get_intervals`),
//! with numpy's `arange` arithmetic.

use super::error::{Class, Error};
use super::numbers::{GRID_SNAP_RTOL, Num, num_less, search};

/// Why `get_intervals` made no windows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Refusal {
    /// `ParameterError`: the overlap is at least the length.
    Overlap,
    /// `ChunkError`: the length is shorter than one step (skipped).
    ShortStep,
    /// `ChunkError`: the data are shorter than the length (skipped).
    Short,
    /// `ValueError`: numpy's arange could not count its length.
    Arange,
    /// `ValueError`: more windows than numpy can number.
    TooLong,
    /// `ValueError`: more windows' bytes than numpy can address.
    TooBig,
    /// `MemoryError`: the windows' array could not be allocated: its
    /// length, and whether it holds float32.
    Memory(i64, bool),
}

impl Refusal {
    /// Whether the partition is skipped rather than the plan refused.
    pub fn skips(self) -> bool {
        matches!(self, Refusal::Short | Refusal::ShortStep)
    }

    /// The error dascore or numpy raises for it.
    pub fn error(self) -> Error {
        let (class, message) = match self {
            Refusal::Overlap => (
                Class::Parameter,
                "Cant chunk when overlap is greater than or equal to chunk size".to_string(),
            ),
            Refusal::ShortStep => (
                Class::Chunk,
                "Cant chunk when chunk length is shorter than one sample step.".to_string(),
            ),
            Refusal::Short => (
                Class::Chunk,
                "Cant chunk when data interval is less than chunk size. ".to_string(),
            ),
            Refusal::Arange => (Class::Value, "arange: cannot compute length".to_string()),
            Refusal::TooLong => (Class::Value, "Maximum allowed size exceeded".to_string()),
            Refusal::TooBig => (
                Class::Value,
                "array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum \
                 possible size."
                    .to_string(),
            ),
            Refusal::Memory(length, float) => {
                let dtype = if float { "float64" } else { "int64" };
                (
                    Class::Memory,
                    format!(
                        "Unable to allocate an array with shape ({length},) and data type {dtype}"
                    ),
                )
            }
        };
        Error::new(class, message)
    }
}

/// The length of numpy's arange, refused where numpy refuses it: one it
/// cannot count, number or address, or allocate (`float` says the range
/// holds float64, else int64 or time).
fn arange_length(value: f64, float: bool) -> Result<usize, Refusal> {
    if !value.is_finite() {
        return Err(Refusal::Arange);
    }
    let value = value.ceil();
    if value <= 0.0 {
        return Ok(0);
    }
    if value > i64::MAX as f64 {
        return Err(Refusal::TooLong);
    }
    let length = value as i64;
    if length > i64::MAX / 8 {
        return Err(Refusal::TooBig);
    }
    // numpy allocates the whole range before any window is kept
    Vec::<u64>::new()
        .try_reserve_exact(length as usize)
        .map_err(|_| Refusal::Memory(length, float))?;
    Ok(length as usize)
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
    if start.kind().ints() && stop.kind().ints() && step.kind().ints() {
        let (a, b, s) = (start.i(), stop.i(), step.i());
        let length = if time {
            // numpy's datetime_arange
            let span = b.wrapping_sub(a);
            let length = if s > 0 && b > a {
                (span + (s - 1)) / s
            } else if s < 0 && b < a {
                (span + (s + 1)) / s
            } else if s != 0 {
                0
            } else {
                return Err(Refusal::Arange);
            };
            arange_length(length as f64, false)?
        } else {
            arange_length((b.wrapping_sub(a) as f64) / (s as f64), false)?
        };
        for i in 0..length as i64 {
            if push(Num::I(a.wrapping_add(i.wrapping_mul(s))), length, false)? {
                break;
            }
        }
        return Ok(out);
    }
    let length = arange_length(stop.sub(start).div(step), true)?;
    let (a, b) = (start.f(), start.add(step).f());
    for i in 0..length {
        let value = match i {
            0 => a,
            1 => b,
            _ => a + (i as f64) * (b - a),
        };
        if push(Num::F(value), length, true)? {
            break;
        }
    }
    Ok(out)
}

/// Half-open windows over `[start, stop]` (`dascore.utils.chunk.get_intervals`).
///
/// `step` and `tail` are None where null; `time` says the numbers are
/// nanoseconds, which numpy ranges in whole ticks. Returns each window's
/// start and end, and whether numpy holds them as floats.
#[allow(clippy::too_many_arguments)]
pub fn get_intervals(
    start: Num,
    stop: Num,
    length: Num,
    overlap: Option<Num>,
    step: Option<Num>,
    keep_partials: bool,
    tail: Option<Num>,
    time: bool,
) -> Result<(Vec<Num>, Vec<Num>, bool), Refusal> {
    let overlap = match overlap {
        Some(x) if x.truthy() => x,
        _ => length.zero(),
    };
    // the range and its ends are floats if anything they are made of is
    let float = [start, stop, length, overlap]
        .iter()
        .any(|x| !x.kind().ints());
    let step = step.unwrap_or_else(|| length.zero());
    let tail = tail.unwrap_or(step);
    if overlap.ge(length) {
        return Err(Refusal::Overlap);
    }
    if length.lt(step) {
        return Err(Refusal::ShortStep);
    }
    let top = if step.is_float() {
        stop.add(step.mul(Num::WF(GRID_SNAP_RTOL)))
    } else {
        stop
    };
    if top.sub(start).add(tail).lt(length) && !keep_partials {
        return Err(Refusal::Short);
    }
    let reach = if overlap.gt(overlap.zero()) {
        top.sub(overlap)
    } else {
        top
    };
    let reference = arange(
        start,
        stop.add(length).sub(overlap),
        length.sub(overlap),
        time,
        reach,
    )?;
    let at = search(&reference, reach, true, num_less).max(1);
    let mut starts = reference;
    starts.truncate(at);
    let mut ends: Vec<Num> = Vec::new();
    ends.try_reserve_exact(starts.len())
        .map_err(|_| Refusal::Memory(starts.len() as i64, float))?;
    ends.extend(starts.iter().map(|x| x.add(length)));
    if !keep_partials {
        let full = search(&ends, top.add(tail), true, num_less);
        starts.truncate(full);
        ends.truncate(full);
    }
    Ok((starts, ends, float))
}
