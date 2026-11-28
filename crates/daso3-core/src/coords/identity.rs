//! Data ids, byte for byte as dascore computes them: `H("coord", payload)`
//! over the class path, the unit string, the shape, the dtype and each
//! run's terms, scalars as dtype-conformed `hash_array` tokens.

use crate::coords::build::Step;
use crate::coords::numeric::NumericCoord;
use crate::coords::run::Run;
use crate::error::{Error, Kind, Result};
use crate::ids::{Json, h, hash_array};
use crate::values::{DType, Num, NumTy, TimeTy};

/// The class paths ids name, dascore's, so ids match.
pub const NUMERIC_CLASS: &str = "dascore.core.coords.NumericCoord";
pub const STRING_CLASS: &str = "dascore.core.coords.CoordString";

/// `data_id` of a numeric coordinate.
pub fn numeric_id(coord: &NumericCoord) -> Result<String> {
    let shape = coord.shape.iter().map(|x| Json::Int(*x as i128)).collect();
    let runs = coord
        .runs()
        .iter()
        .map(|r| run_id(coord, r))
        .collect::<Result<Vec<_>>>()?;
    let mut payload = vec![
        Json::str(NUMERIC_CLASS),
        coord.units.as_deref().map_or(Json::Null, Json::str),
        Json::List(shape),
        Json::str(coord.dtype.name()),
        Json::List(runs),
    ];
    match (coord.is_blank(), coord.step, coord.fraction_step) {
        (true, _, Some(Step::Pair(a, b))) => {
            payload.push(Json::List(vec![Json::str("step"), pair_token(a, b)?]));
        }
        (true, _, Some(step)) => {
            payload.push(Json::List(vec![
                Json::str("step"),
                fraction_token(coord, step)?,
            ]));
        }
        (true, Some(step), None) => {
            payload.push(Json::List(vec![
                Json::str("step"),
                token(coord, Some(step), true)?,
            ]));
        }
        _ => {}
    }
    Ok(h("coord", Json::List(payload)))
}

fn run_id(coord: &NumericCoord, run: &Run) -> Result<Json> {
    let int = |x: i64| Json::Int(x as i128);
    Ok(Json::List(match run {
        Run::Blank(b) => vec![
            Json::str("blank"),
            token(coord, b.start, false)?,
            token(coord, b.stop, false)?,
        ],
        Run::Labels(w) => vec![
            Json::str("labels"),
            Json::str(&**w.store.id()),
            int(w.count),
            int(w.offset),
            int(w.stride),
        ],
        Run::Exact(g) => vec![
            Json::str("grid"),
            Json::Int(g.origin),
            Json::Int(g.num),
            Json::Int(g.den),
            Json::Int(g.phase),
            int(g.count),
        ],
        Run::Float(g) => {
            let mut out = vec![
                Json::str("float"),
                token(coord, Some(g.origin), false)?,
                token(coord, Some(g.step), true)?,
                int(g.count),
            ];
            if let Some(parent) = g.parent {
                out.extend([int(parent), int(g.k0), int(g.stride)]);
            }
            out
        }
    }))
}

/// `_hash_scalar`: `["none", null]`, or `["scalar", hash_array([x])]` with
/// x conformed to the dtype the coordinate holds its scalars in.
fn token(coord: &NumericCoord, value: Option<Num>, step: bool) -> Result<Json> {
    let Some(value) = value else {
        return Ok(Json::List(vec![Json::str("none"), Json::Null]));
    };
    // anything conforms to an object dtype, which hash_array refuses
    if coord.dtype.dtype.kind() == 'O' {
        return Err(object_array());
    }
    let target = scalar_dtype(&coord.dtype.dtype, step);
    let big = coord.dtype.big_endian && !(step && coord.is_time());
    let (value, big) = match target.and_then(|t| conformed(value, t)) {
        Some(converted) => (converted, big),
        None => (value, false),
    };
    let (descr, mut bytes) = value.array_bytes().ok_or_else(object_array)?;
    let mut descr = descr;
    if big && bytes.len() > 1 {
        bytes.reverse();
        descr = descr.replacen('<', ">", 1);
    }
    let hashed = hash_array(Json::Str(descr), &[1], &bytes);
    Ok(Json::List(vec![Json::str("scalar"), Json::str(hashed)]))
}

/// The token of a Fraction step a blank keeps: an object array, unless it
/// is exactly a value of the coordinate's dtype.
fn fraction_token(coord: &NumericCoord, step: Step) -> Result<Json> {
    let f = step.frac().expect("a fraction step");
    let value = match scalar_dtype(&coord.dtype.dtype, true) {
        Some(NumTy::Float(t)) => {
            let x = t.round(f.to_f64());
            exact_float(x).filter(|g| *g == f).map(|_| Num::Float(x, t))
        }
        Some(NumTy::Int(t)) if f.is_int() && t.holds(f.num) => Some(Num::Int(f.num, t)),
        _ => None,
    };
    token(coord, Some(value.ok_or_else(object_array)?), true)
}

/// A finite float as the fraction it exactly is, where that fits an
/// i128: its odd mantissa shifted up, or a power of two below.
fn exact_float(x: f64) -> Option<crate::values::Frac> {
    let (m, e) = crate::values::exact::float_parts(x);
    let bits = 64 - m.unsigned_abs().leading_zeros() as i32;
    if !x.is_finite() || bits + e > 127 || e < -126 {
        return None;
    }
    Some(if e >= 0 {
        crate::values::Frac::int((m as i128).checked_shl(e as u32)?)
    } else {
        crate::values::Frac::new(m as i128, 1i128.checked_shl((-e) as u32)?)
    })
}

fn object_array() -> Error {
    Error::new(
        Kind::Parameter,
        "hash_array does not support object arrays.",
        vec![],
    )
}

/// The token of a `(numerator, denominator)` step a blank keeps. Conforming
/// it compares two values at once, which `_conformed` cannot test, so the
/// tuple is hashed as the integer array it is.
fn pair_token(a: i128, b: i128) -> Result<Json> {
    // both in the dtype numpy makes the array of (a negative and one past
    // int64 make float64)
    let (a, b) = (Num::PyInt(a), Num::PyInt(b));
    let dtype = DType::promote(&a.dtype(), &b.dtype()).ok_or_else(object_array)?;
    let ty = dtype.num_ty().ok_or_else(object_array)?;
    let mut descr = String::new();
    let mut bytes = vec![];
    for value in [a.cast(ty), b.cast(ty)] {
        let (d, b) = value.array_bytes().ok_or_else(object_array)?;
        descr = d;
        bytes.extend(b);
    }
    let hashed = hash_array(Json::Str(descr), &[1, 2], &bytes);
    Ok(Json::List(vec![Json::str("scalar"), Json::str(hashed)]))
}

/// The dtype a coordinate's own scalar is conformed to (`_scalar_dtype`):
/// its dtype, or for a step of time, a duration in the same unit.
fn scalar_dtype(dtype: &DType, step: bool) -> Option<NumTy> {
    match dtype {
        DType::Time(t) if step => Some(NumTy::Time(TimeTy {
            delta: true,
            unit: t.unit,
            mult: 1,
        })),
        other => other.num_ty(),
    }
}

/// The value as `ty`, or None where that would lose it (`_conformed`).
pub fn conformed(value: Num, ty: NumTy) -> Option<Num> {
    let original = value.dtype().num_ty()?;
    let converted = value.cast(ty);
    let back = converted.cast(original);
    back.num_eq(value.cast(original)).then_some(converted)
}
