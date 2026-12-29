//! Data ids, byte for byte as dascore computes them: `H("coord", payload)`
//! over the class path, the unit string, the shape, the dtype and each
//! run's terms, scalars as dtype-conformed `hash_array` tokens.

use crate::coords::build::Step;
use crate::coords::float_grid::FloatGrid;
use crate::coords::numeric::NumericCoord;
use crate::coords::run::Run;
use crate::error::{Error, Kind, Result};
use crate::values::ids::{Json, h, hash_array};
use crate::values::tolerance::NS_PER_S;
use crate::values::{DType, FloatTy, Frac, Num, NumTy, TimeTy};

/// The class paths ids name, dascore's, so ids match.
const NUMERIC_CLASS: &str = "dascore.core.coords.NumericCoord";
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
            out.extend(rounding(coord, g));
            out
        }
    }))
}

/// What the id of a float grid adds where its terms' own types move labels
/// (`_rounding_identity`): its last label, and the dtype its labels are
/// computed in. A float32 step can place other labels than the equal float64
/// one, and the id hashes the terms as numbers of the labels' dtype, or else
/// as Python's. Nothing where those place the same labels, or none.
fn rounding(coord: &NumericCoord, grid: &FloatGrid) -> Option<Json> {
    let dtype = &coord.dtype.dtype;
    let target = dtype.num_ty().filter(|_| !dtype.is_time())?;
    let usual = |x: Num| x.ty() == target || (target == NumTy::F64 && x.ty() == NumTy::PyFloat);
    if grid.parent.unwrap_or(grid.count) < 2 || (usual(grid.origin) && usual(grid.step)) {
        return None;
    }
    let own = |x: Num| {
        conformed(x, target).unwrap_or(match x.int_value() {
            Some(whole) => Num::PyInt(whole),
            None => Num::PyFloat(x.as_f64()),
        })
    };
    let plain = FloatGrid {
        origin: own(grid.origin),
        step: own(grid.step),
        ..*grid
    };
    let ((last, wide), (other, plain_wide)) = (grid.end().ok()?, plain.end().ok()?);
    let alike = |x: Num, y: Num| x.num_eq(y) || (x.is_null() && y.is_null());
    if wide == plain_wide && alike(last, other) {
        return None;
    }
    // the last label first, which mostly differs, then a few megabytes each
    let last_at = (grid.count - 1).max(0);
    let blocks = (0..grid.count).step_by(1 << 18);
    let moved = std::iter::once(last_at).chain(blocks).any(|start| {
        let at: Vec<i64> = (start..grid.count.min(start + (1 << 18))).collect();
        match (grid.labels(&at, dtype), plain.labels(&at, dtype)) {
            (Ok(a), Ok(b)) => !a.nums().zip(b.nums()).all(|(x, y)| alike(x, y)),
            _ => false,
        }
    });
    let text = match last.int_value() {
        Some(whole) => whole.to_string(),
        None => scientific(last),
    };
    moved.then(|| {
        let wide = Json::str(wide.dtype().to_string());
        Json::List(vec![Json::str("last"), wide, Json::str(text)])
    })
}

/// A float as `np.format_float_scientific` writes it: 9.99e+01.
fn scientific(x: Num) -> String {
    let value = x.as_f64();
    if !value.is_finite() {
        return crate::values::text::py_float(value);
    }
    let shown = match x {
        Num::Float(_, FloatTy::F32) => format!("{:e}", value as f32),
        _ => format!("{value:e}"),
    };
    let (digits, power) = shown.split_once('e').expect("an exponent");
    let point = if digits.contains('.') { "" } else { "." };
    let power: i32 = power.parse().expect("a whole exponent");
    format!("{digits}{point}e{power:+03}")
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
/// is exactly a value of the coordinate's dtype. dascore has none for one of
/// seconds on times: it is that of the whole nanoseconds it is, or of its
/// numerator and denominator.
fn fraction_token(coord: &NumericCoord, step: Step) -> Result<Json> {
    let f = step.frac().expect("a fraction step");
    if coord.is_time() {
        let ns = f.checked_mul(Frac::int(NS_PER_S)).filter(|x| x.is_int());
        return match ns.and_then(|x| i64::try_from(x.num).ok()) {
            Some(ns) => token(coord, Some(Num::ns(ns, true)), true),
            None => pair_token(f.num, f.den),
        };
    }
    let value = match scalar_dtype(&coord.dtype.dtype, true) {
        Some(NumTy::Float(t)) => {
            let x = t.round(f.to_f64());
            crate::coords::query::float_fraction(x)
                .ok()
                .filter(|g| *g == f)
                .map(|_| Num::Float(x, t))
        }
        Some(NumTy::Int(t)) if f.is_int() && t.holds(f.num) => Some(Num::Int(f.num, t)),
        _ => None,
    };
    token(coord, Some(value.ok_or_else(object_array)?), true)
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
    // an int past numpy's makes an object array, which has no id
    for v in [a, b] {
        v.array_bytes().ok_or_else(object_array)?;
    }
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
fn conformed(value: Num, ty: NumTy) -> Option<Num> {
    let original = value.dtype().num_ty()?;
    let converted = value.cast(ty);
    let back = converted.cast(original);
    back.num_eq(value.cast(original)).then_some(converted)
}
