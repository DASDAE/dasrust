//! Scalars as numpy and Python hold them: each number keeps its type, and
//! arithmetic between them follows numpy's promotion under NEP 50 (numpy
//! scalars are strong, Python ints and floats weak).

use std::cmp::Ordering;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering as Atomic};

use super::calendar;
use super::dtype::{DType, FloatTy, IntTy, NumTy, TimeTy, TimeUnit};
use super::exact::{floor_div, int_ratio_to_f64};

/// The integer numpy stores NaT as.
pub const NAT: i64 = i64::MIN;

/// Whether integer and time arithmetic wraps now.
static WRAPPING: AtomicBool = AtomicBool::new(false);

/// The blocks of code open, innermost last, each by its id with the
/// setting it found. Closing the innermost restores that setting, as one
/// thread's nested blocks restore theirs; closing another (blocks of
/// several threads closing out of order) hands its setting to the block
/// opened after it, so the last to close restores the one before them all.
static BLOCKS: Mutex<Vec<(u64, bool)>> = Mutex::new(Vec::new());

fn blocks() -> std::sync::MutexGuard<'static, Vec<(u64, bool)>> {
    BLOCKS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Set whether integer and time arithmetic wraps past its type, as
/// numpy's does, instead of refusing, at once; the setting before.
pub fn set_wrapping(wrap: bool) -> bool {
    let _open = blocks();
    WRAPPING.swap(wrap, Atomic::Relaxed)
}

/// Open a block of code wrapping (or refusing) as `wrap` says, by an id
/// its closing names.
pub fn open_wrapping(id: u64, wrap: bool) {
    let mut open = blocks();
    let found = WRAPPING.swap(wrap, Atomic::Relaxed);
    open.push((id, found));
}

/// Close the block opened by `id`.
pub fn close_wrapping(id: u64) {
    let mut open = blocks();
    let Some(at) = open.iter().rposition(|&(block, _)| block == id) else {
        return;
    };
    let (_, found) = open.remove(at);
    match open.get_mut(at) {
        Some(next) => next.1 = found,
        None => WRAPPING.store(found, Atomic::Relaxed),
    }
}

/// The exact result where it fits, else the wrapped one where wrapping is
/// set, else the overflow refused.
fn fitted<T>(exact: Option<T>, wrapped: T, op: Op, ty: NumTy) -> Result<T, NumError> {
    match exact {
        Some(x) => Ok(x),
        None if WRAPPING.load(Atomic::Relaxed) => Ok(wrapped),
        None => Err(NumError::Wraps { op: op.name(), ty }),
    }
}

/// `b - a` in an integer or time type as numpy subtracts: exact where it
/// fits, else wrapped where wrapping is set, else refused.
pub fn subtract<T: Copy>(
    (b, a): (T, T),
    checked: fn(T, T) -> Option<T>,
    wrapping: fn(T, T) -> T,
    ty: NumTy,
) -> Result<T, NumError> {
    fitted(checked(b, a), wrapping(b, a), Op::Sub, ty)
}

/// One number, typed as numpy or Python types it.
#[derive(Clone, Copy, Debug)]
pub enum Num {
    Bool(bool),
    /// A numpy integer scalar; the value fits its type.
    Int(i128, IntTy),
    /// A numpy float scalar; a float32 is held exactly as a float64.
    Float(f64, FloatTy),
    /// A datetime64 or timedelta64 scalar in its own unit; NaT is `NAT`.
    Time(i64, TimeTy),
    PyInt(i128),
    PyFloat(f64),
}

/// Why numpy would refuse an operation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NumError {
    /// No loop for these types (numpy's UFuncTypeError, a TypeError).
    Types {
        op: &'static str,
        a: NumTy,
        b: NumTy,
    },
    /// A Python int a numpy integer type cannot hold (OverflowError).
    Overflow { value: i128, ty: IntTy },
    /// Python's ZeroDivisionError, with its message.
    ZeroDivision(&'static str),
    /// A time past int64 in the unit numpy converts it to (OverflowError).
    TimeOverflow,
    /// A result past its integer or float type, which numpy wraps.
    Wraps { op: &'static str, ty: NumTy },
    /// Ticks of times past int64, which numpy refuses (OverflowError).
    TimeArithmetic {
        op: &'static str,
        a: &'static str,
        b: &'static str,
    },
    /// Durations in years or months beside ones of a fixed length, which
    /// numpy cannot put in one unit (a TypeError).
    Nonlinear { a: TimeTy, b: TimeTy },
    /// A duration in years or months added to an instant of a fixed unit,
    /// which numpy's ufunc refuses to cast (a TypeError).
    Cast {
        op: &'static str,
        input: usize,
        from: TimeTy,
        to: TimeTy,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Add,
    Sub,
    Mul,
    Div,
}

impl Op {
    fn name(self) -> &'static str {
        match self {
            Op::Add => "add",
            Op::Sub => "subtract",
            Op::Mul => "multiply",
            Op::Div => "divide",
        }
    }
}

/// Ticks of one time type in another: exact where finer, floored where
/// coarser, as numpy casts them; None past int64, where numpy raises. An
/// instant in years or months converts by the calendar, a duration by
/// their average lengths.
pub fn convert_ticks(ticks: i64, from: TimeTy, to: TimeTy) -> Option<i64> {
    if ticks == NAT || (from.unit, from.mult) == (to.unit, to.mult) {
        return Some(ticks);
    }
    // an instant converts by the calendar, whatever kind it is held as
    let generic = TimeUnit::Generic;
    let calendar = |t: TimeTy| calendar::months(t).is_some();
    if !from.delta && from.unit != generic && to.unit != generic && (calendar(from) || calendar(to))
    {
        return calendar::convert(ticks, from, to);
    }
    let (a, b) = match (length(from), length(to)) {
        (Some(a), Some(b)) => (a, b),
        _ => (1, 1),
    };
    let g = super::exact::gcd(a, b);
    let out = (ticks as i128).checked_mul(a / g)?;
    i64::try_from(floor_div(out, b / g)).ok()
}

/// A float to an integer type as numpy's cast does on x86: truncated, with
/// NaN and out-of-range values first becoming int64's minimum.
pub(crate) fn float_to_int(x: f64, ty: IntTy) -> i128 {
    const LIMIT: f64 = 9_223_372_036_854_775_808.0;
    if !(-LIMIT..LIMIT).contains(&x) {
        if !ty.signed && ty.bits == 64 && (0.0..2.0 * LIMIT).contains(&x) {
            return x as u64 as i128;
        }
        return ty.wrap(i64::MIN as i128);
    }
    ty.wrap(x.trunc() as i128)
}

impl Num {
    pub fn i64(value: i64) -> Num {
        Num::Int(value as i128, IntTy::I64)
    }

    pub fn f64(value: f64) -> Num {
        Num::Float(value, FloatTy::F64)
    }

    pub fn f32(value: f32) -> Num {
        Num::Float(f64::from(value), FloatTy::F32)
    }

    pub fn ns(ticks: i64, delta: bool) -> Num {
        Num::Time(ticks, TimeTy::ns(delta))
    }

    pub fn ty(self) -> NumTy {
        match self {
            Num::Bool(_) => NumTy::Bool,
            Num::Int(_, t) => NumTy::Int(t),
            Num::Float(_, t) => NumTy::Float(t),
            Num::Time(_, t) => NumTy::Time(t),
            Num::PyInt(_) => NumTy::PyInt,
            Num::PyFloat(_) => NumTy::PyFloat,
        }
    }

    /// `np.asarray(x).dtype`.
    pub fn dtype(self) -> DType {
        match self {
            Num::PyInt(v) if !IntTy::I64.holds(v) && IntTy::U64.holds(v) => DType::Int(IntTy::U64),
            other => other.ty().dtype(),
        }
    }

    /// NaN or NaT (`pd.isnull`).
    pub fn is_null(self) -> bool {
        match self {
            Num::Float(x, _) | Num::PyFloat(x) => x.is_nan(),
            Num::Time(t, _) => t == NAT,
            _ => false,
        }
    }

    /// A Python or numpy integer, not a bool (`_is_int`).
    pub fn is_int(self) -> bool {
        matches!(self, Num::Int(..) | Num::PyInt(_))
    }

    pub fn is_float(self) -> bool {
        matches!(self, Num::Float(..) | Num::PyFloat(_))
    }

    pub fn is_time(self) -> bool {
        matches!(self, Num::Time(..))
    }

    pub fn is_timedelta(self) -> bool {
        matches!(self, Num::Time(_, t) if t.delta)
    }

    pub fn is_datetime(self) -> bool {
        matches!(self, Num::Time(_, t) if !t.delta)
    }

    /// The integer value of an integer or bool.
    pub fn int_value(self) -> Option<i128> {
        match self {
            Num::Bool(b) => Some(b as i128),
            Num::Int(v, _) | Num::PyInt(v) => Some(v),
            _ => None,
        }
    }

    /// The value as a float64: `float(x)`, or the raw ticks of a time.
    pub fn as_f64(self) -> f64 {
        match self {
            Num::Bool(b) => b as i64 as f64,
            Num::Int(v, _) | Num::PyInt(v) => v as f64,
            Num::Float(x, _) | Num::PyFloat(x) => x,
            Num::Time(t, _) => t as f64,
        }
    }

    /// Python's truth value.
    pub fn truthy(self) -> bool {
        match self {
            Num::Bool(b) => b,
            Num::Int(v, _) | Num::PyInt(v) => v != 0,
            Num::Float(x, _) | Num::PyFloat(x) => x != 0.0,
            Num::Time(t, _) => t != 0,
        }
    }

    /// A time as nanoseconds; an integer as itself.
    pub fn ns_ticks(self) -> Option<i64> {
        match self {
            Num::Time(t, ty) => convert_ticks(t, ty, TimeTy::ns(ty.delta)),
            Num::Int(v, _) | Num::PyInt(v) => i64::try_from(v).ok(),
            _ => None,
        }
    }

    /// The value as `ty`, as `astype` casts it; a time past int64 in the
    /// new unit, which numpy refuses, becomes NaT (`Column::meets` refuses
    /// it first).
    pub fn cast(self, ty: NumTy) -> Num {
        match ty {
            NumTy::Bool => Num::Bool(self.truthy()),
            NumTy::Int(t) => Num::Int(
                match self {
                    Num::Float(x, _) | Num::PyFloat(x) => float_to_int(x, t),
                    Num::Time(v, _) => t.wrap(v as i128),
                    other => t.wrap(other.int_value().unwrap_or(0)),
                },
                t,
            ),
            NumTy::Float(t) => Num::Float(
                match self {
                    Num::Int(v, _) | Num::PyInt(v) => match t {
                        FloatTy::F32 => v as f32 as f64,
                        FloatTy::F64 => v as f64,
                    },
                    other => t.round(other.as_f64()),
                },
                t,
            ),
            NumTy::Time(t) => Num::Time(self.ticks_in(t), t),
            NumTy::PyInt => Num::PyInt(match self {
                Num::Float(x, _) | Num::PyFloat(x) => x.trunc() as i128,
                Num::Time(v, _) => v as i128,
                other => other.int_value().unwrap_or(0),
            }),
            NumTy::PyFloat => Num::PyFloat(self.as_f64()),
        }
    }

    /// The ticks of `ty` the value casts to (`cast`).
    pub fn ticks_in(self, ty: TimeTy) -> i64 {
        match self {
            Num::Time(v, from) => convert_ticks(v, from, ty).unwrap_or(NAT),
            Num::Float(x, _) | Num::PyFloat(x) => {
                if x.is_nan() {
                    NAT
                } else {
                    float_to_int(x, IntTy::I64) as i64
                }
            }
            other => IntTy::I64.wrap(other.int_value().unwrap_or(0)) as i64,
        }
    }

    /// The value as an operand computed in `ty`: a Python int must fit.
    fn operand(self, ty: NumTy) -> Result<Num, NumError> {
        if let (Num::PyInt(v), NumTy::Int(t)) = (self, ty)
            && !t.holds(v)
        {
            return Err(NumError::Overflow { value: v, ty: t });
        }
        Ok(self.cast(ty))
    }

    fn negated(self) -> Num {
        match self {
            Num::Bool(b) => Num::Bool(!b),
            Num::Int(v, t) => Num::Int(t.wrap(-v), t),
            Num::Float(x, t) => Num::Float(-x, t),
            Num::Time(v, t) => Num::Time(if v == NAT { NAT } else { v.wrapping_neg() }, t),
            Num::PyInt(v) => Num::PyInt(-v),
            Num::PyFloat(x) => Num::PyFloat(-x),
        }
    }

    pub fn abs(self) -> Num {
        match self {
            Num::Float(x, t) => Num::Float(x.abs(), t),
            Num::PyFloat(x) => Num::PyFloat(x.abs()),
            _ if self.compare(self.zero()) == Some(Ordering::Less) => -self,
            _ => self,
        }
    }

    /// The zero of this value's type (`x * 0` for a time).
    pub fn zero(self) -> Num {
        match self {
            Num::Bool(_) => Num::Bool(false),
            Num::Int(_, t) => Num::Int(0, t),
            Num::Float(_, t) => Num::Float(0.0, t),
            Num::Time(_, t) => Num::Time(0, t.with_delta(true)),
            Num::PyInt(_) => Num::PyInt(0),
            Num::PyFloat(_) => Num::PyFloat(0.0),
        }
    }

    fn binary(self, other: Num, op: Op) -> Result<Num, NumError> {
        let refuse = || NumError::Types {
            op: op.name(),
            a: self.ty(),
            b: other.ty(),
        };
        if self.is_time() || other.is_time() {
            return self.time_binary(other, op)?.ok_or_else(refuse);
        }
        if let (Num::PyInt(a), Num::PyInt(b)) = (self, other) {
            return python_int(a, b, op);
        }
        let ty = NumTy::promote(self.ty(), other.ty()).ok_or_else(refuse)?;
        let ty = match (ty, op) {
            (NumTy::Int(_) | NumTy::Bool, Op::Div) => NumTy::F64,
            (NumTy::Bool, _) => return Err(refuse()),
            (ty, _) => ty,
        };
        let (a, b) = (self.operand(ty)?, other.operand(ty)?);
        Ok(match (a, b) {
            (Num::Int(x, t), Num::Int(y, _)) => {
                let (exact, wrapped) = match op {
                    Op::Add => (x.checked_add(y), x.wrapping_add(y)),
                    Op::Sub => (x.checked_sub(y), x.wrapping_sub(y)),
                    Op::Mul => (x.checked_mul(y), x.wrapping_mul(y)),
                    Op::Div => unreachable!("integer division is computed in floats"),
                };
                let exact = exact.filter(|v| t.holds(*v));
                Num::Int(fitted(exact, t.wrap(wrapped), op, NumTy::Int(t))?, t)
            }
            (Num::Float(x, FloatTy::F32), Num::Float(y, _)) => {
                Num::Float(f64::from(float_op(x as f32, y as f32, op)), FloatTy::F32)
            }
            (Num::Float(x, t), Num::Float(y, _)) => Num::Float(float_op(x, y, op), t),
            (Num::PyFloat(x), Num::PyFloat(y)) => {
                if op == Op::Div && y == 0.0 {
                    return Err(NumError::ZeroDivision("float division by zero"));
                }
                Num::PyFloat(float_op(x, y, op))
            }
            _ => return Err(refuse()),
        })
    }

    /// Time arithmetic; None where numpy has no loop for the types.
    fn time_binary(self, other: Num, op: Op) -> Result<Option<Num>, NumError> {
        Ok(match (self, other) {
            (Num::Time(a, ta), Num::Time(b, tb)) => {
                // M - M and m - m are durations; M + m and M - m are datetimes
                let delta = match op {
                    Op::Add if ta.delta || tb.delta => ta.delta && tb.delta,
                    Op::Sub if ta.delta && !tb.delta => return Ok(None),
                    Op::Sub => ta.delta || !tb.delta,
                    Op::Div if ta.delta && tb.delta => true,
                    _ => return Ok(None),
                };
                // years or months added to an instant of a fixed unit
                if matches!(op, Op::Add | Op::Sub) && ta.delta != tb.delta {
                    let (input, instant, duration) = match ta.delta {
                        true => (0, tb, ta),
                        false => (1, ta, tb),
                    };
                    if instant.attos().is_some() && calendar::months(duration).is_some() {
                        return Err(NumError::Cast {
                            op: op.name(),
                            input,
                            from: duration,
                            to: instant.with_delta(true),
                        });
                    }
                }
                let (x, y, common) = in_common(a, ta, b, tb)?;
                let null = x == NAT || y == NAT;
                Some(match op {
                    Op::Div => Num::f64(if null { f64::NAN } else { x as f64 / y as f64 }),
                    _ => {
                        let ty = common.with_delta(delta);
                        let value = match null {
                            true => NAT,
                            false => ticks(x, y, op, (kind_of(ta), kind_of(tb)))?,
                        };
                        Num::Time(value, ty)
                    }
                })
            }
            (Num::Time(a, t), n) | (n, Num::Time(a, t)) => {
                let time_first = self.is_time();
                let scalar_int = n.int_value();
                match (op, scalar_int) {
                    (Op::Add | Op::Sub, Some(v)) if time_first || op == Op::Add => {
                        let v = int64(v)?;
                        let kinds = match time_first {
                            true => (kind_of(t), "int64"),
                            false => ("int64", kind_of(t)),
                        };
                        let value = if a == NAT {
                            NAT
                        } else {
                            ticks(a, v, op, kinds)?
                        };
                        Some(Num::Time(value, t))
                    }
                    (Op::Mul, Some(v)) if t.delta => {
                        let v = int64(v)?;
                        let kinds = match time_first {
                            true => (kind_of(t), "int64"),
                            false => ("int64", kind_of(t)),
                        };
                        Some(Num::Time(
                            if a == NAT {
                                NAT
                            } else {
                                ticks(a, v, op, kinds)?
                            },
                            t,
                        ))
                    }
                    (Op::Mul, None) if t.delta => {
                        let product = a as f64 * n.as_f64();
                        let value = if a == NAT {
                            NAT
                        } else {
                            float_ticks(product, op, t)?
                        };
                        Some(Num::Time(value, t))
                    }
                    (Op::Div, Some(v)) if t.delta && time_first => {
                        let v = int64(v)?;
                        Some(Num::Time(if a == NAT || v == 0 { NAT } else { a / v }, t))
                    }
                    (Op::Div, None) if t.delta && time_first => {
                        let quotient = a as f64 / n.as_f64();
                        let bad = a == NAT || quotient.is_infinite();
                        let value = if bad {
                            NAT
                        } else {
                            float_ticks(quotient, op, t)?
                        };
                        Some(Num::Time(value, t))
                    }
                    _ => None,
                }
            }
            _ => None,
        })
    }

    /// numpy's comparison of two numbers; None where either is NaN or NaT,
    /// numpy cannot compare them, or it refuses a time past int64 in the
    /// unit both convert to (which `try_compare` raises).
    pub fn compare(self, other: Num) -> Option<Ordering> {
        self.try_compare(other).ok().flatten()
    }

    /// `compare`, refusing a time past int64 in the unit both convert to.
    pub fn try_compare(self, other: Num) -> Result<Option<Ordering>, NumError> {
        Ok(match (self, other) {
            (Num::Time(a, ta), Num::Time(b, tb)) => {
                let (x, y, _) = in_common(a, ta, b, tb)?;
                (x != NAT && y != NAT).then(|| x.cmp(&y))
            }
            (Num::Time(a, _), n) if a != NAT => n.int_value().map(|b| (a as i128).cmp(&b)),
            (n, Num::Time(b, _)) if b != NAT => n.int_value().map(|a| a.cmp(&(b as i128))),
            (Num::Time(..), _) | (_, Num::Time(..)) => None,
            // numpy floats promote to the wider, which holds both exactly
            (Num::Float(x, _), Num::Float(y, _)) => x.partial_cmp(&y),
            _ => self.compare_numbers(other),
        })
    }

    fn compare_numbers(self, other: Num) -> Option<Ordering> {
        if let (Some(a), Some(b)) = (self.int_value(), other.int_value()) {
            return Some(a.cmp(&b));
        }
        if let (Num::PyInt(a), Num::PyFloat(y)) = (self, other) {
            return exact_int_float(a, y);
        }
        if let (Num::PyFloat(x), Num::PyInt(b)) = (self, other) {
            return exact_int_float(b, x).map(Ordering::reverse);
        }
        let ty = NumTy::promote(self.ty(), other.ty())?;
        let ty = if let NumTy::Float(_) = ty {
            ty
        } else {
            NumTy::F64
        };
        self.cast(ty).as_f64().partial_cmp(&other.cast(ty).as_f64())
    }

    pub fn lt(self, other: Num) -> bool {
        self.compare(other) == Some(Ordering::Less)
    }

    pub fn le(self, other: Num) -> bool {
        matches!(self.compare(other), Some(Ordering::Less | Ordering::Equal))
    }

    pub fn gt(self, other: Num) -> bool {
        self.compare(other) == Some(Ordering::Greater)
    }

    pub fn ge(self, other: Num) -> bool {
        matches!(
            self.compare(other),
            Some(Ordering::Greater | Ordering::Equal)
        )
    }

    /// numpy's `==`: NaN and NaT equal nothing.
    pub fn num_eq(self, other: Num) -> bool {
        self.compare(other) == Some(Ordering::Equal)
    }

    /// `np.asarray([x])`'s dtype string and little-endian bytes, or None
    /// where numpy would make an object array.
    pub fn array_bytes(self) -> Option<(String, Vec<u8>)> {
        let dtype = self.dtype();
        let bytes = match self {
            Num::Bool(b) => vec![b as u8],
            Num::Int(v, t) => int_bytes(v, t),
            Num::PyInt(v) => match dtype {
                DType::Int(t) if t.holds(v) => int_bytes(v, t),
                _ => return None,
            },
            Num::Float(x, FloatTy::F32) => (x as f32).to_le_bytes().to_vec(),
            Num::Float(x, _) | Num::PyFloat(x) => x.to_le_bytes().to_vec(),
            Num::Time(v, _) => v.to_le_bytes().to_vec(),
        };
        Some((dtype.descr(false), bytes))
    }

    /// Bit-for-bit sameness: same type and same value, NaN with NaN.
    pub fn same(self, other: Num) -> bool {
        self.ty() == other.ty()
            && match (self, other) {
                (Num::Float(x, _), Num::Float(y, _)) | (Num::PyFloat(x), Num::PyFloat(y)) => {
                    x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan())
                }
                (Num::Time(a, _), Num::Time(b, _)) => a == b,
                (a, b) => a.int_value() == b.int_value(),
            }
    }
}

macro_rules! numpy_op {
    ($trait:ident, $method:ident, $op:expr) => {
        impl std::ops::$trait for Num {
            type Output = Result<Num, NumError>;

            fn $method(self, other: Num) -> Result<Num, NumError> {
                self.binary(other, $op)
            }
        }
    };
}

numpy_op!(Add, add, Op::Add);
numpy_op!(Sub, sub, Op::Sub);
numpy_op!(Mul, mul, Op::Mul);
numpy_op!(Div, div, Op::Div);

impl std::ops::Neg for Num {
    type Output = Num;

    fn neg(self) -> Num {
        self.negated()
    }
}

/// An integer a time computes with, which int64 must hold.
fn int64(value: i128) -> Result<i64, NumError> {
    let ty = IntTy::I64;
    i64::try_from(value).map_err(|_| NumError::Overflow { value, ty })
}

/// Ticks of a float result: NaN is NaT, and one past int64 is refused, or
/// NaT as numpy gives it where wrapping is set.
fn float_ticks(x: f64, op: Op, ty: TimeTy) -> Result<i64, NumError> {
    const LIMIT: f64 = 9_223_372_036_854_775_808.0;
    if x.is_nan() {
        return Ok(NAT);
    }
    let fits = (-LIMIT..LIMIT).contains(&x).then_some(x as i64);
    fitted(fits, NAT, op, NumTy::Time(ty))
}

/// Ticks added, subtracted or multiplied, past int64 refused as numpy
/// refuses them, wrapping or not; `kinds` name the operands as numpy does.
fn ticks(x: i64, y: i64, op: Op, kinds: (&'static str, &'static str)) -> Result<i64, NumError> {
    let exact = match op {
        Op::Add => x.checked_add(y),
        Op::Sub => x.checked_sub(y),
        _ => x.checked_mul(y),
    };
    exact.ok_or(NumError::TimeArithmetic {
        op: op.name(),
        a: kinds.0,
        b: kinds.1,
    })
}

/// numpy's name for a time type's operand.
fn kind_of(t: TimeTy) -> &'static str {
    if t.delta { "timedelta64" } else { "datetime64" }
}

/// Attoseconds per tick, years and months at their average lengths, as
/// numpy casts durations of them; None for generic units.
fn length(ty: TimeTy) -> Option<i128> {
    const ATTOS_PER_S: i128 = 1_000_000_000_000_000_000;
    // a year of 365.2425 days, a month a twelfth of it
    let month = 2_629_746 * ATTOS_PER_S;
    ty.attos()
        .or_else(|| calendar::months(ty).map(|m| m * month))
}

/// Whether numpy refuses to put two durations in one unit: one counted in
/// years or months, the other of a fixed length.
fn nonlinear(a: TimeTy, b: TimeTy) -> bool {
    let fixed = |t: TimeTy| t.attos().is_some();
    a.delta && b.delta && fixed(a) != fixed(b) && [a, b].iter().all(|t| t.unit != TimeUnit::Generic)
}

/// Two times in the unit numpy computes them in, refusing one past int64.
fn in_common(a: i64, ta: TimeTy, b: i64, tb: TimeTy) -> Result<(i64, i64, TimeTy), NumError> {
    if nonlinear(ta, tb) {
        return Err(NumError::Nonlinear { a: ta, b: tb });
    }
    let common = TimeTy::common(ta, tb, true);
    let x = convert_ticks(a, ta, common).ok_or(NumError::TimeOverflow)?;
    let y = convert_ticks(b, tb, common).ok_or(NumError::TimeOverflow)?;
    Ok((x, y, common))
}

fn int_bytes(value: i128, ty: IntTy) -> Vec<u8> {
    value.to_le_bytes()[..(ty.bits / 8) as usize].to_vec()
}

fn float_op<F>(x: F, y: F, op: Op) -> F
where
    F: std::ops::Add<Output = F>
        + std::ops::Sub<Output = F>
        + std::ops::Mul<Output = F>
        + std::ops::Div<Output = F>,
{
    match op {
        Op::Add => x + y,
        Op::Sub => x - y,
        Op::Mul => x * y,
        Op::Div => x / y,
    }
}

fn python_int(a: i128, b: i128, op: Op) -> Result<Num, NumError> {
    let overflow = NumError::Overflow {
        value: a,
        ty: IntTy::I64,
    };
    Ok(match op {
        Op::Add => Num::PyInt(a.checked_add(b).ok_or(overflow)?),
        Op::Sub => Num::PyInt(a.checked_sub(b).ok_or(overflow)?),
        Op::Mul => Num::PyInt(a.checked_mul(b).ok_or(overflow)?),
        Op::Div if b == 0 => return Err(NumError::ZeroDivision("division by zero")),
        Op::Div => Num::PyFloat(int_ratio_to_f64(a, b)),
    })
}

/// Python's exact comparison of an int with a float.
fn exact_int_float(a: i128, y: f64) -> Option<Ordering> {
    if y.is_nan() {
        return None;
    }
    if y.is_infinite() {
        return Some(if y > 0.0 {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }
    let whole = y.floor();
    let w = whole as i128;
    Some(match a.cmp(&w) {
        Ordering::Equal if whole != y => Ordering::Less,
        other => other,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ops::{Add, Div, Mul, Sub};

    fn f32(x: f32) -> Num {
        Num::Float(x as f64, FloatTy::F32)
    }

    #[test]
    fn weak_python_numbers_take_numpy_types() {
        let out = (f32(0.1) + Num::PyFloat(0.2)).unwrap();
        assert!(matches!(out, Num::Float(_, FloatTy::F32)));
        assert_eq!(out.as_f64(), (0.1f32 + 0.2f32) as f64);
        let out = Num::Int(3, IntTy::I8).mul(Num::PyInt(2)).unwrap();
        assert!(matches!(out, Num::Int(6, IntTy::I8)));
        let out = Num::i64(3).add(Num::PyFloat(0.5)).unwrap();
        assert!(matches!(out, Num::Float(x, FloatTy::F64) if x == 3.5));
    }

    #[test]
    fn python_int_out_of_bounds() {
        let out = Num::Int(5, IntTy::I8).add(Num::PyInt(300));
        assert_eq!(
            out.unwrap_err(),
            NumError::Overflow {
                value: 300,
                ty: IntTy::I8
            }
        );
    }

    #[test]
    fn integer_true_division_is_float64() {
        let out = Num::Int(1, IntTy::I8).div(Num::Int(2, IntTy::I8)).unwrap();
        assert!(matches!(out, Num::Float(x, FloatTy::F64) if x == 0.5));
        let out = f32(1.0).div(Num::PyInt(3)).unwrap();
        assert!(matches!(out, Num::Float(_, FloatTy::F32)));
    }

    #[test]
    fn time_operands_and_float_results_past_int64_are_refused() {
        let huge = Num::ns(1, true).mul(Num::PyInt(1 << 64));
        assert!(matches!(huge, Err(NumError::Overflow { .. })));
        assert!(matches!(
            Num::ns(1, false).add(Num::PyInt(1 << 64)),
            Err(NumError::Overflow { .. })
        ));
        let far = Num::ns(1 << 62, true).mul(Num::PyFloat(4.0));
        assert!(matches!(far, Err(NumError::Wraps { op: "multiply", .. })));
        let far = Num::ns(1 << 62, true).div(Num::PyFloat(0.25));
        assert!(matches!(far, Err(NumError::Wraps { op: "divide", .. })));
        assert!(matches!(
            Num::ns(7, true).mul(Num::PyFloat(1.5)),
            Ok(Num::Time(10, _))
        ));
    }

    #[test]
    fn overflow_refused_unless_wrapping() {
        let past = || Num::Int(127, IntTy::I8).add(Num::Int(1, IntTy::I8));
        let ty = NumTy::Int(IntTy::I8);
        assert_eq!(past().unwrap_err(), NumError::Wraps { op: "add", ty });
        // numpy refuses time ticks past int64 itself, wrapping or not
        let late = || Num::ns(i64::MAX, false).add(Num::ns(1, true));
        let refused = NumError::TimeArithmetic {
            op: "add",
            a: "datetime64",
            b: "timedelta64",
        };
        assert_eq!(late().unwrap_err(), refused);
        let before = set_wrapping(true);
        assert!(matches!(past().unwrap(), Num::Int(-128, _)));
        let out = Num::Int(0, IntTy::U8).sub(Num::Int(1, IntTy::U8)).unwrap();
        assert!(matches!(out, Num::Int(255, _)));
        assert_eq!(late().unwrap_err(), refused);
        let far = Num::ns(1 << 62, true).mul(Num::PyFloat(4.0));
        assert!(matches!(far, Ok(Num::Time(NAT, _))));
        set_wrapping(before);
    }

    #[test]
    fn closing_a_block_never_opened_changes_nothing() {
        // the bindings close only blocks they opened; no Rust test opens
        // one, and the setting itself is left alone for the tests that set it
        let before = blocks().clone();
        close_wrapping(u64::MAX);
        assert_eq!(*blocks(), before);
    }

    #[test]
    fn casts_as_astype_casts() {
        let generic = TimeTy {
            delta: true,
            unit: TimeUnit::Generic,
            mult: 1,
        };
        let seconds = TimeTy {
            delta: true,
            unit: TimeUnit::S,
            mult: 1,
        };
        // np.timedelta64(3).astype("m8[s]") keeps the count
        assert_eq!(convert_ticks(3, generic, seconds), Some(3));
        // np.float64(1e19).astype(np.uint64), past an int64
        assert_eq!(float_to_int(1e19, IntTy::U64), 10_000_000_000_000_000_000);
        // but int64's minimum as an int64, and NaN's as a uint64
        assert_eq!(float_to_int(1e19, IntTy::I64), i64::MIN as i128);
        assert_eq!(float_to_int(f64::NAN, IntTy::U64), 1 << 63);
        assert_eq!(Num::f64(1.0).ns_ticks(), None);
        let us = TimeTy {
            unit: TimeUnit::Us,
            ..seconds
        };
        assert_eq!(Num::Time(5, us).ns_ticks(), Some(5000));
        assert_eq!(Num::i64(7).ns_ticks(), Some(7));
        assert!(matches!(Num::f64(2.7).cast(NumTy::Bool), Num::Bool(true)));
        assert!(matches!(Num::f64(0.0).cast(NumTy::Bool), Num::Bool(false)));
        assert!(matches!(Num::f64(-2.7).cast(NumTy::PyInt), Num::PyInt(-2)));
        assert!(matches!(Num::ns(5, true).cast(NumTy::PyInt), Num::PyInt(5)));
        assert!(matches!(
            Num::Int(7, IntTy::I8).cast(NumTy::PyInt),
            Num::PyInt(7)
        ));
    }

    #[test]
    fn negatives_and_zeros_keep_their_type() {
        assert!(matches!(-Num::PyFloat(2.0), Num::PyFloat(x) if x == -2.0));
        assert!(matches!(Num::Bool(true).zero(), Num::Bool(false)));
        assert!(matches!(Num::PyFloat(-2.5).abs(), Num::PyFloat(x) if x == 2.5));
        // np.abs(np.int8(-3)) and np.abs(np.timedelta64(-5, "ns"))
        assert!(matches!(
            Num::Int(-3, IntTy::I8).abs(),
            Num::Int(3, IntTy::I8)
        ));
        assert!(matches!(Num::ns(-5, true).abs(), Num::Time(5, t) if t.delta));
    }

    #[test]
    fn times_numpy_has_no_loop_for_are_refused() {
        // an instant divided or scaled, or a number over a duration
        let refused = |out: Result<Num, NumError>| matches!(out, Err(NumError::Types { .. }));
        let (instant, duration) = (Num::ns(6, false), Num::ns(2, true));
        assert!(refused(instant.div(Num::ns(2, false))));
        assert!(refused(instant.div(duration)));
        assert!(refused(duration.div(instant)));
        assert!(refused(instant.mul(Num::PyInt(2))));
        assert!(refused(Num::PyInt(2).mul(instant)));
        assert!(refused(instant.div(Num::PyFloat(1.5))));
        assert!(refused(Num::PyFloat(1.5).div(duration)));
    }

    #[test]
    fn months_and_a_fixed_instant_do_not_add() {
        let months = TimeTy {
            delta: true,
            unit: TimeUnit::M,
            mult: 1,
        };
        let seconds = TimeTy {
            delta: false,
            unit: TimeUnit::S,
            mult: 1,
        };
        // np.timedelta64(2, "M") + np.datetime64(1, "s") names input 0
        let refused = NumError::Cast {
            op: "add",
            input: 0,
            from: months,
            to: seconds.with_delta(true),
        };
        assert_eq!(
            Num::Time(2, months).add(Num::Time(1, seconds)).unwrap_err(),
            refused
        );
        let error = crate::error::Error::from(refused);
        assert_eq!(error.kind, crate::error::Kind::Type);
        assert_eq!(
            format!("{:?}", error.args),
            format!(
                "{:?}",
                [
                    crate::error::Arg::Str("add".into()),
                    crate::error::Arg::Int(0),
                    crate::error::Arg::DType(DType::Time(months)),
                    crate::error::Arg::DType(DType::Time(seconds.with_delta(true))),
                ]
            )
        );
    }

    #[test]
    fn nat_scales_to_nat() {
        // NaT times an int or a float, and divided by either, is NaT
        let nat = Num::ns(NAT, true);
        for out in [
            nat.mul(Num::PyInt(3)),
            nat.mul(Num::PyFloat(1.5)),
            nat.div(Num::PyInt(2)),
            nat.div(Num::PyFloat(1.5)),
            Num::ns(6, true).div(Num::i64(0)),
        ] {
            assert!(out.unwrap().is_null());
        }
    }

    #[test]
    fn ints_compare_with_infinities() {
        assert_eq!(
            Num::i64(3).compare(Num::f64(f64::INFINITY)),
            Some(Ordering::Less)
        );
        assert_eq!(
            Num::i64(3).compare(Num::f64(f64::NEG_INFINITY)),
            Some(Ordering::Greater)
        );
    }

    #[test]
    fn time_arithmetic() {
        let s = TimeTy {
            delta: false,
            unit: TimeUnit::S,
            mult: 1,
        };
        let ms = TimeTy {
            delta: true,
            unit: TimeUnit::Ms,
            mult: 1,
        };
        let out = Num::Time(5, s).add(Num::Time(3, ms)).unwrap();
        assert!(matches!(out, Num::Time(5003, t) if !t.delta && t.unit == TimeUnit::Ms));
        let out = Num::ns(7, true).mul(Num::PyFloat(1.5)).unwrap();
        assert!(matches!(out, Num::Time(10, _)));
        let out = Num::ns(-7, true).div(Num::PyInt(2)).unwrap();
        assert!(matches!(out, Num::Time(-3, _)));
        let out = Num::ns(9, false).sub(Num::ns(4, false)).unwrap();
        assert!(matches!(out, Num::Time(5, t) if t.delta));
        let out = Num::ns(9, true).div(Num::ns(4, true)).unwrap();
        assert!(matches!(out, Num::Float(x, _) if x == 2.25));
        assert!(Num::ns(NAT, false).add(Num::ns(1, true)).unwrap().is_null());
    }

    #[test]
    fn coarser_units_floor() {
        let ns = TimeTy::ns(false);
        let us = TimeTy {
            unit: TimeUnit::Us,
            ..ns
        };
        assert_eq!(convert_ticks(-1500, ns, us), Some(-2));
        assert_eq!(convert_ticks(1500, ns, us), Some(1));
        assert_eq!(convert_ticks(2, us, ns), Some(2000));
        // NaT stays NaT in any unit
        assert_eq!(convert_ticks(NAT, ns, us), Some(NAT));
        assert_eq!(convert_ticks(NAT, us, ns), Some(NAT));
    }

    #[test]
    fn finer_units_past_int64_are_refused() {
        let s = TimeTy {
            unit: TimeUnit::S,
            ..TimeTy::ns(false)
        };
        let (big, five) = (Num::Time(1 << 62, s), Num::ns(5, false));
        assert_eq!(convert_ticks(1 << 62, s, TimeTy::ns(false)), None);
        assert_eq!(
            convert_ticks(9_223_372_036, s, TimeTy::ns(false)),
            Some(9_223_372_036_000_000_000)
        );
        assert_eq!(big.try_compare(five), Err(NumError::TimeOverflow));
        assert_eq!(big.compare(five), None);
        assert_eq!(big.sub(five).unwrap_err(), NumError::TimeOverflow);
        // a time past i128 in the finer unit is refused, not wrapped
        let w = TimeTy {
            unit: TimeUnit::W,
            ..s
        };
        let attos = TimeTy {
            unit: TimeUnit::As,
            ..s
        };
        assert_eq!(convert_ticks(i64::MAX, w, attos), None);
    }

    #[test]
    fn comparisons() {
        assert!(Num::Int(3, IntTy::I8).lt(Num::PyInt(300)));
        assert!(Num::Int(u64::MAX as i128, IntTy::U64).gt(Num::i64(-1)));
        assert!(!Num::f64(f64::NAN).lt(Num::f64(1.0)));
        assert!(Num::PyInt((1 << 53) + 1).gt(Num::PyFloat((1u64 << 53) as f64)));
        assert!(!Num::ns(NAT, false).lt(Num::ns(0, false)));
    }

    #[test]
    fn casts() {
        assert!(matches!(
            Num::f64(1e300).cast(NumTy::Int(IntTy::I8)),
            Num::Int(0, _)
        ));
        assert!(
            matches!(Num::f64(f64::NAN).cast(NumTy::I64), Num::Int(v, _) if v == i64::MIN as i128)
        );
        assert!(matches!(
            Num::f64(300.7).cast(NumTy::Int(IntTy::U8)),
            Num::Int(44, _)
        ));
        assert!(matches!(Num::f64(-1.5).cast(NumTy::I64), Num::Int(-1, _)));
    }

    #[test]
    fn hashed_bytes() {
        assert_eq!(Num::PyInt(1).array_bytes().unwrap().0, "<i8");
        assert_eq!(Num::PyInt(1 << 63).array_bytes().unwrap().0, "<u8");
        assert!(Num::PyInt(1 << 64).array_bytes().is_none());
        assert_eq!(
            f32(1.0).array_bytes().unwrap(),
            ("<f4".into(), 1f32.to_le_bytes().to_vec())
        );
    }
}
