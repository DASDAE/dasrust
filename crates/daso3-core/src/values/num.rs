//! Scalars as numpy and Python hold them: each number keeps its type, and
//! arithmetic between them follows numpy's promotion under NEP 50 (numpy
//! scalars are strong, Python ints and floats weak).

use std::cmp::Ordering;

use super::dtype::{DType, FloatTy, IntTy, NumTy, TimeTy, TimeUnit};
use super::exact::{floor_div, int_ratio_to_f64};

/// The integer numpy stores NaT as.
pub const NAT: i64 = i64::MIN;

thread_local! {
    static NUMPY_WARNINGS: std::cell::RefCell<Vec<&'static str>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The RuntimeWarnings numpy's scalar arithmetic would have issued.
pub fn take_numpy_warnings() -> Vec<&'static str> {
    NUMPY_WARNINGS.with(|w| std::mem::take(&mut *w.borrow_mut()))
}

thread_local! {
    static QUIET: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Run `f` as numpy runs array arithmetic under `np.errstate(all="ignore")`,
/// or as array (not scalar) arithmetic: no scalar warnings.
pub fn quietly<T>(f: impl FnOnce() -> T) -> T {
    QUIET.with(|q| q.set(q.get() + 1));
    let out = f();
    QUIET.with(|q| q.set(q.get() - 1));
    out
}

/// Put back warnings taken while a computation ran quietly.
pub fn push_numpy_warnings(messages: Vec<&'static str>) {
    NUMPY_WARNINGS.with(|w| w.borrow_mut().extend(messages));
}

fn numpy_warns(message: &'static str) {
    if QUIET.with(|q| q.get()) == 0 {
        NUMPY_WARNINGS.with(|w| w.borrow_mut().push(message));
    }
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
#[derive(Clone, Debug, PartialEq)]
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
}

impl Op {
    fn name(self) -> &'static str {
        match self {
            Op::Add => "add",
            Op::Sub => "subtract",
            Op::Mul => "multiply",
            Op::Div => "divide",
            Op::FloorDiv => "floor_divide",
        }
    }
}

/// Ticks of one time type in another: exact where finer, floored where
/// coarser, as numpy casts them.
pub fn convert_ticks(ticks: i64, from: TimeTy, to: TimeTy) -> i64 {
    if ticks == NAT || (from.unit, from.mult) == (to.unit, to.mult) {
        return ticks;
    }
    let (a, b) = match (from.attos(), to.attos()) {
        (Some(a), Some(b)) => (a, b),
        _ => match (from.unit, to.unit) {
            (TimeUnit::Y, TimeUnit::M) => (12 * from.mult as i128, to.mult as i128),
            (TimeUnit::M, TimeUnit::Y) => (from.mult as i128, 12 * to.mult as i128),
            (TimeUnit::Generic, _) | (_, TimeUnit::Generic) => (1, 1),
            _ => (from.mult as i128, to.mult as i128),
        },
    };
    let g = super::exact::gcd(a, b);
    let (a, b) = (a / g, b / g);
    let out = floor_div(ticks as i128 * a, b);
    IntTy::I64.wrap(out) as i64
}

/// A float to an integer type as numpy's cast does on x86: truncated, with
/// NaN and out-of-range values first becoming int64's minimum.
fn float_to_int(x: f64, ty: IntTy) -> i128 {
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
            Num::Time(t, ty) => Some(convert_ticks(t, ty, TimeTy::ns(ty.delta))),
            Num::Int(v, _) | Num::PyInt(v) => i64::try_from(v).ok(),
            _ => None,
        }
    }

    /// The value as `ty`, as `astype` casts it.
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
            NumTy::Time(t) => Num::Time(
                match self {
                    Num::Time(v, from) => convert_ticks(v, from, t),
                    Num::Float(x, _) | Num::PyFloat(x) => {
                        if x.is_nan() {
                            NAT
                        } else {
                            float_to_int(x, IntTy::I64) as i64
                        }
                    }
                    other => IntTy::I64.wrap(other.int_value().unwrap_or(0)) as i64,
                },
                t,
            ),
            NumTy::PyInt => Num::PyInt(match self {
                Num::Float(x, _) | Num::PyFloat(x) => x.trunc() as i128,
                Num::Time(v, _) => v as i128,
                other => other.int_value().unwrap_or(0),
            }),
            NumTy::PyFloat => Num::PyFloat(self.as_f64()),
        }
    }

    /// The value as an operand computed in `ty`: a Python int must fit.
    fn operand(self, ty: NumTy) -> Result<Num, NumError> {
        if let (Num::PyInt(v), NumTy::Int(t)) = (self, ty) {
            if !t.holds(v) {
                return Err(NumError::Overflow { value: v, ty: t });
            }
        }
        Ok(self.cast(ty))
    }

    pub fn floor_div(self, other: Num) -> Result<Num, NumError> {
        self.binary(other, Op::FloorDiv)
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
        if self.compare(self.zero()) == Some(Ordering::Less) {
            -self
        } else {
            self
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
            return self.time_binary(other, op).ok_or_else(refuse);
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
                let exact = match op {
                    Op::Add => x + y,
                    Op::Sub => x - y,
                    Op::Mul => x.wrapping_mul(y),
                    Op::FloorDiv if y == 0 => {
                        numpy_warns("divide by zero encountered in scalar floor_divide");
                        0
                    }
                    Op::FloorDiv => floor_div(x, y),
                    Op::Div => unreachable!("integer division is computed in floats"),
                };
                if !t.holds(exact) {
                    numpy_warns(match op {
                        Op::Add => "overflow encountered in scalar add",
                        Op::Sub => "overflow encountered in scalar subtract",
                        Op::Mul => "overflow encountered in scalar multiply",
                        _ => "overflow encountered in scalar floor_divide",
                    });
                }
                Num::Int(t.wrap(exact), t)
            }
            (Num::Float(x, FloatTy::F32), Num::Float(y, _)) => {
                let out = f64::from(float_op(x as f32, y as f32, op));
                float_warning(x, y, out, op);
                Num::Float(out, FloatTy::F32)
            }
            (Num::Float(x, t), Num::Float(y, _)) => {
                let out = float_op(x, y, op);
                float_warning(x, y, out, op);
                Num::Float(out, t)
            }
            (Num::PyFloat(x), Num::PyFloat(y)) => {
                if matches!(op, Op::Div | Op::FloorDiv) && y == 0.0 {
                    return Err(NumError::ZeroDivision("float division by zero"));
                }
                Num::PyFloat(float_op(x, y, op))
            }
            _ => return Err(refuse()),
        })
    }

    fn time_binary(self, other: Num, op: Op) -> Option<Num> {
        match (self, other) {
            (Num::Time(a, ta), Num::Time(b, tb)) => {
                // M - M and m - m are durations; M + m and M - m are datetimes
                let delta = match op {
                    Op::Add if ta.delta || tb.delta => ta.delta && tb.delta,
                    Op::Sub if ta.delta && !tb.delta => return None,
                    Op::Sub => ta.delta || !tb.delta,
                    Op::Div | Op::FloorDiv if ta.delta && tb.delta => true,
                    _ => return None,
                };
                let common = TimeTy::common(ta, tb, true);
                let (x, y) = (convert_ticks(a, ta, common), convert_ticks(b, tb, common));
                let null = x == NAT || y == NAT;
                Some(match op {
                    Op::Div => Num::f64(if null { f64::NAN } else { x as f64 / y as f64 }),
                    Op::FloorDiv => Num::i64(if null || y == 0 {
                        0
                    } else {
                        floor_div(x as i128, y as i128) as i64
                    }),
                    _ => {
                        let value = if null {
                            NAT
                        } else if op == Op::Add {
                            x.wrapping_add(y)
                        } else {
                            x.wrapping_sub(y)
                        };
                        Num::Time(value, common.with_delta(delta))
                    }
                })
            }
            (Num::Time(a, t), n) | (n, Num::Time(a, t)) => {
                let time_first = self.is_time();
                let scalar_int = n.int_value();
                match (op, scalar_int) {
                    (Op::Add, Some(v)) | (Op::Sub, Some(v)) if time_first || op == Op::Add => {
                        let v = IntTy::I64.wrap(v) as i64;
                        let value = if a == NAT {
                            NAT
                        } else if op == Op::Add {
                            a.wrapping_add(v)
                        } else {
                            a.wrapping_sub(v)
                        };
                        Some(Num::Time(value, t))
                    }
                    (Op::Mul, Some(v)) if t.delta => {
                        let v = IntTy::I64.wrap(v) as i64;
                        Some(Num::Time(if a == NAT { NAT } else { a.wrapping_mul(v) }, t))
                    }
                    (Op::Mul, None) if t.delta => {
                        let product = a as f64 * n.as_f64();
                        Some(Num::Time(
                            if a == NAT || product.is_nan() {
                                NAT
                            } else {
                                product as i64
                            },
                            t,
                        ))
                    }
                    (Op::Div, Some(v)) if t.delta && time_first => {
                        let v = IntTy::I64.wrap(v) as i64;
                        Some(Num::Time(if a == NAT || v == 0 { NAT } else { a / v }, t))
                    }
                    (Op::Div, None) if t.delta && time_first => {
                        let quotient = a as f64 / n.as_f64();
                        let bad = a == NAT || !quotient.is_finite();
                        Some(Num::Time(if bad { NAT } else { quotient as i64 }, t))
                    }
                    (Op::FloorDiv, Some(v)) if t.delta && time_first => {
                        let v = IntTy::I64.wrap(v) as i64;
                        let value = if a == NAT || v == 0 {
                            NAT
                        } else {
                            floor_div(a as i128, v as i128) as i64
                        };
                        Some(Num::Time(value, t))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// numpy's comparison of two numbers; None where either is NaN or NaT,
    /// or numpy cannot compare them.
    pub fn compare(self, other: Num) -> Option<Ordering> {
        match (self, other) {
            (Num::Time(a, ta), Num::Time(b, tb)) => {
                let common = TimeTy::common(ta, tb, true);
                let (x, y) = (convert_ticks(a, ta, common), convert_ticks(b, tb, common));
                (x != NAT && y != NAT).then(|| x.cmp(&y))
            }
            (Num::Time(a, _), n) => (a != NAT)
                .then_some(())
                .and_then(|_| Some((a as i128).cmp(&n.int_value()?))),
            (n, Num::Time(b, _)) => (b != NAT)
                .then_some(())
                .and_then(|_| Some(n.int_value()?.cmp(&(b as i128)))),
            _ => {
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
        }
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

fn int_bytes(value: i128, ty: IntTy) -> Vec<u8> {
    value.to_le_bytes()[..(ty.bits / 8) as usize].to_vec()
}

fn float_op<F>(x: F, y: F, op: Op) -> F
where
    F: std::ops::Add<Output = F>
        + std::ops::Sub<Output = F>
        + std::ops::Mul<Output = F>
        + std::ops::Div<Output = F>
        + FloorFloat,
{
    match op {
        Op::Add => x + y,
        Op::Sub => x - y,
        Op::Mul => x * y,
        Op::Div => x / y,
        Op::FloorDiv => (x / y).floor_f(),
    }
}

trait FloorFloat: Copy {
    fn floor_f(self) -> Self;
}

impl FloorFloat for f64 {
    fn floor_f(self) -> f64 {
        self.floor()
    }
}

impl FloorFloat for f32 {
    fn floor_f(self) -> f32 {
        self.floor()
    }
}

/// The RuntimeWarning numpy's scalar float arithmetic issues, if any:
/// a NaN from numbers, an infinity from finite numbers.
fn float_warning(x: f64, y: f64, out: f64, op: Op) {
    let divide = matches!(op, Op::Div | Op::FloorDiv);
    let message = if out.is_nan() && !x.is_nan() && !y.is_nan() {
        match op {
            Op::Add => "invalid value encountered in scalar add",
            Op::Sub => "invalid value encountered in scalar subtract",
            Op::Mul => "invalid value encountered in scalar multiply",
            Op::Div => "invalid value encountered in scalar divide",
            Op::FloorDiv => "invalid value encountered in scalar floor_divide",
        }
    } else if out.is_infinite() && x.is_finite() && y.is_finite() {
        match op {
            _ if divide && y == 0.0 && op == Op::Div => {
                "divide by zero encountered in scalar divide"
            }
            _ if divide && y == 0.0 => "divide by zero encountered in scalar floor_divide",
            Op::Add => "overflow encountered in scalar add",
            Op::Sub => "overflow encountered in scalar subtract",
            Op::Mul => "overflow encountered in scalar multiply",
            Op::Div => "overflow encountered in scalar divide",
            Op::FloorDiv => "overflow encountered in scalar floor_divide",
        }
    } else {
        return;
    };
    numpy_warns(message);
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
        Op::FloorDiv if b == 0 => {
            return Err(NumError::ZeroDivision("integer division or modulo by zero"));
        }
        Op::FloorDiv => Num::PyInt(floor_div(a, b)),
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
    fn integers_wrap() {
        let out = Num::Int(127, IntTy::I8)
            .add(Num::Int(1, IntTy::I8))
            .unwrap();
        assert!(matches!(out, Num::Int(-128, _)));
        let out = Num::Int(0, IntTy::U8).sub(Num::Int(1, IntTy::U8)).unwrap();
        assert!(matches!(out, Num::Int(255, _)));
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
        assert_eq!(convert_ticks(-1500, ns, us), -2);
        assert_eq!(convert_ticks(1500, ns, us), 1);
        assert_eq!(convert_ticks(2, us, ns), 2000);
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
