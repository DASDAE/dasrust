//! numpy dtypes: how they are spelled, how wide they are, and how they promote.

use std::fmt;
use std::sync::Arc;

use crate::values::exact::gcd;

/// A datetime64 or timedelta64 unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TimeUnit {
    Y,
    M,
    W,
    D,
    H,
    Min,
    S,
    Ms,
    Us,
    Ns,
    Ps,
    Fs,
    As,
    Generic,
}

const UNITS: [(TimeUnit, &str); 14] = [
    (TimeUnit::Y, "Y"),
    (TimeUnit::M, "M"),
    (TimeUnit::W, "W"),
    (TimeUnit::D, "D"),
    (TimeUnit::H, "h"),
    (TimeUnit::Min, "m"),
    (TimeUnit::S, "s"),
    (TimeUnit::Ms, "ms"),
    (TimeUnit::Us, "us"),
    (TimeUnit::Ns, "ns"),
    (TimeUnit::Ps, "ps"),
    (TimeUnit::Fs, "fs"),
    (TimeUnit::As, "as"),
    (TimeUnit::Generic, "generic"),
];

impl TimeUnit {
    /// The unit's numpy code, as in `datetime64[ms]`.
    pub fn code(self) -> &'static str {
        UNITS
            .iter()
            .find(|(u, _)| *u == self)
            .map(|(_, c)| *c)
            .unwrap_or("generic")
    }

    pub fn parse(code: &str) -> Option<TimeUnit> {
        UNITS.iter().find(|(_, c)| *c == code).map(|(u, _)| *u)
    }

    /// Attoseconds in one unit, for units of fixed length.
    pub fn attos(self) -> Option<i128> {
        const S: i128 = 1_000_000_000_000_000_000;
        Some(match self {
            TimeUnit::W => 7 * 86_400 * S,
            TimeUnit::D => 86_400 * S,
            TimeUnit::H => 3_600 * S,
            TimeUnit::Min => 60 * S,
            TimeUnit::S => S,
            TimeUnit::Ms => S / 1_000,
            TimeUnit::Us => S / 1_000_000,
            TimeUnit::Ns => S / 1_000_000_000,
            TimeUnit::Ps => 1_000_000,
            TimeUnit::Fs => 1_000,
            TimeUnit::As => 1,
            TimeUnit::Y | TimeUnit::M | TimeUnit::Generic => return None,
        })
    }
}

/// A numpy integer type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IntTy {
    pub bits: u8,
    pub signed: bool,
}

impl IntTy {
    pub const I8: IntTy = IntTy {
        bits: 8,
        signed: true,
    };
    pub const I16: IntTy = IntTy {
        bits: 16,
        signed: true,
    };
    pub const I32: IntTy = IntTy {
        bits: 32,
        signed: true,
    };
    pub const I64: IntTy = IntTy {
        bits: 64,
        signed: true,
    };
    pub const U8: IntTy = IntTy {
        bits: 8,
        signed: false,
    };
    pub const U16: IntTy = IntTy {
        bits: 16,
        signed: false,
    };
    pub const U32: IntTy = IntTy {
        bits: 32,
        signed: false,
    };
    pub const U64: IntTy = IntTy {
        bits: 64,
        signed: false,
    };

    pub fn min(self) -> i128 {
        if self.signed {
            -(1i128 << (self.bits - 1))
        } else {
            0
        }
    }

    pub fn max(self) -> i128 {
        if self.signed {
            (1i128 << (self.bits - 1)) - 1
        } else {
            (1i128 << self.bits) - 1
        }
    }

    pub fn holds(self, value: i128) -> bool {
        self.min() <= value && value <= self.max()
    }

    /// The value wrapped into this type, as a numpy cast wraps it.
    pub fn wrap(self, value: i128) -> i128 {
        let modulus = 1i128 << self.bits;
        let low = value.rem_euclid(modulus);
        if self.signed && low > self.max() {
            low - modulus
        } else {
            low
        }
    }
}

/// A numpy float type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloatTy {
    F32,
    F64,
}

impl FloatTy {
    /// Mantissa bits, as `np.finfo(..).nmant`.
    pub fn nmant(self) -> u32 {
        match self {
            FloatTy::F32 => 23,
            FloatTy::F64 => 52,
        }
    }

    /// The value rounded to this width.
    pub fn round(self, value: f64) -> f64 {
        match self {
            FloatTy::F32 => value as f32 as f64,
            FloatTy::F64 => value,
        }
    }
}

/// A datetime64 (`delta == false`) or timedelta64 type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TimeTy {
    pub delta: bool,
    pub unit: TimeUnit,
    pub mult: u32,
}

impl TimeTy {
    pub fn ns(delta: bool) -> TimeTy {
        TimeTy {
            delta,
            unit: TimeUnit::Ns,
            mult: 1,
        }
    }

    /// The same unit, as the other kind.
    pub fn with_delta(self, delta: bool) -> TimeTy {
        TimeTy { delta, ..self }
    }

    /// Attoseconds per tick, for fixed-length units.
    pub fn attos(self) -> Option<i128> {
        self.unit.attos().map(|x| x * self.mult as i128)
    }

    /// Nanoseconds per tick, where that is a whole number (`_tick_scale`).
    pub fn tick_scale(self) -> Option<i64> {
        let attos = self.attos()?;
        let per = 1_000_000_000i128;
        if attos % per != 0 {
            return None;
        }
        i64::try_from(attos / per).ok()
    }

    /// The unit as numpy prints it in brackets (`[ns]`, `[2s]`).
    pub fn unit_text(self) -> String {
        if self.unit == TimeUnit::Generic {
            return String::new();
        }
        if self.mult == 1 {
            format!("[{}]", self.unit.code())
        } else {
            format!("[{}{}]", self.mult, self.unit.code())
        }
    }

    /// The common type numpy computes two time types in: the finer unit,
    /// with the greatest common divisor of both ticks.
    pub fn common(a: TimeTy, b: TimeTy, delta: bool) -> TimeTy {
        if a.unit == TimeUnit::Generic {
            return b.with_delta(delta);
        }
        if b.unit == TimeUnit::Generic || (a.unit, a.mult) == (b.unit, b.mult) {
            return a.with_delta(delta);
        }
        match (a.attos(), b.attos()) {
            (Some(x), Some(y)) => {
                let fine = if a.unit >= b.unit { a.unit } else { b.unit };
                let base = fine.attos().unwrap_or(1);
                let g = gcd(x, y);
                let mult = if g % base == 0 { (g / base) as u32 } else { 1 };
                TimeTy {
                    delta,
                    unit: fine,
                    mult,
                }
            }
            // a year is twelve months, and against a unit of fixed length
            // numpy counts a year or a month as a week of that unit
            _ => {
                let unit = if a.unit >= b.unit { a.unit } else { b.unit };
                let ticks = |t: TimeTy| -> i128 {
                    let per = match (t.unit, unit.attos()) {
                        (TimeUnit::Y, None) if unit == TimeUnit::M => 12,
                        (TimeUnit::Y | TimeUnit::M, Some(x)) => {
                            TimeUnit::W.attos().map_or(1, |w| w / x)
                        }
                        _ => 1,
                    };
                    t.mult as i128 * per
                };
                TimeTy {
                    delta,
                    unit,
                    mult: gcd(ticks(a), ticks(b)) as u32,
                }
            }
        }
    }
}

/// A dtype numpy can describe but the engine only stores.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Opaque {
    /// `dtype.str`, or the JSON text of `dtype.descr` for a record.
    pub descr: Arc<str>,
    /// `str(dtype)`.
    pub name: Arc<str>,
    pub itemsize: usize,
    /// numpy's kind character.
    pub kind: char,
}

/// A numpy dtype, with byte order kept apart (see `Store`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    Bool,
    Int(IntTy),
    Float(FloatTy),
    Time(TimeTy),
    /// numpy's `<U{chars}`, UCS4.
    Str(usize),
    Opaque(Opaque),
}

/// The scalar types numbers take: a numpy scalar's dtype, or a Python one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NumTy {
    Bool,
    Int(IntTy),
    Float(FloatTy),
    Time(TimeTy),
    /// A Python int: weak under NEP 50.
    PyInt,
    /// A Python float: weak under NEP 50.
    PyFloat,
}

impl NumTy {
    pub const I64: NumTy = NumTy::Int(IntTy::I64);
    pub const F64: NumTy = NumTy::Float(FloatTy::F64);

    /// The dtype a value of this type has as an array (`np.asarray(x).dtype`).
    pub fn dtype(self) -> DType {
        match self {
            NumTy::Bool => DType::Bool,
            NumTy::Int(t) => DType::Int(t),
            NumTy::Float(t) => DType::Float(t),
            NumTy::Time(t) => DType::Time(t),
            NumTy::PyInt => DType::Int(IntTy::I64),
            NumTy::PyFloat => DType::Float(FloatTy::F64),
        }
    }

    /// The type a binary arithmetic operation computes in, under NEP 50.
    /// Two Python numbers compute as Python does.
    pub fn promote(a: NumTy, b: NumTy) -> Option<NumTy> {
        use NumTy::*;
        Some(match (a, b) {
            (PyInt, PyInt) => PyInt,
            (PyFloat, PyInt) | (PyInt, PyFloat) | (PyFloat, PyFloat) => PyFloat,
            (PyInt, x) | (x, PyInt) => match x {
                Bool => NumTy::I64,
                other => other,
            },
            (PyFloat, x) | (x, PyFloat) => match x {
                Bool | Int(_) => NumTy::F64,
                Time(t) if t.delta => x,
                Time(_) => return None,
                other => other,
            },
            (x, y) => match DType::promote(&x.dtype(), &y.dtype())? {
                DType::Bool => Bool,
                DType::Int(t) => Int(t),
                DType::Float(t) => Float(t),
                DType::Time(t) => Time(t),
                _ => return None,
            },
        })
    }
}

/// A plain number type: the numpy dtypes h5py maps numbers to, and those
/// the engine converts samples between.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Prim {
    Bool,
    Int(IntTy),
    Float(FloatTy),
}

impl Prim {
    pub fn of(dtype: &DType) -> Option<Prim> {
        Some(match dtype {
            DType::Bool => Prim::Bool,
            DType::Int(t) => Prim::Int(*t),
            DType::Float(t) => Prim::Float(*t),
            _ => return None,
        })
    }

    pub fn size(self) -> usize {
        self.dtype().itemsize()
    }

    pub fn dtype(self) -> DType {
        match self {
            Prim::Bool => DType::Bool,
            Prim::Int(t) => DType::Int(t),
            Prim::Float(t) => DType::Float(t),
        }
    }
}

impl DType {
    pub const I64: DType = DType::Int(IntTy::I64);
    pub const F64: DType = DType::Float(FloatTy::F64);

    pub fn ns(delta: bool) -> DType {
        DType::Time(TimeTy::ns(delta))
    }

    /// Read a dtype from its `dtype.str`, with whether it is big-endian.
    pub fn parse(descr: &str) -> Option<(DType, bool)> {
        let mut chars = descr.chars();
        let order = chars.next()?;
        let big = order == '>';
        if !matches!(order, '<' | '>' | '|' | '=') {
            return None;
        }
        let rest = &descr[1..];
        let kind = rest.chars().next()?;
        let tail = rest.get(1..)?;
        let dtype = match kind {
            'b' if tail == "1" => DType::Bool,
            'i' | 'u' => {
                let bytes: u8 = tail.parse().ok()?;
                if !matches!(bytes, 1 | 2 | 4 | 8) {
                    return None;
                }
                DType::Int(IntTy {
                    bits: bytes * 8,
                    signed: kind == 'i',
                })
            }
            'f' if tail == "4" => DType::Float(FloatTy::F32),
            'f' if tail == "8" => DType::Float(FloatTy::F64),
            'M' | 'm' => {
                let inner = tail.strip_prefix('8')?;
                let (unit, mult) = if inner.is_empty() {
                    (TimeUnit::Generic, 1)
                } else {
                    let inner = inner.strip_prefix('[')?.strip_suffix(']')?;
                    let split = inner
                        .find(|c: char| !c.is_ascii_digit())
                        .unwrap_or(inner.len());
                    let mult = if split == 0 {
                        1
                    } else {
                        inner[..split].parse().ok()?
                    };
                    (TimeUnit::parse(&inner[split..])?, mult)
                };
                DType::Time(TimeTy {
                    delta: kind == 'm',
                    unit,
                    mult,
                })
            }
            'U' => DType::Str(tail.parse().ok()?),
            _ => return None,
        };
        Some((dtype, big))
    }

    /// The dtype `str(np.dtype(..))` names, or a `dtype.str` reads as.
    pub fn named(name: &str) -> Option<DType> {
        if let Some((dtype, _)) = DType::parse(name) {
            return Some(dtype);
        }
        let descr = |kind: &str, rest: &str| DType::parse(&format!("<{kind}{rest}")).map(|x| x.0);
        if let Some(unit) = name.strip_prefix("datetime64") {
            return descr("M8", unit);
        }
        if let Some(unit) = name.strip_prefix("timedelta64") {
            return descr("m8", unit);
        }
        let bytes = |bits: &str| bits.parse::<u8>().ok().map(|b| (b / 8).to_string());
        match name {
            "bool" => Some(DType::Bool),
            _ => {
                if let Some(bits) = name.strip_prefix("float") {
                    descr("f", &bytes(bits)?)
                } else if let Some(bits) = name.strip_prefix("uint") {
                    descr("u", &bytes(bits)?)
                } else if let Some(bits) = name.strip_prefix("int") {
                    descr("i", &bytes(bits)?)
                } else {
                    None
                }
            }
        }
    }

    /// numpy's kind character.
    pub fn kind(&self) -> char {
        match self {
            DType::Bool => 'b',
            DType::Int(t) => {
                if t.signed {
                    'i'
                } else {
                    'u'
                }
            }
            DType::Float(_) => 'f',
            DType::Time(t) => {
                if t.delta {
                    'm'
                } else {
                    'M'
                }
            }
            DType::Str(_) => 'U',
            DType::Opaque(o) => o.kind,
        }
    }

    pub fn itemsize(&self) -> usize {
        match self {
            DType::Bool => 1,
            DType::Int(t) => (t.bits / 8) as usize,
            DType::Float(FloatTy::F32) => 4,
            DType::Float(FloatTy::F64) | DType::Time(_) => 8,
            DType::Str(n) => 4 * n,
            DType::Opaque(o) => o.itemsize,
        }
    }

    /// `dtype.str` in the given byte order.
    pub fn descr(&self, big_endian: bool) -> String {
        let order = if self.itemsize() <= 1 && !matches!(self, DType::Str(_)) {
            '|'
        } else if big_endian {
            '>'
        } else {
            '<'
        };
        match self {
            DType::Bool => "|b1".into(),
            DType::Int(t) => format!("{order}{}{}", self.kind(), t.bits / 8),
            DType::Float(_) => format!("{order}f{}", self.itemsize()),
            DType::Time(t) => format!("{order}{}8{}", self.kind(), t.unit_text()),
            DType::Str(n) => format!("{order}U{n}"),
            DType::Opaque(o) => o.descr.to_string(),
        }
    }

    /// The kind of number a scalar of this dtype is, if any.
    pub fn num_ty(&self) -> Option<NumTy> {
        Some(match self {
            DType::Bool => NumTy::Bool,
            DType::Int(t) => NumTy::Int(*t),
            DType::Float(t) => NumTy::Float(*t),
            DType::Time(t) => NumTy::Time(*t),
            _ => return None,
        })
    }

    pub fn is_time(&self) -> bool {
        matches!(self, DType::Time(_))
    }

    pub fn is_int(&self) -> bool {
        matches!(self, DType::Int(_))
    }

    pub fn is_float(&self) -> bool {
        matches!(self, DType::Float(_))
    }

    /// The ticks an exact grid of this dtype counts in: nanoseconds per tick
    /// for time, 1 for integers (`_tick_scale`).
    pub fn tick_scale(&self) -> Option<i64> {
        match self {
            DType::Int(_) => Some(1),
            DType::Time(t) => t.tick_scale(),
            _ => None,
        }
    }

    /// `np.result_type` of two array dtypes.
    pub fn promote(a: &DType, b: &DType) -> Option<DType> {
        use DType::*;
        Some(match (a, b) {
            (Opaque(x), _) if x.kind == 'O' => Opaque(x.clone()),
            (_, Opaque(x)) if x.kind == 'O' => Opaque(x.clone()),
            (Bool, Bool) => Bool,
            (Bool, x) | (x, Bool) if matches!(x, Int(_) | Float(_)) => x.clone(),
            (Int(x), Int(y)) => promote_ints(*x, *y).map_or(Float(FloatTy::F64), Int),
            (Int(i), Float(f)) | (Float(f), Int(i)) => Float(match f {
                FloatTy::F64 => FloatTy::F64,
                FloatTy::F32 if i.bits <= 16 => FloatTy::F32,
                FloatTy::F32 => FloatTy::F64,
            }),
            (Float(x), Float(y)) => Float(if *x == FloatTy::F64 || *y == FloatTy::F64 {
                FloatTy::F64
            } else {
                FloatTy::F32
            }),
            (Time(x), Time(y)) => Time(TimeTy::common(*x, *y, x.delta && y.delta)),
            // a duration meets every whole number but a uint64
            (Time(x), Int(i)) | (Int(i), Time(x)) if x.delta && *i != IntTy::U64 => Time(*x),
            (Time(x), Bool) | (Bool, Time(x)) if x.delta => Time(*x),
            (Str(x), Str(y)) => Str(*x.max(y)),
            _ => return None,
        })
    }

    /// `np.result_type` of several dtypes. numpy promotes them as a whole:
    /// the integers (and booleans) each meet what the rest promote to, not
    /// one another first, so int16, uint16 and float32 give float32 where
    /// promoting them in turn gives float64.
    pub fn promote_all<'a>(dtypes: impl IntoIterator<Item = &'a DType>) -> Option<DType> {
        let (ints, rest): (Vec<&DType>, Vec<&DType>) = dtypes
            .into_iter()
            .partition(|d| matches!(d, DType::Bool | DType::Int(_)));
        if let Some(object) = rest.iter().find(|d| d.kind() == 'O') {
            return Some((*object).clone());
        }
        let fold = |from: DType, all: &[&DType]| {
            all.iter().try_fold(from, |acc, x| DType::promote(&acc, x))
        };
        match rest.split_first() {
            Some((first, others)) => fold(fold((*first).clone(), others)?, &ints),
            None => fold((*ints.first()?).clone(), &ints[1..]),
        }
    }
}

/// The integer type two integer types promote to, or None for float64.
fn promote_ints(a: IntTy, b: IntTy) -> Option<IntTy> {
    if a.signed == b.signed {
        return Some(IntTy {
            bits: a.bits.max(b.bits),
            signed: a.signed,
        });
    }
    let (signed, unsigned) = if a.signed { (a, b) } else { (b, a) };
    if signed.bits > unsigned.bits {
        return Some(signed);
    }
    let bits = unsigned.bits * 2;
    (bits <= 64).then_some(IntTy { bits, signed: true })
}

impl fmt::Display for DType {
    /// `str(np.dtype(..))`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DType::Bool => write!(f, "bool"),
            DType::Int(t) => write!(f, "{}int{}", if t.signed { "" } else { "u" }, t.bits),
            DType::Float(FloatTy::F32) => write!(f, "float32"),
            DType::Float(FloatTy::F64) => write!(f, "float64"),
            DType::Time(t) => {
                write!(
                    f,
                    "{}64{}",
                    if t.delta { "timedelta" } else { "datetime" },
                    t.unit_text()
                )
            }
            DType::Str(n) => write!(f, "<U{n}"),
            DType::Opaque(o) => write!(f, "{}", o.name),
        }
    }
}

/// A dtype with the byte order a coordinate states it in; dascore keeps a
/// stored array's order (`>f8`) where the dtype comes from the array.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CoordDType {
    pub dtype: DType,
    pub big_endian: bool,
}

impl CoordDType {
    pub fn native(dtype: DType) -> CoordDType {
        CoordDType {
            dtype,
            big_endian: false,
        }
    }

    /// `str(np.dtype(..))`.
    pub fn name(&self) -> String {
        let swapped = self.big_endian && self.dtype.itemsize() > 1;
        if swapped || matches!(self.dtype, DType::Str(_)) {
            self.dtype.descr(self.big_endian)
        } else {
            self.dtype.to_string()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(descr: &str) -> DType {
        DType::parse(descr).unwrap().0
    }

    #[test]
    fn descr_round_trips() {
        for descr in [
            "|b1",
            "|i1",
            "<i2",
            ">i4",
            "<u8",
            "<f4",
            ">f8",
            "<M8[ns]",
            "<m8[10ms]",
            "<M8",
            "<U5",
        ] {
            let (dtype, big) = DType::parse(descr).unwrap();
            assert_eq!(dtype.descr(big), descr, "{descr}");
        }
    }

    #[test]
    fn names_read_back() {
        for descr in [
            "|b1",
            "|i1",
            "<i2",
            "<u8",
            "<f4",
            "<f8",
            "<M8[ns]",
            "<m8[10ms]",
            "<M8",
        ] {
            let dtype = d(descr);
            assert_eq!(DType::named(&dtype.to_string()), Some(dtype), "{descr}");
        }
        assert_eq!(DType::named(">f8"), Some(DType::F64));
        assert_eq!(DType::named("float128"), None);
        assert_eq!(DType::named("object"), None);
    }

    #[test]
    fn names_are_numpys() {
        assert_eq!(d("<i8").to_string(), "int64");
        assert_eq!(d("|u1").to_string(), "uint8");
        assert_eq!(d("<f4").to_string(), "float32");
        assert_eq!(d("<M8[ns]").to_string(), "datetime64[ns]");
        assert_eq!(d("<m8[10ms]").to_string(), "timedelta64[10ms]");
        assert_eq!(d("<M8").to_string(), "datetime64");
        assert_eq!(d("<U5").to_string(), "<U5");
        // str(np.dtype(..)) of either byte order; a byte has none
        for (descr, name) in [
            (">f8", ">f8"),
            ("<f8", "float64"),
            (">i1", "int8"),
            (">M8[ns]", ">M8[ns]"),
            (">U5", ">U5"),
        ] {
            let (dtype, big_endian) = DType::parse(descr).unwrap();
            assert_eq!(CoordDType { dtype, big_endian }.name(), name, "{descr}");
        }
    }

    #[test]
    fn kinds() {
        assert!(d("<f4").is_float() && !d("<i8").is_float() && !d("<M8[ns]").is_float());
    }

    #[test]
    fn promotion_follows_numpy() {
        let cases = [
            ("<u8", "<i8", "<f8"),
            ("|u1", "|i1", "<i2"),
            ("<u4", "<i8", "<i8"),
            ("<i2", "<f4", "<f4"),
            ("<i4", "<f4", "<f8"),
            ("<f4", "<f8", "<f8"),
            ("<m8[10ms]", "<m8[s]", "<m8[10ms]"),
            ("<m8[3s]", "<m8[2s]", "<m8[s]"),
            ("<M8[s]", "<M8[D]", "<M8[s]"),
            ("<M8[ms]", "<m8[ms]", "<M8[ms]"),
            ("<M8[2M]", "<M8[M]", "<M8[M]"),
            ("<M8[3Y]", "<M8[8M]", "<M8[4M]"),
            ("<M8[2Y]", "<M8[3Y]", "<M8[Y]"),
            ("<M8[2M]", "<M8[4D]", "<M8[2D]"),
            ("<M8[M]", "<M8[2D]", "<M8[D]"),
            ("<M8[3M]", "<M8[6h]", "<M8[6h]"),
            ("<m8[s]", "|b1", "<m8[s]"),
            ("<m8[s]", "<u4", "<m8[s]"),
        ];
        for (a, b, out) in cases {
            assert_eq!(DType::promote(&d(a), &d(b)), Some(d(out)), "{a} {b}");
        }
        for (a, b) in [("<m8[s]", "<u8"), ("<M8[s]", "|b1"), ("<m8[s]", "<f8")] {
            assert_eq!(DType::promote(&d(a), &d(b)), None, "{a} {b}");
            assert_eq!(DType::promote(&d(b), &d(a)), None, "{b} {a}");
        }
    }

    #[test]
    fn several_promote_as_numpy_promotes_them_together() {
        let all = |names: &[&str]| {
            DType::promote_all(names.iter().map(|x| d(x)).collect::<Vec<_>>().iter())
        };
        assert_eq!(all(&["<i2", "<u2", "<f4"]), Some(d("<f4")));
        assert_eq!(all(&["|u1", "|i1", "<u2"]), Some(d("<i4")));
        assert_eq!(all(&["<i4", "<f4", "<i2"]), Some(d("<f8")));
        assert_eq!(all(&["<m8[s]", "<i8"]), Some(d("<m8[s]")));
    }

    #[test]
    fn object_labels_hold_every_kind_of_label() {
        let object = DType::Opaque(Opaque {
            name: Arc::from("object"),
            descr: Arc::from("|O"),
            kind: 'O',
            itemsize: 8,
        });
        for other in [&object, &DType::I64, &DType::F64, &DType::Str(4)] {
            assert_eq!(DType::promote(&object, other), Some(object.clone()));
            assert_eq!(DType::promote(other, &object), Some(object.clone()));
        }
        assert_eq!(
            DType::promote_all([&DType::ns(false), &DType::Str(4), &object]),
            Some(object.clone())
        );
        assert_eq!(DType::promote_all([&object, &object]), Some(object));
    }

    #[test]
    fn weak_scalars_take_the_strong_type() {
        let f32 = NumTy::Float(FloatTy::F32);
        assert_eq!(NumTy::promote(f32, NumTy::PyFloat), Some(f32));
        assert_eq!(
            NumTy::promote(NumTy::Int(IntTy::I8), NumTy::PyInt),
            Some(NumTy::Int(IntTy::I8))
        );
        assert_eq!(
            NumTy::promote(NumTy::Int(IntTy::I8), NumTy::PyFloat),
            Some(NumTy::F64)
        );
        assert_eq!(
            NumTy::promote(NumTy::PyInt, NumTy::PyFloat),
            Some(NumTy::PyFloat)
        );
        // np.True_ + 1 is int64; a duration times 1.5 keeps its type, an
        // instant's has no loop
        let time = |delta| NumTy::Time(TimeTy::ns(delta));
        assert_eq!(NumTy::promote(NumTy::PyInt, NumTy::Bool), Some(NumTy::I64));
        assert_eq!(NumTy::promote(NumTy::PyFloat, time(true)), Some(time(true)));
        assert_eq!(NumTy::promote(time(false), NumTy::PyFloat), None);
    }

    #[test]
    fn strong_scalars_promote_as_their_arrays() {
        let time = |delta| NumTy::Time(TimeTy::ns(delta));
        assert_eq!(NumTy::promote(NumTy::Bool, NumTy::Bool), Some(NumTy::Bool));
        assert_eq!(NumTy::promote(time(true), time(false)), Some(time(false)));
        assert_eq!(NumTy::promote(NumTy::Bool, time(false)), None);
        assert_eq!(DType::promote(&d("|b1"), &d("|b1")), Some(d("|b1")));
        assert_eq!(DType::promote(&d("<U3"), &d("<U5")), Some(d("<U5")));
        // np.result_type of a generic duration and seconds is seconds
        assert_eq!(DType::promote(&d("<m8"), &d("<m8[s]")), Some(d("<m8[s]")));
    }

    #[test]
    fn units_of_fixed_length() {
        assert_eq!(
            TimeUnit::Min.attos(),
            Some(60 * TimeUnit::S.attos().unwrap())
        );
        assert_eq!(TimeUnit::Fs.attos(), Some(1_000));
        assert_eq!(TimeUnit::M.attos(), None);
    }

    #[test]
    fn integers_of_other_widths_do_not_parse() {
        assert_eq!(DType::parse("<i3"), None);
        assert_eq!(DType::parse("<u16"), None);
    }

    #[test]
    fn int_wrapping() {
        assert_eq!(IntTy::I8.wrap(128), -128);
        assert_eq!(IntTy::U8.wrap(300), 44);
        assert_eq!(IntTy::U8.wrap(-1), 255);
    }

    #[test]
    fn tick_scale() {
        assert_eq!(d("<i4").tick_scale(), Some(1));
        assert_eq!(d("<M8[ns]").tick_scale(), Some(1));
        assert_eq!(d("<M8[us]").tick_scale(), Some(1000));
        assert_eq!(d("<M8[D]").tick_scale(), Some(86_400_000_000_000));
        assert_eq!(d("<M8[M]").tick_scale(), None);
        assert_eq!(d("<M8[ps]").tick_scale(), None);
        assert_eq!(d("<f8").tick_scale(), None);
    }
}
