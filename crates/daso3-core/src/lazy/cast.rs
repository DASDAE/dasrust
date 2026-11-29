//! How a member's samples reach the output's dtype: which conversions the
//! engine makes itself, exactly as numpy's `astype` makes them, and which
//! treat every sample alike, so abutting windows may be read as one.

use crate::values::{CoordDType, FloatTy, Num, Prim};

/// Whether a conversion treats every sample alike however many it sees:
/// numeric kinds, and `np.can_cast(from, to, "same_kind")`.
pub fn smooth(from: &CoordDType, to: &CoordDType) -> bool {
    let (a, b) = (from.dtype.kind(), to.dtype.kind());
    match a {
        'b' => "biufc".contains(b),
        'i' => "ifc".contains(b),
        'u' => "iufc".contains(b),
        'f' => "fc".contains(b),
        'c' => b == 'c',
        _ => false,
    }
}

/// A dtype as the number type the engine converts, and whether it is read
/// swapped from big-endian.
fn prim_of(dtype: &CoordDType) -> Option<(Prim, bool)> {
    let prim = Prim::of(&dtype.dtype)?;
    Some((prim, dtype.big_endian && dtype.dtype.itemsize() > 1))
}

/// One sample on its way between types.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Value {
    Int(i128),
    Float(f64),
}

/// A conversion the engine makes: from one type through others to the
/// output's, each step one numpy makes the same way for every sample (no
/// float to integer, nothing to bool, nothing of time or text).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    from: (Prim, bool),
    steps: Vec<Prim>,
}

impl Plan {
    /// The conversion from `from` through `via` (where given) to `to`, or
    /// None where numpy must make it. Identical dtypes need none.
    pub fn new(from: &CoordDType, via: Option<&CoordDType>, to: &CoordDType) -> Option<Plan> {
        let start = prim_of(from)?;
        let mut steps = vec![];
        let mut at = start.0;
        for next in via.into_iter().chain([to]) {
            let (prim, big) = prim_of(next)?;
            if big || !step_is_native(at, prim) {
                return None;
            }
            steps.push(prim);
            at = prim;
        }
        Some(Plan { from: start, steps })
    }

    pub fn from_size(&self) -> usize {
        self.from.0.size()
    }

    pub fn to_size(&self) -> usize {
        self.steps.last().map_or(self.from.0.size(), |p| p.size())
    }

    /// Convert `n` samples `src_stride` bytes apart into `dst`, `dst_stride`
    /// bytes apart.
    ///
    /// # Safety
    /// Every sample read and written lies in memory valid for it.
    pub unsafe fn run(
        &self,
        src: *const u8,
        src_stride: isize,
        dst: *mut u8,
        dst_stride: isize,
        n: usize,
    ) {
        if let ([Prim::Float(to)], (from, false)) = (&self.steps[..], self.from) {
            // SAFETY: the caller's contract.
            if unsafe { to_float(from, *to, src, src_stride, dst, dst_stride, n) } {
                return;
            }
        }
        let last = *self.steps.last().expect("a plan converts to the output");
        for i in 0..n as isize {
            // SAFETY: the caller's contract covers sample i.
            unsafe {
                let mut value = read(src.offset(i * src_stride), self.from);
                let mut at = self.from.0;
                for &step in &self.steps {
                    value = convert(value, at, step);
                    at = step;
                }
                write(dst.offset(i * dst_stride), last, value);
            }
        }
    }
}

/// One step from a native-order number to a float, in a loop of its own
/// types: `as` rounds to the nearest float, as `astype` does. False for a
/// bool, which the general loop converts.
///
/// # Safety
/// As `Plan::run`.
unsafe fn to_float(
    from: Prim,
    to: FloatTy,
    src: *const u8,
    src_stride: isize,
    dst: *mut u8,
    dst_stride: isize,
    n: usize,
) -> bool {
    macro_rules! each {
        ($s:ty, $d:ty) => {{
            for i in 0..n as isize {
                // SAFETY: the caller's contract covers sample i.
                unsafe {
                    let v = src.offset(i * src_stride).cast::<$s>().read_unaligned();
                    dst.offset(i * dst_stride)
                        .cast::<$d>()
                        .write_unaligned(v as $d);
                }
            }
            true
        }};
    }
    macro_rules! from {
        ($d:ty) => {
            match from {
                Prim::Int(t) => match (t.bits, t.signed) {
                    (8, true) => each!(i8, $d),
                    (16, true) => each!(i16, $d),
                    (32, true) => each!(i32, $d),
                    (64, true) => each!(i64, $d),
                    (8, false) => each!(u8, $d),
                    (16, false) => each!(u16, $d),
                    (32, false) => each!(u32, $d),
                    _ => each!(u64, $d),
                },
                Prim::Float(FloatTy::F32) => each!(f32, $d),
                Prim::Float(FloatTy::F64) => each!(f64, $d),
                Prim::Bool => false,
            }
        };
    }
    match to {
        FloatTy::F32 => from!(f32),
        FloatTy::F64 => from!(f64),
    }
}

/// Whether numpy makes a conversion the same way for every sample, with
/// no error its `errstate` could raise: not float to integer, nothing to
/// bool, and not float64 to float32, which overflows.
fn step_is_native(from: Prim, to: Prim) -> bool {
    match (from, to) {
        (_, Prim::Bool) => from == Prim::Bool,
        (Prim::Float(_), Prim::Int(_)) => false,
        (Prim::Float(FloatTy::F64), Prim::Float(FloatTy::F32)) => false,
        _ => true,
    }
}

/// # Safety
/// `at` holds a sample of `prim` (unaligned is fine).
unsafe fn read(at: *const u8, (prim, big): (Prim, bool)) -> Value {
    macro_rules! get {
        ($t:ty) => {{
            // SAFETY: the caller's contract.
            let v = unsafe { at.cast::<$t>().read_unaligned() };
            if big { v.swap_bytes() } else { v }
        }};
    }
    match prim {
        Prim::Bool => Value::Int((unsafe { at.read() } != 0) as i128),
        Prim::Int(t) => Value::Int(match (t.bits, t.signed) {
            (8, true) => get!(i8) as i128,
            (16, true) => get!(i16) as i128,
            (32, true) => get!(i32) as i128,
            (64, true) => get!(i64) as i128,
            (8, false) => get!(u8) as i128,
            (16, false) => get!(u16) as i128,
            (32, false) => get!(u32) as i128,
            _ => get!(u64) as i128,
        }),
        Prim::Float(FloatTy::F32) => Value::Float(f32::from_bits(get!(u32)) as f64),
        Prim::Float(FloatTy::F64) => Value::Float(f64::from_bits(get!(u64))),
    }
}

/// One sample as `astype` converts it: integers wrap, integers round to the
/// nearest float once, floats round to the narrower width.
fn convert(value: Value, from: Prim, to: Prim) -> Value {
    match (value, to) {
        (Value::Int(v), Prim::Int(t)) => Value::Int(t.wrap(v)),
        (Value::Int(v), Prim::Float(FloatTy::F64)) => Value::Float(int_to_f64(v, from)),
        (Value::Int(v), Prim::Float(FloatTy::F32)) => Value::Float(int_to_f32(v, from) as f64),
        (Value::Float(x), Prim::Float(FloatTy::F32)) => Value::Float(x as f32 as f64),
        (Value::Float(x), _) => Value::Float(x),
        (Value::Int(v), Prim::Bool) => Value::Int((v != 0) as i128),
    }
}

fn unsigned(from: Prim) -> bool {
    matches!(from, Prim::Int(t) if !t.signed)
}

fn int_to_f64(v: i128, from: Prim) -> f64 {
    if unsigned(from) {
        v as u64 as f64
    } else {
        v as i64 as f64
    }
}

fn int_to_f32(v: i128, from: Prim) -> f32 {
    if unsigned(from) {
        v as u64 as f32
    } else {
        v as i64 as f32
    }
}

/// # Safety
/// `at` has room for a sample of `prim` (unaligned is fine).
unsafe fn write(at: *mut u8, prim: Prim, value: Value) {
    macro_rules! put {
        ($v:expr, $t:ty) => {
            // SAFETY: the caller's contract.
            unsafe { at.cast::<$t>().write_unaligned($v as $t) }
        };
    }
    match (prim, value) {
        (Prim::Bool, Value::Int(v)) => put!((v != 0) as u8, u8),
        (Prim::Int(t), Value::Int(v)) => match (t.bits, t.signed) {
            (8, true) => put!(v, i8),
            (16, true) => put!(v, i16),
            (32, true) => put!(v, i32),
            (64, true) => put!(v, i64),
            (8, false) => put!(v, u8),
            (16, false) => put!(v, u16),
            (32, false) => put!(v, u32),
            _ => put!(v, u64),
        },
        (Prim::Float(FloatTy::F32), Value::Float(x)) => put!(x as f32, f32),
        (Prim::Float(FloatTy::F64), Value::Float(x)) => put!(x, f64),
        _ => unreachable!("a plan writes what its last step makes"),
    }
}

/// The bytes one sample of a constant has in the output, where the engine
/// makes every conversion: its Python value as `np.full` stores it in the
/// source's dtype, then the plan to the output.
pub fn constant_bytes(
    value: Num,
    dtype: &CoordDType,
    via: Option<&CoordDType>,
    to: &CoordDType,
) -> Option<Vec<u8>> {
    let plan = Plan::new(dtype, via, to)?;
    // a finite value past the float is numpy's to cast, under its errstate
    let rounded = |x: f64, r: f64| (r.is_finite() || !x.is_finite()).then_some(Value::Float(r));
    let stored = match (value, plan.from.0) {
        (Num::Bool(b), Prim::Float(_)) => Value::Float(b as i64 as f64),
        (Num::Bool(b), _) => Value::Int(b as i128),
        (Num::PyInt(v), Prim::Int(t)) if t.holds(v) => Value::Int(v),
        (Num::PyInt(v), Prim::Float(f)) => rounded(v as f64, f.round(v as f64))?,
        (Num::PyFloat(x), Prim::Float(f)) => rounded(x, f.round(x))?,
        _ => return None,
    };
    let mut src = vec![0u8; plan.from_size()];
    // SAFETY: `src` holds one sample of the source's type.
    unsafe { write(src.as_mut_ptr(), plan.from.0, stored) };
    if plan.from.1 {
        src.reverse();
    }
    let mut out = vec![0u8; plan.to_size()];
    // SAFETY: one sample in, one out, each buffer its size.
    unsafe { plan.run(src.as_ptr(), 0, out.as_mut_ptr(), 0, 1) };
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::values::DType;

    fn dt(text: &str) -> CoordDType {
        let (dtype, big_endian) = DType::parse(text).unwrap();
        CoordDType { dtype, big_endian }
    }

    #[test]
    fn same_kind_is_numpy_table() {
        // np.can_cast(a, b, "same_kind") for the numeric kinds
        let names = ["|b1", "<i2", "<u2", "<f4"];
        let table = [[1, 1, 1, 1], [0, 1, 0, 1], [0, 1, 1, 1], [0, 0, 0, 1]];
        for (i, a) in names.iter().enumerate() {
            for (j, b) in names.iter().enumerate() {
                assert_eq!(smooth(&dt(a), &dt(b)), table[i][j] == 1, "{a} -> {b}");
            }
        }
        assert!(!smooth(&dt("<M8[ns]"), &dt("<M8[ns]")));
        let complex = |descr: &str, itemsize| CoordDType {
            dtype: DType::Opaque(crate::values::dtype::Opaque {
                descr: descr.into(),
                name: descr.into(),
                itemsize,
                kind: 'c',
            }),
            big_endian: false,
        };
        let (c8, c16) = (complex("<c8", 8), complex("<c16", 16));
        assert!(smooth(&c8, &c16) && !smooth(&c16, &dt("<f8")));
    }

    #[test]
    fn plans_only_what_converts_alike() {
        assert!(Plan::new(&dt("<i2"), None, &dt("<f4")).is_some());
        assert!(Plan::new(&dt(">i4"), None, &dt("<f8")).is_some());
        assert!(Plan::new(&dt("<f8"), None, &dt("<i8")).is_none());
        assert!(Plan::new(&dt("<i8"), None, &dt("|b1")).is_none());
        assert!(Plan::new(&dt("<f8"), None, &dt(">f8")).is_none());
        assert!(Plan::new(&dt("<i8"), Some(&dt("<f4")), &dt("<i8")).is_none());
        // float64 to float32 overflows, which numpy's errstate may raise
        assert!(Plan::new(&dt("<f8"), None, &dt("<f4")).is_none());
        assert!(Plan::new(&dt("<f4"), None, &dt("<f8")).is_some());
    }

    #[test]
    fn conversions_round_as_numpy() {
        let run = |from: &str, via: Option<&str>, to: &str, bytes: &[u8]| {
            let plan = Plan::new(&dt(from), via.map(dt).as_ref(), &dt(to)).unwrap();
            let mut out = vec![0u8; plan.to_size()];
            unsafe { plan.run(bytes.as_ptr(), 0, out.as_mut_ptr(), 0, 1) };
            out
        };
        // np.array(2**24 + 1, "i8").astype("f4") == 16777216.0
        let v = run("<i8", None, "<f4", &(16_777_217i64).to_le_bytes());
        assert_eq!(f32::from_le_bytes(v.try_into().unwrap()), 16_777_216.0);
        // int16 -> int8 wraps: 300 -> 44
        assert_eq!(run("<i2", None, "<i1", &300i16.to_le_bytes()), vec![44]);
        // big-endian int32 read swapped
        let v = run(">i4", None, "<f8", &7i32.to_be_bytes());
        assert_eq!(f64::from_le_bytes(v.try_into().unwrap()), 7.0);
        // int32 through float32 rounds once there
        let v = run("<i4", Some("<f4"), "<f8", &16_777_217i32.to_le_bytes());
        assert_eq!(f64::from_le_bytes(v.try_into().unwrap()), 16_777_216.0);
        // np.array(1.5, ">f8").astype("<f8"), read swapped
        let v = run(">f8", None, "<f8", &1.5f64.to_be_bytes());
        assert_eq!(f64::from_le_bytes(v.try_into().unwrap()), 1.5);
        // np.array(65535, "u2").astype("u4").astype("f8"), unsigned throughout
        let v = run("<u2", Some("<u4"), "<f8", &u16::MAX.to_le_bytes());
        assert_eq!(f64::from_le_bytes(v.try_into().unwrap()), 65_535.0);
    }

    #[test]
    fn constants_take_their_source_dtype_first() {
        let out = constant_bytes(Num::PyFloat(0.1), &dt("<f4"), None, &dt("<f8")).unwrap();
        assert_eq!(f64::from_le_bytes(out.try_into().unwrap()), 0.1f32 as f64);
        let nan = constant_bytes(Num::PyFloat(f64::NAN), &dt("<f8"), None, &dt("<f8")).unwrap();
        assert!(f64::from_le_bytes(nan.try_into().unwrap()).is_nan());
        assert!(constant_bytes(Num::PyFloat(1.0), &dt("<f8"), None, &dt("<i8")).is_none());
        assert!(constant_bytes(Num::PyInt(300), &dt("<i1"), None, &dt("<i8")).is_none());
        // np.full(1, True, "f8") and np.full(1, 2**24 + 1, "f4")
        let one = constant_bytes(Num::Bool(true), &dt("<f8"), None, &dt("<f8")).unwrap();
        assert_eq!(f64::from_le_bytes(one.try_into().unwrap()), 1.0);
        let int = constant_bytes(Num::PyInt(16_777_217), &dt("<f4"), None, &dt("<f4")).unwrap();
        assert_eq!(f32::from_le_bytes(int.try_into().unwrap()), 16_777_216.0);
    }

    #[test]
    fn bools_convert_as_ones_and_zeros() {
        // np.array([True, False, True]).astype("f8")
        let plan = Plan::new(&dt("|b1"), None, &dt("<f8")).unwrap();
        let mut out = [0.0f64; 3];
        // SAFETY: three bools in, three float64s out.
        unsafe { plan.run([1u8, 0, 1].as_ptr(), 1, out.as_mut_ptr().cast(), 8, 3) };
        assert_eq!(out, [1.0, 0.0, 1.0]);
        let one = constant_bytes(Num::Bool(true), &dt("|b1"), None, &dt("<i2")).unwrap();
        assert_eq!(one, 1i16.to_le_bytes());
    }
}
