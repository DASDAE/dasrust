//! Typed arrays of numbers, each in its own width: owned by the engine, or
//! read in place from the bytes a store holds. A column is a strided window
//! of a shared buffer, so slicing, striding and reversing copy nothing.

use std::any::Any;
use std::borrow::Cow;
use std::cmp::Ordering as Order;
use std::fmt;
use std::marker::PhantomData;
use std::mem::{align_of, size_of};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::dtype::{DType, FloatTy, IntTy, NumTy, TimeTy};
use num_traits::AsPrimitive;

use super::num::{NAT, Num, NumError, convert_ticks, float_to_int};
use super::store::{Buffer, Held};

static OWNED: AtomicUsize = AtomicUsize::new(0);

/// The bytes the engine holds in buffers of its own right now, which says
/// what it copied.
pub fn owned_bytes() -> usize {
    OWNED.load(Ordering::Relaxed)
}

mod sealed {
    /// The primitive number types, which alone are `Native`.
    pub trait Primitive {}
}

/// A number type numpy stores, read in place: every bit pattern is a value
/// and every byte is initialized, as only the primitive numbers promise, so
/// no other type can be one.
///
/// ```compile_fail
/// #[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
/// struct Padded(u8, u32);
/// impl dasrust_core::values::column::Native for Padded {
///     fn swapped(self) -> Self {
///         self
///     }
/// }
/// ```
pub trait Native:
    sealed::Primitive
    + Copy
    + PartialEq
    + PartialOrd
    + AsPrimitive<f64>
    + AsPrimitive<i128>
    + Send
    + Sync
    + fmt::Debug
    + 'static
{
    /// The value with its bytes reversed, as a big-endian array holds it.
    fn swapped(self) -> Self;

    /// A total order: for floats, -0 before 0 and NaN by its sign.
    fn order(self, other: Self) -> Order;
}

macro_rules! native_ints {
    ($($t:ty),*) => {$(
        impl sealed::Primitive for $t {}
        impl Native for $t {
            fn swapped(self) -> Self {
                self.swap_bytes()
            }

            fn order(self, other: Self) -> Order {
                self.cmp(&other)
            }
        }
    )*};
}
native_ints!(i8, i16, i32, i64, u8, u16, u32, u64);

impl sealed::Primitive for f32 {}
impl sealed::Primitive for f64 {}

impl Native for f32 {
    fn swapped(self) -> Self {
        f32::from_bits(self.to_bits().swap_bytes())
    }

    fn order(self, other: Self) -> Order {
        self.total_cmp(&other)
    }
}

impl Native for f64 {
    fn swapped(self) -> Self {
        f64::from_bits(self.to_bits().swap_bytes())
    }

    fn order(self, other: Self) -> Order {
        self.total_cmp(&other)
    }
}

/// Values the engine computed and owns, counted in `owned_bytes`.
struct Owned<T>(Vec<T>);

impl<T> Owned<T> {
    fn new(values: Vec<T>) -> Owned<T> {
        OWNED.fetch_add(values.capacity() * size_of::<T>(), Ordering::Relaxed);
        Owned(values)
    }
}

impl<T> Drop for Owned<T> {
    fn drop(&mut self) {
        OWNED.fetch_sub(self.0.capacity() * size_of::<T>(), Ordering::Relaxed);
    }
}

// SAFETY: the Vec is never resized or written once it is held.
unsafe impl<T: Native> Held for Owned<T> {
    fn bytes(&self) -> &[u8] {
        // SAFETY: the Vec holds len initialized Ts, viewed as their bytes.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len() * size_of::<T>()) }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A buffer of bytes the engine owns.
pub fn owned_buffer(bytes: Vec<u8>) -> Buffer {
    Arc::new(Owned::new(bytes))
}

/// A byte range of another buffer, which it keeps alive.
struct Part {
    whole: Buffer,
    start: usize,
    len: usize,
}

// SAFETY: a range of a buffer that keeps its own contract.
unsafe impl Held for Part {
    fn bytes(&self) -> &[u8] {
        &self.whole.bytes()[self.start..self.start + self.len]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// `len` values of one type from `start`, `stride` apart, in a shared
/// buffer of them.
#[derive(Clone)]
pub struct Values<T> {
    buffer: Buffer,
    start: usize,
    stride: isize,
    len: usize,
    kind: PhantomData<T>,
}

impl<T: Native> Values<T> {
    pub fn owned(values: Vec<T>) -> Values<T> {
        let len = values.len();
        Values {
            buffer: Arc::new(Owned::new(values)),
            start: 0,
            stride: 1,
            len,
            kind: PhantomData,
        }
    }

    /// The whole of a buffer read in place, or None where its bytes are not
    /// aligned for `T`.
    fn borrowed(buffer: &Buffer) -> Option<Values<T>> {
        let bytes = buffer.bytes();
        let aligned = bytes.as_ptr().align_offset(align_of::<T>()) == 0;
        if !aligned || !bytes.len().is_multiple_of(size_of::<T>()) {
            return None;
        }
        Some(Values {
            buffer: buffer.clone(),
            start: 0,
            stride: 1,
            len: bytes.len() / size_of::<T>(),
            kind: PhantomData,
        })
    }

    /// Native values decoded from bytes in either order, copied.
    fn decoded(bytes: &[u8], big: bool) -> Values<T> {
        let n = bytes.len() / size_of::<T>();
        let mut out: Vec<T> = Vec::with_capacity(n);
        // SAFETY: T has no invalid bit patterns, and the copy fills n of them.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                out.as_mut_ptr().cast(),
                n * size_of::<T>(),
            );
            out.set_len(n);
        }
        if big && size_of::<T>() > 1 {
            out.iter_mut().for_each(|x| *x = x.swapped());
        }
        Values::owned(out)
    }

    fn base(&self) -> &[T] {
        let bytes = self.buffer.bytes();
        let aligned = bytes.as_ptr().align_offset(align_of::<T>()) == 0;
        assert!(
            aligned && bytes.len().is_multiple_of(size_of::<T>()),
            "a held buffer changed under its values"
        );
        // SAFETY: the bytes are aligned and whole for T (checked above), the
        // buffer never changes (`Held`), and every bit pattern of T is a value.
        unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len() / size_of::<T>()) }
    }

    fn at(&self, index: usize) -> usize {
        (self.start as isize + index as isize * self.stride) as usize
    }

    /// Where a position inside the window lies in the buffer; a shared
    /// buffer holds other windows' values, so one past this window is a bug.
    fn inside(&self, index: usize) -> usize {
        assert!(
            index < self.len,
            "position {index} past {} values",
            self.len
        );
        self.at(index)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn get(&self, index: usize) -> T {
        self.base()[self.inside(index)]
    }

    /// The values as a slice, where they sit one after another.
    pub fn as_slice(&self) -> Option<&[T]> {
        (self.stride == 1).then(|| &self.base()[self.start..self.start + self.len])
    }

    pub fn iter(&self) -> impl Iterator<Item = T> + '_ {
        let base = self.base();
        (0..self.len).map(move |i| base[self.at(i)])
    }

    /// Each value and the one after it.
    pub fn pairs(&self) -> impl Iterator<Item = (T, T)> + '_ {
        let base = self.base();
        (1..self.len).map(move |i| (base[self.at(i - 1)], base[self.at(i)]))
    }

    /// The values as one slice, copied only where they are strided.
    pub fn values(&self) -> Cow<'_, [T]> {
        match self.as_slice() {
            Some(s) => Cow::Borrowed(s),
            None => Cow::Owned(self.iter().collect()),
        }
    }

    pub fn to_vec(&self) -> Vec<T> {
        match self.as_slice() {
            Some(s) => s.to_vec(),
            None => self.iter().collect(),
        }
    }

    /// The values `first, first + stride, ...`, count of them, copying nothing.
    fn window(&self, first: usize, stride: isize, count: usize) -> Values<T> {
        let start = if count == 0 {
            self.start
        } else {
            let last = ((count - 1) as isize)
                .checked_mul(stride)
                .and_then(|reach| reach.checked_add(first as isize));
            self.inside(
                last.and_then(|x| usize::try_from(x).ok())
                    .expect("a window inside its values"),
            );
            self.inside(first)
        };
        Values {
            buffer: self.buffer.clone(),
            start,
            // past an isize the stride only steps a window of one value
            stride: self.stride.saturating_mul(stride),
            len: count,
            kind: PhantomData,
        }
    }

    fn take(&self, positions: &[usize]) -> Values<T> {
        let base = self.base();
        Values::owned(positions.iter().map(|i| base[self.inside(*i)]).collect())
    }

    /// The values' bytes as one buffer: shared where they are contiguous.
    fn contiguous(&self) -> Buffer {
        if self.stride != 1 {
            return Values::owned(self.to_vec()).buffer;
        }
        let size = size_of::<T>();
        let (start, len) = (self.start * size, self.len * size);
        if start == 0 && len == self.buffer.bytes().len() {
            return self.buffer.clone();
        }
        Arc::new(Part {
            whole: self.buffer.clone(),
            start,
            len,
        })
    }
}

/// How every value of a column compares with one bound: as float64s, or
/// exactly as integers; an open end holds every value, a NaN none, and
/// otherwise each value compares as a number.
#[derive(Clone, Copy)]
enum Key {
    Float(f64),
    Int(i128),
    Open,
    Never,
    Each,
}

impl Key {
    /// The bound as a float, an open end as `open`.
    fn float(self, open: f64) -> Option<f64> {
        match self {
            Key::Float(b) => Some(b),
            Key::Open => Some(open),
            _ => None,
        }
    }

    /// The bound as an integer, an open end as `open`.
    fn int(self, open: i128) -> Option<i128> {
        match self {
            Key::Int(b) => Some(b),
            Key::Open => Some(open),
            _ => None,
        }
    }
}

/// A test of each value, split across the pool.
fn spread<T: Native>(values: &[T], test: impl Fn(T) -> bool + Sync) -> Vec<bool> {
    crate::pool::map(values.len(), |i| test(values[i]))
}

/// NaN, the one value unequal to itself.
#[allow(clippy::eq_op)]
fn unequal_self<T: PartialEq>(x: T) -> bool {
    x != x
}

/// Each value of a column as `$t`, as `astype` casts it: `as` wraps an
/// integer and rounds a float, and a float becomes the integer type `$int`
/// as numpy's x86 cast gives it.
macro_rules! cast_as {
    ($column:expr, $t:ty, $int:expr) => {{
        let out: Vec<$t> = match ($column, $int) {
            (Column::F32(v), Some(t)) => v.iter().map(|x| float_to_int(x.into(), t) as $t).collect(),
            (Column::F64(v), Some(t)) => v.iter().map(|x| float_to_int(x, t) as $t).collect(),
            (other, _) => each!(other, v => v.iter().map(AsPrimitive::<$t>::as_).collect()),
        };
        out
    }};
}

/// The labels of an array, flattened, each in its dtype's own width.
#[derive(Clone)]
pub enum Column {
    Bool(Values<u8>),
    I8(Values<i8>),
    I16(Values<i16>),
    I32(Values<i32>),
    I64(Values<i64>),
    U8(Values<u8>),
    U16(Values<u16>),
    U32(Values<u32>),
    U64(Values<u64>),
    F32(Values<f32>),
    F64(Values<f64>),
    Time(Values<i64>, TimeTy),
}

/// `$body` with `$v` bound to a column's values, whatever their type.
macro_rules! each {
    ($column:expr, $v:ident => $body:expr) => {
        match $column {
            $crate::values::Column::Bool($v) => $body,
            $crate::values::Column::I8($v) => $body,
            $crate::values::Column::I16($v) => $body,
            $crate::values::Column::I32($v) => $body,
            $crate::values::Column::I64($v) => $body,
            $crate::values::Column::U8($v) => $body,
            $crate::values::Column::U16($v) => $body,
            $crate::values::Column::U32($v) => $body,
            $crate::values::Column::U64($v) => $body,
            $crate::values::Column::F32($v) => $body,
            $crate::values::Column::F64($v) => $body,
            $crate::values::Column::Time($v, _) => $body,
        }
    };
}
pub(crate) use each;

/// A column of the same type, its values `$body` of `$v`.
macro_rules! same {
    ($column:expr, $v:ident => $body:expr) => {
        match $column {
            Column::Bool($v) => Column::Bool($body),
            Column::I8($v) => Column::I8($body),
            Column::I16($v) => Column::I16($body),
            Column::I32($v) => Column::I32($body),
            Column::I64($v) => Column::I64($body),
            Column::U8($v) => Column::U8($body),
            Column::U16($v) => Column::U16($body),
            Column::U32($v) => Column::U32($body),
            Column::U64($v) => Column::U64($body),
            Column::F32($v) => Column::F32($body),
            Column::F64($v) => Column::F64($body),
            Column::Time($v, t) => Column::Time($body, *t),
        }
    };
}

impl Column {
    pub fn bools(values: Vec<bool>) -> Column {
        Column::Bool(Values::owned(values.into_iter().map(u8::from).collect()))
    }

    pub fn i64s(values: Vec<i64>) -> Column {
        Column::I64(Values::owned(values))
    }

    pub fn f64s(values: Vec<f64>) -> Column {
        Column::F64(Values::owned(values))
    }

    /// Floats of a width; float32 ones are the float64s they are exactly.
    pub fn floats(values: Vec<f64>, width: FloatTy) -> Column {
        match width {
            FloatTy::F64 => Column::f64s(values),
            FloatTy::F32 => Column::F32(Values::owned(values.iter().map(|x| *x as f32).collect())),
        }
    }

    pub fn times(values: Vec<i64>, ty: TimeTy) -> Column {
        Column::Time(Values::owned(values), ty)
    }

    /// The values numpy bytes of `dtype` hold, read in place where they are
    /// native and aligned, or None for a dtype the engine does not compute
    /// with.
    pub fn from_bytes(dtype: &DType, big: bool, buffer: &Buffer) -> Option<Column> {
        fn read<T: Native>(buffer: &Buffer, big: bool) -> Values<T> {
            let native = !big || size_of::<T>() == 1;
            let borrowed = if native {
                Values::borrowed(buffer)
            } else {
                None
            };
            borrowed.unwrap_or_else(|| Values::decoded(buffer.bytes(), big))
        }
        Some(match dtype {
            // numpy reads any nonzero byte as True, so the labels compare as such
            DType::Bool if buffer.bytes().iter().any(|b| *b > 1) => {
                let truths = buffer.bytes().iter().map(|b| u8::from(*b != 0)).collect();
                Column::Bool(Values::owned(truths))
            }
            DType::Bool => Column::Bool(read(buffer, big)),
            DType::Int(t) => match (t.bits, t.signed) {
                (8, true) => Column::I8(read(buffer, big)),
                (16, true) => Column::I16(read(buffer, big)),
                (32, true) => Column::I32(read(buffer, big)),
                (64, true) => Column::I64(read(buffer, big)),
                (8, false) => Column::U8(read(buffer, big)),
                (16, false) => Column::U16(read(buffer, big)),
                (32, false) => Column::U32(read(buffer, big)),
                _ => Column::U64(read(buffer, big)),
            },
            DType::Float(FloatTy::F32) => Column::F32(read(buffer, big)),
            DType::Float(FloatTy::F64) => Column::F64(read(buffer, big)),
            DType::Time(t) => Column::Time(read(buffer, big), *t),
            DType::Str(_) | DType::Opaque(_) => return None,
        })
    }

    pub fn dtype(&self) -> DType {
        match self {
            Column::Bool(_) => DType::Bool,
            Column::I8(_) => DType::Int(IntTy::I8),
            Column::I16(_) => DType::Int(IntTy::I16),
            Column::I32(_) => DType::Int(IntTy::I32),
            Column::I64(_) => DType::Int(IntTy::I64),
            Column::U8(_) => DType::Int(IntTy::U8),
            Column::U16(_) => DType::Int(IntTy::U16),
            Column::U32(_) => DType::Int(IntTy::U32),
            Column::U64(_) => DType::Int(IntTy::U64),
            Column::F32(_) => DType::Float(FloatTy::F32),
            Column::F64(_) => DType::Float(FloatTy::F64),
            Column::Time(_, t) => DType::Time(*t),
        }
    }

    pub fn len(&self) -> usize {
        each!(self, v => v.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// One value, as the numpy scalar indexing would give.
    pub fn get(&self, index: usize) -> Num {
        let int = |v: i128, t: IntTy| Num::Int(v, t);
        match self {
            Column::Bool(v) => Num::Bool(v.get(index) != 0),
            Column::I8(v) => int(v.get(index).into(), IntTy::I8),
            Column::I16(v) => int(v.get(index).into(), IntTy::I16),
            Column::I32(v) => int(v.get(index).into(), IntTy::I32),
            Column::I64(v) => int(v.get(index).into(), IntTy::I64),
            Column::U8(v) => int(v.get(index).into(), IntTy::U8),
            Column::U16(v) => int(v.get(index).into(), IntTy::U16),
            Column::U32(v) => int(v.get(index).into(), IntTy::U32),
            Column::U64(v) => int(v.get(index).into(), IntTy::U64),
            Column::F32(v) => Num::Float(v.get(index).into(), FloatTy::F32),
            Column::F64(v) => Num::Float(v.get(index), FloatTy::F64),
            Column::Time(v, t) => Num::Time(v.get(index), *t),
        }
    }

    /// Every value as a number, the column matched once.
    pub fn nums(&self) -> Box<dyn Iterator<Item = Num> + '_> {
        let int = |t: IntTy| move |v: i128| Num::Int(v, t);
        match self {
            Column::Bool(v) => Box::new(v.iter().map(|x| Num::Bool(x != 0))),
            Column::I8(v) => Box::new(v.iter().map(i128::from).map(int(IntTy::I8))),
            Column::I16(v) => Box::new(v.iter().map(i128::from).map(int(IntTy::I16))),
            Column::I32(v) => Box::new(v.iter().map(i128::from).map(int(IntTy::I32))),
            Column::I64(v) => Box::new(v.iter().map(i128::from).map(int(IntTy::I64))),
            Column::U8(v) => Box::new(v.iter().map(i128::from).map(int(IntTy::U8))),
            Column::U16(v) => Box::new(v.iter().map(i128::from).map(int(IntTy::U16))),
            Column::U32(v) => Box::new(v.iter().map(i128::from).map(int(IntTy::U32))),
            Column::U64(v) => Box::new(v.iter().map(i128::from).map(int(IntTy::U64))),
            Column::F32(v) => Box::new(v.iter().map(|x| Num::Float(x.into(), FloatTy::F32))),
            Column::F64(v) => Box::new(v.iter().map(|x| Num::Float(x, FloatTy::F64))),
            Column::Time(v, t) => Box::new(v.iter().map(move |x| Num::Time(x, *t))),
        }
    }

    /// The first value, or a zero of the dtype for an empty column.
    pub fn get_or_zero(&self) -> Num {
        if self.is_empty() {
            Num::PyInt(0).cast(self.dtype().num_ty().expect("numeric"))
        } else {
            self.get(0)
        }
    }

    /// The values `first, first + stride, ...` (count of them), copying nothing.
    pub fn window(&self, first: usize, stride: isize, count: usize) -> Column {
        same!(self, v => v.window(first, stride, count))
    }

    /// Values gathered at positions, which must be in range.
    pub fn take(&self, positions: &[usize]) -> Column {
        same!(self, v => v.take(positions))
    }

    /// The numbers cast into a column of `dtype`: each cast as `Num::cast`
    /// casts it, held in the widest type of its kind, then cast to `dtype`.
    pub fn from_nums(dtype: &DType, values: impl IntoIterator<Item = Num>) -> Option<Column> {
        let values = values.into_iter();
        let wide = match dtype.num_ty()? {
            NumTy::Bool => Column::bools(values.map(Num::truthy).collect()),
            ty @ NumTy::Int(_) => {
                let int = |v: Num| v.cast(ty).int_value().unwrap_or(0) as i64;
                Column::i64s(values.map(int).collect())
            }
            ty @ NumTy::Float(_) => Column::f64s(values.map(|v| v.cast(ty).as_f64()).collect()),
            NumTy::Time(t) => Column::times(values.map(|v| v.ticks_in(t)).collect(), t),
            NumTy::PyInt | NumTy::PyFloat => return None,
        };
        wide.cast(dtype)
    }

    /// The column as another numeric dtype (`astype`), as `Num::cast` casts
    /// each value; the same dtype copies nothing.
    pub fn cast(&self, dtype: &DType) -> Option<Column> {
        if &self.dtype() == dtype {
            return Some(self.clone());
        }
        let int = |t: IntTy| Some(t);
        Some(match dtype {
            DType::Bool => {
                let truths = each!(self, v => v.iter().map(|x| u8::from(AsPrimitive::<f64>::as_(x) != 0.0)).collect());
                Column::Bool(Values::owned(truths))
            }
            DType::Int(t) => match (t.bits, t.signed) {
                (8, true) => Column::I8(Values::owned(cast_as!(self, i8, int(*t)))),
                (16, true) => Column::I16(Values::owned(cast_as!(self, i16, int(*t)))),
                (32, true) => Column::I32(Values::owned(cast_as!(self, i32, int(*t)))),
                (64, true) => Column::I64(Values::owned(cast_as!(self, i64, int(*t)))),
                (8, false) => Column::U8(Values::owned(cast_as!(self, u8, int(*t)))),
                (16, false) => Column::U16(Values::owned(cast_as!(self, u16, int(*t)))),
                (32, false) => Column::U32(Values::owned(cast_as!(self, u32, int(*t)))),
                _ => Column::U64(Values::owned(cast_as!(self, u64, int(*t)))),
            },
            DType::Float(FloatTy::F32) => Column::F32(Values::owned(cast_as!(self, f32, None))),
            DType::Float(FloatTy::F64) => Column::F64(Values::owned(cast_as!(self, f64, None))),
            DType::Time(to) => {
                let ticks = match self {
                    Column::Time(v, from) => v
                        .iter()
                        .map(|x| convert_ticks(x, *from, *to).unwrap_or(NAT))
                        .collect(),
                    Column::F32(_) | Column::F64(_) => self
                        .f64_values()
                        .iter()
                        .map(|x| {
                            if x.is_nan() {
                                NAT
                            } else {
                                float_to_int(*x, IntTy::I64) as i64
                            }
                        })
                        .collect(),
                    other => cast_as!(other, i64, None),
                };
                Column::Time(Values::owned(ticks), *to)
            }
            DType::Str(_) | DType::Opaque(_) => return None,
        })
    }

    /// `cast`, refusing a time past int64 in the new unit, as `astype` does.
    pub fn try_cast(&self, dtype: &DType) -> Result<Option<Column>, NumError> {
        if let (Column::Time(v, from), DType::Time(to)) = (self, dtype)
            && v.iter().any(|x| convert_ticks(x, *from, *to).is_none())
        {
            return Err(NumError::TimeOverflow);
        }
        Ok(self.cast(dtype))
    }

    /// The columns joined, cast to `dtype` (`np.concatenate(..).astype`).
    pub fn concat(dtype: &DType, parts: &[Column]) -> Option<Column> {
        let mut bytes = vec![];
        for part in parts {
            bytes.extend_from_slice(part.cast(dtype)?.contiguous().bytes());
        }
        Column::from_bytes(dtype, false, &owned_buffer(bytes))
    }

    /// Whether each value lies in `[low, high]`, an open end bounding
    /// nothing, as numpy's `(values >= low) & (values <= high)`.
    pub fn within(&self, low: Option<Num>, high: Option<Num>) -> Vec<bool> {
        let n = self.len();
        let key = |end: Option<Num>| end.map_or(Key::Open, |x| self.key(x));
        let (lo, hi) = (key(low), key(high));
        match (lo, hi) {
            (Key::Never, _) | (_, Key::Never) => return vec![false; n],
            (Key::Open, Key::Open) => return vec![true; n],
            _ => {}
        }
        // an open end is infinite, so NaN and NaT still fall outside the other
        if let (Some(a), Some(b)) = (lo.float(f64::NEG_INFINITY), hi.float(f64::INFINITY)) {
            return each!(self, v => spread(&v.values(), |x| {
                let x: f64 = x.as_();
                a <= x && x <= b
            }));
        }
        if let (Some(a), Some(b)) = (lo.int(i128::MIN), hi.int(i128::MAX)) {
            let inside = move |x: i128| a <= x && x <= b;
            return match self {
                Column::Time(v, _) => spread(&v.values(), |x| x != NAT && inside(x.into())),
                other => each!(other, v => spread(&v.values(), |x| inside(x.as_()))),
            };
        }
        let held = |v: Num| low.is_none_or(|x| v.ge(x)) && high.is_none_or(|x| v.le(x));
        self.nums().map(held).collect()
    }

    /// How every value compares with `bound`, as `Num::compare` answers:
    /// each on its own where time labels are coarser than the bound.
    fn key(&self, bound: Num) -> Key {
        let float = matches!(self, Column::F32(_) | Column::F64(_));
        match (self, bound) {
            _ if bound.is_null() => Key::Never,
            (Column::Time(_, ty), Num::Time(b, bt)) => {
                let common = TimeTy::common(*ty, bt, true);
                match convert_ticks(b, bt, common) {
                    Some(b) if (common.unit, common.mult) == (ty.unit, ty.mult) => {
                        Key::Int(b.into())
                    }
                    _ => Key::Each,
                }
            }
            (Column::Time(..), b) => b.int_value().map_or(Key::Never, Key::Int),
            (_, Num::Time(..)) if float => Key::Never,
            (_, Num::Time(b, _)) => Key::Int(b.into()),
            (_, Num::Float(y, _)) if float => Key::Float(y),
            (_, b) => match b.int_value() {
                Some(i) if !float => Key::Int(i),
                // both cast to the float type numpy promotes them to
                _ => {
                    let ty = (self.dtype().num_ty())
                        .and_then(|ty| NumTy::promote(ty, b.ty()))
                        .expect("a float and a number promote to a float");
                    Key::Float(b.cast(ty).as_f64())
                }
            },
        }
    }

    /// The values sorted as `np.sort` sorts them, NaN and NaT last, and
    /// -0 before 0.
    pub fn sorted(&self) -> Column {
        fn sort<T: Native>(v: &Values<T>, null: fn(T) -> bool) -> Values<T> {
            let (mut out, nulls): (Vec<T>, Vec<T>) = v.iter().partition(|x| !null(*x));
            out.sort_unstable_by(|a, b| a.order(*b));
            out.extend(nulls);
            Values::owned(out)
        }
        match self {
            Column::Time(v, t) => Column::Time(sort(v, |x| x == NAT), *t),
            other => same!(other, v => sort(v, unequal_self)),
        }
    }

    /// `np.isin(self, probes)`: equality in the promoted type, NaN and NaT
    /// matching nothing.
    pub fn isin(&self, probes: &Column) -> Vec<bool> {
        fn held<T: Native>(
            labels: &Values<T>,
            probes: &Values<T>,
            null: fn(T) -> bool,
        ) -> Vec<bool> {
            let mut sorted: Vec<T> = probes.iter().filter(|x| !null(*x)).collect();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Order::Equal));
            let base = labels.base();
            crate::pool::map(labels.len(), |i| {
                let v = base[labels.at(i)];
                let order = |p: &T| p.partial_cmp(&v).unwrap_or(Order::Less);
                !null(v) && sorted.binary_search_by(order).is_ok()
            })
        }
        macro_rules! alike {
            ($($v:ident),*) => {
                match (self, probes) {
                    (Column::Time(a, s), Column::Time(b, t)) if s == t => held(a, b, |x| x == NAT),
                    $((Column::$v(a), Column::$v(b)) => held(a, b, unequal_self),)*
                    // numpy finds none equal, though ticks may be
                    _ if DType::promote(&self.dtype(), &probes.dtype()).is_none() => {
                        vec![false; self.len()]
                    }
                    _ => {
                        let mut sorted: Vec<Num> = probes.nums().filter(|x| !x.is_null()).collect();
                        sorted.sort_by(|a, b| a.compare(*b).unwrap_or(Order::Equal));
                        crate::pool::map(self.len(), |i| {
                            let v = self.get(i);
                            let order = |p: &Num| p.compare(v).unwrap_or(Order::Less);
                            sorted.binary_search_by(order).is_ok()
                        })
                    }
                }
            };
        }
        alike!(Bool, I8, I16, I32, I64, U8, U16, U32, U64, F32, F64)
    }

    /// Where each probe sits in these sorted (falling if `descending`)
    /// values, all of one dtype; None unless each is held exactly once.
    pub fn places(&self, probes: &Column, descending: bool) -> Option<Vec<i64>> {
        fn found<T: Native>(
            held: &Values<T>,
            probes: &Values<T>,
            descending: bool,
        ) -> Option<Vec<i64>> {
            let n = held.len();
            let is = |i: usize, v: T| i < n && held.get(i) == v;
            let (mut at, mut stride) = (0_usize, 0_usize);
            let mut out = Vec::with_capacity(probes.len());
            for v in probes.iter() {
                // values asked for at even distances are found without a search
                let mut next = at.wrapping_add(stride);
                if !is(next, v) {
                    let (mut lo, mut hi) = (0, n);
                    while lo < hi {
                        let mid = (lo + hi) / 2;
                        let x = held.get(mid);
                        if if descending { x > v } else { x < v } {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }
                    next = lo;
                }
                if !is(next, v) || is(next.wrapping_sub(1), v) || is(next + 1, v) {
                    return None;
                }
                stride = next.wrapping_sub(at);
                at = next;
                out.push(next as i64);
            }
            Some(out)
        }
        macro_rules! alike {
            ($($v:ident),*) => {
                match (self, probes) {
                    (Column::Time(a, s), Column::Time(b, t))
                        if s == t && b.iter().all(|x| x != NAT) => found(a, b, descending),
                    $((Column::$v(a), Column::$v(b)) => found(a, b, descending),)*
                    _ => None,
                }
            };
        }
        alike!(Bool, I8, I16, I32, I64, U8, U16, U32, U64, F32, F64)
    }

    /// `np.nanmin` (`np.nanmax` when `upper`) of a non-empty column; its
    /// first value where all are null.
    pub fn nan_extreme(&self, upper: bool) -> Num {
        fn at<T: Native>(v: &Values<T>, upper: bool, null: fn(T) -> bool) -> Option<usize> {
            let mut best: Option<(usize, T)> = None;
            for (i, x) in v.iter().enumerate() {
                let better = |(_, b): (usize, T)| if upper { x > b } else { x < b };
                if !null(x) && best.is_none_or(better) {
                    best = Some((i, x));
                }
            }
            best.map(|(i, _)| i)
        }
        let found = match self {
            Column::Time(v, _) => at(v, upper, |x| x == NAT),
            other => each!(other, v => at(v, upper, unequal_self)),
        };
        self.get(found.unwrap_or(0))
    }

    /// The values' native bytes as one buffer, shared where they are contiguous.
    pub fn contiguous(&self) -> Buffer {
        each!(self, v => v.contiguous())
    }

    /// The values as native little-endian numpy bytes of `self.dtype()`.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.contiguous().bytes().to_vec()
    }

    /// Where the values sit: their buffer, the first one's index in it,
    /// and the stride between them, both counted in values.
    pub fn layout(&self) -> (&Buffer, usize, isize) {
        each!(self, v => (&v.buffer, v.start, v.stride))
    }

    /// Whether two columns hold the same values (`np.array_equal`), NaN
    /// matching NaN when `equal_nan`.
    pub fn array_equal(&self, other: &Column, equal_nan: bool) -> bool {
        if self.len() != other.len() {
            return false;
        }
        match (self, other) {
            (Column::F64(a), Column::F64(b)) => {
                let same = |(x, y): (f64, f64)| x == y || (equal_nan && x.is_nan() && y.is_nan());
                a.iter().zip(b.iter()).all(same)
            }
            (Column::I64(a), Column::I64(b)) => a.iter().eq(b.iter()),
            (Column::Time(a, ta), Column::Time(b, tb)) if ta == tb => a
                .iter()
                .zip(b.iter())
                .all(|(x, y)| x == y && (x != NAT || equal_nan)),
            _ => self
                .nums()
                .zip(other.nums())
                .all(|(x, y)| x.num_eq(y) || (equal_nan && x.is_null() && y.is_null())),
        }
    }

    /// Refuse, as numpy does, two time columns one of which converts past
    /// int64 into the unit they are compared in.
    pub fn meets(&self, other: &Column) -> Result<(), NumError> {
        let (Column::Time(_, a), Column::Time(_, b)) = (self, other) else {
            return Ok(());
        };
        let common = TimeTy::common(*a, *b, true);
        for column in [self, other] {
            if let Column::Time(v, ty) = column
                && (ty.unit, ty.mult) != (common.unit, common.mult)
                && v.iter().any(|t| convert_ticks(t, *ty, common).is_none())
            {
                return Err(NumError::TimeOverflow);
            }
        }
        Ok(())
    }

    /// The values as float64s, as `astype(float)` gives them: read in place
    /// where they are float64s one after another.
    pub fn f64_values(&self) -> Cow<'_, [f64]> {
        match self {
            Column::F64(v) => v.values(),
            other => each!(other, v => Cow::Owned(v.iter().map(AsPrimitive::<f64>::as_).collect())),
        }
    }
}

impl PartialEq for Column {
    /// The same dtype and the same bytes.
    fn eq(&self, other: &Column) -> bool {
        self.dtype() == other.dtype() && self.contiguous().bytes() == other.contiguous().bytes()
    }
}

impl fmt::Debug for Column {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Column<{}>", self.dtype())?;
        f.debug_list().entries(self.nums().take(8)).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buffer(bytes: &[u8]) -> Buffer {
        owned_buffer(bytes.to_vec())
    }

    /// A buffer that breaks `Held`'s contract: aligned when first read,
    /// one byte off after.
    struct Shifting {
        words: Vec<u64>,
        calls: AtomicUsize,
    }

    // SAFETY: deliberately not; the test shows the cast refuses it.
    unsafe impl Held for Shifting {
        fn bytes(&self) -> &[u8] {
            let all: &[u8] = unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast(), 16) };
            match self.calls.fetch_add(1, Ordering::Relaxed) {
                0 => &all[..8],
                _ => &all[1..9],
            }
        }

        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    #[test]
    #[should_panic(expected = "a held buffer changed under its values")]
    fn a_moved_buffer_is_refused_not_read() {
        let held: Buffer = Arc::new(Shifting {
            words: vec![1, 2],
            calls: Default::default(),
        });
        let column = Column::from_bytes(&DType::I64, false, &held).unwrap();
        column.get(0);
    }

    #[test]
    #[should_panic(expected = "position 2 past 2 values")]
    fn a_window_reads_only_its_own_values() {
        let whole = Column::i64s(vec![1, 2, 3, 4]);
        whole.window(1, 1, 2).get(2);
    }

    #[test]
    #[should_panic(expected = "position 2 past 2 values")]
    fn a_window_takes_only_its_own_values() {
        let whole = Column::i64s(vec![1, 2, 3, 4]);
        whole.window(0, 1, 2).take(&[0, 2]);
    }

    #[test]
    fn booleans_compare_as_truths() {
        let column = Column::from_bytes(&DType::Bool, false, &buffer(&[2, 3, 0])).unwrap();
        let truths: Vec<_> = column.nums().map(Num::truthy).collect();
        assert_eq!(truths, [true, true, false]);
        assert_eq!(
            column.get(0).compare(column.get(1)),
            Some(std::cmp::Ordering::Equal)
        );
    }

    #[test]
    fn bytes_round_trip_in_their_width() {
        let (dtype, _) = DType::parse("<i2").unwrap();
        let bytes = [1u8, 0, 255, 255];
        let column = Column::from_bytes(&dtype, false, &buffer(&bytes)).unwrap();
        assert!(matches!(column, Column::I16(_)));
        let ints: Vec<_> = column.nums().map(Num::int_value).collect();
        assert_eq!(ints, [Some(1), Some(-1)]);
        assert_eq!(column.to_bytes(), bytes);
    }

    #[test]
    fn native_bytes_are_read_in_place() {
        // aligned for their type, as an allocator gives them outside Miri
        let held = buffer(&1.5f32.to_le_bytes());
        let column = Column::from_bytes(&DType::Float(FloatTy::F32), false, &held).unwrap();
        let aligned = held.bytes().as_ptr().align_offset(4) == 0;
        assert!(!aligned || Arc::ptr_eq(column.layout().0, &held));
        assert_eq!(column.get(0).as_f64(), 1.5);
    }

    #[test]
    fn big_endian_reads_natively() {
        let (dtype, big) = DType::parse(">f8").unwrap();
        let column = Column::from_bytes(&dtype, big, &buffer(&1.5f64.to_be_bytes())).unwrap();
        assert_eq!(column, Column::f64s(vec![1.5]));
    }

    #[test]
    fn casts_wrap_and_round() {
        let column = Column::f64s(vec![1.5, -1.5, 300.7]);
        let out = column.cast(&DType::Int(IntTy::U8)).unwrap();
        assert_eq!(out.to_bytes(), [1, 255, 44]);
    }

    /// Columns of every dtype holding edge values.
    fn every_dtype() -> Vec<Column> {
        let nums = [0, -1, 300, 1 << 62].map(Num::PyInt);
        let floats = [1.5, f64::NAN, -0.0, 1e300, -2.5].map(Num::PyFloat);
        let descrs = [
            "|b1", "|i1", "<i2", "<i4", "<i8", "|u1", "<u2", "<u4", "<u8", "<f4", "<f8", "<M8[ns]",
            "<m8[s]", "<M8[D]",
        ];
        descrs
            .iter()
            .map(|d| {
                let dtype = DType::parse(d).unwrap().0;
                Column::from_nums(&dtype, nums.iter().chain(&floats).copied()).unwrap()
            })
            .collect()
    }

    /// Bounds of every kind numpy compares labels with.
    fn every_bound() -> Vec<Option<Num>> {
        let day = TimeTy {
            unit: crate::values::TimeUnit::D,
            ..TimeTy::ns(false)
        };
        let nums = [
            Num::PyInt(0),
            Num::PyInt(300),
            Num::PyInt(1 << 70),
            Num::PyFloat(1.5),
            Num::PyFloat(f64::NAN),
            Num::Float(0.5, FloatTy::F32),
            Num::f64(-0.0),
            Num::Int(5, IntTy::I8),
            Num::Int(u64::MAX as i128, IntTy::U64),
            Num::Bool(true),
            Num::ns(5, false),
            Num::ns(-5, true),
            Num::Time(1, day),
            Num::ns(NAT, false),
        ];
        nums.into_iter().map(Some).chain([None]).collect()
    }

    #[test]
    fn typed_loops_answer_as_numbers_do() {
        let order = |a: &Num, b: &Num| {
            let last = a.is_null().cmp(&b.is_null());
            last.then(a.compare(*b).unwrap_or(Order::Equal))
        };
        for column in every_dtype() {
            for low in every_bound() {
                for high in every_bound() {
                    let held = |v: Num| low.is_none_or(|x| v.ge(x)) && high.is_none_or(|x| v.le(x));
                    let expected: Vec<bool> = column.nums().map(held).collect();
                    assert_eq!(
                        column.within(low, high),
                        expected,
                        "{column:?} {low:?} {high:?}"
                    );
                }
            }
            for other in every_dtype() {
                let dtype = other.dtype();
                let expected = Column::from_nums(&dtype, column.nums()).unwrap();
                assert_eq!(
                    column.cast(&dtype).unwrap(),
                    expected,
                    "{column:?} as {dtype}"
                );
            }
            let mut sorted: Vec<Num> = column.nums().collect();
            sorted.sort_by(order);
            let typed: Vec<Num> = column.sorted().nums().collect();
            let alike = |(a, b): (&Num, &Num)| a.num_eq(*b) || (a.is_null() && b.is_null());
            assert!(sorted.iter().zip(&typed).all(alike), "{column:?}");
            for upper in [false, true] {
                let extreme = column.nums().filter(|v| !v.is_null()).reduce(|best, v| {
                    let better = if upper { v.gt(best) } else { v.lt(best) };
                    if better { v } else { best }
                });
                let expected = extreme.unwrap_or(column.get(0));
                assert!(column.nan_extreme(upper).same(expected), "{column:?}");
            }
            let probes = column.window(1, 2, 4);
            let expected: Vec<bool> = column
                .nums()
                .map(|v| probes.nums().any(|p| p.num_eq(v)))
                .collect();
            assert_eq!(column.isin(&probes), expected, "{column:?}");
        }
    }

    #[test]
    fn windows_step_backwards_without_copying() {
        let column = Column::i64s(vec![0, 1, 2, 3, 4]);
        let out = column.window(4, -2, 3);
        assert!(Arc::ptr_eq(out.layout().0, column.layout().0));
        assert_eq!(out, Column::i64s(vec![4, 2, 0]));
        assert_eq!(out.window(1, -1, 2), Column::i64s(vec![2, 4]));
        // a one-value window's stride steps nothing, however far it reaches
        let far = Column::i64s(vec![7]).window(0, 1 << 62, 1).window(0, 4, 1);
        assert_eq!(far, Column::i64s(vec![7]));
    }

    #[test]
    fn owned_bytes_count_engine_buffers() {
        let column = Column::f64s(vec![0.0; 1000]);
        let view = column.window(0, 2, 500);
        drop(column);
        // a window keeps its buffer: the count only falls once both are gone
        let (buffer, _, _) = view.layout();
        assert_eq!(Arc::strong_count(buffer), 1);
        assert!(owned_bytes() >= 8000);
    }

    #[test]
    fn a_stretch_of_values_keeps_its_bytes_in_place() {
        let whole = Column::i64s(vec![0, 1, 2, 3, 4]);
        let held = whole.window(1, 1, 3).contiguous();
        assert_eq!(
            held.bytes().as_ptr(),
            whole.layout().0.bytes()[8..].as_ptr()
        );
        drop(whole);
        let read = Column::from_bytes(&DType::I64, false, &held).unwrap();
        assert_eq!(read, Column::i64s(vec![1, 2, 3]));
        // the stretch is a part of the whole's buffer, as itself
        assert!(held.as_any().is::<Part>());
        // all of a buffer is that buffer
        let all = Column::i64s(vec![0, 1, 2]);
        assert!(Arc::ptr_eq(&all.contiguous(), all.layout().0));
    }

    #[test]
    fn an_empty_window_starts_where_it_was_asked() {
        let column = Column::i64s(vec![0, 1, 2]);
        let out = column.window(2, -1, 0);
        assert_eq!((out.len(), out.layout().1), (0, 0));
        assert!(out.is_empty() && !column.is_empty());
        if let (Column::I64(values), Column::I64(all)) = (&out, &column) {
            assert!(values.is_empty() && !all.is_empty());
        }
        assert_eq!(out.get_or_zero().int_value(), Some(0));
        assert_eq!(column.window(1, 1, 2).get_or_zero().int_value(), Some(1));
    }

    #[test]
    fn python_numbers_and_text_are_no_column() {
        let ints = Column::i64s(vec![1, 2]);
        assert_eq!(Column::from_nums(&DType::Str(3), [Num::i64(1)]), None);
        assert_eq!(ints.cast(&DType::Str(3)), None);
        // a number cast to a time is NaT where it holds no ticks
        let ns = DType::ns(true);
        let made = Column::from_nums(&ns, [Num::f64(f64::NAN), Num::ns(5, true)]).unwrap();
        assert_eq!(made, Column::times(vec![NAT, 5], TimeTy::ns(true)));
    }

    #[test]
    fn columns_of_other_lengths_differ() {
        let a = Column::i64s(vec![1, 2]);
        assert!(!a.array_equal(&Column::i64s(vec![1]), true));
        assert!(a.array_equal(&Column::i64s(vec![1, 2]), true));
        assert_ne!(a, Column::i64s(vec![1, 3]));
        // np.array_equal(a, b, equal_nan=True) pairs a NaN only with a NaN
        let (nan, one) = (Column::f64s(vec![f64::NAN]), Column::f64s(vec![1.0]));
        assert!(nan.array_equal(&nan, true) && !nan.array_equal(&nan, false));
        assert!(!nan.array_equal(&one, true) && !one.array_equal(&nan, true));
    }

    #[test]
    fn debug_shows_the_dtype_and_first_values() {
        let text = format!("{:?}", Column::i64s((0..10).collect()));
        assert!(text.starts_with("Column<int64>["), "{text}");
        assert_eq!(text.matches("Int(").count(), 8, "{text}");
    }
}
