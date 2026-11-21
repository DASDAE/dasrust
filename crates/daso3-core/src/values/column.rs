//! Typed, native-order arrays of numbers, read from and written to the
//! bytes numpy holds.

use super::dtype::{DType, FloatTy, IntTy, NumTy, TimeTy};
use super::num::Num;

/// The labels of an array, flattened in C order, in a native type wide
/// enough for their dtype. Every integer type but uint64 is held as i64,
/// and float32 values as the float64s they are exactly.
#[derive(Clone, Debug, PartialEq)]
pub enum Column {
    Bool(Vec<bool>),
    Int(Vec<i64>, IntTy),
    U64(Vec<u64>),
    Float(Vec<f64>, FloatTy),
    Time(Vec<i64>, TimeTy),
}

fn chunks<const N: usize>(bytes: &[u8], big: bool) -> impl Iterator<Item = [u8; N]> + '_ {
    bytes.chunks_exact(N).map(move |c| {
        let mut out: [u8; N] = c.try_into().expect("chunks_exact gives N bytes");
        if big {
            out.reverse();
        }
        out
    })
}

impl Column {
    /// The values numpy bytes of `dtype` hold, or None for a dtype the
    /// engine does not compute with.
    pub fn from_bytes(dtype: &DType, big: bool, bytes: &[u8]) -> Option<Column> {
        Some(match dtype {
            DType::Bool => Column::Bool(bytes.iter().map(|b| *b != 0).collect()),
            DType::Int(t) if t.bits == 64 && !t.signed => {
                Column::U64(chunks::<8>(bytes, big).map(u64::from_le_bytes).collect())
            }
            DType::Int(t) => Column::Int(
                match (t.bits, t.signed) {
                    (8, true) => bytes.iter().map(|b| *b as i8 as i64).collect(),
                    (8, false) => bytes.iter().map(|b| *b as i64).collect(),
                    (16, true) => chunks::<2>(bytes, big)
                        .map(|c| i16::from_le_bytes(c) as i64)
                        .collect(),
                    (16, false) => chunks::<2>(bytes, big)
                        .map(|c| u16::from_le_bytes(c) as i64)
                        .collect(),
                    (32, true) => chunks::<4>(bytes, big)
                        .map(|c| i32::from_le_bytes(c) as i64)
                        .collect(),
                    (32, false) => chunks::<4>(bytes, big)
                        .map(|c| u32::from_le_bytes(c) as i64)
                        .collect(),
                    _ => chunks::<8>(bytes, big).map(i64::from_le_bytes).collect(),
                },
                *t,
            ),
            DType::Float(FloatTy::F32) => Column::Float(
                chunks::<4>(bytes, big)
                    .map(|c| f32::from_le_bytes(c) as f64)
                    .collect(),
                FloatTy::F32,
            ),
            DType::Float(FloatTy::F64) => Column::Float(
                chunks::<8>(bytes, big).map(f64::from_le_bytes).collect(),
                FloatTy::F64,
            ),
            DType::Time(t) => Column::Time(
                chunks::<8>(bytes, big).map(i64::from_le_bytes).collect(),
                *t,
            ),
            DType::Str(_) | DType::Opaque(_) => return None,
        })
    }

    /// The values as native little-endian numpy bytes of `self.dtype()`.
    pub fn to_bytes(&self) -> Vec<u8> {
        match self {
            Column::Bool(v) => v.iter().map(|b| *b as u8).collect(),
            Column::U64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Column::Int(v, t) => {
                let width = (t.bits / 8) as usize;
                v.iter()
                    .flat_map(|x| x.to_le_bytes().into_iter().take(width))
                    .collect()
            }
            Column::Float(v, FloatTy::F32) => {
                v.iter().flat_map(|x| (*x as f32).to_le_bytes()).collect()
            }
            Column::Float(v, FloatTy::F64) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Column::Time(v, _) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    }

    /// Write the values as native little-endian numpy bytes into `out`,
    /// which holds exactly `len * itemsize` bytes.
    pub fn write_bytes(&self, out: &mut [u8]) {
        fn fill<const N: usize, T: Copy>(
            out: &mut [u8],
            values: &[T],
            bytes: impl Fn(T) -> [u8; N],
        ) {
            for (chunk, v) in out.chunks_exact_mut(N).zip(values) {
                chunk.copy_from_slice(&bytes(*v));
            }
        }
        match self {
            Column::Float(v, FloatTy::F64) => fill(out, v, f64::to_le_bytes),
            Column::Float(v, FloatTy::F32) => fill(out, v, |x: f64| (x as f32).to_le_bytes()),
            Column::Time(v, _) => fill(out, v, i64::to_le_bytes),
            Column::Int(v, t) if t.bits == 64 => fill(out, v, i64::to_le_bytes),
            other => out.copy_from_slice(&other.to_bytes()),
        }
    }

    pub fn dtype(&self) -> DType {
        match self {
            Column::Bool(_) => DType::Bool,
            Column::Int(_, t) => DType::Int(*t),
            Column::U64(_) => DType::Int(IntTy::U64),
            Column::Float(_, t) => DType::Float(*t),
            Column::Time(_, t) => DType::Time(*t),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Column::Bool(v) => v.len(),
            Column::Int(v, _) | Column::Time(v, _) => v.len(),
            Column::U64(v) => v.len(),
            Column::Float(v, _) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// One value, as the numpy scalar indexing would give.
    pub fn get(&self, index: usize) -> Num {
        match self {
            Column::Bool(v) => Num::Bool(v[index]),
            Column::Int(v, t) => Num::Int(v[index] as i128, *t),
            Column::U64(v) => Num::Int(v[index] as i128, IntTy::U64),
            Column::Float(v, t) => Num::Float(v[index], *t),
            Column::Time(v, t) => Num::Time(v[index], *t),
        }
    }

    /// An empty column of a numeric dtype, with room for `capacity`.
    pub fn empty(dtype: &DType, capacity: usize) -> Option<Column> {
        Some(match dtype {
            DType::Bool => Column::Bool(Vec::with_capacity(capacity)),
            DType::Int(t) if t.bits == 64 && !t.signed => Column::U64(Vec::with_capacity(capacity)),
            DType::Int(t) => Column::Int(Vec::with_capacity(capacity), *t),
            DType::Float(t) => Column::Float(Vec::with_capacity(capacity), *t),
            DType::Time(t) => Column::Time(Vec::with_capacity(capacity), *t),
            _ => return None,
        })
    }

    /// Append a number, cast to the column's dtype as `astype` casts.
    pub fn push(&mut self, value: Num) {
        match self {
            Column::Bool(v) => v.push(value.truthy()),
            Column::Int(v, t) => v.push(value.cast(NumTy::Int(*t)).int_value().unwrap_or(0) as i64),
            Column::U64(v) => {
                v.push(value.cast(NumTy::Int(IntTy::U64)).int_value().unwrap_or(0) as u64)
            }
            Column::Float(v, t) => v.push(value.cast(NumTy::Float(*t)).as_f64()),
            Column::Time(v, t) => v.push(match value.cast(NumTy::Time(*t)) {
                Num::Time(x, _) => x,
                _ => unreachable!("a cast to time gives a time"),
            }),
        }
    }

    /// The numbers cast into a column of `dtype`.
    pub fn from_nums(dtype: &DType, values: impl IntoIterator<Item = Num>) -> Option<Column> {
        let values = values.into_iter();
        let mut out = Column::empty(dtype, values.size_hint().0)?;
        for value in values {
            out.push(value);
        }
        Some(out)
    }

    /// The values `first, first + stride, ...` (count of them).
    pub fn window(&self, first: usize, stride: isize, count: usize) -> Column {
        fn take<T: Copy>(v: &[T], first: usize, stride: isize, count: usize) -> Vec<T> {
            (0..count)
                .map(|k| v[(first as isize + k as isize * stride) as usize])
                .collect()
        }
        match self {
            Column::Bool(v) => Column::Bool(take(v, first, stride, count)),
            Column::Int(v, t) => Column::Int(take(v, first, stride, count), *t),
            Column::U64(v) => Column::U64(take(v, first, stride, count)),
            Column::Float(v, t) => Column::Float(take(v, first, stride, count), *t),
            Column::Time(v, t) => Column::Time(take(v, first, stride, count), *t),
        }
    }

    /// Values gathered at positions, which must be in range.
    pub fn take(&self, positions: &[usize]) -> Column {
        fn pick<T: Copy>(v: &[T], positions: &[usize]) -> Vec<T> {
            positions.iter().map(|i| v[*i]).collect()
        }
        match self {
            Column::Bool(v) => Column::Bool(pick(v, positions)),
            Column::Int(v, t) => Column::Int(pick(v, positions), *t),
            Column::U64(v) => Column::U64(pick(v, positions)),
            Column::Float(v, t) => Column::Float(pick(v, positions), *t),
            Column::Time(v, t) => Column::Time(pick(v, positions), *t),
        }
    }

    /// The first value, or a zero of the dtype for an empty column.
    pub fn get_or_zero(&self) -> Num {
        if self.is_empty() {
            Column::from_nums(&self.dtype(), [Num::PyInt(0)])
                .expect("numeric")
                .get(0)
        } else {
            self.get(0)
        }
    }

    /// Every value as a number.
    pub fn nums(&self) -> impl Iterator<Item = Num> + '_ {
        (0..self.len()).map(|i| self.get(i))
    }

    /// The column cast to another numeric dtype (`astype`).
    pub fn cast(&self, dtype: &DType) -> Option<Column> {
        if &self.dtype() == dtype {
            return Some(self.clone());
        }
        Column::from_nums(dtype, self.nums())
    }

    /// The columns joined, cast to `dtype` (`np.concatenate(..).astype`).
    pub fn concat(dtype: &DType, parts: &[Column]) -> Option<Column> {
        let total = parts.iter().map(Column::len).sum();
        let mut out = Column::empty(dtype, total)?;
        for part in parts {
            if &part.dtype() == dtype {
                out.extend_same(part);
            } else {
                for value in part.nums() {
                    out.push(value);
                }
            }
        }
        Some(out)
    }

    fn extend_same(&mut self, other: &Column) {
        match (self, other) {
            (Column::Bool(a), Column::Bool(b)) => a.extend_from_slice(b),
            (Column::Int(a, _), Column::Int(b, _)) | (Column::Time(a, _), Column::Time(b, _)) => {
                a.extend_from_slice(b)
            }
            (Column::U64(a), Column::U64(b)) => a.extend_from_slice(b),
            (Column::Float(a, _), Column::Float(b, _)) => a.extend_from_slice(b),
            _ => unreachable!("columns of one dtype"),
        }
    }

    /// Whether two columns hold the same values (`np.array_equal`), NaN
    /// matching NaN when `equal_nan`.
    pub fn array_equal(&self, other: &Column, equal_nan: bool) -> bool {
        if self.len() != other.len() {
            return false;
        }
        match (self, other) {
            (Column::Float(a, _), Column::Float(b, _)) => a
                .iter()
                .zip(b)
                .all(|(x, y)| x == y || (equal_nan && x.is_nan() && y.is_nan())),
            (Column::Int(a, _), Column::Int(b, _)) => a == b,
            (Column::Time(a, ta), Column::Time(b, tb)) if ta == tb => a
                .iter()
                .zip(b)
                .all(|(x, y)| x == y && (*x != super::num::NAT || equal_nan)),
            _ => self
                .nums()
                .zip(other.nums())
                .all(|(x, y)| x.num_eq(y) || (equal_nan && x.is_null() && y.is_null())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_round_trip() {
        let (dtype, _) = DType::parse("<i2").unwrap();
        let bytes = [1u8, 0, 255, 255];
        let column = Column::from_bytes(&dtype, false, &bytes).unwrap();
        assert_eq!(column, Column::Int(vec![1, -1], IntTy::I16));
        assert_eq!(column.to_bytes(), bytes);
    }

    #[test]
    fn big_endian_reads_natively() {
        let (dtype, big) = DType::parse(">f8").unwrap();
        let column = Column::from_bytes(&dtype, big, &1.5f64.to_be_bytes()).unwrap();
        assert_eq!(column, Column::Float(vec![1.5], FloatTy::F64));
    }

    #[test]
    fn casts_wrap_and_round() {
        let column = Column::Float(vec![1.5, -1.5, 300.7], FloatTy::F64);
        let out = column.cast(&DType::Int(IntTy::U8)).unwrap();
        assert_eq!(out, Column::Int(vec![1, 255, 44], IntTy::U8));
    }

    #[test]
    fn windows_step_backwards() {
        let column = Column::Int(vec![0, 1, 2, 3, 4], IntTy::I64);
        assert_eq!(
            column.window(4, -2, 3),
            Column::Int(vec![4, 2, 0], IntTy::I64)
        );
    }
}
