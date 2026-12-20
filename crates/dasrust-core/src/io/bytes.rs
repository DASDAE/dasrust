//! Typed values read from a file's bytes, for the formats that are not
//! HDF5: header fields at offsets in a byte order, values read in turn,
//! and blocks of samples placed into a buffer of native ones.

use super::decline::{Decline, Result, declined};
use super::file::File;
use crate::coords::stored::exact_fraction;
use crate::values::Frac;
use crate::values::exact::decimal;

/// Whether Python's `str.isspace` holds for a character: Unicode's
/// white space and the four information separators.
pub fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// A byte order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    Little,
    Big,
}

impl Order {
    /// The machine's own.
    pub const NATIVE: Order = if cfg!(target_endian = "big") {
        Order::Big
    } else {
        Order::Little
    };
}

/// `len` bytes of a file at `at`, declined where the file ends first.
pub fn read(file: &File, at: u64, len: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    if out.try_reserve_exact(len).is_err() {
        return declined("a read too large to hold");
    }
    out.resize(len, 0);
    read_into(file, at, &mut out)?;
    Ok(out)
}

/// A file's bytes at `at` into all of `out`, declined where the file ends
/// first.
pub fn read_into(file: &File, at: u64, out: &mut [u8]) -> Result<()> {
    let end = at.checked_add(out.len() as u64);
    if end.is_none_or(|end| end > file.stat.size) {
        return declined("a read past the end of the file");
    }
    file.read_at(out, at)
        .map_err(|e| Decline::new(e.to_string()))
}

/// A float as a file stores it, for the number it was stored for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stored {
    Single(f32),
    Double(f64),
}

impl Stored {
    pub fn value(self) -> f64 {
        match self {
            Stored::Single(x) => x.into(),
            Stored::Double(x) => x,
        }
    }

    /// The simple fraction the value holds exactly, if there is one.
    pub fn simple(self) -> Result<Option<Frac>> {
        match exact_fraction(self.value()) {
            Some(found) => Ok(found.filter(|x| x.num != 0)),
            None => declined("a value past the fractions held"),
        }
    }

    /// `_exact` of dascore's SAC reader: the simple fraction, else the
    /// shortest decimal of its precision (`Fraction(str(value))`).
    pub fn exact(self) -> Result<Frac> {
        if let Some(simple) = self.simple()? {
            return Ok(simple);
        }
        let text = match self {
            Stored::Single(x) => format!("{x:e}"),
            Stored::Double(x) => format!("{x:e}"),
        };
        decimal(&text).ok_or_else(|| Decline::new("a decimal past the fractions held"))
    }
}

/// A fixed-size value read from bytes in a byte order.
pub trait Value: Sized + Copy {
    const SIZE: usize;
    fn read(bytes: &[u8], order: Order) -> Self;
}

macro_rules! values {
    ($($t:ty),*) => {$(
        impl Value for $t {
            const SIZE: usize = std::mem::size_of::<$t>();
            fn read(bytes: &[u8], order: Order) -> $t {
                let b = bytes[..Self::SIZE].try_into().expect("the value's size");
                match order {
                    Order::Little => <$t>::from_le_bytes(b),
                    Order::Big => <$t>::from_be_bytes(b),
                }
            }
        }
    )*};
}

values!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64);

/// A block of a file's bytes, its fields read at offsets in one order.
pub struct Header {
    pub bytes: Vec<u8>,
    pub order: Order,
}

impl Header {
    /// `len` bytes of a file at `at`.
    pub fn read(file: &File, at: u64, len: usize, order: Order) -> Result<Header> {
        Ok(Header {
            bytes: read(file, at, len)?,
            order,
        })
    }

    /// The value at `at`, in this header's order.
    pub fn get<T: Value>(&self, at: usize) -> T {
        T::read(&self.bytes[at..at + T::SIZE], self.order)
    }

    /// The bytes `at..at + len`.
    pub fn slice(&self, at: usize, len: usize) -> &[u8] {
        &self.bytes[at..at + len]
    }
}

/// Values read in turn from a file, through a buffer filled as they are.
pub struct Cursor<'a> {
    file: &'a File,
    order: Order,
    /// Where the next value starts.
    pub at: u64,
    held: Vec<u8>,
    held_at: u64,
}

/// What one fill of a cursor's buffer reads at least.
const FILL: usize = 64 * 1024;

impl<'a> Cursor<'a> {
    pub fn new(file: &'a File, at: u64, order: Order) -> Cursor<'a> {
        Cursor {
            file,
            order,
            at,
            held: vec![],
            held_at: 0,
        }
    }

    /// The next `len` bytes, declined where the file ends first.
    pub fn take(&mut self, len: usize) -> Result<&[u8]> {
        let end = self
            .at
            .checked_add(len as u64)
            .ok_or_else(|| Decline::new("a length past the address space"))?;
        if end > self.file.stat.size {
            return declined("a value past the end of the file");
        }
        let held_end = self.held_at + self.held.len() as u64;
        if self.at < self.held_at || end > held_end {
            let room = (self.file.stat.size - self.at).min(len.max(FILL) as u64);
            self.held = read(self.file, self.at, room as usize)?;
            self.held_at = self.at;
        }
        let start = (self.at - self.held_at) as usize;
        self.at = end;
        Ok(&self.held[start..start + len])
    }

    /// The byte order values are read in.
    pub fn order(&self) -> Order {
        self.order
    }

    /// The next value.
    pub fn get<T: Value>(&mut self) -> Result<T> {
        let order = self.order;
        Ok(T::read(self.take(T::SIZE)?, order))
    }

    /// Move past `len` bytes, declined for a move before the file's start.
    pub fn skip(&mut self, len: i64) -> Result<()> {
        self.at = self
            .at
            .checked_add_signed(len)
            .ok_or_else(|| Decline::new("a move before the file's start"))?;
        Ok(())
    }
}

/// Samples of `item` bytes in `order`, made native in place.
pub fn to_native(samples: &mut [u8], item: usize, order: Order) {
    if order != Order::NATIVE && item > 1 {
        for sample in samples.chunks_exact_mut(item) {
            sample.reverse();
        }
    }
}

/// A block's shape and strides, in samples.
#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub rows: usize,
    pub cols: usize,
    pub row_stride: usize,
    pub col_stride: usize,
}

impl Block {
    /// A C-order block of `cols` columns.
    pub fn rows_of(rows: usize, cols: usize) -> Block {
        Block {
            rows,
            cols,
            row_stride: cols,
            col_stride: 1,
        }
    }
}

/// Copy a block of samples of `item` bytes from `from` (laid out as
/// `src`) to `to` (laid out as `dst`), both the same rows and columns.
pub fn place(from: &[u8], src: Block, to: &mut [u8], dst: Block, item: usize) -> Result<()> {
    if (src.rows, src.cols) != (dst.rows, dst.cols) {
        return declined("blocks of other shapes");
    }
    if src.rows == 0 || src.cols == 0 {
        return Ok(());
    }
    let last = |b: Block| ((b.rows - 1) * b.row_stride + (b.cols - 1) * b.col_stride + 1) * item;
    if last(src) > from.len() || last(dst) > to.len() {
        return declined("a block past its buffer");
    }
    for r in 0..src.rows {
        if src.col_stride == 1 && dst.col_stride == 1 {
            let (a, b) = (r * src.row_stride * item, r * dst.row_stride * item);
            let n = src.cols * item;
            to[b..b + n].copy_from_slice(&from[a..a + n]);
            continue;
        }
        for c in 0..src.cols {
            let a = (r * src.row_stride + c * src.col_stride) * item;
            let b = (r * dst.row_stride + c * dst.col_stride) * item;
            to[b..b + item].copy_from_slice(&from[a..a + item]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_in_either_order() {
        let bytes = [1u8, 2, 3, 4];
        assert_eq!(i32::read(&bytes, Order::Little), 0x0403_0201);
        assert_eq!(i32::read(&bytes, Order::Big), 0x0102_0304);
        assert_eq!(u16::read(&bytes, Order::Big), 0x0102);
    }

    #[test]
    fn samples_made_native() {
        let mut both: Vec<u8> = [1i16, -2].iter().flat_map(|x| x.to_be_bytes()).collect();
        to_native(&mut both, 2, Order::Big);
        let got: Vec<i16> = both
            .chunks(2)
            .map(|c| i16::from_ne_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(got, [1, -2]);

        let mut native = [1u8, 2, 3, 4];
        to_native(&mut native, 2, Order::NATIVE);
        assert_eq!(native, [1, 2, 3, 4]);
    }

    #[test]
    fn blocks_placed_by_their_strides() {
        // a 2 x 3 block stored column by column, placed in rows
        let from: Vec<u8> = vec![0, 3, 1, 4, 2, 5];
        let src = Block {
            rows: 2,
            cols: 3,
            row_stride: 1,
            col_stride: 2,
        };
        let mut to = vec![9u8; 6];
        place(&from, src, &mut to, Block::rows_of(2, 3), 1).unwrap();
        assert_eq!(to, [0, 1, 2, 3, 4, 5]);
        let mut scattered = vec![9u8; 6];
        place(&to, Block::rows_of(2, 3), &mut scattered, src, 1).unwrap();
        assert_eq!(scattered, from);

        // a block past its buffer is declined, nothing written
        let mut short = vec![9u8; 5];
        assert!(place(&from, src, &mut short, Block::rows_of(2, 3), 1).is_err());
        assert!(short.iter().all(|x| *x == 9));
    }

    #[test]
    fn empty_blocks_leave_the_destination_alone() {
        for (rows, cols) in [(0, 3), (2, 0)] {
            let block = Block::rows_of(rows, cols);
            let mut to = [9u8; 4];
            place(&[], block, &mut to, block, 2).unwrap();
            assert_eq!(to, [9; 4]);
        }
    }

    #[test]
    fn multibyte_blocks_check_both_buffers_before_writing() {
        let from = [0u8, 10, 3, 13, 1, 11, 4, 14, 2, 12, 5, 15];
        let src = Block {
            rows: 2,
            cols: 3,
            row_stride: 1,
            col_stride: 2,
        };
        let dst = Block::rows_of(2, 3);
        let mut to = [9u8; 12];
        place(&from, src, &mut to, dst, 2).unwrap();
        assert_eq!(to, [0, 10, 1, 11, 2, 12, 3, 13, 4, 14, 5, 15]);

        for (available, capacity) in [(11, 12), (12, 11)] {
            let mut short = vec![9u8; capacity];
            assert!(place(&from[..available], src, &mut short, dst, 2).is_err());
            assert!(short.iter().all(|x| *x == 9));
        }
    }

    #[test]
    fn contiguous_rows_skip_padding_in_both_buffers() {
        let from = [0u8, 10, 1, 11, 99, 99, 2, 12, 3, 13, 99, 99];
        let src = Block {
            rows: 2,
            cols: 2,
            row_stride: 3,
            col_stride: 1,
        };
        let dst = Block {
            row_stride: 4,
            ..src
        };
        let mut to = [88u8; 16];
        place(&from, src, &mut to, dst, 2).unwrap();
        assert_eq!(
            to,
            [0, 10, 1, 11, 88, 88, 88, 88, 2, 12, 3, 13, 88, 88, 88, 88]
        );
    }

    #[test]
    fn floats_are_the_fractions_or_decimals_stored() {
        // float32's shortest digits, not its binary value
        assert_eq!(Stored::Single(0.05).exact().unwrap(), Frac::new(1, 20));
        assert_eq!(Stored::Double(1.0 / 3.0).exact().unwrap(), Frac::new(1, 3));
    }
}
