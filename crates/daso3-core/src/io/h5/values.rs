//! Attribute values and dataset element types as h5py gives them: numbers
//! of the numpy type the HDF5 type maps to (h5py's bool enum as a bool),
//! fixed-length strings as bytes, variable-length strings as text, and
//! arrays of either. What h5py maps otherwise (compound, other enums,
//! references, float16, a Null dataspace, sequences, empty arrays) is
//! `Unsupported`, which a reader turns into declining the file.

use std::collections::BTreeMap;
use std::sync::Arc;

use hdf5_reader::{Attribute, ByteOrder, Datatype, StringPadding, StringSize, VarLenKind};

use crate::values::{FloatTy, IntTy, Num, Prim, Store};

/// What a dataset or attribute holds, as h5py reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    /// Numbers of a numpy dtype, stored big-endian or not.
    Num(Prim, bool),
    /// Fixed-length strings of this many bytes (numpy `S`).
    Fixed(usize, StringPadding),
    /// Variable-length strings.
    Vlen,
    Other,
}

impl Elem {
    pub fn of(dt: &Datatype) -> Elem {
        match dt {
            Datatype::String {
                size: StringSize::Fixed(n),
                padding,
                ..
            } => Elem::Fixed(*n as usize, *padding),
            Datatype::String {
                size: StringSize::Variable,
                ..
            }
            | Datatype::VarLen {
                kind: VarLenKind::String,
                ..
            } => Elem::Vlen,
            dt => match num_of(dt) {
                Some((num, order)) => Elem::Num(num, order == ByteOrder::BigEndian),
                None => Elem::Other,
            },
        }
    }

    /// numpy's `dtype.str` of what h5py reads, where this says.
    pub fn descr(self) -> Option<String> {
        Some(match self {
            Elem::Num(num, big) => num.dtype().descr(big),
            Elem::Fixed(n, _) => format!("|S{n}"),
            Elem::Vlen | Elem::Other => return None,
        })
    }
}

/// An attribute's value, as h5py reads it.
#[derive(Clone, Debug)]
pub enum Value {
    /// A numpy scalar.
    Number(Num),
    /// A numpy array of numbers, held as stored: its dtype, byte order and
    /// shape.
    Numbers(Arc<Store>),
    /// A fixed-length string: numpy bytes, as numpy trims them.
    Bytes(Vec<u8>),
    /// A variable-length string: text.
    Text(String),
    /// An array of strings: `S<width>` elements or, `vlen`, an object array
    /// of text.
    Strings {
        vlen: bool,
        width: usize,
        items: Vec<Vec<u8>>,
        shape: Vec<u64>,
    },
    /// What h5py reads as something this does not map.
    Unsupported,
}

impl Value {
    /// The text `unbyte` reads from a string value; None for anything else,
    /// or bytes that are not UTF-8.
    pub fn text(&self) -> Option<String> {
        match self {
            Value::Text(x) => Some(x.clone()),
            Value::Bytes(x) => String::from_utf8(x.clone()).ok(),
            _ => None,
        }
    }

    /// A whole number a scalar holds, as `int(value)` reads it.
    pub fn int(&self) -> Option<i128> {
        match self {
            Value::Number(Num::Int(x, _)) => Some(*x),
            Value::Number(Num::Bool(x)) => Some(*x as i128),
            Value::Number(Num::Float(x, _)) if x.fract() == 0.0 && x.abs() < 1e30 => {
                Some(*x as i128)
            }
            _ => None,
        }
    }
}

/// The numpy type h5py reads an HDF5 number type as, with its byte order;
/// h5py writes a bool as an int8 enum of FALSE = 0 and TRUE = 1.
pub fn num_of(dt: &Datatype) -> Option<(Prim, ByteOrder)> {
    Some(match dt {
        Datatype::FixedPoint {
            size,
            signed,
            byte_order,
        } => {
            let bits = match size {
                1 | 2 | 4 | 8 => size * 8,
                _ => return None,
            };
            let ty = IntTy {
                bits,
                signed: *signed,
            };
            (Prim::Int(ty), *byte_order)
        }
        Datatype::FloatingPoint { size, byte_order } => match size {
            4 => (Prim::Float(FloatTy::F32), *byte_order),
            8 => (Prim::Float(FloatTy::F64), *byte_order),
            _ => return None,
        },
        Datatype::Enum { base, members } => {
            let (num, order) = num_of(base)?;
            let bool_like = num == Prim::Int(IntTy::I8)
                && members.len() == 2
                && members.iter().all(|m| {
                    (m.name == "FALSE" && m.value == [0]) || (m.name == "TRUE" && m.value == [1])
                });
            if !bool_like {
                return None;
            }
            (Prim::Bool, order)
        }
        _ => return None,
    })
}

/// One stored element as a number.
fn element(raw: &[u8], num: Prim, big: bool) -> Num {
    let size = num.size();
    let mut b = [0u8; 8];
    if big {
        for (i, x) in raw[..size].iter().rev().enumerate() {
            b[i] = *x;
        }
    } else {
        b[..size].copy_from_slice(&raw[..size]);
    }
    let u = u64::from_le_bytes(b);
    match num {
        Prim::Bool => Num::Bool(u != 0),
        Prim::Int(t) if t.signed => {
            let shift = 64 - t.bits as u32;
            Num::Int((((u << shift) as i64) >> shift) as i128, t)
        }
        Prim::Int(t) => Num::Int(u as i128, t),
        Prim::Float(FloatTy::F32) => Num::Float(f32::from_bits(u as u32) as f64, FloatTy::F32),
        Prim::Float(FloatTy::F64) => Num::Float(f64::from_bits(u), FloatTy::F64),
    }
}

/// Numbers decoded from their stored bytes.
pub fn decode(raw: &[u8], num: Prim, big: bool) -> Vec<Num> {
    raw.chunks_exact(num.size())
        .map(|c| element(c, num, big))
        .collect()
}

fn trim_nulls(b: &[u8]) -> &[u8] {
    let end = b.iter().rposition(|x| *x != 0).map_or(0, |i| i + 1);
    &b[..end]
}

/// A fixed-length string's bytes as numpy reads them: libhdf5 converts each
/// padding to numpy's null padding, whose trailing nulls numpy drops.
pub fn fixed_bytes(b: &[u8], padding: StringPadding) -> Vec<u8> {
    match padding {
        StringPadding::NullPad => trim_nulls(b).to_vec(),
        StringPadding::NullTerminate => {
            let end = b.iter().position(|x| *x == 0).unwrap_or(b.len());
            b[..end].to_vec()
        }
        StringPadding::SpacePad => {
            let end = b.iter().rposition(|x| *x != b' ').map_or(0, |i| i + 1);
            trim_nulls(&b[..end]).to_vec()
        }
    }
}

/// The text of each variable-length string an attribute holds.
fn strings(a: &Attribute) -> Option<Vec<String>> {
    match &a.decoded_strings {
        Some(v) => Some(v.clone()),
        None => a.read_strings().ok(),
    }
}

/// An attribute's value as h5py reads it.
pub fn value(a: &Attribute) -> Value {
    let scalar = a.shape.is_empty();
    let count: u64 = a.shape.iter().product();
    if !scalar && count == 0 {
        return Value::Unsupported;
    }
    match Elem::of(&a.datatype) {
        Elem::Fixed(n, padding) if scalar => match a.raw_data.get(..n) {
            Some(b) => Value::Bytes(fixed_bytes(b, padding)),
            None => Value::Unsupported,
        },
        Elem::Fixed(n, padding) => match a.raw_data.get(..n * count as usize) {
            Some(raw) if n > 0 => Value::Strings {
                vlen: false,
                width: n,
                items: raw
                    .chunks_exact(n)
                    .map(|b| fixed_bytes(b, padding))
                    .collect(),
                shape: a.shape.clone(),
            },
            _ => Value::Unsupported,
        },
        Elem::Vlen => match strings(a) {
            Some(mut v) if scalar && v.len() == 1 => Value::Text(v.remove(0)),
            Some(v) if !scalar && v.len() as u64 == count => Value::Strings {
                vlen: true,
                width: 0,
                items: v.into_iter().map(String::into_bytes).collect(),
                shape: a.shape.clone(),
            },
            _ => Value::Unsupported,
        },
        Elem::Num(num, big) => numbers(a, num, big, scalar, count),
        // h5py reads a bitfield attribute as the unsigned integers it holds
        Elem::Other => match a.datatype {
            Datatype::Bitfield {
                size: size @ (1 | 2 | 4 | 8),
                byte_order,
            } => {
                let ty = IntTy {
                    bits: size * 8,
                    signed: false,
                };
                let big = byte_order == ByteOrder::BigEndian;
                numbers(a, Prim::Int(ty), big, scalar, count)
            }
            _ => Value::Unsupported,
        },
    }
}

/// An attribute's numbers: one scalar, or an array.
fn numbers(a: &Attribute, num: Prim, big: bool, scalar: bool, count: u64) -> Value {
    if a.raw_data.len() != count as usize * num.size() {
        return Value::Unsupported;
    }
    if scalar {
        return Value::Number(element(&a.raw_data, num, big));
    }
    let mut bytes = a.raw_data.clone();
    if num == Prim::Bool {
        // h5py's bool enum reads any nonzero as True
        bytes.iter_mut().for_each(|b| *b = u8::from(*b != 0));
    }
    let shape = a.shape.iter().map(|&n| n as usize).collect();
    let big = big && num.size() > 1;
    Value::Numbers(Arc::new(Store::new(num.dtype(), big, shape, bytes)))
}

/// Whether a stored datatype's numbers are the standard encoding numpy's
/// dtype holds: an integer or bitfield of full precision at offset 0, an
/// IEEE float, an enum of either. h5py converts any other encoding, which
/// this does not. Non-numeric classes are not judged here.
pub fn standard(raw: &[u8]) -> bool {
    if raw.len() < 8 {
        return false;
    }
    let class = raw[0] & 0x0f;
    let size = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as u64;
    let field = |at: usize, n: usize| -> Option<u64> {
        let bytes = raw.get(at..at + n)?;
        Some(
            bytes
                .iter()
                .rev()
                .fold(0u64, |acc, b| (acc << 8) | *b as u64),
        )
    };
    match class {
        // fixed-point and bitfield: bit offset, bit precision
        0 | 4 => field(8, 2) == Some(0) && field(10, 2) == Some(size * 8),
        // floating point: IEEE single or double, implied leading bit, in
        // little- or big-endian order (bit 6 set is VAX order, or reserved)
        1 => {
            let bits = (raw[1] as u32) | (raw[2] as u32) << 8 | (raw[3] as u32) << 16;
            let ordered = bits & 0x40 == 0;
            let normalized = (bits >> 4) & 0b11 == 2;
            let sign = (bits >> 8) & 0xff;
            let layout = (
                field(8, 2),
                field(10, 2),
                field(12, 1),
                field(13, 1),
                field(14, 1),
                field(15, 1),
                field(16, 4),
            );
            let ieee = match size {
                4 => {
                    layout
                        == (
                            Some(0),
                            Some(32),
                            Some(23),
                            Some(8),
                            Some(0),
                            Some(23),
                            Some(127),
                        )
                }
                8 => {
                    layout
                        == (
                            Some(0),
                            Some(64),
                            Some(52),
                            Some(11),
                            Some(0),
                            Some(52),
                            Some(1023),
                        )
                }
                _ => false,
            };
            ieee && ordered && normalized && sign as u64 == size * 8 - 1
        }
        // enumeration: the base type follows the properties' start
        8 => standard(&raw[8..]),
        _ => true,
    }
}

/// The names of the attributes whose stored numbers are not standard.
pub fn unusual(raw: Vec<hdf5_reader::RawAttribute>) -> Vec<String> {
    raw.iter()
        .filter(|a| !standard(a.raw_datatype()))
        .map(|a| a.name().to_string())
        .collect()
}

/// An object's attributes by name, in h5py's order (by name).
pub type Attrs = BTreeMap<String, Value>;

pub fn attrs(list: Vec<Attribute>) -> Attrs {
    list.into_iter()
        .map(|a| {
            let decoded = value(&a);
            (a.name, decoded)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padding() {
        assert_eq!(fixed_bytes(b"ab\0\0", StringPadding::NullPad), b"ab");
        assert_eq!(fixed_bytes(b"a\0b\0", StringPadding::NullTerminate), b"a");
        assert_eq!(fixed_bytes(b"a b  ", StringPadding::SpacePad), b"a b");
        assert_eq!(fixed_bytes(b"a\0 ", StringPadding::SpacePad), b"a");
    }

    #[test]
    fn numbers() {
        let i16 = Prim::Int(IntTy::I16);
        assert!(matches!(
            decode(&[0xff, 0xfe], i16, false)[0],
            Num::Int(-257, _)
        ));
        assert!(matches!(
            decode(&[0xff, 0xfe], i16, true)[0],
            Num::Int(-2, _)
        ));
        let u8 = Prim::Int(IntTy::U8);
        assert!(matches!(decode(&[200], u8, false)[0], Num::Int(200, _)));
        assert_eq!(
            Elem::Num(Prim::Float(FloatTy::F64), true).descr().unwrap(),
            ">f8"
        );
    }

    #[test]
    fn a_datatype_message_too_short_to_state_a_size_is_not_standard() {
        // class, bit fields and a four-byte size lead every datatype message
        assert!(!standard(&[0x10, 0, 0, 0, 4, 0, 0]));
        assert!(standard(&[0x10, 0, 0, 0, 4, 0, 0, 0, 0, 0, 32, 0]));
    }
}
