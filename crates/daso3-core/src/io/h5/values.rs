//! Attribute values and dataset element types as h5py gives them: numbers
//! of the numpy type the HDF5 type maps to (h5py's bool enum as a bool),
//! fixed-length strings as bytes, variable-length strings as text, and
//! arrays of either. What h5py maps otherwise (compound, other enums,
//! references, float16, a Null dataspace, sequences, empty arrays) is
//! `Unsupported`, which a reader turns into declining the file.

use std::collections::BTreeMap;

use hdf5_reader::{Attribute, ByteOrder, Datatype, StringPadding, StringSize, VarLenKind};

use crate::values::{DType, FloatTy, IntTy, Num};

/// What a dataset or attribute holds, as h5py reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    /// Numbers of a numpy dtype, stored big-endian or not.
    Num(Num0, bool),
    /// Fixed-length strings of this many bytes (numpy `S`).
    Fixed(usize, StringPadding),
    /// Variable-length strings.
    Vlen,
    Other,
}

/// A numeric element type: the numpy dtypes h5py maps numbers to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Num0 {
    Bool,
    Int(IntTy),
    Float(FloatTy),
}

impl Num0 {
    pub fn size(self) -> usize {
        match self {
            Num0::Bool => 1,
            Num0::Int(t) => t.bits as usize / 8,
            Num0::Float(FloatTy::F32) => 4,
            Num0::Float(FloatTy::F64) => 8,
        }
    }

    pub fn dtype(self) -> DType {
        match self {
            Num0::Bool => DType::Bool,
            Num0::Int(t) => DType::Int(t),
            Num0::Float(t) => DType::Float(t),
        }
    }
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
            Elem::Num(Num0::Bool, _) => "|b1".into(),
            Elem::Num(num, big) => {
                let code = match num {
                    Num0::Int(t) => format!("{}{}", if t.signed { 'i' } else { 'u' }, t.bits / 8),
                    Num0::Float(FloatTy::F32) => "f4".into(),
                    Num0::Float(FloatTy::F64) => "f8".into(),
                    Num0::Bool => unreachable!("bools are spelled above"),
                };
                let mark = match (num.size(), big) {
                    (1, _) => '|',
                    (_, false) => '<',
                    (_, true) => '>',
                };
                format!("{mark}{code}")
            }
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
    /// A numpy array of numbers, flattened in C order, with its shape.
    Numbers {
        num: Num0,
        big: bool,
        values: Vec<Num>,
        shape: Vec<u64>,
    },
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

    /// Python's truth of a scalar number.
    pub fn truthy(&self) -> Option<bool> {
        match self {
            Value::Number(x) => Some(x.truthy()),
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
pub fn num_of(dt: &Datatype) -> Option<(Num0, ByteOrder)> {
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
            (Num0::Int(ty), *byte_order)
        }
        Datatype::FloatingPoint { size, byte_order } => match size {
            4 => (Num0::Float(FloatTy::F32), *byte_order),
            8 => (Num0::Float(FloatTy::F64), *byte_order),
            _ => return None,
        },
        Datatype::Enum { base, members } => {
            let (num, order) = num_of(base)?;
            let bool_like = num == Num0::Int(IntTy::I8)
                && members.len() == 2
                && members.iter().all(|m| {
                    (m.name == "FALSE" && m.value == [0]) || (m.name == "TRUE" && m.value == [1])
                });
            if !bool_like {
                return None;
            }
            (Num0::Bool, order)
        }
        _ => return None,
    })
}

/// One stored element as a number.
fn element(raw: &[u8], num: Num0, big: bool) -> Num {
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
        Num0::Bool => Num::Bool(u != 0),
        Num0::Int(t) if t.signed => {
            let shift = 64 - t.bits as u32;
            Num::Int((((u << shift) as i64) >> shift) as i128, t)
        }
        Num0::Int(t) => Num::Int(u as i128, t),
        Num0::Float(FloatTy::F32) => Num::Float(f32::from_bits(u as u32) as f64, FloatTy::F32),
        Num0::Float(FloatTy::F64) => Num::Float(f64::from_bits(u), FloatTy::F64),
    }
}

/// Numbers decoded from their stored bytes.
pub fn decode(raw: &[u8], num: Num0, big: bool) -> Vec<Num> {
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
                numbers(a, Num0::Int(ty), big, scalar, count)
            }
            _ => Value::Unsupported,
        },
    }
}

/// An attribute's numbers: one scalar, or an array.
fn numbers(a: &Attribute, num: Num0, big: bool, scalar: bool, count: u64) -> Value {
    if a.raw_data.len() != count as usize * num.size() {
        return Value::Unsupported;
    }
    let mut values = decode(&a.raw_data, num, big);
    if scalar {
        return Value::Number(values.remove(0));
    }
    Value::Numbers {
        num,
        big,
        values,
        shape: a.shape.clone(),
    }
}

/// An object's attributes by name, in h5py's order (by name).
pub type Attrs = BTreeMap<String, Value>;

pub fn attrs(list: Vec<Attribute>) -> Attrs {
    list.iter().map(|a| (a.name.clone(), value(a))).collect()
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
        let i16 = Num0::Int(IntTy::I16);
        assert!(matches!(
            decode(&[0xff, 0xfe], i16, false)[0],
            Num::Int(-257, _)
        ));
        assert!(matches!(
            decode(&[0xff, 0xfe], i16, true)[0],
            Num::Int(-2, _)
        ));
        let u8 = Num0::Int(IntTy::U8);
        assert!(matches!(decode(&[200], u8, false)[0], Num::Int(200, _)));
        assert_eq!(
            Elem::Num(Num0::Float(FloatTy::F64), true).descr().unwrap(),
            ">f8"
        );
    }
}
