//! Attribute values as h5py gives them to a reader, which a kernel puts in
//! the attrs it builds.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::values::{Num, Store};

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

/// An object's attributes by name, in h5py's order (by name).
pub type Attrs = BTreeMap<String, Value>;
