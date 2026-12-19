//! Python's view of HDF5 values as h5py gives them: `str()` of numpy
//! values, `unbyte`, one-element unpacking, `float()` of text, and a scalar
//! dataset's `[()]`. Where Python's answer is not certain here, asked.

use super::ask;
use crate::io::detect::{Answer, D};
use crate::io::h5::{Elem, Obj, Value, values};
use crate::values::{FloatTy, Num};

/// Python's `repr` of bytes, which `str()` of numpy bytes gives.
fn bytes_repr(b: &[u8]) -> String {
    let quote = if b.contains(&b'\'') && !b.contains(&b'"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from("b");
    out.push(quote);
    for &x in b {
        match x {
            b'\\' => out.push_str("\\\\"),
            b'\t' => out.push_str("\\t"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            x if x as char == quote => {
                out.push('\\');
                out.push(quote);
            }
            0x20..=0x7e => out.push(x as char),
            x => out.push_str(&format!("\\x{x:02x}")),
        }
    }
    out.push(quote);
    out
}

/// `str` of a float as numpy prints it: the shortest digits that read back,
/// positional between 1e-4 and 1e16; asked for any other notation.
fn float_str(x: f64, width: FloatTy) -> D<String> {
    let a = x.abs();
    if !x.is_finite() || (a != 0.0 && !(1e-4..1e16).contains(&a)) {
        return ask("a float printed in another notation");
    }
    Ok(match width {
        FloatTy::F32 => format!("{:?}", x as f32),
        FloatTy::F64 => format!("{x:?}"),
    })
}

/// `str(x)` of a value as h5py gives it.
pub fn py_str(v: &Value) -> D<String> {
    match v {
        Value::Text(s) => Ok(s.clone()),
        Value::Bytes(b) => Ok(bytes_repr(b)),
        Value::Number(Num::Bool(x)) => Ok(if *x { "True" } else { "False" }.into()),
        Value::Number(Num::Int(x, _)) => Ok(x.to_string()),
        Value::Number(Num::Float(x, width)) => float_str(*x, *width),
        _ => ask("str of an array"),
    }
}

/// `unbyte(x)`: the text of a string value, None for a number; bytes that
/// are not UTF-8 raise in Python, which is no.
pub fn unbyte(v: &Value) -> D<Option<String>> {
    match v {
        Value::Text(s) => Ok(Some(s.clone())),
        Value::Bytes(b) => match String::from_utf8(b.clone()) {
            Ok(s) => Ok(Some(s)),
            Err(_) => Err(Answer::No),
        },
        Value::Number(..) => Ok(None),
        _ => ask("an array where a string may be"),
    }
}

/// `str(unbyte(x))`.
pub fn str_unbyte(v: &Value) -> D<String> {
    match unbyte(v)? {
        Some(s) => Ok(s),
        None => py_str(v),
    }
}

/// `_maybe_unpack(x)`: a one-element array's element.
pub fn unpack(v: &Value) -> Value {
    match v {
        Value::Numbers(store) if store.size() == 1 => match store.column() {
            Some(column) => Value::Number(column.get(0)),
            None => v.clone(),
        },
        Value::Strings {
            vlen, items, shape, ..
        } if items.len() == 1 && shape.iter().product::<u64>() == 1 => {
            if *vlen {
                Value::Text(String::from_utf8_lossy(&items[0]).into_owned())
            } else {
                Value::Bytes(items[0].clone())
            }
        }
        other => other.clone(),
    }
}

/// Whether `unbyte(x) == text`.
pub fn text_is(v: &Value, text: &str) -> D<bool> {
    Ok(unbyte(v)?.as_deref() == Some(text))
}

/// A scalar dataset's value as `dataset[()]` gives it: h5py reads a
/// variable-length string dataset as bytes.
pub fn scalar_value(o: &Obj) -> D<Value> {
    let Some((ds, info)) = o.dataset() else {
        // indexing a group with () raises
        return Err(Answer::No);
    };
    if !info.shape.is_empty() {
        return ask("a dataset of values where one is read");
    }
    let raw = || ds.read_raw_bytes().map_err(|e| Answer::Ask(e.to_string()));
    match info.elem {
        Elem::Num(num, big) => match values::decode(&raw()?, num, big).as_slice() {
            [x] => Ok(Value::Number(*x)),
            _ => ask("an unread number"),
        },
        Elem::Fixed(n, padding) => match raw()?.get(..n) {
            Some(b) => Ok(Value::Bytes(values::fixed_bytes(b, padding))),
            None => ask("a short string"),
        },
        Elem::Vlen => match ds.read_strings() {
            Ok(v) if v.len() == 1 => Ok(Value::Bytes(v[0].clone().into_bytes())),
            _ => ask("an unread string"),
        },
        Elem::Other => ask("a value of a type not read natively"),
    }
}

/// Python's `float(text)` for plain decimal text; asked for any other
/// spelling Python reads (underscores, "inf", other digits).
pub fn parse_float(text: &str) -> D<f64> {
    let s = text.trim_matches(|c: char| c.is_ascii_whitespace());
    let plain = !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_digit() || matches!(c, '+' | '-' | '.' | 'e' | 'E'));
    if !plain {
        return ask("a number spelled otherwise");
    }
    // not a float: Python raises ValueError too
    s.parse::<f64>().map_err(|_| Answer::No)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reprs() {
        assert_eq!(bytes_repr(b"2.0"), "b'2.0'");
        assert_eq!(bytes_repr(b"a'b"), "b\"a'b\"");
        assert_eq!(bytes_repr(b"a'\"b\x00"), "b'a\\'\"b\\x00'");
        assert_eq!(float_str(4.0, FloatTy::F64).unwrap(), "4.0");
        assert_eq!(float_str(0.1, FloatTy::F32).unwrap(), "0.1");
        assert_eq!(float_str(1e-4, FloatTy::F64).unwrap(), "0.0001");
        assert!(float_str(1e16, FloatTy::F64).is_err());
        assert_eq!(parse_float(" 1.0 ").unwrap(), 1.0);
        assert!(matches!(parse_float("1_0"), Err(Answer::Ask(_))));
        assert!(matches!(parse_float("1.0.0"), Err(Answer::No)));
    }
}
