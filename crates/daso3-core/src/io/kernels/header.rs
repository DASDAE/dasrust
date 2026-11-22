//! A file header's values as dascore's readers read them: `unbyte`, one
//! element unpacked (`_maybe_unpack`), Python's `float()`, `int()` and
//! `str()` of them, and `maybe_get_items`. What reads otherwise in Python
//! (an array where a number is read, other spellings) is declined.

use super::found::{Field, Fields};
use crate::io::detect::py;
use crate::io::h5::{Attrs, Decline, Elem, Obj, Result, Value, declined, values};
use crate::values::Num;

/// An attribute, declined where it is missing.
pub fn need<'a>(attrs: &'a Attrs, name: &str) -> Result<&'a Value> {
    attrs
        .get(name)
        .ok_or_else(|| Decline::new(format!("no attribute {name}")))
}

/// `_maybe_unpack(x)`.
pub fn unpack(v: &Value) -> Value {
    py::unpack(v)
}

/// `float(x)` of a value as h5py gives it.
pub fn float_of(v: &Value) -> Result<f64> {
    match v {
        Value::Number(Num::Bool(b)) => Ok(*b as u8 as f64),
        Value::Number(Num::Int(x, _)) => Ok(*x as f64),
        Value::Number(x) => Ok(x.as_f64()),
        Value::Text(_) | Value::Bytes(_) => {
            let text = v
                .text()
                .ok_or_else(|| Decline::new("bytes that are not UTF-8"))?;
            py::parse_float(&text).map_err(|_| Decline::new("a number spelled otherwise"))
        }
        _ => declined("float() of an array"),
    }
}

/// `int(x)` of a value as h5py gives it.
pub fn int_of(v: &Value) -> Result<i128> {
    match v {
        Value::Number(Num::Bool(b)) => Ok(*b as i128),
        Value::Number(Num::Int(x, _)) => Ok(*x),
        Value::Number(x) => {
            let f = x.as_f64();
            if !f.is_finite() || f.abs() >= 1e30 {
                return declined("int() of a float out of range");
            }
            Ok(f.trunc() as i128)
        }
        Value::Text(_) => {
            let text = v.text().unwrap_or_default();
            let t = text.trim_matches(|c: char| c.is_ascii_whitespace());
            let digits = t.strip_prefix(['+', '-']).unwrap_or(t);
            if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
                return declined("an integer spelled otherwise");
            }
            t.parse()
                .map_err(|_| Decline::new("an integer out of range"))
        }
        _ => declined("int() of an array or bytes"),
    }
}

/// `unbyte(x)` where it is text.
pub fn text_of(v: &Value) -> Result<String> {
    v.text()
        .ok_or_else(|| Decline::new("a value that is not text"))
}

/// `str(unbyte(x))`.
pub fn str_of(v: &Value) -> Result<String> {
    py::str_unbyte(v).map_err(|_| Decline::new("str() of a value printed otherwise"))
}

/// `maybe_get_items(attrs, map, unpack_names)`: each name present, under
/// its new name, unpacked where `unpack` names it.
pub fn items(attrs: &Attrs, map: &[(&str, &str)], unpack: &[&str]) -> Result<Fields> {
    let mut out = Fields::default();
    for (old, new) in map {
        let Some(value) = attrs.get(*old) else {
            continue;
        };
        if matches!(value, Value::Unsupported) {
            return declined(format!("attribute {old} is not read natively"));
        }
        out.set(new, Field::Attr(value.clone(), unpack.contains(old)));
    }
    Ok(out)
}

/// The value of a field set from an attribute, unpacked as flagged.
pub fn value(field: &Field) -> Option<Value> {
    match field {
        Field::Attr(v, true) => Some(unpack(v)),
        Field::Attr(v, false) => Some(v.clone()),
        _ => None,
    }
}

/// Whether Python's `str.isspace` holds for a character: Unicode's
/// white space and the four information separators.
pub fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// `_maybe_unpack(dataset)` of a dataset of one element: the value h5py
/// reads from it, strings as bytes; declined for any other dataset.
pub fn unpacked(obj: &Obj) -> Result<Value> {
    let (ds, info) = obj
        .dataset()
        .ok_or_else(|| Decline::new("a group where a value is"))?;
    if info.shape.iter().product::<u64>() != 1 {
        return declined("a dataset of other than one value");
    }
    if info.shape.is_empty() {
        return py::scalar_value(obj).map_err(|_| Decline::new("a value not read natively"));
    }
    match info.elem {
        Elem::Num(..) => Ok(Value::Number(super::read_numbers(obj)?.get(0))),
        Elem::Fixed(n, padding) => match ds.read_raw_bytes()?.get(..n) {
            Some(b) => Ok(Value::Bytes(values::fixed_bytes(b, padding))),
            None => declined("a short string"),
        },
        Elem::Vlen => match &ds.read_strings()?[..] {
            [one] => Ok(Value::Bytes(one.clone().into_bytes())),
            _ => declined("an unread string"),
        },
        Elem::Other => declined("a value of a type not read natively"),
    }
}

/// Nanoseconds since 1970 of text as `dascore.to_datetime64` reads it: a
/// trailing `Z` dropped, a UTC offset applied, `YYYY-MM-DD[T ]HH:MM:SS`
/// with up to nine decimals; None for NaT. Other spellings are declined.
pub fn datetime64(text: &str) -> Result<Option<i64>> {
    let t = text.strip_suffix('Z').unwrap_or(text);
    if t.is_empty() || t.eq_ignore_ascii_case("nat") {
        return Ok(None);
    }
    // numpy reads a zone of its own with a warning, and what it trims
    if t.contains('Z') || t.trim() != t {
        return declined("a time spelled otherwise");
    }
    timestamp(t).map(Some)
}

/// Days from 1970-01-01 to a civil date.
pub fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Nanoseconds since 1970 of an ISO 8601 time `pd.Timestamp` reads, in UTC
/// where it states an offset (`tz_convert(None)`): `YYYY-MM-DD`, then `T`
/// or a space, `HH:MM:SS` with up to nine decimals, then `Z` or `±HH:MM`
/// or nothing. Other spellings are declined.
pub fn timestamp(text: &str) -> Result<i64> {
    let bad = || Decline::new("a time spelled otherwise");
    let t = text.trim();
    let num = |s: &str| -> Result<i64> {
        if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
            return Err(bad());
        }
        s.parse().map_err(|_| bad())
    };
    let (date, rest) = t.split_at_checked(10).ok_or_else(bad)?;
    let parts: Vec<&str> = date.split('-').collect();
    let [y, mo, d] = parts[..] else {
        return Err(bad());
    };
    if y.len() != 4 || mo.len() != 2 || d.len() != 2 {
        return Err(bad());
    }
    let (y, mo, d) = (num(y)?, num(mo)?, num(d)?);
    let days_in = [
        31,
        28 + (y % 4 == 0 && (y % 100 != 0 || y % 400 == 0)) as i64,
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    if !(1..=12).contains(&mo) || d < 1 || d > days_in[(mo - 1) as usize] {
        return Err(bad());
    }
    let rest = rest.strip_prefix(['T', ' ']).ok_or_else(bad)?;
    let (clock, zone) = match rest.find(['Z', '+', '-']) {
        Some(at) => rest.split_at(at),
        None => (rest, ""),
    };
    let (hms, fraction) = clock.split_once('.').unwrap_or((clock, ""));
    let fields: Vec<&str> = hms.split(':').collect();
    let [h, mi, s] = fields[..] else {
        return Err(bad());
    };
    if h.len() != 2 || mi.len() != 2 || s.len() != 2 || fraction.len() > 9 {
        return Err(bad());
    }
    let (h, mi, s) = (num(h)?, num(mi)?, num(s)?);
    if h > 23 || mi > 59 || s > 59 {
        return Err(bad());
    }
    let nanos = if fraction.is_empty() && !clock.contains('.') {
        0
    } else {
        num(fraction)? * 10i64.pow(9 - fraction.len() as u32)
    };
    let offset = match zone {
        "" | "Z" => 0,
        z => {
            let sign = if z.starts_with('-') { -1 } else { 1 };
            let body = &z[1..];
            let (zh, zm) = match body.split_once(':') {
                Some((a, b)) => (a, b),
                None if body.len() == 4 => body.split_at(2),
                None if body.len() == 2 => (body, "00"),
                None => return Err(bad()),
            };
            if zh.len() != 2 || zm.len() != 2 {
                return Err(bad());
            }
            let (zh, zm) = (num(zh)?, num(zm)?);
            // pandas refuses an offset of a day or more
            if zh >= 24 || zm >= 60 {
                return Err(bad());
            }
            sign * (zh * 3600 + zm * 60)
        }
    };
    let seconds = days_from_civil(y, mo, d) * 86_400 + h * 3600 + mi * 60 + s - offset;
    seconds
        .checked_mul(1_000_000_000)
        .and_then(|x| x.checked_add(nanos))
        .ok_or_else(|| Decline::new("a time out of range"))
}

/// Nanoseconds since 1970 of a time `pd.to_datetime(text, dayfirst=True)`
/// reads as `DD/MM/YYYY HH:MM:SS` with up to nine decimals; None for NaT
/// (empty text). Other spellings are declined.
pub fn dayfirst(text: &str) -> Result<Option<i64>> {
    if text.is_empty() {
        return Ok(None);
    }
    let bad = || Decline::new("a time spelled otherwise");
    let (date, clock) = text.split_once(' ').ok_or_else(bad)?;
    if clock.contains(['Z', '+', '-', ' ']) {
        return Err(bad());
    }
    let parts: Vec<&str> = date.split('/').collect();
    let [d, m, y] = parts[..] else {
        return Err(bad());
    };
    if d.len() != 2 || m.len() != 2 || y.len() != 4 {
        return Err(bad());
    }
    let iso = format!("{y}-{m}-{d}T{clock}");
    timestamp(&iso).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamps() {
        assert_eq!(timestamp("1970-01-01T00:00:00.000000+00:00").unwrap(), 0);
        assert_eq!(
            timestamp("2023-03-01T23:18:27.215600Z").unwrap(),
            1_677_712_707_215_600_000
        );
        assert_eq!(timestamp("1970-01-01T01:00:00+01:00").unwrap(), 0);
        assert!(timestamp("2024-01-01T00:00:00+25:00").is_err());
        assert_eq!(timestamp("1970-01-01 00:00:01.5").unwrap(), 1_500_000_000);
        assert!(timestamp("01/02/2020 00:00:00").is_err());
        assert!(timestamp("2020-02-30T00:00:00").is_err());
        assert_eq!(
            dayfirst("01/02/1970 00:00:00.5").unwrap(),
            Some(31 * 86_400 * 1_000_000_000 + 500_000_000)
        );
        assert_eq!(dayfirst("").unwrap(), None);
        assert!(dayfirst("1970-01-01 00:00:00").is_err());
    }
}
