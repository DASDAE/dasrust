//! The subset of Python's `json.dumps` identity payloads use: null,
//! booleans, ints, finite floats, strings, lists and objects (written with
//! sorted keys), with `ensure_ascii` escaping.

/// One JSON value of an identity payload.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Int(i128),
    /// A finite float, written as Python's `repr` writes it.
    Float(f64),
    Str(String),
    List(Vec<Json>),
    /// An object; `json.dumps(sort_keys=True)` writes its keys in order.
    Dict(Vec<(String, Json)>),
}

impl Json {
    pub fn str(value: impl Into<String>) -> Json {
        Json::Str(value.into())
    }

    /// `json.dumps(x, separators=(",", ":"), ensure_ascii=True)`.
    pub fn compact(&self) -> String {
        let mut out = String::new();
        self.write(&mut out, ",");
        out
    }

    /// `json.dumps(x)`, with its default `", "` separator.
    pub fn spaced(&self) -> String {
        let mut out = String::new();
        self.write(&mut out, ", ");
        out
    }

    fn write(&self, out: &mut String, separator: &str) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Int(x) => out.push_str(&x.to_string()),
            Json::Float(x) => out.push_str(&float_repr(*x)),
            Json::Str(s) => write_str(out, s),
            Json::Dict(items) => {
                let mut items: Vec<&(String, Json)> = items.iter().collect();
                items.sort_by(|a, b| a.0.cmp(&b.0));
                let colon = if separator == "," { ":" } else { ": " };
                out.push('{');
                for (num, (key, value)) in items.into_iter().enumerate() {
                    if num > 0 {
                        out.push_str(separator);
                    }
                    write_str(out, key);
                    out.push_str(colon);
                    value.write(out, separator);
                }
                out.push('}');
            }
            Json::List(items) => {
                out.push('[');
                for (num, item) in items.iter().enumerate() {
                    if num > 0 {
                        out.push_str(separator);
                    }
                    item.write(out, separator);
                }
                out.push(']');
            }
        }
    }
}

impl From<i64> for Json {
    fn from(value: i64) -> Json {
        Json::Int(value as i128)
    }
}

impl From<&str> for Json {
    fn from(value: &str) -> Json {
        Json::Str(value.to_string())
    }
}

impl<T: Into<Json>> From<Option<T>> for Json {
    fn from(value: Option<T>) -> Json {
        value.map_or(Json::Null, Into::into)
    }
}

/// `repr(x)` of a finite Python float: the shortest digits that read back
/// as `x`, fixed from 1e-4 up to 1e16 and in exponent form outside.
pub fn float_repr(x: f64) -> String {
    assert!(x.is_finite(), "JSON spells finite floats only");
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0" } else { "0.0" }.into();
    }
    // The shortest length that reads back, then the digits of that length
    // closest to the value, which is how Python picks among them.
    let shortest = format!("{x:e}");
    let length = shortest
        .split_once('e')
        .map_or(0, |(m, _)| m.chars().filter(char::is_ascii_digit).count());
    let text = format!("{:.*e}", length.saturating_sub(1), x);
    let (mantissa, exponent) = text.split_once('e').expect("exponent form");
    let exponent: i64 = exponent.parse().expect("an integer exponent");
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", mantissa),
    };
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    if (-4..16).contains(&exponent) {
        let point = exponent + 1;
        if point <= 0 {
            return format!("{sign}0.{}{digits}", "0".repeat(-point as usize));
        }
        let point = point as usize;
        if point >= digits.len() {
            return format!("{sign}{digits}{}.0", "0".repeat(point - digits.len()));
        }
        return format!("{sign}{}.{}", &digits[..point], &digits[point..]);
    }
    let lead = &digits[..1];
    let mantissa = if digits.len() > 1 {
        format!("{lead}.{}", &digits[1..])
    } else {
        lead.to_string()
    };
    let power = if exponent < 0 { '-' } else { '+' };
    format!("{sign}{mantissa}e{power}{:02}", exponent.abs())
}

/// A string as `json.dumps(ensure_ascii=True)` writes it: everything outside
/// printable ASCII is a `\uXXXX` escape, in UTF-16 units.
fn write_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            ' '..='~' => out.push(ch),
            _ => {
                let mut buf = [0u16; 2];
                for unit in ch.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_like_python() {
        let text = Json::str("a\"b\\c\n\t\u{7f}°😀").compact();
        let expected = ["\"a\\\"b\\\\c\\n\\t", "u007f", "u00b0", "ud83d", "ude00\""].join("\\");
        assert_eq!(text, expected);
    }

    #[test]
    fn floats_read_as_python_writes_them() {
        let cases = [
            (0.1, "0.1"),
            (1.0, "1.0"),
            (-0.0, "-0.0"),
            (1e-5, "1e-05"),
            (0.0001, "0.0001"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (123.456, "123.456"),
            (-2.5e-310, "-2.5e-310"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
            (0.1f32 as f64, "0.10000000149011612"),
            // 17 digits, where more than one spelling reads back
            (2065594985630696.2, "2065594985630696.2"),
            (-243915020125850.12, "-243915020125850.12"),
        ];
        for (x, text) in cases {
            assert_eq!(float_repr(x), text);
        }
    }

    #[test]
    fn objects_sort_their_keys() {
        let value = Json::Dict(vec![
            ("value".into(), Json::Float(1.5)),
            ("dtype".into(), Json::str("<f8")),
            ("$bool".into(), Json::Bool(true)),
        ]);
        assert_eq!(
            value.compact(),
            r#"{"$bool":true,"dtype":"<f8","value":1.5}"#
        );
    }

    #[test]
    fn separators() {
        let value = Json::List(vec![
            Json::str("<f8"),
            Json::List(vec![Json::Int(3), Json::Int(2)]),
            Json::Null,
        ]);
        assert_eq!(value.compact(), r#"["<f8",[3,2],null]"#);
        assert_eq!(value.spaced(), r#"["<f8", [3, 2], null]"#);
    }
}
