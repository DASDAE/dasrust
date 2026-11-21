//! The subset of Python's `json.dumps` identity payloads use: null, ints,
//! strings and lists, with `ensure_ascii` escaping.

/// One JSON value of an identity payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Json {
    Null,
    Int(i128),
    Str(String),
    List(Vec<Json>),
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
            Json::Int(x) => out.push_str(&x.to_string()),
            Json::Str(s) => write_str(out, s),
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
