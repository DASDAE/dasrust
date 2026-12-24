//! JSON as Python's `json` reads it: an object's names in order, whole
//! numbers told from floats at any size, and each float the nearest to its
//! text. A document `json.dumps(allow_nan=False)` writes no part of is
//! declined.

use std::collections::HashSet;
use std::fmt;
use std::str::FromStr;

use serde::de::{Deserialize, Deserializer, Error, MapAccess, Visitor};
use serde_json::value::RawValue;

use crate::io::decline::{Decline, Result, declined};
use crate::values::ids::Json;

/// How deep lists and objects may nest.
const DEPTH: usize = 64;

/// The value a text holds.
pub fn read(text: &str) -> Result<Json> {
    value(parsed(text)?, DEPTH)
}

fn parsed<'a, T: Deserialize<'a>>(text: &'a str) -> Result<T> {
    let bad = |why| Decline::new(format!("a document that is not JSON: {why}"));
    serde_json::from_str(text).map_err(bad)
}

/// A value read from its own text, so that a number is what its text says.
fn value(raw: &RawValue, depth: usize) -> Result<Json> {
    if depth == 0 {
        return declined("a document nested too deep");
    }
    let text = raw.get();
    Ok(match text.as_bytes()[0] {
        b'{' => {
            let Object(items) = parsed(text)?;
            let item = |(name, raw)| Ok((name, value(raw, depth - 1)?));
            Json::Dict(items.into_iter().map(item).collect::<Result<_>>()?)
        }
        b'[' => {
            let items: Vec<&RawValue> = parsed(text)?;
            let item = |raw| value(raw, depth - 1);
            Json::List(items.into_iter().map(item).collect::<Result<_>>()?)
        }
        b'"' => Json::Str(parsed(text)?),
        b'n' => Json::Null,
        b't' | b'f' => Json::Bool(text == "true"),
        _ if text.contains(['.', 'e', 'E']) => Json::Float(number(text)?),
        _ => Json::Int(number(text)?),
    })
}

fn number<T: FromStr>(text: &str) -> Result<T> {
    let bad = |_| Decline::new("a number past those held");
    text.parse().map_err(bad)
}

/// An object's names and values, in order.
struct Object<'a>(Vec<(String, &'a RawValue)>);

impl<'de> Deserialize<'de> for Object<'de> {
    fn deserialize<D: Deserializer<'de>>(from: D) -> std::result::Result<Self, D::Error> {
        from.deserialize_map(Items)
    }
}

struct Items;

impl<'de> Visitor<'de> for Items {
    type Value = Object<'de>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an object")
    }

    fn visit_map<M: MapAccess<'de>>(
        self,
        mut map: M,
    ) -> std::result::Result<Object<'de>, M::Error> {
        let (mut items, mut names) = (vec![], HashSet::new());
        while let Some((name, value)) = map.next_entry::<String, &RawValue>()? {
            if !names.insert(name.clone()) {
                return Err(M::Error::custom("an object naming a value twice"));
            }
            items.push((name, value));
        }
        Ok(Object(items))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_read_as_python_reads_them() {
        let text = r#" {"z": [1, 1.0, -0, 1e3], "a": {"é\n": null}, "b": [true, false, ""]} "#;
        let list = |items: &[Json]| Json::List(items.to_vec());
        let numbers = [
            Json::Int(1),
            Json::Float(1.0),
            Json::Int(0),
            Json::Float(1e3),
        ];
        let flags = [Json::Bool(true), Json::Bool(false), Json::str("")];
        let expected = Json::Dict(vec![
            ("z".into(), list(&numbers)),
            ("a".into(), Json::Dict(vec![("é\n".into(), Json::Null)])),
            ("b".into(), list(&flags)),
        ]);
        assert_eq!(read(text), Ok(expected));
    }

    #[test]
    fn numbers_are_what_their_text_says() {
        for x in [u64::MAX as i128, i64::MIN as i128, 1 << 100, i128::MIN] {
            assert_eq!(read(&x.to_string()), Ok(Json::Int(x)));
        }
        // each needs the parser that rounds to the nearest
        for x in [2065594985630696.2, 0.1f32 as f64, 5e-324, f64::MAX, 1e23] {
            assert_eq!(read(&format!("{x:e}")), Ok(Json::Float(x)));
        }
    }

    #[test]
    fn what_python_does_not_write_is_declined() {
        let nested = "[".repeat(DEPTH + 1) + &"]".repeat(DEPTH + 1);
        let huge = "9".repeat(40);
        let repeated = r#"{"a": 1, "a": 2}"#;
        for text in [
            "",
            "NaN",
            "[1",
            "[1] 2",
            r#""\ud800""#,
            repeated,
            &huge,
            &nested,
        ] {
            assert!(read(text).is_err(), "{text}");
        }
    }
}
