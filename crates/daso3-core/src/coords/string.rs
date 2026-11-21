//! String coordinates: labels that are text, ordered by code point, selected
//! by value, glob or position.

use std::sync::Arc;

use crate::coords::error::{Error, Result};
use crate::coords::identity::STRING_CLASS;
use crate::ids::{Json, h};
use crate::values::{DType, Store};

/// A coordinate of unicode labels (numpy `<U{n}`), immutable.
pub struct StringCoord {
    pub store: Arc<Store>,
    values: Vec<String>,
}

impl StringCoord {
    /// A string coordinate of a `<U{n}` store.
    pub fn new(store: Arc<Store>) -> Result<StringCoord> {
        let DType::Str(chars) = store.dtype else {
            return Err(Error::coord("CoordString requires string-like data."));
        };
        let width = 4 * chars;
        let values = if width == 0 {
            vec![String::new(); store.size()]
        } else {
            store
                .bytes()
                .chunks_exact(width)
                .map(|c| {
                    let points = c.chunks_exact(4).map(|p| {
                        let b: [u8; 4] = p.try_into().expect("4 bytes");
                        if store.big_endian {
                            u32::from_be_bytes(b)
                        } else {
                            u32::from_le_bytes(b)
                        }
                    });
                    // numpy strips trailing NULs from a fixed-width string
                    let text: String = points.filter_map(char::from_u32).collect();
                    text.trim_end_matches('\0').to_string()
                })
                .collect()
        };
        Ok(StringCoord { store, values })
    }

    pub fn values(&self) -> &[String] {
        &self.values
    }

    pub fn shape(&self) -> &[usize] {
        &self.store.shape
    }

    /// A 0-d or empty shape.
    pub fn degenerate(&self) -> bool {
        self.store.shape.is_empty() || self.store.size() == 0
    }

    /// `data_id`: the class path, no units, and the labels' hash.
    pub fn data_id(&self) -> String {
        let array = Json::List(vec![Json::str("array"), Json::str(&**self.store.id())]);
        h(
            "coord",
            Json::List(vec![Json::str(STRING_CLASS), Json::Null, array]),
        )
    }

    /// Labels nondecreasing by code point; one or none counts as sorted.
    pub fn sorted(&self) -> bool {
        self.values.len() <= 1 || self.values.windows(2).all(|w| w[0] <= w[1])
    }

    /// Labels nonincreasing by code point; one or none does not count.
    pub fn reverse_sorted(&self) -> bool {
        self.values.len() > 1 && self.values.windows(2).all(|w| w[0] >= w[1])
    }

    /// The lexicographically least label, None if there are none.
    pub fn min(&self) -> Option<&str> {
        self.values.iter().min().map(String::as_str)
    }

    pub fn max(&self) -> Option<&str> {
        self.values.iter().max().map(String::as_str)
    }

    /// Which labels equal one of these (`np.isin`).
    pub fn isin(&self, probes: &[String]) -> Vec<bool> {
        let wanted: std::collections::HashSet<&str> = probes.iter().map(String::as_str).collect();
        self.values
            .iter()
            .map(|v| wanted.contains(v.as_str()))
            .collect()
    }

    /// Which labels a glob matches, as SQLite's GLOB matches.
    pub fn glob(&self, pattern: &str) -> Vec<bool> {
        let compiled = Glob::parse(pattern);
        self.values.iter().map(|v| compiled.matches(v)).collect()
    }
}

/// One piece of a glob.
enum Token {
    Any,
    One,
    Char(char),
    Class {
        negate: bool,
        members: Vec<(char, char)>,
    },
}

/// A glob as dascore's `glob_to_regex` reads it: `*`, `?` and classes
/// (`[...]`, `[^...]`, a leading `]` a member, a range's low end a member
/// too); an unterminated class matches nothing.
struct Glob {
    tokens: Option<Vec<Token>>,
}

impl Glob {
    fn parse(pattern: &str) -> Glob {
        let chars: Vec<char> = pattern.chars().collect();
        let mut tokens = vec![];
        let mut i = 0;
        while i < chars.len() {
            match chars[i] {
                '*' => tokens.push(Token::Any),
                '?' => tokens.push(Token::One),
                '[' => {
                    let mut end = i + 1;
                    let negate = chars.get(end) == Some(&'^');
                    if negate {
                        end += 1;
                    }
                    let leading = chars.get(end) == Some(&']');
                    if leading {
                        end += 1;
                    }
                    let Some(close) = chars[end..].iter().position(|c| *c == ']').map(|p| p + end)
                    else {
                        return Glob { tokens: None };
                    };
                    let mut members = vec![];
                    if leading {
                        members.push((']', ']'));
                    }
                    let body = &chars[end..close];
                    let mut k = 0;
                    while k < body.len() {
                        let low = body[k];
                        if k + 2 < body.len() && body[k + 1] == '-' {
                            let high = body[k + 2];
                            members.push((low, low));
                            if low <= high {
                                members.push((low, high));
                            }
                            k += 3;
                            continue;
                        }
                        members.push((low, low));
                        k += 1;
                    }
                    tokens.push(Token::Class { negate, members });
                    i = close;
                }
                c => tokens.push(Token::Char(c)),
            }
            i += 1;
        }
        Glob {
            tokens: Some(tokens),
        }
    }

    fn matches(&self, text: &str) -> bool {
        let Some(tokens) = &self.tokens else {
            return false;
        };
        let chars: Vec<char> = text.chars().collect();
        matches_from(tokens, &chars)
    }
}

fn matches_from(tokens: &[Token], text: &[char]) -> bool {
    match tokens.first() {
        None => text.is_empty(),
        Some(Token::Any) => (0..=text.len()).any(|k| matches_from(&tokens[1..], &text[k..])),
        Some(token) => {
            let Some((c, rest)) = text.split_first() else {
                return false;
            };
            let hit = match token {
                Token::One => true,
                Token::Char(x) => x == c,
                Token::Class { negate, members } => {
                    members.iter().any(|(a, b)| a <= c && c <= b) != *negate
                }
                Token::Any => unreachable!("handled above"),
            };
            hit && matches_from(&tokens[1..], rest)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn glob(pattern: &str, text: &str) -> bool {
        Glob::parse(pattern).matches(text)
    }

    #[test]
    fn globs_match_as_sqlite_does() {
        assert!(glob("a*", "abc"));
        assert!(glob("a?c", "abc"));
        assert!(!glob("a?c", "ac"));
        assert!(glob("[a-c]x", "bx"));
        assert!(!glob("[^a-c]x", "bx"));
        assert!(glob("[]]", "]"));
        assert!(glob("[z-a]", "z"));
        assert!(!glob("[z-a]", "m"));
        assert!(!glob("[abc", "a"));
        assert!(glob("*", "line\nbreak"));
    }
}
