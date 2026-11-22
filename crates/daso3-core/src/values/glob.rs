//! Globs as SQLite's GLOB reads them, compiled once: `*`, `?` and classes
//! (`[...]`, `[^...]`, a leading `]` a member, a range's low end a member
//! too), case sensitive over the whole string; an unterminated class
//! matches nothing. Text is a sequence of code points, so a label that is
//! not valid UTF-8 matches as Python holds it.

/// One piece of a glob.
#[derive(Clone, Debug)]
enum Token {
    Any,
    One,
    Point(u32),
    Class {
        negate: bool,
        members: Vec<(u32, u32)>,
    },
}

impl Token {
    /// Whether the token takes this code point; `Any` takes none alone.
    fn takes(&self, c: u32) -> bool {
        match self {
            Token::Any => false,
            Token::One => true,
            Token::Point(x) => *x == c,
            Token::Class { negate, members } => {
                members.iter().any(|(a, b)| *a <= c && c <= *b) != *negate
            }
        }
    }
}

/// A compiled glob; None where a class never closes.
#[derive(Clone, Debug)]
pub struct Glob {
    tokens: Option<Vec<Token>>,
}

const STAR: u32 = '*' as u32;
const MARK: u32 = '?' as u32;
const OPEN: u32 = '[' as u32;
const CLOSE: u32 = ']' as u32;
const CARET: u32 = '^' as u32;
const DASH: u32 = '-' as u32;

impl Glob {
    /// The glob a pattern spells.
    pub fn parse(pattern: &str) -> Glob {
        Glob::of(&pattern.chars().map(u32::from).collect::<Vec<_>>())
    }

    /// The glob these code points spell.
    pub fn of(p: &[u32]) -> Glob {
        let mut tokens = vec![];
        let mut i = 0;
        while i < p.len() {
            match p[i] {
                STAR if tokens.last().is_some_and(|t| matches!(t, Token::Any)) => {}
                STAR => tokens.push(Token::Any),
                MARK => tokens.push(Token::One),
                OPEN => {
                    let mut end = i + 1;
                    let negate = p.get(end) == Some(&CARET);
                    end += usize::from(negate);
                    let leading = p.get(end) == Some(&CLOSE);
                    end += usize::from(leading);
                    let Some(close) = p[end..].iter().position(|&c| c == CLOSE) else {
                        return Glob { tokens: None };
                    };
                    let body = &p[end..end + close];
                    let mut members = vec![];
                    if leading {
                        members.push((CLOSE, CLOSE));
                    }
                    let mut k = 0;
                    while k < body.len() {
                        let low = body[k];
                        members.push((low, low));
                        if k + 2 < body.len() && body[k + 1] == DASH {
                            members.push((low, body[k + 2]));
                            k += 3;
                        } else {
                            k += 1;
                        }
                    }
                    tokens.push(Token::Class { negate, members });
                    i = end + close;
                }
                c => tokens.push(Token::Point(c)),
            }
            i += 1;
        }
        Glob {
            tokens: Some(tokens),
        }
    }

    /// Whether the glob matches a string.
    pub fn matches(&self, text: &str) -> bool {
        self.matches_points(text.chars().map(u32::from))
    }

    /// Whether the glob matches these code points: each star tried at one
    /// more point only when what follows it fails, so a match takes at most
    /// the pattern's length times the text's steps, and no recursion.
    pub fn matches_points<I: Iterator<Item = u32> + Clone>(&self, text: I) -> bool {
        let Some(tokens) = &self.tokens else {
            return false;
        };
        let (mut p, mut t) = (0, text);
        let mut star: Option<(usize, I)> = None;
        loop {
            let mut ahead = t.clone();
            match (tokens.get(p), ahead.next()) {
                (Some(Token::Any), _) => {
                    p += 1;
                    star = Some((p, t.clone()));
                    continue;
                }
                (Some(token), Some(c)) if token.takes(c) => {
                    p += 1;
                    t = ahead;
                    continue;
                }
                (None, None) => return true,
                _ => {}
            }
            let Some((after, from)) = &mut star else {
                return false;
            };
            if from.next().is_none() {
                return false;
            }
            (p, t) = (*after, from.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Glob;

    fn glob(pattern: &str, text: &str) -> bool {
        Glob::parse(pattern).matches(text)
    }

    #[test]
    fn globs_match_as_sqlite_does() {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        let patterns = [
            "some*",
            "a?c",
            "[a-c]x",
            "[^a-c]x",
            "*",
            "?",
            "a*b*c",
            "[]]",
            "[",
            "[a-",
            "*[0-9]",
            "x[*]y",
            "ab",
            "",
            "[z-a]",
            "[]-a]",
            "[a-]",
            "[^]a]",
            "[^]",
            "a-c-e",
            "[a-c-e]",
            "**a",
            "*a*",
            "[a-c]*[^b]",
            "[abc",
        ];
        let texts = [
            "some_tag",
            "Some_tag",
            "abc",
            "bx",
            "dx",
            "",
            "aXbYc",
            "]",
            "[",
            "x*y",
            "a5",
            "ab",
            "é",
            "z",
            "m",
            "-",
            "a",
            "line\nbreak",
            "aa",
            "cb",
            "caa",
        ];
        for p in patterns {
            for t in texts {
                let sql: bool = conn
                    .query_row("SELECT ? GLOB ?", [t, p], |r| r.get(0))
                    .unwrap();
                assert_eq!(glob(p, t), sql, "{t:?} GLOB {p:?}");
            }
        }
    }

    #[test]
    fn stars_take_bounded_work() {
        // each star restarts at most once per text point: no blowup, no stack
        let pattern = "*a".repeat(5_000) + "b";
        assert!(!glob(&pattern, &"a".repeat(6_000)));
        assert!(glob(&pattern, &("a".repeat(6_000) + "b")));
        let long = "?".repeat(200_000);
        assert!(glob(&long, &"x".repeat(200_000)));
    }

    #[test]
    fn code_points_outside_utf8_match() {
        let lone = 0xD800;
        let star = Glob::parse("*");
        assert!(star.matches_points([lone].into_iter()));
        let one = Glob::of(&[u32::from('b'), lone, u32::from('*')]);
        assert!(one.matches_points([u32::from('b'), lone, u32::from('c')].into_iter()));
        assert!(!one.matches_points([u32::from('b'), u32::from('c')].into_iter()));
    }
}
