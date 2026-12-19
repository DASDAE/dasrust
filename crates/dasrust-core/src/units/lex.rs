//! A unit string as pint's `parse_expression` tokenizes it: the
//! registry's preprocessors (`×`, `‰`, `%`, then dascore's temperature
//! spellings), pint's `string_preprocessor`, then Python's tokenizer.
//!
//! The core reads a subset and leaves the rest to pint: ASCII spaces only,
//! no commas, no `squared`/`cubed`/`cubic`/`square`/`sq ` phrases, no
//! temperature spelling dascore rewrites, no bracketed number dascore warns
//! of, no number touching a letter or an opening parenthesis, operators
//! `*`, `/`, `**`, `^`, `-`, and parentheses, and names of ASCII letters,
//! digits, underscores and the registry's own letters.

use super::num::Num;
use super::table::LETTERS;

/// The longest string the core reads; pint reads longer ones.
const LONGEST: usize = 256;

/// A token as Python's tokenizer gives it.
#[derive(Clone, Debug)]
pub enum Token {
    Name(String),
    Number(Num),
    Op(Op),
    End,
}

/// The operators the core reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Mul,
    Div,
    Pow,
    Minus,
    Open,
    Close,
}

/// Whether two strings' tokens are the same, numbers of one type and value.
pub fn same(a: &[Token], b: &[Token]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|pair| match pair {
            (Token::Name(x), Token::Name(y)) => x == y,
            (Token::Number(x), Token::Number(y)) => x.identical(*y),
            (Token::Op(x), Token::Op(y)) => x == y,
            (Token::End, Token::End) => true,
            _ => false,
        })
}

/// The tokens pint evaluates a unit string as; None where the string is
/// outside the core's subset.
pub fn tokens(text: &str) -> Option<Vec<Token>> {
    if text.len() > LONGEST || bracketed_factor(text) {
        return None;
    }
    let text = text
        .replace('×', "*")
        .replace('‰', " permille ")
        .replace('%', " percent ");
    if temperature(&text) || text.contains(',') {
        return None;
    }
    let text = text.replace(" per ", "/");
    let phrased = ["squared", "cubed", "cubic", "square", "sq "];
    if phrased.iter().any(|p| text.contains(p)) {
        return None;
    }
    lex(&pretty(&text)?)
}

/// dascore's `_has_bracketed_factor`: a bracket holding only a number,
/// not an exponent's (`m^(-1)`).
fn bracketed_factor(text: &str) -> bool {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let numeric = |c: char| c.is_ascii_digit() || superscript(c).is_some_and(|d| d != '-');
    let inside =
        |c: char| numeric(c) || c == '⁻' || c.is_ascii_whitespace() || ".,eE+-*/^".contains(c);
    let mut i = 0;
    while i < chars.len() {
        let (at, c) = chars[i];
        if c != '(' && c != '[' {
            i += 1;
            continue;
        }
        let rest = &chars[i + 1..];
        let ahead = rest.iter().take_while(|(_, c)| *c != ')' && *c != ']');
        let digit = ahead.clone().any(|&(_, c)| numeric(c));
        let run = rest.iter().take_while(|(_, c)| inside(*c)).count();
        let closed = rest.get(run).is_some_and(|(_, c)| *c == ')' || *c == ']');
        if !(digit && closed) {
            i += 1;
            continue;
        }
        let before = text[..at].trim_end();
        if !(before.ends_with('^') || before.ends_with("**")) {
            return true;
        }
        i += run + 2;
    }
    false
}

/// Whether dascore's `_normalize_temperature` may rewrite the text: a
/// degree sign, or "deg" with a C or an F after it.
fn temperature(text: &str) -> bool {
    let deg = [text.find("deg"), text.find("Deg")]
        .into_iter()
        .flatten()
        .min();
    text.contains('°') || deg.is_some_and(|at| text[at..].contains(['C', 'F']))
}

/// A superscript digit's or minus's plain character.
fn superscript(c: char) -> Option<char> {
    let at = "⁰¹²³⁴⁵⁶⁷⁸⁹⁻".chars().position(|s| s == c)?;
    "0123456789-".chars().nth(at)
}

/// pint's pretty-printing rewrites: a superscript exponent as `**(n)`,
/// `·` and `⋅` as `*`, `^` as `**`; None for a superscript fraction or
/// decimal, which the core leaves to pint.
fn pretty(text: &str) -> Option<String> {
    let chars: Vec<char> = text.chars().collect();
    let digit = |i: usize| {
        chars
            .get(i)
            .is_some_and(|&c| c != '⁻' && superscript(c).is_some())
    };
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let start = i + usize::from(c == '⁻');
        if superscript(c).is_some() && digit(start) {
            let mut end = start;
            while digit(end) {
                end += 1;
            }
            let decimal = matches!(chars.get(end), Some('.' | '⋅' | '⸍')) && digit(end + 1);
            if decimal {
                return None;
            }
            out.push_str("**(");
            out.extend(chars[i..end].iter().filter_map(|&c| superscript(c)));
            out.push(')');
            i = end;
            continue;
        }
        match c {
            '·' | '⋅' => out.push('*'),
            '^' => out.push_str("**"),
            _ => out.push(c),
        }
        i += 1;
    }
    Some(out)
}

/// Whether a character starts a name.
fn starts_name(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_' || LETTERS.contains(&c)
}

/// Python's tokens of the rewritten text.
fn lex(text: &str) -> Option<Vec<Token>> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = vec![];
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        i += 1;
        let op = match c {
            ' ' => continue,
            '*' if next == Some('*') => {
                i += 1;
                Op::Pow
            }
            '*' => Op::Mul,
            '/' if next == Some('/') => return None,
            '/' => Op::Div,
            '-' => Op::Minus,
            '(' => Op::Open,
            ')' => Op::Close,
            c if starts_name(c) => {
                let start = i - 1;
                while chars
                    .get(i)
                    .is_some_and(|&c| starts_name(c) || c.is_ascii_digit())
                {
                    i += 1;
                }
                out.push(Token::Name(chars[start..i].iter().collect()));
                continue;
            }
            c if c.is_ascii_digit() => {
                let (number, end) = number(&chars, i - 1)?;
                i = end;
                out.push(Token::Number(number));
                continue;
            }
            _ => return None,
        };
        out.push(Token::Op(op));
    }
    // a number before a parenthesis reads otherwise where pint's
    // tokenizer reads uncertainties
    let touching = out
        .windows(2)
        .any(|w| matches!(w, [Token::Number(_), Token::Op(Op::Open)]));
    out.push(Token::End);
    (!touching).then_some(out)
}

/// A number from `start`: digits, and a point and digits, and a power of
/// ten (`1e-9`); None for one written otherwise or touching a name or
/// point, which pint's rewrites and Python's tokenizer read in their own
/// ways, and for one past float64.
fn number(chars: &[char], start: usize) -> Option<(Num, usize)> {
    let digits = |from: usize| {
        let n = chars[from..]
            .iter()
            .take_while(|c| c.is_ascii_digit())
            .count();
        from + n
    };
    let mut end = digits(start);
    let whole = end;
    if chars.get(end) == Some(&'.') && chars.get(end + 1).is_some_and(char::is_ascii_digit) {
        end = digits(end + 1);
    }
    if matches!(chars.get(end), Some('e' | 'E')) {
        let signed = matches!(chars.get(end + 1), Some('+' | '-'));
        let from = end + 1 + usize::from(signed);
        if chars.get(from).is_some_and(char::is_ascii_digit) {
            end = digits(from);
        }
    }
    let touching = chars.get(end).is_some_and(|&c| c == '.' || starts_name(c));
    let leading_zero = chars[start] == '0' && whole - start > 1;
    if touching || leading_zero {
        return None;
    }
    let text: String = chars[start..end].iter().collect();
    let number = match end == whole {
        true => Num::Int(text.parse().ok()?),
        false => Num::Float(text.parse().ok().filter(|x: &f64| x.is_finite())?),
    };
    Some((number, end))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shown(text: &str) -> Option<String> {
        let tokens = tokens(text)?;
        let words: Vec<String> = tokens
            .iter()
            .map(|t| match t {
                Token::Name(n) => n.clone(),
                Token::Number(n) => n.repr(),
                Token::Op(op) => format!("{op:?}"),
                Token::End => "End".into(),
            })
            .collect();
        Some(words.join(" "))
    }

    #[test]
    fn rewrites_as_pint() {
        assert_eq!(shown("m/s").as_deref(), Some("m Div s End"));
        assert_eq!(shown("m^2").as_deref(), Some("m Pow 2 End"));
        assert_eq!(shown("m²").as_deref(), Some("m Pow Open 2 Close End"));
        assert_eq!(
            shown("s⁻¹").as_deref(),
            Some("s Pow Open Minus 1 Close End")
        );
        assert_eq!(shown("m·s").as_deref(), Some("m Mul s End"));
        assert_eq!(shown("%").as_deref(), Some("percent End"));
        assert_eq!(shown("m per s").as_deref(), Some("m Div s End"));
        assert_eq!(shown("m**0.5").as_deref(), Some("m Pow 0.5 End"));
        assert_eq!(shown("1 / s").as_deref(), Some("1 Div s End"));
        assert_eq!(shown("1e3 m").as_deref(), Some("1000.0 m End"));
        assert_eq!(shown("1.5E-9/s").as_deref(), Some("1.5e-09 Div s End"));
        assert_eq!(shown("1e-9").as_deref(), Some("1e-09 End"));
    }

    #[test]
    fn leaves_the_rest_to_pint() {
        for text in [
            "degC",
            "deg F",
            "°",
            "m,s",
            "m squared",
            "sq m",
            "2m",
            "1e3m",
            "1e m",
            "1e-m",
            "1e400 m",
            "m.s",
            "m\ts",
            "m//s",
            "m + s",
            "(1e-9) strain",
            "nanostrain [1e-9]",
            "2(3)",
            "01 m",
            "m²⋅⁵",
            "m².⁵",
            "x²⸍³",
            "m$",
        ] {
            assert_eq!(shown(text), None, "{text}");
        }
        // an exponent's bracket is no factor
        assert!(shown("m^(-1)").is_some());
        assert!(shown("m**(2)").is_some());
    }
}
