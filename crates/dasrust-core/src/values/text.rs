//! Values as Python spells them in messages: `repr` of a string, tuples
//! and lists of names or ints, and `%g` floats.

/// A string as Python's `repr` shows it.
pub fn py_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

fn joined<T>(items: &[T], show: impl Fn(&T) -> String) -> String {
    items.iter().map(show).collect::<Vec<_>>().join(", ")
}

/// A tuple of strings as Python shows it: `('a',)`, `('a', 'b')`, `()`.
pub fn py_tuple<S: AsRef<str>>(items: &[S]) -> String {
    let comma = if items.len() == 1 { "," } else { "" };
    format!("({}{comma})", joined(items, |s| py_repr(s.as_ref())))
}

/// A tuple of ints as Python shows it.
pub fn py_ints<T: std::fmt::Display>(items: &[T]) -> String {
    let comma = if items.len() == 1 { "," } else { "" };
    format!("({}{comma})", joined(items, |n| n.to_string()))
}

/// A list of strings as Python shows it.
pub fn py_list<S: AsRef<str>>(items: &[S]) -> String {
    format!("[{}]", joined(items, |s| py_repr(s.as_ref())))
}

/// `repr(x)` of a Python float: the shortest digits that read back as `x`,
/// fixed from 1e-4 up to 1e16 and in exponent form outside.
pub fn py_float(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.into();
    }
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

/// Python's `format(x, ".{digits}g")`.
pub fn format_g(x: f64, digits: usize) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.into();
    }
    let digits = digits.max(1);
    if x == 0.0 {
        return if x.is_sign_negative() { "-0" } else { "0" }.into();
    }
    // the exponent of x once rounded to the digits kept
    let sci = format!("{:.*e}", digits - 1, x);
    let (mantissa, exp) = sci.split_once('e').expect("an exponent");
    let exp: i32 = exp.parse().expect("an integer exponent");
    let strip = |s: String| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s
        }
    };
    if exp < -4 || exp >= digits as i32 {
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", strip(mantissa.to_string()), exp.abs())
    } else {
        let decimals = (digits as i32 - 1 - exp).max(0) as usize;
        strip(format!("{x:.decimals$}"))
    }
}

/// `str` of a pandas Timestamp (or, for a duration, Timedelta) of these
/// nanoseconds: `1970-01-01 00:00:02.500000`, `-1 days +23:59:59`, with
/// six fractional digits for microseconds and nine for nanoseconds.
pub fn pd_time(ns: i64, duration: bool) -> String {
    const S: i64 = 1_000_000_000;
    const DAY: i64 = 86_400 * S;
    if ns == i64::MIN {
        return "NaT".into();
    }
    let fraction = match ns.rem_euclid(S) {
        0 => String::new(),
        x if x % 1000 == 0 => format!(".{:06}", x / 1000),
        x => format!(".{x:09}"),
    };
    let (days, secs) = (ns.div_euclid(DAY), ns.rem_euclid(DAY) / S);
    let clock = format!("{:02}:{:02}:{:02}", secs / 3600, secs / 60 % 60, secs % 60);
    if duration {
        let sign = if days < 0 { "+" } else { "" };
        return format!("{days} days {sign}{clock}{fraction}");
    }
    let date = chrono::DateTime::from_timestamp(days * 86_400, 0)
        .map_or_else(String::new, |d| d.format("%Y-%m-%d").to_string());
    format!("{date} {clock}{fraction}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pandas_times() {
        // str(pd.Timestamp(ns)) and str(pd.Timedelta(ns)) as pandas gives them
        for (ns, stamp, delta) in [
            (0, "1970-01-01 00:00:00", "0 days 00:00:00"),
            (
                500_000_000,
                "1970-01-01 00:00:00.500000",
                "0 days 00:00:00.500000",
            ),
            (
                1500,
                "1970-01-01 00:00:00.000001500",
                "0 days 00:00:00.000001500",
            ),
            (
                -1,
                "1969-12-31 23:59:59.999999999",
                "-1 days +23:59:59.999999999",
            ),
            (
                259_200_000_000_007,
                "1970-01-04 00:00:00.000000007",
                "3 days 00:00:00.000000007",
            ),
        ] {
            assert_eq!(
                (pd_time(ns, false), pd_time(ns, true)),
                (stamp.into(), delta.into())
            );
        }
    }

    #[test]
    fn general_format() {
        // format(x, ".2g") as Python gives it
        for (x, text) in [
            (0.034, "0.034"),
            (12.3, "12"),
            (123.0, "1.2e+02"),
            (0.00001234, "1.2e-05"),
            (1.0, "1"),
            (0.5, "0.5"),
            (99.9, "1e+02"),
            (f64::NAN, "nan"),
        ] {
            assert_eq!(format_g(x, 2), text, "{x}");
        }
    }

    #[test]
    fn reprs_read_as_python_writes_them() {
        assert_eq!(py_repr("time"), "'time'");
        assert_eq!(py_repr("it's"), "\"it's\"");
        assert_eq!(py_repr("a'\"b"), "'a\\'\"b'");
        assert_eq!(py_repr("x\ny"), "'x\\ny'");
        assert_eq!(py_tuple(&["a"]), "('a',)");
        assert_eq!(py_tuple::<&str>(&[]), "()");
        assert_eq!(py_tuple(&["a", "b"]), "('a', 'b')");
        assert_eq!(py_ints(&[3]), "(3,)");
        assert_eq!(py_ints(&[3, 4]), "(3, 4)");
        assert_eq!(py_list(&["x"]), "['x']");
        // a quote in the text, and no double one, quotes it in double quotes
        assert_eq!(
            py_repr("a\\b\r\t\u{1}\u{7f}'q"),
            "\"a\\\\b\\r\\t\\x01\\x7f'q\""
        );
    }

    #[test]
    fn floats_that_are_not_finite_or_are_zero() {
        // repr(x) and format(x, ".3g") as Python gives them
        for (x, repr, general) in [
            (f64::NAN, "nan", "nan"),
            (f64::INFINITY, "inf", "inf"),
            (f64::NEG_INFINITY, "-inf", "-inf"),
            (0.0, "0.0", "0"),
            (-0.0, "-0.0", "-0"),
        ] {
            assert_eq!((py_float(x), format_g(x, 3)), (repr.into(), general.into()));
        }
    }

    #[test]
    fn nat_is_spelled_as_pandas_spells_it() {
        assert_eq!(pd_time(i64::MIN, false), "NaT");
        assert_eq!(pd_time(i64::MIN, true), "NaT");
    }
}
