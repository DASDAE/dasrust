//! Labels as numpy prints an array of them (`np.array2string`), which
//! dascore's history holds where an argument is an array: dascore's 3
//! decimals, and the first and last 3 of more than 10.

use super::Num;
use super::column::Column;
use super::text::pd_time;

/// The decimals shown, and the most labels shown whole (dascore's
/// `display_float_precision` and `display_patch_history_array_threshold`).
const PRECISION: usize = 3;
const THRESHOLD: usize = 10;

/// The labels shown at either end of a longer array.
const ENDS: usize = 3;

/// The characters of a line, its closing bracket left out.
const WIDTH: usize = 74;

/// A one-axis array as numpy prints it.
pub fn listed(values: &Column) -> String {
    let n = values.len();
    listed_of(n, places(n).into_iter().map(|i| values.get(i)))
}

/// Which of `n` labels are shown.
pub fn places(n: usize) -> Vec<usize> {
    match n <= THRESHOLD {
        true => (0..n).collect(),
        false => (0..ENDS).chain(n - ENDS..n).collect(),
    }
}

/// `listed` of an array of `n` labels, of those at its `places` alone.
pub fn listed_of(n: usize, shown: impl Iterator<Item = Num>) -> String {
    let mut words = words(&shown.collect::<Vec<_>>());
    if n > THRESHOLD {
        words.insert(ENDS, "...".into());
    }
    // each line after the first starts under the first's first label
    let (mut out, mut line) = (String::new(), String::from(" "));
    for (i, word) in words.iter().enumerate() {
        if line.len() > 1 && line.len() + word.len() > WIDTH {
            out.push_str(line.trim_end());
            out.push('\n');
            line = " ".into();
        }
        line.push_str(word);
        if i + 1 < words.len() {
            line.push(' ');
        }
    }
    out.push_str(&line);
    format!("[{}]", &out[1..])
}

/// The labels, each as wide as the widest.
fn words(shown: &[Num]) -> Vec<String> {
    let plain = |num: &Num| match *num {
        n if n.is_null() && n.is_time() => "'NaT'".into(),
        Num::Time(..) if num.is_datetime() => {
            let text = pd_time(num.ns_ticks().unwrap_or(0), false).replace(' ', "T");
            let (head, decimals) = text.split_once('.').unwrap_or((&text, ""));
            format!("'{head}.{decimals:0<9}'")
        }
        Num::Time(ticks, _) => ticks.to_string(),
        n => n.int_value().unwrap_or(0).to_string(),
    };
    let floats = |num: &Num| !num.is_time() && !num.is_int();
    let words: Vec<String> = match shown.iter().all(floats) {
        true => decimals(&shown.iter().map(|n| n.as_f64()).collect::<Vec<_>>()),
        false => shown.iter().map(plain).collect(),
    };
    let width = words.iter().map(String::len).max().unwrap_or(0);
    words.iter().map(|w| format!("{w:>width$}")).collect()
}

/// Floats with their points in line (numpy's `FloatingFormat`): as
/// decimals, or with exponents where the sizes are far apart or extreme.
fn decimals(values: &[f64]) -> Vec<String> {
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    let sizes = finite.iter().map(|v| v.abs()).filter(|v| *v > 0.0);
    let (low, high) = sizes.fold((f64::INFINITY, 0.0f64), |(l, h), v| (l.min(v), h.max(v)));
    let apart = high > 0.0 && (high >= 1e8 || low < 1e-4 || high / low > 1000.0);
    // the digits before and after the point, and the exponent
    let parts = |v: f64| -> (String, String, String) {
        let text = match apart {
            true => format!("{v:.PRECISION$e}"),
            false => format!("{v:.PRECISION$}"),
        };
        let (digits, exponent) = text.split_once('e').unwrap_or((&text, ""));
        let (whole, rest) = digits.split_once('.').expect("decimals asked for");
        let exponent = match exponent.strip_prefix('-') {
            _ if !apart => String::new(),
            Some(size) => format!("e-{size:0>2}"),
            None => format!("e+{exponent:0>2}"),
        };
        (whole.into(), rest.trim_end_matches('0').into(), exponent)
    };
    let width = finite.iter().map(|v| parts(*v).1.len()).max().unwrap_or(0);
    let longest = finite.iter().map(|v| parts(*v).2.len()).max().unwrap_or(0);
    let shown = |v: &f64| match *v {
        v if v.is_nan() => "nan".into(),
        v if v.is_infinite() => if v > 0.0 { "inf" } else { "-inf" }.into(),
        v => {
            let (whole, rest, exponent) = parts(v);
            match apart {
                // every exponent has the widest's digits
                true => {
                    let (sign, size) = exponent.split_at(2);
                    let digits = longest - 2;
                    format!("{whole}.{rest:0<width$}{sign}{size:0>digits$}")
                }
                false => format!("{whole}.{rest:<width$}"),
            }
        }
    };
    values.iter().map(shown).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::values::{NAT, TimeTy};

    fn floats(values: &[f64]) -> String {
        listed(&Column::f64s(values.to_vec()))
    }

    #[test]
    fn floats_are_numpys() {
        // np.array2string(x, precision=3, threshold=10)
        assert_eq!(floats(&[0.0, 1.0, 2.0]), "[0. 1. 2.]");
        assert_eq!(floats(&[0.5, -10.25, 3.12345]), "[  0.5   -10.25    3.123]");
        assert_eq!(floats(&[f64::NAN, 1.0]), "[nan  1.]");
        assert_eq!(floats(&[1e-5, 1.5]), "[1.0e-05 1.5e+00]");
        assert_eq!(floats(&[]), "[]");
        let many: Vec<f64> = (0..300).map(|i| i as f64 * 0.1).collect();
        let expected = "[ 0.   0.1  0.2 ... 29.7 29.8 29.9]";
        assert_eq!(floats(&many), expected);
    }

    #[test]
    fn times_wrap_at_the_line() {
        let ticks = |k: i64| 1_505_692_800_000_000_000 + k * 4_000_000;
        let times = Column::times((0..3).map(ticks).collect(), TimeTy::ns(false));
        let expected = "['2017-09-18T00:00:00.000000000' '2017-09-18T00:00:00.004000000'\n \
            '2017-09-18T00:00:00.008000000']";
        assert_eq!(listed(&times), expected);
        assert_eq!(listed(&Column::i64s(vec![1, -20])), "[  1 -20]");
        let spans = Column::times(vec![1, -20, NAT], TimeTy::ns(true));
        assert_eq!(listed(&spans), "[    1   -20 'NaT']");
    }
}
