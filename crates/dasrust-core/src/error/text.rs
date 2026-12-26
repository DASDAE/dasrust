//! A message filled without Python: each argument spelled as `str.format`
//! would spell it, numbers as numpy prints them. Where the spelling needs
//! the interpreter it differs: a set lists its items sorted, or in the
//! order given, not in hash order; an array is its items' text, unpadded;
//! a coordinate is named as one, and a caller's input is a placeholder.

use crate::values::dtype::{FloatTy, TimeTy, TimeUnit};
use crate::values::num::NAT;
use crate::values::text::{py_float, py_repr};
use crate::values::{CoordDType, DType, Num};

use super::Arg;

/// `template.format(*args)`: `{}` and `{!r}` fields take the arguments in
/// turn, any format spec aside, and doubled braces are one.
pub(super) fn filled(template: &str, args: &[Arg]) -> String {
    let mut args = args.iter();
    let mut out = String::new();
    let mut rest = template;
    while let Some(at) = rest.find(['{', '}']) {
        out.push_str(&rest[..at]);
        let tail = &rest[at..];
        if tail.starts_with("{{") || tail.starts_with("}}") {
            out.push_str(&tail[..1]);
            rest = &tail[2..];
            continue;
        }
        let end = tail.find('}').map_or(tail.len(), |e| e + 1);
        if let Some(arg) = args.next() {
            out.push_str(&arg.text(tail[..end].contains("!r")));
        }
        rest = &tail[end..];
    }
    out.push_str(rest);
    out
}

impl Arg {
    /// The argument as a message shows it: `str` of it, or with `repr`
    /// its `repr`.
    pub fn text(&self, repr: bool) -> String {
        match self {
            Arg::Num(n) => num_text(*n, repr),
            Arg::Int(i) => i.to_string(),
            Arg::Float(x) => py_float(*x),
            Arg::Str(s) if repr => py_repr(s),
            Arg::Str(s) => s.clone(),
            Arg::DType(d) if repr => dtype_repr(&CoordDType::native(d.clone())),
            Arg::DType(d) => d.to_string(),
            Arg::NumSet(ns) => {
                let mut ns = ns.clone();
                ns.sort_by(|a, b| a.as_f64().total_cmp(&b.as_f64()));
                ns.dedup_by(|a, b| a.as_f64() == b.as_f64());
                set(ns.into_iter().map(|n| num_text(n, true)))
            }
            Arg::Difference(first, second) => {
                let mut kept: Vec<&String> = vec![];
                for name in first.iter().filter(|n| !second.contains(n)) {
                    if !kept.contains(&name) {
                        kept.push(name);
                    }
                }
                set(kept.into_iter().map(|n| py_repr(n)))
            }
            Arg::CoordDTypes(ds) => set(ds.iter().map(dtype_repr)),
            Arg::Column(c) => {
                let items = (0..c.len()).map(|i| match c.get(i) {
                    n @ Num::Time(..) => format!("'{}'", num_text(n, false)),
                    n => num_text(n, false),
                });
                format!("[{}]", items.collect::<Vec<_>>().join(" "))
            }
            Arg::This | Arg::Coord(_) => "the coordinate".into(),
            Arg::Input(_) => "<input>".into(),
            Arg::Given(_) => String::new(),
        }
    }
}

/// A Python set of these reprs.
fn set(items: impl Iterator<Item = String>) -> String {
    let items: Vec<String> = items.collect();
    match items.is_empty() {
        true => "set()".into(),
        false => format!("{{{}}}", items.join(", ")),
    }
}

/// `repr(np.dtype(..))`: `dtype('int64')`, `dtype('<M8[ns]')`.
fn dtype_repr(dtype: &CoordDType) -> String {
    let name = match dtype.dtype {
        DType::Time(_) => dtype.dtype.descr(dtype.big_endian),
        _ => dtype.name(),
    };
    format!("dtype({})", py_repr(&name))
}

/// A number as numpy's `str` or `repr` of its scalar shows it, a Python
/// number as Python's.
fn num_text(n: Num, repr: bool) -> String {
    let typed = |text: String| match repr {
        true => format!("np.{}({text})", n.dtype()),
        false => text,
    };
    match n {
        Num::PyInt(i) => i.to_string(),
        Num::PyFloat(x) => py_float(x),
        Num::Bool(b) if repr => format!("np.{}_", if b { "True" } else { "False" }),
        Num::Bool(b) => if b { "True" } else { "False" }.into(),
        Num::Int(i, _) => typed(i.to_string()),
        Num::Float(x, FloatTy::F64) => typed(py_float(x)),
        Num::Float(x, FloatTy::F32) => typed(py_float32(x as f32)),
        Num::Time(ticks, ty) => time_text(ticks, ty, repr),
    }
}

/// `str` of a float32 as numpy shows it: its own shortest digits, laid
/// out as Python lays out a float's.
fn py_float32(x: f32) -> String {
    match x.is_finite() && x != 0.0 {
        // the shortest float64 that reads back as the float32's digits
        true => py_float(format!("{x:e}").parse().expect("a float's own digits")),
        false => py_float(x.into()),
    }
}

/// A datetime64 or timedelta64 as numpy shows it: `str` the ISO instant,
/// or the count and its unit's name; `repr` the constructor call.
fn time_text(ticks: i64, ty: TimeTy, repr: bool) -> String {
    let code = &ty.unit_text().trim_matches(['[', ']']).to_string();
    let class = if ty.delta {
        "timedelta64"
    } else {
        "datetime64"
    };
    if ticks == NAT {
        return match (repr, ty.unit) {
            (false, _) => "NaT".into(),
            (true, TimeUnit::Generic) => format!("np.{class}('NaT')"),
            (true, _) => format!("np.{class}('NaT',{})", py_repr(code)),
        };
    }
    let count = i128::from(ticks) * i128::from(ty.mult.max(1));
    if ty.delta {
        return match repr {
            true if ty.unit == TimeUnit::Generic => format!("np.timedelta64({ticks})"),
            true => format!("np.timedelta64({ticks},{})", py_repr(code)),
            false => match unit_name(ty.unit) {
                "" => count.to_string(),
                name => format!("{count} {name}"),
            },
        };
    }
    let text = instant(count, ty.unit).unwrap_or_else(|| ticks.to_string());
    match repr {
        true => format!("np.datetime64({})", py_repr(&text)),
        false => text,
    }
}

/// The plural English name numpy gives a duration's unit.
fn unit_name(unit: TimeUnit) -> &'static str {
    match unit {
        TimeUnit::Y => "years",
        TimeUnit::M => "months",
        TimeUnit::W => "weeks",
        TimeUnit::D => "days",
        TimeUnit::H => "hours",
        TimeUnit::Min => "minutes",
        TimeUnit::S => "seconds",
        TimeUnit::Ms => "milliseconds",
        TimeUnit::Us => "microseconds",
        TimeUnit::Ns => "nanoseconds",
        TimeUnit::Ps => "picoseconds",
        TimeUnit::Fs => "femtoseconds",
        TimeUnit::As => "attoseconds",
        TimeUnit::Generic => "",
    }
}

/// An instant `count` units after the epoch, as numpy spells it to its
/// unit: `1970-06`, `1970-01-06`, `1970-01-01T00:00:05.500`. None for a
/// date chrono cannot hold.
fn instant(count: i128, unit: TimeUnit) -> Option<String> {
    let date = |days: i128| {
        let days = i32::try_from(days.checked_add(719_163)?).ok()?;
        let date = chrono::NaiveDate::from_num_days_from_ce_opt(days)?;
        Some(date.format("%Y-%m-%d").to_string())
    };
    let (per_day, digits) = match unit {
        TimeUnit::Y => return Some((1970 + count).to_string()),
        TimeUnit::M => {
            let (year, month) = (1970 + count.div_euclid(12), count.rem_euclid(12) + 1);
            return Some(format!("{year}-{month:02}"));
        }
        TimeUnit::W => return date(count.checked_mul(7)?),
        TimeUnit::D | TimeUnit::Generic => return date(count),
        TimeUnit::H => (24, None),
        TimeUnit::Min => (24 * 60, None),
        TimeUnit::S => (86_400, Some(0)),
        TimeUnit::Ms => (86_400_000, Some(3)),
        TimeUnit::Us => (86_400_000_000, Some(6)),
        TimeUnit::Ns => (86_400_000_000_000, Some(9)),
        TimeUnit::Ps => (86_400_000_000_000_000, Some(12)),
        TimeUnit::Fs => (86_400_000_000_000_000_000, Some(15)),
        TimeUnit::As => (86_400_000_000_000_000_000_000, Some(18)),
    };
    let (day, within) = (count.div_euclid(per_day), count.rem_euclid(per_day));
    let clock = match (unit, digits) {
        (TimeUnit::H, _) => format!("{within:02}"),
        (TimeUnit::Min, _) => format!("{:02}:{:02}", within / 60, within % 60),
        (_, Some(digits)) => {
            let scale = 10i128.pow(digits);
            let secs = within / scale;
            let clock = format!("{:02}:{:02}:{:02}", secs / 3600, secs / 60 % 60, secs % 60);
            match digits {
                0 => clock,
                d => format!("{clock}.{:0d$}", within % scale, d = d as usize),
            }
        }
        _ => unreachable!("a unit finer than a day has digits"),
    };
    Some(format!("{}T{clock}", date(day)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::values::dtype::IntTy;

    fn shown(arg: Arg) -> (String, String) {
        (arg.text(false), arg.text(true))
    }

    #[test]
    fn numbers_show_as_numpy_shows_them() {
        // str and repr of each scalar, as numpy 2 gives them
        let ns = |ticks, delta| Num::ns(ticks, delta);
        let ty = |unit, mult, delta| TimeTy { delta, unit, mult };
        let cases = [
            (Num::Int(5, IntTy::I64), "5", "np.int64(5)"),
            (Num::Int(3, IntTy::U8), "3", "np.uint8(3)"),
            (Num::Float(1.0, FloatTy::F64), "1.0", "np.float64(1.0)"),
            (
                Num::Float(0.1f32.into(), FloatTy::F32),
                "0.1",
                "np.float32(0.1)",
            ),
            (Num::Bool(true), "True", "np.True_"),
            (Num::PyFloat(2.5), "2.5", "2.5"),
            (
                ns(1_704_164_645_500_000_000, false),
                "2024-01-02T03:04:05.500000000",
                "np.datetime64('2024-01-02T03:04:05.500000000')",
            ),
            (
                ns(-1, false),
                "1969-12-31T23:59:59.999999999",
                "np.datetime64('1969-12-31T23:59:59.999999999')",
            ),
            (
                Num::Time(5, ty(TimeUnit::D, 1, false)),
                "1970-01-06",
                "np.datetime64('1970-01-06')",
            ),
            (
                Num::Time(5, ty(TimeUnit::S, 1, false)),
                "1970-01-01T00:00:05",
                "np.datetime64('1970-01-01T00:00:05')",
            ),
            (
                Num::Time(5, ty(TimeUnit::M, 1, false)),
                "1970-06",
                "np.datetime64('1970-06')",
            ),
            (ns(NAT, false), "NaT", "np.datetime64('NaT','ns')"),
            (ns(5, true), "5 nanoseconds", "np.timedelta64(5,'ns')"),
            (
                Num::Time(1, ty(TimeUnit::S, 1, true)),
                "1 seconds",
                "np.timedelta64(1,'s')",
            ),
            (
                Num::Time(5, ty(TimeUnit::Ns, 10, true)),
                "50 nanoseconds",
                "np.timedelta64(5,'10ns')",
            ),
            (ns(NAT, true), "NaT", "np.timedelta64('NaT','ns')"),
        ];
        for (n, text, repr) in cases {
            assert_eq!(shown(Arg::Num(n)), (text.into(), repr.into()), "{n:?}");
        }
    }

    #[test]
    fn dtypes_and_sets_show_as_python_shows_them() {
        let time = DType::Time(TimeTy::ns(false));
        let int = DType::Int(IntTy::I64);
        assert_eq!(
            shown(Arg::DType(time.clone())),
            ("datetime64[ns]".into(), "dtype('<M8[ns]')".into())
        );
        assert_eq!(shown(Arg::DType(int.clone())).1, "dtype('int64')");
        let big = CoordDType {
            dtype: DType::Float(FloatTy::F64),
            big_endian: true,
        };
        let dtypes = Arg::CoordDTypes(vec![CoordDType::native(int), big]);
        assert_eq!(dtypes.text(false), "{dtype('int64'), dtype('>f8')}");
        let nums = Arg::NumSet(vec![Num::Int(3, IntTy::I64), Num::Int(1, IntTy::I64)]);
        assert_eq!(nums.text(false), "{np.int64(1), np.int64(3)}");
        assert_eq!(Arg::NumSet(vec![]).text(false), "set()");
        let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect();
        let missing = Arg::Difference(names(&["depth", "time", "depth"]), names(&["time"]));
        assert_eq!(missing.text(false), "{'depth'}");
        assert_eq!(Arg::Float(1.0).text(false), "1.0");
    }

    #[test]
    fn a_template_takes_its_arguments_in_turn() {
        let args = [Arg::Str("a".into()), Arg::Str("b".into()), Arg::Int(3)];
        let out = filled("{} {{x}} {!r} {:d}", &args);
        assert_eq!(out, "a {x} 'b' 3");
    }
}
