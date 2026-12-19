//! Instants counted in years or months, which numpy converts by the
//! calendar: a year or month starts on its first day.

use super::dtype::{TimeTy, TimeUnit};
use super::exact::{floor_div, gcd};

const ATTOS_PER_DAY: i128 = 86_400 * 1_000_000_000_000_000_000;

/// Days from 1970-01-01 to a civil date.
pub fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    days(y.into(), m.into(), d.into()) as i64
}

/// Days from 1970-01-01 to a civil date, wide enough for any i64 year.
fn days(y: i128, m: i128, d: i128) -> i128 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The civil year and month of a day counted from 1970-01-01.
fn civil_from_days(days: i128) -> (i128, i128) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i128::from(m <= 2), m)
}

/// `x * num / den` floored, the ratio reduced first so no exact answer
/// overflows on the way.
fn scaled(x: i128, num: i128, den: i128) -> Option<i128> {
    let g = gcd(num, den);
    Some(floor_div(x.checked_mul(num / g)?, den / g))
}

/// Months per tick of a year or month type, None for any other.
pub fn months(ty: TimeTy) -> Option<i128> {
    match ty.unit {
        TimeUnit::Y => Some(12 * i128::from(ty.mult)),
        TimeUnit::M => Some(i128::from(ty.mult)),
        _ => None,
    }
}

/// An instant's ticks in another instant type, one of them counted in
/// years or months: floored onto the coarser, as numpy casts; None past
/// int64.
pub fn convert(ticks: i64, from: TimeTy, to: TimeTy) -> Option<i64> {
    let out = match (months(from), months(to)) {
        (Some(a), Some(b)) => scaled(ticks.into(), a, b)?,
        (Some(a), None) => {
            let month = i128::from(ticks).checked_mul(a)?;
            let day = days(1970 + month.div_euclid(12), month.rem_euclid(12) + 1, 1);
            scaled(day, ATTOS_PER_DAY, to.attos()?)?
        }
        (None, Some(b)) => {
            let day = scaled(ticks.into(), from.attos()?, ATTOS_PER_DAY)?;
            let (year, month) = civil_from_days(day);
            floor_div((year - 1970).checked_mul(12)? + month - 1, b)
        }
        (None, None) => return None,
    };
    i64::try_from(out).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ty(unit: TimeUnit) -> TimeTy {
        TimeTy {
            delta: false,
            unit,
            mult: 1,
        }
    }

    #[test]
    fn years_and_months_start_on_their_first_day() {
        let (y, m, d) = (ty(TimeUnit::Y), ty(TimeUnit::M), ty(TimeUnit::D));
        // 2020 is fifty years past 1970, which starts on day 18262
        assert_eq!(convert(50, y, d), Some(18_262));
        assert_eq!(convert(18_262 + 40, d, m), Some(601));
        assert_eq!(convert(-1, d, y), Some(-1));
        assert_eq!(convert(601, m, y), Some(50));
        assert_eq!(civil_from_days(days(1999, 12, 31)), (1999, 12));
        // np.datetime64("2020-05-01", "D") is day 18383, month 604; the day
        // before is April's
        assert_eq!(convert(18_383, d, m), Some(604));
        assert_eq!(convert(18_382, d, m), Some(603));
        for (y, month) in (1999..2002).flat_map(|y| (1..=12).map(move |k| (y, k))) {
            let first = days(y, month, 1);
            assert_eq!(civil_from_days(first), (y, month));
            let before = if month == 1 {
                (y - 1, 12)
            } else {
                (y, month - 1)
            };
            assert_eq!(civil_from_days(first - 1), before);
        }
        // past int64 days refused, not wrapped; a far year that fits kept
        let far = i64::try_from((1i128 << 64) * 400 / 146_097).unwrap();
        assert_eq!(convert(far, y, d), None);
        assert_eq!(convert(10i64.pow(16), y, d).map(|x| x > 0), Some(true));
        // two units of fixed length are not this module's to convert
        assert_eq!(convert(5, d, ty(TimeUnit::S)), None);
    }
}
