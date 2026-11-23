//! Instants counted in years or months, which numpy converts by the
//! calendar: a year or month starts on its first day.

use super::dtype::{TimeTy, TimeUnit};
use super::exact::floor_div;

const ATTOS_PER_DAY: i128 = 86_400 * 1_000_000_000_000_000_000;

/// Days from 1970-01-01 to a civil date.
pub fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The civil year and month of a day counted from 1970-01-01.
fn civil_from_days(days: i64) -> (i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(m <= 2), m)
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
        (Some(a), Some(b)) => floor_div(i128::from(ticks).checked_mul(a)?, b),
        (Some(a), None) => {
            let month = i128::from(ticks).checked_mul(a)?;
            let year = 1970 + i64::try_from(month.div_euclid(12)).ok()?;
            let day = days_from_civil(year, (month.rem_euclid(12) + 1) as i64, 1);
            floor_div(i128::from(day).checked_mul(ATTOS_PER_DAY)?, to.attos()?)
        }
        (None, Some(b)) => {
            let attos = i128::from(ticks).checked_mul(from.attos()?)?;
            let day = i64::try_from(floor_div(attos, ATTOS_PER_DAY)).ok()?;
            let (year, month) = civil_from_days(day);
            floor_div(i128::from(year - 1970) * 12 + i128::from(month - 1), b)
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
        assert_eq!(civil_from_days(days_from_civil(1999, 12, 31)), (1999, 12));
    }
}
