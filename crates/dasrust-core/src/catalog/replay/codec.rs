//! A view's selections as bytes and back, for pickling a spool with the rows
//! they are replayed onto.

use std::sync::Arc;

use super::{Amount, Offset, Rel, Sel, Selection};
use crate::catalog::pred::{CoordRange, Span};
use crate::relation::codec::{Malformed, R, Read, W, family_code, family_of};
use crate::values::DType;

fn put_flag(w: &mut W, x: bool) {
    w.u8(u8::from(x));
}

fn put_some<T>(w: &mut W, x: Option<&T>, put: impl FnOnce(&mut W, &T)) {
    put_flag(w, x.is_some());
    if let Some(x) = x {
        put(w, x);
    }
}

fn some<T>(r: &mut R<'_>, read: impl FnOnce(&mut R<'_>) -> Read<T>) -> Read<Option<T>> {
    r.flag()?.then(|| read(r)).transpose()
}

fn many<T>(r: &mut R<'_>, mut read: impl FnMut(&mut R<'_>) -> Read<T>) -> Read<Vec<T>> {
    (0..r.len()?).map(|_| read(r)).collect()
}

fn put_span(w: &mut W, x: &Span) {
    w.bound(&x.lo);
    w.bound(&x.hi);
    x.whole.iter().for_each(|&x| put_flag(w, x));
}

fn span(r: &mut R<'_>) -> Read<Span> {
    Ok(Span {
        lo: r.bound()?,
        hi: r.bound()?,
        whole: [r.flag()?, r.flag()?],
    })
}

fn put_rel(w: &mut W, x: &Rel) {
    let Offset { finite, amount } = match x {
        Rel::Open => return w.u8(0),
        Rel::Unresolved => return w.u8(1),
        Rel::Percent(x) => {
            w.u8(2);
            return w.f64(*x);
        }
        Rel::Offset(x) => x,
    };
    match amount {
        Amount::Number { num, ticks } => {
            w.u8(3);
            w.f64(*num);
            w.opt_i64(*ticks);
        }
        Amount::Duration(x, ty) => {
            w.u8(4);
            w.i64(*x);
            w.str(&DType::Time(*ty).to_string());
        }
        Amount::Quantity { ticks, by_unit } => {
            w.u8(5);
            w.opt_i64(*ticks);
            w.u64(by_unit.len() as u64);
            for (unit, x) in by_unit {
                w.str(unit);
                w.f64(*x);
            }
        }
    }
    put_flag(w, *finite);
}

fn rel(r: &mut R<'_>) -> Read<Rel> {
    let amount = match r.u8()? {
        0 => return Ok(Rel::Open),
        1 => return Ok(Rel::Unresolved),
        2 => return Ok(Rel::Percent(r.f64()?)),
        3 => Amount::Number {
            num: r.f64()?,
            ticks: r.opt_i64()?,
        },
        4 => {
            let x = r.i64()?;
            match DType::named(&r.str()?) {
                Some(DType::Time(ty)) if ty.delta => Amount::Duration(x, ty),
                _ => return Err(Malformed),
            }
        }
        5 => Amount::Quantity {
            ticks: r.opt_i64()?,
            by_unit: many(r, |r| Ok((Arc::from(r.str()?), r.f64()?)))?,
        },
        _ => return Err(Malformed),
    };
    let finite = r.flag()?;
    Ok(Rel::Offset(Offset { finite, amount }))
}

fn put_sel(w: &mut W, x: &Sel) {
    match x {
        Sel::Opaque => w.u8(0),
        Sel::Labels => w.u8(1),
        Sel::Samples(lo, hi) => {
            w.u8(2);
            w.opt_i64(*lo);
            w.opt_i64(*hi);
        }
        Sel::Relative(lo, hi) => {
            w.u8(3);
            put_rel(w, lo);
            put_rel(w, hi);
        }
        Sel::Range(x) => {
            w.u8(4);
            w.u8(family_code(x.family));
            put_span(w, &x.native);
            put_some(w, x.by_unit.as_ref(), |w, units| {
                w.u64(units.len() as u64);
                for (unit, x) in units {
                    w.str(unit);
                    put_span(w, x);
                }
            });
            put_some(w, x.times.as_ref(), put_span);
        }
    }
}

fn sel(r: &mut R<'_>) -> Read<Sel> {
    Ok(match r.u8()? {
        0 => Sel::Opaque,
        1 => Sel::Labels,
        2 => Sel::Samples(r.opt_i64()?, r.opt_i64()?),
        3 => Sel::Relative(rel(r)?, rel(r)?),
        4 => Sel::Range(CoordRange {
            family: family_of(r.u8()?)?,
            native: span(r)?,
            by_unit: some(r, |r| many(r, |r| Ok((Arc::from(r.str()?), span(r)?))))?,
            times: some(r, span)?,
        }),
        _ => return Err(Malformed),
    })
}

/// The selections as bytes.
pub fn encode(log: &[Selection]) -> Vec<u8> {
    let mut w = W(vec![]);
    w.u64(log.len() as u64);
    for s in log {
        put_flag(&mut w, s.samples);
        put_flag(&mut w, s.relative);
        w.u64(s.coords.len() as u64);
        for ((name, sel), bare) in s.coords.iter().zip(&s.bare) {
            w.str(name);
            put_sel(&mut w, sel);
            put_flag(&mut w, *bare);
        }
    }
    w.0
}

/// The selections the bytes hold.
pub fn decode(bytes: &[u8]) -> Read<Vec<Selection>> {
    let mut r = R(bytes);
    let log = many(&mut r, |r| {
        let (samples, relative) = (r.flag()?, r.flag()?);
        let each = many(r, |r| Ok(((Arc::from(r.str()?), sel(r)?), r.flag()?)))?;
        let (coords, bare) = each.into_iter().unzip();
        Ok(Selection {
            coords,
            samples,
            relative,
            bare,
        })
    })?;
    if r.0.is_empty() {
        Ok(log)
    } else {
        Err(Malformed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relation::Family;
    use crate::relation::defs::Bound;
    use crate::values::{TimeTy, TimeUnit};

    /// A selection of each kind there is.
    fn every_kind() -> Vec<Selection> {
        let span = |lo, hi| Span {
            lo,
            hi,
            whole: [true, false],
        };
        let number = span(Some(Bound::Num(1.5)), None);
        let range = |by_unit, times| {
            Sel::Range(CoordRange {
                family: Family::Num,
                native: number.clone(),
                by_unit,
                times,
            })
        };
        let offset = |finite, amount| Rel::Offset(Offset { finite, amount });
        let ticks = Some(-4);
        let hours = TimeTy {
            delta: true,
            unit: TimeUnit::H,
            mult: 2,
        };
        let sels = vec![
            range(None, Some(span(None, Some(Bound::Ticks(7))))),
            range(Some(vec![("m".into(), number.clone())]), None),
            Sel::Samples(Some(-2), None),
            Sel::Relative(Rel::Open, Rel::Percent(12.5)),
            Sel::Relative(
                offset(true, Amount::Duration(3, hours)),
                offset(false, Amount::Number { num: 2.0, ticks }),
            ),
            Sel::Relative(
                Rel::Unresolved,
                offset(
                    true,
                    Amount::Quantity {
                        ticks,
                        by_unit: vec![("ft".into(), 3.0)],
                    },
                ),
            ),
            Sel::Labels,
            Sel::Opaque,
        ];
        let one = |(k, sel): (usize, Sel)| Selection {
            samples: matches!(sel, Sel::Samples(..)),
            relative: matches!(sel, Sel::Relative(..)),
            coords: vec![(format!("c{k}").into(), sel), ("y".into(), Sel::Opaque)],
            bare: vec![true, false],
        };
        sels.into_iter().enumerate().map(one).collect()
    }

    #[test]
    fn selections_of_every_kind_read_back() {
        for log in [vec![], every_kind()] {
            let back = decode(&encode(&log)).expect("decodes");
            assert_eq!(format!("{back:?}"), format!("{log:?}"));
        }
    }

    #[test]
    fn bytes_of_no_selections_are_refused() {
        let bytes = encode(&every_kind());
        for n in 0..bytes.len() {
            assert!(decode(&bytes[..n]).is_err(), "{n}");
        }
        assert!(decode(&[&bytes[..], &[0]].concat()).is_err());
        assert!(sel(&mut R(&[9])).is_err() && rel(&mut R(&[9])).is_err());
        // the first selection's flags: by samples, and relative
        for at in [8, 9] {
            let mut flagged = bytes.clone();
            flagged[at] = 2;
            assert!(decode(&flagged).is_err());
        }
        // a bound by samples, whose flag of being there is neither 0 nor 1
        assert!(sel(&mut R(&[&[2, 2][..], &[0; 9]].concat())).is_err());
        // an offset in a type that is a date, no time, and none
        for dtype in ["datetime64[ms]", "float64", "<é8[s]"] {
            let mut w = W(vec![4]);
            w.i64(1);
            w.str(dtype);
            w.u8(1);
            assert!(rel(&mut R(&w.0)).is_err());
        }
    }
}
