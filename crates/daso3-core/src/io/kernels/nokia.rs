//! The native Nokia OFDR HDF5 kernel: version 1, the downsampled `data` of
//! (channel, time) as dascore's reader describes it (`dascore.io.nokia`):
//! one patch per stored span where the file's mask states the spans its
//! rows hold, each with its distance grid, all on one time grid.

use super::found::{Ctx, Field, Fields, Found, Make, Named, Patch, Payload};
use super::header::{float_of, need};
use super::{Kernel, dtype_of, manager};
use crate::coords::build::{self, Step};
use crate::coords::numeric::CoordDType;
use crate::coords::stored;
use crate::io::h5::{Attrs, Decline, File, Obj, Result, Value, declined, read};
use crate::values::{Num, TimeTy};

const DATA: &str = "/data";
/// `scipy.constants.speed_of_light`, in m/s.
const SPEED_OF_LIGHT: f64 = 299_792_458.0;
/// `_GROUP_INDEX`: the fiber's group index in the gauge length formula.
const GROUP_INDEX: f64 = 1.4677;

/// `float(meta[name])` of a number.
fn number(attrs: &Attrs, name: &str) -> Result<f64> {
    match need(attrs, name)? {
        v @ Value::Number(..) => float_of(v),
        _ => declined(format!("attribute {name} is not a number")),
    }
}

/// The channel spacing in m (`_get_dx`).
fn spacing(attrs: &Attrs) -> Result<f64> {
    let (gauge, gamma) = (number(attrs, "gauge")?, number(attrs, "gamma")?);
    if gamma == 0.0 {
        return declined("a division Python refuses");
    }
    Ok(gauge * (0.25 / 16_777_216.0) / gamma * (SPEED_OF_LIGHT / 2.0 / 1.45) * 4e-9)
}

/// The attrs every span shares (`_get_attrs`).
fn attrs(attrs: &Attrs) -> Result<Fields> {
    let gauge = number(attrs, "gauge")? * SPEED_OF_LIGHT / 250e6 / 2.0 / GROUP_INDEX;
    let mut out = Fields::default();
    out.set("data_category", Field::Text("DAS".into()));
    out.set("data_type", Field::Text("phase".into()));
    out.set("data_units", Field::Text("rad".into()));
    out.set("gauge_length", Field::Float(gauge));
    Ok(out)
}

/// `int(Decimal(repr(x)) * 10**9)`: nanoseconds of the seconds a float
/// was written as.
fn written_ns(x: f64) -> Option<i64> {
    if !x.is_finite() {
        return None;
    }
    // Rust prints the shortest digits that read back, as repr does
    let text = format!("{x:?}");
    let (mantissa, exp) = match text.split_once('e') {
        Some((m, e)) => (m, e.parse::<i32>().ok()?),
        None => (text.as_str(), 0),
    };
    let negative = mantissa.starts_with('-');
    let (whole, fraction) = mantissa
        .trim_start_matches('-')
        .split_once('.')
        .unwrap_or((mantissa.trim_start_matches('-'), ""));
    let digits: i128 = format!("{whole}{fraction}").parse().ok()?;
    let scale = exp + 9 - fraction.len() as i32;
    let ns = if scale >= 0 {
        digits.checked_mul(10i128.checked_pow(scale as u32)?)?
    } else {
        digits / 10i128.checked_pow(scale.unsigned_abs())?
    };
    i64::try_from(if negative { -ns } else { ns }).ok()
}

/// One stored span: its first row, row count and first channel.
type Span = (u64, u64, i128);

/// The spans the rows hold (`_get_spans`): those the mask states where
/// they add up to the channels, else all the channels from zero.
fn spans(attrs: &Attrs, channels: u64, dx: f64) -> Result<Vec<Span>> {
    let whole = vec![(0, channels, 0)];
    let pairs = match attrs.get("masked") {
        None => return Ok(whole),
        Some(Value::Number(x)) if !x.truthy() => return Ok(whole),
        Some(Value::Text(t)) if t.is_empty() => return Ok(whole),
        Some(Value::Bytes(b)) if b.is_empty() => return Ok(whole),
        Some(Value::Numbers(store)) if store.shape.len() == 2 && store.shape[1] == 2 => store
            .column()
            .ok_or_else(|| Decline::new("a mask not read"))?
            .f64_values()
            .into_owned(),
        Some(_) => return declined("a mask dascore cannot read"),
    };
    let mut starts = vec![];
    let mut counts = vec![];
    if dx == 0.0 && !pairs.is_empty() {
        return declined("a division Python refuses");
    }
    for pair in pairs.chunks_exact(2) {
        let first = (pair[0] / dx).trunc();
        let last = (pair[1] / dx).trunc();
        if !first.is_finite() || !last.is_finite() || first.abs() >= 1e18 || last.abs() >= 1e18 {
            return declined("a mask past what int() gives here");
        }
        starts.push(first as i128);
        counts.push(last as i128 - first as i128);
    }
    if starts.is_empty() || counts.iter().sum::<i128>() != channels as i128 {
        return Ok(whole);
    }
    if counts.iter().any(|c| *c < 0) {
        return declined("a span of negative length");
    }
    let mut row = 0;
    let mut out = vec![];
    for (count, first) in counts.into_iter().zip(starts) {
        out.push((row, count as u64, first));
        row += count as u64;
    }
    Ok(out)
}

/// The data's shape, and its spans.
fn layout(data: &Obj) -> Result<(u64, u64, Vec<Span>)> {
    let info = data.info().ok_or_else(|| Decline::new("data is a group"))?;
    let [channels, times] = info.shape[..] else {
        return declined("data that is not two-dimensional");
    };
    let spans = spans(&data.attrs, channels, spacing(&data.attrs)?)?;
    Ok((channels, times, spans))
}

fn found(file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
    let data = file.obj(DATA)?.ok_or_else(|| Decline::new("no data"))?;
    let (_, times, spans) = layout(&data)?;
    let dx = spacing(&data.attrs)?;
    let shared = attrs(&data.attrs)?;
    let start = written_ns(number(&data.attrs, "stream.proc_start")?)
        .ok_or_else(|| Decline::new("a start past range"))?;
    let rate = number(&data.attrs, "new_fs")?;
    let step = stored::step_from_rate(rate).ok_or_else(|| Decline::new("a rate Python refuses"))?;
    let time = build::sampled(
        Num::Time(start, TimeTy::ns(false)),
        step,
        times as usize,
        None,
    )?;
    let metres = (ctx.units)("m")?;
    let dtype = dtype_of(&data)?.name();
    let mut patches = vec![];
    for (index, (_, count, first)) in spans.iter().enumerate() {
        let distance = build::sampled(
            Num::PyFloat(*first as f64 * dx),
            Step::Num(Num::PyFloat(dx)),
            *count as usize,
            metres.clone(),
        )?;
        let coords = manager(
            vec![("distance", None, distance), ("time", None, time.clone())],
            &["distance", "time"],
            ctx.limit,
        )?;
        let source = if spans.len() > 1 {
            Named::Key(index.to_string())
        } else {
            Named::Nothing
        };
        patches.push(Patch {
            coords,
            dtype: dtype.clone(),
            attrs: Payload {
                class: ("dascore.io.nokia.core", "NokiaOFDRPatchAttrs"),
                make: Make::FromDict,
                fields: Fields::default(),
                known: false,
            },
            source,
        });
    }
    Ok(Found {
        shared,
        then: vec![],
        patches,
    })
}

/// The Nokia OFDR HDF5 kernel.
pub struct NokiaH5;

pub static NOKIA_H5: NokiaH5 = NokiaH5;

impl Kernel for NokiaH5 {
    fn name(&self) -> &'static str {
        "nokia_h5"
    }

    fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
        &[("NokiaOFDRH5", "1")]
    }

    fn found(&self, file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
        found(file, ctx)
    }

    /// A window of the rows of the span a key names (`_resolve_rows`).
    fn read(
        &self,
        file: &File,
        key: &str,
        windows: &[(u64, u64)],
        dtype: &CoordDType,
        out: &mut [u8],
    ) -> Result<()> {
        let data = file.obj(DATA)?.ok_or_else(|| Decline::new("no data"))?;
        if dtype_of(&data)? != *dtype {
            return declined("data of another dtype");
        }
        let (_, times, spans) = layout(&data)?;
        let span = match (key, &spans[..]) {
            ("", [one]) => one,
            ("", _) => return declined("several spans and no key"),
            (k, _) => (0..spans.len())
                .find(|i| spans.len() > 1 && i.to_string() == k)
                .map(|i| &spans[i])
                .ok_or_else(|| Decline::new("no span of the key"))?,
        };
        let &[(a, z), (t0, t1)] = windows else {
            return declined("windows of another rank");
        };
        if z > span.1 || t1 > times || a > z || t0 > t1 {
            return declined("a window past the span");
        }
        let shifted = [(span.0 + a, span.0 + z), (t0, t1)];
        let (ds, info) = data.dataset().ok_or_else(|| Decline::new("a group"))?;
        read::stored_window(file, ds, info, &shifted, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn written_seconds() {
        assert_eq!(
            written_ns(1763598751.2712805),
            Some(1_763_598_751_271_280_500)
        );
        assert_eq!(written_ns(0.1), Some(100_000_000));
        assert_eq!(written_ns(-1.5e-7), Some(-150));
        assert_eq!(written_ns(1e-10), Some(0));
        assert_eq!(written_ns(1e16), None);
        assert_eq!(written_ns(f64::NAN), None);
    }
}
