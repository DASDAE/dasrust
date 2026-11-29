//! The native ODH4 kernel: OptaSense's `raw_data` of (channel, time), its
//! grids from the root attrs as dascore's reader checks and builds them
//! (`dascore.io.odh4.utils`): the time step from the span where it agrees
//! with the rate, distances from the channel range and spacing, and the
//! channel numbers along distance.

use super::found::{Constant, Ctx, Field, Fields, Found, Make, Named, Patch, Payload};
use super::header::{datetime64, float_of, int_of, need, unpack};
use super::{Kernel, dtype_of, layout_of, manager};
use crate::coords::build::{self, Step};
use crate::coords::numeric::CoordDType;
use crate::coords::stored;
use crate::io::h5::{self, Attrs, Decline, File, Result, Value, declined};
use crate::manager::CoordManager;
use crate::values::{Column, Num, TimeTy};

const DATA: &str = "/raw_data";

/// `_UNIT_MAP`: descriptions dascore reads as units.
const UNIT_MAP: &[(&str, &str)] = &[("phase shift in radians", "radians")];

/// A root attr as `_read_attrs` gives it: `unbyte`d, then unpacked.
fn attr(attrs: &Attrs, name: &str) -> Result<Value> {
    Ok(match need(attrs, name)? {
        Value::Bytes(b) => {
            Value::Text(String::from_utf8(b.clone()).map_err(|_| Decline::new("bytes not UTF-8"))?)
        }
        v => unpack(v),
    })
}

fn text(attrs: &Attrs, name: &str) -> Result<String> {
    match attr(attrs, name)? {
        Value::Text(t) => Ok(t),
        _ => declined(format!("attribute {name} is not text")),
    }
}

/// `dc.to_datetime64(attrs[name])` of a stated time.
fn time_of(attrs: &Attrs, name: &str) -> Result<i64> {
    datetime64(&text(attrs, name)?)?.ok_or_else(|| Decline::new("a time that is NaT"))
}

/// numpy's int64 arithmetic, declined where it would wrap.
fn checked(x: Option<i64>) -> Result<i64> {
    x.ok_or_else(|| Decline::new("times past int64"))
}

/// The time step (`_get_coords`' checks, then `_time_step`), or None where
/// dascore refuses the file.
fn time_step(rate: f64, span: i64, rows: i64) -> Result<Option<Step>> {
    let Some(Step::Num(Num::Time(nominal, _))) = stored::seconds_step(1.0 / rate) else {
        return declined("a rate whose step is not a time");
    };
    let off = |n: i64| -> Result<i64> {
        Ok(checked(span.checked_sub(checked(n.checked_mul(nominal))?))?.abs())
    };
    let denominator = if rows > 1 && off(rows - 1)? < off(rows)? {
        rows - 1
    } else {
        rows
    };
    let spanned = if denominator == 0 {
        nominal
    } else {
        span / denominator
    };
    // `0.01 * nominal` truncates, as numpy's timedelta product does
    let allowed = (0.01 * nominal as f64).trunc() as i64;
    if checked(spanned.checked_sub(nominal))?.abs() > allowed {
        return Ok(None);
    }
    let by_span = Step::Num(Num::Time(spanned, TimeTy::ns(true)));
    Ok(Some(match stored::step_from_rate(rate) {
        Some(Step::Frac(exact)) => {
            // |span step - exact * 1e9| < 1, compared exactly
            let gap = (spanned as i128) * exact.den - exact.num * 1_000_000_000;
            if gap.abs() < exact.den {
                Step::Frac(exact)
            } else {
                by_span
            }
        }
        Some(_) => by_span,
        None => return declined("a rate Python refuses"),
    }))
}

/// The coordinates (`_get_coords`) of data of `shape` in a file of `size`
/// bytes.
fn coords(attrs: &Attrs, shape: &[u64], size: u64, ctx: &mut Ctx<'_>) -> Result<CoordManager> {
    let [channels, rows] = shape[..] else {
        return declined("data that is not two-dimensional");
    };
    let rate = float_of(&attr(attrs, "sampling rate Hz")?)?;
    if !rate.is_finite() || rate <= 0.0 {
        return declined("an unusable sampling rate");
    }
    let start = time_of(attrs, "starttime")?;
    let end = time_of(attrs, "endtime")?;
    let span = checked(end.checked_sub(start))?;
    let first = int_of(&attr(attrs, "channel_start")?)?;
    let range = int_of(&attr(attrs, "channel_end")?)? - first;
    let step = time_step(rate, span, rows as i64)?;
    let consistent = range == channels as i128 || range == channels as i128 - 1;
    let (Some(step), true) = (step, consistent) else {
        return declined("attrs dascore finds inconsistent with the data");
    };
    let time = build::sampled(
        Num::Time(start, TimeTy::ns(false)),
        step,
        rows as usize,
        None,
    )?;
    let spacing = float_of(&attr(attrs, "channel spacing m")?)?;
    let metres = (ctx.units)("m")?;
    let distance = build::sampled(
        Num::PyFloat(first as f64 * spacing),
        Step::Num(Num::PyFloat(spacing)),
        channels as usize,
        metres,
    )?;
    // numpy's `arange` of these Python ints is int64 only where both ends fit
    let first = i64::try_from(first)
        .ok()
        .filter(|f| f.checked_add(channels as i64).is_some())
        .ok_or_else(|| Decline::new("channel numbers past int64"))?;
    let count = h5::held(size, channels, 8)?;
    let numbers = (0..count as i64).map(|i| first + i).collect();
    let channel = build::labelled(&Column::i64s(numbers), None, ctx.limit)?;
    manager(
        vec![
            ("time", None, time),
            ("distance", None, distance),
            ("channel", Some("distance"), channel),
        ],
        &["distance", "time"],
        ctx.limit,
    )
}

/// The attrs (`_get_attrs_dict`).
fn fields(attrs: &Attrs, ctx: &mut Ctx<'_>) -> Result<Fields> {
    let stated = text(attrs, "raw_data_units")?;
    let units = UNIT_MAP
        .iter()
        .find(|(k, _)| *k == stated)
        .map_or(stated.as_str(), |(_, v)| v);
    // `parse_units`: the text where it reads as units, else None
    let units = match (ctx.units)(units) {
        Ok(_) => Field::Text(units.into()),
        Err(_) => Field::None,
    };
    let mut out = Fields::default();
    out.set("data_category", Field::Text("DAS".into()));
    out.set("data_units", units);
    out.set(
        "gauge_length",
        Field::Float(float_of(&attr(attrs, "GL m")?)?),
    );
    out.set(
        "scale_factor_to_strain",
        Field::Float(float_of(&attr(attrs, "scale factor to strain")?)?),
    );
    Ok(out)
}

fn found(file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
    let root = file.root()?;
    let data = file.obj(DATA)?.ok_or_else(|| Decline::new("no raw data"))?;
    let shape = data
        .info()
        .ok_or_else(|| Decline::new("data is a group"))?
        .shape
        .clone();
    let coords = coords(&root.attrs, &shape, file.stat.size, ctx)?;
    Ok(Found {
        shared: fields(&root.attrs, ctx)?,
        then: vec![],
        patches: vec![Patch {
            coords,
            dtype: dtype_of(&data)?.name(),
            attrs: Payload {
                class: ("dascore.io.odh4.core", "ODH4PatchAttrs"),
                make: Make::Validate,
                fields: Fields::default(),
                known: false,
            },
            source: Named::Dataset(data.path.clone(), layout_of(&data)),
        }],
    })
}

/// The ODH4 kernel.
pub struct Odh4;

pub static ODH4: Odh4 = Odh4;

impl Kernel for Odh4 {
    fn name(&self) -> &'static str {
        "odh4"
    }

    fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
        &[("ODH4", "1")]
    }

    fn found(&self, file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
        found(file, ctx)
    }

    fn read(
        &self,
        file: &File,
        key: &str,
        windows: &[(u64, u64)],
        dtype: &CoordDType,
        out: &mut [u8],
    ) -> Result<()> {
        super::keyed_window(file, key, DATA, windows, dtype, out)
    }
}

/// The dascore constants this kernel holds copies of.
pub const CONSTANTS: &[(&str, Constant)] =
    &[("dascore.io.odh4.utils._UNIT_MAP", Constant::Map(UNIT_MAP))];
