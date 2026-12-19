//! The native AP Sensing kernel: version 10, its `DAS` dataset described
//! by the one-value datasets of its groups as dascore's reader reads them
//! (`dascore.io.ap_sensing.utils`): a time grid from the start and data
//! rate, and distances spanning the stated positions in the data's columns.

use super::header::{datetime64, text_of, unpacked};
use super::{dtype_of, layout_of};
use crate::coords::build::{self, Step};
use crate::coords::stored;
use crate::error::Error;
use crate::io::h5::{Decline, File, Obj, Result, Value, declined};
use crate::io::kernels::found::{Ctx, Field, Fields, Found, Make, Named, Patch, Payload};
use crate::io::kernels::{Kernel, manager};
use crate::values::{CoordDType, Num, TimeTy};

const DATA: &str = "/DAS";

fn obj(file: &File, path: &str) -> Result<std::sync::Arc<Obj>> {
    file.obj(path)?
        .ok_or_else(|| Decline::new(format!("no {path}")))
}

/// `_maybe_unpack(resource[path])`.
fn one(file: &File, path: &str) -> Result<Value> {
    unpacked(&*obj(file, path)?)
}

/// `unbyte(_maybe_unpack(resource[path]))`, where it is text.
fn text(file: &File, path: &str) -> Result<String> {
    text_of(&one(file, path)?)
}

fn number(v: Value) -> Result<Num> {
    match v {
        Value::Number(x @ (Num::Int(..) | Num::Float(..))) => Ok(x),
        _ => declined("a value that is not a number"),
    }
}

/// `unbyte(_maybe_unpack(node.attrs.get("Unit", "m")))`.
fn unit(node: &Obj) -> Result<String> {
    match node.attrs.get("Unit") {
        None => Ok("m".into()),
        Some(v) => text_of(&super::header::unpack(v)),
    }
}

/// The time coordinate (`_get_time_coord`).
fn time(file: &File, rows: u64, ctx: &mut Ctx<'_>) -> Result<crate::coords::Coord> {
    let rate = number(one(file, "/ProcessingServer/DataRate")?)?;
    let start = text(file, "/Metadata/Timestamp")?;
    if !matches!(text(file, "/Metadata/Timezone")?.as_str(), "UTC" | "UTC+0") {
        return declined("a time zone dascore refuses");
    }
    let count = number(one(file, "/Metadata/TraceCount")?)?;
    if count.int_value() != Some(rows as i128) {
        return declined("a trace count other than the rows");
    }
    let Some(start) = datetime64(&start)? else {
        return declined("no start time");
    };
    let step = stored::step_from_rate(rate.as_f64())
        .ok_or_else(|| Decline::new("a rate Python refuses"))?;
    let units = (ctx.units)("s")?;
    Ok(build::sampled(
        Num::Time(start, TimeTy::ns(false)),
        step,
        rows as usize,
        units,
    )?)
}

/// The distance coordinate (`_get_distance_coord`): the stated span over
/// the columns.
fn distance(file: &File, columns: u64, ctx: &mut Ctx<'_>) -> Result<crate::coords::Coord> {
    let (start, stop) = (
        obj(file, "/DAQ/PositionStart")?,
        obj(file, "/DAQ/PositionEnd")?,
    );
    let units = unit(&start)?;
    if units != unit(&stop)? {
        return declined("positions of other units");
    }
    let (first, last) = (number(unpacked(&start)?)?, number(unpacked(&stop)?)?);
    // numpy wraps an integer span past its type, and warns, or raises under
    // errstate; the engine refuses it, or wraps it too where set to
    let exact = |span: &Num| match (first.int_value(), last.int_value(), span.int_value()) {
        (Some(a), Some(z), Some(d)) => d == z - a,
        _ => true,
    };
    let span = (last - first)
        .ok()
        .filter(exact)
        .ok_or_else(|| Decline::new("positions whose span wraps"))?;
    let step = (span / Num::PyInt(columns as i128)).map_err(Error::from)?;
    let units = (ctx.units)(&units)?;
    Ok(build::sampled(
        first,
        Step::Num(step),
        columns as usize,
        units,
    )?)
}

/// The attrs (`_get_attrs_dict`).
fn attrs(file: &File) -> Result<Fields> {
    let mut out = Fields::default();
    out.set("data_category", Field::Text("DAS".into()));
    let values = [
        ("interrogator.serial_number", "/Interrogator/SerialNumber"),
        ("interrogator.model", "/Interrogator/Model"),
        ("gauge_length", "/ProcessingServer/GaugeLength"),
        (
            "radians_to_nano_strain",
            "/ProcessingServer/RadiansToNanoStrain",
        ),
    ];
    for (name, path) in values {
        out.set(name, Field::Attr(one(file, path)?, false));
    }
    Ok(out)
}

fn found(file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
    let data = obj(file, DATA)?;
    let shape = data
        .info()
        .ok_or_else(|| Decline::new("data is a group"))?
        .shape
        .clone();
    let [rows, columns] = shape[..] else {
        return declined("data that is not two-dimensional");
    };
    let time = time(file, rows, ctx)?;
    let distance = distance(file, columns, ctx)?;
    let coords = manager(
        vec![("time", None, time), ("distance", None, distance)],
        &["time", "distance"],
        ctx.limit,
    )?;
    Ok(Found {
        shared: attrs(file)?,
        then: vec![],
        patches: vec![Patch {
            coords,
            dtype: dtype_of(&data)?.name(),
            attrs: Payload {
                class: "APSensingPatchAttrs",
                make: Make::Validate,
                fields: Fields::default(),
                known: false,
            },
            source: Named::Dataset(data.path.clone(), layout_of(&data)),
        }],
    })
}

/// The AP Sensing kernel.
pub struct ApSensing;

pub static AP_SENSING: ApSensing = ApSensing;

impl Kernel for ApSensing {
    fn name(&self) -> &'static str {
        "ap_sensing"
    }

    fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
        &[("APSensing", "10")]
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
