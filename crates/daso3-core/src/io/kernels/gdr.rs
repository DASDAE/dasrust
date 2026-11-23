//! The native GDR kernel: version 1, its raw data with the times it stores
//! and a distance grid from the acquisition's sample spacing, as dascore's
//! reader describes it (`dascore.io.gdr.utils_das`).

use std::sync::Arc;

use super::found::{Constant, Ctx, Field, Fields, Found, Make, Named, Patch, Payload, Then};
use super::header::{float_of, need, text_of, unpack};
use super::{Kernel, dtype_of, layout_of, manager, read_numbers};
use crate::coords::build::{self, Step};
use crate::coords::numeric::CoordDType;
use crate::coords::stored::{self, Ask, Decode};
use crate::io::detect::{Answer, py};
use crate::io::h5::{Decline, File, Obj, Result, Value, declined};
use crate::values::{Num, TimeUnit};

const ACQ: &str = "DasMetadata/Interrogator/Acquisition";
const DATA: &str = "/DasRawData/RawData";
const TIMES: &str = "/DasRawData/DasTimeArray";

/// `_V1_ATTR_MAP`: "path.attr" -> attr name.
const V1_ATTR_MAP: &[(&str, &str)] = &[
    (
        "DasMetadata/Interrogator/Acquisition.GaugeLength",
        "gauge_length",
    ),
    (
        "DasMetadata/Interrogator/Acquisition.GaugeLengthUnit",
        "gauge_length_units",
    ),
    (
        "DasMetadata/Interrogator/Acquisition.UnitOfMeasure",
        "data_units",
    ),
    (
        "DasMetadata/Interrogator.SerialNumber",
        "interrogator.serial_number",
    ),
];

/// The values `extract_h5_attrs` fills as blank.
const FILLED: [&str; 2] = ["NaN", "nan"];

fn obj(file: &File, path: &str) -> Result<Arc<Obj>> {
    file.obj(path)?
        .ok_or_else(|| Decline::new(format!("no {path}")))
}

/// The text a value reads as once `unbyte`d and then unpacked, where it is
/// text: an array of bytes keeps its element as bytes.
fn read_text(v: &Value) -> Result<Option<String>> {
    Ok(match v {
        Value::Text(t) => Some(t.clone()),
        Value::Bytes(b) => Some(
            String::from_utf8(b.clone()).map_err(|_| Decline::new("bytes that are not UTF-8"))?,
        ),
        Value::Strings {
            vlen: true, items, ..
        } if items.len() == 1 => Some(String::from_utf8_lossy(&items[0]).into_owned()),
        Value::Unsupported => return declined("a value not read natively"),
        _ => None,
    })
}

/// `extract_h5_attrs(resource, _V1_ATTR_MAP, fill_values={"NaN": "", ...})`.
fn attrs(file: &File) -> Result<Fields> {
    let mut out = Fields::default();
    for (address, name) in V1_ATTR_MAP {
        let (base, attr) = address
            .split_once('.')
            .ok_or_else(|| Decline::new("an address without an attr"))?;
        let node = obj(file, &format!("/{base}"))?;
        let value = need(&node.attrs, attr)?;
        // an array left after unpacking is no key of the fill values
        let many = match value {
            Value::Numbers(store) => store.size() != 1,
            Value::Strings { items, .. } => items.len() != 1,
            _ => false,
        };
        if many {
            return declined("an attr dascore cannot look up");
        }
        let filled = read_text(value)?.is_some_and(|t| FILLED.contains(&t.as_str()));
        let field = if filled {
            Field::Text(String::new())
        } else {
            Field::Attr(value.clone(), true)
        };
        out.set(name, field);
    }
    Ok(out)
}

/// The data's dims, in dascore's names (`_get_dims`).
fn dims(data: &Obj) -> Result<Vec<String>> {
    let named = match need(&data.attrs, "DasDimensions")? {
        Value::Strings { items, shape, .. } if shape.len() == 1 => items
            .iter()
            .map(|b| String::from_utf8(b.clone()).map_err(|_| Decline::new("bytes not UTF-8")))
            .collect::<Result<Vec<_>>>()?,
        _ => return declined("dimensions that are not a list of text"),
    };
    let mut out = [String::new(), String::new()];
    for (i, dim) in named.iter().enumerate() {
        let name = if dim.starts_with("time") {
            "time"
        } else if dim == "locus" {
            "distance"
        } else {
            continue;
        };
        let Some(slot) = out.get_mut(i) else {
            return declined("a dimension past the second");
        };
        *slot = name.into();
    }
    if out.iter().any(String::is_empty) {
        return declined("dimensions dascore refuses");
    }
    Ok(out.to_vec())
}

fn found(file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
    let shared = attrs(file)?;
    let then = vec![Then {
        name: "gauge_length",
        to: "m",
        from: "",
    }];
    let times = obj(file, TIMES)?;
    if times.info().map(|i| i.shape.len()) != Some(1) {
        return declined("times that are not one-dimensional");
    }
    let ask = Ask {
        snap: ctx.snap.names("time"),
        decode: Decode::Ticks(TimeUnit::Ns),
        stated: None,
        count: None,
        units: None,
        max_shift: ctx.max_shift,
        max_shift_text: ctx.max_shift_text.clone(),
        limit: ctx.limit,
    };
    let time = stored::stored_coord(&read_numbers(&times)?, &ask)
        .ok_or_else(|| Decline::new("times not read natively"))?;
    if let Some(kept) = time.kept {
        ctx.kept.push(("time".into(), kept));
    }
    let data = obj(file, DATA)?;
    let dims = dims(&data)?;
    let shape = &data
        .info()
        .ok_or_else(|| Decline::new("data is a group"))?
        .shape;
    if shape.len() != 2 {
        return declined("data that is not two-dimensional");
    }
    let along = dims
        .iter()
        .position(|d| d == "distance")
        .ok_or_else(|| Decline::new("no distance dimension"))?;
    let acq = obj(file, &format!("/{ACQ}"))?;
    let spacing = float_of(need(&acq.attrs, "SpatialSamplingInterval")?)?;
    let unit_text = text_of(need(&acq.attrs, "SpatialSamplingIntervalUnit")?)?;
    let units = (ctx.units)(&unit_text)?;
    let start = distance_start(file, &unit_text, units.is_some())?;
    let distance = build::sampled(
        Num::PyFloat(start),
        Step::Num(Num::PyFloat(spacing)),
        shape[along] as usize,
        units,
    )?;
    let coords = manager(
        vec![("time", None, time.coord), ("distance", None, distance)],
        &dims,
        ctx.limit,
    )?;
    super::fits(&coords, &data)?;
    Ok(Found {
        shared,
        then,
        patches: vec![Patch {
            coords,
            dtype: dtype_of(&data)?.name(),
            attrs: Payload {
                class: ("dascore.io.gdr.core", "GDRPatchAttrs"),
                make: Make::FromDict,
                fields: Fields::default(),
                known: false,
            },
            source: Named::Dataset(data.path.clone(), layout_of(&data)),
        }],
    })
}

/// Where the channels start along the fiber, in the spacing's units
/// (`_get_distance_start`): the fiber's `FiberStartLocation`, 0 where it is
/// missing, not a number or not finite. Declined where it would convert
/// from other units, or its units do not parse: dascore converts it, or
/// warns and starts at 0.
fn distance_start(file: &File, spacing_units: &str, parsed: bool) -> Result<f64> {
    let Some(fiber) = file.obj("/DasMetadata/Cable/Fiber")? else {
        return Ok(0.0);
    };
    let Some(stated) = fiber.attrs.get("FiberStartLocation") else {
        return Ok(0.0);
    };
    let start = match unpack(stated) {
        v @ (Value::Text(_) | Value::Bytes(_)) => {
            let text = v
                .text()
                .ok_or_else(|| Decline::new("bytes that are not UTF-8"))?;
            match py::parse_float(&text) {
                Ok(x) => x,
                Err(Answer::No) => return Ok(0.0),
                // no finite number, which is no start either
                Err(_) if non_finite(&text) => return Ok(0.0),
                Err(_) => return declined("a fiber start spelled otherwise"),
            }
        }
        v @ Value::Number(_) => float_of(&v)?,
        // float() of an array raises, which reads as no start
        Value::Numbers(_) | Value::Strings { .. } => return Ok(0.0),
        _ => return declined("a fiber start not read natively"),
    };
    if !start.is_finite() {
        return Ok(0.0);
    }
    let from = match fiber.attrs.get("FiberStartLocationUnit").map(unpack) {
        None => String::new(),
        Some(v) => text_of(&v)?,
    };
    if !parsed || !(from.is_empty() || from == spacing_units) {
        return declined("a fiber start in other units");
    }
    Ok(start)
}

/// Whether text is a spelling Python's `float` reads as NaN or infinite.
fn non_finite(text: &str) -> bool {
    let t = text.trim().to_ascii_lowercase();
    let t = t.trim_start_matches(['+', '-']);
    matches!(t, "nan" | "inf" | "infinity")
}

/// The GDR kernel.
pub struct Gdr;

pub static GDR: Gdr = Gdr;

impl Kernel for Gdr {
    fn name(&self) -> &'static str {
        "gdr"
    }

    fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
        &[("GDR_DAS", "1")]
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
pub const CONSTANTS: &[(&str, Constant)] = &[(
    "dascore.io.gdr.utils_das._V1_ATTR_MAP",
    Constant::Map(V1_ATTR_MAP),
)];
