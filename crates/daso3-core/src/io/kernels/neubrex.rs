//! The native Neubrex kernels, as dascore's readers describe their files:
//! DAS version 1, an `Acoustic` dataset whose attrs state both grids
//! (`dascore.io.neubrex.utils_das`), and RFS version 1, a `data` dataset
//! beside its stored times and depths (`dascore.io.neubrex.utils_rfs`).

use std::sync::Arc;

use super::found::{Ctx, Field, Fields, Found, Make, Named, Patch, Payload, Then};
use super::header::{datetime64, items, need, text_of};
use super::{Kernel, dtype_of, layout_of, manager, read_numbers};
use crate::coords::Coord;
use crate::coords::build::{self, Step};
use crate::coords::numeric::CoordDType;
use crate::coords::stored::{self, Ask, Decode};
use crate::io::h5::{Attrs, Decline, File, Obj, Result, Value, declined};
use crate::manager::CoordManager;
use crate::values::{Num, TimeTy};

const DAS_DATA: &str = "/Acoustic";
const RFS_DATA: &str = "/data";

/// `_get_attr_dict`'s mapping for DAS files.
const DAS_MAP: &[(&str, &str)] = &[
    ("GaugeLength", "gauge_length"),
    ("GaugeLengthUnit", "gauge_length_units"),
    ("GaugeLengthUnits", "gauge_length_units"),
    ("IndexOfRefraction", "index_of_refraction"),
    (
        "PhaseToStrainConversion(MicroStrainPerRadian)",
        "phase_to_strain",
    ),
    ("NEUBRESCOPE.DAS.SerialNum", "interrogator.serial_number"),
    ("NEUBRESCOPE.DAS.Model", "interrogator.model"),
    ("DistanceDecimationFilter", "distance_decimation_filter"),
    ("TimeDecimationFilter", "time_decimation_filter"),
];

/// `_get_attr_dict`'s mapping for RFS files, its names lowercased: they
/// match whatever their case.
const RFS_MAP: &[(&str, &str)] = &[
    ("api", "api"),
    ("fieldname", "field_name"),
    ("wellid", "well_id"),
    ("wellname", "well_name"),
    ("wellboreid", "well_bore_id"),
];

/// An object's attrs by lowercased name, a later one in h5py's listing
/// taking a name an earlier one held.
fn lowered(obj: &Obj) -> Result<Attrs> {
    let mut out = Attrs::new();
    for (name, value) in &obj.attrs {
        if out.insert(name.to_lowercase(), value.clone()).is_some() {
            obj.listed_attrs()?; // which one wins follows that listing
        }
    }
    Ok(out)
}

fn obj(file: &File, path: &str) -> Result<Arc<Obj>> {
    file.obj(path)?
        .ok_or_else(|| Decline::new(format!("no {path}")))
}

fn number(attrs: &Attrs, name: &str) -> Result<Num> {
    match need(attrs, name)? {
        Value::Number(x @ (Num::Int(..) | Num::Float(..) | Num::Bool(_))) => Ok(*x),
        _ => declined(format!("attribute {name} is not a number")),
    }
}

/// `attrs[name] in {0, 1}`: a decimation dascore reads.
fn undecimated(attrs: &Attrs, name: &str) -> Result<()> {
    match number(attrs, name)?.as_f64() {
        0.0 | 1.0 => Ok(()),
        _ => declined("a decimated file"),
    }
}

fn shape(data: &Obj) -> Result<(u64, u64)> {
    let info = data.info().ok_or_else(|| Decline::new("data is a group"))?;
    match info.shape[..] {
        [rows, columns] => Ok((rows, columns)),
        _ => declined("data that is not two-dimensional"),
    }
}

/// The grids a DAS file states (`_get_coord_manager`).
fn das_coords(data: &Obj, ctx: &mut Ctx<'_>) -> Result<CoordManager> {
    let attrs = &data.attrs;
    let (rows, columns) = shape(data)?;
    undecimated(attrs, "TimeDecimationFilter")?;
    let gps = text_of(need(attrs, "GPSTimeStamp(UTC)")?)?;
    let cpu = text_of(need(attrs, "CPUTimeStamp(UTC)")?)?;
    let start = datetime64(if gps.is_empty() { &cpu } else { &gps })?
        .ok_or_else(|| Decline::new("no start time"))?;
    let interval = match need(attrs, "TimeSamplingInterval(seconds)")? {
        Value::Number(x @ (Num::Int(..) | Num::Float(..))) => x.as_f64(),
        _ => return declined("an interval that is not a number"),
    };
    let step = stored::step_from_interval(interval)
        .ok_or_else(|| Decline::new("an interval Python refuses"))?;
    let time = build::sampled(
        Num::Time(start, TimeTy::ns(false)),
        step,
        rows as usize,
        None,
    )?;
    undecimated(attrs, "DistanceDecimationFilter")?;
    let spacing = number(attrs, "SpatialSamplingInterval")?;
    let units = (ctx.units)(&text_of(need(attrs, "StartStopPositionUnit")?)?)?;
    let first = number(attrs, "StartPosition")?;
    let distance = build::sampled(first, Step::Num(spacing), columns as usize, units)?;
    manager(
        vec![("time", None, time), ("distance", None, distance)],
        &["time", "distance"],
        ctx.limit,
    )
}

fn das(file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
    let data = obj(file, DAS_DATA)?;
    let coords = das_coords(&data, ctx)?;
    let mut shared = items(&data.attrs, DAS_MAP, &[])?;
    let units = text_of(need(&data.attrs, "DataPhysicalUnit")?)?;
    shared.set("data_units", quantity(&units.replace('-', ""), ctx)?);
    let then = vec![Then {
        name: "gauge_length",
        to: "m",
        from: "",
    }];
    let class = ("dascore.io.neubrex.core", "NeubrexDASPatchAttrs");
    Ok(Found {
        shared,
        then,
        patches: vec![patch(&data, coords, class)?],
    })
}

/// A stored coordinate of an RFS file (`stored_coord` of a node).
fn stored(
    node: &Obj,
    name: &str,
    decode: Decode,
    units: Option<Arc<str>>,
    ctx: &mut Ctx<'_>,
) -> Result<Coord> {
    if node.info().map(|i| i.shape.len()) != Some(1) {
        return declined("labels that are not one-dimensional");
    }
    let labels = read_numbers(node)?;
    let ask = Ask {
        snap: ctx.snap.names(name),
        decode,
        stated: None,
        count: None,
        units,
        max_shift: ctx.max_shift,
        max_shift_text: ctx.max_shift_text.clone(),
        limit: ctx.limit,
    };
    let out = stored::stored_coord(&labels, &ask)
        .ok_or_else(|| Decline::new(format!("{name} labels not read natively")))?;
    if let Some(kept) = out.kept {
        ctx.kept.push((name.into(), kept));
    }
    Ok(out.coord)
}

fn rfs(file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
    let data = obj(file, RFS_DATA)?;
    // unix stamps in microseconds
    let stamps = obj(file, "/stamps_unix")?;
    let time = stored(&stamps, "time", Decode::SecondsOver(1e6), None, ctx)?;
    let depth = obj(file, "/depth")?;
    // `parse_units` of the stated unit: None where it does not parse
    let units = match depth.attrs.get("unit") {
        None => None,
        Some(Value::Text(t)) => (ctx.units)(t).ok().flatten(),
        Some(_) => return declined("a unit that is not text"),
    };
    let distance = stored(&depth, "distance", Decode::Same, units, ctx)?;
    let coords = manager(
        vec![("time", None, time), ("distance", None, distance)],
        &["time", "distance"],
        ctx.limit,
    )?;
    super::fits(&coords, &data)?;
    let mut shared = items(&lowered(&data)?, RFS_MAP, &[])?;
    // `str.replace` of the label: bytes refuse it
    let Value::Text(label) = need(&data.attrs, "DataUnitLabel")? else {
        return declined("a unit label that is not text");
    };
    shared.set("data_units", quantity(&label.replace('-', ""), ctx)?);
    let class = ("dascore.io.neubrex.core", "NeubrexRFSPatchAttrs");
    Ok(Found {
        shared,
        then: vec![],
        patches: vec![patch(&data, coords, class)?],
    })
}

/// `get_quantity(text)`, parsed here first: its warnings are given at once
/// (a parse dascore caches warns only the first time), and text it refuses
/// declines the file.
fn quantity(text: &str, ctx: &mut Ctx<'_>) -> Result<Field> {
    (ctx.units)(text)?;
    Ok(Field::Quantity(text.into()))
}

/// The one patch of a file, its data the dataset itself (`_dataset_meta`).
fn patch(data: &Obj, coords: CoordManager, class: (&'static str, &'static str)) -> Result<Patch> {
    Ok(Patch {
        coords,
        dtype: dtype_of(data)?.name(),
        attrs: Payload {
            class,
            make: Make::FromDict,
            fields: Fields::default(),
            known: false,
        },
        source: Named::Dataset(data.path.clone(), layout_of(data)),
    })
}

macro_rules! neubrex_kernel {
    ($kind:ident, $static:ident, $name:literal, $format:literal, $found:ident, $data:ident) => {
        /// A Neubrex kernel.
        pub struct $kind;

        pub static $static: $kind = $kind;

        impl Kernel for $kind {
            fn name(&self) -> &'static str {
                $name
            }

            fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
                &[($format, "1")]
            }

            fn found(&self, file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
                $found(file, ctx)
            }

            fn read(
                &self,
                file: &File,
                key: &str,
                windows: &[(u64, u64)],
                dtype: &CoordDType,
                out: &mut [u8],
            ) -> Result<()> {
                super::keyed_window(file, key, $data, windows, dtype, out)
            }
        }
    };
}

neubrex_kernel!(
    NeubrexDas,
    NEUBREX_DAS,
    "neubrex_das",
    "NeubrexDAS",
    das,
    DAS_DATA
);
neubrex_kernel!(
    NeubrexRfs,
    NEUBREX_RFS,
    "neubrex_rfs",
    "NeubrexRFS",
    rfs,
    RFS_DATA
);
