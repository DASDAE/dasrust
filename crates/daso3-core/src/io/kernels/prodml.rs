//! The native PRODML kernels: PRODML 2.0 and 2.1 (Sintela ONYX files are
//! PRODML), each raw and frequency band node of the acquisition as dascore's
//! reader describes it (`dascore.io.prodml.utils`), and PRODML_FLAT, one
//! root `DAS` dataset carrying the raw node's attrs.
//!
//! What dascore's reader would raise on (its asserts, a shape the
//! coordinates disagree with, a key it cannot resolve) is declined, so
//! dascore's reader gives its own error.

use std::sync::Arc;

use super::found::{Constant, Ctx, Field, Fields, Found, Make, Named, Patch, Payload, Then};
use super::header::{self, float_of, int_of, items, need, str_of, text_of, timestamp};
use super::{Kernel, layout_of};
use crate::coords::build::Step;
use crate::coords::index::{self, Slice};
use crate::coords::numeric::CoordDType;
use crate::coords::request::{self, Made, Request};
use crate::coords::stored::{self, Ask, Decode};
use crate::io::h5::{Attrs, Decline, Elem, File, Obj, Result, Value, read, values};
use crate::io::readers::Mirror;
use crate::manager::build::{Form, Input, get_coord_manager};
use crate::manager::{Coord, CoordManager};
use crate::values::{Column, Num, Store, TimeTy, TimeUnit};

fn declined<T>(why: impl Into<String>) -> Result<T> {
    Err(Decline::new(why))
}

const ROOT_ATTRS: &[(&str, &str)] = &[
    ("PulseWidth", "pulse_width"),
    ("PulseWidthUnits", "pulse_width_units"),
    ("PulseWidthUnit", "pulse_width_units"),
    ("PulseWidth.uom", "pulse_width_units"),
    ("PulseRate", "pulse_rate"),
    ("PulseRateUnit", "pulse_rate_units"),
    ("PulseRateUnits", "pulse_rate_units"),
    ("PulseRate.uom", "pulse_rate_units"),
    ("GaugeLength", "gauge_length"),
    ("GaugeLengthUnit", "gauge_length_units"),
    ("GaugeLengthUnits", "gauge_length_units"),
    ("GaugeLength.uom", "gauge_length_units"),
    ("AcquisitionId", "acquisition_id"),
    ("FacilityId", "facility_id"),
    ("ServiceCompanyName", "service_company_name"),
    ("schemaVersion", "schema_version"),
    ("SchemaVersion", "schema_version"),
];

const CUSTOM_ATTRS: &[(&str, &str)] = &[
    ("Fibre Refractive Index", "refractive_index"),
    ("Laser Wavelength (nm)", "laser_wavelength"),
    ("FibreIndex", "refractive_index"),
];

const MEASURE_UNITS: &[(&str, &str)] = &[
    ("pulse_width", "s"),
    ("pulse_rate", "Hz"),
    ("gauge_length", "m"),
];

const FBE_NODE_ATTRS: &[(&str, &str)] = &[
    ("StartFrequency", "start_frequency"),
    ("EndFrequency", "end_frequency"),
];

const FBE_PARENT_ATTRS: &[(&str, &str)] = &[
    ("RawReference", "raw_reference"),
    ("TransformSize", "transform_size"),
    ("TransformType", "transform_type"),
    ("WindowFunction", "window_function"),
    ("WindowOverlap", "window_overlap"),
    ("WindowSize", "window_size"),
];

const DATA_ATTRS: &[(&str, &str)] = &[
    ("RawDescription", "data_type"),
    ("RawDataUnit", "data_units"),
    ("FbeDataUnit", "data_units"),
];

/// `dascore.constants.VALID_DATA_TYPES`.
pub const DATA_TYPES: &[&str] = &[
    "",
    "displacement",
    "velocity",
    "acceleration",
    "strain_rate",
    "phase",
    "phase_difference",
    "phase_rate",
    "strain",
    "temperature",
    "temperature_gradient",
    "brillouin_spectrum",
    "fourier_transform",
    "amplitude_spectrum",
    "power_spectrum",
    "power_spectral_density",
    "frequency_band_energy",
    "stalta",
    "kurtosis",
    "envelope",
    "correlation",
    "tau_p",
    "dispersion",
    "phase_weighted_stack",
    "otdr",
];

/// The flat layout's dataset.
pub const FLAT_DATASET: &str = "DAS";

/// The dascore constants these kernels hold copies of.
pub const CONSTANTS: &[(&str, Constant)] = &[
    (
        "dascore.io.prodml.utils._ROOT_ATTRS",
        Constant::Map(ROOT_ATTRS),
    ),
    (
        "dascore.io.prodml.utils._CUSTOM_ATTRS",
        Constant::Map(CUSTOM_ATTRS),
    ),
    (
        "dascore.io.prodml.utils._MEASURE_UNITS",
        Constant::Map(MEASURE_UNITS),
    ),
    (
        "dascore.io.prodml.utils._FBE_NODE_ATTRS",
        Constant::Map(FBE_NODE_ATTRS),
    ),
    (
        "dascore.io.prodml.utils._FBE_PARENT_ATTRS",
        Constant::Map(FBE_PARENT_ATTRS),
    ),
    (
        "dascore.io.prodml.utils._FLAT_DATASET",
        Constant::Names(&[FLAT_DATASET]),
    ),
    (
        "dascore.constants.VALID_DATA_TYPES",
        Constant::Names(DATA_TYPES),
    ),
];

const UTILS: &str = "dascore.io.prodml.utils";

/// One data node (`_ProdMLNodeInfo`).
struct Node {
    name: String,
    raw: bool,
    node: Arc<Obj>,
    parent: Arc<Obj>,
}

/// A group's members as h5py lists them, declined for a dataset.
fn members(obj: &Obj) -> Result<Vec<(String, bool)>> {
    match obj.listed()? {
        Some(m) => Ok(m.to_vec()),
        None => declined("a dataset where a group belongs"),
    }
}

fn child(file: &File, obj: &Obj, name: &str) -> Result<Arc<Obj>> {
    file.obj(&format!("{}/{name}", obj.path.trim_end_matches('/')))?
        .ok_or_else(|| Decline::new("a member not found"))
}

/// The data nodes in the order dascore's reader yields them
/// (`_yield_data_nodes`): frequency band data first, then raw nodes.
fn data_nodes(file: &File) -> Result<Vec<Node>> {
    let acq = file
        .obj("/Acquisition")?
        .ok_or_else(|| Decline::new("no Acquisition"))?;
    let mut out = vec![];
    if let Some(processed) = file.obj("/Acquisition/Processed")? {
        for (name, _) in members(&processed)? {
            if !name.to_lowercase().starts_with("fbe") {
                continue;
            }
            let node = child(file, &processed, &name)?;
            for (sub, _) in members(&node)? {
                if sub.to_lowercase().starts_with("fbedata[") {
                    out.push(Node {
                        node: child(file, &node, &sub)?,
                        name: sub,
                        raw: false,
                        parent: node.clone(),
                    });
                }
            }
        }
    }
    for (name, _) in members(&acq)? {
        if !name.to_lowercase().starts_with("raw") {
            continue;
        }
        let node = child(file, &acq, &name)?;
        let names = members(&node)?;
        let has = |n: &str| names.iter().any(|(m, _)| m == n);
        if !(has("RawDataTime") && has("RawData")) {
            continue;
        }
        out.push(Node {
            name,
            raw: true,
            node,
            parent: acq.clone(),
        });
    }
    Ok(out)
}

/// The dataset holding a node's data (`_node_dataset`).
fn node_dataset(file: &File, node: &Node) -> Result<Arc<Obj>> {
    if !node.raw {
        return Ok(node.node.clone());
    }
    let found: Vec<String> = members(&node.node)?
        .into_iter()
        .map(|(n, _)| n)
        .filter(|n| n.to_lowercase().ends_with("data"))
        .collect();
    match &found[..] {
        [one] => child(file, &node.node, one),
        _ => declined("not one data array in a raw node"),
    }
}

/// `str` of a dataset's dtype, and its dtype.
fn dtype_of(obj: &Obj) -> Result<(CoordDType, String)> {
    let Some(info) = obj.info() else {
        return declined("a group where data belongs");
    };
    let Elem::Num(num, big) = info.elem else {
        return declined("data of a type not read natively");
    };
    let dtype = CoordDType {
        dtype: num.dtype(),
        big_endian: big,
    };
    let name = dtype.name();
    Ok((dtype, name))
}

/// The dims a node states (`_get_node_dims`, `_get_dims_from_attrs`).
fn node_dims(file: &File, node: &Node) -> Result<Vec<String>> {
    let attrs = if node.raw {
        child(file, &node.node, "RawData")?.attrs.clone()
    } else if node.node.attrs.contains_key("Dimensions") {
        node.node.attrs.clone()
    } else {
        node.parent.attrs.clone()
    };
    dims_of(&attrs)
}

fn dims_of(attrs: &Attrs) -> Result<Vec<String>> {
    let rename = |x: &str| -> String {
        match x {
            "locus" | "Locus" | "Distance" => "distance".into(),
            "Time" => "time".into(),
            other => other.into(),
        }
    };
    Ok(match attrs.get("Dimensions") {
        None => vec!["time".into(), "distance".into()],
        Some(Value::Text(_) | Value::Bytes(_)) => {
            let text = text_of(attrs.get("Dimensions").expect("matched"))?;
            text.replace(',', " ")
                .split_whitespace()
                .map(rename)
                .collect()
        }
        Some(Value::Strings { items, shape, .. }) if shape.len() == 1 => items
            .iter()
            .map(|b| {
                let text = String::from_utf8(b.clone())
                    .map_err(|_| Decline::new("dims that are not UTF-8"))?;
                Ok(rename(&text))
            })
            .collect::<Result<_>>()?,
        Some(_) => return declined("dims of another kind"),
    })
}

/// The attrs common to every node: the acquisition's own, mapped, and the
/// vendor attrs under `Custom` (`_get_root_attrs`, `_get_custom_attrs`).
fn base_attrs(file: &File, acq: &Obj) -> Result<(Fields, Vec<Then>)> {
    let mut out = items(&acq.attrs, ROOT_ATTRS, &[])?;
    if let Some(found) = out.get("facility_id") {
        let value = header::value(found).expect("an attribute");
        let joined = match &value {
            Value::Text(t) => t.clone(),
            Value::Bytes(_) => text_of(&value)?,
            Value::Strings { items, .. } => items
                .iter()
                .map(|b| String::from_utf8(b.clone()).ok())
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| Decline::new("ids that are not UTF-8"))?
                .join(","),
            _ => return declined("a facility id that is not text"),
        };
        out.set("facility_id", Field::Text(joined));
    }
    let mut then: Vec<Then> = MEASURE_UNITS
        .iter()
        .map(|(name, to)| Then { name, to, from: "" })
        .collect();
    let mut custom = Fields::default();
    for name in ["Custom/SystemSettings", "Custom"] {
        if let Some(group) = file.obj(&format!("{}/{name}", acq.path))? {
            let names: Vec<&str> = CUSTOM_ATTRS.iter().map(|(n, _)| *n).collect();
            custom.extend(items(&group.attrs, CUSTOM_ATTRS, &names)?);
        }
    }
    then.push(Then {
        name: "laser_wavelength",
        to: "m",
        from: "nm",
    });
    out.extend(custom);
    Ok((out, then))
}

/// The distance coordinate of the acquisition (`_get_distance_coord`).
fn distance(acq: &Obj, ctx: &mut Ctx<'_>) -> Result<Made> {
    let attrs = &acq.attrs;
    let step = float_of(need(attrs, "SpatialSamplingInterval")?)?;
    let count = int_of(need(attrs, "NumberOfLoci")?)?;
    let start = int_of(need(attrs, "StartLocusIndex")?)? as f64 * step;
    let unit = match attrs
        .get("SpatialSamplingIntervalUnit")
        .or(attrs.get("SpatialSamplingInterval.uom"))
    {
        None => String::new(),
        Some(v) => text_of(v)?,
    };
    let units = (ctx.units)(&unit)?;
    let count = usize::try_from(count).map_err(|_| Decline::new("a negative count"))?;
    let req = Request {
        start: Some(Some(Num::PyFloat(start))),
        step: Some(Some(Step::Num(Num::PyFloat(step)))),
        shape: Some(Some(vec![count])),
        units: Some(units),
        limit: ctx.limit,
        ..Request::default()
    };
    request::get_coord(&req).map_err(|e| Decline::new(e.to_string()))
}

/// A time array's first sample.
fn first(obj: &Obj) -> Result<i64> {
    let (ds, info) = obj.dataset().ok_or_else(|| Decline::new("a group"))?;
    let Elem::Num(num, big) = info.elem else {
        return declined("times of another type");
    };
    let raw = ds.read_raw_bytes()?;
    let Some(x) = values::decode(&raw[..num.size().min(raw.len())], num, big)
        .first()
        .copied()
    else {
        return declined("an empty time array");
    };
    x.int_value()
        .and_then(|v| i64::try_from(v).ok())
        .ok_or_else(|| Decline::new("a first time that is not an integer"))
}

/// The labels of a 1-D dataset of numbers.
fn labels(obj: &Obj) -> Result<Column> {
    let (ds, info) = obj.dataset().ok_or_else(|| Decline::new("a group"))?;
    let Elem::Num(num, big) = info.elem else {
        return declined("labels of another type");
    };
    if info.shape.len() != 1 {
        return declined("labels that are not one-dimensional");
    }
    let bytes = ds.read_raw_bytes()?;
    let store = Store::new(num.dtype(), big, vec![info.shape[0] as usize], bytes);
    store
        .column()
        .cloned()
        .ok_or_else(|| Decline::new("labels not read"))
}

/// `_part_time(attrs, name)`.
fn part_time(attrs: &Attrs, name: &str) -> Result<i64> {
    timestamp(&text_of(need(attrs, name)?)?)
}

/// The unit of a time array (`_time_unit`).
fn time_unit(obj: &Obj) -> Result<TimeUnit> {
    let uom = match obj.attrs.get("Uom") {
        None => String::new(),
        Some(v) => str_of(v)?,
    };
    match uom.as_str() {
        "us" => return Ok(TimeUnit::Us),
        "ns" => return Ok(TimeUnit::Ns),
        _ => {}
    }
    let Some(stated) = obj.attrs.get("PartStartTime") else {
        return Ok(TimeUnit::Us);
    };
    // a start pandas does not read is a ValueError, which reads as us
    let Ok(start) = timestamp(&text_of(stated)?) else {
        return declined("a start time spelled otherwise");
    };
    let start_us = start.div_euclid(1000) as f64;
    let first = first(obj)? as f64;
    Ok(
        if (first / 1000.0 - start_us).abs() < (first - start_us).abs() {
            TimeUnit::Ns
        } else {
            TimeUnit::Us
        },
    )
}

/// A node's time coordinate (`_get_time_coord`).
fn time(file: &File, node: &Obj, ctx: &mut Ctx<'_>) -> Result<Made> {
    let names: Vec<String> = members(node)?
        .into_iter()
        .map(|(n, _)| n)
        .filter(|n| n.ends_with("DataTime"))
        .collect();
    let [name] = &names[..] else {
        return declined("not one time array");
    };
    let array = child(file, node, name)?;
    let info = array.info().ok_or_else(|| Decline::new("a group"))?;
    if info.shape.first().copied().unwrap_or(0) == 0 {
        return declined("an empty time array");
    }
    let unit = time_unit(&array)?;
    let mut stated = None;
    if ctx.snap.names("time") {
        let rate = match node.attrs.get("OutputDataRate") {
            None => f64::NAN,
            Some(v) => float_of(&header::unpack(v))?,
        };
        if let (Some(_), true) = (array.attrs.get("PartStartTime"), rate > 0.0) {
            let start = part_time(&array.attrs, "PartStartTime")?;
            let step = stored::step_from_rate(rate)
                .ok_or_else(|| Decline::new("a rate Python refuses"))?;
            stated = Some((Num::Time(start, TimeTy::ns(false)), step));
        }
    }
    let labels = labels(&array)?;
    let units = (ctx.units)("s")?;
    let ask = Ask {
        snap: ctx.snap.names("time"),
        decode: Decode::Ticks(unit),
        stated,
        count: None,
        units,
        max_shift: ctx.max_shift,
        max_shift_text: ctx.max_shift_text.clone(),
        limit: ctx.limit,
    };
    let out = stored::stored_coord(&labels, &ask)
        .ok_or_else(|| Decline::new("time labels not read natively"))?;
    if let Some(kept) = out.kept {
        ctx.kept.push(("time".into(), kept));
    }
    Ok(out.coord)
}

/// The data units and type a node states (`_get_data_unit_and_type`).
fn data_unit_and_type(attrs: &Attrs) -> Result<Fields> {
    let mut out = items(attrs, DATA_ATTRS, &[])?;
    if let Some(units) = out.get("data_units") {
        let text = str_of(&header::value(units).expect("an attribute"))?;
        if ["UNKNOWN", "UNITLESS"].contains(&text.to_uppercase().as_str()) {
            out.remove("data_units");
        }
    }
    if let Some(units) = out.get("data_units") {
        let text = str_of(&header::value(units).expect("an attribute"))?;
        if !text.is_ascii() {
            return declined("units spelled otherwise");
        }
        let powered = power(&text);
        out.set("data_units", Field::Units(text, Some(powered)));
    }
    if let Some(kind) = out.get("data_type") {
        let Some(Value::Text(_) | Value::Bytes(_)) = header::value(kind) else {
            return declined("a data type that is not text");
        };
        let text = text_of(&header::value(kind).expect("an attribute"))?;
        let clean = text.to_lowercase().replace(' ', "_");
        let valid = DATA_TYPES.contains(&clean.as_str());
        out.set(
            "data_type",
            Field::Text(if valid { clean } else { "".into() }),
        );
    }
    Ok(out)
}

/// `_POWER.sub(r"\1**\2", units)`: a word of letters then digits as a power.
fn power(text: &str) -> String {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut out = String::new();
    let mut rest = text;
    while !rest.is_empty() {
        let at = rest.find(word).unwrap_or(rest.len());
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let end = rest.find(|c: char| !word(c)).unwrap_or(rest.len());
        let w = &rest[..end];
        let letters = w
            .find(|c: char| !c.is_ascii_alphabetic())
            .unwrap_or(w.len());
        let digits = &w[letters..];
        if letters > 0 && !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()) {
            out.push_str(&w[..letters]);
            out.push_str("**");
            out.push_str(digits);
        } else {
            out.push_str(w);
        }
        rest = &rest[end..];
    }
    out
}

fn manager(coords: Vec<(&str, Made)>, dims: Vec<String>, limit: usize) -> Result<CoordManager> {
    let inputs: Vec<Input> = coords
        .into_iter()
        .map(|(name, made)| Input {
            name: name.into(),
            form: Form::Simple,
            coord: Some(match made {
                Made::Numeric(c) => Coord::Numeric(c),
                Made::Text(t) => Coord::Text(t),
            }),
        })
        .collect();
    get_coord_manager(&inputs, Some(dims), None, &[], limit)
        .map_err(|e| Decline::new(e.to_string()))
}

fn shape_of(coords: &CoordManager) -> Result<Vec<u64>> {
    Ok(coords
        .shape()
        .map_err(|e| Decline::new(e.to_string()))?
        .iter()
        .map(|x| *x as u64)
        .collect())
}

/// Each node's patch, as `_yield_prodml_attrs_coords` and `get_metadata`
/// give them.
fn found(file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
    let acq = file
        .obj("/Acquisition")?
        .ok_or_else(|| Decline::new("no Acquisition"))?;
    let (shared, then) = base_attrs(file, &acq)?;
    let distance = distance(&acq, ctx)?;
    let mut out = vec![];
    for node in data_nodes(file)? {
        let mut fields = Fields::default();
        let data = node_dataset(file, &node)?;
        let (_, dtype) = dtype_of(&data)?;
        let (time, distance, class, make) = if node.raw {
            let time = time(file, &node.node, ctx)?;
            fields.extend(data_unit_and_type(&node.node.attrs)?);
            (time, distance.clone(), "ProdMLRawPatchAttrs", Make::Call)
        } else {
            let parent = &node.parent;
            let time = time(file, parent, ctx)?;
            let grand = file
                .obj(parent.path.rsplit_once('/').map_or("/", |(a, _)| a))?
                .ok_or_else(|| Decline::new("no parent"))?;
            let holder = [&node.node, parent, &grand]
                .into_iter()
                .find(|o| o.attrs.contains_key("FbeDataUnit"))
                .unwrap_or(&node.node);
            fields.extend(data_unit_and_type(&holder.attrs)?);
            fields.extend(items(&node.node.attrs, FBE_NODE_ATTRS, &[])?);
            fields.extend(items(&parent.attrs, FBE_PARENT_ATTRS, &[])?);
            let owner = if parent.attrs.contains_key("NumberOfLoci") {
                parent
            } else {
                &grand
            };
            let first = match owner.attrs.get("StartLocusIndex") {
                None => 0,
                Some(v) => int_of(v)?,
            };
            let count = int_of(need(&owner.attrs, "NumberOfLoci")?)?;
            let sliced = slice(&distance, first, first + count)?;
            (time, sliced, "ProdMLFbePatchAttrs", Make::FromDict)
        };
        let dims = node_dims(file, &node)?;
        let coords = manager(
            vec![("time", time), ("distance", distance)],
            dims,
            ctx.limit,
        )?;
        let info = data.info().expect("a dataset");
        if shape_of(&coords)? != info.shape {
            return declined("data and coordinate shapes disagree");
        }
        out.push(Patch {
            coords,
            dtype,
            attrs: Payload {
                class: (UTILS, class),
                make,
                fields,
                known: false,
            },
            source: Named::Dataset(node.name.clone(), layout_of(&data)),
        });
    }
    Ok(Found {
        shared,
        then,
        patches: out,
    })
}

/// `coord[a:b]` with Python's slice bounds.
fn slice(coord: &Made, a: i128, b: i128) -> Result<Made> {
    let Made::Numeric(c) = coord else {
        return declined("a distance of text");
    };
    let (a, b) = (i64::try_from(a), i64::try_from(b));
    let (Ok(a), Ok(b)) = (a, b) else {
        return declined("a slice out of range");
    };
    let out =
        index::sliced(c, Slice::new(Some(a), Some(b))).map_err(|e| Decline::new(e.to_string()))?;
    Ok(Made::Numeric(out))
}

/// The dataset a key names (`_get_data_node`): the node of that name, or
/// the only node for an empty key.
fn keyed(file: &File, key: &str) -> Result<Arc<Obj>> {
    let nodes = data_nodes(file)?;
    let found: Vec<&Node> = if key.is_empty() {
        nodes.iter().collect()
    } else {
        nodes.iter().filter(|n| n.name == key).collect()
    };
    match &found[..] {
        [one] => node_dataset(file, one),
        _ => declined("a key that names no one node"),
    }
}

/// A window of a dataset as stored, the dataset's dtype the one asked for.
fn stored_window(
    file: &File,
    data: &Obj,
    windows: &[(u64, u64)],
    dtype: &CoordDType,
    out: &mut [u8],
) -> Result<()> {
    let (ds, info) = data.dataset().ok_or_else(|| Decline::new("a group"))?;
    let (stored, _) = dtype_of(data)?;
    if stored != *dtype {
        return declined("data of another dtype");
    }
    read::stored_window(file, ds, info, windows, out)
}

/// The PRODML kernel.
pub struct Prodml;

pub static PRODML: Prodml = Prodml;

impl Kernel for Prodml {
    fn name(&self) -> &'static str {
        "prodml"
    }

    fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
        &[("PRODML", "2.0"), ("PRODML", "2.1")]
    }

    fn mirrors(&self) -> &'static [Mirror] {
        MIRRORS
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
        stored_window(file, keyed(file, key)?.as_ref(), windows, dtype, out)
    }
}

/// The flat layout's attrs (`_get_flat_metadata`).
fn flat(file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
    let data = file
        .obj(&format!("/{FLAT_DATASET}"))?
        .ok_or_else(|| Decline::new("no DAS dataset"))?;
    let info = data.info().ok_or_else(|| Decline::new("DAS is a group"))?;
    if info.shape.len() != 2 {
        return declined("a DAS dataset that is not two-dimensional");
    }
    let attrs = &data.attrs;
    let start = part_time(attrs, "PartStartTime")?;
    let rate = float_of(&header::unpack(need(attrs, "OutputDataRate")?))?;
    let step = stored::step_from_rate(rate).ok_or_else(|| Decline::new("a rate Python refuses"))?;
    let seconds = (ctx.units)("s")?;
    let time = request::get_coord(&Request {
        start: Some(Some(Num::Time(start, TimeTy::ns(false)))),
        step: Some(Some(step)),
        shape: Some(Some(vec![info.shape[0] as usize])),
        units: Some(seconds),
        limit: ctx.limit,
        ..Request::default()
    })
    .map_err(|e| Decline::new(e.to_string()))?;
    let spacing = float_of(need(attrs, "SpatialResolution")?)?
        * float_of(need(attrs, "FibreLengthMultiplier")?)?;
    let metres = (ctx.units)("m")?;
    let distance = request::get_coord(&Request {
        start: Some(Some(Num::PyFloat(float_of(need(attrs, "StartDistance")?)?))),
        step: Some(Some(Step::Num(Num::PyFloat(spacing)))),
        shape: Some(Some(vec![info.shape[1] as usize])),
        units: Some(metres),
        limit: ctx.limit,
        ..Request::default()
    })
    .map_err(|e| Decline::new(e.to_string()))?;
    let coords = manager(
        vec![("time", time), ("distance", distance)],
        vec!["time".into(), "distance".into()],
        ctx.limit,
    )?;
    let mut fields = Fields::default();
    fields.set(
        "gauge_length",
        Field::Float(float_of(need(attrs, "GaugeLength")?)?),
    );
    fields.set(
        "amp_scaling",
        Field::Float(float_of(need(attrs, "AmpScaling")?)?),
    );
    fields.extend(data_unit_and_type(attrs)?);
    let (_, dtype) = dtype_of(&data)?;
    Ok(Found {
        patches: vec![Patch {
            coords,
            dtype,
            attrs: Payload {
                class: (UTILS, "ProdMLFlatPatchAttrs"),
                make: Make::Validate,
                fields,
                known: false,
            },
            source: Named::Dataset(data.path.clone(), layout_of(&data)),
        }],
        ..Found::default()
    })
}

/// The PRODML_FLAT kernel.
pub struct ProdmlFlat;

pub static PRODML_FLAT: ProdmlFlat = ProdmlFlat;

impl Kernel for ProdmlFlat {
    fn name(&self) -> &'static str {
        "prodml_flat"
    }

    fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
        &[("PRODML_FLAT", "1")]
    }

    fn mirrors(&self) -> &'static [Mirror] {
        FLAT_MIRRORS
    }

    fn found(&self, file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
        flat(file, ctx)
    }

    fn read(
        &self,
        file: &File,
        key: &str,
        windows: &[(u64, u64)],
        dtype: &CoordDType,
        out: &mut [u8],
    ) -> Result<()> {
        let path = if key.is_empty() {
            format!("/{FLAT_DATASET}")
        } else {
            key.to_string()
        };
        let data = file
            .obj(&path)?
            .ok_or_else(|| Decline::new("no dataset at the key"))?;
        stored_window(file, &data, windows, dtype, out)
    }
}

/// The dascore definitions the PRODML kernel stands for.
pub const MIRRORS: &[Mirror] = &[
    Mirror::attr(
        "get_metadata",
        "dascore.io.prodml.core.ProdMLV2_0.get_metadata",
    ),
    Mirror::attr("read_array", "dascore.io.prodml.core.ProdMLV2_0.read_array"),
    Mirror::attr("_prepare_read", "dascore.io.core.FiberIO._prepare_read"),
    Mirror::attr(
        "_prepare_array_reader",
        "dascore.io.core.FiberIO._prepare_array_reader",
    ),
    Mirror::attr("scan", "dascore.io.core.FiberIO.scan"),
    Mirror::attr("read", "dascore.io.core.FiberIO.read"),
    Mirror::function("dascore.io.prodml.utils._get_root_attrs"),
    Mirror::function("dascore.io.prodml.utils._get_custom_attrs"),
    Mirror::function("dascore.io.prodml.utils._get_distance_coord"),
    Mirror::function("dascore.io.prodml.utils._part_time"),
    Mirror::function("dascore.io.prodml.utils._time_unit"),
    Mirror::function("dascore.io.prodml.utils._get_time_coord"),
    Mirror::function("dascore.io.prodml.utils._yield_data_nodes"),
    Mirror::function("dascore.io.prodml.utils._get_data_unit_and_type"),
    Mirror::function("dascore.io.prodml.utils._get_node_dims"),
    Mirror::function("dascore.io.prodml.utils._get_data_node"),
    Mirror::function("dascore.io.prodml.utils._node_dataset"),
    Mirror::function("dascore.io.prodml.utils._get_raw_node_attr_coords"),
    Mirror::function("dascore.io.prodml.utils._get_processed_node_attr_coords"),
    Mirror::function("dascore.io.prodml.utils._get_raw_data"),
    Mirror::function("dascore.io.prodml.utils._get_fbe_data"),
    Mirror::function("dascore.io.prodml.utils._yield_prodml_attrs_coords"),
    Mirror::function("dascore.io.prodml.utils._get_dims_from_attrs"),
    Mirror::function("dascore.io.core._dataset_source"),
    Mirror::function("dascore.io.utils.stored_coord"),
    Mirror::function("dascore.io.utils.step_from_rate"),
    Mirror::function("dascore.io.utils.should_snap"),
    Mirror::function("dascore.io.utils.resolve_keyed_source"),
    Mirror::function("dascore.io.utils.slice_dataset"),
    Mirror::function("dascore.io.utils.windows_to_slices"),
    Mirror::function("dascore.utils.misc.maybe_get_items"),
    Mirror::function("dascore.utils.time.to_exact_fraction"),
    Mirror::function("dascore.utils.time._pandas_timestamp"),
    Mirror::function("dascore.utils.time._float_to_timedelta64"),
];

/// The dascore definitions the PRODML_FLAT kernel stands for.
pub const FLAT_MIRRORS: &[Mirror] = &[
    Mirror::attr(
        "get_metadata",
        "dascore.io.prodml.core.ProdMLFlatV1.get_metadata",
    ),
    Mirror::attr("read_array", "dascore.io.core.H5ArrayMixin.read_array"),
    Mirror::attr(
        "_dataset_meta",
        "dascore.io.core.H5ArrayMixin._dataset_meta",
    ),
    Mirror::attr("_prepare_read", "dascore.io.core.FiberIO._prepare_read"),
    Mirror::attr(
        "_prepare_array_reader",
        "dascore.io.core.FiberIO._prepare_array_reader",
    ),
    Mirror::attr("scan", "dascore.io.core.FiberIO.scan"),
    Mirror::attr("read", "dascore.io.core.FiberIO.read"),
    Mirror::function("dascore.io.prodml.utils._get_flat_metadata"),
    Mirror::function("dascore.io.prodml.utils._part_time"),
    Mirror::function("dascore.io.prodml.utils._get_data_unit_and_type"),
    Mirror::function("dascore.io.core._dataset_source"),
    Mirror::function("dascore.io.utils.step_from_rate"),
    Mirror::function("dascore.io.utils.slice_dataset"),
    Mirror::function("dascore.io.utils.windows_to_slices"),
    Mirror::function("dascore.utils.misc.maybe_get_items"),
    Mirror::function("dascore.utils.time.to_exact_fraction"),
    Mirror::function("dascore.utils.time._pandas_timestamp"),
    Mirror::function("dascore.utils.time._float_to_timedelta64"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn powers() {
        // _POWER.sub(r"\1**\2", text) as Python's re gives it
        for (text, out) in [
            ("rad2/Hz", "rad**2/Hz"),
            ("m2s2", "m2s2"),
            ("Hz2 m3", "Hz**2 m**3"),
            ("a_b2", "a_b2"),
            ("12", "12"),
            ("(nm/m)/s", "(nm/m)/s"),
        ] {
            assert_eq!(power(text), out, "{text}");
        }
    }

    #[test]
    fn dims() {
        let mut attrs = Attrs::new();
        assert_eq!(dims_of(&attrs).unwrap(), ["time", "distance"]);
        attrs.insert("Dimensions".into(), Value::Text("Locus, Time".into()));
        assert_eq!(dims_of(&attrs).unwrap(), ["distance", "time"]);
    }
}
