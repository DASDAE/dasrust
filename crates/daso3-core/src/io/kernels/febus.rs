//! The native Febus kernels: the A1 interrogators' zones (febus 1 and 2),
//! each a (block, row, distance) cube whose padded rows the time axis
//! leaves out (`dascore.io.febus.a1utils`); the G1 BSL and MTX files
//! (`g1utils`); and the T1 DTS files (`t1utils`).
//!
//! What dascore's readers would raise on (their asserts, other shapes, a
//! key they cannot resolve) is declined, so dascore's reader gives its own
//! error.

use std::sync::Arc;

use super::found::{Constant, Ctx, Field, Fields, Found, Make, Named, Patch, Payload};
use super::header::{self, float_of, items, need, text_of};
use super::{Kernel, read_numbers};
use crate::coords::build::Step;
use crate::coords::numeric::CoordDType;
use crate::coords::request::{self, Data, Held, Made, Request};
use crate::coords::stored::{self, Ask, Decode};
use crate::io::h5::{Attrs, Decline, Elem, File, Obj, Result, Value, read};
use crate::io::readers::Mirror;
use crate::manager::build::{Form, Input, get_coord_manager};
use crate::manager::{Coord, CoordManager};
use crate::values::reduce::{mean, tukey_fence};
use crate::values::{Column, FloatTy, Frac, Num, Store, TimeTy};

fn declined<T>(why: impl Into<String>) -> Result<T> {
    Err(Decline::new(why))
}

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

fn made(out: crate::coords::error::Result<Made>) -> Result<Made> {
    out.map_err(|e| Decline::new(e.to_string()))
}

fn dtype_of(obj: &Obj) -> Result<CoordDType> {
    let Some(Elem::Num(num, big)) = obj.info().map(|i| i.elem) else {
        return declined("data of a type not read natively");
    };
    Ok(CoordDType {
        dtype: num.dtype(),
        big_endian: big,
    })
}

/// The values of a numeric attribute array (or scalar), in C order;
/// declined for float32, whose arithmetic numpy keeps in float32.
fn numbers(attrs: &Attrs, name: &str) -> Result<Vec<Num>> {
    let values = match need(attrs, name)? {
        Value::Numbers { values, .. } => values.clone(),
        Value::Number(x) => vec![*x],
        _ => return declined(format!("attribute {name} holds no numbers")),
    };
    if values
        .iter()
        .any(|x| matches!(x, Num::Float(_, FloatTy::F32)))
    {
        return declined(format!("attribute {name} holds float32"));
    }
    Ok(values)
}

fn at(values: &[Num], i: usize) -> Result<Num> {
    values
        .get(i)
        .copied()
        .ok_or_else(|| Decline::new("an index past an attribute's values"))
}

fn manager(
    inputs: Vec<(&str, Option<&str>, Made)>,
    dims: &[&str],
    limit: usize,
) -> Result<CoordManager> {
    let inputs: Vec<Input> = inputs
        .into_iter()
        .map(|(name, on, made)| {
            let coord = match made {
                Made::Numeric(c) => Coord::Numeric(c),
                Made::Text(t) => Coord::Text(t),
            };
            let form = match on {
                None => Form::Simple,
                Some(dim) => Form::Nested {
                    dims: vec![dim.into()],
                    shape: coord.shape().to_vec(),
                },
            };
            Input {
                name: name.into(),
                form,
                coord: Some(coord),
            }
        })
        .collect();
    let dims = dims.iter().map(|d| d.to_string()).collect();
    get_coord_manager(&inputs, Some(dims), None, &[], limit)
        .map_err(|e| Decline::new(e.to_string()))
}

// --- A1: the zones of febus 1 and 2

/// One zone (`_FebusSlice`).
struct Zone {
    group: String,
    source_name: String,
    zone_name: String,
    source: Arc<Obj>,
    zone: Arc<Obj>,
    data: Arc<Obj>,
}

impl Zone {
    /// `_get_source_patch_key`.
    fn key(&self) -> String {
        format!("{}:{}:{}", self.group, self.source_name, self.zone_name)
    }
}

/// Every zone of a file, in h5py's order (`_flatten_febus_info`).
fn zones(file: &File) -> Result<Vec<Zone>> {
    let root = file.root()?;
    let mut out = vec![];
    for (group_name, _) in members(&root)? {
        let group = child(file, &root, &group_name)?;
        for (source_name, _) in members(&group)? {
            let source = child(file, &group, &source_name)?;
            for (zone_name, _) in members(&source)? {
                if zone_name == "time" {
                    continue;
                }
                let zone = child(file, &source, &zone_name)?;
                let names = members(&zone)?;
                let [(data_name, _)] = &names[..] else {
                    return declined("a zone holding other than one dataset");
                };
                let data = child(file, &zone, data_name)?;
                out.push(Zone {
                    group: group_name.clone(),
                    source_name: source_name.clone(),
                    zone_name,
                    source: source.clone(),
                    zone,
                    data,
                });
            }
        }
    }
    Ok(out)
}

/// A zone's stored cube shape: (block, row, distance).
fn cube(zone: &Zone) -> Result<[u64; 3]> {
    let info = zone
        .data
        .info()
        .ok_or_else(|| Decline::new("data is a group"))?;
    match info.shape[..] {
        [a, b, c] => Ok([a, b, c]),
        _ => declined("a zone dataset that is not three-dimensional"),
    }
}

/// `_step_from_ms`: the exact step of a simple spacing in milliseconds, else
/// the nearest nanosecond.
fn step_from_ms(ms: f64) -> Result<Step> {
    let exact = stored::exact_fraction(ms).ok_or_else(|| Decline::new("a spacing past range"))?;
    match exact {
        Some(f) if f.num > 0 => Ok(Step::Frac(
            f.checked_div(Frac::int(1000))
                .ok_or_else(|| Decline::new("a spacing past range"))?,
        )),
        _ => seconds(ms / 1000.0),
    }
}

/// `dc.to_timedelta64(seconds)` as a step.
fn seconds(x: f64) -> Result<Step> {
    if !x.is_finite() {
        return Ok(Step::Num(Num::Time(crate::values::NAT, TimeTy::ns(true))));
    }
    let ns = (x * 1e9).round_ties_even();
    if ns.abs() >= 2f64.powi(63) {
        return declined("a step past range");
    }
    Ok(Step::Num(Num::Time(ns as i64, TimeTy::ns(true))))
}

/// The seconds between blocks (`_get_block_time`).
fn block_time(file: &File, zone: &Zone) -> Result<f64> {
    let rate = match zone.zone.attrs.get("BlockRate") {
        None => 0.0,
        Some(_) => match numbers(&zone.zone.attrs, "BlockRate")?[..] {
            [x] => x.as_f64() / 1000.0,
            _ => return declined("a block rate of several values"),
        },
    };
    if rate > 0.0 {
        return Ok(1.0 / rate);
    }
    let time = child(file, &zone.source, "time")?;
    let info = time.info().ok_or_else(|| Decline::new("time is a group"))?;
    let (largest, count) = (
        info.shape.iter().copied().max().unwrap_or(0),
        info.shape.iter().product::<u64>(),
    );
    if largest != count {
        return declined("a time vector that is not flat");
    }
    let values = read_numbers(&time)?;
    let times: Vec<f64> = (0..values.len()).map(|i| values.get(i).as_f64()).collect();
    if values.dtype() != crate::values::DType::Float(FloatTy::F64) {
        return declined("times that are not float64");
    }
    let spans: Vec<f64> = times.windows(2).map(|w| w[1] - w[0]).collect();
    let (lo, hi) = tukey_fence(&spans).ok_or_else(|| Decline::new("no spans to fence"))?;
    let kept: Vec<f64> = spans.into_iter().filter(|x| *x >= lo && *x <= hi).collect();
    Ok(mean(&kept))
}

/// Where a zone's data lie in time (`_get_zone_time`).
struct Rows {
    /// The seconds between samples.
    dt: f64,
    step: Step,
    first: u64,
    last: u64,
}

impl Rows {
    /// The kept rows of each block.
    fn count(&self) -> u64 {
        self.last - self.first + 1
    }
}

fn whole(x: Num) -> Result<i128> {
    match x {
        Num::Int(v, _) => Ok(v),
        _ => declined("an extent that is not whole"),
    }
}

fn zone_rows(file: &File, zone: &Zone) -> Result<Rows> {
    let attrs = &zone.zone.attrs;
    let block_time = block_time(file, zone)?;
    let extents = numbers(attrs, "Extent")?;
    let spacing = numbers(attrs, "Spacing")?;
    let named = ["Overlap", "BlockOverlap"]
        .into_iter()
        .find(|n| attrs.contains_key(*n));
    let overlap = match named {
        None => 100.0,
        Some(name) => at(&numbers(attrs, name)?, 0)?.as_f64(),
    };
    let shape = cube(zone)?;
    let (block_pad, dt, step) = if attrs.contains_key("Version") {
        let pad = 1 + whole(at(&extents, 3)?)? - whole(at(&extents, 2)?)?;
        let ms = at(&spacing, 1)?.as_f64();
        (pad, ms / 1000.0, step_from_ms(ms)?)
    } else {
        let rate = float_of(&header::unpack(need(attrs, "SamplingRate")?))?;
        let (dt, step) = if rate < 1e8 {
            let step = stored::step_from_rate(rate)
                .ok_or_else(|| Decline::new("a rate Python refuses"))?;
            (1.0 / rate, step)
        } else {
            let ms = at(&spacing, 1)?.as_f64();
            (ms / 1000.0, step_from_ms(ms)?)
        };
        (shape[1] as i128, dt, step)
    };
    if block_pad <= 1 {
        return declined("blocks of one row");
    }
    let removed = at(&extents, 2)?.as_f64() != 0.0;
    let unpadded = if removed {
        (block_time / dt).round_ties_even()
    } else {
        (block_pad as f64 / (1.0 + overlap / 100.0)).round_ties_even()
    };
    if !unpadded.is_finite() {
        return declined("a block length past range");
    }
    let unpadded = unpadded as i128;
    if !attrs.contains_key("GaugeLength") {
        return declined("a zone without a gauge length");
    }
    let to_remove = block_pad - unpadded;
    if to_remove < 0 {
        return declined("more rows unpadded than padded");
    }
    let (quotient, rest) = (to_remove.div_euclid(2), to_remove.rem_euclid(2));
    let first = quotient.max(0);
    let last = block_pad - 1 - (rest + quotient);
    if last < first {
        return declined("no rows kept");
    }
    Ok(Rows {
        dt,
        step,
        first: first as u64,
        last: last as u64,
    })
}

/// A zone's time coordinate (`_get_time_coord`).
fn zone_time(file: &File, zone: &Zone, rows: &Rows, ctx: &Ctx<'_>) -> Result<Made> {
    let time = child(file, &zone.source, "time")?;
    let values = read_numbers(&time)?;
    if values.is_empty() {
        return declined("an empty time vector");
    }
    if values.dtype() != crate::values::DType::Float(FloatTy::F64) {
        return declined("times that are not float64");
    }
    let t0 = values.get(0).as_f64();
    let offset = at(&numbers(&zone.zone.attrs, "Origin")?, 1)?.as_f64() / 1000.0;
    if offset.is_nan() || offset > 0.0 {
        return declined("a positive time offset");
    }
    let start = t0 + offset + rows.first as f64 * rows.dt;
    let ns = (start * 1e9).round_ties_even();
    if !ns.is_finite() || ns.abs() >= 2f64.powi(63) {
        return declined("a start time past range");
    }
    let blocks = cube(zone)?[0];
    made(request::get_coord(&Request {
        start: Some(Some(Num::Time(ns as i64, TimeTy::ns(false)))),
        step: Some(Some(rows.step)),
        shape: Some(Some(vec![(rows.count() * blocks) as usize])),
        limit: ctx.limit,
        ..Request::default()
    }))
}

/// A zone's distance coordinate (`_get_distance_coord`).
fn zone_distance(zone: &Zone, ctx: &mut Ctx<'_>) -> Result<Made> {
    let attrs = &zone.zone.attrs;
    let step = at(&numbers(attrs, "Spacing")?, 0)?;
    let origin = at(&numbers(attrs, "Origin")?, 0)?;
    let first = at(&numbers(attrs, "Extent")?, 0)?;
    let float = |x: Num| matches!(x, Num::Float(..));
    if !float(step) || !float(origin) {
        return declined("a spacing or origin that is not a float");
    }
    let start = first.as_f64() * step.as_f64() + origin.as_f64();
    let units = (ctx.units)("m")?;
    made(request::get_coord(&Request {
        start: Some(Some(Num::Float(start, FloatTy::F64))),
        step: Some(Some(Step::Num(step))),
        shape: Some(Some(vec![cube(zone)?[2] as usize])),
        units: Some(units),
        limit: ctx.limit,
        ..Request::default()
    }))
}

const ZONE_ATTRS: &[(&str, &str)] = &[
    ("GaugeLength", "gauge_length"),
    ("PulseWidth", "pulse_length"),
    ("Version", "folog_a1_software_version"),
];

/// `drop_blank_attrs(attrs, names)`.
fn drop_blank(fields: &mut Fields, names: &[&str]) -> Result<()> {
    for name in names {
        let blank = match fields.get(name) {
            None | Some(Field::None) => true,
            Some(f) => match header::value(f) {
                Some(Value::Text(t)) => t.trim().is_empty(),
                Some(v @ Value::Bytes(_)) => text_of(&v)?.trim().is_empty(),
                _ => false,
            },
        };
        if blank {
            fields.remove(name);
        }
    }
    Ok(())
}

/// A zone's attrs (`_get_febus_attrs`).
fn zone_attrs(zone: &Zone) -> Result<Fields> {
    let names: Vec<&str> = ZONE_ATTRS.iter().map(|(n, _)| *n).collect();
    let mut out = items(&zone.zone.attrs, ZONE_ATTRS, &names)?;
    out.set("group", Field::Text(zone.group.clone()));
    out.extend(items(
        &zone.source.attrs,
        &[("Hostname", "interrogator.name")],
        &[],
    )?);
    drop_blank(&mut out, &["interrogator.name"])?;
    out.set("source", Field::Text(zone.source_name.clone()));
    out.set("zone", Field::Text(zone.zone_name.clone()));
    let version = match out.get("folog_a1_software_version") {
        None => String::new(),
        Some(f) => text_of(&header::value(f).expect("an attribute"))?,
    };
    let schema = version.split('.').next().unwrap_or("").to_string();
    out.set("schema_version", Field::Text(schema));
    out.set("dims", Field::Texts(vec!["time".into(), "distance".into()]));
    out.set("data_type", Field::Text("strainrate".into()));
    out.set("data_units", Field::Text("nanostrain/s".into()));
    Ok(out)
}

fn a1(file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
    let mut patches = vec![];
    for zone in zones(file)? {
        let fields = zone_attrs(&zone)?;
        let rows = zone_rows(file, &zone)?;
        let time = zone_time(file, &zone, &rows, ctx)?;
        let distance = zone_distance(&zone, ctx)?;
        let coords = manager(
            vec![("time", None, time), ("distance", None, distance)],
            &["time", "distance"],
            ctx.limit,
        )?;
        patches.push(Patch {
            coords,
            dtype: dtype_of(&zone.data)?.name(),
            attrs: Payload {
                class: ("dascore.io.febus.core", "FebusPatchAttrs"),
                make: Make::FromDict,
                fields,
                known: false,
            },
            source: Named::Key(zone.key()),
        });
    }
    Ok(Found {
        patches,
        ..Found::default()
    })
}

/// A window of a zone's (time, distance) array, read block by block
/// (`_read_febus_array`).
fn a1_read(
    file: &File,
    key: &str,
    windows: &[(u64, u64)],
    dtype: &CoordDType,
    out: &mut [u8],
) -> Result<()> {
    let all = zones(file)?;
    let found: Vec<&Zone> = all
        .iter()
        .filter(|z| key.is_empty() || z.key() == key)
        .collect();
    let [zone] = found[..] else {
        return declined("a key that names no one zone");
    };
    if dtype_of(&zone.data)? != *dtype {
        return declined("data of another dtype");
    }
    let rows = zone_rows(file, zone)?;
    let per = rows.count();
    let [blocks, _, width] = cube(zone)?;
    let [(a, b), (c, d)] = windows[..] else {
        return declined("a window of other than two axes");
    };
    if b > per * blocks || d > width || a > b || c > d {
        return declined("a window past the kept rows");
    }
    if a == b || c == d {
        return Ok(());
    }
    let (ds, info) = zone.data.dataset().expect("a dataset");
    let item = dtype.dtype.itemsize();
    let row_bytes = (d - c) as usize * item;
    for block in a / per..=(b - 1) / per {
        let (lo, hi) = (a.max(block * per), b.min((block + 1) * per));
        let at = (lo - a) as usize * row_bytes;
        let window = [
            (block, block + 1),
            (rows.first + lo - block * per, rows.first + hi - block * per),
            (c, d),
        ];
        let len = (hi - lo) as usize * row_bytes;
        read::stored_window(file, ds, info, &window, &mut out[at..at + len])?;
    }
    Ok(())
}

/// The Febus A1 kernel.
pub struct FebusA1;

pub static FEBUS: FebusA1 = FebusA1;

impl Kernel for FebusA1 {
    fn name(&self) -> &'static str {
        "febus"
    }

    fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
        &[("febus", "1"), ("febus", "2")]
    }

    fn mirrors(&self) -> &'static [Mirror] {
        A1_MIRRORS
    }

    fn found(&self, file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
        a1(file, ctx)
    }

    fn read(
        &self,
        file: &File,
        key: &str,
        windows: &[(u64, u64)],
        dtype: &CoordDType,
        out: &mut [u8],
    ) -> Result<()> {
        a1_read(file, key, windows, dtype, out)
    }
}

// --- G1: the BSL and MTX files

const G1_ATTR_MAP: &[(&str, &str)] = &[
    ("acq_res", "acq_res"),
    ("ampliPower", "ampli_power"),
    ("average", "average"),
    ("channel", "channel"),
    ("fiberBreak", "fiber_break"),
    ("fiberFrom", "fiber_from"),
    ("fiberLength", "fiber_length"),
    ("fiberTo", "fiber_to"),
    ("freq_fiber", "freq_fiber"),
    ("freq_offset", "freq_offset"),
    ("freq_offset_abs", "freq_offset_abs"),
    ("freq_ref", "freq_ref"),
    ("freq_step", "freq_step"),
    ("mode", "mode"),
    ("sampling_resolution", "sampling_resolution"),
    ("signal_size", "signal_size"),
    ("spatial_resolution", "spatial_resolution"),
    ("zoneCount", "zone_count"),
    ("zones", "zones"),
    ("febusDataKind", "febus_data_kind"),
];

/// `_get_g1_h5_mapped_attrs`: each value unpacked and `unbyte`d.
fn g1_mapped(attrs: &Attrs, map: &[(&str, &str)]) -> Result<Fields> {
    let mut out = Fields::default();
    for (old, new) in map {
        let Some(value) = attrs.get(*old) else {
            continue;
        };
        if matches!(value, Value::Unsupported) {
            return declined(format!("attribute {old} is not read natively"));
        }
        out.set(new, Field::Attr(header::unpack(value), false));
    }
    Ok(out)
}

/// Labels of a 1-D dataset.
fn labels(obj: &Obj) -> Result<Column> {
    let info = obj.info().ok_or_else(|| Decline::new("a group"))?;
    if info.shape.len() != 1 {
        return declined("labels that are not one-dimensional");
    }
    read_numbers(obj)
}

/// `stored_coord` of labels, its snap warning held.
fn snapped(
    labels: &Column,
    name: &str,
    decode: Decode,
    units: Option<&str>,
    ctx: &mut Ctx<'_>,
) -> Result<Made> {
    let units = match units {
        Some(u) => (ctx.units)(u)?,
        None => None,
    };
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
    let out = stored::stored_coord(labels, &ask)
        .ok_or_else(|| Decline::new(format!("{name} labels not read natively")))?;
    if let Some(kept) = out.kept {
        ctx.kept.push((name.into(), kept));
    }
    Ok(out.coord)
}

/// `get_coord(data=values, units=units, snap=False)`.
fn exactly(values: Column, units: Option<&str>, ctx: &mut Ctx<'_>) -> Result<Made> {
    let units = match units {
        Some(u) => (ctx.units)(u)?,
        None => None,
    };
    let n = values.len();
    made(request::get_coord(&Request {
        data: Some(Some(Data {
            held: Held::Labels(Arc::new(Store::from_column(&values, vec![n]))),
            units: None,
        })),
        units: Some(units),
        snap: Some(Some(false)),
        limit: ctx.limit,
        ..Request::default()
    }))
}

/// The time, distance, temperature and sample span coordinates the G1
/// files share (`_get_g1_h5_base_coords`).
fn g1_coords(
    file: &File,
    ctx: &mut Ctx<'_>,
) -> Result<Vec<(&'static str, Option<&'static str>, Made)>> {
    let get = |name: &str| -> Result<Arc<Obj>> {
        file.obj(&format!("/{name}"))?
            .ok_or_else(|| Decline::new(format!("no {name}")))
    };
    let (starts, ends) = (
        labels(get("start_times")?.as_ref())?,
        labels(get("end_times")?.as_ref())?,
    );
    if starts.len() != ends.len() {
        return declined("start and end times of other shapes");
    }
    if !matches!(starts.dtype(), crate::values::DType::Float(FloatTy::F64))
        || !matches!(ends.dtype(), crate::values::DType::Float(FloatTy::F64))
    {
        return declined("times that are not float64");
    }
    let time = snapped(&starts, "time", Decode::Seconds, None, ctx)?;
    let mut spans = Vec::with_capacity(starts.len());
    for i in 0..starts.len() {
        let x = ends.get(i).as_f64() - starts.get(i).as_f64();
        spans.push(if x.is_finite() {
            let ns = (x * 1e9).round_ties_even();
            if ns.abs() >= 2f64.powi(63) {
                return declined("a span past range");
            }
            ns as i64
        } else {
            crate::values::NAT
        });
    }
    let span = exactly(Column::times(spans, TimeTy::ns(true)), None, ctx)?;
    let distance = snapped(
        &labels(get("distances")?.as_ref())?,
        "distance",
        Decode::Same,
        Some("m"),
        ctx,
    )?;
    let temperature = exactly(labels(get("temperatures")?.as_ref())?, Some("°C"), ctx)?;
    Ok(vec![
        ("time", None, time),
        ("distance", None, distance),
        ("temperature", Some("time"), temperature),
        ("sample_span", Some("time"), span),
    ])
}

fn g1(file: &File, ctx: &mut Ctx<'_>, mtx: bool) -> Result<Found> {
    let root = file.root()?;
    let mut fields = g1_mapped(&root.attrs, G1_ATTR_MAP)?;
    let data_name = if mtx { "mtx" } else { "bsl_data" };
    let data = file
        .obj(&format!("/{data_name}"))?
        .ok_or_else(|| Decline::new("no data"))?;
    let (class, dims): (&str, &[&str]) = if mtx {
        let kind = fields
            .remove("febus_data_kind")
            .unwrap_or(Field::Text("brillouin_spectrum".into()));
        fields.set("data_category", Field::Text("DSS".into()));
        fields.set("data_type", kind);
        ("FebusMTXAttrs", &["time", "distance", "frequency"])
    } else {
        let strain = match fields.get("mode").and_then(header::value) {
            Some(Value::Number(x)) => x.as_f64() == 1.0,
            Some(Value::Text(_) | Value::Bytes(_)) | None => false,
            Some(_) => return declined("a mode of several values"),
        };
        fields.set("data_category", Field::Text("DSS".into()));
        fields.set(
            "data_type",
            Field::Text(if strain { "strain" } else { "" }.into()),
        );
        let units = if strain {
            Field::Text("microstrain".into())
        } else {
            Field::None
        };
        fields.set("data_units", units);
        ("FebusBOTDRStrainAttrs", &["time", "distance"])
    };
    let mut coords = vec![];
    if mtx {
        let info = data.info().ok_or_else(|| Decline::new("mtx is a group"))?;
        if info.shape.len() != 3 {
            return declined("an mtx that is not three-dimensional");
        }
        let get = |name: &str| -> Result<f64> {
            let v = need(&root.attrs, name)?;
            match header::unpack(v) {
                Value::Number(x) => Ok(x.as_f64()),
                other => float_of(&other),
            }
        };
        let (start, step) = (get("freq_offset_abs")?, get("freq_step")?);
        let units = (ctx.units)("MHz")?;
        let frequency = made(request::get_coord(&Request {
            start: Some(Some(Num::PyFloat(start))),
            step: Some(Some(Step::Num(Num::PyFloat(step)))),
            shape: Some(Some(vec![info.shape[2] as usize])),
            units: Some(units),
            limit: ctx.limit,
            ..Request::default()
        }))?;
        coords = g1_coords(file, ctx)?;
        coords.push(("frequency", None, frequency));
    } else {
        coords.extend(g1_coords(file, ctx)?);
    }
    let coords = manager(coords, dims, ctx.limit)?;
    Ok(Found {
        patches: vec![Patch {
            coords,
            dtype: dtype_of(&data)?.name(),
            attrs: Payload {
                class: ("dascore.io.febus.core", class),
                make: Make::Call,
                fields,
                known: false,
            },
            source: Named::Nothing,
        }],
        ..Found::default()
    })
}

/// A window of one named dataset as stored (`slice_dataset`).
fn dataset_read(
    file: &File,
    path: &str,
    windows: &[(u64, u64)],
    dtype: &CoordDType,
    out: &mut [u8],
) -> Result<()> {
    let data = file.obj(path)?.ok_or_else(|| Decline::new("no data"))?;
    if dtype_of(&data)? != *dtype {
        return declined("data of another dtype");
    }
    let (ds, info) = data.dataset().ok_or_else(|| Decline::new("a group"))?;
    read::stored_window(file, ds, info, windows, out)
}

/// The Febus G1 BSL kernel.
pub struct FebusBsl;

pub static FEBUS_BSL: FebusBsl = FebusBsl;

impl Kernel for FebusBsl {
    fn name(&self) -> &'static str {
        "febus_bsl_h5"
    }

    fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
        &[("febus_bsl_h5", "1")]
    }

    fn mirrors(&self) -> &'static [Mirror] {
        BSL_MIRRORS
    }

    fn found(&self, file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
        g1(file, ctx, false)
    }

    fn read(
        &self,
        file: &File,
        _key: &str,
        windows: &[(u64, u64)],
        dtype: &CoordDType,
        out: &mut [u8],
    ) -> Result<()> {
        dataset_read(file, "/bsl_data", windows, dtype, out)
    }
}

/// The Febus G1 MTX kernel.
pub struct FebusMtx;

pub static FEBUS_MTX: FebusMtx = FebusMtx;

impl Kernel for FebusMtx {
    fn name(&self) -> &'static str {
        "febus_mtx_h5"
    }

    fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
        &[("febus_mtx_h5", "1")]
    }

    fn mirrors(&self) -> &'static [Mirror] {
        MTX_MIRRORS
    }

    fn found(&self, file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
        g1(file, ctx, true)
    }

    fn read(
        &self,
        file: &File,
        _key: &str,
        windows: &[(u64, u64)],
        dtype: &CoordDType,
        out: &mut [u8],
    ) -> Result<()> {
        dataset_read(file, "/mtx", windows, dtype, out)
    }
}

// --- T1: the DTS files

const T1_ATTRS: &[(&str, &str)] = &[
    ("data_type", "temperature"),
    ("data_units", "°C"),
    ("data_category", "DTS"),
    ("interrogator.manufacturer", "FEBUS"),
    ("interrogator.model", "T1"),
];

const T1_ROOT_ATTRS: &[(&str, &str)] = &[
    ("device_name", "interrogator.name"),
    ("device", "interrogator.instrument_type"),
];

/// A dataset's values with its length-one axes dropped
/// (`np.atleast_1d(x[()].squeeze())`), or as stored where `squeeze` is off.
fn values_of(file: &File, path: &str, squeeze: bool) -> Result<Column> {
    let obj = file.obj(path)?.ok_or_else(|| Decline::new("no dataset"))?;
    let info = obj.info().ok_or_else(|| Decline::new("a group"))?;
    let kept = info.shape.iter().filter(|n| **n != 1).count();
    let one_d = if squeeze {
        kept <= 1
    } else {
        info.shape.len() == 1
    };
    if !one_d {
        return declined("labels that are not one-dimensional");
    }
    read_numbers(&obj)
}

fn t1(file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
    let time = snapped(
        &values_of(file, "/Data/Time", true)?,
        "time",
        Decode::Nanos,
        Some("s"),
        ctx,
    )?;
    let distance = snapped(
        &values_of(file, "/Data/Distance", false)?,
        "distance",
        Decode::Same,
        Some("m"),
        ctx,
    )?;
    let coords = manager(
        vec![("time", None, time), ("distance", None, distance)],
        &["time", "distance"],
        ctx.limit,
    )?;
    let mut fields = Fields::default();
    for (name, value) in T1_ATTRS {
        fields.set(name, Field::Text(value.to_string()));
    }
    let root = file.root()?;
    let mut named = items(&root.attrs, T1_ROOT_ATTRS, &[])?;
    let blank: Vec<&str> = T1_ROOT_ATTRS.iter().map(|(_, n)| *n).collect();
    drop_blank(&mut named, &blank)?;
    fields.extend(named);
    let data = file
        .obj("/Data/Temperature")?
        .ok_or_else(|| Decline::new("no temperatures"))?;
    Ok(Found {
        patches: vec![Patch {
            coords,
            dtype: dtype_of(&data)?.name(),
            attrs: Payload {
                class: ("dascore.io.febus.core", "FebusT1V1"),
                make: Make::Dict,
                fields,
                known: false,
            },
            source: Named::Nothing,
        }],
        ..Found::default()
    })
}

/// The Febus T1 kernel.
pub struct FebusT1;

pub static FEBUS_T1: FebusT1 = FebusT1;

impl Kernel for FebusT1 {
    fn name(&self) -> &'static str {
        "febus_t1"
    }

    fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
        &[("FEBUS_T1", "1")]
    }

    fn mirrors(&self) -> &'static [Mirror] {
        T1_MIRRORS
    }

    fn found(&self, file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
        t1(file, ctx)
    }

    fn read(
        &self,
        file: &File,
        _key: &str,
        windows: &[(u64, u64)],
        dtype: &CoordDType,
        out: &mut [u8],
    ) -> Result<()> {
        dataset_read(file, "/Data/Temperature", windows, dtype, out)
    }
}

/// The dascore constants these kernels hold copies of.
pub const CONSTANTS: &[(&str, Constant)] = &[
    (
        "dascore.io.febus.g1utils._G1_H5_ATTR_MAP",
        Constant::Map(G1_ATTR_MAP),
    ),
    (
        "dascore.io.febus.t1utils._T1_ATTRS",
        Constant::Map(T1_ATTRS),
    ),
    (
        "dascore.io.febus.t1utils._T1_ROOT_ATTRS",
        Constant::Map(T1_ROOT_ATTRS),
    ),
];

const FIBER_IO: &[Mirror] = &[
    Mirror::attr("_prepare_read", "dascore.io.core.FiberIO._prepare_read"),
    Mirror::attr(
        "_prepare_array_reader",
        "dascore.io.core.FiberIO._prepare_array_reader",
    ),
    Mirror::attr("scan", "dascore.io.core.FiberIO.scan"),
    Mirror::attr("read", "dascore.io.core.FiberIO.read"),
];

/// The dascore definitions the A1 kernel stands for.
pub const A1_MIRRORS: &[Mirror] = &[
    FIBER_IO[0],
    FIBER_IO[1],
    FIBER_IO[2],
    FIBER_IO[3],
    Mirror::attr("get_metadata", "dascore.io.febus.core.Febus2.get_metadata"),
    Mirror::attr("read_array", "dascore.io.febus.core.Febus2.read_array"),
    Mirror::function("dascore.io.febus.a1utils._get_zone_time"),
    Mirror::function("dascore.io.febus.a1utils._step_from_ms"),
    Mirror::function("dascore.io.febus.a1utils._get_block_time"),
    Mirror::function("dascore.io.febus.a1utils._flatten_febus_info"),
    Mirror::function("dascore.io.febus.a1utils._get_febus_attrs"),
    Mirror::function("dascore.io.febus.a1utils._get_time_coord"),
    Mirror::function("dascore.io.febus.a1utils._get_distance_coord"),
    Mirror::function("dascore.io.febus.a1utils._get_febus_coord_manager"),
    Mirror::function("dascore.io.febus.a1utils._yield_attrs_coords"),
    Mirror::function("dascore.io.febus.a1utils._get_source_patch_key"),
    Mirror::function("dascore.io.febus.a1utils._read_febus_array"),
    Mirror::function("dascore.io.utils.drop_blank_attrs"),
    Mirror::function("dascore.io.utils.step_from_rate"),
    Mirror::function("dascore.io.utils.windows_to_slices"),
    Mirror::function("dascore.io.utils.resolve_keyed_source"),
    Mirror::function("dascore.utils.misc.maybe_get_items"),
    Mirror::function("dascore.utils.misc._maybe_unpack"),
    Mirror::function("dascore.utils.misc.tukey_fence"),
    Mirror::function("dascore.utils.time.to_exact_fraction"),
    Mirror::function("dascore.utils.time._seconds_to_ns"),
    Mirror::function("dascore.utils.time._float_to_timedelta64"),
];

/// The dascore definitions the G1 kernels share.
const G1_SHARED: &[Mirror] = &[
    Mirror::function("dascore.io.febus.g1utils._get_g1_h5_mapped_attrs"),
    Mirror::function("dascore.io.febus.g1utils._get_g1_h5_base_coords"),
    Mirror::function("dascore.io.utils.stored_coord"),
    Mirror::function("dascore.io.utils.slice_dataset"),
    Mirror::function("dascore.io.utils.windows_to_slices"),
    Mirror::function("dascore.utils.misc.maybe_get_items"),
    Mirror::function("dascore.utils.misc._maybe_unpack"),
    Mirror::function("dascore.utils.time._array_to_datetime64"),
    Mirror::function("dascore.utils.time._array_to_timedelta64"),
    Mirror::function("dascore.utils.time._float_array_to_ns"),
];

/// The dascore definitions the BSL kernel stands for.
pub const BSL_MIRRORS: &[Mirror] = &[
    FIBER_IO[0],
    FIBER_IO[1],
    FIBER_IO[2],
    FIBER_IO[3],
    G1_SHARED[0],
    G1_SHARED[1],
    G1_SHARED[2],
    G1_SHARED[3],
    G1_SHARED[4],
    G1_SHARED[5],
    G1_SHARED[6],
    G1_SHARED[7],
    G1_SHARED[8],
    G1_SHARED[9],
    Mirror::attr(
        "get_metadata",
        "dascore.io.febus.core.FebusBSLH5V1.get_metadata",
    ),
    Mirror::attr(
        "read_array",
        "dascore.io.febus.core.FebusBSLH5V1.read_array",
    ),
    Mirror::function("dascore.io.febus.g1utils._get_bsl_coords"),
    Mirror::function("dascore.io.febus.g1utils._get_bsl_attrs"),
];

/// The dascore definitions the MTX kernel stands for.
pub const MTX_MIRRORS: &[Mirror] = &[
    FIBER_IO[0],
    FIBER_IO[1],
    FIBER_IO[2],
    FIBER_IO[3],
    G1_SHARED[0],
    G1_SHARED[1],
    G1_SHARED[2],
    G1_SHARED[3],
    G1_SHARED[4],
    G1_SHARED[5],
    G1_SHARED[6],
    G1_SHARED[7],
    G1_SHARED[8],
    G1_SHARED[9],
    Mirror::attr(
        "get_metadata",
        "dascore.io.febus.core.FebusMTXH5V1.get_metadata",
    ),
    Mirror::attr(
        "read_array",
        "dascore.io.febus.core.FebusMTXH5V1.read_array",
    ),
    Mirror::function("dascore.io.febus.g1utils._get_mtx_attrs"),
    Mirror::function("dascore.io.febus.g1utils._get_mtx_frequency"),
    Mirror::function("dascore.io.febus.g1utils._get_mtx_coords"),
];

/// The dascore definitions the T1 kernel stands for.
pub const T1_MIRRORS: &[Mirror] = &[
    FIBER_IO[0],
    FIBER_IO[1],
    FIBER_IO[2],
    FIBER_IO[3],
    Mirror::attr(
        "get_metadata",
        "dascore.io.febus.core.FebusT1V1.get_metadata",
    ),
    Mirror::attr("read_array", "dascore.io.febus.core.FebusT1V1.read_array"),
    Mirror::function("dascore.io.febus.t1utils._get_distance_coord"),
    Mirror::function("dascore.io.febus.t1utils._get_time_coord"),
    Mirror::function("dascore.io.febus.t1utils._seconds"),
    Mirror::function("dascore.io.febus.t1utils._get_coords"),
    Mirror::function("dascore.io.febus.t1utils._get_t1_attrs"),
    Mirror::function("dascore.io.febus.t1utils._scan_t1"),
    Mirror::function("dascore.io.utils.drop_blank_attrs"),
    Mirror::function("dascore.io.utils.stored_coord"),
    Mirror::function("dascore.io.utils.slice_dataset"),
    Mirror::function("dascore.io.utils.windows_to_slices"),
    Mirror::function("dascore.utils.misc.maybe_get_items"),
];
