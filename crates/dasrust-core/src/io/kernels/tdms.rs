//! The native TDMS kernel (`dascore.io.tdms`): Silixa's iDAS TDMS files as
//! dascore's reader parses them (the first segment's lead-in, properties
//! and channel type; the samples every segment holds), and windows of the
//! samples, interleaved or in decimated chunks. Every number after the
//! lead-in's ToC, the samples included, is in the byte order the ToC
//! states, which the file's segments share.

use super::found::{Constant, Ctx, Field, Fields, Found, Make, NameSet, Named, Patch, Payload};
use super::{Kernel, manager};
use crate::coords::build::{self, Range, Step};
use crate::coords::stored::step_from_rate;
use crate::io::bytes::{self, Block, Cursor, Order, py_space};
use crate::io::decline::{Decline, Result, declined};
use crate::io::file::File;
use crate::values::calendar::days_from_civil;
use crate::values::{CoordDType, DType, FloatTy, IntTy, Num};

/// The bytes of a segment's lead-in.
pub const LEAD_IN: usize = 28;
const DECIMATE_MASK: i32 = 0b0010_0000;
/// The ToC flag stating the segment's numbers are big-endian.
const BIG_ENDIAN_MASK: i32 = 0b0100_0000;

/// The names the reader keeps of what it parses (`_ATTR_NAMES`).
const ATTR_NAMES: &[&str] = &[
    "acquisition_key",
    "closed_fiber_loop",
    "data_category",
    "data_id",
    "data_type",
    "data_units",
    "firmware_version",
    "gauge_length",
    "history",
    "interrogator.instrument_type",
    "interrogator.manufacturer",
    "interrogator.model",
    "interrogator.name",
    "interrogator.serial_number",
    "interrogator_port",
    "origin_id",
    "pulse_rate",
    "pulse_width",
    "sample_rate",
    "software_version",
    "spatial_interval",
    "tag",
];

pub const CONSTANTS: &[(&str, Constant)] = &[("tdms.attr_names", Constant::Names(ATTR_NAMES))];

/// A segment's lead-in (`<4siiQQ`).
pub struct LeadIn {
    pub tag: [u8; 4],
    pub toc: i32,
    pub order: Order,
    pub next: u64,
    pub raw: u64,
}

/// The lead-in in a file's first bytes, None where they are too few
/// (`_read_lead_in`): the ToC always little-endian, the numbers after it
/// in the order it states.
pub fn lead_in(head: &[u8]) -> Option<LeadIn> {
    if head.len() != LEAD_IN {
        return None;
    }
    let toc = i32::from_le_bytes(head[4..8].try_into().ok()?);
    let order = match toc & BIG_ENDIAN_MASK {
        0 => Order::Little,
        _ => Order::Big,
    };
    let h = bytes::Header {
        bytes: head.to_vec(),
        order,
    };
    Some(LeadIn {
        tag: head[..4].try_into().ok()?,
        toc,
        order,
        next: h.get(12),
        raw: h.get(20),
    })
}

/// A property's value, as `_read_attr` reads it.
#[derive(Clone, Debug)]
enum Prop {
    None,
    Int(i128),
    Float(f64),
    Text(String),
    Bool(bool),
    /// `parse_time_stamp`: microseconds since 1904, or None.
    Time(Option<i128>),
}

/// The microseconds since 1904 `parse_time_stamp` gives: the 2^-64ths and
/// the seconds added as floats, then made a `timedelta` as Python rounds
/// one; None where their sum is not positive, and declined where the
/// datetime is past Python's (years 1 to 9999), which the reader raises on.
fn time_stamp(fractions: u64, seconds: i64) -> Result<Option<i128>> {
    if i128::from(fractions) + i128::from(seconds) <= 0 {
        return Ok(None);
    }
    let x = fractions as f64 * 2f64.powi(-64) + seconds as f64;
    let whole = x.trunc();
    let mut us = whole as i128 * 1_000_000;
    let part = x - whole;
    if part != 0.0 {
        let scaled = 1e6 * part;
        let more = scaled.trunc();
        us += more as i128;
        let left = scaled - more;
        if left != 0.0 {
            let mut rounded = left.round();
            if (rounded - left).abs() == 0.5 {
                let odd = (us & 1) as f64;
                rounded = 2.0 * ((left + odd) * 0.5).round() - odd;
            }
            us += rounded as i128;
        }
    }
    let day = 86_400 * 1_000_000;
    let since = |year| i128::from(days_from_civil(year, 1, 1) - days_from_civil(1904, 1, 1)) * day;
    if !(since(1)..since(10_000)).contains(&us) {
        return declined("a time stamp past the datetimes held");
    }
    Ok(Some(us))
}

/// One property: its name and value (`_read_attr`).
fn property(cur: &mut Cursor<'_>) -> Result<(String, Prop)> {
    let len = cur.get::<i32>()?;
    let len = usize::try_from(len).map_err(|_| Decline::new("a negative name length"))?;
    let name = String::from_utf8(cur.take(len)?.to_vec())
        .map_err(|_| Decline::new("a name that is not UTF-8"))?;
    let kind = cur.get::<i32>()?;
    let value = match kind {
        0x00 => Prop::None,
        0x01 => Prop::Int(cur.get::<i8>()?.into()),
        0x02 => Prop::Int(cur.get::<i16>()?.into()),
        0x03 => Prop::Int(cur.get::<i32>()?.into()),
        0x04 => Prop::Int(cur.get::<i64>()?.into()),
        0x05 => Prop::Int(cur.get::<u8>()?.into()),
        0x06 => Prop::Int(cur.get::<u16>()?.into()),
        0x07 => Prop::Int(cur.get::<u32>()?.into()),
        0x08 => Prop::Int(cur.get::<u64>()?.into()),
        0x09 => Prop::Float(cur.get::<f32>()?.into()),
        0x0A => Prop::Float(cur.get::<f64>()?),
        0x20 => {
            let len = cur.get::<i32>()?;
            let len = usize::try_from(len).map_err(|_| Decline::new("a negative text length"))?;
            let text = String::from_utf8(cur.take(len)?.to_vec())
                .map_err(|_| Decline::new("text that is not UTF-8"))?;
            Prop::Text(text)
        }
        0x21 => Prop::Bool(cur.get::<u8>()? != 0),
        0x44 => {
            // a big-endian time stamp's two halves swap places
            let (fractions, seconds) = match cur.order() {
                Order::Little => (cur.get::<u64>()?, cur.get::<i64>()?),
                Order::Big => {
                    let seconds = cur.get::<i64>()?;
                    (cur.get::<u64>()?, seconds)
                }
            };
            Prop::Time(time_stamp(fractions, seconds)?)
        }
        // types the reader raises on
        _ => return declined("a property of a type not read"),
    };
    Ok((name, value))
}

/// A Python number of the properties, kept int or float as Python keeps
/// one through arithmetic.
#[derive(Clone, Copy, Debug)]
enum PyNum {
    Int(i128),
    Float(f64),
}

impl PyNum {
    fn of(prop: Option<&Prop>) -> Result<PyNum> {
        match prop {
            Some(Prop::Int(v)) => Ok(PyNum::Int(*v)),
            Some(Prop::Float(v)) => Ok(PyNum::Float(*v)),
            _ => declined("a number of another kind"),
        }
    }

    fn float(self) -> f64 {
        match self {
            PyNum::Int(v) => v as f64,
            PyNum::Float(v) => v,
        }
    }

    fn mul(self, other: PyNum) -> Result<PyNum> {
        Ok(match (self, other) {
            (PyNum::Int(a), PyNum::Int(b)) => PyNum::Int(
                a.checked_mul(b)
                    .ok_or_else(|| Decline::new("a product too large"))?,
            ),
            (a, b) => PyNum::Float(a.float() * b.float()),
        })
    }

    fn add(self, other: PyNum) -> Result<PyNum> {
        Ok(match (self, other) {
            (PyNum::Int(a), PyNum::Int(b)) => PyNum::Int(
                a.checked_add(b)
                    .ok_or_else(|| Decline::new("a sum too large"))?,
            ),
            (a, b) => PyNum::Float(a.float() + b.float()),
        })
    }

    fn num(self) -> Num {
        match self {
            PyNum::Int(v) => Num::PyInt(v),
            PyNum::Float(v) => Num::PyFloat(v),
        }
    }
}

/// What the reader parses of a file (`_get_all_attrs`, `_get_fileinfo`).
struct Info {
    decimated: bool,
    order: Order,
    /// The first segment's data start and the next segment's start.
    raw: u64,
    next: u64,
    channels: usize,
    dtype: DType,
    /// The samples per chunk; None where the metadata alone were read.
    chunk: Option<u64>,
    props: Vec<(String, Prop)>,
}

impl Info {
    fn item(&self) -> usize {
        self.dtype.itemsize()
    }

    fn prop(&self, name: &str) -> Option<&Prop> {
        self.props.iter().find(|(n, _)| n == name).map(|(_, v)| v)
    }
}

fn parse(file: &File, chunk: bool) -> Result<Info> {
    let size = file.stat.size;
    let lead =
        lead_in(&bytes::read(file, 0, LEAD_IN)?).ok_or_else(|| Decline::new("no lead-in"))?;
    let decimated = lead.toc & DECIMATE_MASK == 0;
    let next = lead
        .next
        .checked_add(LEAD_IN as u64)
        .ok_or_else(|| Decline::new("a segment past the address space"))?
        .min(size);
    let raw = lead
        .raw
        .checked_add(LEAD_IN as u64)
        .ok_or_else(|| Decline::new("data past the address space"))?;
    let mut cur = Cursor::new(file, LEAD_IN as u64, lead.order);
    let channels = i64::from(cur.get::<i32>()?) - 2;
    let channels = usize::try_from(channels)
        .ok()
        .filter(|n| *n > 0)
        .ok_or_else(|| Decline::new("no channels"))?;
    let path = cur.get::<i32>()?;
    cur.skip(i64::from(path) + 4)?;
    let count = cur.get::<i32>()?;
    let mut props: Vec<(String, Prop)> = vec![];
    for _ in 0..count.max(0) {
        let (name, value) = property(&mut cur)?;
        match props.iter_mut().find(|(n, _)| *n == name) {
            Some((_, v)) => *v = value,
            None => props.push((name, value)),
        }
    }
    let group = cur.get::<i32>()?;
    cur.skip(i64::from(group) + 8)?;
    let channel = cur.get::<i32>()?;
    cur.skip(i64::from(channel) + 4)?;
    let dtype = match cur.get::<i32>()? {
        0x02 => DType::Int(IntTy::I16),
        0x09 => DType::Float(FloatTy::F32),
        _ => return declined("a data type the reader does not read"),
    };
    // the raw data's dimension, then its value count
    let chunk = if chunk {
        cur.skip(4)?;
        Some(cur.get::<u64>()?)
    } else {
        None
    };
    Ok(Info {
        decimated,
        order: lead.order,
        raw,
        next,
        channels,
        dtype,
        chunk,
        props,
    })
}

/// Each segment's data start and end (`_iter_segment_bounds`).
fn segments(file: &File, info: &Info) -> Result<Vec<(u64, u64)>> {
    let size = file.stat.size;
    let (mut raw, mut next) = (info.raw, info.next);
    let mut out = vec![];
    loop {
        if raw > next {
            return declined("a segment ending before its data");
        }
        out.push((raw, next));
        if next >= size {
            return Ok(out);
        }
        let pair = bytes::Header::read(file, next + 12, 16, info.order)?;
        let (more, data): (u64, u64) = (pair.get(0), pair.get(8));
        let start = next + LEAD_IN as u64;
        raw = start.saturating_add(data).min(size);
        next = start.saturating_add(more).min(size);
    }
}

/// The samples per channel a segment holds (`_segment_sample_count`).
fn samples_in(info: &Info, (raw, next): (u64, u64)) -> u64 {
    (next - raw) / (info.channels * info.item()) as u64
}

/// The distance coordinate of the channels (`_get_distance_coord`): from
/// StartPosition[m] (0 if unstated), spaced by SpatialResolution[m] times
/// the Fibre Length Multiplier. Declined where a MeasureLength[m] states
/// another channel count, of which dascore warns.
fn distance(info: &Info, ctx: &mut Ctx<'_>) -> Result<crate::coords::Coord> {
    let number = |name: &str| PyNum::of(info.prop(name));
    let multiplier = number("Fibre Length Multiplier")?;
    let start = match info.prop("StartPosition[m]") {
        None => PyNum::Int(0),
        given => PyNum::of(given)?,
    };
    let step = number("SpatialResolution[m]")?.mul(multiplier)?;
    if info.prop("MeasureLength[m]").is_some() {
        let stop = start.add(number("MeasureLength[m]")?.mul(multiplier)?)?;
        let range = Range::new(
            Some(start.num()),
            Some(stop.num()),
            Some(Step::Num(step.num())),
            None,
        );
        if build::range_coord(&range, None, None)?.len()? != info.channels {
            return declined("a measure length disagreeing with the channels");
        }
    }
    let units = (ctx.units)("m")?;
    Ok(build::sampled(
        start.num(),
        Step::Num(step.num()),
        info.channels,
        units,
    )?)
}

/// The time coordinate (`_get_time_coord`).
fn time(info: &Info, samples: u64, ctx: &mut Ctx<'_>) -> Result<crate::coords::Coord> {
    let rate = PyNum::of(info.prop("SamplingFrequency[Hz]"))?.float();
    let step = step_from_rate(rate).ok_or_else(|| Decline::new("a rate not read"))?;
    let Some(Prop::Time(Some(us))) = info.prop("GPSTimeStamp") else {
        return declined("a GPS time that is not a time");
    };
    // the datetime's string, read back by numpy, in nanoseconds since 1970
    let epoch = i128::from(days_from_civil(1904, 1, 1)) * 86_400 * 1_000_000;
    let ns = i64::try_from((us + epoch) * 1000)
        .ok()
        .filter(|ns| *ns != i64::MIN)
        .ok_or_else(|| Decline::new("a time past the times held"))?;
    let count = usize::try_from(samples).map_err(|_| Decline::new("too many samples"))?;
    Ok(build::sampled(
        Num::ns(ns, false),
        step,
        count,
        (ctx.units)("s")?,
    )?)
}

/// The attrs the reader keeps, in its set's order: what it adds, and any
/// property named as an attr.
fn fields(info: &Info, ctx: &mut Ctx<'_>) -> Result<Fields> {
    let host = match info.prop("SystemInfomation.OS.HostName") {
        None | Some(Prop::None) => None,
        Some(Prop::Text(t)) if t.chars().all(py_space) => None,
        Some(Prop::Text(t)) => Some(Prop::Text(t.clone())),
        Some(_) => return declined("a host name that is not text"),
    };
    let mut out = Fields::default();
    for name in (ctx.sets)(NameSet::TdmsAttrs)? {
        if !ATTR_NAMES.contains(&name.as_str()) {
            return declined("an attr name the reader keeps that is not known here");
        }
        let value = match name.as_str() {
            "data_type" => Some(Prop::Text("strain_rate".into())),
            "data_units" => Some(Prop::Text(String::new())),
            "interrogator.name" => host.clone(),
            _ => info.prop(&name).cloned(),
        };
        let field = match value {
            None => continue,
            Some(Prop::None) => Field::None,
            Some(Prop::Int(v)) => Field::Int(v),
            Some(Prop::Float(v)) => Field::Float(v),
            Some(Prop::Text(t)) => Field::Text(t),
            Some(Prop::Bool(b)) => Field::Bool(b),
            Some(Prop::Time(_)) => return declined("a time among the attrs"),
        };
        out.set(&name, field);
    }
    Ok(out)
}

fn found(file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
    let info = parse(file, false)?;
    let samples: u64 = segments(file, &info)?
        .into_iter()
        .map(|s| samples_in(&info, s))
        .sum();
    let time = time(&info, samples, ctx)?;
    let distance = distance(&info, ctx)?;
    let coords = manager(
        vec![("time", None, time), ("distance", None, distance)],
        &["time", "distance"],
        ctx.limit,
    )?;
    Ok(Found {
        patches: vec![Patch {
            coords,
            dtype: info.dtype.to_string(),
            attrs: Payload {
                class: "PatchAttrs".into(),
                make: Make::FromDict,
                fields: fields(&info, ctx)?,
                known: false,
            },
            source: Named::Nothing,
        }],
        ..Found::default()
    })
}

/// Rows `low..high` and columns `cols` of one segment, placed at `at` rows
/// into `out`, a C-order block of `width` columns.
fn segment_rows(
    file: &File,
    info: &Info,
    (raw, next): (u64, u64),
    (low, high): (u64, u64),
    cols: (u64, u64),
    (out, at, width): (&mut [u8], u64, usize),
) -> Result<()> {
    let (item, channels) = (info.item(), info.channels);
    let rows = (high - low) as usize;
    let count = samples_in(info, (raw, next));
    let chunk = info
        .chunk
        .filter(|c| *c > 0)
        .ok_or_else(|| Decline::new("a chunk size the reader divides by"))?;
    let dst = Block {
        rows,
        cols: (cols.1 - cols.0) as usize,
        row_stride: width,
        col_stride: 1,
    };
    let to = &mut out[at as usize * width * item..];
    let per_row = (channels * item) as u64;
    if !info.decimated {
        // interleaved: a C-order block of every channel per sample, read
        // in place where the window takes whole rows
        let at = raw + low * per_row;
        if dst.cols == channels {
            let place = to
                .get_mut(..rows * channels * item)
                .ok_or_else(|| Decline::new("a block past its buffer"))?;
            return bytes::read_into(file, at, place);
        }
        let held = bytes::read(file, at, rows * channels * item)?;
        let src = Block::rows_of(rows, dst.cols);
        let src = Block {
            row_stride: channels,
            ..src
        };
        return bytes::place(&held[cols.0 as usize * item..], src, to, dst, item);
    }
    // decimated: chunks of every channel's samples in turn, then a last
    // short chunk laid out the same way
    let whole = count / chunk;
    let mut row = low;
    while row < high {
        let (block, first, length) = if row < whole * chunk {
            (row / chunk, row % chunk, chunk)
        } else {
            (whole, row - whole * chunk, count - whole * chunk)
        };
        let take = (high - row).min(length - first);
        let start = raw + block * chunk * per_row;
        let held = bytes::read(file, start, (length * per_row) as usize)?;
        let src = Block {
            rows: take as usize,
            cols: dst.cols,
            row_stride: 1,
            col_stride: length as usize,
        };
        let from = &held[((cols.0 * length + first) as usize) * item..];
        let into = &mut to[((row - low) as usize * width) * item..];
        bytes::place(
            from,
            src,
            into,
            Block {
                rows: take as usize,
                ..dst
            },
            item,
        )?;
        row += take;
    }
    Ok(())
}

/// The TDMS kernel.
pub struct Tdms;

pub static TDMS: Tdms = Tdms;

impl Kernel for Tdms {
    fn name(&self) -> &'static str {
        "tdms"
    }

    fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
        &[("TDMS", "4713")]
    }

    fn found(&self, file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
        found(file, ctx)
    }

    /// A window of (time, distance), from the segments it touches
    /// (`_read_sample_range`).
    fn read(
        &self,
        file: &File,
        _key: &str,
        windows: &[(u64, u64)],
        dtype: &CoordDType,
        out: &mut [u8],
    ) -> Result<()> {
        // parsed, and its segments found, once while the file is held
        let held = file.parsed(|file| {
            let info = parse(file, true)?;
            let segments = segments(file, &info)?;
            Ok((info, segments))
        })?;
        let (info, segments) = &*held;
        if *dtype != CoordDType::native(info.dtype.clone()) {
            return declined("data of another dtype");
        }
        let &[(t0, t1), (c0, c1)] = windows else {
            return declined("windows of another rank");
        };
        let width = (c1.saturating_sub(c0)) as usize;
        if c0 > c1 || c1 > info.channels as u64 || t0 > t1 {
            return declined("a window past the channels");
        }
        if out.len() != (t1 - t0) as usize * width * info.item() {
            return declined("a buffer of another size");
        }
        let mut offset = 0;
        for &segment in segments {
            let (start, stop) = (offset, offset + samples_in(info, segment));
            offset = stop;
            if start >= t1 {
                break;
            }
            if stop <= t0 {
                continue;
            }
            let low = t0.saturating_sub(start);
            let high = (t1 - start).min(stop - start);
            let at = start + low - t0;
            segment_rows(file, info, segment, (low, high), (c0, c1), (out, at, width))?;
        }
        if offset < t1 {
            return declined("a window past the samples");
        }
        // samples in the machine's byte order
        if info.order == Order::Big {
            out.chunks_exact_mut(info.item()).for_each(<[u8]>::reverse);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_stamps_round_as_python() {
        assert_eq!(time_stamp(0, 0), Ok(None));
        assert_eq!(time_stamp(0, 1), Ok(Some(1_000_000)));
        // half of 2^64 is half a second
        assert_eq!(time_stamp(1 << 63, 2), Ok(Some(2_500_000)));
        assert_eq!(time_stamp(1 << 44, 1), Ok(Some(1_000_001)));
        // The last whole second of year 9999, measured from 1904-01-01.
        assert_eq!(
            time_stamp(0, 255_485_145_599),
            Ok(Some(255_485_145_599_000_000))
        );
        assert!(time_stamp(0, 255_485_145_600).is_err());
        // past year 9999, where Python's datetime raises
        assert!(time_stamp(0, i64::MAX).is_err());
    }
}
