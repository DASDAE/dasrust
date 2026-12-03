//! The native SAC kernel (`dascore.io.sac`): a SAC binary file's one trace
//! as a one-channel `("channel", "time")` patch, its identity as text
//! coordinates along channel, and windows of its float32 samples.

use super::found::{Ctx, Field, Fields, Found, Make, Named, Patch, Payload};
use super::header::{days_from_civil, py_space};
use super::{Kernel, manager, text_coord};
use crate::coords::build::{self, Step};
use crate::coords::stored::{self, Ask, Decode, exact_fraction};
use crate::io::bytes::{self, Header as Bytes, Order, Value};
use crate::io::h5::{Decline, File, Result, declined};
use crate::values::{Column, CoordDType, DType, FloatTy, Frac, Num};

const HEADER: usize = 632;
const INTS: usize = 280;
const STRINGS: usize = 440;
const FOOTER: u64 = 22 * 8;
const UNDEFINED: i32 = -12345;
const ITIME: i32 = 1;
/// Spectral files hold two data sections, as unevenly sampled ones do.
const SPECTRAL: [i32; 2] = [2, 3];
// positions in the block of 40 ints, and of the identity strings
const NVHDR: usize = 6;
const NPTS: usize = 9;
const IFTYPE: usize = 15;
const LEVEN: usize = 35;
const KSTNM: usize = 0;
const KHOLE: usize = 3;
const KCMPNM: usize = 20;
const KNETWK: usize = 21;

/// A header float as stored: a float32 of the header, or a double of the
/// version 7 footer.
#[derive(Clone, Copy, Debug)]
pub enum Stored {
    Single(f32),
    Double(f64),
}

impl Stored {
    fn value(self) -> f64 {
        match self {
            Stored::Single(x) => x.into(),
            Stored::Double(x) => x,
        }
    }

    /// `_exact`: the simple fraction the value holds exactly, else its
    /// shortest decimal (`Fraction(str(value))`).
    fn exact(self) -> Result<Frac> {
        let x = self.value();
        match exact_fraction(x) {
            Some(Some(f)) if f.num != 0 => return Ok(f),
            None => return declined("a value past the fractions held"),
            _ => {}
        }
        let text = match self {
            Stored::Single(v) => format!("{v:e}"),
            Stored::Double(v) => format!("{v:e}"),
        };
        decimal(&text).ok_or_else(|| Decline::new("a decimal past the fractions held"))
    }
}

/// The fraction a decimal in exponent form (`-1.25e-3`) states.
fn decimal(text: &str) -> Option<Frac> {
    let (mantissa, exp) = text.split_once('e')?;
    let exp: i32 = exp.parse().ok()?;
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(rest) => (-1, rest),
        None => (1, mantissa),
    };
    let (whole, part) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits: i128 = format!("{whole}{part}").parse().ok()?;
    let exp = exp - part.len() as i32;
    let ten = |n: i32| 10i128.checked_pow(n.unsigned_abs());
    Some(if exp >= 0 {
        Frac::int(sign * digits.checked_mul(ten(exp)?)?)
    } else {
        Frac::new(sign * digits, ten(exp)?)
    })
}

/// The header fields the reader uses (`_Header`), undefined text empty.
#[derive(Clone, Debug)]
pub struct Header {
    pub order: Order,
    pub version: i32,
    pub npts: usize,
    pub delta: Stored,
    pub begin: Stored,
    pub reference: [i32; 6],
    pub iftype: i32,
    pub leven: i32,
    pub network: String,
    pub station: String,
    pub location: String,
    pub seed_channel: String,
}

/// `_text`: a string field to its first null, latin-1, stripped, the
/// undefined value empty.
fn text(head: &Bytes, index: usize) -> String {
    let raw = head.slice(STRINGS + 8 * index, 8);
    let raw = raw.split(|b| *b == 0).next().unwrap_or(&[]);
    let decoded: String = raw.iter().map(|b| char::from(*b)).collect();
    let stripped = decoded.trim_matches(py_space);
    if stripped == UNDEFINED.to_string() {
        String::new()
    } else {
        stripped.to_string()
    }
}

/// `_read_header`: the header of a SAC binary file, or None for any other
/// file; declined where the file cannot be read.
pub fn header(file: &File) -> Result<Option<Header>> {
    if file.stat.size < HEADER as u64 {
        return Ok(None);
    }
    let raw = bytes::read(file, 0, HEADER)?;
    let version = &raw[INTS + 4 * NVHDR..];
    let Some(order) = [Order::Little, Order::Big]
        .into_iter()
        .find(|o| matches!(i32::read(version, *o), 6 | 7))
    else {
        return Ok(None);
    };
    let head = Bytes { bytes: raw, order };
    let i = |at: usize| head.get::<i32>(INTS + 4 * at);
    let (version, npts, iftype, leven) = (i(NVHDR), i(NPTS), i(IFTYPE), i(LEVEN));
    let delta: f32 = head.get(0);
    let sections = if leven == 0 || SPECTRAL.contains(&iftype) {
        2
    } else {
        1
    };
    let footer = if version == 7 { FOOTER as i128 } else { 0 };
    let data = file.stat.size as i128 - HEADER as i128 - footer;
    let sized = npts >= 0 && data == 4 * i128::from(npts) * sections;
    if !(sized && delta > 0.0 && delta.is_finite()) {
        return Ok(None);
    }
    Ok(Some(Header {
        order,
        version,
        npts: npts as usize,
        delta: Stored::Single(delta),
        begin: Stored::Single(head.get(4 * 5)),
        reference: std::array::from_fn(i),
        iftype,
        leven,
        network: text(&head, KNETWK),
        station: text(&head, KSTNM),
        location: text(&head, KHOLE),
        seed_channel: text(&head, KCMPNM),
    }))
}

/// `_read_trace_header`: an evenly sampled time series' header, a version
/// 7 footer's DELTA and B in double precision; declined for anything else.
fn trace_header(file: &File) -> Result<Header> {
    let Some(mut header) = header(file)? else {
        return declined("not a SAC binary file");
    };
    if header.iftype != ITIME || header.leven != 1 {
        return declined("not an evenly sampled time series");
    }
    if header.version == 7 {
        let at = HEADER as u64 + 4 * header.npts as u64;
        let footer = Bytes::read(file, at, 16, header.order)?;
        let delta: f64 = footer.get(0);
        if !(delta > 0.0 && delta.is_finite()) {
            return declined("a footer DELTA that is not a positive number");
        }
        header.delta = Stored::Double(delta);
        header.begin = Stored::Double(footer.get(8));
    }
    Ok(header)
}

/// `_get_start`: nanoseconds of the reference time plus B, the fields
/// added up; a timedelta where the reference time is undefined.
fn start(header: &Header) -> Result<Num> {
    let begin = if header.begin.value() == f64::from(UNDEFINED) {
        Frac::int(0)
    } else if header.begin.value().is_finite() {
        header.begin.exact()?
    } else {
        return declined("a B that is not a number");
    };
    let billion = Frac::int(1_000_000_000);
    let mut ns = begin
        .checked_mul(billion)
        .ok_or_else(|| Decline::new("a B past the fractions held"))?
        .round();
    let relative = header.reference.contains(&UNDEFINED);
    if !relative {
        let [year, day, hour, minute, second, msec] = header.reference.map(i128::from);
        let days = i128::from(days_from_civil(year as i64, 1, 1));
        let seconds = (((days + day - 1) * 24 + hour) * 60 + minute) * 60 + second;
        ns += (seconds * 1000 + msec) * 1_000_000;
    }
    let Ok(ns) = i64::try_from(ns) else {
        return declined("a start past the times held");
    };
    if ns == i64::MIN {
        return declined("a start past the times held");
    }
    Ok(Num::ns(ns, relative))
}

/// `_source_id`: the FDSN source id, a three-letter channel code split.
fn source_id(header: &Header) -> String {
    let channel = &header.seed_channel;
    let channel = if channel.chars().count() == 3 {
        channel
            .chars()
            .map(String::from)
            .collect::<Vec<_>>()
            .join("_")
    } else {
        channel.clone()
    };
    format!(
        "FDSN:{}_{}_{}_{channel}",
        header.network, header.station, header.location
    )
}

fn found(file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
    let header = trace_header(file)?;
    if header.npts == 0 {
        return Ok(Found::default());
    }
    let ask = Ask {
        snap: ctx.snap.names("channel"),
        decode: Decode::Same,
        stated: None,
        count: None,
        units: None,
        max_shift: ctx.max_shift,
        max_shift_text: ctx.max_shift_text.clone(),
        limit: ctx.limit,
    };
    let channel = stored::stored_coord(&Column::i64s(vec![0]), &ask)
        .ok_or_else(|| Decline::new("a channel not made natively"))?;
    if let Some(kept) = channel.kept {
        ctx.kept.push(("channel".into(), kept));
    }
    let step = Step::Frac(header.delta.exact()?);
    let time = build::sampled(start(&header)?, step, header.npts, None)?;
    let codes = [
        &header.network,
        &header.station,
        &header.location,
        &header.seed_channel,
    ];
    let along = |name, label: &str| -> Result<_> {
        Ok((name, Some("channel"), text_coord(&[label.to_string()])?))
    };
    let coords = manager(
        vec![
            ("channel", None, channel.coord),
            ("time", None, time),
            along("source_id", &source_id(&header))?,
            along("network", &header.network)?,
            along("station", &header.station)?,
            along("location", &header.location)?,
            along("seed_channel", &header.seed_channel)?,
        ],
        &["channel", "time"],
        ctx.limit,
    )?;
    let tag = codes.map(String::as_str).join(".");
    Ok(Found {
        patches: vec![Patch {
            coords,
            dtype: "float32".into(),
            attrs: Payload {
                class: ("dascore.core.attrs", "PatchAttrs"),
                make: Make::Dict,
                fields: Fields(vec![("tag".into(), Field::Text(tag))]),
                known: false,
            },
            source: Named::Nothing,
        }],
        ..Found::default()
    })
}

/// The SAC kernel.
pub struct Sac;

pub static SAC: Sac = Sac;

impl Kernel for Sac {
    fn name(&self) -> &'static str {
        "sac"
    }

    fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
        &[("SAC", "6"), ("SAC", "7")]
    }

    fn found(&self, file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
        found(file, ctx)
    }

    /// A window of the trace (`_read_samples`), its samples made native.
    fn read(
        &self,
        file: &File,
        _key: &str,
        windows: &[(u64, u64)],
        dtype: &CoordDType,
        out: &mut [u8],
    ) -> Result<()> {
        if *dtype != CoordDType::native(DType::Float(FloatTy::F32)) {
            return declined("data of another dtype");
        }
        let header = trace_header(file)?;
        let &[(c0, c1), (t0, t1)] = windows else {
            return declined("windows of another rank");
        };
        if c1 > 1 || t1 > header.npts as u64 || c0 > c1 || t0 > t1 {
            return declined("a window past the trace");
        }
        let count = ((c1 - c0) * (t1 - t0)) as usize;
        if out.len() != 4 * count {
            return declined("a buffer of another size");
        }
        if count == 0 {
            return Ok(());
        }
        bytes::read_into(file, HEADER as u64 + 4 * t0, out)?;
        bytes::to_native(out, 4, header.order);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_seven_reads_the_footer_and_samples() {
        let dir = crate::tempdir::Dir::new("sac-footer");
        let mut raw = vec![0u8; 632];
        raw[..4].copy_from_slice(&0.5f32.to_le_bytes());
        for word in raw[280..440].as_chunks_mut::<4>().0 {
            word.copy_from_slice(&(-12345i32).to_le_bytes());
        }
        for (index, value) in [(6, 7i32), (9, 3), (15, 1), (35, 1)] {
            raw[280 + 4 * index..284 + 4 * index].copy_from_slice(&value.to_le_bytes());
        }
        raw[440..448].copy_from_slice(b"-12345  ");
        for value in [1.0f32, -2.0, 3.5] {
            raw.extend(value.to_le_bytes());
        }
        let mut footer = [0.0f64; 22];
        footer[0] = 0.125;
        footer[1] = 0.25;
        for value in footer {
            raw.extend(value.to_le_bytes());
        }
        let path = dir.path().join("trace.sac");
        std::fs::write(&path, raw).unwrap();
        let file = File::open(&path).unwrap().unwrap();
        let head = trace_header(&file).unwrap();
        assert_eq!(head.delta.value(), 0.125);
        assert_eq!(head.begin.value(), 0.25);
        assert!(head.station.is_empty());
        assert!(matches!(
            start(&head).unwrap(),
            Num::Time(250_000_000, ty) if ty == crate::values::TimeTy::ns(true)
        ));

        let dtype = CoordDType::native(DType::Float(FloatTy::F32));
        let mut out = [0u8; 8];
        SAC.read(&file, "", &[(0, 1), (1, 3)], &dtype, &mut out)
            .unwrap();
        let want: Vec<u8> = [-2.0f32, 3.5]
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect();
        assert_eq!(out.as_slice(), want);
    }

    #[test]
    fn decimals_as_fractions() {
        assert_eq!(decimal("5e-2"), Some(Frac::new(1, 20)));
        assert_eq!(decimal("-1.25e1"), Some(Frac::new(-25, 2)));
        assert_eq!(decimal("1e8"), Some(Frac::int(100_000_000)));
        assert_eq!(decimal("1e-45"), None);
        // float32's shortest digits, not its binary value
        assert_eq!(Stored::Single(0.05).exact().unwrap(), Frac::new(1, 20));
        assert_eq!(Stored::Double(1.0 / 3.0).exact().unwrap(), Frac::new(1, 3));
    }
}
