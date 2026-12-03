//! The native SEG-Y kernel (`dascore.io.segy`), every revision dascore
//! reads: the binary header's revision and byte order, the traces as the
//! reader's trace library lays them out (one sample format and count for
//! every trace), the time and channel coordinates and trace positions, the
//! textual header's attrs, and windows of the traces' samples in native
//! numbers. Layouts the library reads by rules not reproduced here (other
//! sample formats, extended sample counts, header fields past their signed
//! range) are declined.

use chrono::{NaiveDate, NaiveTime};

use super::found::{Constant, Ctx, Field, Fields, Found, Make, Named, Patch, Payload};
use super::header::{days_from_civil, py_space};
use super::{Kernel, manager};
use crate::coords::build;
use crate::io::bytes::{self, Header, Order};
use crate::io::h5::open::SIGNATURE;
use crate::io::h5::{Decline, File, Result, declined};
use crate::values::{Column, CoordDType, DType, FloatTy, IntTy};

const TEXT: usize = 3200;
const BINARY: usize = 400;
const TRACE_HEADER: u64 = 240;
/// Bytes of whole traces a read holds at once.
const SPAN: u64 = 8 << 20;

/// Bytes per sample of each data sample format code (`_SAMPLE_BYTES`).
const SAMPLE_BYTES: &[(&str, &str)] = &[
    ("1", "4"),
    ("2", "4"),
    ("3", "2"),
    ("4", "4"),
    ("5", "4"),
    ("6", "8"),
    ("7", "3"),
    ("8", "1"),
    ("9", "8"),
    ("10", "4"),
    ("11", "2"),
    ("12", "8"),
    ("15", "3"),
    ("16", "1"),
];

pub const CONSTANTS: &[(&str, Constant)] = &[(
    "dascore.io.segy.utils._SAMPLE_BYTES",
    Constant::Map(SAMPLE_BYTES),
)];

fn sample_bytes(code: i16) -> u64 {
    let code = code.to_string();
    SAMPLE_BYTES
        .iter()
        .find(|(c, _)| *c == code)
        .and_then(|(_, n)| n.parse().ok())
        .unwrap_or(0)
}

/// What the binary header says: its byte order, and the revision.
pub struct Binary {
    pub order: Order,
    pub version: String,
    header: Header,
}

/// `_parse_binary_header`: the byte order and revision of a SEG-Y file,
/// or None for any other file.
pub fn binary_header(file: &File) -> Result<Option<Binary>> {
    let size = file.stat.size;
    if size >= SIGNATURE.len() as u64 && bytes::read(file, 0, 8)? == SIGNATURE {
        return Ok(None);
    }
    if size < (TEXT + BINARY) as u64 {
        return Ok(None);
    }
    let raw = bytes::read(file, TEXT as u64, BINARY)?;
    let (mut major, mut minor) = (raw[300], raw[301]);
    let plausible = |order: Order| {
        let h = Header {
            bytes: raw.clone(),
            order,
        };
        // the counts and interval are unsigned, so only the sample count is
        // checked
        let f = |at: usize| h.get::<u16>(at);
        let checks = f(20) > 0 && (1..=16).contains(&f(24)) && major <= 3 && f(302) <= 1;
        checks.then_some(h)
    };
    let Some(header) = plausible(Order::Big).or_else(|| plausible(Order::Little)) else {
        return Ok(None);
    };
    if header.order == Order::Little && major == 0 && matches!(minor, 1..=3) {
        // a revision written as one little-endian word (00 01 = 1.0)
        (major, minor) = (minor, major);
    }
    if !matches!(minor, 0..=3 | 100) {
        // read as the major revision where whole traces fill the file
        let (samples, code) = (header.get::<u16>(20), header.get::<u16>(24));
        let extended = i128::from(header.get::<i16>(304).max(0));
        let room = i128::from(size) - (TEXT + BINARY) as i128 - TEXT as i128 * extended;
        let code = code as i16; // a valid code is 1 to 16
        let trace = 240 + i128::from(samples) * i128::from(sample_bytes(code));
        if sample_bytes(code) == 0 || room <= 0 || room % trace != 0 {
            return Ok(None);
        }
        minor = 0;
    }
    Ok(Some(Binary {
        order: header.order,
        version: format!("{major}.{minor}"),
        header,
    }))
}

/// A sample format the trace library reads, as numpy holds its samples.
#[derive(Clone, PartialEq, Eq)]
enum Format {
    Ibm,
    Plain(DType),
}

impl Format {
    fn of(code: i16) -> Option<Format> {
        let int = |t| Format::Plain(DType::Int(t));
        Some(match code {
            1 => Format::Ibm,
            2 => int(IntTy::I32),
            3 => int(IntTy::I16),
            5 => Format::Plain(DType::Float(FloatTy::F32)),
            6 => Format::Plain(DType::Float(FloatTy::F64)),
            8 => int(IntTy::I8),
            9 => int(IntTy::I64),
            10 => int(IntTy::U32),
            11 => int(IntTy::U16),
            12 => int(IntTy::U64),
            16 => int(IntTy::U8),
            _ => return None,
        })
    }

    fn dtype(&self) -> DType {
        match self {
            Format::Ibm => DType::Float(FloatTy::F32),
            Format::Plain(d) => d.clone(),
        }
    }
}

/// The traces as the library lays them out.
struct Traces {
    order: Order,
    format: Format,
    /// Samples per trace, and the bytes each takes.
    samples: u64,
    item: u64,
    first: u64,
    count: u64,
}

impl Traces {
    fn size(&self) -> u64 {
        TRACE_HEADER + self.samples * self.item
    }

    fn at(&self, trace: u64) -> u64 {
        self.first + trace * self.size()
    }

    /// One trace header.
    fn header(&self, file: &File, trace: u64) -> Result<Header> {
        Header::read(file, self.at(trace), TRACE_HEADER as usize, self.order)
    }
}

/// The traces of a SEG-Y file, declined where the library would read them
/// by rules not reproduced here, or refuse the file.
fn traces(file: &File) -> Result<(Traces, Binary)> {
    let Some(binary) = binary_header(file)? else {
        return declined("not a SEG-Y file");
    };
    let h = &binary.header;
    let samples = h.get::<i16>(20);
    let Some(format) = Format::of(h.get::<i16>(24)) else {
        return declined("a sample format not read natively");
    };
    let (extended, ext_samples) = (h.get::<i16>(304), h.get::<i32>(68));
    // the extended sample count is the trace library's from revision 2 on,
    // the revision the high byte of its word in the file's byte order;
    // before, those bytes are unassigned, and some writers use them
    let revised = h.get::<u16>(300) >> 8 >= 2;
    if extended < 0 || (ext_samples != 0 && revised) || samples <= 0 {
        return declined("extended headers or samples not read natively");
    }
    let first = (TEXT + BINARY) as u64 + TEXT as u64 * extended as u64;
    let item = format.dtype().itemsize() as u64;
    let traces = Traces {
        order: binary.order,
        format,
        samples: samples as u64,
        item,
        first,
        count: 0,
    };
    let size = file.stat.size;
    if first > size || !(size - first).is_multiple_of(traces.size()) {
        return declined("traces that do not fill the file");
    }
    let count = (size - first) / traces.size();
    if count == 0 {
        return declined("no traces");
    }
    Ok((Traces { count, ..traces }, binary))
}

/// A trace header's two-byte field, declined past its signed range, where
/// libraries read it otherwise.
fn short(header: &Header, at: usize) -> Result<i64> {
    let value = header.get::<i16>(at);
    if value < 0 {
        return declined("a header field past its signed range");
    }
    Ok(value.into())
}

/// `_get_time_from_header`: the start the trace header's date states, in
/// nanoseconds; where its year or day is out of range, dascore's warning,
/// the time then relative to the first sample.
fn header_start(header: &Header) -> Result<std::result::Result<i64, String>> {
    let [year, day, hour, minute, second] = [156, 158, 160, 162, 164].map(|at| short(header, at));
    let (year, day) = (year?, day?);
    if !((1678..=2261).contains(&year) && (1..=366).contains(&day)) {
        return Ok(Err(format!(
            "SEG-Y trace header date (year {year}, day {day}) is not valid, so the time \
             coordinate is relative to the first sample. To set the start: \
             patch.update_coords(time=patch.get_coord(\"time\") + dc.to_datetime64(start))."
        )));
    }
    let seconds = (((day - 1) * 24 + hour?) * 60 + minute?) * 60 + second?;
    let ns =
        (i128::from(days_from_civil(year, 1, 1)) * 86_400 + i128::from(seconds)) * 1_000_000_000;
    let ns = i64::try_from(ns).map_err(|_| Decline::new("a start past the times held"))?;
    Ok(Ok(ns))
}

/// The EBCDIC (cp037) letters of each byte, as latin-1.
const CP037: [u8; 256] = [
    0x00, 0x01, 0x02, 0x03, 0x9C, 0x09, 0x86, 0x7F, 0x97, 0x8D, 0x8E, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F,
    0x10, 0x11, 0x12, 0x13, 0x9D, 0x85, 0x08, 0x87, 0x18, 0x19, 0x92, 0x8F, 0x1C, 0x1D, 0x1E, 0x1F,
    0x80, 0x81, 0x82, 0x83, 0x84, 0x0A, 0x17, 0x1B, 0x88, 0x89, 0x8A, 0x8B, 0x8C, 0x05, 0x06, 0x07,
    0x90, 0x91, 0x16, 0x93, 0x94, 0x95, 0x96, 0x04, 0x98, 0x99, 0x9A, 0x9B, 0x14, 0x15, 0x9E, 0x1A,
    0x20, 0xA0, 0xE2, 0xE4, 0xE0, 0xE1, 0xE3, 0xE5, 0xE7, 0xF1, 0xA2, 0x2E, 0x3C, 0x28, 0x2B, 0x7C,
    0x26, 0xE9, 0xEA, 0xEB, 0xE8, 0xED, 0xEE, 0xEF, 0xEC, 0xDF, 0x21, 0x24, 0x2A, 0x29, 0x3B, 0xAC,
    0x2D, 0x2F, 0xC2, 0xC4, 0xC0, 0xC1, 0xC3, 0xC5, 0xC7, 0xD1, 0xA6, 0x2C, 0x25, 0x5F, 0x3E, 0x3F,
    0xF8, 0xC9, 0xCA, 0xCB, 0xC8, 0xCD, 0xCE, 0xCF, 0xCC, 0x60, 0x3A, 0x23, 0x40, 0x27, 0x3D, 0x22,
    0xD8, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0xAB, 0xBB, 0xF0, 0xFD, 0xFE, 0xB1,
    0xB0, 0x6A, 0x6B, 0x6C, 0x6D, 0x6E, 0x6F, 0x70, 0x71, 0x72, 0xAA, 0xBA, 0xE6, 0xB8, 0xC6, 0xA4,
    0xB5, 0x7E, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0xA1, 0xBF, 0xD0, 0xDD, 0xDE, 0xAE,
    0x5E, 0xA3, 0xA5, 0xB7, 0xA9, 0xA7, 0xB6, 0xBC, 0xBD, 0xBE, 0x5B, 0x5D, 0xAF, 0xA8, 0xB4, 0xD7,
    0x7B, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0xAD, 0xF4, 0xF6, 0xF2, 0xF3, 0xF5,
    0x7D, 0x4A, 0x4B, 0x4C, 0x4D, 0x4E, 0x4F, 0x50, 0x51, 0x52, 0xB9, 0xFB, 0xFC, 0xF9, 0xFA, 0xFF,
    0x5C, 0xF7, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0xB2, 0xD4, 0xD6, 0xD2, 0xD3, 0xD5,
    0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0xB3, 0xDB, 0xDC, 0xD9, 0xDA, 0x9F,
];

/// The textual header read as EBCDIC, each letter as its latin-1 byte.
fn ebcdic(text: &[u8]) -> Vec<u8> {
    text.iter().map(|b| CP037[*b as usize]).collect()
}

/// Whether `text[at..]` starts with `what`.
fn has(text: &[u8], at: usize, what: &[u8]) -> bool {
    text.get(at..at + what.len()) == Some(what)
}

/// The run of ASCII digits at `at`, at most `most` long.
fn digits(text: &[u8], at: usize, most: usize) -> usize {
    text[at.min(text.len())..]
        .iter()
        .take(most)
        .take_while(|b| b.is_ascii_digit())
        .count()
}

/// `_TEXT_START` matched at `at`: the date and the clock.
fn stamp_at(text: &[u8], at: usize) -> Option<(&[u8], &[u8])> {
    if !(has(text, at, b"UTC ") || has(text, at, b"GPS ")) {
        return None;
    }
    let mut i = at + 4;
    if has(text, i, b"File ") {
        i += 5;
    }
    if !has(text, i, b"Time stamp:") {
        return None;
    }
    i += 11;
    while text.get(i) == Some(&b' ') {
        i += 1;
    }
    let date = i;
    for (n, sep) in [(4, Some(b'/')), (2, Some(b'/')), (2, None)] {
        if digits(text, i, n) != n {
            return None;
        }
        i += n;
        if let Some(sep) = sep {
            if text.get(i) != Some(&sep) {
                return None;
            }
            i += 1;
        }
    }
    let date = &text[date..i];
    let spaces = text[i..].iter().take_while(|b| **b == b' ').count();
    if spaces == 0 {
        return None;
    }
    i += spaces;
    let clock = i;
    for (n, sep) in [(2, b':'), (2, b':'), (2, b'.')] {
        if digits(text, i, n) != n || text.get(i + n) != Some(&sep) {
            return None;
        }
        i += n + 1;
    }
    let fraction = digits(text, i, 9);
    if fraction == 0 {
        return None;
    }
    Some((date, &text[clock..i + fraction]))
}

/// `_get_time_from_text`: the start below the second Silixa's textual
/// header states, where it falls in the trace header's second.
fn text_start(text: &[u8], start: i64) -> Result<i64> {
    let both = [text, &ebcdic(text)].concat();
    let Some((date, clock)) = (0..both.len()).find_map(|at| stamp_at(&both, at)) else {
        return Ok(start);
    };
    let num = |s: &[u8]| -> i64 { s.iter().fold(0, |n, b| n * 10 + i64::from(b - b'0')) };
    let (year, month, day) = (num(&date[..4]), num(&date[5..7]), num(&date[8..10]));
    let (hour, minute, second) = (num(&clock[..2]), num(&clock[3..5]), num(&clock[6..8]));
    let fraction = &clock[9..];
    let date = NaiveDate::from_ymd_opt(year as i32, month as u32, day as u32);
    let clock = NaiveTime::from_hms_opt(hour as u32, minute as u32, second as u32);
    let (Some(date), Some(clock)) = (date, clock) else {
        return declined("a time stamp numpy may not read");
    };
    let whole = i128::from(date.and_time(clock).and_utc().timestamp()) * 1_000_000_000;
    let ns = whole + i128::from(num(fraction) * 10i64.pow(9 - fraction.len() as u32));
    let (Ok(whole), Ok(ns)) = (i64::try_from(whole), i64::try_from(ns)) else {
        return declined("a time stamp past the times held");
    };
    Ok(if whole == start { ns } else { start })
}

/// `_decode_text`: the textual header as lines, EBCDIC or ASCII as gives
/// more ASCII letters and digits (EBCDIC on a tie).
fn decode_text(text: &[u8]) -> String {
    let alnum = |t: &[u8]| t.iter().filter(|b| b.is_ascii_alphanumeric()).count();
    let as_ebcdic = ebcdic(text);
    let chosen = if alnum(&as_ebcdic) >= alnum(text) {
        as_ebcdic
    } else {
        text.to_vec()
    };
    let decoded: Vec<char> = chosen.iter().map(|b| char::from(*b)).collect();
    let lines: Vec<String> = decoded
        .chunks(80)
        .map(|line| {
            let line: String = line
                .iter()
                .map(|c| if *c == '\0' { ' ' } else { *c })
                .collect();
            line.trim_end_matches(py_space).to_string()
        })
        .collect();
    lines.join("\n").trim_end_matches(py_space).to_string()
}

/// `_TEXT_STRAIN_RATE` in the decoded text: whether it states strain rate,
/// and the scale to nm/m/s it gives.
fn strain_rate(text: &str) -> Option<Option<String>> {
    let upper = text.to_ascii_uppercase();
    let u = upper.as_bytes();
    let marker = b"PROPORTIONAL TO STRAINRATE";
    let at = (0..u.len()).find(|i| has(u, *i, marker))? + marker.len();
    let scale = (|| {
        let mut i = at;
        if !has(u, i, b";") {
            return None;
        }
        i += 1;
        let spaces = |i: &mut usize| {
            while u.get(*i) == Some(&b' ') {
                *i += 1;
            }
        };
        spaces(&mut i);
        if !has(u, i, b"SC=") {
            return None;
        }
        i += 3;
        spaces(&mut i);
        if !has(u, i, b"X") {
            return None;
        }
        i += 1;
        spaces(&mut i);
        let start = i;
        let whole = digits(u, i, usize::MAX);
        if whole == 0 {
            return None;
        }
        i += whole;
        if u.get(i) == Some(&b'.') && digits(u, i + 1, usize::MAX) > 0 {
            i += 1 + digits(u, i + 1, usize::MAX);
        }
        let number = &text[start..i];
        has(u, i, b" TO NM/M/S").then(|| number.to_string())
    })();
    Some(scale)
}

/// `_get_text_attrs`: the textual header, and the data type and units it
/// states.
fn text_attrs(text: &[u8]) -> Fields {
    let header = decode_text(text);
    let mut out = Fields::default();
    if !header.is_empty() {
        out.set("segy_text_header", Field::Text(header.clone()));
    }
    if let Some(scale) = strain_rate(&header) {
        out.set("data_type", Field::Text("strain_rate".into()));
        if let Some(scale) = scale {
            out.set("data_units", Field::Text(format!("{scale} nm/m/s")));
        }
    }
    out
}

/// A field over every trace, its scalar applied (`_scaled_field`): a
/// scalar of 0 is 1, and a negative one divides.
fn scaled(headers: &[Header], field: usize, scalar: usize) -> Vec<f64> {
    headers
        .iter()
        .map(|h| {
            let value = f64::from(h.get::<i32>(field));
            let scale = match f64::from(h.get::<i16>(scalar)) {
                0.0 => 1.0,
                s => s,
            };
            if scale > 0.0 {
                value * scale
            } else {
                value / scale.abs()
            }
        })
        .collect()
}

/// `_get_trace_positions`: x and y from GroupX and GroupY, else CDP_X and
/// CDP_Y, and z from ReceiverGroupElevation, NaN where a trace is not
/// located; none where no trace is.
fn positions(headers: &[Header]) -> Vec<(&'static str, Vec<f64>)> {
    for (x, y) in [(80, 84), (180, 184)] {
        let (x, y) = (scaled(headers, x, 70), scaled(headers, y, 70));
        let located: Vec<bool> = x
            .iter()
            .zip(&y)
            .map(|(a, b)| *a != 0.0 || *b != 0.0)
            .collect();
        if !located.iter().any(|x| *x) {
            continue;
        }
        let mut out = vec![("x", x), ("y", y)];
        let z = scaled(headers, 40, 68);
        if z.iter().any(|v| *v != 0.0) {
            out.push(("z", z));
        }
        for (_, values) in &mut out {
            for (v, here) in values.iter_mut().zip(&located) {
                if !here {
                    *v = f64::NAN;
                }
            }
        }
        return out;
    }
    vec![]
}

fn found(file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
    let (traces, _) = traces(file)?;
    let headers = (0..traces.count)
        .map(|t| traces.header(file, t))
        .collect::<Result<Vec<_>>>()?;
    // every trace header's unsigned count (`_sample_count`); one smaller
    // than the binary header's (warned of) or any other raise in dascore
    if headers
        .iter()
        .any(|h| u64::from(h.get::<u16>(114)) != traces.samples)
    {
        return declined("a trace sample count other than the binary header's");
    }
    let first = &headers[0];
    let text = bytes::read(file, 0, TEXT)?;
    // a start relative to the first sample where the date is not valid
    let (start, relative) = match header_start(first)? {
        Ok(at) => (text_start(&text, at)?, false),
        Err(warning) => {
            ctx.warned
                .push((warning, "dascore.io.segy.utils._get_time_from_header"));
            (0, true)
        }
    };
    // an unsigned two-byte interval, in microseconds
    let dt = i64::from(first.get::<u16>(116)) * 1000;
    let times = (0..traces.samples as i64)
        .map(|i| start.checked_add(dt * i))
        .collect::<Option<Vec<i64>>>()
        .ok_or_else(|| Decline::new("times past the times held"))?;
    let time = build::labelled(
        &Column::times(times, crate::values::TimeTy::ns(relative)),
        None,
        ctx.limit,
    )?;
    let channel = build::labelled(
        &Column::i64s((0..traces.count as i64).collect()),
        None,
        ctx.limit,
    )?;
    let mut coords = vec![("time", None, time), ("channel", None, channel)];
    for (name, values) in positions(&headers) {
        let coord = build::labelled(&Column::f64s(values), None, ctx.limit)?;
        coords.push((name, Some("channel"), coord));
    }
    let coords = manager(coords, &["time", "channel"], ctx.limit)?;
    Ok(Found {
        patches: vec![Patch {
            coords,
            dtype: traces.format.dtype().to_string(),
            attrs: Payload {
                class: ("dascore.core.attrs", "PatchAttrs"),
                make: Make::Call,
                fields: text_attrs(&text),
                known: false,
            },
            source: Named::Nothing,
        }],
        ..Found::default()
    })
}

/// An IBM float's bits as an IEEE single's, as the trace library converts
/// them: the sign kept, the exponent rebased, the fraction normalized;
/// too large saturates and too small is zero.
fn ibm_to_ieee(u: u32) -> u32 {
    const IT: [u32; 8] = [
        0x2180_0000,
        0x2140_0000,
        0x2100_0000,
        0x2100_0000,
        0x20c0_0000,
        0x20c0_0000,
        0x20c0_0000,
        0x20c0_0000,
    ];
    const MT: [u32; 8] = [8, 4, 2, 2, 1, 1, 1, 1];
    let mantissa = u & 0x00ff_ffff;
    let ix = (mantissa >> 21) as usize;
    let exponent = (u & 0x7f00_0000).wrapping_sub(IT[ix]) << 1;
    let mut out = mantissa.wrapping_mul(MT[ix]).wrapping_add(exponent);
    let magnitude = u & 0x7fff_ffff;
    if magnitude > 0x611f_ffff {
        out = 0x7fff_ffff;
    }
    out |= u & 0x8000_0000;
    if magnitude < 0x2120_0000 { 0 } else { out }
}

/// Rows `t0..t0 + rows` of traces `c0..c0 + cols` placed into `out` as
/// native numbers, one trace a column: whole traces read `span` bytes at a
/// time where the window takes most of each, so the buffer stays bounded,
/// and otherwise each trace's window alone.
fn placed(
    file: &File,
    traces: &Traces,
    (t0, rows): (u64, u64),
    (c0, cols): (u64, u64),
    out: &mut [u8],
    span: u64,
) -> Result<()> {
    let item = traces.item as usize;
    let (size, length) = (traces.size(), rows as usize * item);
    let skip = (TRACE_HEADER + t0 * traces.item) as usize;
    let whole = 2 * length as u64 >= size;
    let per_read = if whole {
        (span / size).clamp(1, cols)
    } else {
        1
    };
    let src = bytes::Block::rows_of(rows as usize, 1);
    let dst = bytes::Block {
        row_stride: cols as usize,
        ..src
    };
    let mut held = Vec::new();
    for first in (0..cols).step_by(per_read as usize) {
        let n = per_read.min(cols - first) as usize;
        let (at, len) = match whole {
            true => (traces.at(c0 + first), n * size as usize),
            false => (traces.at(c0 + first) + skip as u64, length),
        };
        held.resize(len, 0);
        bytes::read_into(file, at, &mut held)?;
        for k in 0..n {
            let start = if whole { k * size as usize + skip } else { 0 };
            let column = &mut held[start..start + length];
            bytes::to_native(column, item, traces.order);
            if traces.format == Format::Ibm {
                for sample in column.as_chunks_mut::<4>().0 {
                    let bits = u32::from_ne_bytes(*sample);
                    sample.copy_from_slice(&ibm_to_ieee(bits).to_ne_bytes());
                }
            }
            let to = &mut out[(first as usize + k) * item..];
            bytes::place(column, src, to, dst, item)?;
        }
    }
    Ok(())
}

/// The SEG-Y kernel.
pub struct Segy;

pub static SEGY: Segy = Segy;

impl Kernel for Segy {
    fn name(&self) -> &'static str {
        "segy"
    }

    fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
        &[
            ("segy", "0.0"),
            ("segy", "0.100"),
            ("segy", "1.0"),
            ("segy", "2.0"),
            ("segy", "2.1"),
        ]
    }

    fn found(&self, file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
        found(file, ctx)
    }

    /// A window of (time, channel): each trace's samples in the window, as
    /// native numbers, one trace a column.
    fn read(
        &self,
        file: &File,
        _key: &str,
        windows: &[(u64, u64)],
        dtype: &CoordDType,
        out: &mut [u8],
    ) -> Result<()> {
        let (traces, _) = traces(file)?;
        if *dtype != CoordDType::native(traces.format.dtype()) {
            return declined("data of another dtype");
        }
        let &[(t0, t1), (c0, c1)] = windows else {
            return declined("windows of another rank");
        };
        if t0 > t1 || c0 > c1 || t1 > traces.samples || c1 > traces.count {
            return declined("a window past the traces");
        }
        let (rows, cols, item) = (t1 - t0, c1 - c0, traces.item as usize);
        if out.len() != (rows * cols) as usize * item {
            return declined("a buffer of another size");
        }
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        placed(file, &traces, (t0, rows), (c0, cols), out, SPAN)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ibm_floats() {
        // 1.0, -118.625 and 0.15625 in IBM's base-16 form
        assert_eq!(f32::from_bits(ibm_to_ieee(0x4110_0000)), 1.0);
        assert_eq!(f32::from_bits(ibm_to_ieee(0xC276_A000)), -118.625);
        assert_eq!(f32::from_bits(ibm_to_ieee(0x4028_0000)), 0.15625);
        assert_eq!(ibm_to_ieee(0), 0);
        // The saturation edge keeps its NaN payload, and the zero edge its sign.
        assert_eq!(ibm_to_ieee(0x611f_ffff), 0x7fff_fff8);
        assert_eq!(ibm_to_ieee(0x6120_0000), 0x7fff_ffff);
        assert_eq!(ibm_to_ieee(0xa120_0000), (-0.0f32).to_bits());
    }

    /// A big-endian IEEE file of `traces` traces of `samples` samples, the
    /// sample at (row, trace) holding `trace * 1000 + row`.
    fn made(dir: &crate::tempdir::Dir, traces: usize, samples: usize) -> File {
        let mut bytes = vec![0u8; TEXT + BINARY];
        bytes[TEXT + 20..TEXT + 22].copy_from_slice(&(samples as u16).to_be_bytes());
        bytes[TEXT + 24..TEXT + 26].copy_from_slice(&5u16.to_be_bytes());
        bytes[TEXT + 300] = 1;
        for t in 0..traces {
            bytes.extend([0u8; TRACE_HEADER as usize]);
            for r in 0..samples {
                bytes.extend(((t * 1000 + r) as f32).to_be_bytes());
            }
        }
        let path = dir.path().join("spans.sgy");
        std::fs::write(&path, bytes).unwrap();
        File::open(&path).unwrap().unwrap()
    }

    #[test]
    fn windows_read_across_spans() {
        let dir = crate::tempdir::Dir::new("segy-spans");
        let file = made(&dir, 7, 80);
        let (traces, _) = traces(&file).unwrap();
        let size = traces.size();
        // whole traces three a read (7 = 3 + 3 + 1), a majority window from
        // row 10, a narrow one read trace by trace, a majority window from
        // trace 2 a trace a read, and a span short of one trace
        for (rows, cols, span, whole) in [
            ((0, 80), (0, 7), 3 * size, true),
            ((10, 80), (0, 7), 3 * size, true),
            ((4, 6), (1, 6), 3 * size, false),
            ((5, 79), (2, 7), size, true),
            ((0, 80), (0, 7), 1, true),
            ((0, 80), (0, 7), 600, true),
        ] {
            let (n, m) = (rows.1 - rows.0, cols.1 - cols.0);
            assert_eq!(2 * n * traces.item >= size, whole, "the branch taken");
            let mut out = vec![0u8; (n * m * 4) as usize];
            let (result, largest) = crate::io::file::tests::max_read_size(|| {
                placed(&file, &traces, (rows.0, n), (cols.0, m), &mut out, span)
            });
            result.unwrap();
            // A whole trace may exceed the budget; a batch must not.
            assert!(largest as u64 <= span.max(size));
            let got: Vec<f32> = out
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_ne_bytes(b))
                .collect();
            let want: Vec<f32> = (rows.0..rows.1)
                .flat_map(|r| (cols.0..cols.1).map(move |t| (t * 1000 + r) as f32))
                .collect();
            assert_eq!(got, want, "rows {rows:?}, traces {cols:?}, span {span}");
        }
    }

    #[test]
    fn binary_headers_require_complete_plausible_fields() {
        let dir = crate::tempdir::Dir::new("segy-binary");
        let source = made(&dir, 0, 4);
        let original = std::fs::read(&source.path).unwrap();
        let path = dir.path().join("header.sgy");
        for size in [0, 7, 3599, 3600, 3601] {
            let mut bytes = original.clone();
            bytes.resize(size, 0);
            std::fs::write(&path, bytes).unwrap();
            let file = File::open(&path).unwrap().unwrap();
            assert_eq!(binary_header(&file).unwrap().is_some(), size >= 3600);
        }
        for (at, value) in [(20, 0u16), (24, 0), (24, 17), (300, 4 << 8), (302, 2)] {
            let mut bytes = original.clone();
            bytes[TEXT + at..TEXT + at + 2].copy_from_slice(&value.to_be_bytes());
            std::fs::write(&path, bytes).unwrap();
            let file = File::open(&path).unwrap().unwrap();
            assert!(
                binary_header(&file).unwrap().is_none(),
                "field {at}={value}"
            );
        }
    }

    #[test]
    fn binary_revisions_follow_the_detected_byte_order() {
        let dir = crate::tempdir::Dir::new("segy-revision");
        let source = made(&dir, 0, 4);
        let original = std::fs::read(&source.path).unwrap();
        let path = dir.path().join("revision.sgy");
        for (order, revision, version) in [
            (Order::Big, [0, 1], "0.1"),
            (Order::Big, [1, 0], "1.0"),
            (Order::Little, [0, 0], "0.0"),
            (Order::Little, [0, 1], "1.0"),
            (Order::Little, [0, 2], "2.0"),
            (Order::Little, [0, 3], "3.0"),
            (Order::Little, [1, 0], "1.0"),
            (Order::Little, [1, 2], "1.2"),
            (Order::Little, [0, 100], "0.100"),
        ] {
            let mut bytes = original.clone();
            for (at, value) in [(20, 4u16), (24, 5)] {
                let raw = match order {
                    Order::Big => value.to_be_bytes(),
                    Order::Little => value.to_le_bytes(),
                };
                bytes[TEXT + at..TEXT + at + 2].copy_from_slice(&raw);
            }
            bytes[TEXT + 300..TEXT + 302].copy_from_slice(&revision);
            std::fs::write(&path, bytes).unwrap();
            let file = File::open(&path).unwrap().unwrap();
            let binary = binary_header(&file).unwrap().unwrap();
            assert_eq!(binary.order, order);
            assert_eq!(binary.version, version);
        }
    }

    #[test]
    fn an_hdf5_signature_precedes_plausible_trace_header_bytes() {
        let dir = crate::tempdir::Dir::new("segy-signature");
        let source = made(&dir, 0, 4);
        let header = std::fs::read(&source.path).unwrap();
        let fixture = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/data/fuzz/unwritten.h5"
        );
        let mut bytes = std::fs::read(fixture).unwrap();
        assert!(bytes.len() < TEXT);
        bytes.resize(TEXT, 0);
        bytes.extend_from_slice(&header[TEXT..]);
        let path = dir.path().join("header.h5");
        std::fs::write(&path, bytes).unwrap();
        let file = File::open(&path).unwrap().unwrap();
        assert!(file.is_hdf5());
        assert!(binary_header(&file).unwrap().is_none());
    }

    #[test]
    fn extended_fields_are_interpreted_by_revision() {
        let dir = crate::tempdir::Dir::new("segy-extended");
        let source = made(&dir, 2, 4);
        let original = std::fs::read(&source.path).unwrap();
        let path = dir.path().join("extended.sgy");
        for (revision, samples, headers, accepted) in [
            (1, 100i32, 0i16, true),
            (2, 0, 0, true),
            (2, 100, 0, false),
            (1, 0, -1, false),
            (1, 0, 2, true),
        ] {
            let mut bytes = original.clone();
            if headers > 0 {
                bytes.splice(
                    TEXT + BINARY..TEXT + BINARY,
                    vec![b' '; TEXT * headers as usize],
                );
            }
            bytes[TEXT + 300] = revision;
            bytes[TEXT + 68..TEXT + 72].copy_from_slice(&samples.to_be_bytes());
            bytes[TEXT + 304..TEXT + 306].copy_from_slice(&headers.to_be_bytes());
            std::fs::write(&path, bytes).unwrap();
            let file = File::open(&path).unwrap().unwrap();
            let result = traces(&file);
            assert_eq!(
                result.is_ok(),
                accepted,
                "revision={revision}, extended samples={samples}, headers={headers}"
            );
            if accepted {
                assert_eq!(result.unwrap().0.count, 2);
            }
        }
        // A declared extended header must fit in the physical file.
        let mut bytes = original.clone();
        bytes[TEXT + 304..TEXT + 306].copy_from_slice(&2i16.to_be_bytes());
        std::fs::write(&path, bytes).unwrap();
        let file = File::open(&path).unwrap().unwrap();
        assert!(traces(&file).is_err());
        std::fs::write(&path, &original[..TEXT + BINARY]).unwrap();
        let file = File::open(&path).unwrap().unwrap();
        assert_eq!(traces(&file).err().unwrap().0, "no traces");
    }

    #[test]
    fn text_stamps() {
        let text = b"C13 GPS Time stamp: 2017/07/28 18:05:57.734000 (UTC)";
        let (date, clock) = (0..text.len()).find_map(|i| stamp_at(text, i)).unwrap();
        assert_eq!((date, clock), (&b"2017/07/28"[..], &b"18:05:57.734000"[..]));
        assert!(stamp_at(b"UTC Time stamp: 2017/07/28 18:05:57.", 0).is_none());
        for clock in ["18-05:57.734000", "x8:05:57.734000"] {
            let text = format!("GPS Time stamp: 2017/07/28 {clock}");
            assert!(stamp_at(text.as_bytes(), 0).is_none(), "{clock}");
        }
        assert_eq!(
            strain_rate("c14 amplitude values proportional to strainrate; SC= X11600 TO NM/M/S"),
            Some(Some("11600".into()))
        );
        assert_eq!(strain_rate("Proportional to strainrate."), Some(None));
        assert_eq!(strain_rate("strain"), None);
        for (scale, want) in [("1.25", Some("1.25")), ("1.", None), ("1x25", None)] {
            let text = format!("Proportional to strainrate; SC= X{scale} TO NM/M/S");
            assert_eq!(strain_rate(&text), Some(want.map(str::to_owned)));
        }
    }
}
