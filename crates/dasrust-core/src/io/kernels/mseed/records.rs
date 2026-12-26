//! A MiniSEED file's records as dascore's reader reads their headers
//! (`MS3Record.from_file(path, unpack_data=False)`, `_record_to_summary`),
//! parsed by EarthScope's port of libmseed: each record with samples, its
//! identity, timing and encoding and where it lies; and the samples of one.
//! Whatever pymseed would refuse, or the port might read otherwise than the
//! C library, declines the file.

use std::collections::BTreeSet;
use std::io::Read;

use libmseed::{
    ByteOrder, Encoding, FormatVersion, MsReader, NsTime, ParseFlags, Record, SampleType, Samples,
};

use crate::io::bytes::{self, Stored};
use crate::io::decline::{Decline, Result, declined};
use crate::io::file::File;
use crate::values::Frac;
use crate::values::text::pd_time;

/// What a record's samples decode to (`_record_dtype`, by its encoding).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Int,
    Float,
    Double,
    Text,
}

impl Kind {
    /// The kind an encoding's samples are, None for one the port decodes
    /// none of. dascore maps the gain-ranged ones to no dtype
    /// (`_ENCODING_DTYPE_MAP`).
    fn of(encoding: Encoding) -> Option<Kind> {
        encoding.sample_type().map(|samples| match samples {
            SampleType::Int32 => Kind::Int,
            SampleType::Float32 => Kind::Float,
            SampleType::Float64 => Kind::Double,
            SampleType::Text => Kind::Text,
        })
    }

    /// The `sample_type` code of its dtype.
    pub fn code(self) -> &'static str {
        match self {
            Kind::Int => "i",
            Kind::Float => "f",
            Kind::Double => "d",
            Kind::Text => "t",
        }
    }

    /// `str` of its numpy dtype.
    pub fn dtype(self) -> &'static str {
        match self {
            Kind::Int => "int32",
            Kind::Float => "float32",
            Kind::Double => "float64",
            Kind::Text => "|S1",
        }
    }

    /// The kind of a numpy dtype.
    pub fn of_dtype(dtype: &str) -> Option<Kind> {
        let kinds = [Kind::Int, Kind::Float, Kind::Double, Kind::Text];
        kinds.into_iter().find(|kind| kind.dtype() == dtype)
    }

    /// The bytes of one sample.
    pub fn size(self) -> usize {
        match self {
            Kind::Int | Kind::Float => 4,
            Kind::Double => 8,
            Kind::Text => 1,
        }
    }
}

/// One record's header as `_record_to_summary` reads it.
#[derive(Clone, Debug)]
pub struct Header {
    pub source_id: String,
    /// `_source_id_to_nslc`: the codes of the source id, the channel's as
    /// the id spells it, which `joined` makes the code it stands for.
    pub network: String,
    pub station: String,
    pub location: String,
    pub channel: String,
    /// The format version, 2 or 3.
    pub version: u8,
    pub start_ns: i64,
    /// The rate in Hz, as `msr3_sampratehz` gives it.
    pub rate: f64,
    pub stated: Stated,
    pub count: u64,
    pub kind: Kind,
    pub publication: u8,
    /// The record's length in bytes, and where it starts.
    pub length: usize,
    pub offset: u64,
}

/// Where a record lies, its samples, and where they start among its
/// segment's: what a read of a segment keeps of each of its records.
#[derive(Clone, Copy, Debug)]
pub struct Piece {
    pub offset: u64,
    pub length: usize,
    pub count: u64,
    pub at: u64,
}

impl Header {
    /// Its network, station, location and channel codes.
    pub fn codes(&self) -> [&str; 4] {
        [&self.network, &self.station, &self.location, &self.channel]
    }

    /// The record as its segment's first.
    pub fn piece(&self) -> Piece {
        Piece {
            offset: self.offset,
            length: self.length,
            count: self.count,
            at: 0,
        }
    }
}

/// A file's bytes from a place on, read in turn.
struct Stream<'a> {
    file: &'a File,
    at: u64,
}

impl Read for Stream<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let left = self.file.stat.size.saturating_sub(self.at);
        let len = buf.len().min(usize::try_from(left).unwrap_or(usize::MAX));
        self.file.read_at(&mut buf[..len], self.at)?;
        self.at += len as u64;
        Ok(len)
    }
}

fn refused(e: libmseed::Error) -> Decline {
    Decline::new(e.to_string())
}

/// The sources whose records hold samples that are not read, by their ids:
/// at 0 Hz, which have no times, and in an encoding nothing here decodes;
/// and the bytes of a last record that is not whole.
#[derive(Default)]
pub struct LeftOut {
    unfinished: u64,
    unrated: BTreeSet<String>,
    unread: BTreeSet<(String, Encoding)>,
}

impl LeftOut {
    /// Whether the file ends in a record that is not whole.
    pub fn unfinished(&self) -> bool {
        self.unfinished > 0
    }

    /// Whether samples were left out for their encoding.
    pub fn encoded(&self) -> bool {
        !self.unread.is_empty()
    }

    /// What was left out, and why, naming the traces: a sentence for each
    /// cause.
    pub fn told(&self) -> Vec<String> {
        let named = |id: &String| label(id, codes(id).each_ref().map(String::as_str));
        let unrated: Vec<_> = self.unrated.iter().map(named).collect();
        let unread = self.unread.iter().map(|(id, encoding)| {
            let (id, number) = (named(id), encoding.0);
            match encoding.description() {
                "Unknown" => format!("{id} (encoding {number})"),
                known => format!("{id} (encoding {number}, {known})"),
            }
        });
        let causes = [
            ("records at 0 Hz, whose samples have no times,", unrated),
            ("samples in an encoding that is not read", unread.collect()),
        ];
        (causes.into_iter().filter(|(_, traces)| !traces.is_empty()))
            .map(|(what, traces)| format!("{what} are left out: {}", traces.join(", ")))
            .chain(self.unfinished().then(|| {
                format!(
                    "the last {} bytes are left out: they are not a whole record, as where a \
                     file is being written",
                    self.unfinished
                )
            }))
            .collect()
    }
}

/// The headers of a file's records holding samples, in file order, and what
/// of it is left out; declined where pymseed raises reading the file whole
/// (bytes not a record, a bad CRC), or where a record is one the engine
/// leaves to dascore; but a last record cut short is left out, as a file that
/// is being written has one: an end shorter than the longest record.
pub fn scan(file: &File) -> Result<(Vec<Header>, LeftOut)> {
    let stream = Stream { file, at: 0 };
    let mut reader = MsReader::new(stream, ParseFlags::VALIDATE_CRC);
    let (mut out, mut left_out) = (vec![], LeftOut::default());
    let mut longest = 0;
    while let Some(record) = reader.next_record().map_err(refused)? {
        longest = longest.max(reader.position() - reader.last_record_offset());
        // (one stating no encoding is of a length found by probing, which may
        // reach over the records after it: `header` declines it)
        match record.encoding.filter(|_| record.sample_count > 0) {
            Some(_) if record.sample_rate_hz() == 0.0 => {
                left_out.unrated.insert(record.sid.clone());
            }
            Some(encoding) if Kind::of(encoding).is_none() => {
                left_out.unread.insert((record.sid.clone(), encoding));
            }
            _ => out.extend(header(&record, reader.last_record_offset())?),
        }
    }
    // the port ends quietly at bytes too few for a record, which pymseed
    // raises on
    left_out.unfinished = file.stat.size - reader.position();
    if left_out.unfinished > longest {
        return declined("bytes past the last record");
    }
    Ok((out, left_out))
}

/// A record's header, None where it holds no samples (which dascore
/// leaves out); declined where dascore raises on it, or the port may read
/// it otherwise than the C library: a source id not plain ASCII, a
/// version 2 record without a blockette 1000 (its length then found by
/// probing, its encoding unstated).
pub fn header(record: &Record, offset: u64) -> Result<Option<Header>> {
    let version = match record.format_version {
        Some(FormatVersion::V2) => 2,
        Some(FormatVersion::V3) => 3,
        None => return declined("a record of no format version"),
    };
    let raw = record
        .raw()
        .ok_or_else(|| Decline::new("a record not kept"))?;
    let plain = |b: &[u8]| b.iter().all(|c| c.is_ascii() && *c != 0);
    let codes_plain = match version {
        2 => raw.get(8..20).is_some_and(|codes| codes.is_ascii()),
        _ => plain(record.sid.as_bytes()),
    };
    if !codes_plain {
        return declined("a source id not plain ASCII");
    }
    let Some(encoding) = record.encoding else {
        return declined("a version 2 record without a blockette 1000");
    };
    // the C library refuses these starts, on records of no samples too
    let (year, stamped) = match version {
        2 => btime(raw, record.header_byte_order())?,
        _ => {
            let year = raw
                .get(8..10)
                .ok_or_else(|| Decline::new("a record cut short"))?;
            (
                u16::from_le_bytes([year[0], year[1]]),
                record.start_time.as_nanos(),
            )
        }
    };
    if year < FIRST_YEAR || stamped == NSTERROR {
        return declined("a start the C library refuses");
    }
    if record.sample_count == 0 {
        return Ok(None);
    }
    let Some(kind) = Kind::of(encoding) else {
        return declined("samples of an encoding that is not read");
    };
    let rate = record.sample_rate_hz();
    if !(rate.is_finite() && rate > 0.0) {
        return declined("a rate dascore cannot step by");
    }
    let stated = match version {
        2 => match ratio(raw, record.header_byte_order(), rate) {
            Some(ratio) => Stated::Ratio(ratio),
            None if f64::from(rate as f32) == rate => Stated::Hz(Stored::Single(rate as f32)),
            None => Stated::Hz(Stored::Double(rate)),
        },
        _ if record.sample_rate < 0.0 => Stated::Period(-record.sample_rate),
        _ => Stated::Hz(Stored::Double(rate)),
    };
    let start_ns = record.start_time.as_nanos();
    if start_ns == i64::MIN {
        return declined("a start that is NaT");
    }
    let length = record
        .reclen
        .ok_or_else(|| Decline::new("a record of no length"))?;
    let [network, station, location, channel] = codes(&record.sid);
    Ok(Some(Header {
        source_id: record.sid.clone(),
        network,
        station,
        location,
        channel,
        version,
        start_ns,
        rate,
        stated,
        count: record.sample_count,
        kind,
        publication: record.pub_version,
        length,
        offset,
    }))
}

/// How a record states its rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stated {
    /// By the factor and multiplier of version 2, in Hz.
    Ratio(Frac),
    /// In Hz, in the single precision of a blockette 100 or the double of
    /// version 3.
    Hz(Stored),
    /// By its period in seconds, as version 3 has it below 1 Hz.
    Period(f64),
}

impl Stated {
    /// The rate in Hz: the fraction stated, or the one the float stands
    /// for (1/3 for 0.3333333333333333), else its decimal.
    pub fn hz(self) -> Result<Frac> {
        match self {
            Stated::Ratio(hz) => Ok(hz),
            Stated::Hz(rate) => rate.exact(),
            Stated::Period(seconds) => {
                let period = Stored::Double(seconds);
                // the C library works it out of the rate: 48.99999999999999
                // s is 1/49 Hz
                if period.simple()?.is_none()
                    && let Some(hz) = Stored::Double(1.0 / seconds).simple()?
                {
                    return Ok(hz);
                }
                period.exact().map(Frac::recip)
            }
        }
    }
}

/// The rate a version 2 record's factor and multiplier make: each a rate
/// in Hz, or where negative a period in seconds. None where `rate`, the
/// record's, is another, as a blockette 100 states it in single precision.
fn ratio(raw: &[u8], order: ByteOrder, rate: f64) -> Option<Frac> {
    let part = |at: usize| {
        let x = i128::from(u16_of(raw.get(at..at + 2)?, order) as i16);
        match x.signum() {
            1 => Some(Frac::int(x)),
            -1 => Some(Frac::new(1, -x)),
            _ => None,
        }
    };
    let (factor, multiplier) = (part(32)?, part(34)?);
    let exact = Frac::new(factor.num * multiplier.num, factor.den * multiplier.den);
    (exact.to_f64() as f32 == rate as f32).then_some(exact)
}

/// The C library's first year, checked as the header states it, before a
/// second 60 or the like carries it on; the port's is 1677.
const FIRST_YEAR: u16 = 1678;

/// 1902-001T00:00:00, the C library's error value of a time (`NSTERROR`),
/// which it refuses as a record's start.
const NSTERROR: i64 = -2_145_916_800_000_000_000;

fn u16_of(b: &[u8], order: ByteOrder) -> u16 {
    match order {
        ByteOrder::Big => u16::from_be_bytes([b[0], b[1]]),
        ByteOrder::Little => u16::from_le_bytes([b[0], b[1]]),
    }
}

/// A version 2 record's start as its fixed header states it, before any
/// time correction or blockette 1001 (where the C library checks it): its
/// year, and the time.
fn btime(raw: &[u8], order: ByteOrder) -> Result<(u16, i64)> {
    let b = raw
        .get(20..30)
        .ok_or_else(|| Decline::new("a record cut short"))?;
    let fract = u32::from(u16_of(&b[8..], order)) * 100_000;
    let (year, day) = (u16_of(b, order), u16_of(&b[2..], order).into());
    let (hour, minute, second) = (b[4].into(), b[5].into(), b[6].into());
    NsTime::from_ordinal(year.into(), day, hour, minute, second, fract)
        .map(|time| (year, time.as_nanos()))
        .map_err(|_| Decline::new("a start of no time"))
}

/// A source id's network, station, location and channel codes, as a read
/// names them.
pub fn codes(sid: &str) -> [String; 4] {
    let [network, station, location, channel] = spelled(sid);
    [network, station, location, joined(&channel)]
}

/// The channel code of up to three characters that a source id's band,
/// source and subsource spell, as `H_Z_` spells `HZ`; else as the id spells
/// it. One character, or none, after a missing one (`H__Z`) is no such
/// code's, so no two ids of one station have one code.
pub fn joined(channel: &str) -> String {
    let code = channel.replace('_', "");
    match code.chars().count() < 4 && spelling(&code) == channel {
        true => code,
        false => channel.to_string(),
    }
}

/// A channel code as a source id spells it: of up to three characters, its
/// band, source and subsource, those it lacks empty.
fn spelling(channel: &str) -> String {
    let mut parts = channel.chars();
    match [parts.next(), parts.next(), parts.next(), parts.next()] {
        [band, source, sub, None] => [band, source, sub]
            .map(|part| part.map(String::from).unwrap_or_default())
            .join("_"),
        _ => channel.to_string(),
    }
}

/// `_source_id_to_nslc`: a source id's codes as pymseed gives them, one
/// that is no FDSN id its station.
pub fn spelled(sid: &str) -> [String; 4] {
    // no id outside ASCII is one, and codes are cut by the byte
    let fdsn = sid.is_ascii().then(|| nslc(sid)).flatten();
    fdsn.unwrap_or_else(|| {
        let none = String::new;
        [none(), sid.to_string(), none(), none()]
    })
}

/// The label of a trace by its network, station, location and channel codes,
/// `NET.STA.LOC.CHA`, which no other codes give. The location may hold dots;
/// in another code a dot would let two traces share a label, so it is
/// written as %2E.
pub fn seed_id([network, station, location, channel]: [&str; 4]) -> String {
    let [net, sta, cha] = [network, station, channel].map(escaped);
    format!("{net}.{sta}.{location}.{cha}")
}

/// `_seed_id`: the label of a source read, by its id and codes. An id that is
/// no FDSN one has no codes to join, and is its own label.
pub(super) fn label(source_id: &str, codes: [&str; 4]) -> String {
    match codes[1] == source_id {
        true => escaped(source_id),
        false => seed_id(codes),
    }
}

/// A code as a label holds it, where dots part the codes.
fn escaped(code: &str) -> String {
    code.replace('%', "%25").replace('.', "%2E")
}

/// The FDSN source id of a network, station, location and channel code, a
/// channel of up to three characters its band, source and subsource.
pub fn source_id([network, station, location, channel]: [&str; 4]) -> String {
    let channel = spelling(channel);
    format!("FDSN:{network}_{station}_{location}_{channel}")
}

/// The longest code `pymseed.sourceid2nslc` returns, its buffers' size
/// less the terminator.
const CODE: usize = 15;

/// `pymseed.sourceid2nslc` of an ASCII source id, None where it raises:
/// `FDSN:` and namespaces, five delimiters, each code cut to 15 bytes, an
/// extended channel of three one-byte parts made a SEED channel.
fn nslc(sid: &str) -> Option<[String; 4]> {
    if !sid.starts_with("FDSN:") {
        return None;
    }
    let id = &sid[sid.rfind(':')? + 1..];
    if id.matches('_').count() != 5 {
        return None;
    }
    let mut parts = id.splitn(4, '_');
    let mut code = || parts.next().unwrap_or_default().to_string();
    let (network, station, location, extended) = (code(), code(), code(), code());
    let channel = match extended.as_bytes() {
        [band, b'_', source, b'_', sub] => String::from_utf8_lossy(&[*band, *source, *sub]).into(),
        _ => extended,
    };
    Some([network, station, location, channel].map(|c| c[..c.len().min(CODE)].to_string()))
}

/// The samples of a record a scan found (`unpacked`); one it declines is
/// named by its place in the file and the start its header states.
pub fn samples(file: &File, piece: &Piece, kind: Kind) -> Result<Samples> {
    let raw = bytes::read(file, piece.offset, piece.length)?;
    unpacked(&raw, piece, kind).map_err(|why| {
        let starts = Record::parse(&raw, ParseFlags::empty()).map_or(String::new(), |record| {
            format!(" of {}", pd_time(record.start_time.as_nanos(), false))
        });
        Decline::new(format!(
            "the record{starts} at byte {}: {}",
            piece.offset, why.0
        ))
    })
}

/// A record's samples, decoded; declined where pymseed would decode none or
/// others than its header states (`kind`, its segment's).
fn unpacked(raw: &[u8], piece: &Piece, kind: Kind) -> Result<Samples> {
    let flags = ParseFlags::VALIDATE_CRC | ParseFlags::UNPACK_DATA;
    let record = Record::parse(raw, flags).map_err(refused)?;
    let samples = record
        .samples
        .ok_or_else(|| Decline::new("a record of no samples"))?;
    let decoded = match &samples {
        Samples::Int32(_) => Kind::Int,
        Samples::Float32(_) => Kind::Float,
        Samples::Float64(_) => Kind::Double,
        Samples::Text(_) => Kind::Text,
    };
    if record.sample_count != piece.count || samples.len() as u64 != piece.count || decoded != kind
    {
        return declined("a record decoded otherwise than scanned");
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_ids_split_as_pymseed_splits_them() {
        let codes = |sid| nslc(sid).map(|c| c.join("|"));
        for (sid, want) in [
            ("FDSN:XX_STA_00_H_S_F", Some("XX|STA|00|HSF")),
            ("FDSN:XX_STA__H_S_F", Some("XX|STA||HSF")),
            ("FDSN:A:B:XX_STA_00_H_S_F", Some("XX|STA|00|HSF")),
            ("FDSN:XX_STA_00_HH_SS_FF", Some("XX|STA|00|HH_SS_FF")),
            ("FDSN:XX_STA_00___", Some("XX|STA|00|__")),
            ("FDSN:XX_STA_0_0_H_S", Some("XX|STA|0|0HS")),
            ("FDSN:_____", Some("|||__")),
            (
                "FDSN:XX_ABCDEFGHIJKLMNOP_00_H_S_F",
                Some("XX|ABCDEFGHIJKLMNO|00|HSF"),
            ),
            (
                "FDSN:XX_STA_00_ABCDEFGHIJKLM_N_O",
                Some("XX|STA|00|ABCDEFGHIJKLM_N"),
            ),
            ("FDSN:XX_STA_00_HSF", None),
            ("fdsn:XX_STA_00_H_S_F", None),
            ("XX.STA.00.HSF", None),
            ("FDSN:", None),
        ] {
            assert_eq!(codes(sid).as_deref(), want, "{sid}");
        }
    }

    #[test]
    fn short_channels_are_joined() {
        for (spelled, want) in [
            ("H_Z_", "HZ"),
            ("Z__", "Z"),
            ("H__Z", "H__Z"),
            ("_H_Z", "_H_Z"),
            ("__Z", "__Z"),
            ("__", ""),
            ("HHZ", "HHZ"),
            ("HH_S_F", "HH_S_F"),
            ("", ""),
        ] {
            assert_eq!(joined(spelled), want);
        }
        assert_eq!(codes("FDSN:XX_STA_00_H_Z_"), ["XX", "STA", "00", "HZ"]);
        assert_eq!(codes("FDSN:XX_STA_00_HZ")[1], "FDSN:XX_STA_00_HZ");
    }

    #[test]
    fn no_two_sources_share_a_label() {
        for (sid, want) in [
            ("FDSN:XX_STA_00_H_H_Z", "XX.STA.00.HHZ"),
            ("FDSN:XX_STA__H_Z_", "XX.STA..HZ"),
            ("FDSN:_____", "..."),
            ("FDSN:XX_A.B_0.0_H_H_Z", "XX.A%2EB.0.0.HHZ"),
            ("FDSN:XX_A%2EB_00_HH_S_F", "XX.A%252EB.00.HH_S_F"),
            ("my-sensor", "my-sensor"),
            ("my.sensor", "my%2Esensor"),
        ] {
            let codes = codes(sid);
            assert_eq!(label(sid, codes.each_ref().map(String::as_str)), want);
        }
        // of codes alone, blank ones too
        assert_eq!(seed_id(["XX", "A.B", "0.0", "HHZ"]), "XX.A%2EB.0.0.HHZ");
        assert_eq!(seed_id(["XX", "", "", "HHZ"]), "XX...HHZ");
        assert_eq!(seed_id([""; 4]), "...");
    }
}
