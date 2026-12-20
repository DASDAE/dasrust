//! MiniSEED written: the records of one source's contiguous samples,
//! packed by EarthScope's port of libmseed, each read back by this
//! kernel's own reader before it goes out, so that what is written reads
//! as it was given.
//!
//! Each record is packed on its own, its start the patch's label of its
//! first sample. The port's packer would count a record's start from the
//! first one's and take off the leap seconds between them, which the
//! reader does not put back. A record that runs through a leap second is
//! left whole, as a recorder's is: cut there, one read would be written as
//! another.

use std::borrow::Cow;
use std::collections::HashMap;
use std::io::Write;

use libmseed::{Encoding, FormatVersion, NsTime, PackOptions, ParseFlags, Record, Samples};

use super::Parsed;
use super::records;
use super::traces::{Runs, Segment};
use crate::io::decline::Decline;
use crate::io::write::{Codes, Result, Room, Times, Unwritten, check_read, refused};
use crate::values::Frac;
use crate::values::text::pd_time;
use crate::values::tolerance::NS_PER_S;

/// How integers are encoded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Coding {
    /// Steim-2 where every difference between samples fits its 30 bits,
    /// else 32-bit integers.
    #[default]
    Auto,
    Steim1,
    Steim2,
    /// 32-bit integers, not compressed.
    Int32,
}

/// How a file's records are laid out.
#[derive(Clone, Debug)]
pub struct Layout {
    /// The format version, 2 or 3.
    pub version: u8,
    pub coding: Coding,
    /// The longest record, in bytes; every record's length in version 2.
    pub record_length: usize,
    /// Whether traces that touch to half a step, not a hundredth, are
    /// written, though read back as one.
    pub round_times: bool,
}

/// A trace's samples, of a type miniSEED holds.
pub enum Numbers<'a> {
    Int(Cow<'a, [i32]>),
    Float(Cow<'a, [f32]>),
    Double(Cow<'a, [f64]>),
}

/// One source's contiguous samples.
pub struct Trace<'a> {
    pub source_id: &'a str,
    pub publication: u8,
    /// The rate in Hz its recorder stated, where that is known.
    pub rate: Option<f64>,
    pub times: &'a Times<'a>,
    pub samples: &'a Numbers<'a>,
}

/// The shortest record written: a header and a Steim frame fit it.
const SHORTEST: usize = 256;
/// The longest record the C library reads, in version 2 and in version 3.
const LONGEST: [usize; 2] = [1 << 17, 10 << 20];
/// The longest source id the C library reads, in bytes.
const SOURCE_ID: usize = libmseed::sid::SIDLEN - 1;
/// The most characters of version 2's network, station, location and
/// channel codes.
const CODES: [usize; 4] = [2, 5, 2, 3];
/// Where version 2 holds the channel code.
const CHANNEL: std::ops::Range<usize> = 15..18;
/// The samples of a Steim frame of 64 bytes at the most.
const FRAME: usize = 105;
/// 1900, the first year the readers take for version 2, in nanoseconds
/// since the epoch.
const FIRST: i64 = -2_208_988_800_000_000_000;
/// Nanoseconds in version 2's unit of time.
const MICRO: i64 = 1000;
/// The most the rate a recorder stated is off that of the labels, as a part
/// of it, for the records to state it: no clock drifts as far, so labels
/// further off were made otherwise, as by a decimation.
const DRIFTS: f64 = 1e-3;

impl From<libmseed::Error> for Unwritten {
    fn from(error: libmseed::Error) -> Unwritten {
        match error {
            libmseed::Error::Io(e) => Unwritten::Io(e),
            e => Unwritten::Refused(e.to_string()),
        }
    }
}

impl Layout {
    /// Refuse a version or a record length there is not.
    pub fn check(&self) -> Result<()> {
        let length = self.record_length;
        let longest = match self.version {
            2 => LONGEST[0],
            3 => LONGEST[1],
            v => return refused(format!("there is no version {v} to write, only 2 and 3")),
        };
        if !(SHORTEST..=longest).contains(&length) {
            return refused(format!(
                "a record_length of {length} bytes is not from {SHORTEST} to {longest}"
            ));
        }
        if self.version == 2 && !length.is_power_of_two() {
            return refused(format!(
                "a record_length of {length} bytes is not a power of two, as version 2's are"
            ));
        }
        Ok(())
    }

    /// The publication version version 2 holds as a quality, refused where
    /// it has none for it.
    fn publication(&self, publication: u8) -> Result<()> {
        if self.version == 2 && !(1..=4).contains(&publication) {
            return refused(format!(
                "version 2 has no quality for its publication version {publication}, only for 1 \
                 to 4 (R, D, Q, M); version 3 holds it, or set publication_version"
            ));
        }
        Ok(())
    }
}

/// The source id a trace of these codes is written under, refused where
/// the codes would not be read back from it as they are, or the version
/// does not hold them.
pub fn source_id(codes: &Codes, version: u8) -> Result<String> {
    // a channel spelled as an id spells it, `H_Z_`, is the code it spells
    let mut codes = codes.clone();
    codes.codes[3] = codes.codes[3].take().map(|c| records::joined(&c));
    let sid = match &codes.source_id {
        Some(sid) => sid.clone(),
        None => made(&codes)?,
    };
    if sid.len() > SOURCE_ID {
        return refused(format!(
            "its source id {sid:?} has {} characters, where {SOURCE_ID} are read at most",
            sid.len()
        ));
    }
    if !sid.bytes().all(|b| b.is_ascii_graphic()) || sid.is_empty() {
        return refused(format!(
            "its source id {sid:?} is not plain ASCII without spaces"
        ));
    }
    let read = records::codes(&sid);
    for ((name, stated), read) in codes.each().zip(&read) {
        if let Some(stated) = stated.filter(|s| s != read) {
            let way = match codes.source_id {
                Some(_) => "; change the source_id with the codes, or drop it",
                None => "",
            };
            return refused(format!(
                "its {name} {stated:?} would be read back as {read:?} from the source id \
                 {sid:?}{way}"
            ));
        }
    }
    if version == 2 {
        held_by_two(&sid, &read)?;
    }
    Ok(sid)
}

/// The source id codes make, refused where they would not be told apart in
/// it.
fn made(codes: &Codes) -> Result<String> {
    let held = codes.plain();
    let [.., channel] = held;
    for (name, code) in Codes::NAMES.iter().zip(&held[..3]) {
        if code.contains(['_', ':']) {
            return refused(format!(
                "its {name} {code:?} holds an underscore or a colon, where a source id is taken \
                 apart"
            ));
        }
    }
    if codes.codes[3].is_none() {
        return refused(
            "nothing names its channel: miniSEED needs a channel code, as a text coordinate \
             along seed_id or as an attr, beside network, station and location",
        );
    }
    let parts = match channel.chars().count() {
        0..=3 => 0,
        _ => 2,
    };
    if channel.matches('_').count() != parts || channel.contains(':') {
        return refused(format!(
            "its channel {channel:?} is neither up to three characters other than _ and :, \
             nor band_source_subsource codes"
        ));
    }
    Ok(records::source_id(held))
}

/// Refuse codes longer than version 2's fields, and a source id that is
/// not the one they make, which is the one read back.
fn held_by_two(sid: &str, read: &[String; 4]) -> Result<()> {
    for ((name, code), most) in Codes::NAMES.iter().zip(read).zip(CODES) {
        if code.len() > most {
            return refused(format!(
                "version 2 holds {most} characters of {name}, not {code:?}; version 3 holds it"
            ));
        }
    }
    if records::source_id(read.each_ref().map(String::as_str)) != sid {
        return refused(format!(
            "version 2 holds the codes of its source id {sid:?}, not the id; version 3 holds it"
        ));
    }
    Ok(())
}

/// The first sample that differs from the one before by what the encoding
/// does not hold.
fn jump(samples: &[i32], held: std::ops::RangeInclusive<i64>) -> Option<usize> {
    let step = |pair: &[i32]| i64::from(pair[1]) - i64::from(pair[0]);
    let at = samples.windows(2).position(|p| !held.contains(&step(p)));
    at.map(|at| at + 1)
}

/// The encoding of a trace's samples, one for the whole of it, as records
/// of two encodings are read as two traces.
fn encoding(samples: &Numbers<'_>, coding: Coding) -> Result<Encoding> {
    let samples = match samples {
        Numbers::Float(_) => return Ok(Encoding::FLOAT32),
        Numbers::Double(_) => return Ok(Encoding::FLOAT64),
        Numbers::Int(v) => v,
    };
    let (encoding, bits) = match coding {
        Coding::Int32 => return Ok(Encoding::INT32),
        Coding::Steim1 => (Encoding::STEIM1, 32),
        Coding::Auto | Coding::Steim2 => (Encoding::STEIM2, 30),
    };
    let held = -(1i64 << (bits - 1))..=(1i64 << (bits - 1)) - 1;
    match jump(samples, held) {
        None => Ok(encoding),
        Some(_) if coding == Coding::Auto => Ok(Encoding::INT32),
        Some(at) => refused(format!(
            "sample {at} differs from the one before by {}, past the {bits} bits of {coding:?}; \
             the encoding Int32 holds it, as Auto finds",
            i64::from(samples[at]) - i64::from(samples[at - 1])
        )),
    }
}

impl Numbers<'_> {
    fn len(&self) -> usize {
        match self {
            Numbers::Int(v) => v.len(),
            Numbers::Float(v) => v.len(),
            Numbers::Double(v) => v.len(),
        }
    }

    /// The samples `from..to`, as the port packs them.
    fn part(&self, from: usize, to: usize) -> Samples {
        match self {
            Numbers::Int(v) => Samples::Int32(v[from..to].to_vec()),
            Numbers::Float(v) => Samples::Float32(v[from..to].to_vec()),
            Numbers::Double(v) => Samples::Float64(v[from..to].to_vec()),
        }
    }

    /// At least as many samples as a record of this length holds.
    fn most(&self, length: usize) -> usize {
        match self {
            Numbers::Int(_) => length / 64 * FRAME,
            Numbers::Float(_) => length / 4,
            Numbers::Double(_) => length / 8,
        }
    }
}

/// The stretches of records a file was written of, as it is read.
#[derive(Default)]
pub struct Stretches {
    read: Runs,
    /// Each stretch as it was to be written, in the file's order.
    made: Vec<Made>,
    /// The last stretch written of each source.
    last: HashMap<String, Last>,
    /// The file's bytes so far.
    written: u64,
}

/// What a stretch that goes on from a source's last one needs of it: when
/// it ends, its step in seconds, and the rate its records state with the
/// room that leaves them.
struct Last {
    end: f64,
    step: Frac,
    stated: (f64, Room),
}

impl Stretches {
    /// The rate in Hz a trace's records state, and how far off their times
    /// that may put its samples: the rate its recorder stated, where the
    /// labels drift from it as a clock does, else that of the labels. A
    /// trace that goes on from another of its source states what that one
    /// does, or where their steps differ its own, which the reader joins no
    /// more than it would one step fit both.
    fn rate(&self, trace: &Trace<'_>, first: i64) -> (f64, Room) {
        let step = trace.times.step;
        let own = (step.recip().to_f64(), Room::Near);
        if let Some(last) = self.last.get(trace.source_id)
            && (first as f64 - last.end).abs() < Room::Half.of(step)
        {
            return match last.step == step {
                true => last.stated,
                false => own,
            };
        }
        match trace.rate {
            Some(rate) if rate != own.0 && (rate / own.0 - 1.0).abs() < DRIFTS => {
                (rate, Room::Drift)
            }
            _ => own,
        }
    }
}

/// Where a stretch lies in its file, the time of its first sample as its
/// trace has it, its samples and the step in seconds of its trace.
struct Made {
    offset: u64,
    start: i64,
    count: u64,
    step: Frac,
}

impl Stretches {
    /// Refuse a file that would not be read: the reader joins the stretches
    /// of a source that follow each other, whichever trace they came of,
    /// and needs a grid for the times of each joined. Refused too where a
    /// stretch, joined to the one before it, lies off the times it has
    /// (`on_grid`).
    pub fn check(self, layout: &Layout) -> Result<()> {
        let parsed =
            self.read.joined().and_then(Parsed::from).map_err(|e| {
                Unwritten::Refused(format!("its file would not be read back: {}", e.0))
            })?;
        let read = (parsed.groups.iter())
            .flat_map(|g| g.rows.iter().map(|&row| (&parsed.segments[row], g.step)));
        for (read, step) in read {
            on_grid((read, step), &self.made, layout.round_times)?;
            check_read(read.first.start_ns, step, read.count as usize, false).map_err(
                |e| match e {
                    Unwritten::Refused(why) => {
                        Unwritten::Refused(format!("{}: {why}", read.first.source_id))
                    }
                    io => io,
                },
            )?;
        }
        Ok(())
    }
}

/// Refuse stretches read back as one segment where one starts further off
/// the end of the one before it than a sample may be (`room`), or where the
/// segment, its samples counted by `step`, puts one further off its time
/// than that and the fifth of a step the reader leaves a drifting clock;
/// where times are rounded, than half a step in either case.
fn on_grid((read, step): (&Segment, Frac), made: &[Made], rounded: bool) -> Result<()> {
    let past = || Unwritten::Refused("a duration past the fractions held".into());
    let ns = |step: Frac| step.checked_mul(Frac::int(NS_PER_S)).ok_or_else(past);
    let step = ns(step)?;
    let mut before: Option<&Made> = None;
    for record in &read.records {
        let Ok(k) = made.binary_search_by_key(&record.offset, |x| x.offset) else {
            continue;
        };
        let stretch = &made[k];
        let room = Room::asked(rounded).of(stretch.step);
        let most = match rounded {
            true => room,
            false => step.to_f64() / 5.0 + room,
        };
        let due = step.checked_mul(Frac::int(record.at.into()));
        let due = due.ok_or_else(past)?;
        let off = i128::from(stretch.start) - i128::from(read.first.start_ns) - due.floor();
        // its last sample is as much further off as the step read is longer
        // than its own; that label is rounded as well
        let longer = step.checked_sub(ns(stretch.step)?).ok_or_else(past)?;
        let last = off as f64 - longer.to_f64() * (stretch.count - 1) as f64;
        let off = match last.abs() >= most + 1.0 {
            true => last,
            false => off as f64,
        };
        let gap = match before.replace(stretch) {
            Some(before) => {
                let lasts = ns(before.step)?.to_f64() * before.count as f64;
                (i128::from(stretch.start) - i128::from(before.start)) as f64 - lasts
            }
            None => 0.0,
        };
        let wrong = [(off, most), (gap, room + 1.0)];
        if let Some((off, _)) = wrong.into_iter().find(|(off, most)| off.abs() > *most) {
            return refused(format!(
                "{}: its samples from {} on and others of the source within half a step of them \
                 would be read back in one patch, {off:.0} ns off their times; round_times takes \
                 up to half a step, or write the patches to files of their own",
                read.first.source_id,
                pd_time(stretch.start, false),
            ));
        }
    }
    Ok(())
}

/// A trace's records written in order, its stretches added to the file's;
/// refused where the version does not hold its codes, its publication
/// version, its samples as encoded, or a start within half a step.
pub fn write(
    trace: &Trace<'_>,
    layout: &Layout,
    file: &mut Stretches,
    out: &mut dyn Write,
) -> Result<()> {
    layout.check()?;
    layout.publication(trace.publication)?;
    let (samples, times) = (trace.samples, trace.times);
    if times.relative {
        return refused("its times count from a reference unknown, where miniSEED holds dates");
    }
    if samples.len() != times.count {
        return refused("its times are not as many as its samples");
    }
    let first = times.at(0)?;
    if layout.version == 2 && first < FIRST {
        return refused(format!(
            "its first sample is at {}, before 1900, the first year version 2 is read with; \
             version 3 holds it",
            times.shown(first)
        ));
    }
    let encoding = encoding(samples, layout.coding)?;
    let (source_id, channel) = packed_under(trace.source_id, layout.version);
    let mut packing = Packing {
        trace,
        layout,
        source_id,
        channel,
        stated: file.rate(trace, first),
        read: None,
    };
    let (most, last) = packing.most(encoding)?;
    let mut at = 0;
    while at < times.count {
        // the reader fits the step to where the last record ends
        let until = match times.count - at <= last {
            true => times.count,
            false => (at + most).min(times.count - last),
        };
        let (mut raw, mut took) = packing.pack(at, until, encoding)?;
        let ends = at + took;
        if layout.version == 2 && ends < times.count {
            let short = packing.whole_micros(at, ends)?;
            if short < ends {
                (raw, took) = packing.pack(at, short, encoding)?;
            }
        }
        packing.check(&raw, file.written, at, took)?;
        out.write_all(&raw)?;
        file.written += raw.len() as u64;
        at += took;
    }
    let ends = times.at(times.count - 1)? as f64 + times.step.to_f64() * NS_PER_S as f64;
    let last = Last {
        end: ends,
        step: times.step,
        stated: packing.stated,
    };
    file.last.insert(trace.source_id.into(), last);
    if let Some(stretch) = packing.read {
        file.made.push(Made {
            offset: stretch.first.offset,
            start: first,
            count: stretch.count,
            step: times.step,
        });
        (file.read.records(stretch)).map_err(|e| Unwritten::Refused(e.0))?;
    }
    Ok(())
}

/// What libmseed packs a trace's records under: its source id, but in
/// version 2, where it packs no channel of fewer than three characters, an
/// id of one that has them, with the field that each record then gets.
fn packed_under(sid: &str, version: u8) -> (Cow<'_, str>, Option<String>) {
    let [network, station, location, channel] = records::codes(sid);
    if version != 2 || channel.len() >= CHANNEL.len() {
        return (sid.into(), None);
    }
    let whole = records::source_id([&network, &station, &location, "XXX"]);
    (whole.into(), Some(format!("{channel:<3}")))
}

/// A trace's records as they are packed, and what its reader makes of them.
struct Packing<'a> {
    trace: &'a Trace<'a>,
    layout: &'a Layout,
    /// What its records are packed under, as `packed_under` has it.
    source_id: Cow<'a, str>,
    channel: Option<String>,
    /// The rate in Hz its records state, and how far off their times it may
    /// put their samples.
    stated: (f64, Room),
    /// The records so far, as the reader joins them.
    read: Option<Segment>,
}

impl Packing<'_> {
    /// One record of the samples from `from`, of those before `to` that it
    /// has room for, and how many it took.
    fn pack(&self, from: usize, to: usize, encoding: Encoding) -> Result<(Vec<u8>, usize)> {
        let start = NsTime::from_nanos(self.trace.times.at(from)?);
        let mut record = Record::new(&*self.source_id, start);
        record.sample_rate = match (self.layout.version, self.stated) {
            // below 1 Hz version 3 states the period
            (3, (rate, Room::Near)) if rate < 1.0 => -self.trace.times.step.to_f64(),
            (3, (rate, _)) if rate < 1.0 => -rate.recip(),
            (_, (rate, _)) => rate,
        };
        record.pub_version = self.trace.publication;
        record.samples = Some(self.trace.samples.part(from, to));
        let options = PackOptions {
            format: Some(match self.layout.version {
                2 => FormatVersion::V2,
                _ => FormatVersion::V3,
            }),
            record_length: Some(self.layout.record_length),
            encoding: Some(encoding),
            flush: true,
            ..PackOptions::default()
        };
        let refuse = |e| match e {
            libmseed::Error::Pack(why) if self.layout.version == 2 => {
                Unwritten::Refused(format!("version 2 does not hold it, where 3 may: {why}"))
            }
            e => e.into(),
        };
        let mut packer = record.packer(&options).map_err(refuse)?;
        match packer.next_record().map_err(refuse)? {
            Some(mut raw) => {
                if let Some(channel) = &self.channel {
                    raw[CHANNEL].copy_from_slice(channel.as_bytes());
                }
                Ok((raw, packer.packed_samples()))
            }
            None => refused("a record has no room for a sample; set a longer record_length"),
        }
    }

    /// Where a record from `from` best ends, of the places up to `to`: the
    /// last where the next one starts whole microseconds after the trace,
    /// as version 2 states a start, so that all its records are rounded
    /// alike, or none is; `to` where no place does.
    fn whole_micros(&self, from: usize, to: usize) -> Result<usize> {
        let first = self.trace.times.at(0)?;
        let whole = |ns: i64| (i128::from(ns) - i128::from(first)) % i128::from(MICRO) == 0;
        if whole(self.trace.times.at(to)?) {
            return Ok(to);
        }
        let starts = self.trace.times.labels(from + 1, to)?;
        let last = starts.iter().rposition(|&ns| whole(ns));
        Ok(last.map_or(to, |k| from + 1 + k))
    }

    /// How many samples a record takes at the most: those it may have room
    /// for that the rate it states leaves in place, wherever in half a
    /// microsecond version 2 puts its start. And how many the last one
    /// takes, none of them further off than `Room::Near`.
    fn most(&self, encoding: Encoding) -> Result<(usize, usize)> {
        let (raw, _) = self.pack(0, 1, encoding)?;
        let (step, _) = self.header(&raw, 0)?;
        let moved = match self.layout.version {
            2 => MICRO as u64 / 2,
            _ => 0,
        };
        let placed = |room| match self.trace.times.in_place(step, moved, room) {
            0 => usize::MAX, // `check` has each start
            placed => placed,
        };
        let held = self.trace.samples.most(self.layout.record_length);
        let (most, near) = (held.min(placed(self.stated.1)), placed(Room::Near));
        Ok((most, if near < most { near } else { usize::MAX }))
    }

    /// What the reader makes of a record at `place` in the file, after the
    /// step it states.
    fn header(&self, raw: &[u8], place: u64) -> Result<(Frac, records::Header)> {
        let unread = |why: Decline| {
            Unwritten::Refused(format!("a record would not be read back: {}", why.0))
        };
        let record = Record::parse(raw, ParseFlags::empty())?;
        match records::header(&record, place).map_err(unread)? {
            Some(read) => Ok((read.stated.hz().map_err(unread)?.recip(), read)),
            None => refused("a record was packed without samples"),
        }
    }

    /// Refuse a record, to lie at `place` in the file, its reader would not
    /// read as what it was packed of: the source, the samples' count, each
    /// sample as near its time as it must be, counted from the record's
    /// start by its rate, and those following on the records before.
    fn check(&mut self, raw: &[u8], place: u64, from: usize, took: usize) -> Result<()> {
        let unread = |why: Decline| Unwritten::Refused(why.0);
        let (step, read) = self.header(raw, place)?;
        let (times, start) = (self.trace.times, self.trace.times.at(from)?);
        let placed = times.in_place(step, read.start_ns.abs_diff(start), self.stated.1);
        if placed == 0 {
            return refused(format!(
                "its sample {from} is at {}, off the microsecond version 2 holds by more than half \
                 a step; version 3 holds it",
                times.shown(start)
            ));
        }
        let same = read.source_id == self.trace.source_id
            && read.count == took as u64
            && read.publication == self.trace.publication
            && placed >= took;
        match &mut self.read {
            None if same => self.read = Some(Segment::of(read).map_err(unread)?),
            Some(before) if same && before.followed_by(&read).map_err(unread)? => before.push(read),
            _ => return refused("a record would be read back as another"),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coords::build::{Step, sampled};
    use crate::values::Num;

    fn layout(version: u8) -> Layout {
        Layout {
            version,
            coding: Coding::Auto,
            record_length: 512,
            round_times: false,
        }
    }

    /// The records of samples `step` of a second apart from `start`, or why
    /// there are none.
    fn packed(
        samples: Numbers<'_>,
        start: i64,
        step: Frac,
        layout: &Layout,
    ) -> Vec<records::Header> {
        let time = sampled(Num::ns(start, false), Step::Frac(step), samples.len(), None).unwrap();
        let trace = Trace {
            source_id: "FDSN:XX_STA_00_H_H_Z",
            publication: 4,
            rate: None,
            times: &Times::of(&time).unwrap(),
            samples: &samples,
        };
        let mut raw = vec![];
        let mut file = Stretches::default();
        write(&trace, layout, &mut file, &mut raw).unwrap();
        assert_eq!(file.made.len(), 1);
        file.check(layout).unwrap();
        let mut at = 0;
        std::iter::from_fn(|| {
            let record = (at < raw.len()).then(|| {
                let record = Record::parse(&raw[at..], ParseFlags::empty()).unwrap();
                records::header(&record, at as u64).unwrap().unwrap()
            })?;
            at += record.length;
            Some(record)
        })
        .collect()
    }

    fn codes(channel: &str) -> Codes {
        Codes {
            source_id: None,
            codes: [Some("XX".into()), None, None, Some(channel.into())],
        }
    }

    #[test]
    fn records_start_on_whole_microseconds() {
        // 1024 Hz: every 8th sample is whole microseconds from the first
        let samples = Numbers::Float(vec![0.5; 1_000].into());
        let records = packed(samples, 5_000, Frac::new(1, 1024), &layout(2));
        assert!(records.len() > 1);
        let mut at = 0u64;
        for record in &records {
            assert_eq!((record.version, record.publication), (2, 4));
            assert_eq!(at % 8, 0);
            assert_eq!(record.start_ns as u64, 5_000 + at * 1_000_000_000 / 1024);
            at += record.count;
        }
        assert_eq!(at, 1_000);
        // version 3 fills its records
        let samples = Numbers::Float(vec![0.5; 1_000].into());
        let fuller = packed(samples, 5_000, Frac::new(1, 1024), &layout(3));
        assert!(fuller[0].count > records[0].count);
        assert!(fuller.iter().all(|r| r.version == 3));
    }

    #[test]
    fn a_step_read_to_the_end_moves_no_sample_before() {
        // four million samples, and one more a third of a step late: read
        // back on a longer step, it is in its place and the ones before not
        let one = packed(
            Numbers::Int(vec![1].into()),
            0,
            Frac::new(1, 100),
            &layout(3),
        );
        let long = records::Header {
            count: 4_000_000,
            ..one[0].clone()
        };
        let after = records::Header {
            offset: long.length as u64,
            start_ns: 4_000_000 * 10_000_000 + 3_000_000,
            ..one[0].clone()
        };
        let mut file = Stretches::default();
        for read in [long, after] {
            file.made.push(Made {
                offset: read.offset,
                start: read.start_ns,
                count: read.count,
                step: Frac::new(1, 100),
            });
            file.read.records(Segment::of(read).unwrap()).unwrap();
        }
        let Err(Unwritten::Refused(why)) = file.check(&layout(3)) else {
            panic!("written");
        };
        assert!(why.contains("-2999999 ns off their times"), "{why}");
    }

    #[test]
    fn one_encoding_serves_a_trace() {
        let held = |samples: Vec<i32>, coding| encoding(&Numbers::Int(samples.into()), coding);
        let edge = (1 << 29) - 1;
        assert_eq!(
            held(vec![0, edge, -1], Coding::Auto).unwrap(),
            Encoding::STEIM2
        );
        assert_eq!(
            held(vec![0, edge + 1], Coding::Auto).unwrap(),
            Encoding::INT32
        );
        assert_eq!(
            held(vec![0, edge + 1], Coding::Steim1).unwrap(),
            Encoding::STEIM1
        );
        assert!(held(vec![0, edge + 1], Coding::Steim2).is_err());
        assert!(held(vec![i32::MIN, i32::MAX], Coding::Steim1).is_err());
        assert_eq!(held(vec![7], Coding::Steim2).unwrap(), Encoding::STEIM2);
    }

    #[test]
    fn source_ids_come_of_codes() {
        assert_eq!(source_id(&codes("HHZ"), 2).unwrap(), "FDSN:XX___H_H_Z");
        // of up to three characters, the band, source and subsource
        assert_eq!(source_id(&codes("HZ"), 2).unwrap(), "FDSN:XX___H_Z_");
        assert_eq!(source_id(&codes("Z"), 3).unwrap(), "FDSN:XX___Z__");
        assert_eq!(source_id(&codes(""), 2).unwrap(), "FDSN:XX_____");
        // spelled as an id spells them, as dascore's readers leave a short one
        assert_eq!(source_id(&codes("H_H_Z"), 3).unwrap(), "FDSN:XX___H_H_Z");
        for version in [2, 3] {
            let stated = Codes {
                source_id: Some("FDSN:XX___H_Z_".into()),
                ..codes("H_Z_")
            };
            assert_eq!(source_id(&stated, version).unwrap(), "FDSN:XX___H_Z_");
            assert_eq!(source_id(&codes("Z__"), version).unwrap(), "FDSN:XX___Z__");
        }
        // a channel of none is one, but not where no code states it
        assert!(matches!(
            source_id(&Codes::default(), 2),
            Err(Unwritten::Refused(why)) if why.starts_with("nothing names its channel")
        ));
        let stated = Codes {
            source_id: Some("XFDSN:other".into()),
            ..Codes::default()
        };
        assert_eq!(source_id(&stated, 3).unwrap(), "XFDSN:other");
    }
}
