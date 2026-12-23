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
use std::io::Write;

use libmseed::{Encoding, FormatVersion, NsTime, PackOptions, ParseFlags, Record, Samples};

use super::Parsed;
use super::records;
use super::traces::{Runs, Segment};
use crate::io::bytes::Stored;
use crate::io::decline::Decline;
use crate::io::write::{Codes, Result, Times, Unwritten, check_read, refused, room};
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
    /// The longest record, in bytes; in version 2 every record's length,
    /// but for a trace whose clock drifted (`write`).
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
/// How far a rate stated may be from the labels', as a part of it, and be
/// that of a clock that drifted: further than a crystal is off, and near
/// enough that records hold many times the samples their headers cost.
const DRIFT: f64 = 2e-4;
/// How far a sample may be from its time by the rate its recorder stated, in
/// steps: as far as the reader leaves a drifting clock.
const LAG: f64 = 0.2;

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

/// Where a trace lies in time, whose it is, and the rate in Hz its recorder
/// stated, where that is known: all that the rate its records state depends
/// on, told of every trace of a file before the first is written.
#[derive(Clone, Debug)]
pub struct Stretch {
    pub source_id: String,
    pub rate: Option<f64>,
    /// The time of its first sample.
    pub start: i64,
    pub count: u64,
    /// In seconds.
    pub step: Frac,
}

impl Stretch {
    /// How long so many of its samples last, in nanoseconds.
    fn lasts(&self, count: u64) -> f64 {
        self.step.to_f64() * NS_PER_S as f64 * count as f64
    }
}

/// The rate a trace's records state.
#[derive(Clone, Copy, Debug)]
struct Stated {
    /// In Hz.
    rate: f64,
    /// Whether it is its recorder's, that its clock drifted from, not the one
    /// of its labels.
    drifted: bool,
    /// Whether its reader fits a step to where its last record ends.
    fitted: bool,
}

/// A stretch of a file, the rate its records state and where they start in
/// the file, past its end until they are written.
struct Made {
    told: Stretch,
    stated: Stated,
    offset: u64,
}

/// The stretches of records a file is written of, as it is read.
#[derive(Default)]
pub struct Stretches {
    read: Runs,
    /// Each stretch, in the file's order.
    made: Vec<Made>,
    /// How many are written.
    done: usize,
    /// The file's bytes so far.
    written: u64,
}

impl Stretches {
    /// A file of these traces, to be written in this order, which the rates
    /// that their records state do not depend on: each its recorder's, where
    /// its labels are those of a clock that drifted from it, else the double
    /// nearest its step's. Two that touch and state one rate are read back as
    /// one, so a trace beside another of that rate and another step states
    /// its own; of two that drifted, the later one.
    pub fn of(traces: Vec<Stretch>) -> Stretches {
        let made = traces.into_iter().map(|told| Made {
            stated: Stated {
                rate: told.step.recip().to_f64(),
                drifted: false,
                fitted: false,
            },
            told,
            offset: u64::MAX,
        });
        let mut file = Stretches {
            made: made.collect(),
            ..Stretches::default()
        };
        let (order, beside) = file.neighbours();
        for at in order {
            let Made { told, stated, .. } = &file.made[at];
            let drift = |rate: f64| (rate / stated.rate - 1.0).abs();
            let near = |rate: &f64| *rate != stated.rate && drift(*rate) < DRIFT;
            let Some(rate) = told.rate.map(meant).filter(near) else {
                continue;
            };
            let apart = |&(k, _): &(usize, bool)| {
                file.made[k].stated.rate == rate && file.made[k].told.step != told.step
            };
            if !beside[at].iter().any(apart) {
                file.made[at].stated = Stated {
                    rate,
                    drifted: true,
                    fitted: drift(rate) * told.count as f64 > LAG,
                };
            }
        }
        // one that goes on from another ends what is read as one with it
        for (at, beside) in beside.iter().enumerate() {
            let stated = file.made[at].stated;
            let goes_on = (beside.iter())
                .any(|&(k, before)| before && file.made[k].stated.rate == stated.rate);
            file.made[at].stated.fitted |= stated.drifted && goes_on;
        }
        file
    }

    /// The stretches by source and in time, and beside each the others of its
    /// source that touch it, to a step, and whether they come before it.
    fn neighbours(&self) -> (Vec<usize>, Vec<Vec<(usize, bool)>>) {
        let place = |k: usize| {
            let told = &self.made[k].told;
            (told.source_id.as_str(), i128::from(told.start))
        };
        let mut order: Vec<usize> = (0..self.made.len()).collect();
        order.sort_by_key(|&k| {
            let told = &self.made[k].told;
            (place(k), told.count, told.step)
        });
        let mut beside = vec![vec![]; order.len()];
        for &k in &order {
            let (told, (source_id, start)) = (&self.made[k].told, place(k));
            let ends = start + told.lasts(told.count) as i128;
            let step = told.lasts(1) as i128;
            let first = order.partition_point(|&j| place(j) < (source_id, ends - step));
            let touching = (order[first..].iter())
                .take_while(|&&j| place(j) <= (source_id, ends + step))
                .filter(|&&j| j != k);
            for &j in touching {
                beside[k].push((j, false));
                beside[j].push((k, true));
            }
        }
        (order, beside)
    }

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
    let mut before: Option<&Stretch> = None;
    for record in &read.records {
        let Ok(k) = made.binary_search_by_key(&record.offset, |x| x.offset) else {
            continue;
        };
        let stretch = &made[k].told;
        let room = room(stretch.step, rounded);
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
                (i128::from(stretch.start) - i128::from(before.start)) as f64
                    - before.lasts(before.count)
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

/// The rate in Hz its reader takes for one stated: of one in the single
/// precision of a blockette 100, the decimal.
fn meant(rate: f64) -> f64 {
    let single = rate as f32;
    let exact = match f64::from(single) == rate {
        true => Stored::Single(single).exact(),
        false => Stored::Double(rate).exact(),
    };
    exact.map_or(rate, Frac::to_f64)
}

/// The records of the file's next trace written in order; refused where the
/// version does not hold its codes, its publication version, its samples as
/// encoded, or a start within half a step.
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
    let same = |told: &Stretch| {
        (told.source_id.as_str(), told.start, told.count, told.step)
            == (trace.source_id, first, times.count as u64, times.step)
    };
    let Some(made) = (file.made.get(file.done)).filter(|made| same(&made.told)) else {
        return refused("it is not as it was when its file was begun");
    };
    let stated = made.stated;
    let room = room(times.step, false);
    let lag = times.step.to_f64() * NS_PER_S as f64 * LAG;
    let mut packing = Packing {
        trace,
        layout,
        source_id,
        channel,
        rate: stated.rate,
        room: if stated.drifted { lag.max(room) } else { room },
        length: layout.record_length,
        read: None,
    };
    let most = packing.most(encoding)?;
    // version 2 pads a record to its length: those the recorder's rate cuts
    // short are of one they fill
    let cut = layout.version == 2 && stated.drifted && most < times.count;
    while cut && packing.length > SHORTEST {
        if packing.pack(0, most, encoding)?.1 < most {
            break;
        }
        packing.length /= 2;
    }
    let mut at = 0;
    while at < times.count {
        let until = (at + most).min(times.count);
        let (mut raw, mut took) = packing.pack(at, until, encoding)?;
        let ends = at + took;
        let best = match ends < times.count {
            true if layout.version == 2 && !stated.drifted => packing.whole_micros(at, ends)?,
            // the reader counts the samples of the last record by the rate
            // stated, and fits the step to where they end: with one sample
            // there, that is where the labels do
            false if stated.fitted => (ends - 1).max(at + 1),
            _ => ends,
        };
        if best < ends {
            (raw, took) = packing.pack(at, best, encoding)?;
        }
        packing.check(&raw, file.written, at, took)?;
        out.write_all(&raw)?;
        file.written += raw.len() as u64;
        at += took;
    }
    if let Some(stretch) = packing.read {
        file.made[file.done].offset = stretch.first.offset;
        file.done += 1;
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
    /// The rate in Hz its records state (`Stretches::of`).
    rate: f64,
    /// How far in nanoseconds a sample may be from its time, counted from its
    /// record's start by that rate.
    room: f64,
    /// The longest record, in bytes.
    length: usize,
    /// The records so far, as the reader joins them.
    read: Option<Segment>,
}

impl Packing<'_> {
    /// One record of the samples from `from`, of those before `to` that it
    /// has room for, and how many it took.
    fn pack(&self, from: usize, to: usize, encoding: Encoding) -> Result<(Vec<u8>, usize)> {
        let start = NsTime::from_nanos(self.trace.times.at(from)?);
        let step = self.trace.times.step;
        let mut record = Record::new(&*self.source_id, start);
        record.sample_rate = match self.layout.version {
            // below 1 Hz version 3 states the period
            3 if self.rate < 1.0 && self.rate == step.recip().to_f64() => -step.to_f64(),
            3 if self.rate < 1.0 => -1.0 / self.rate,
            _ => self.rate,
        };
        record.pub_version = self.trace.publication;
        record.samples = Some(self.trace.samples.part(from, to));
        let options = PackOptions {
            format: Some(match self.layout.version {
                2 => FormatVersion::V2,
                _ => FormatVersion::V3,
            }),
            record_length: Some(self.length),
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
    /// microsecond version 2 puts its start.
    fn most(&self, encoding: Encoding) -> Result<usize> {
        let (raw, _) = self.pack(0, 1, encoding)?;
        let (step, _) = self.header(&raw, 0)?;
        let moved = match self.layout.version {
            2 => MICRO as u64 / 2,
            _ => 0,
        };
        let held = self.trace.samples.most(self.length);
        Ok(match self.trace.times.in_place(step, moved, self.room) {
            0 => held, // `check` has each start
            placed => held.min(placed),
        })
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
        let placed = times.in_place(step, read.start_ns.abs_diff(start), self.room);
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

    fn stretch(start: i64, count: u64, step: Frac) -> Stretch {
        Stretch {
            source_id: "FDSN:XX_STA_00_H_H_Z".into(),
            rate: None,
            start,
            count,
            step,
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
            times: &Times::of(&time).unwrap(),
            samples: &samples,
        };
        let mut raw = vec![];
        let mut file = Stretches::of(vec![stretch(start, samples.len() as u64, step)]);
        write(&trace, layout, &mut file, &mut raw).unwrap();
        assert_eq!(file.done, 1);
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
        let told = |read: &records::Header| stretch(read.start_ns, read.count, Frac::new(1, 100));
        let mut file = Stretches::of([&long, &after].map(told).into());
        for (k, read) in [long, after].into_iter().enumerate() {
            file.made[k].offset = read.offset;
            file.read.records(Segment::of(read).unwrap()).unwrap();
        }
        let Err(Unwritten::Refused(why)) = file.check(&layout(3)) else {
            panic!("written");
        };
        assert!(why.contains("-2999999 ns off their times"), "{why}");
    }

    #[test]
    fn rates_are_those_of_the_traces_in_any_order() {
        // pieces that each end where the next starts: how many parts in a
        // million their labels are longer than 100 Hz has them, their samples,
        // and whether they state 100 Hz and end in a record of one sample
        let pieces = [
            (20, 100_000, true, true),
            // beside labels of 100 Hz
            (20, 100_000, false, false),
            (0, 100_000, true, false),
            (60, 100_000, false, false),
            (90, 100_000, true, true),
            // too short to have a step fitted, but for the piece before it
            (90, 500, true, true),
        ];
        let mut start = 0;
        let told = pieces.map(|(parts, count, ..)| {
            let step = Frac::new(1_000_000 + parts, 100_000_000);
            let mut told = stretch(start, count, step);
            told.rate = Some(100.0);
            start += told.lasts(count) as i64;
            told
        });
        for first in 0..pieces.len() {
            for back in [false, true] {
                let mut order: Vec<usize> = (0..pieces.len()).collect();
                order.rotate_left(first);
                if back {
                    order.reverse();
                }
                let file = Stretches::of(order.iter().map(|&k| told[k].clone()).collect());
                for (made, &k) in file.made.iter().zip(&order) {
                    let (stated, (.., whole, fitted)) = (made.stated, pieces[k]);
                    assert_eq!(
                        (stated.rate == 100.0, stated.fitted),
                        (whole, fitted),
                        "{k}"
                    );
                }
            }
        }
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
