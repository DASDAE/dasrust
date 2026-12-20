//! A SAC binary file written: one trace's float32 samples under a header
//! of its codes and times, in version 6 or 7, little-endian. Its times are
//! worked out of the header by this kernel's own reader before it goes
//! out, so that what is written reads as it was given.
//!
//! The reference time is the first sample's to the millisecond, as far as
//! the header counts it, and B the rest of it. Every field a patch does
//! not say is left undefined.

use std::io::Write;

use chrono::{DateTime, Datelike, Timelike, Utc};

use super::{FOOTER, HEADER, Header, INTS, ITIME, KCMPNM, KHOLE, KNETWK, KSTNM, LEVEN};
use super::{IFTYPE, NPTS, NVHDR, STRINGS, UNDEFINED, source_id, start};
use crate::io::bytes::{Order, Stored};
use crate::io::decline::Decline;
use crate::io::kernels::mseed;
use crate::io::write::{Codes, Result, Times, Unwritten, check_read, refused, seconds};
use crate::values::Frac;
use crate::values::text::py_float;

/// How a file is laid out.
#[derive(Clone, Debug)]
pub struct Layout {
    /// The header version, 6 or 7.
    pub version: u8,
    /// Whether times the version does not hold are rounded, not refused.
    pub round_times: bool,
}

// positions in the block of 70 floats
const DELTA: usize = 0;
const DEPMIN: usize = 1;
const DEPMAX: usize = 2;
const B: usize = 5;
const E: usize = 6;
const DEPMEN: usize = 56;
// in the block of 40 ints, and the reference time's kind, the first sample
const IZTYPE: usize = 17;
const IB: i32 = 9;
const LPSPOL: usize = 36;
const LOVROK: usize = 37;
const LCALDA: usize = 38;
/// The event name's second half, blank beside an undefined first.
const KEVNM2: usize = 2;
/// The characters of a code.
const CODE: usize = 8;
/// Nanoseconds in the reference time's unit.
const MILLI: i64 = 1_000_000;

impl Layout {
    /// Refuse a version there is not.
    pub fn check(&self) -> Result<()> {
        match self.version {
            6 | 7 => Ok(()),
            v => refused(format!("there is no version {v} to write, only 6 and 7")),
        }
    }
}

/// A trace's file: the header, the samples and, in version 7, the footer;
/// refused where the version does not hold its codes, or its times unless
/// they are rounded.
pub fn write(
    codes: &Codes,
    times: &Times<'_>,
    samples: &[f32],
    layout: &Layout,
    out: &mut dyn Write,
) -> Result<()> {
    layout.check()?;
    if samples.len() != times.count {
        return refused("its times are not as many as its samples");
    }
    let held = Held::of(codes, times, layout)?;
    out.write_all(&held.header(samples))?;
    for block in samples.chunks(1 << 14) {
        let bytes: Vec<u8> = block.iter().flat_map(|x| x.to_le_bytes()).collect();
        out.write_all(&bytes)?;
    }
    if layout.version == 7 {
        out.write_all(&held.footer())?;
    }
    Ok(())
}

/// What a file states of a trace, its step and begin time as its version
/// holds them.
struct Held(Header);

impl Held {
    /// The header of a trace, checked by what its reader makes of it.
    fn of(codes: &Codes, times: &Times<'_>, layout: &Layout) -> Result<Held> {
        let Ok(npts) = i32::try_from(times.count) else {
            return refused(format!(
                "its {} samples are more than the {} a header counts",
                times.count,
                i32::MAX
            ));
        };
        let first = times.at(0)?;
        let (reference, begin) = match times.relative {
            true => ([UNDEFINED; 6], first),
            false => reference(first)?,
        };
        let stored = |x: Frac| match layout.version {
            7 => Stored::Double(x.to_f64()),
            _ => Stored::Single(x.to_f64() as f32),
        };
        let begin = Frac::new(begin.into(), 1_000_000_000);
        let [network, station, location, seed_channel] = held_codes(codes)?;
        let held = Held(Header {
            order: Order::Little,
            version: layout.version.into(),
            npts: npts as usize,
            delta: stored(times.step),
            begin: stored(begin),
            reference,
            iftype: ITIME,
            leven: 1,
            network,
            station,
            location,
            seed_channel,
        });
        held.check_id(codes)?;
        held.check_begin(begin, times)?;
        held.check_times(times, first, layout)?;
        Ok(held)
    }

    /// Refuse a source id other than the one the reader makes of the codes,
    /// but one of these codes, whose short channel (`H_Z_`) the reader
    /// spells `HZ`.
    fn check_id(&self, codes: &Codes) -> Result<()> {
        let (read, held) = (source_id(&self.0), super::codes(&self.0));
        match &codes.source_id {
            Some(sid) if *sid != read && mseed::codes(sid).each_ref() != held => refused(format!(
                "its source id {sid:?} would be read back as {read:?}: SAC holds the codes alone, \
                 and is written without a source_id"
            )),
            _ => Ok(()),
        }
    }

    /// Refuse a begin time SAC marks an unknown one with, or that single
    /// precision moves by more than half a step: the reader takes the
    /// decimal it was stored from, other programs the number stored.
    fn check_begin(&self, begin: Frac, times: &Times<'_>) -> Result<()> {
        let (begin, stored) = (begin.to_f64(), self.0.begin.value());
        if stored == f64::from(UNDEFINED) {
            return refused(format!(
                "its first sample is {UNDEFINED} s from its reference, SAC's mark for a time not \
                 known"
            ));
        }
        if (stored - begin).abs() * 2.0 > times.step.to_f64() {
            return refused(format!(
                "its first sample is {} s from its reference, {} s as single precision holds it, \
                 more than half a step off; version 7 holds it",
                py_float(begin),
                py_float(stored)
            ));
        }
        Ok(())
    }

    /// Refuse times the reader would not make again, or, where they are
    /// rounded, would move by more than half a step.
    fn check_times(&self, times: &Times<'_>, first: i64, layout: &Layout) -> Result<()> {
        let held = |e: Decline| Unwritten::Refused(e.0);
        let delta = self.0.delta.value();
        if !(delta > 0.0 && delta.is_finite()) {
            return refused(format!(
                "its step of {} s is one SAC does not hold",
                seconds(times.step)
            ));
        }
        let step = self.0.delta.exact().map_err(held)?;
        let read = start(&self.0).map_err(held)?.ns_ticks();
        let moved = read.map_or(u64::MAX, |ns| ns.abs_diff(first));
        let near = match self.0.delta {
            Stored::Single(_) => step == times.step,
            // as near as a double comes to it
            Stored::Double(_) => true,
        };
        let rounds = times.keeps_place(step, times.count, moved);
        if let Some(read) = read
            && (moved == 0 && near || layout.round_times && rounds)
        {
            return check_read(read, step, times.count, times.relative);
        }
        let other = match (self.0.version, layout.round_times) {
            (6, false) => "version 7 holds it in double precision, or round_times rounds it",
            (_, false) => "round_times rounds it",
            (6, true) => {
                "that is more than half a step from it by the last sample; version 7 \
                          holds it in double precision"
            }
            (_, true) => "that is more than half a step from it by the last sample",
        };
        match moved {
            0 => refused(format!(
                "its step of {} s would be read back as {} s; {other}",
                seconds(times.step),
                seconds(step)
            )),
            _ => refused(format!(
                "its first sample, at {}, would be read back as {}; {other}",
                times.shown(first),
                read.map_or_else(|| "no time".into(), |ns| times.shown(ns))
            )),
        }
    }

    fn header(&self, samples: &[f32]) -> Vec<u8> {
        let mut floats = [UNDEFINED as f32; 70];
        floats[DELTA] = self.0.delta.value() as f32;
        floats[B] = self.0.begin.value() as f32;
        floats[E] = self.end() as f32;
        if let Some([low, high, mean]) = extremes(samples) {
            (floats[DEPMIN], floats[DEPMAX], floats[DEPMEN]) = (low, high, mean);
        }
        let mut ints = [UNDEFINED; 40];
        ints[..6].copy_from_slice(&self.0.reference);
        for (at, value) in [
            (NVHDR, self.0.version),
            (NPTS, self.0.npts as i32),
            (IFTYPE, ITIME),
            (LEVEN, 1),
            (LPSPOL, 0),
            (LOVROK, 1),
            (LCALDA, 1),
        ] {
            ints[at] = value;
        }
        if !self.0.reference.contains(&UNDEFINED) {
            ints[IZTYPE] = IB;
        }
        let mut texts = [*b"-12345  "; 24];
        texts[KEVNM2] = [b' '; CODE];
        for (at, code) in [
            (KNETWK, &self.0.network),
            (KSTNM, &self.0.station),
            (KHOLE, &self.0.location),
            (KCMPNM, &self.0.seed_channel),
        ] {
            if !code.is_empty() {
                texts[at] = [b' '; CODE];
                texts[at][..code.len()].copy_from_slice(code.as_bytes());
            }
        }
        let mut out = Vec::with_capacity(HEADER);
        out.extend(floats.iter().flat_map(|x| x.to_le_bytes()));
        debug_assert_eq!(out.len(), INTS);
        out.extend(ints.iter().flat_map(|x| x.to_le_bytes()));
        debug_assert_eq!(out.len(), STRINGS);
        out.extend(texts.as_flattened());
        debug_assert_eq!(out.len(), HEADER);
        out
    }

    /// Version 7's doubles after the samples: DELTA, B and E, the rest
    /// undefined.
    fn footer(&self) -> Vec<u8> {
        let mut doubles = [f64::from(UNDEFINED); (FOOTER / 8) as usize];
        let (delta, begin) = (self.0.delta.value(), self.0.begin.value());
        doubles[..3].copy_from_slice(&[delta, begin, self.end()]);
        doubles.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// The last sample's time after the reference, by the step and begin
    /// time as they are stored.
    fn end(&self) -> f64 {
        self.0.begin.value() + self.0.delta.value() * (self.0.npts - 1) as f64
    }
}

/// The reference time of a first sample: its year, day of the year, hour,
/// minute, second and millisecond, and the nanoseconds it is past them.
fn reference(first: i64) -> Result<([i32; 6], i64)> {
    let (millis, rest) = (first.div_euclid(MILLI), first.rem_euclid(MILLI));
    let Some(at) = DateTime::<Utc>::from_timestamp_millis(millis) else {
        return refused("its first sample is at no date");
    };
    let fields = [
        at.ordinal(),
        at.hour(),
        at.minute(),
        at.second(),
        at.timestamp_subsec_millis(),
    ];
    let [day, hour, minute, second, milli] = fields.map(|x| x as i32);
    Ok(([at.year(), day, hour, minute, second, milli], rest))
}

/// The network, station, location and channel codes as the header holds
/// them, taken from the source id where the patch states no code; refused
/// where they would be read back as others.
pub fn held_codes(codes: &Codes) -> Result<[String; 4]> {
    let from_id = codes.source_id.as_deref().map(mseed::codes);
    let mut out = [const { String::new() }; 4];
    for (at, (name, stated)) in codes.each().enumerate() {
        let code = match (stated, &from_id) {
            (Some(code), _) => code,
            (None, Some(read)) => &read[at],
            (None, None) => "",
        };
        let plain = code.bytes().all(|b| b.is_ascii_graphic() || b == b' ');
        let trimmed = code.trim_matches(' ') == code;
        if code.len() > CODE || !plain || !trimmed || code == UNDEFINED.to_string() {
            return refused(format!(
                "its {name} {code:?} is not up to {CODE} ASCII characters with no space at \
                 either end, or is SAC's mark for an undefined one"
            ));
        }
        out[at] = code.to_string();
    }
    Ok(out)
}

/// The least sample, the greatest, and the mean; None where one is not a
/// number.
fn extremes(samples: &[f32]) -> Option<[f32; 3]> {
    if samples.iter().any(|x| x.is_nan()) {
        return None;
    }
    let low = samples.iter().copied().fold(f32::INFINITY, f32::min);
    let high = samples.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = samples.iter().map(|&x| f64::from(x)).sum();
    Some([low, high, (sum / samples.len() as f64) as f32])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coords::build::{Step, sampled};
    use crate::values::Num;

    /// The file of samples a hundredth of a second apart, from 1.5 ms
    /// after the last second of 2023, or of a reference unknown.
    fn file(samples: &[f32], version: u8, relative: bool) -> Vec<u8> {
        let start = match relative {
            true => Num::ns(1_500_000, true),
            false => Num::ns(1_704_067_199_001_500_000, false),
        };
        let step = Step::Frac(Frac::new(1, 100));
        let time = sampled(start, step, samples.len(), None).unwrap();
        let mut codes = Codes::default();
        codes.codes[1] = Some("STA".into());
        let layout = Layout {
            version,
            round_times: false,
        };
        let mut out = vec![];
        write(
            &codes,
            &Times::of(&time).unwrap(),
            samples,
            &layout,
            &mut out,
        )
        .unwrap();
        out
    }

    fn float(file: &[u8], at: usize) -> f32 {
        f32::from_le_bytes(file[at * 4..][..4].try_into().unwrap())
    }

    fn int(file: &[u8], at: usize) -> i32 {
        i32::from_le_bytes(file[INTS + at * 4..][..4].try_into().unwrap())
    }

    #[test]
    fn a_header_states_the_trace() {
        let file = file(&[1.0, -3.0, 8.0], 6, false);
        assert_eq!(file.len(), HEADER + 12);
        let floats = [DELTA, DEPMIN, DEPMAX, DEPMEN, B].map(|at| float(&file, at));
        assert_eq!(floats, [0.01, -3.0, 8.0, 2.0, 0.0005]);
        // of the step and begin time as single precision holds them
        let end = f64::from(0.0005f32) + 2.0 * f64::from(0.01f32);
        assert_eq!(float(&file, E), end as f32);
        let ints: Vec<i32> = (0..=NPTS).map(|at| int(&file, at)).collect();
        assert_eq!(ints, [2023, 365, 23, 59, 59, 1, 6, UNDEFINED, UNDEFINED, 3]);
        assert_eq!((int(&file, IZTYPE), int(&file, LEVEN)), (IB, 1));
        assert_eq!(&file[STRINGS..][..24], b"STA     -12345          ");
        assert_eq!(&file[HEADER..][4..8], (-3.0f32).to_le_bytes());
    }

    #[test]
    fn what_is_not_known_is_undefined() {
        let file = file(&[1.0, f32::NAN], 7, true);
        assert_eq!(file.len(), HEADER + 8 + FOOTER as usize);
        assert_eq!((int(&file, 0), int(&file, IZTYPE)), (UNDEFINED, UNDEFINED));
        let depths = [DEPMIN, DEPMAX, DEPMEN].map(|at| float(&file, at));
        assert_eq!(depths, [UNDEFINED as f32; 3]);
        let doubles: Vec<f64> = (file[HEADER + 8..].as_chunks().0.iter())
            .map(|&x| f64::from_le_bytes(x))
            .collect();
        assert_eq!(doubles[..3], [0.01, 0.0015, 0.0115]);
        assert!(doubles[3..].iter().all(|&x| x == f64::from(UNDEFINED)));
    }
}
