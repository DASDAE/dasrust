//! A file's records as patches. Each source's records that go on where one
//! another end are one segment: a recording, whose first record gives its
//! start and whose records state its rate. dascore's reader
//! (`dascore.io.mseed.utils`) joins records of one grid alone
//! (`docs/deviations.md`, "A MiniSEED recording is one patch"). The rest is
//! its mapping: the segments agreeing on their group key are one patch
//! (`_group_segments`) with a row each in channel order, and each source
//! has an integer channel across the file (`_get_channel_map`).

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};

use super::records::{Header, Piece};
use crate::io::decline::{Decline, Result};
use crate::values::Frac;
use crate::values::text::format_g;
use crate::values::tolerance::NS_PER_S;

/// A recording: records of one source, each starting where the one before
/// it ends, as near as half a sample. The first one's header stands for it
/// (`_merge_summaries`).
#[derive(Clone, Debug)]
pub struct Segment {
    pub first: Header,
    /// The rate its records state, in Hz.
    pub hz: Frac,
    /// The last record's start and its samples.
    last: (i64, u64),
    /// The records, in time order.
    pub records: Vec<Piece>,
    pub count: u64,
    /// The longest record.
    pub length: usize,
    /// The records' encoding; None where it changes.
    pub encoding: Option<u8>,
}

/// The step of a rate in nanoseconds; None past the fractions held.
pub fn step_ns(hz: Frac) -> Option<Frac> {
    Frac::int(NS_PER_S).checked_div(hz)
}

/// Whether two steps in nanoseconds place each of `count` samples within
/// a nanosecond.
pub fn agree(a: Frac, b: Frac, count: u64) -> bool {
    let off = (a.checked_sub(b)).and_then(|x| x.abs().checked_mul(Frac::int(count.into())));
    off.is_some_and(|x| x.num < x.den)
}

/// The largest denominator of a step in nanoseconds that leaves room to
/// join traces: a grid counts 9 * 10^10 samples of it, 29 years at 100 Hz.
const JOINED: i128 = 100_000_000;

/// The step in seconds of `count` samples at a rate. A grid's terms in
/// nanoseconds, and its count times its denominator, are held in 64 bits:
/// for a step of more digits, a fraction near it that leaves them the
/// room, where that moves no sample by a nanosecond; of those, one traces
/// of the rate are joined by.
pub fn step(hz: Frac, count: u64) -> Frac {
    let near = step_ns(hz).and_then(|ns| {
        let room = i128::from(i64::MAX) / i128::from(count).max(ns.floor() + 1);
        [room.min(JOINED), room].into_iter().find_map(|most| {
            let near = ns.limit_denominator(most).filter(|x| x.num > 0)?;
            agree(near, ns, count).then_some(near)
        })
    });
    near.map_or(hz.recip(), |x| Frac::new(x.num, x.den * NS_PER_S))
}

impl Segment {
    /// The segment a record starts.
    pub fn of(first: Header) -> Result<Segment> {
        let hz = first.stated.hz()?;
        Ok(Segment::at(first, hz))
    }

    /// The segment a record of this rate starts.
    fn at(first: Header, hz: Frac) -> Segment {
        Segment {
            hz,
            last: (first.start_ns, first.count),
            records: vec![first.piece()],
            count: first.count,
            length: first.length,
            encoding: Some(first.encoding),
            first,
        }
    }

    /// Where its last record ends, in nanoseconds since the epoch, half to
    /// even (`_duration_ns`), and its step.
    fn ends(&self) -> Result<(i128, Frac)> {
        let step = step_ns(self.hz);
        let lasts = step.and_then(|step| step.checked_mul(Frac::int(self.last.1.into())));
        (step.zip(lasts))
            .map(|(step, lasts)| (i128::from(self.last.0) + lasts.round(), step))
            .ok_or_else(|| Decline::new("a duration past the fractions held"))
    }

    /// Whether a record goes on from its end: one of its source, version,
    /// sample type and rate that starts within half a sample of it.
    pub fn followed_by(&self, next: &Header) -> Result<bool> {
        let first = &self.first;
        let same = first.source_id == next.source_id
            && first.version == next.version
            && first.kind == next.kind
            && first.rate == next.rate
            && (first.stated == next.stated || self.hz == next.stated.hz()?);
        if !same {
            return Ok(false);
        }
        let (ends, step) = self.ends()?;
        let off = (ends - i128::from(next.start_ns)).abs();
        // (a product past 128 bits is of a gap)
        let twice = (2 * off).checked_mul(step.den);
        Ok(twice.is_some_and(|off| off <= step.num))
    }

    /// Go on with a segment that follows it.
    fn extend(&mut self, next: Segment) {
        self.last = next.last;
        self.records.extend(next.records);
        self.count += next.count;
        self.length = self.length.max(next.length);
        self.encoding = self.encoding.filter(|_| self.encoding == next.encoding);
    }

    /// Go on with a record that follows it.
    pub fn push(&mut self, next: Header) {
        self.extend(Segment::at(next, self.hz));
    }
}

/// The file's recordings, in order of their sources' ids and their starts.
/// A record goes on the one before it of its source in the file, which
/// tells apart two windows of one recording that overlap, their records
/// starting together. What that leaves, as of records out of order in the
/// file, goes on the segment whose end is nearest its start: of two as
/// near, the one the file holds last before it.
pub fn segments(headers: Vec<Header>) -> Result<Vec<Segment>> {
    let mut runs: Vec<Segment> = vec![];
    // the segment of each source's last record so far
    let mut latest: HashMap<String, usize> = HashMap::new();
    for next in headers {
        match latest.get(&next.source_id) {
            Some(&k) if runs[k].followed_by(&next)? => runs[k].push(next),
            _ => {
                latest.insert(next.source_id.clone(), runs.len());
                runs.push(Segment::of(next)?);
            }
        }
    }
    let mut out = joined(runs)?;
    out.sort_by(|a, b| place_in_time(a).cmp(&place_in_time(b)));
    Ok(out)
}

/// A segment's source, start and place in the file.
fn place_in_time(segment: &Segment) -> (&str, i64, u64) {
    let h = &segment.first;
    (&h.source_id, h.start_ns, h.offset)
}

/// Segments joined where one starts at the end of another, whatever their
/// places in the file.
fn joined(mut runs: Vec<Segment>) -> Result<Vec<Segment>> {
    fn kind(s: &Segment) -> impl Ord + use<'_> {
        (
            &s.first.source_id,
            s.first.version,
            s.first.kind.code(),
            Rate(s.first.rate),
        )
    }
    runs.sort_by(|a, b| (kind(a), place_in_time(a)).cmp(&(kind(b), place_in_time(b))));
    let mut out: Vec<Segment> = vec![];
    // where the segments of the kind at hand end: the time, the last
    // record's place in the file and the segment's in `out`
    let mut ends: BTreeSet<(i128, u64, usize)> = BTreeSet::new();
    for run in runs {
        if out.last().is_some_and(|last| kind(last) != kind(&run)) {
            ends.clear();
        }
        let (start, offset) = (i128::from(run.first.start_ns), run.first.offset);
        let before = ends.range(..(start, offset, 0)).next_back();
        let after = ends.range((start, offset, 0)..).next();
        let near = (before.into_iter().chain(after))
            .min_by_key(|(end, ..)| (end - start).abs())
            .copied();
        let at = match near {
            Some(end) if out[end.2].followed_by(&run.first)? => {
                ends.remove(&end);
                out[end.2].extend(run);
                end.2
            }
            _ => {
                out.push(run);
                out.len() - 1
            }
        };
        let last = out[at].records.last().map_or(0, |piece| piece.offset);
        ends.insert((out[at].ends()?.0, last, at));
    }
    Ok(out)
}

/// `_get_group_key`, compared field by field as its dataclass orders them,
/// and the rate stated after its double.
fn group_key(segment: &Segment) -> impl Ord + use<'_> {
    let h = &segment.first;
    let rate = (Rate(h.rate), segment.hz.num, segment.hz.den);
    let codes = (&h.network, &h.location, &h.seed_channel);
    (h.version, codes, h.start_ns, rate, segment.count)
}

/// A finite rate, ordered as Python orders floats.
#[derive(PartialEq)]
struct Rate(f64);

impl Eq for Rate {}

impl PartialOrd for Rate {
    fn partial_cmp(&self, other: &Rate) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Rate {
    fn cmp(&self, other: &Rate) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// The segments of one patch (`_group_segments`), by their place among
/// the file's, in channel order.
pub struct Group {
    pub rows: Vec<usize>,
}

impl Group {
    /// `_source_patch_key`: the patch's key, its rate as `.17g` writes it.
    pub fn key(&self, segments: &[Segment]) -> String {
        let h = &segments[self.rows[0]].first;
        let count = segments[self.rows[0]].count;
        format!(
            "v{}:{}.{}.{}:{}:{}:{count}",
            h.version,
            h.network,
            h.location,
            h.seed_channel,
            h.start_ns,
            format_g(h.rate, 17)
        )
    }
}

/// The station and id a segment's rows are ordered by.
fn place(segment: &Segment) -> (&str, &str) {
    let h = &segment.first;
    (&h.station, &h.source_id)
}

/// `_group_segments`: the segments sorted by group key, station and id,
/// each run of one key a group.
pub fn groups(segments: &[Segment]) -> Vec<Group> {
    let mut order: Vec<usize> = (0..segments.len()).collect();
    order.sort_by(|&a, &b| {
        let (a, b) = (&segments[a], &segments[b]);
        (group_key(a), place(a)).cmp(&(group_key(b), place(b)))
    });
    let mut out: Vec<Group> = vec![];
    for index in order {
        let key = group_key(&segments[index]);
        match out.last_mut() {
            Some(group) if group_key(&segments[group.rows[0]]) == key => {
                group.rows.push(index);
            }
            _ => out.push(Group { rows: vec![index] }),
        }
    }
    out
}

/// `_get_channel_map`: each source's channel, the sources numbered in
/// order of station and id.
pub fn channels(segments: &[Segment]) -> HashMap<&str, i64> {
    let mut places: Vec<(&str, &str)> = segments.iter().map(place).collect();
    places.sort();
    let mut out = HashMap::new();
    for (_, id) in places {
        let next = out.len() as i64;
        out.entry(id).or_insert(next);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::bytes::Stored;
    use crate::io::kernels::mseed::records::{Kind, Stated};

    fn header(id: &str, start_ns: i64, count: u64, rate: f64) -> Header {
        let station = id[..1].to_string();
        Header {
            source_id: format!("FDSN:XX_{id}"),
            network: "XX".into(),
            station,
            location: String::new(),
            seed_channel: "HSF".into(),
            version: 3,
            start_ns,
            rate,
            stated: Stated::Hz(Stored::Double(rate)),
            count,
            kind: Kind::Int,
            encoding: 11,
            publication: 1,
            length: 512,
            offset: 0,
        }
    }

    fn one(count: u64, rate: f64) -> Segment {
        Segment::of(header("A_", 0, count, rate)).unwrap()
    }

    #[test]
    fn rates_are_the_fractions_stated() {
        let hz = |rate| one(1, rate).hz;
        assert_eq!(hz(1.0 / 60.0), Frac::new(1, 60));
        assert_eq!(hz(1000.0 / 3.0), Frac::new(1000, 3));
        assert_eq!(hz(99.98), Frac::new(4999, 50));
        assert_eq!(hz(33.333_333), Frac::new(33_333_333, 1_000_000));
        // what a factor and a multiplier state, past a simple fraction
        let slow = Frac::new(1, 600_000);
        assert_eq!(Stated::Ratio(slow).hz().unwrap(), slow);
        // a blockette 100's, by the digits of single precision
        let single = Stated::Hz(Stored::Single(99.967));
        assert_eq!(single.hz().unwrap(), Frac::new(99_967, 1000));
        // a period, of few digits or worked out of a rate of few
        for (seconds, hz) in [
            (100.003, Frac::new(1000, 100_003)),
            (123_457.0, Frac::new(1, 123_457)),
            (1.0 / (1.0 / 49.0), Frac::new(1, 49)),
        ] {
            assert_eq!(Stated::Period(seconds).hz().unwrap(), hz, "{seconds}");
        }
    }

    #[test]
    fn steps_leave_a_grid_its_room() {
        let short = Frac::new(333_333, 10_000);
        assert_eq!(step(short, 1 << 40), short.recip());
        for (rate, count) in [
            (99.999_234_567_890_12, 1),
            (99.999_234_567_890_12, 10_000),
            (99.999_234_567_890_12, 1_000_000_000),
            (1_732_611.229_455_019_3, 100),
            // a whole number of nanoseconds, a fraction of one off in all
            (1_000.000_000_000_000_1, 4_000_000_000),
            (1.000_000_000_000_001e-9, 10),
        ] {
            let hz = one(count, rate).hz;
            let exact = step_ns(hz).unwrap();
            let held = step(hz, count).checked_mul(Frac::int(NS_PER_S)).unwrap();
            assert!(held != exact && agree(held, exact, count), "{rate}");
            let room = i128::from(i64::MAX);
            assert!(
                held.den * i128::from(count) <= room && held.num <= room,
                "{rate}"
            );
        }
        // traces of one rate are joined by one step, whatever their counts
        let third = one(1, 1e6 / 3.0).hz;
        assert_eq!(step(third, 3_600), Frac::new(3, 1_000_000));
        let measured = one(1, 99.999_234_567_890_12).hz;
        let day = step(measured, 8_640_000);
        assert_eq!(step(measured, 1), day);
        assert!(day.den <= JOINED * NS_PER_S);
        // a rate no fraction near holds: the grid refuses its own step
        let past = one(1, 99.999_234_567_890_12).hz;
        assert_eq!(step(past, 1 << 62), past.recip());
    }

    /// The segments of records that start at `starts` ns, each of ten
    /// samples at 1 kHz, as the places in the file of their records.
    fn places(starts: &[i64]) -> Vec<Vec<u64>> {
        let records = starts.iter().zip(0..).map(|(&start, offset)| Header {
            offset,
            ..header("A_", start, 10, 1000.0)
        });
        let found = segments(records.collect()).unwrap();
        (found.iter())
            .map(|s| s.records.iter().map(|r| r.offset).collect())
            .collect()
    }

    #[test]
    fn a_record_goes_on_within_half_a_sample_of_the_last_ones_end() {
        let (ms, half) = (1_000_000i64, 500_000i64);
        for off in [-half, -1, 0, 1, half] {
            assert_eq!(places(&[0, 10 * ms + off]), [vec![0, 1]], "{off}");
        }
        for off in [-half - 1, half + 1, 10 * ms, -5 * ms] {
            assert_eq!(places(&[0, 10 * ms + off]).len(), 2, "{off}");
        }
        // of the last one's, however far a clock drifts from the first's
        let drifting: Vec<i64> = (0..100).map(|k| k * (10 * ms + half)).collect();
        assert_eq!(places(&drifting).len(), 1);
        // 1009 samples at 1024 Hz end at .5 ns, and a step is 976562.5 ns
        let half = one(1009, 1024.0);
        let follows = |at| half.followed_by(&header("A_", at, 1, 1024.0)).unwrap();
        assert!(follows(985_351_562 + 488_281) && !follows(985_351_562 + 488_282));
    }

    #[test]
    fn overlapping_windows_go_by_the_order_in_the_file() {
        let at = |records: std::ops::Range<i64>, off: i64| {
            records
                .map(move |k| k * 10_000_000 + off)
                .collect::<Vec<i64>>()
        };
        // two windows of one recording, whose records start together, or
        // some microseconds beside each other
        for off in [-3_000, 0, 3_000] {
            let windows = [at(0..4, 0), at(2..6, off)];
            assert_eq!(places(&windows.concat()), [[0, 1, 2, 3], [4, 5, 6, 7]]);
            let [first, second] = windows;
            assert_eq!(
                places(&[second, first].concat()),
                [[4, 5, 6, 7], [0, 1, 2, 3]]
            );
        }
        // records out of order in the file, and a channel twice over
        assert_eq!(places(&[at(3..4, 0), at(0..3, 0)].concat()), [[1, 2, 3, 0]]);
        let backward: Vec<i64> = at(0..5, 0).into_iter().rev().collect();
        assert_eq!(places(&backward), [[4, 3, 2, 1, 0]]);
        assert_eq!(
            places(&[at(0..2, 0), at(0..2, 0)].concat()),
            [[0, 1], [2, 3]]
        );
    }

    #[test]
    fn records_of_another_kind_do_not_go_on() {
        let next = |change: fn(&mut Header)| {
            let mut next = header("A_", 10_000_000, 10, 1000.0);
            change(&mut next);
            let found = segments(vec![header("A_", 0, 10, 1000.0), next]).unwrap();
            (found.len(), found[0].encoding, found[0].length)
        };
        assert_eq!(next(|_| ()), (1, Some(11), 512));
        for change in [
            (|h| h.kind = Kind::Float) as fn(&mut Header),
            |h| h.version = 2,
            |h| h.source_id.push('Z'),
            |h| {
                h.rate = 1000.001;
                h.stated = Stated::Hz(Stored::Double(h.rate));
            },
        ] {
            assert_eq!(next(change), (2, Some(11), 512));
        }
        // how they are packed says nothing of the samples
        assert_eq!(next(|h| h.encoding = 10), (1, None, 512));
        assert_eq!(next(|h| h.length = 4096), (1, Some(11), 4096));
    }

    #[test]
    fn records_of_one_double_and_two_rates_stand_apart() {
        // 1/3 Hz in single precision, with its factor and multiplier and
        // with others
        let single = f64::from(1.0f32 / 3.0);
        let mut exact = header("A_", 0, 10, single);
        exact.stated = Stated::Ratio(Frac::new(1, 3));
        let mut beside = header("B_", 0, 10, single);
        let after = header("A_", 30 * NS_PER_S as i64, 10, single);
        let apart = segments(vec![exact.clone(), after.clone()]).unwrap();
        assert_eq!(apart.len(), 2);
        let shared = |headers| groups(&segments(headers).unwrap()).len();
        assert_eq!(shared(vec![exact.clone(), beside.clone()]), 2);
        beside.stated = exact.stated;
        assert_eq!(shared(vec![exact, beside]), 1);
    }

    #[test]
    fn contiguous_records_merge_and_gaps_split() {
        let ms = 1_000_000;
        let mut headers = vec![
            header("B_", 10 * ms, 10, 1000.0),
            header("A_", 0, 10, 1000.0),
            header("A_", 10 * ms, 5, 1000.0),
            header("A_", 30 * ms, 5, 1000.0),
            header("B_", 0, 10, 1000.0),
            header("C_", 0, 10, 500.0),
        ];
        // each record's place in the file its offset
        for (at, h) in headers.iter_mut().enumerate() {
            h.offset = at as u64;
        }
        let segments = segments(headers).unwrap();
        let shown: Vec<_> = segments
            .iter()
            .map(|s| (s.records.iter().map(|r| r.offset).collect(), s.count))
            .collect();
        assert_eq!(
            shown,
            [
                (vec![1u64, 2], 15),
                (vec![3], 5),
                (vec![4, 0], 20),
                (vec![5], 10)
            ]
        );
        // one group a key, the channels numbered across them
        let groups = groups(&segments);
        let rows: Vec<_> = groups.iter().map(|g| g.rows.clone()).collect();
        // by start, then rate, then count
        assert_eq!(rows, [vec![3], vec![0], vec![2], vec![1]]);
        let channels = channels(&segments);
        assert_eq!(channels["FDSN:XX_A_"], 0);
        assert_eq!(channels["FDSN:XX_C_"], 2);
        assert_eq!(groups[1].key(&segments), "v3:XX..HSF:0:1000:15");
    }
}
