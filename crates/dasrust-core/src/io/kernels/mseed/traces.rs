//! A file's records as dascore's reader maps them to patches
//! (`dascore.io.mseed.utils`): each source's contiguous records one
//! segment (`_coalesce_source_traces`), the segments agreeing on their
//! group key one patch (`_group_segments`) with a row each in channel
//! order, and each source's integer channel across the file
//! (`_get_channel_map`).

use std::cmp::Ordering;
use std::collections::HashMap;

use super::records::{Header, Piece};
use crate::io::decline::{Decline, Result};
use crate::values::Frac;
use crate::values::exact::shortest_decimal;
use crate::values::text::format_g;
use crate::values::tolerance::NS_PER_S;

/// A source's contiguous records: the first one's header stands for it
/// (`_merge_summaries`), with the samples and the longest record of all;
/// of each record, where it lies and its samples.
#[derive(Clone, Debug)]
pub struct Segment {
    pub first: Header,
    /// The rate its records state, in Hz.
    pub hz: Frac,
    /// How many nanoseconds off its end a record that continues it starts
    /// at the most.
    slack: i128,
    /// The records, in time order.
    pub records: Vec<Piece>,
    pub count: u64,
    pub length: usize,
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
        // `_continues`: none where the step is a whole number of them,
        // dascore counting it by the decimal, `Fraction(str(rate))`
        let decimal = shortest_decimal(first.rate).and_then(step_ns);
        let whole = decimal.is_some_and(Frac::is_int);
        Ok(Segment {
            hz: first.stated.hz()?,
            slack: i128::from(!whole),
            records: vec![first.piece()],
            count: first.count,
            length: first.length,
            first,
        })
    }
}

/// `_can_merge_summaries`: whether a record continues a segment.
pub fn merges(segment: &Segment, next: &Header) -> Result<bool> {
    let first = &segment.first;
    let same = first.rate == next.rate
        && first.version == next.version
        && first.kind == next.kind
        && first.encoding == next.encoding
        && (first.stated == next.stated || segment.hz == next.stated.hz()?);
    if !same {
        return Ok(false);
    }
    // `_duration_ns`: the nanoseconds of its samples, half to even
    let lasts = (step_ns(segment.hz))
        .and_then(|step| step.checked_mul(Frac::int(segment.count.into())))
        .ok_or_else(|| Decline::new("a duration past the fractions held"))?;
    let ends = i128::from(first.start_ns) + lasts.round();
    Ok((ends - i128::from(next.start_ns)).abs() <= segment.slack)
}

/// `_coalesce_source_traces`: each source's records by start (in file
/// order where they tie), the contiguous ones merged, sources in order of
/// their ids. Only each segment's first header is kept.
pub fn segments(mut headers: Vec<Header>) -> Result<Vec<Segment>> {
    // sorted in place: the records' offsets order the ties as they lie
    headers.sort_unstable_by(|a, b| {
        (&a.source_id, a.start_ns, a.offset).cmp(&(&b.source_id, b.start_ns, b.offset))
    });
    let mut out: Vec<Segment> = vec![];
    for next in headers {
        if let Some(last) = out.last_mut()
            && last.first.source_id == next.source_id
            && merges(last, &next)?
        {
            last.records.push(next.piece());
            last.count += next.count;
            last.length = last.length.max(next.length);
            continue;
        }
        out.push(Segment::of(next)?);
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

    /// Whether a record `start` nanoseconds after the first continues it.
    fn follows(segment: &Segment, start: i64) -> bool {
        let next = header("A_", start, 1, segment.first.rate);
        merges(segment, &next).unwrap()
    }

    #[test]
    fn durations_round_half_to_even() {
        // 1009 samples at 1024 Hz end at .5 ns
        let half = one(1009, 1024.0);
        assert!(follows(&half, 985_351_563) && !follows(&half, 985_351_564));
        assert!(follows(&half, 985_351_561) && !follows(&half, 985_351_560));
    }

    #[test]
    fn records_continue_within_a_nanosecond_off_the_decimal_grid() {
        let ms = 1_000_000;
        // 3 ms of 1 kHz; 15 ms of 200/3 Hz, whose decimal's step is no
        // whole number of nanoseconds
        for (rate, ends, slack) in [(1000.0, 3 * ms, 0), (200.0 / 3.0, 45 * ms, 1)] {
            let segment = one(3, rate);
            for off in -2..=2i64 {
                assert_eq!(follows(&segment, ends + off), off.abs() <= slack, "{off}");
            }
        }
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
