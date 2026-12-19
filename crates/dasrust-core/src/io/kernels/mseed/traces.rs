//! A file's records as dascore's reader maps them to patches
//! (`dascore.io.mseed.utils`): each source's contiguous records one
//! segment (`_coalesce_source_traces`), the segments agreeing on their
//! group key one patch (`_group_segments`) with a row each in channel
//! order, and each source's integer channel across the file
//! (`_get_channel_map`).

use std::cmp::Ordering;
use std::collections::HashMap;

use super::records::{Header, Piece};
use crate::coords::stored::exact_fraction;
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
    /// The records, in time order.
    pub records: Vec<Piece>,
    pub count: u64,
    pub length: usize,
}

/// A record's rate in Hz: the one its factor and multiplier state, else
/// the simple fraction its double stands for (1/3 for 0.3333333333333333),
/// else the decimal Python writes it as, `Fraction(str(rate))`, which is
/// all dascore takes.
pub fn rate(of: &Header) -> Result<Frac> {
    let simple = || exact_fraction(of.rate).flatten().filter(|x| x.num > 0);
    (of.ratio.or_else(simple))
        .or_else(|| shortest_decimal(of.rate))
        .ok_or_else(|| Decline::new("a rate past the fractions held"))
}

/// The step in seconds of `count` samples at a record's rate. A grid's
/// terms in nanoseconds, and its count times its denominator, are held in
/// 64 bits: a step of more digits is the nearest fraction that leaves them
/// the room, where that moves no sample by a nanosecond.
pub fn step(of: &Header, count: u64) -> Result<Frac> {
    let step = rate(of)?.recip();
    let Some(ns) = Frac::int(NS_PER_S).checked_div(rate(of)?) else {
        return Ok(step);
    };
    let room = i128::from(i64::MAX) / i128::from(count).max(ns.num / ns.den + 1);
    let near = ns.limit_denominator(room).unwrap_or(ns);
    // the nearest is less than one part in both denominators off
    if ns.den > room && near.num > 0 && i128::from(count) < near.den * room {
        return Ok(Frac::new(near.num, near.den * NS_PER_S));
    }
    Ok(step)
}

/// `_duration_ns`: nanoseconds of `count` samples, half to even.
fn duration_ns(rate: Frac, count: u64) -> Result<i128> {
    Frac::int(i128::from(count) * 1_000_000_000)
        .checked_div(rate)
        .map(Frac::round)
        .ok_or_else(|| Decline::new("a duration past the fractions held"))
}

/// `_continues`: a record starting at `start` continues a segment ending
/// at `expected`, within a nanosecond where the step is not a whole
/// number of them.
fn continues(expected: i128, start: i64, rate: Frac) -> Result<bool> {
    let step = Frac::int(1_000_000_000)
        .checked_div(rate)
        .ok_or_else(|| Decline::new("a step past the fractions held"))?;
    let tolerance = if step.is_int() { 0 } else { 1 };
    Ok((expected - i128::from(start)).abs() <= tolerance)
}

/// `_can_merge_summaries`: whether a record continues a segment.
pub fn merges(segment: &Segment, next: &Header) -> Result<bool> {
    let first = &segment.first;
    let same = first.rate == next.rate
        && first.version == next.version
        && first.kind == next.kind
        && first.encoding == next.encoding;
    if !same {
        return Ok(false);
    }
    let rate = rate(first)?;
    let expected = i128::from(first.start_ns) + duration_ns(rate, segment.count)?;
    continues(expected, next.start_ns, rate)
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
        out.push(Segment {
            records: vec![next.piece()],
            count: next.count,
            length: next.length,
            first: next,
        });
    }
    Ok(out)
}

/// `_get_group_key`, compared field by field as its dataclass orders them.
fn group_key(segment: &Segment) -> impl Ord + use<'_> {
    let h = &segment.first;
    let rate = Rate(h.rate);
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
    use crate::io::kernels::mseed::records::Kind;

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
            ratio: None,
            count,
            kind: Kind::Int,
            encoding: 11,
            publication: 1,
            length: 512,
            offset: 0,
        }
    }

    fn hz(x: f64) -> Frac {
        rate(&header("A_", 0, 1, x)).unwrap()
    }

    #[test]
    fn rates_are_the_fractions_stated() {
        assert_eq!(hz(1.0 / 60.0), Frac::new(1, 60));
        assert_eq!(hz(1000.0 / 3.0), Frac::new(1000, 3));
        assert_eq!(hz(99.98), Frac::new(4999, 50));
        assert_eq!(hz(33.333_333), Frac::new(33_333_333, 1_000_000));
        // what a factor and a multiplier state, past a simple fraction
        let mut slow = header("A_", 0, 1, 1.0 / 600_000.0);
        slow.ratio = Some(Frac::new(1, 600_000));
        assert_eq!(rate(&slow).unwrap(), Frac::new(1, 600_000));
    }

    #[test]
    fn steps_leave_a_grid_its_room() {
        let measured = header("A_", 0, 1, 99.999_234_567_890_12);
        let exact = rate(&measured).unwrap().recip();
        let short = header("A_", 0, 1, 33.3333);
        assert_eq!(step(&short, 1 << 40).unwrap(), Frac::new(10_000, 333_333));
        for count in [1u64, 10_000, 1_000_000_000] {
            let held = step(&measured, count).unwrap();
            let ns = Frac::new(held.num * NS_PER_S, held.den);
            assert!(ns.den * i128::from(count) <= i64::MAX.into() && ns.num <= i64::MAX.into());
            let last = |step: Frac| step.num * NS_PER_S * i128::from(count) / step.den;
            assert!((last(held) - last(exact)).abs() <= 1, "{count}");
        }
    }

    #[test]
    fn durations_round_half_to_even() {
        // 1009 samples at 1024 Hz end at .5 ns
        let rate = hz(1024.0);
        assert_eq!(duration_ns(rate, 1009).unwrap(), 985_351_562);
        assert_eq!(duration_ns(rate, 3).unwrap(), 2_929_688);
        assert_eq!(duration_ns(hz(0.1), 1).unwrap(), 10_000_000_000);
    }

    #[test]
    fn records_continue_within_a_nanosecond_off_the_grid() {
        let off_grid = hz(1024.0);
        assert!(continues(1000, 1001, off_grid).unwrap());
        assert!(!continues(1000, 1002, off_grid).unwrap());
        let on_grid = hz(1000.0);
        assert!(continues(1000, 1000, on_grid).unwrap());
        assert!(!continues(1000, 999, on_grid).unwrap());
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
