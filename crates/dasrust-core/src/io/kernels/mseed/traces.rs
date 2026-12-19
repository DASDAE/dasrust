//! A file's records as dascore's reader maps them to patches
//! (`dascore.io.mseed.utils`): each source's contiguous records one
//! segment (`_coalesce_source_traces`), the segments agreeing on their
//! group key one patch (`_group_segments`) with a row each in channel
//! order, and each source's integer channel across the file
//! (`_get_channel_map`).

use std::cmp::Ordering;
use std::collections::HashMap;

use super::records::Header;
use crate::io::h5::{Decline, Result};
use crate::values::Frac;
use crate::values::exact::shortest_decimal;
use crate::values::text::format_g;

/// A source's contiguous records: the first one's header stands for it
/// (`_merge_summaries`), with the samples and the longest record of all.
#[derive(Clone, Debug)]
pub struct Segment {
    /// The records, by their place in the scan, in time order.
    pub records: Vec<usize>,
    pub count: u64,
    pub length: usize,
}

impl Segment {
    /// The header standing for the segment.
    pub fn first<'a>(&self, headers: &'a [Header]) -> &'a Header {
        &headers[self.records[0]]
    }
}

/// `Fraction(str(rate))`: the rate in Hz as the decimal Python writes it.
pub fn rate(rate: f64) -> Result<Frac> {
    shortest_decimal(rate).ok_or_else(|| Decline::new("a rate past the fractions held"))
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
fn merges(headers: &[Header], segment: &Segment, next: &Header) -> Result<bool> {
    let first = segment.first(headers);
    let same = first.rate == next.rate
        && first.version == next.version
        && first.kind == next.kind
        && first.encoding == next.encoding;
    if !same {
        return Ok(false);
    }
    let rate = rate(first.rate)?;
    let expected = i128::from(first.start_ns) + duration_ns(rate, segment.count)?;
    continues(expected, next.start_ns, rate)
}

/// `_coalesce_source_traces`: each source's records by start, the
/// contiguous ones merged, sources in order of their ids.
pub fn segments(headers: &[Header]) -> Result<Vec<Segment>> {
    let mut order: Vec<usize> = (0..headers.len()).collect();
    order.sort_by(|&a, &b| {
        let (a, b) = (&headers[a], &headers[b]);
        (&a.source_id, a.start_ns).cmp(&(&b.source_id, b.start_ns))
    });
    let mut out: Vec<Segment> = vec![];
    for index in order {
        let next = &headers[index];
        if let Some(last) = out.last_mut()
            && last.first(headers).source_id == next.source_id
            && merges(headers, last, next)?
        {
            last.records.push(index);
            last.count += next.count;
            last.length = last.length.max(next.length);
            continue;
        }
        out.push(Segment {
            records: vec![index],
            count: next.count,
            length: next.length,
        });
    }
    Ok(out)
}

/// `_get_group_key`, compared field by field as its dataclass orders them.
fn group_key<'a>(headers: &'a [Header], segment: &Segment) -> impl Ord + use<'a> {
    let h = segment.first(headers);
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
    /// The header standing for the patch.
    pub fn first<'a>(&self, headers: &'a [Header], segments: &[Segment]) -> &'a Header {
        segments[self.rows[0]].first(headers)
    }

    /// `_source_patch_key`: the patch's key, its rate as `.17g` writes it.
    pub fn key(&self, headers: &[Header], segments: &[Segment]) -> String {
        let h = self.first(headers, segments);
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
fn place<'a>(headers: &'a [Header], segment: &Segment) -> (&'a str, &'a str) {
    let h = segment.first(headers);
    (&h.station, &h.source_id)
}

/// `_group_segments`: the segments sorted by group key, station and id,
/// each run of one key a group.
pub fn groups(headers: &[Header], segments: &[Segment]) -> Vec<Group> {
    let mut order: Vec<usize> = (0..segments.len()).collect();
    order.sort_by(|&a, &b| {
        let (a, b) = (&segments[a], &segments[b]);
        (group_key(headers, a), place(headers, a)).cmp(&(group_key(headers, b), place(headers, b)))
    });
    let mut out: Vec<Group> = vec![];
    for index in order {
        let key = group_key(headers, &segments[index]);
        match out.last_mut() {
            Some(group) if group_key(headers, &segments[group.rows[0]]) == key => {
                group.rows.push(index);
            }
            _ => out.push(Group { rows: vec![index] }),
        }
    }
    out
}

/// `_get_channel_map`: each source's channel, the sources numbered in
/// order of station and id.
pub fn channels<'a>(headers: &'a [Header], segments: &[Segment]) -> HashMap<&'a str, i64> {
    let mut places: Vec<(&str, &str)> = segments.iter().map(|s| place(headers, s)).collect();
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
            count,
            kind: Kind::Int,
            encoding: 11,
            publication: 1,
            length: 512,
            offset: 0,
        }
    }

    #[test]
    fn durations_round_half_to_even() {
        // 1009 samples at 1024 Hz end at .5 ns
        let rate = rate(1024.0).unwrap();
        assert_eq!(duration_ns(rate, 1009).unwrap(), 985_351_562);
        assert_eq!(duration_ns(rate, 3).unwrap(), 2_929_688);
        assert_eq!(
            duration_ns(super::rate(0.1).unwrap(), 1).unwrap(),
            10_000_000_000
        );
    }

    #[test]
    fn records_continue_within_a_nanosecond_off_the_grid() {
        let off_grid = rate(1024.0).unwrap();
        assert!(continues(1000, 1001, off_grid).unwrap());
        assert!(!continues(1000, 1002, off_grid).unwrap());
        let on_grid = rate(1000.0).unwrap();
        assert!(continues(1000, 1000, on_grid).unwrap());
        assert!(!continues(1000, 999, on_grid).unwrap());
    }

    #[test]
    fn contiguous_records_merge_and_gaps_split() {
        let ms = 1_000_000;
        let headers = [
            header("B_", 10 * ms, 10, 1000.0),
            header("A_", 0, 10, 1000.0),
            header("A_", 10 * ms, 5, 1000.0),
            header("A_", 30 * ms, 5, 1000.0),
            header("B_", 0, 10, 1000.0),
            header("C_", 0, 10, 500.0),
        ];
        let segments = segments(&headers).unwrap();
        let shown: Vec<_> = segments
            .iter()
            .map(|s| (s.records.clone(), s.count))
            .collect();
        assert_eq!(
            shown,
            [
                (vec![1, 2], 15),
                (vec![3], 5),
                (vec![4, 0], 20),
                (vec![5], 10)
            ]
        );
        // one group a key, the channels numbered across them
        let groups = groups(&headers, &segments);
        let rows: Vec<_> = groups.iter().map(|g| g.rows.clone()).collect();
        // by start, then rate, then count
        assert_eq!(rows, [vec![3], vec![0], vec![2], vec![1]]);
        let channels = channels(&headers, &segments);
        assert_eq!(channels["FDSN:XX_A_"], 0);
        assert_eq!(channels["FDSN:XX_C_"], 2);
        assert_eq!(groups[1].key(&headers, &segments), "v3:XX..HSF:0:1000:15");
    }
}
