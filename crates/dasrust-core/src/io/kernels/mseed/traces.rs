//! A file's records as patches. Each source's records that go on where one
//! another end are one segment: a recording, whose first record gives its
//! start and whose records state its rate. dascore's reader
//! (`dascore.io.mseed.utils`) joins records of one grid alone
//! (`docs/deviations.md`, "A MiniSEED recording is one patch"). The rest is
//! its mapping: the segments agreeing on their group key are one patch
//! (`_group_segments`) with a row each in channel order, but those of one
//! source, which dascore gives rows of one patch, are in patches apart; and
//! each source has an integer channel across the file (`_get_channel_map`).

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeSet, HashMap};

use super::records::{Header, Piece};
use crate::io::decline::{Decline, Result};
use crate::values::Frac;
use crate::values::ids::digest;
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
    /// The records' publication version; None where it changes.
    pub publication: Option<u8>,
    /// Which it is, from 0, of the runs of its source, rate and sample type
    /// that the file begins at one time (`Runs::joined`).
    copy: usize,
}

/// The step of a rate in nanoseconds; None past the fractions held.
pub fn step_ns(hz: Frac) -> Option<Frac> {
    Frac::int(NS_PER_S).checked_div(hz)
}

/// Whether two steps in nanoseconds place each of `count` samples within
/// a nanosecond.
fn agree(a: Frac, b: Frac, count: u64) -> bool {
    let off = (a.checked_sub(b)).and_then(|x| x.abs().checked_mul(Frac::int(count.into())));
    off.is_some_and(|x| x.num < x.den)
}

/// The largest denominator of a step in nanoseconds that leaves room to
/// join traces: a grid counts 9 * 10^10 samples of it, 29 years at 100 Hz.
const JOINED: i128 = 100_000_000;

/// A step of `count` samples in seconds, of one in nanoseconds. A grid's
/// terms in nanoseconds, and its count times its denominator, are held in
/// 64 bits: for a step of more digits, a fraction near it that leaves them
/// the room, where that moves no sample by a nanosecond; of those, one
/// traces of the rate are joined by.
fn held(ns: Frac, count: u64) -> Option<Frac> {
    let room = i128::from(i64::MAX) / i128::from(count).max(ns.floor() + 1);
    let near = [room.min(JOINED), room].into_iter().find_map(|most| {
        let near = ns.limit_denominator(most).filter(|x| x.num > 0)?;
        agree(near, ns, count).then_some(near)
    })?;
    Some(Frac::new(near.num, near.den * NS_PER_S))
}

/// The step in seconds of `count` samples at a rate (`held`).
fn step(hz: Frac, count: u64) -> Frac {
    (step_ns(hz).and_then(|ns| held(ns, count))).unwrap_or_else(|| hz.recip())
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
            publication: Some(first.publication),
            copy: 0,
            first,
        }
    }

    /// Its step, in nanoseconds.
    fn step(&self) -> Result<Frac> {
        step_ns(self.hz).ok_or_else(|| Decline::new("a duration past the fractions held"))
    }

    /// The step in seconds its samples are counted by: the one its records
    /// state, where that keeps its end (`keeps`), else the even one from its
    /// first record's start to its last one's end.
    fn grid(&self) -> Frac {
        let stated = step(self.hz, self.count);
        if self.keeps(stated) {
            return stated;
        }
        let whole = (self.ends().ok()).map(|end| end - i128::from(self.first.start_ns));
        (whole.filter(|&ns| ns > 0))
            .and_then(|ns| held(Frac::new(ns, self.count.into()), self.count))
            .unwrap_or(stated)
    }

    /// Whether a step in seconds, counted from its start, ends it within a
    /// fifth of a step (`MAX_SHIFT`) of its last record's end.
    fn keeps(&self, step: Frac) -> bool {
        let step = step.checked_mul(Frac::int(NS_PER_S));
        let due = step.and_then(|x| x.checked_mul(Frac::int(self.count.into())));
        let off = due.zip(self.ends().ok()).and_then(|(due, end)| {
            let off = Frac::int(end - i128::from(self.first.start_ns)).checked_sub(due)?;
            off.abs().checked_mul(Frac::int(5))
        });
        off.zip(step).is_some_and(|(off, step)| off <= step)
    }

    /// Where its last record ends, to a nanosecond.
    fn ends(&self) -> Result<i128> {
        (self.step()?.checked_mul(Frac::int(self.last.1.into())))
            .and_then(|lasts| lasts.round().checked_add(self.last.0.into()))
            .ok_or_else(|| Decline::new("a duration past the fractions held"))
    }

    /// Whether a record goes on from its end: one of its source, version,
    /// sample type and rate that starts within half a sample of it.
    pub fn followed_by(&self, next: &Header) -> Result<bool> {
        let first = &self.first;
        let same = first.source_id == next.source_id
            && first.version == next.version
            && first.kind == next.kind
            && (first.stated == next.stated || self.hz == next.stated.hz()?);
        if !same {
            return Ok(false);
        }
        let (step, (start, count)) = (self.step()?, self.last);
        // in nanoseconds times the step's denominator; one past 128 bits
        // is far off
        let apart = (i128::from(next.start_ns) - i128::from(start)).checked_mul(step.den);
        let twice = (apart.zip(step.num.checked_mul(count.into())))
            .and_then(|(apart, lasts)| apart.checked_sub(lasts))
            .and_then(|off| off.checked_abs()?.checked_mul(2));
        Ok(twice.is_some_and(|off| off <= step.num))
    }

    /// Go on with a segment that follows it.
    fn extend(&mut self, next: Segment) {
        let moved = next.records.into_iter().map(|piece| Piece {
            at: self.count + piece.at,
            ..piece
        });
        self.records.extend(moved);
        self.last = next.last;
        self.count += next.count;
        self.publication = (self.publication).filter(|_| self.publication == next.publication);
    }

    /// Go on with a record that follows it.
    pub fn push(&mut self, next: Header) {
        self.extend(Segment::at(next, self.hz));
    }
}

/// A file's segments as its records are told, in their order in it. A
/// record goes on the one before it of its source, which tells apart two
/// windows of one recording that overlap, their records starting together.
#[derive(Default)]
pub struct Runs {
    runs: Vec<Segment>,
    /// The segment of each source's last record so far.
    latest: HashMap<String, usize>,
}

impl Runs {
    /// The run a record goes on.
    fn followed_by(&mut self, next: &Header) -> Result<Option<&mut Segment>> {
        let Some(&at) = self.latest.get(&next.source_id) else {
            return Ok(None);
        };
        let run = &mut self.runs[at];
        Ok(run.followed_by(next)?.then_some(run))
    }

    fn start(&mut self, run: Segment) {
        (self.latest).insert(run.first.source_id.clone(), self.runs.len());
        self.runs.push(run);
    }

    /// The file's next record.
    fn record(&mut self, next: Header) -> Result<()> {
        match self.followed_by(&next)? {
            Some(run) => run.push(next),
            None => self.start(Segment::of(next)?),
        }
        Ok(())
    }

    /// The file's next records, that follow each other.
    pub fn records(&mut self, next: Segment) -> Result<()> {
        match self.followed_by(&next.first)? {
            Some(run) => run.extend(next),
            None => self.start(next),
        }
        Ok(())
    }

    /// The recordings, in order of their sources' ids and their starts.
    /// What the file's order leaves apart, as records out of order in it,
    /// goes on the segment whose end is nearest its start: of those as
    /// near, the one the file holds last before it.
    pub fn joined(mut self) -> Result<Vec<Segment>> {
        // counted before they are joined, as records added at the end of the
        // file may join any of them, and none begins another way for it
        let mut before = HashMap::new();
        for run in &mut self.runs {
            let h = &run.first;
            let rate = h.rate.to_bits();
            let alike = (
                h.version,
                h.source_id.clone(),
                h.start_ns,
                rate,
                h.kind.code(),
            );
            let next = before.entry(alike).or_insert(0);
            run.copy = *next;
            *next += 1;
        }
        let mut out = joined(self.runs)?;
        out.sort_by(|a, b| place_in_time(a).cmp(&place_in_time(b)));
        Ok(out)
    }
}

/// The recordings of a file's records (`Runs`).
pub fn segments(headers: Vec<Header>) -> Result<Vec<Segment>> {
    let mut runs = Runs::default();
    for next in headers {
        runs.record(next)?;
    }
    runs.joined()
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
        let h = &s.first;
        let rate = (s.hz.num, s.hz.den);
        (&h.source_id, h.version, h.kind.code(), rate)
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
        let at = match nearest(&ends, &run.first) {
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
        ends.insert((out[at].ends()?, last, at));
    }
    Ok(out)
}

/// The end nearest a record's start: of those as near, the last before it
/// in the file, or else the first after.
fn nearest(ends: &BTreeSet<(i128, u64, usize)>, next: &Header) -> Option<(i128, u64, usize)> {
    let (start, place) = (i128::from(next.start_ns), next.offset);
    let before = ends.range(..(start, 0, 0)).next_back();
    let after = ends.range((start, 0, 0)..).next();
    (before.into_iter().chain(after))
        .filter_map(|&(end, ..)| {
            let held = ends.range((end, 0, 0)..(end, place, 0)).next_back();
            held.or_else(|| ends.range((end, place, 0)..).next())
                .copied()
        })
        .min_by_key(|&(end, last, _)| ((end - start).abs(), last > place, Reverse(last)))
}

/// `_get_group_key`, compared field by field as its dataclass orders them,
/// and the rate stated after its double; then the sample type.
fn group_key(segment: &Segment) -> impl Ord + use<'_> {
    let h = &segment.first;
    let rate = (Rate(h.rate), segment.hz.num, segment.hz.den);
    let codes = (&h.network, &h.location, &h.channel);
    let kind = h.kind.code();
    (h.version, codes, h.start_ns, rate, segment.count, kind)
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
/// the file's, in channel order, and the step in seconds of their samples.
pub struct Group {
    pub rows: Vec<usize>,
    pub step: Frac,
    /// Its patch's key.
    pub key: String,
}

/// The key of a group's patch: `_source_patch_key` without its count of
/// samples, its rate as `.17g` writes it, then its sample type, `@` and its
/// step in nanoseconds, and a digest of its rows' source ids, each with
/// its `copy` where it is not the first. Records
/// added at the end of the file leave it as it is. dascore's reader joins fewer
/// records, and would have other rows by the same key; so would a file that a
/// source was added to, where the key did not tell its rows.
fn key(segments: &[Segment], rows: &[usize], step: Frac) -> String {
    let h = &segments[rows[0]].first;
    let step = Frac::new(step.num * NS_PER_S, step.den);
    // (no id holds a zero byte: `records::header`)
    let ids: Vec<_> = (rows.iter())
        .map(
            |&row| match (&segments[row].first.source_id, segments[row].copy) {
                (id, 0) => id.clone(),
                (id, copy) => format!("{id}\0\0{copy}"),
            },
        )
        .collect();
    let digest = &digest(&[ids.join("\0").as_bytes()])[..16];
    format!(
        "v{}:{}.{}.{}:{}:{}:{}@{}/{}:{digest}",
        h.version,
        h.network,
        h.location,
        h.channel,
        h.start_ns,
        format_g(h.rate, 17),
        h.kind.code(),
        step.num,
        step.den,
    )
}

/// The station and id a segment's rows are ordered by.
pub fn place(segment: &Segment) -> (&str, &str) {
    let h = &segment.first;
    (&h.station, &h.source_id)
}

/// The steps fitted to a file's recordings so far, by the start, rate and
/// count of those they were fitted to.
type Fitted = HashMap<(i64, Frac, u64), Vec<Frac>>;

/// The step of a recording's samples: the one its records state, where that
/// keeps its end, or one fitted to it (`Segment::grid`). Of those fitted, an
/// earlier recording's that keeps its end too: the channels of one clock are
/// fitted one step, not each its own.
fn step_of(segment: &Segment, fitted: &mut Fitted) -> Frac {
    let own = segment.grid();
    if own == step(segment.hz, segment.count) {
        return own;
    }
    let alike = (segment.first.start_ns, segment.hz, segment.count);
    let before = fitted.entry(alike).or_default();
    if let Some(&one) = before.iter().find(|&&x| segment.keeps(x)) {
        return one;
    }
    before.push(own);
    own
}

/// `_group_segments`: the segments sorted by group key, station and id,
/// those of one key and step a group. The rows of a group are of different
/// sources, so the recordings of one that a file holds twice are in groups
/// of their own.
pub fn groups(segments: &[Segment]) -> Vec<Group> {
    let mut order: Vec<usize> = (0..segments.len()).collect();
    order.sort_by(|&a, &b| {
        let (a, b) = (&segments[a], &segments[b]);
        let ends = |s: &Segment| s.records.last().map(|record| record.offset);
        (group_key(a), place(a), ends(a)).cmp(&(group_key(b), place(b), ends(b)))
    });
    let mut out: Vec<Group> = vec![];
    // where the groups of the key at hand begin
    let mut begin = 0;
    let mut fitted = Fitted::new();
    for index in order {
        let segment = &segments[index];
        let before = out.last().map(|group| &segments[group.rows[0]]);
        if before.is_some_and(|before| group_key(before) != group_key(segment)) {
            begin = out.len();
        }
        let step = step_of(segment, &mut fitted);
        // (a source's segments of one key follow each other)
        let held = |g: &Group| {
            let last = g.rows.last().expect("a group has a row");
            segments[*last].first.source_id == segment.first.source_id
        };
        let mut alike = out[begin..].iter_mut().filter(|g| g.step == step);
        match alike.find(|g| !held(g)) {
            Some(group) => group.rows.push(index),
            None => {
                out.push(Group {
                    rows: vec![index],
                    step,
                    key: String::new(),
                });
            }
        }
    }
    for group in &mut out {
        group.key = key(segments, &group.rows, group.step);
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
            channel: "HSF".into(),
            version: 3,
            start_ns,
            rate,
            stated: Stated::Hz(Stored::Double(rate)),
            count,
            kind: Kind::Int,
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
        // three records at 30 Hz, ends and half steps in thirds
        let one = one(1, 30.0);
        let follows = |at| one.followed_by(&header("A_", at, 1, 30.0)).unwrap();
        assert!(follows(50_000_000) && !follows(50_000_001));
        assert!(follows(16_666_667) && !follows(16_666_666));
        // a step past what a comparison holds
        let long = Segment::of(Header {
            stated: Stated::Ratio(Frac::new(1, 1 << 97)),
            ..header("A_", 0, 1, 0.5f64.powi(97))
        });
        let long = long.unwrap();
        assert!(!long.followed_by(&long.first).unwrap());
    }

    #[test]
    fn a_recording_far_off_its_rate_has_the_step_to_its_end() {
        // ten records of ten samples at 1 kHz, the last one off by `off` ns
        let drifting = |name, off: i64| {
            (0..10).map(move |k| header(name, k * 10_000_000 + off * k / 9, 10, 1000.0))
        };
        let fitted = |off: i128| Frac::new(100_000_000 + off, 100 * NS_PER_S);
        let step = |off| {
            let found = segments(drifting("A_", off).collect()).unwrap();
            assert_eq!(found.len(), 1, "{off}");
            found[0].grid()
        };
        for off in [0, 200_000, -200_000] {
            assert_eq!(step(off), Frac::new(1, 1000), "{off}");
        }
        for off in [200_001, -200_001, 3_000_000] {
            assert_eq!(step(off), fitted(off.into()), "{off}");
        }
        // channels of one patch share a step: the one stated, or one
        // fitted to the first of those whose ends it keeps
        let channels = [
            ("A_", 250_000),
            ("B_", 450_000),
            ("C_", 0),
            ("D_", 200_000),
            ("E_", 450_501),
        ];
        let headers = channels.iter().flat_map(|&(name, off)| drifting(name, off));
        let segments = segments(headers.collect()).unwrap();
        let groups = groups(&segments);
        let found: Vec<_> = groups.iter().map(|g| (g.rows.clone(), g.step)).collect();
        assert_eq!(
            found,
            [
                (vec![0, 1], fitted(250_000)),
                (vec![2, 3], fitted(0)),
                (vec![4], fitted(450_501)),
            ]
        );
        let keys: Vec<_> = groups.iter().map(|g| g.key.clone()).collect();
        let shared = "v3:XX..HSF:0:1000:i@";
        for (key, step) in keys.iter().zip(["1002500/1", "1000000/1", "100450501/100"]) {
            assert!(key.starts_with(&format!("{shared}{step}:")), "{key}");
        }
    }

    #[test]
    fn the_components_of_one_clock_have_one_step() {
        // ten records of ten samples at 1 kHz, the last one off by `off` ns
        let drifting = |channel: &'static str, start: i64, off: i64| {
            (0..10).map(move |k| {
                let at = start + k * 10_000_000 + off * k / 9;
                Header {
                    channel: channel.into(),
                    ..header(channel, at, 10, 1000.0)
                }
            })
        };
        let fitted = |off: i128| Frac::new(100_000_000 + off, 100 * NS_PER_S);
        let second = NS_PER_S as i64;
        let channels = [
            ("AE", 0, 3_000_000, fitted(3_000_000)),
            ("AN", 0, 3_000_100, fitted(3_000_000)),
            // more than a fifth of a step from it
            ("AZ", 0, 3_300_000, fitted(3_300_000)),
            // kept by the rate it states, though by the first one's too
            ("BE", second, 250_000, fitted(250_000)),
            ("BN", second, 190_000, fitted(0)),
            // another start
            ("CE", 2 * second, 250_100, fitted(250_100)),
        ];
        let headers = channels
            .iter()
            .flat_map(|&(c, at, off, _)| drifting(c, at, off));
        let segments = segments(headers.collect()).unwrap();
        let groups = groups(&segments);
        let found: Vec<_> = (groups.iter())
            .map(|g| (&segments[g.rows[0]].first.channel[..], g.step))
            .collect();
        assert_eq!(found, channels.map(|(channel, _, _, step)| (channel, step)));
    }

    #[test]
    fn a_source_is_in_a_patch_once() {
        let ids = ["A_", "B_", "B_", "C_", "B_", "C_"];
        let headers = ids.iter().zip(0..).map(|(id, offset)| Header {
            offset,
            ..header(id, 0, 10, 100.0)
        });
        // (a file's records of one time, which follow none of their own)
        let segments = segments(headers.collect()).unwrap();
        let groups = groups(&segments);
        let rows: Vec<_> = groups.iter().map(|g| g.rows.clone()).collect();
        assert_eq!(rows, [vec![0, 1, 4], vec![2, 5], vec![3]]);
        let keys: Vec<_> = groups.iter().map(|g| g.key.clone()).collect();
        let key = |ids: &str| {
            let rows = digest(&[ids.as_bytes()]);
            format!("v3:XX..HSF:0:100:i@10000000/1:{}", &rows[..16])
        };
        let [a, b, c] = [0, 1, 4].map(|k: usize| segments[k].first.source_id.clone());
        assert_eq!(
            keys,
            [
                key(&[&*a, &b, &c].join("\0")),
                key(&format!("{b}\0\01\0{c}\0\01")),
                key(&format!("{b}\0\02")),
            ]
        );
    }

    #[test]
    fn a_patch_that_grows_keeps_its_key() {
        // a source held twice over one time, the second longer; then records
        // that make the first the longest, and a piece after a gap
        let records = [(0, 10), (0, 12), (100, 10), (500, 10)].iter().zip(0..);
        let headers = |n: usize| {
            let headers = records
                .clone()
                .take(n)
                .map(|(&(ms, count), offset)| Header {
                    offset,
                    ..header("A_", ms * 1_000_000, count, 100.0)
                });
            segments(headers.collect()).unwrap()
        };
        let keys = |n: usize| -> Vec<(u64, String)> {
            let segments = headers(n);
            let of = |g: &Group| (segments[g.rows[0]].first.offset, g.key.clone());
            let mut keys: Vec<_> = groups(&segments).iter().map(of).collect();
            keys.sort();
            keys
        };
        let (two, all) = (keys(2), keys(4));
        assert_ne!(two[0].1, two[1].1);
        assert_eq!(headers(4)[0].count, 20);
        assert_eq!(all[..2], two);
        assert_eq!(all.len(), 3);
    }

    #[test]
    fn records_added_leave_the_other_recordings_keys() {
        // the ids, starts in ms and counts of a file's records, the last one
        // added; and the counts of the recordings that keep their keys
        type Records = [(&'static str, i64, u64); 4];
        let cases: [(Records, &[u64]); 2] = [
            // B goes on, and is as long as the first of A
            (
                [("B_", 0, 20), ("A_", 0, 40), ("A_", 0, 60), ("B_", 200, 20)],
                &[60],
            ),
            // one comes late, before the first of three
            (
                [
                    ("A_", 1000, 20),
                    ("A_", 1000, 40),
                    ("A_", 1000, 60),
                    ("A_", 0, 100),
                ],
                &[40, 60],
            ),
        ];
        for (records, kept) in cases {
            let keys = |n: usize| -> HashMap<String, u64> {
                let headers = (records[..n].iter().zip(0..)).map(|(&(id, ms, count), offset)| {
                    let alone = header(id, ms * 1_000_000, count, 100.0);
                    Header { offset, ..alone }
                });
                let segments = segments(headers.collect()).unwrap();
                let of = |g: &Group| (g.key.clone(), segments[g.rows[0]].count);
                groups(&segments).iter().map(of).collect()
            };
            let (before, after) = (keys(3), keys(4));
            assert_eq!(before.len(), 3);
            let mut same: Vec<_> = (before.iter())
                .filter_map(|(key, &count)| Some((count, *after.get(key)?)))
                .collect();
            same.sort();
            let wanted: Vec<_> = kept.iter().map(|&count| (count, count)).collect();
            assert_eq!(same, wanted);
        }
    }

    #[test]
    fn rows_are_of_one_sample_type() {
        let kinds = [
            ("A_", Kind::Int),
            ("B_", Kind::Float),
            ("C_", Kind::Int),
            ("D_", Kind::Text),
        ];
        let headers = kinds.iter().map(|&(id, kind)| Header {
            kind,
            ..header(id, 0, 10, 100.0)
        });
        let segments = segments(headers.collect()).unwrap();
        let groups = groups(&segments);
        let rows: Vec<_> = groups.iter().map(|g| g.rows.clone()).collect();
        assert_eq!(rows, [vec![1], vec![0, 2], vec![3]]);
        let keys: Vec<_> = groups.iter().map(|g| g.key.clone()).collect();
        for (key, kind) in keys.iter().zip(["f", "i", "t"]) {
            let start = format!("v3:XX..HSF:0:100:{kind}@10000000/1:");
            assert!(key.starts_with(&start), "{key}");
        }
    }

    #[test]
    fn a_rate_is_the_fraction_stated() {
        // a factor of 5 and a multiplier of -3, and the other way about
        let stated = |rate: f64, start| Header {
            stated: Stated::Ratio(Frac::new(5, 3)),
            ..header("A_", start, 5, rate)
        };
        let (a, b) = (5.0 / 3.0, 1.0 / 3.0 * 5.0);
        assert!(a != b, "doubles apart");
        let found = segments(vec![stated(a, 0), stated(b, 3_000_000_000)]).unwrap();
        assert_eq!(found.len(), 1);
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
        // the last of two as near, before its start and after
        for off in [-10_000, 0, 10_000] {
            let found = places(&[0, 0, 50_000_000, 10_000_000 + off]);
            assert_eq!(found, [vec![0], vec![1, 3], vec![2]], "{off}");
        }
    }

    #[test]
    fn records_told_together_are_read_as_those_told_one_by_one() {
        let records: Vec<Header> = (0..40i64)
            .map(|k| Header {
                offset: k as u64,
                // of two sources, with a gap, drifting
                ..header(
                    ["A_", "B_"][k as usize % 2],
                    k / 2 * 10_000_300 + k / 30 * 9_000_000,
                    10,
                    1000.0,
                )
            })
            .collect();
        let whole = segments(records.clone()).unwrap();
        assert_eq!(whole.len(), 4);
        let mut runs = Runs::default();
        for pair in [0, 1].map(|k| records.iter().skip(k).step_by(2).collect::<Vec<_>>()) {
            for few in pair.chunks(5) {
                let mut run = Segment::of(few[0].clone()).unwrap();
                for &next in &few[1..] {
                    match run.followed_by(next).unwrap() {
                        true => run.push(next.clone()),
                        false => {
                            runs.records(std::mem::replace(
                                &mut run,
                                Segment::of(next.clone()).unwrap(),
                            ))
                            .unwrap();
                        }
                    }
                }
                runs.records(run).unwrap();
            }
        }
        let shown = |s: Vec<Segment>| format!("{s:?}");
        assert_eq!(shown(runs.joined().unwrap()), shown(whole));
    }

    #[test]
    fn records_of_another_kind_do_not_go_on() {
        let next = |change: fn(&mut Header)| {
            let mut next = header("A_", 10_000_000, 10, 1000.0);
            change(&mut next);
            let found = segments(vec![header("A_", 0, 10, 1000.0), next]).unwrap();
            found.len()
        };
        assert_eq!(next(|_| ()), 1);
        for change in [
            (|h| h.kind = Kind::Float) as fn(&mut Header),
            |h| h.version = 2,
            |h| h.source_id.push('Z'),
            |h| {
                h.rate = 1000.001;
                h.stated = Stated::Hz(Stored::Double(h.rate));
            },
        ] {
            assert_eq!(next(change), 2);
        }
        // a record's length says nothing of the samples
        assert_eq!(next(|h| h.length = 4096), 1);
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
        // one group a key
        let groups = groups(&segments);
        let rows: Vec<_> = groups.iter().map(|g| g.rows.clone()).collect();
        // by start, then rate, then count
        assert_eq!(rows, [vec![3], vec![0], vec![2], vec![1]]);
        let key = groups[1].key.clone();
        assert!(key.starts_with("v3:XX..HSF:0:1000:i@1000000/1:"), "{key}");
    }
}
