//! A stream against the merge: what it hands out is what `merge_with` makes
//! of all that was pushed, whatever the packets, the order they come in and
//! how many are joined on the way in.

use std::task::Poll;
use std::time::Duration;

use super::*;
use crate::{
    Attrs, Data, Label, Merge, Range, Ratio, Samples, Value, base_attrs, exact_time, manager,
    range, same_coords,
};

const SECOND: i64 = 1_000_000_000;
/// A whole minute.
const T0: i64 = 1_700_000_040 * SECOND;

struct Random(u64);

impl Random {
    fn between(&mut self, low: f64, high: f64) -> f64 {
        self.0 = (self.0)
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let unit = ((self.0 ^ (self.0 >> 31)) >> 11) as f64 / (1u64 << 53) as f64;
        low + (high - low) * unit
    }

    fn below(&mut self, n: usize) -> usize {
        self.between(0.0, n as f64) as usize
    }

    fn one<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len())]
    }
}

/// `n` samples of channel `c` from `start`, one every `step`, each sample
/// a number of its own.
fn trace(c: usize, start: i64, step: Ratio<i128>, n: usize) -> Patch {
    let rows = 1 + c % 3;
    let coords = vec![
        (
            "distance",
            None,
            range(c as i64 * 10, 1, rows, None).unwrap(),
        ),
        ("time", None, exact_time(start, step, n).unwrap()),
    ];
    let coords = manager(&["distance", "time"], coords).unwrap();
    let values = (0..rows * n)
        .map(|k| k as f64 + (start - T0) as f64)
        .collect();
    // two channels of each station differ in their distances alone
    let station = Value::from(format!("S{}", c / 2));
    let attrs = base_attrs()
        .into_iter()
        .chain([("station", station), ("tag", "raw".into())]);
    Patch::new(
        Data::from_vec(values, vec![rows, n]).unwrap(),
        coords,
        attrs.collect(),
    )
    .unwrap()
}

/// A trace's part from sample `a` up to `b`, on the grid of the whole.
fn part(of: &Patch, a: i64, b: i64) -> Patch {
    of.iselect(&[("time", Samples::Range(Some(a), Some(b)))])
        .unwrap()
}

/// The time of an even patch's sample `k`.
fn time_of(patch: &Patch, k: i64) -> Option<i64> {
    let times = patch.coords().coord("time").ok()?.numeric()?;
    let label = times.grid()?.grid_labels(&[k], times.num_dtype()).ok()?;
    label.get(0).ns_ticks()
}

fn span(patch: &Patch) -> (i64, i64) {
    let last = patch.coordinate("time").unwrap().len() as i64 - 1;
    (time_of(patch, 0).unwrap(), time_of(patch, last).unwrap())
}

/// Packets of random channels in the order they come, and the longest time
/// from a packet's first sample until it comes: their rates and lengths
/// differ, some repeat samples of the one before, some come late, and gaps
/// lie between.
fn network(random: &mut Random) -> (Vec<Patch>, i64) {
    let mut out = vec![];
    for c in 0..1 + random.below(6) {
        let steps = [
            (SECOND, 50),
            (SECOND, 64 * 3),
            (SECOND, 3),
            (2 * SECOND, 1),
            (7 * SECOND, 1),
        ];
        let (num, den) = random.one(&steps);
        let step = Ratio::new(num.into(), den.into());
        let samples = |seconds: f64| (seconds * den as f64 / (num / SECOND) as f64) as i64;
        let longest = random.one(&[0.5, 2.0, 8.0]);
        let mut start = T0 + random.below(5 * SECOND as usize) as i64;
        while start < T0 + 70 * SECOND {
            let n = 1 + samples(random.between(0.0, 60.0));
            let whole = trace(c, start, step, n as usize);
            let mut at = 0;
            while at < n {
                let end = (at + 1 + samples(random.between(0.0, longest))).min(n);
                let again = random.one(&[0, 0, 0, 1, 5]).min(at);
                let packet = part(&whole, at - again, end);
                let (first, last) = span(&packet);
                out.push((
                    last + random.below(4 * SECOND as usize) as i64,
                    first,
                    packet,
                ));
                at = end;
            }
            let gap = 2.0 * num as f64 / den as f64 + random.between(0.0, 15.0 * SECOND as f64);
            start = span(&whole).1 + gap as i64;
        }
    }
    out.sort_by_key(|(comes, ..)| *comes);
    let longest = out
        .iter()
        .map(|(comes, first, _)| comes - first)
        .max()
        .unwrap();
    (
        out.into_iter().map(|(.., packet)| packet).collect(),
        longest,
    )
}

/// Two patches are the same but for their ids and history.
fn assert_same(a: &Patch, b: &Patch, what: &str) {
    let attrs = |p: &Patch| -> Vec<_> {
        let kept = |name: &str| !["data_id", "origin_id", "history"].contains(&name);
        let attrs = p.attrs().iter().filter(|(name, _)| kept(name));
        attrs.map(|(k, v)| (k.to_string(), v.clone())).collect()
    };
    assert_eq!(span(a), span(b), "{what}: times");
    assert_eq!(attrs(a), attrs(b), "{what}: attrs");
    let (x, y) = (a.view::<f64>().unwrap(), b.view::<f64>().unwrap());
    assert!(x == y, "{what}: samples");
    let same = same_coords(a.coords(), b.coords()).unwrap();
    assert!(same, "{what}: {:?} for {:?}", a.coords(), b.coords());
}

fn patches(spool: &Spool) -> Vec<Patch> {
    spool.iter().collect::<Result<_>>().unwrap()
}

/// The patches of one channel after another, each one's in the order given.
fn by_channel(patches: Vec<Patch>) -> Vec<Patch> {
    let label = |p: &Patch| match p.coordinate("distance").unwrap().start().unwrap() {
        Some(Label::Int(first)) => first,
        other => panic!("a distance of {other:?}"),
    };
    let mut out = patches;
    out.sort_by_key(label);
    out
}

fn assert_alike(made: Vec<Patch>, expected: Vec<Patch>, what: &str) {
    let (made, expected) = (by_channel(made), by_channel(expected));
    for (i, (a, b)) in made.iter().zip(&expected).enumerate() {
        assert_same(a, b, &format!("{what}, patch {i}"));
    }
    assert_eq!(made.len(), expected.len(), "{what}");
}

/// The samples of one patch after another, where they are numbers.
fn numbers(patches: &[Patch]) -> Vec<usize> {
    let samples = patches.iter().map(|p| p.view::<f64>().unwrap());
    samples
        .flat_map(|view| view.iter().map(|&k| k as usize).collect::<Vec<_>>())
        .collect()
}

/// The windows that are due now.
fn due(windows: &mut Windows) -> Vec<Vec<Patch>> {
    let mut out = vec![];
    while let Poll::Ready(Some(window)) = windows.next_within(Duration::ZERO) {
        out.push(patches(&window.unwrap()));
    }
    out
}

/// The windows of these lengths in seconds, as `merge_with` cuts them.
fn merged(pushed: &[Patch], (length, overlap): (f64, f64)) -> Vec<Patch> {
    let options = Merge::default().length(length).overlap(overlap).align(true);
    let spool = Spool::new(pushed.to_vec()).unwrap();
    match spool.merge_with("time", &options) {
        Ok(spool) => patches(&spool),
        Err(e) if e.kind() == Some(Kind::NoOutput) => vec![],
        Err(e) => panic!("{e}"),
    }
}

#[test]
fn windows_are_those_of_the_merge() {
    let mut random = Random(11);
    let (mut windows_seen, mut joins_seen) = (0, 0);
    for round in 0..20 {
        let (packets, longest) = network(&mut random);
        let wait = longest as f64 / SECOND as f64 + 0.001;
        let lengths: Vec<(f64, f64)> = (0..2)
            .map(|_| {
                random.one(&[
                    (10.0, 0.0),
                    (10.0, 4.0),
                    (12.5, 11.0),
                    (3.0, -2.0),
                    (30.0, 10.0),
                ])
            })
            .collect();
        let joined = random.one(&[1, 2, 7, 64]);
        let mut stream = Stream::new(200.0).unwrap();
        Arc::get_mut(&mut stream.0).unwrap().joined = joined;
        let mut iterators: Vec<(Windows, Vec<_>)> = vec![];
        let begin = random.one(&[0, 1, 3]);
        let mut newest = i64::MIN;
        for (i, packet) in packets.iter().enumerate() {
            if i == begin {
                let windows = |&(length, overlap)| stream.windows(length, overlap, wait).unwrap();
                iterators = lengths.iter().map(|of| (windows(of), vec![])).collect();
            }
            assert!(stream.push(packet.clone()).unwrap());
            newest = newest.max(span(packet).1);
            for (windows, out) in &mut iterators {
                out.extend(due(windows));
            }
            if random.below(200) == 0 {
                let whole = Spool::new(packets[..=i].to_vec())
                    .unwrap()
                    .merge("time")
                    .unwrap();
                let kept = Range::times(newest - 200 * SECOND, newest);
                let expected = whole.select(&[("time", kept.into())]).unwrap();
                assert_alike(
                    patches(&stream.spool().unwrap()),
                    patches(&expected),
                    &format!("round {round}, spool"),
                );
            }
        }
        let held: usize = stream.0.state.lock().unwrap().packets().count();
        joins_seen += usize::from(held < packets.len());
        stream.close().unwrap();
        for ((mut windows, mut out), (length, overlap)) in iterators.into_iter().zip(lengths) {
            out.extend(due(&mut windows));
            assert_eq!(windows.lost(), 0);
            windows_seen += out.len();
            let hop = ((length - overlap) * SECOND as f64) as i64;
            for window in &out {
                assert!(!window.is_empty(), "a window that no channel fills");
                let first = window.iter().map(|p| span(p).0).min().unwrap();
                let last = window.iter().map(|p| span(p).1).max().unwrap();
                let start = first.div_euclid(hop) * hop;
                let fits = last < start + (length * SECOND as f64) as i64;
                assert!(fits, "round {round}: patches of two windows");
            }
            // the merge leaves out some windows of a channel whose samples
            // lie further apart than the windows' starts
            let dense = |patches: Vec<Patch>| -> Vec<Patch> {
                let step = |p: &Patch| time_of(p, 1).unwrap() - time_of(p, 0).unwrap();
                patches.into_iter().filter(|p| step(p) <= hop).collect()
            };
            let what = format!("round {round}, {length} s by {overlap} s, {joined} joined");
            let expected = merged(&packets, (length, overlap));
            assert_alike(dense(out.concat()), dense(expected), &what);
        }
    }
    assert!(
        windows_seen > 200 && joins_seen > 7,
        "{windows_seen}, {joins_seen}"
    );
}

/// `n` samples of 10 Hz of channel 0 from `start` seconds.
fn packet(start: i64, n: usize) -> Patch {
    trace(0, T0 + start * SECOND, Ratio::from(SECOND as i128 / 10), n)
}

/// Pushes a packet of a second for each of these.
fn fill(stream: &Stream, seconds: impl IntoIterator<Item = i64>) {
    for second in seconds {
        assert!(stream.push(packet(second, 10)).unwrap());
    }
}

/// The first and last sample of each patch, in tenths of a second.
fn spans(patches: &[Patch]) -> Vec<(i64, i64)> {
    let tenth = |t: i64| (t - T0) / (SECOND / 10);
    let spans = patches.iter().map(span);
    spans
        .map(|(first, last)| (tenth(first), tenth(last)))
        .collect()
}

fn refusal<T>(result: Result<T>) -> String {
    result.err().expect("a refusal").to_string()
}

#[test]
fn a_channel_slower_than_the_windows_is_in_each_it_fills() {
    let stream = Stream::new(1000).unwrap();
    let mut windows = stream.windows(10, 4, 0).unwrap();
    // samples at 0, 7, ... 77 s
    let slow = trace(0, T0, Ratio::from(7 * SECOND as i128), 12);
    assert!(stream.push(slow).unwrap());
    stream.close().unwrap();
    let starts = (-6i64..=74).step_by(6);
    let expected = starts.map(|t| ((t.max(0) + 6) / 7 * 70, (t + 9) / 7 * 70));
    let made = due(&mut windows).concat();
    assert_eq!(spans(&made), expected.collect::<Vec<_>>());
}

#[test]
fn a_window_comes_once_and_late_packets_are_kept() {
    let stream = Stream::new(40).unwrap();
    let mut windows = stream.windows(5, 0, 5).unwrap();
    fill(&stream, (0..5).chain(6..20));
    assert_eq!(spans(&due(&mut windows).concat()), [(0, 49)]);
    fill(&stream, [5]);
    assert!(due(&mut windows).is_empty());
    assert_eq!(spans(&patches(&stream.spool().unwrap())), [(0, 199)]);
    fill(&stream, [20]);
    assert_eq!(spans(&due(&mut windows).concat()), [(100, 149)]);
}

#[test]
fn old_packets_and_those_of_the_future_are_left_out() {
    let stream = Stream::new(40).unwrap();
    fill(&stream, [100, 60]);
    assert!(!stream.push(packet(59, 10)).unwrap());
    let clock = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    let ahead = clock.as_nanos() as i64 + 11 * 60 * SECOND;
    let packet = trace(0, ahead, Ratio::from(SECOND as i128), 10);
    assert!(!stream.push(packet).unwrap());
    assert_eq!(
        spans(&patches(&stream.spool().unwrap())),
        [(609, 609), (1000, 1009)]
    );
}

#[test]
fn windows_that_left_before_they_were_asked_for_are_counted() {
    let stream = Stream::new(20).unwrap();
    let mut windows = stream.windows(5, 0, 0).unwrap();
    fill(&stream, 0..5);
    assert!(due(&mut windows).is_empty());
    let mut not_asked = stream.windows(5, 0, 0).unwrap();
    fill(&stream, 5..60);
    assert_eq!(
        spans(&due(&mut windows).concat()),
        [(400, 449), (450, 499), (500, 549)]
    );
    assert_eq!(windows.lost(), 8);
    assert_eq!((due(&mut not_asked).len(), not_asked.lost()), (3, 0));
}

#[test]
fn a_long_silence_is_passed_over() {
    let stream = Stream::new(20).unwrap();
    let mut windows = stream.windows(5, 0, 1).unwrap();
    fill(&stream, 0..10);
    assert_eq!(spans(&due(&mut windows).concat()), [(0, 49)]);
    let years = 90_000_000;
    fill(&stream, [years]);
    assert_eq!(spans(&due(&mut windows).concat()), [(50, 99)]);
    fill(&stream, years + 1..years + 7);
    let after = (years * 10, years * 10 + 49);
    assert_eq!(spans(&due(&mut windows).concat()), [after]);
    assert_eq!(windows.lost(), 0);
}

#[test]
fn threads_push_while_others_wait() {
    let stream = Stream::new(400).unwrap();
    let step = Ratio::from(SECOND as i128 / 20);
    let packets = |c: usize| (0..100).map(move |k| trace(c, T0 + k * SECOND, step, 20));
    let all: Vec<Patch> = (0..8).flat_map(packets).collect();
    let made = std::thread::scope(|scope| {
        let readers = [0, 1].map(|_| {
            let windows = stream.windows(10, 5, 150).unwrap();
            scope.spawn(|| windows.map(|w| patches(&w.unwrap())).collect::<Vec<_>>())
        });
        let push = |c| packets(c).for_each(|packet| assert!(stream.push(packet).unwrap()));
        let sources: Vec<_> = (0..8).map(|c| scope.spawn(move || push(c))).collect();
        sources
            .into_iter()
            .for_each(|source| source.join().unwrap());
        stream.close().unwrap();
        readers.map(|reader| reader.join().unwrap())
    });
    for windows in made {
        assert_alike(windows.concat(), merged(&all, (10.0, 5.0)), "threads");
    }
    assert!(stream.0.state.lock().unwrap().packets().count() < all.len());
}

#[test]
fn an_end_gives_the_windows_left_then_its_error() {
    let ended = |end: &dyn Fn(&Stream)| {
        let stream = Stream::new(40).unwrap();
        let mut windows = stream.windows(5, 0, 10).unwrap();
        fill(&stream, 0..12);
        assert!(due(&mut windows).is_empty());
        end(&stream);
        assert_eq!(stream.spool().unwrap().len().unwrap(), 1);
        assert_eq!(windows.by_ref().take(2).filter(|w| w.is_ok()).count(), 2);
        (stream, windows)
    };
    let (stream, mut windows) = ended(&|stream| stream.close().unwrap());
    assert!(windows.next().is_none());
    assert!(refusal(stream.push(packet(12, 10))).contains("closed"));
    assert!(stream.close().is_ok() && stream.is_closed());

    let cut = || Error::Io(std::io::Error::other("the cable is cut"));
    let (stream, mut windows) = ended(&|stream| stream.fail(cut()));
    stream.fail(Error::Io(std::io::Error::other("a later error")));
    let messages = [
        refusal(windows.next().unwrap()),
        refusal(stream.push(packet(12, 10))),
        refusal(stream.close()),
    ];
    assert!(
        messages.iter().all(|m| m.contains("the cable is cut")),
        "{messages:?}"
    );
    assert!(windows.next().is_none());
}

#[test]
fn what_a_stream_cannot_hold_is_refused() {
    for keep in [
        Amount::from(0.0),
        (-1i64).into(),
        f64::NAN.into(),
        (3.0, "m").into(),
    ] {
        assert!(refusal(Stream::new(keep)).contains("`keep` is a length of time"));
    }
    let stream = Stream::new((1, "hour")).unwrap();
    assert!(refusal(stream.windows(7200, 0, 10)).contains("at least 14420 s"));
    assert!(refusal(stream.windows(10, 10, 0)).contains("`overlap`"));
    assert!(refusal(stream.batches(1801)).contains("at least 3602 s"));

    let of = |dim: &str, coord| {
        let coords = manager(&[dim], vec![(dim, None, coord)]).unwrap();
        let data = Data::from_vec(
            vec![0.0; coords.shape().unwrap()[0]],
            coords.shape().unwrap(),
        );
        Patch::new(data.unwrap(), coords, Default::default()).unwrap()
    };
    let refused = [
        of("time", crate::times(&[T0, T0 + 1, T0 + 5], &[3]).unwrap()),
        of("time", range(0i64, 1, 3, None).unwrap()),
        of(
            "time",
            exact_time(T0, Ratio::from(-SECOND as i128), 3).unwrap(),
        ),
        of(
            "time",
            exact_time(T0, Ratio::from(SECOND as i128), 0).unwrap(),
        ),
        of(
            "distance",
            exact_time(T0, Ratio::from(SECOND as i128), 3).unwrap(),
        ),
    ];
    for patch in refused {
        assert!(refusal(stream.push(patch)).contains("evenly spaced dates"));
    }
}

#[test]
fn packets_a_merge_refuses_are_an_error_where_they_are_read() {
    let stream = Stream::new(200).unwrap();
    let mut windows = stream.windows(5, 0, 0).unwrap();
    for k in 0..80 {
        let packet = packet(k, 10).update_attrs([("count", k)]).unwrap();
        assert!(stream.push(packet).unwrap());
    }
    assert!(refusal(windows.next().unwrap()).contains("count"));
    assert!(refusal(stream.spool()).contains("count"));
    // but saved as they came
    let batch = stream.batches(100).unwrap();
    stream.close().unwrap();
    let saved: Vec<_> = batch.map(|batch| batch.unwrap().len().unwrap()).collect();
    assert_eq!(saved, [80]);

    // one that changes once, where a window ends, costs no other window
    let stream = Stream::new(200).unwrap();
    for k in 0..20 {
        let packet = packet(k, 10).update_attrs([("gain", (k >= 10) as i64)]);
        assert!(stream.push(packet.unwrap()).unwrap());
    }
    let windows = stream.windows(5, 0, 0).unwrap();
    stream.close().unwrap();
    let made: Vec<_> = windows
        .map(|window| window.ok().map(|window| spans(&patches(&window))))
        .collect();
    let whole = |a, b| Some(vec![(a, b)]);
    let expected = [whole(0, 49), None, whole(100, 149), whole(150, 199)];
    assert_eq!(made, expected);
}

/// The first of these samples and the one past the last, where they follow
/// one another.
fn run(patches: &[Patch], what: &str) -> (usize, usize) {
    let samples = numbers(patches);
    let broken = samples.windows(2).find(|pair| pair[1] != pair[0] + 1);
    assert_eq!(broken, None, "{what}");
    (samples[0], samples[samples.len() - 1] + 1)
}

#[test]
fn no_sample_of_an_uneven_clock_is_lost_or_repeated() {
    let mut random = Random(3);
    for round in 0..12 {
        // up to 1 part in 1,000 fast or slow, each packet up to a twentieth
        // of a sample off, and some samples twice
        let drift = random.between(-1e-3, 1e-3) * random.one(&[0.0, 0.0, 1.0]);
        let jitter = random.one(&[0.0, 1e-5, 1e-5, 0.05]);
        let again = random.one(&[0, 0, 1, 5]);
        let longest = random.one(&[2, 10, 20]);
        let joined = random.one(&[1, 2, 7, 64]);
        let what =
            format!("round {round}: drift {drift}, jitter {jitter}, {again} again, {joined}");
        let mut stream = Stream::new(100).unwrap();
        Arc::get_mut(&mut stream.0).unwrap().joined = joined;
        let mut windows =
            [10, 5].map(|hop| (hop, stream.windows(10, 10 - hop, 3).unwrap(), vec![]));

        // 10 Hz, each sample its number, and the time that it came with
        let mut came: Vec<i64> = vec![];
        let kept = |came: &[i64]| {
            let oldest = came[came.len() - 1] - 100 * SECOND;
            (came.partition_point(|t| *t < oldest), came.len())
        };
        // (either time counts of a sample that came twice)
        let alike = |a: (usize, usize), b| again > 0 || a == b;
        while came.len() < 2_000 {
            let again = again.min(came.len());
            let first = came.len() - again;
            let n = again + (1 + random.below(longest)).min(2_000 - came.len());
            let at = first as f64 * (1.0 + drift) + random.between(-jitter, jitter);
            let start = T0 + (at * 1e8) as i64;
            let time = exact_time(start, Ratio::from(SECOND as i128 / 10), n).unwrap();
            let coords = manager(&["time"], vec![("time", None, time)]).unwrap();
            let data = Data::from_vec((first..first + n).map(|k| k as f64).collect(), vec![n]);
            let packet = Patch::new(data.unwrap(), coords, Attrs::new()).unwrap();
            assert!(stream.push(packet).unwrap());
            came.extend((again..n).map(|k| start + k as i64 * SECOND / 10));
            for (_, windows, made) in &mut windows {
                made.extend(due(windows));
            }
            if random.below(50) == 0 {
                let spool = run(&patches(&stream.spool().unwrap()), &what);
                assert!(alike(spool, kept(&came)) && spool.1 == came.len(), "{what}");
            }
        }
        let files = stream.batches(10).unwrap();
        stream.close().unwrap();
        let files: Vec<_> = files.flat_map(|file| patches(&file.unwrap())).collect();
        let files = run(&files, &what);
        assert!(alike(files, kept(&came)) && files.1 == 2_000, "{what}");

        // each window that its clock fills has the samples of its time; the
        // sample after the last may be half a step late
        let (before, past) = (came[0] - SECOND / 10, came[1_999] + 3 * SECOND / 20);
        for (hop, mut windows, mut made) in windows {
            made.extend(due(&mut windows));
            let starts = (before.div_euclid(hop * SECOND) + 1..).map(|k| k * hop * SECOND);
            let ends = starts.map(|start| (start, start + 10 * SECOND));
            let place = |time| came.partition_point(|t| *t < time);
            let filled = ends.take_while(|(_, end)| *end <= past);
            let filled: Vec<_> = filled.map(|(a, b)| (place(a), place(b))).collect();
            let made: Vec<_> = made.iter().map(|window| run(window, &what)).collect();
            assert_eq!(made.len(), filled.len(), "{what}");
            for (made, filled) in made.iter().zip(filled) {
                assert!(alike(*made, filled), "{what}: {made:?} for {filled:?}");
            }
            for (one, next) in made.iter().zip(&made[10 / hop as usize..]) {
                assert_eq!(one.1, next.0, "{what}");
            }
        }
    }
}

#[test]
fn a_new_reader_is_given_no_more_than_is_kept() {
    let stream = Stream::new(10).unwrap();
    assert!(stream.spool().unwrap().is_empty().unwrap());
    // a packet from before a silence, and one longer than all that is kept
    fill(&stream, [0]);
    assert!(stream.push(packet(500, 1000)).unwrap());
    let mut windows = stream.windows(5, 0, 0).unwrap();
    let batches = stream.batches(5).unwrap();
    stream.close().unwrap();
    let made = due(&mut windows).concat();
    assert_eq!(spans(&made), [(5900, 5949), (5950, 5999)]);
    for spool in batches.chain([stream.spool()]) {
        assert_eq!(spans(&patches(&spool.unwrap())), [(5899, 5999)]);
    }

    // of 64 packets, which are joined, the first is a microsecond early, and
    // what is kept begins with their last sample
    let stream = Stream::new(70).unwrap();
    let early = trace(0, T0 - 1_000, Ratio::from(SECOND as i128 / 10), 10);
    assert!(stream.push(early).unwrap());
    fill(&stream, 1..134);
    let batches = stream.batches(5).unwrap();
    stream.close().unwrap();
    for spool in batches.chain([stream.spool()]) {
        let kept = patches(&spool.unwrap());
        assert_eq!((kept.len(), kept[0].shape()), (1, &[1, 701][..]));
    }
}

#[test]
fn each_packet_is_in_one_batch() {
    let stream = Stream::new(100).unwrap();
    fill(&stream, 0..3);
    let batches = stream.batches(10).unwrap();
    assert!(refusal(stream.batches(10)).contains("saved already"));
    // the last comes after a silence longer than all that is kept
    fill(
        &stream,
        (3..7).chain(8..15).chain([7]).chain(15..25).chain([500]),
    );
    stream.close().unwrap();
    let made: Vec<_> = batches
        .map(|batch| spans(&patches(&batch.unwrap())))
        .collect();
    let expected = [
        vec![(0, 69), (80, 99)],
        vec![(70, 79), (100, 199)],
        vec![(200, 249)],
        vec![(5000, 5009)],
    ];
    assert_eq!(made, expected);
}

#[test]
fn a_stream_ends_where_its_batches_are_not_taken_in_time() {
    let stream = Stream::new(30).unwrap();
    let batches = stream.batches(10).unwrap();
    fill(&stream, 0..=30);
    assert!(refusal(stream.push(packet(31, 10))).contains("as fast as its data come"));
    // and none of what came is lost
    let made: Vec<_> = batches
        .map(|batch| spans(&patches(&batch.unwrap())))
        .collect();
    assert_eq!(made.concat(), [(0, 99), (100, 199), (200, 299), (300, 309)]);
}
