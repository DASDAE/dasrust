//! The complete windows of a stream, each once, as data come.

use std::task::Poll;
use std::time::{Duration, Instant};

use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::select::get_index;
use dasrust_core::values::Num;

use super::{Packet, State, Stream, joined, nanoseconds, refused, time_of};
use crate::Result;
use crate::patch::Patch;
use crate::process::Amount;
use crate::select::Samples;
use crate::spool::Spool;

/// The windows of a stream, each once, in order of time (`Stream::windows`).
pub struct Windows {
    stream: Stream,
    length: i64,
    /// From the start of one window to that of the next.
    hop: i64,
    wait: i64,
    /// The next window is the first that starts then or later.
    next: Option<i64>,
    lost: u64,
    over: bool,
}

impl Stream {
    /// A spool for each window of this `length`, which reaches `overlap` into
    /// the one before, once the newest sample is `wait` past its end: lengths
    /// in seconds, or amounts of time. The windows are those of `merge_with`
    /// with `length`, `overlap` and `align`: they start at whole multiples of
    /// `length - overlap`, and hold the channels that fill them. One that no
    /// channel fills is passed over. The first is the oldest that is kept. A
    /// sample is in the window in which the time that it came with lies, also
    /// where the merge moves it to an even grid.
    ///
    /// The stream has to keep twice `length + wait` or more. After its end the
    /// windows left are given without a wait, then the error that ended it.
    pub fn windows(
        &self,
        length: impl Into<Amount>,
        overlap: impl Into<Amount>,
        wait: impl Into<Amount>,
    ) -> Result<Windows> {
        let length = nanoseconds("time", length, 1)?;
        let overlap = nanoseconds("overlap", overlap, i64::MIN)?;
        let wait = nanoseconds("wait", wait, 0)?;
        if overlap >= length {
            return Err(refused("`overlap` must be less than a window's length."));
        }
        self.keeps(
            length.saturating_add(wait),
            "windows and the time they wait",
        )?;
        let state = self.state();
        let first = state.packets().map(|p| p.before).min();
        let kept = state.newest.map(|t| t.saturating_sub(self.0.keep));
        Ok(Windows {
            stream: self.clone(),
            length,
            hop: length.saturating_sub(overlap),
            wait,
            next: first.max(kept),
            lost: 0,
            over: false,
        })
    }

    /// Refused where the stream keeps less than twice `time`.
    pub(super) fn keeps(&self, time: i64, of: &str) -> Result<()> {
        let (keep, least) = (self.0.keep, time.saturating_mul(2));
        match keep >= least {
            true => Ok(()),
            false => Err(refused(format!(
                "This stream keeps {} s, and {of} need at least {} s: give it a longer `keep`.",
                keep as f64 / 1e9,
                least as f64 / 1e9
            ))),
        }
    }
}

impl Windows {
    /// The windows that were not given as their samples had left the stream
    /// before they were asked for.
    pub fn lost(&self) -> u64 {
        self.lost
    }

    /// The next window, waited for no longer than `time`: `Pending` where it
    /// is not due by then, None after the last.
    pub fn next_within(&mut self, time: Duration) -> Poll<Option<Result<Spool>>> {
        let began = Instant::now();
        let stream = self.stream.clone();
        let mut state = stream.state();
        loop {
            if let Some((start, packets)) = self.due(&state) {
                drop(state);
                let window = self.window(start, packets);
                if !matches!(&window, Ok(patches) if patches.is_empty()) {
                    return Poll::Ready(Some(window.and_then(Spool::new)));
                }
                state = stream.state();
                continue;
            }
            if let Some(end) = &state.end {
                let error = end.clone().filter(|_| !self.over);
                self.over = true;
                return Poll::Ready(error.map(|error| Err(error.into())));
            }
            let left = time.saturating_sub(began.elapsed());
            if left.is_zero() {
                return Poll::Pending;
            }
            let woken = stream.0.changed.wait_timeout(state, left);
            state = woken.expect("no thread panics while it holds the lock").0;
        }
    }

    /// The start of the next window that a packet reaches, and its packets,
    /// where it is due.
    fn due(&mut self, state: &State) -> Option<(i64, Vec<Patch>)> {
        // the first window that starts after `t`
        let after = |t: i64| (t.div_euclid(self.hop) + 1).saturating_mul(self.hop);
        if state.gone >= self.next
            && let Some(gone) = state.gone
        {
            let kept = after(gone);
            self.lost += (self.next).map_or(0, |next| ((kept - next) / self.hop) as u64);
            self.next = Some(kept);
        }
        let undue = match state.end {
            Some(_) => i64::MAX,
            None => after(state.newest?.saturating_sub(self.length + self.wait)),
        };
        if self.next >= Some(undue) {
            return None;
        }
        let reaching = state.packets().filter(|p| Some(p.last) >= self.next);
        let first = reaching.map(|p| p.before).min()?;
        let reached = after(first.saturating_sub(self.length));
        let next = self.next.map(|next| after(next.saturating_sub(1)));
        let start = next.map_or(reached, |next| next.max(reached));
        if start >= undue {
            self.next = Some(undue);
            return None;
        }
        self.next = Some(start.saturating_add(self.hop));
        let within = |p: &&Packet| p.past > start && p.before < start + self.length;
        let packets = state.packets().filter(within).map(|p| p.patch.clone());
        Some((start, packets.collect()))
    }

    /// The channels that fill the window from `start`: no sample of theirs
    /// that lies in it is missing. A sample lies where the time that it came
    /// with does, so that no two windows disagree on it.
    fn window(&self, start: i64, packets: Vec<Patch>) -> Result<Vec<Patch>> {
        let end = start + self.length;
        let mut filled = vec![];
        for (patch, times) in joined(packets)? {
            let n = times.len()? as i64;
            let (first, past) = (before(&times, start)?, before(&times, end)?);
            let begins = first > 0 || time_of(&patch, -1).is_some_and(|t| t < start);
            let ends = past < n || time_of(&patch, n).is_some_and(|t| t >= end);
            if begins && ends && first < past {
                let part = Samples::Range(Some(first), Some(past));
                filled.push(patch.iselect(&[("time", part)])?);
            }
        }
        Ok(filled)
    }
}

/// How many of these times are before `time`.
fn before(times: &NumericCoord, time: i64) -> Result<i64> {
    let first = get_index(times, Some(Num::ns(time, false)), true)?;
    Ok(first.map_or(0, |k| k.min(times.size() as i128)) as i64)
}

impl Iterator for Windows {
    type Item = Result<Spool>;

    fn next(&mut self) -> Option<Result<Spool>> {
        loop {
            if let Poll::Ready(window) = self.next_within(Duration::MAX) {
                return window;
            }
        }
    }
}
