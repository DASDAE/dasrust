//! All that comes into a stream, in batches to be written to files.

use std::collections::VecDeque;

use dasrust_core::error::{Error as CoreError, Kind};

use super::{Packet, State, Stream, nanoseconds, refused, since};
use crate::Result;
use crate::patch::Patch;
use crate::process::Amount;
use crate::spool::Spool;

impl Stream {
    /// All that is kept and all that comes in from now on, a spool for each
    /// `time` of data, to be written to a file: every sample is in one of
    /// them, a late one in that of when it came. They are joined, or as they
    /// came where the merge refuses them. Ask for the next when one is
    /// written: where they come faster than they are asked for, the stream
    /// ends by an error rather than hold more than it keeps.
    pub fn batches(&self, time: impl Into<Amount>) -> Result<Batches> {
        let time = nanoseconds("time", time, 1)?;
        self.keeps(time, "its files")?;
        let mut state = self.state();
        if state.saved.is_some() {
            return Err(refused("This stream is saved already."));
        }
        let oldest = state.newest.unwrap_or(0).saturating_sub(self.0.keep);
        let kept = state.packets().filter(|p| p.last >= oldest);
        let open = kept.map(|p| p.patch.select(&[("time", since(oldest))]));
        let open = open.collect::<Result<_>>()?;
        let closed = VecDeque::new();
        state.saved = Some(Saved { time, open, closed });
        Ok(Batches {
            stream: self.clone(),
            given: false,
        })
    }
}

/// What is to be written: the packets that came since the last batch, and
/// the batches not written yet, the one being written the first.
pub(super) struct Saved {
    time: i64,
    open: Vec<Patch>,
    closed: VecDeque<Vec<Patch>>,
}

impl State {
    /// Adds a packet to what is saved, a batch closed before it where it
    /// brings the newest sample past a whole multiple of the batches' length.
    pub(super) fn save(&mut self, before: Option<i64>, packet: &Packet, keep: i64) {
        let Some(saved) = &mut self.saved else { return };
        let batch = |t: i64| t.div_euclid(saved.time);
        if before.is_some_and(|t| batch(t) < batch(packet.last)) && !saved.open.is_empty() {
            saved.closed.push_back(std::mem::take(&mut saved.open));
            if (saved.closed.len() as i64 + 1).saturating_mul(saved.time) > keep {
                let why = "The files of a stream can't be written as fast as its data come.";
                self.end = Some(Some(CoreError::text(Kind::Value, why)));
            }
        }
        saved.open.push(packet.patch.clone());
    }
}

/// All that comes into a stream, a spool for each file (`Stream::batches`).
pub struct Batches {
    stream: Stream,
    /// Whether the first batch closed was given.
    given: bool,
}

impl Iterator for Batches {
    type Item = Result<Spool>;

    fn next(&mut self) -> Option<Result<Spool>> {
        let mut state = self.stream.state();
        loop {
            let ended = state.end.is_some();
            let saved = state.saved.as_mut()?;
            if std::mem::take(&mut self.given) {
                saved.closed.pop_front();
            }
            if ended && !saved.open.is_empty() {
                saved.closed.push_back(std::mem::take(&mut saved.open));
            }
            if let Some(batch) = saved.closed.front().cloned() {
                self.given = true;
                drop(state);
                let whole = Spool::new(batch.clone()).and_then(|spool| spool.merge("time"));
                let whole = whole.and_then(|spool| spool.iter().collect::<Result<Vec<_>>>());
                return Some(Spool::new(whole.unwrap_or(batch)));
            }
            if ended {
                return None;
            }
            let woken = self.stream.0.changed.wait(state);
            state = woken.expect("no thread panics while it holds the lock");
        }
    }
}

impl Drop for Batches {
    fn drop(&mut self) {
        self.stream.state().saved = None;
    }
}
