//! Live data: packets go into a buffer of fixed length, the oldest go out,
//! and what it hands out are ordinary spools: all it holds, the windows
//! that are complete, and what came in since the last file.

mod save;
#[cfg(test)]
mod tests;
mod windows;

use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

use dasrust_core::coords::run::Run;
use dasrust_core::coords::select::get_index;
use dasrust_core::error::{Error as CoreError, Kind};
use dasrust_core::relation::Relation;
use dasrust_core::values::{DType, Num};

use crate::merge::{KINDS, Merge, Merged, merged, scaled};
use crate::patch::Patch;
use crate::process::Amount;
use crate::select::Samples;
use crate::spool::{Source, Spool};
use crate::{Error, Result};

pub use save::Batches;
use save::Saved;
pub use windows::Windows;

/// The packets of a channel joined into one patch, and the bytes from which
/// one is large enough to stay as it came: a small patch takes more memory
/// than its samples.
const JOINED: usize = 64;
const LARGE: usize = 1 << 20;

/// How far a packet may be dated after this computer's clock.
const AHEAD: i64 = 600 * SECOND;
const SECOND: i64 = 1_000_000_000;

/// The packets of the last `keep` seconds before the newest sample of any
/// channel: a handle, whose clones are of the same stream, for the threads
/// that push and those that read.
///
/// ```no_run
/// # fn next_packet() -> dasrust::Patch { todo!() }
/// let stream = dasrust::Stream::new(3600.0)?;
/// let source = stream.clone();
/// std::thread::spawn(move || while source.push(next_packet()).is_ok() {});
/// // windows of 30 s, each 10 s into the one before, 5 s after their end
/// for window in stream.windows(30.0, 10.0, 5.0)? {
///     for channel in window?.iter() {
///         println!("{:?}", channel?.shape());
///     }
/// }
/// # Ok::<(), dasrust::Error>(())
/// ```
#[derive(Clone)]
pub struct Stream(Arc<Shared>);

/// Times and lengths are nanoseconds.
struct Shared {
    keep: i64,
    /// `JOINED`, but in tests.
    joined: usize,
    state: Mutex<State>,
    /// Woken by every change of the state.
    changed: Condvar,
}

#[derive(Default)]
struct State {
    channels: BTreeMap<String, Vec<Packet>>,
    /// The newest sample pushed, and the newest that has left.
    newest: Option<i64>,
    gone: Option<i64>,
    /// Set where the stream has ended, with the error that ended it.
    end: Option<Option<CoreError>>,
    saved: Option<Saved>,
}

/// A patch whose samples have the times that they came with. The times of its
/// last sample, of the one before its first and of the one past its last: a
/// window that begins or ends within a step of it is joined with it too, as
/// it shows that no sample is missing.
struct Packet {
    before: i64,
    last: i64,
    past: i64,
    /// Whether it waits to be joined with others.
    small: bool,
    patch: Patch,
}

impl Packet {
    /// Of a patch as it came, whose times are one even run, or of one joined
    /// here, which can have a run for each of its packets.
    fn of(patch: Patch, came: bool) -> Result<Packet> {
        let ends = || {
            let times = patch.coords().coord("time").ok()?.numeric()?;
            let (runs, dtype) = (times.runs(), times.num_dtype());
            let dates = matches!(dtype, DType::Time(unit) if !unit.delta);
            let even = runs.iter().all(Run::is_grid) && !(came && runs.len() > 1);
            if !dates || !even || times.is_empty() {
                return None;
            }
            let at = |run: &Run, k| run.grid_labels(&[k], dtype).ok()?.get(0).ns_ticks();
            let (first, last) = (runs.first()?, runs.last()?);
            let n = last.len() as i64;
            let before = at(first, -1).filter(|t| Some(*t) < at(first, 0))?;
            let (last, past) = (at(last, n - 1)?, at(last, n)?);
            // where the clock jitters, the next sample may come half a step
            // late, as the merge allows
            let late = if runs.len() > 1 { (past - last) / 2 } else { 0 };
            Some((before, last, past + late))
        };
        let (before, last, past) = ends().ok_or_else(|| {
            refused("A stream takes patches whose times are evenly spaced dates.")
        })?;
        let size = patch.shape().iter().product::<usize>() * patch.dtype().dtype.itemsize();
        Ok(Packet {
            before,
            last,
            past,
            small: came && size < LARGE,
            patch,
        })
    }

    /// The place of the first sample from `time` on, looked for in one run
    /// after another: labels spelled out to search them all stay in memory.
    fn place(&self, time: i64) -> Result<i64> {
        let times = self.patch.coords().coord("time")?.numeric();
        let mut place = 0;
        for run in times.expect("a packet's times are dates").segments()? {
            let first = get_index(&run, Some(Num::ns(time, false)), true)?;
            place += first.unwrap_or(0).min(run.size() as i128) as i64;
        }
        Ok(place)
    }

    /// What the packets of a channel share, so that they are joined with their
    /// own and channels come out in one order. The merge parts channels: a key
    /// that tells too few or too many apart costs time and no result.
    fn channel(&self) -> String {
        let attrs = self.patch.attrs();
        let mut key = format!("{:?}", KINDS.map(|name| attrs.get(name)));
        for coord in self.patch.coordinates() {
            if !coord.dims().iter().any(|d| d == "time") {
                key += &format!("{:?}", coord.start().ok());
            }
        }
        key
    }
}

/// The packets joined as `Spool::merge` joins them.
fn joined(packets: Vec<Patch>) -> Result<(Merged, Relation)> {
    merged(&Spool::new(packets)?, "time", &Merge::default())
}

fn refused(why: impl Into<String>) -> Error {
    Error::select(Kind::Parameter, why)
}

/// A length of time in nanoseconds, refused where it is none or shorter
/// than `least`.
fn nanoseconds(name: &str, amount: impl Into<Amount>, least: i64) -> Result<i64> {
    let amount = amount.into();
    let seconds = match amount.parts() {
        (number, Some(units)) => scaled(number, units, "s"),
        (number, None) => Some(number.float()),
    };
    let ns = seconds.map_or(f64::NAN, |s| (s * 1e9).round());
    match ns >= least as f64 && ns < i64::MAX as f64 {
        true => Ok(ns as i64),
        false => Err(refused(format!(
            "`{name}` is a length of time in seconds, not {}.",
            amount.shown()
        ))),
    }
}

impl Stream {
    /// A stream that keeps the samples of the last `keep`: seconds, or an
    /// amount of time (`(1, "hour")`).
    pub fn new(keep: impl Into<Amount>) -> Result<Stream> {
        Ok(Stream(Arc::new(Shared {
            keep: nanoseconds("keep", keep, 1)?,
            joined: JOINED,
            state: Mutex::default(),
            changed: Condvar::new(),
        })))
    }

    /// Adds a packet, whose times are evenly spaced dates. False where it is
    /// left out: it is older than all that is kept, or dated more than ten
    /// minutes after this computer's clock. Never waits; refused once the
    /// stream has ended.
    pub fn push(&self, patch: Patch) -> Result<bool> {
        let packet = Packet::of(patch, true)?;
        let channel = packet.channel();
        let clock = SystemTime::now().duration_since(UNIX_EPOCH);
        let clock = clock.map_or(0, |since| since.as_nanos() as i64);
        let mut state = self.state();
        if let Some(end) = &state.end {
            let closed = refused("The stream is closed: it takes no more packets.");
            return Err(end.clone().map_or(closed, Error::from));
        }
        let before = state.newest;
        let oldest = before.map(|newest| newest.saturating_sub(self.0.keep));
        if Some(packet.last) < oldest || packet.last > clock + AHEAD {
            return Ok(false);
        }
        let newest = before.max(Some(packet.last));
        // by the newest sample before this one, so that the last windows
        // before a long silence can still be asked for after it
        if newest.map(|t| t.div_euclid(SECOND)) != before.map(|t| t.div_euclid(SECOND)) {
            state.forget(oldest);
        }
        state.newest = newest;
        state.save(before, &packet, self.0.keep);
        let packets = state.channels.entry(channel.clone()).or_default();
        packets.push(packet);
        let small = packets.iter().filter(|p| p.small);
        let small: Vec<Patch> = small.map(|p| p.patch.clone()).collect();
        let full = small.len() >= self.0.joined;
        if full {
            packets.iter_mut().for_each(|p| p.small = false);
        }
        drop(state);
        self.0.changed.notify_all();
        if full {
            self.join(&channel, small);
        }
        Ok(true)
    }

    /// Puts what these packets of a channel are joined to in their place, each
    /// sample at the time that it came with. Where the merge refuses them they
    /// stay, and who reads them is told why.
    fn join(&self, channel: &str, packets: Vec<Patch>) {
        let ids: Vec<u64> = packets.iter().map(Patch::instance).collect();
        let whole = joined(packets).and_then(|(whole, rows)| {
            let whole = whole.unplaced();
            let apart = |i| {
                let own = whole.patch(&rows, i)?;
                // in memory of its own, or it would hold the packets too
                let data = own.data().clone().detached(None)?;
                let own = Patch::new(data, own.coords().clone(), own.attrs().clone())?;
                Packet::of(own, false)
            };
            (0..rows.len()).map(apart).collect::<Result<Vec<_>>>()
        });
        let mut state = self.state();
        if let (Ok(whole), Some(held)) = (whole, state.channels.get_mut(channel)) {
            held.retain(|p| !ids.contains(&p.patch.instance()));
            held.extend(whole);
        }
    }

    /// Adds the patch a message holds in DASCore's Arrow format, as `push`
    /// adds one.
    #[cfg(feature = "readers")]
    pub fn push_bytes(&self, message: Vec<u8>) -> Result<bool> {
        self.push(crate::read::message(message)?)
    }

    /// All that is kept now, joined: a patch for each channel and stretch
    /// without a gap.
    pub fn spool(&self) -> Result<Spool> {
        let packets = self.state().kept(self.0.keep)?;
        Spool::new(packets)?.merge("time")
    }

    /// Ends the stream: `push` is refused from now on, and the iterators end
    /// after what is left. Gives the error that ended it before, if one did,
    /// and keeps it no longer.
    pub fn close(&self) -> Result<()> {
        let end = self.state().end.replace(None).flatten();
        self.0.changed.notify_all();
        end.map_or(Ok(()), |error| Err(error.into()))
    }

    /// Ends the stream by an error, which `push` and `close` give at once and
    /// the windows after what is left; the first one counts.
    pub fn fail(&self, error: Error) {
        let error = match error {
            Error::Core(error) => error.engine().clone(),
            other => CoreError::text(other.kind().unwrap_or(Kind::Value), other.to_string()),
        };
        self.state().end.get_or_insert(None).get_or_insert(error);
        self.0.changed.notify_all();
    }

    pub fn is_closed(&self) -> bool {
        self.state().end.is_some()
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.0
            .state
            .lock()
            .expect("no thread panics while it holds the lock")
    }
}

impl State {
    fn packets(&self) -> impl Iterator<Item = &Packet> {
        self.channels.values().flatten()
    }

    /// The samples of the last `keep`, in the packets that they came in.
    fn kept(&self, keep: i64) -> Result<Vec<Patch>> {
        let oldest = self.newest.unwrap_or(0).saturating_sub(keep);
        let kept = |p: &Packet| match p.before < oldest {
            true => (p.patch).iselect(&[("time", Samples::Range(Some(p.place(oldest)?), None))]),
            false => Ok(p.patch.clone()),
        };
        let packets = self.packets().filter(|p| p.last >= oldest);
        packets.map(kept).collect()
    }

    /// Lets go of the packets that end before `oldest`.
    fn forget(&mut self, oldest: Option<i64>) {
        let gone = &mut self.gone;
        self.channels.retain(|_, packets| {
            packets.retain(|p| {
                let old = Some(p.last) < oldest;
                if old {
                    *gone = (*gone).max(Some(p.last));
                }
                !old
            });
            !packets.is_empty()
        });
    }
}
