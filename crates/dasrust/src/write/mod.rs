//! Patches written to files as the readers read them: miniSEED, of a patch
//! or a spool, and SAC, a file a trace. The formats are the core's
//! (`io::kernels::mseed::write`, `sac::write`), which read back what they
//! make, so a file holds what it was given or is not written.

mod file;
mod options;
mod samples;
mod traces;

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use dasrust_core::io::kernels::mseed::write::{self as mseed, Stretch, Stretches, Trace};
use dasrust_core::io::kernels::sac::write as sac;
use dasrust_core::io::write::{Unwritten, refused};

use crate::attrs::Value;
use crate::by_number;
use crate::data::Data;
use crate::error::{Error, Result};
use crate::patch::Patch;
#[cfg(feature = "spool")]
use crate::spool::{Spool, read_empty};
use file::Pending;
pub use options::{Mseed, Sac};
use samples::Sample;
use traces::Traces;

/// The attr a patch's publication version is read into.
const PUBLICATION: &str = "mseed_publication_version";
/// The attr the rate in Hz a patch's recorder stated is read into.
const RATE: &str = "sample_rate";

impl Patch {
    /// Write the patch to a miniSEED file, whole or not at all, over one
    /// that is there.
    ///
    /// Its dimensions are `seed_id` and `time`, in either order, or `time`
    /// alone. Each label of `seed_id` is a source, its records in turn,
    /// named by the text coordinates beside it that a read makes,
    /// `source_id`, `network`, `station`, `location` and `channel`, or by
    /// the attrs of those names. `read` gives back the same samples, times and
    /// codes, with the differences `docs/design/rust-api.md` lists (§2.10):
    /// a patch for each network, location and channel code, its stations
    /// the rows; integers as int32; and no other coordinate or attr, which
    /// miniSEED does not hold.
    ///
    /// What the version does not hold is refused (`Error::Unwritable`),
    /// saying what would hold it: codes too long, integers past 32 bits,
    /// and uneven times.
    ///
    /// Records state the rate of the patch's labels, which version 2 holds to
    /// some seven digits, and are cut where a sample would be more than a
    /// hundredth of a step off its time by it, or a microsecond where that is
    /// more. Where the patch has a `sample_rate`, the one its recorder stated,
    /// that its clock drifted from by less than 200 parts in a million, they
    /// state that one, and are cut a fifth of a step off, their starts as
    /// exact as before.
    ///
    /// `read` fits the step of such a recording again, and gives its labels
    /// back to a microsecond or so. One that ends within a fifth of a step of
    /// where the rate stated puts it, as a few minutes do, keeps that rate, so
    /// its labels can come back up to a fifth of a sample off. So can those of
    /// a source that starts with another of the file, has as many samples and
    /// ends within a fifth of a step of it: `read` gives the two one step, as
    /// it does in a recorder's own file.
    ///
    /// ```no_run
    /// use dasrust::Mseed;
    ///
    /// # fn main() -> dasrust::Result<()> {
    /// let patch = &dasrust::read("in.mseed")?[0];
    /// patch.write_mseed("out.mseed", &Mseed::default().version(3))?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn write_mseed(&self, path: impl AsRef<Path>, options: &Mseed) -> Result<()> {
        Pending::write(path.as_ref(), |out| mseed_patch(self, options, out))?.commit()
    }

    /// Write the patch as `write_mseed` does, to a writer, which holds the
    /// records before one refused.
    pub fn write_mseed_to(&self, mut out: impl Write, options: &Mseed) -> Result<()> {
        mseed_patch(self, options, &mut out)
    }

    /// Write the patch's one trace to a SAC file, whole or not at all,
    /// over one that is there.
    ///
    /// The codes are those `write_mseed` takes, up to eight characters
    /// each, and none need be stated. `read` gives back the same samples,
    /// times and codes, with the differences `docs/design/rust-api.md`
    /// lists (§2.10): the samples as float32, and no other coordinate or
    /// attr.
    ///
    /// Refused (`Error::Unwritable`), saying what would hold them: several
    /// traces, float64 samples and integers float32 does not hold unless
    /// `Sac::round_samples` is set, and times read back more than a
    /// hundredth of a step off, or a microsecond where that is more, as a
    /// long trace's may be in version 6, whose step is a float32, unless
    /// `Sac::round_times` is set.
    pub fn write_sac(&self, path: impl AsRef<Path>, options: &Sac) -> Result<()> {
        Pending::write(path.as_ref(), |out| sac_patch(self, options, out))?.commit()
    }

    /// Write the patch as `write_sac` does, to a writer.
    pub fn write_sac_to(&self, mut out: impl Write, options: &Sac) -> Result<()> {
        sac_patch(self, options, &mut out)
    }

    /// Write each of the patch's traces to a SAC file of its own in a
    /// folder, as `write_sac` writes one, named by its codes:
    /// `NET.STA.LOC.CHA.sac`. Every file is written before any is moved to
    /// its place, over one that is there; their paths are given in the
    /// traces' order.
    ///
    /// Refused as `write_sac` refuses a trace, and where two traces
    /// have the same codes, or codes that cannot name a file on every
    /// system.
    pub fn write_sac_files(&self, dir: impl AsRef<Path>, options: &Sac) -> Result<Vec<PathBuf>> {
        let format = Format::sac(options)?;
        let traces = Traces::of(self).map_err(|e| format.unwritten(e))?;
        let paths = (file_names(&traces, &format)?.into_iter())
            .map(|name| dir.as_ref().join(name))
            .collect::<Vec<_>>();
        let data = self.data().apart()?;
        let written = (paths.iter().enumerate())
            .map(|(trace, path)| {
                Pending::write(path, |out| {
                    sac_trace(&traces, &data, trace, options, &format, out)
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut places = HashMap::new();
        for (trace, file) in written.iter().enumerate() {
            if let Some(before) = places.insert(file.place(), trace) {
                let why = format!("its file is a link to that of trace {before}");
                return refused(why).map_err(|e| format.unwritten_at(trace, "", e));
            }
        }
        written.into_iter().try_for_each(Pending::commit)?;
        Ok(paths)
    }
}

#[cfg(feature = "spool")]
impl Spool {
    /// Write the members to one miniSEED file, in order, each as
    /// `Patch::write_mseed` writes it, whole or not at all.
    ///
    /// Members of one source that touch in time are read back as one
    /// recording, and those that overlap as one each, every sample there.
    /// Those that touch to more than a hundredth of a step, or a
    /// microsecond where that is more, and less than half a step are refused
    /// unless `round_times` is set: read as one, the later is off its times.
    /// Each member's samples are read when it is written, and let go; its
    /// times are looked at before the first is, as the rates stated depend on
    /// all of them, not on the members' order. One whose selection left it no
    /// sample is passed over, as `iter` does, but one a directory's file no
    /// longer holds is an error.
    pub fn write_mseed(&self, path: impl AsRef<Path>, options: &Mseed) -> Result<()> {
        Pending::write(path.as_ref(), |out| mseed_spool(self, options, out))?.commit()
    }

    /// Write the members as `write_mseed` does, to a writer, which holds
    /// the records before one refused.
    pub fn write_mseed_to(&self, mut out: impl Write, options: &Mseed) -> Result<()> {
        mseed_spool(self, options, &mut out)
    }
}

/// A format as errors name it, and the place in it they are about.
struct Format {
    name: String,
    /// The spool's member being written, by its position.
    member: Option<usize>,
}

impl Format {
    fn mseed(options: &Mseed) -> Result<Format> {
        Format::checked("miniSEED", options.version, options.layout().check())
    }

    fn sac(options: &Sac) -> Result<Format> {
        Format::checked("SAC", options.version, options.layout().check())
    }

    /// The format, its options refused under its bare name.
    fn checked(
        name: &str,
        version: u8,
        check: std::result::Result<(), Unwritten>,
    ) -> Result<Format> {
        let named = |name| Format { name, member: None };
        check.map_err(|e| named(name.to_string()).unwritten(e))?;
        Ok(named(format!("{name} {version}")))
    }

    /// The format, for errors about a spool's member.
    #[cfg(feature = "spool")]
    fn of_member(&self, member: usize) -> Format {
        Format {
            name: self.name.clone(),
            member: Some(member),
        }
    }

    /// Why a patch was not written.
    fn unwritten(&self, why: Unwritten) -> Error {
        match why {
            Unwritten::Io(e) => Error::Io(e),
            Unwritten::Refused(why) => Error::Unwritable {
                format: self.name.clone(),
                why: match self.member {
                    Some(member) => format!("member {member}: {why}"),
                    None => why,
                },
            },
        }
    }

    /// Why one of a patch's traces was not written.
    fn unwritten_at(&self, trace: usize, name: &str, why: Unwritten) -> Error {
        self.unwritten(match why {
            Unwritten::Refused(why) if name.is_empty() => {
                Unwritten::Refused(format!("trace {trace}: {why}"))
            }
            Unwritten::Refused(why) => Unwritten::Refused(format!("trace {trace}, {name}: {why}")),
            io => io,
        })
    }
}

fn not_numbers<T>(data: &Data) -> std::result::Result<T, Unwritten> {
    refused(format!(
        "its samples are {}, not numbers",
        data.dtype().name()
    ))
}

#[cfg(feature = "spool")]
fn mseed_spool(spool: &Spool, options: &Mseed, out: &mut dyn Write) -> Result<()> {
    let format = Format::mseed(options)?;
    // what one member's records state depends on the others' times, so each is
    // made twice, its samples read when it is written alone
    let mut traces = vec![];
    each_member(spool, |member, patch| {
        traces.extend(stretches(&patch, options, &format.of_member(member))?);
        Ok(())
    })?;
    if traces.is_empty() {
        return refused("the spool has no members").map_err(|e| format.unwritten(e));
    }
    let mut file = Stretches::of(traces);
    each_member(spool, |member, patch| {
        mseed_member(&patch, options, &format.of_member(member), (&mut file, out))
    })?;
    file.check(&options.layout())
        .map_err(|e| format.unwritten(e))
}

/// Each member that a selection left samples, with its place. Not `iter`'s,
/// which passes over a member whose file has changed.
#[cfg(feature = "spool")]
fn each_member(spool: &Spool, mut then: impl FnMut(usize, Patch) -> Result<()>) -> Result<()> {
    for member in 0..spool.len()? {
        match spool.get(member) {
            Err(e) if read_empty(&e) => continue,
            patch => then(member, patch?)?,
        }
    }
    Ok(())
}

fn mseed_patch(patch: &Patch, options: &Mseed, out: &mut dyn Write) -> Result<()> {
    let format = Format::mseed(options)?;
    let mut file = Stretches::of(stretches(patch, options, &format)?);
    mseed_member(patch, options, &format, (&mut file, out))?;
    file.check(&options.layout())
        .map_err(|e| format.unwritten(e))
}

/// What a miniSEED file is written to, with what is in it so far.
type Sink<'a> = (&'a mut Stretches, &'a mut dyn Write);

/// Where each of a patch's traces lies in time, in their order, and the rate
/// its recorder stated.
fn stretches(patch: &Patch, options: &Mseed, format: &Format) -> Result<Vec<Stretch>> {
    let refuse = |why| format.unwritten(why);
    let traces = Traces::of(patch).map_err(refuse)?;
    let rate = match patch.attrs().get(RATE) {
        Some(Value::Float(rate)) => Some(*rate),
        _ => None,
    };
    let start = traces.times.at(0).map_err(refuse)?;
    let ids = source_ids(&traces, options.version, format)?;
    let stretch = |source_id| Stretch {
        source_id,
        rate,
        start,
        count: traces.times.count as u64,
        step: traces.times.step,
    };
    Ok(ids.into_iter().map(stretch).collect())
}

/// One patch's records, trace after trace.
fn mseed_member(patch: &Patch, options: &Mseed, format: &Format, out: Sink<'_>) -> Result<()> {
    let refuse = |why| format.unwritten(why);
    let traces = Traces::of(patch).map_err(refuse)?;
    let ids = source_ids(&traces, options.version, format)?;
    let publication = publication(patch, options).map_err(refuse)?;
    let data = patch.data().apart()?;
    by_number!(
        &data.dtype().dtype,
        T => mseed_traces::<T>(&traces, &data, (&ids, publication), options, format, out),
        _ => not_numbers(&data).map_err(refuse),
    )
}

/// Each trace's source id, refused where two share one: they would be read
/// back as recordings of one source.
fn source_ids(traces: &Traces<'_>, version: u8, format: &Format) -> Result<Vec<String>> {
    let mut seen = HashMap::new();
    let mut out = vec![];
    for (trace, codes) in traces.codes.iter().enumerate() {
        let id = mseed::source_id(codes, version).map_err(|e| format.unwritten_at(trace, "", e))?;
        if let Some(before) = seen.insert(id.clone(), trace) {
            let why = format!("traces {before} and {trace} are both {id}");
            return refused(why).map_err(|e| format.unwritten(e));
        }
        out.push(id);
    }
    Ok(out)
}

/// The publication version a patch's records state.
fn publication(patch: &Patch, options: &Mseed) -> std::result::Result<u8, Unwritten> {
    if let Some(publication) = options.publication_version {
        return Ok(publication);
    }
    match patch.attrs().get(PUBLICATION) {
        None | Some(Value::Null) => Ok(if options.version == 2 { 2 } else { 1 }),
        Some(Value::Int(stated)) if u8::try_from(*stated).is_ok() => Ok(*stated as u8),
        Some(other) => refused(format!(
            "its attr {PUBLICATION} is {other:?}, not an integer from 0 to 255"
        )),
    }
}

/// The records of a patch's traces, held as `T`.
fn mseed_traces<T: Sample>(
    traces: &Traces<'_>,
    data: &Data,
    (ids, publication): (&[String], u8),
    options: &Mseed,
    format: &Format,
    (file, out): Sink<'_>,
) -> Result<()> {
    let all = data.view::<T>()?;
    for (trace, source_id) in ids.iter().enumerate() {
        T::numbers(traces.samples(&all, trace))
            .and_then(|samples| {
                let one = Trace {
                    source_id,
                    publication,
                    times: &traces.times,
                    samples: &samples,
                };
                mseed::write(&one, &options.layout(), file, out)
            })
            .map_err(|e| format.unwritten_at(trace, source_id, e))?;
    }
    Ok(())
}

/// The SAC file of a patch of one trace.
fn sac_patch(patch: &Patch, options: &Sac, out: &mut dyn Write) -> Result<()> {
    let format = Format::sac(options)?;
    let traces = Traces::of(patch).map_err(|e| format.unwritten(e))?;
    let count = traces.codes.len();
    if count > 1 {
        let why = format!(
            "it holds {count} traces, and a file one; write_sac_files writes a file a trace, \
             or select one"
        );
        return refused(why).map_err(|e| format.unwritten(e));
    }
    sac_trace(&traces, &patch.data().apart()?, 0, options, &format, out)
}

/// The SAC file of one of a patch's traces.
fn sac_trace(
    traces: &Traces<'_>,
    data: &Data,
    trace: usize,
    options: &Sac,
    format: &Format,
    out: &mut dyn Write,
) -> Result<()> {
    by_number!(
        &data.dtype().dtype,
        T => sac_samples::<T>(traces, data, trace, options, format, out),
        _ => not_numbers(data).map_err(|e| format.unwritten(e)),
    )
}

/// The SAC file of a trace held as `T`.
fn sac_samples<T: Sample>(
    traces: &Traces<'_>,
    data: &Data,
    trace: usize,
    options: &Sac,
    format: &Format,
    out: &mut dyn Write,
) -> Result<()> {
    let (all, codes) = (data.view::<T>()?, &traces.codes[trace]);
    T::singles(traces.samples(&all, trace), options.round_samples)
        .and_then(|samples| sac::write(codes, &traces.times, &samples, &options.layout(), out))
        .map_err(|e| {
            let named = codes.plain().join(".");
            format.unwritten_at(trace, named.trim_matches('.'), e)
        })
}

/// The name of each trace's file, its codes'; refused where they name none
/// on some system, or two traces' alike, capitals aside.
fn file_names(traces: &Traces<'_>, format: &Format) -> Result<Vec<String>> {
    let mut seen = HashMap::new();
    let mut out = vec![];
    for (trace, codes) in traces.codes.iter().enumerate() {
        let codes = sac::held_codes(codes).map_err(|e| format.unwritten_at(trace, "", e))?;
        let name = codes.join(".");
        let why = if codes.iter().all(String::is_empty) {
            Some("no code names its file; write_sac takes a path".to_string())
        } else if name.contains(['/', '\\', ':', '*', '?', '"', '<', '>', '|']) || device(&name) {
            Some(format!(
                "its codes {name:?} cannot name a file; write_sac takes a path"
            ))
        } else {
            (seen.insert(name.to_ascii_lowercase(), trace)).map(|before| {
                format!("its file would be that of trace {before}; write_sac takes a path")
            })
        };
        if let Some(why) = why {
            return refused(why).map_err(|e| format.unwritten_at(trace, "", e));
        }
        out.push(format!("{name}.sac"));
    }
    Ok(out)
}

/// Whether Windows takes a name for a device's, whatever follows its first
/// dot.
fn device(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or_default();
    let stem = stem.trim_end().to_ascii_uppercase();
    match stem.strip_prefix("COM").or(stem.strip_prefix("LPT")) {
        Some(port) => matches!(port.as_bytes(), [b'1'..=b'9']),
        None => matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL"),
    }
}
