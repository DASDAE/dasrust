//! How the formats are written: each option at its default until set.

use dasrust_core::io::kernels::mseed::write::{self as mseed, Coding};
use dasrust_core::io::kernels::sac::write as sac;

/// How miniSEED is written, each option set by its builder method:
///
/// ```
/// use dasrust::{Mseed, MseedEncoding};
///
/// let options = Mseed::default().version(3).encoding(MseedEncoding::Int32);
/// ```
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Mseed {
    /// The format version, 2 or 3; 2 by default, the one every program
    /// reads. Version 3 holds times to the nanosecond, rates in double
    /// precision and longer codes.
    pub version: u8,
    /// How integers are encoded; floats are written as they are.
    pub encoding: Coding,
    /// The longest record, in bytes, 4096 by default: every record's
    /// length in version 2, a power of two from 256 to 131,072; up to 10
    /// MiB in version 3.
    pub record_length: usize,
    /// The publication version; None, the default, for each patch's
    /// `mseed_publication_version` attr, or without one 1 in version 3 and
    /// 2 in version 2, whose quality `D` states nothing.
    pub publication_version: Option<u8>,
    /// Whether times the version does not hold are rounded, rather than
    /// refused as by default: in version 2 each record's start to the
    /// microsecond, and the rate to what a ratio of two integers up to
    /// 32,767, or a float32, holds; and, in both, members of a spool that
    /// touch to half a step, read back as one recording. A sample that
    /// would move by half a step is refused still, over the whole of a
    /// trace.
    pub round_times: bool,
}

impl Default for Mseed {
    fn default() -> Mseed {
        Mseed {
            version: 2,
            encoding: Coding::Auto,
            record_length: 4096,
            publication_version: None,
            round_times: false,
        }
    }
}

impl Mseed {
    pub fn version(mut self, version: u8) -> Mseed {
        self.version = version;
        self
    }

    pub fn encoding(mut self, encoding: Coding) -> Mseed {
        self.encoding = encoding;
        self
    }

    pub fn record_length(mut self, bytes: usize) -> Mseed {
        self.record_length = bytes;
        self
    }

    pub fn publication_version(mut self, publication: u8) -> Mseed {
        self.publication_version = Some(publication);
        self
    }

    pub fn round_times(mut self, round: bool) -> Mseed {
        self.round_times = round;
        self
    }

    pub(super) fn layout(&self) -> mseed::Layout {
        mseed::Layout {
            version: self.version,
            coding: self.encoding,
            record_length: self.record_length,
            round_times: self.round_times,
        }
    }
}

/// How SAC is written, each option set by its builder method:
///
/// ```
/// use dasrust::Sac;
///
/// let options = Sac::default().version(7).round_samples(true);
/// ```
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Sac {
    /// The header version, 6 or 7; 6 by default, the one every program
    /// reads. Version 7 adds the step and the begin time in double
    /// precision, after the samples.
    pub version: u8,
    /// Whether times the version does not hold are rounded, rather than
    /// refused as by default: in version 6 the step to the nearest
    /// float32, within 6 parts in 10^8. A sample that would move by half a
    /// step is refused still.
    pub round_times: bool,
    /// Whether samples float32 does not hold, float64 ones and integers
    /// past 2^24, are rounded to the nearest it does, rather than refused
    /// as by default.
    pub round_samples: bool,
}

impl Default for Sac {
    fn default() -> Sac {
        Sac {
            version: 6,
            round_times: false,
            round_samples: false,
        }
    }
}

impl Sac {
    pub fn version(mut self, version: u8) -> Sac {
        self.version = version;
        self
    }

    pub fn round_times(mut self, round: bool) -> Sac {
        self.round_times = round;
        self
    }

    pub fn round_samples(mut self, round: bool) -> Sac {
        self.round_samples = round;
        self
    }

    pub(super) fn layout(&self) -> sac::Layout {
        sac::Layout {
            version: self.version,
            round_times: self.round_times,
        }
    }
}
