//! Detection as dascore orders it: each reader dascore would try, in its
//! order, is a step the engine answers or one that makes the whole call
//! dascore's.

use super::{Answer, Detector};
use crate::io::bytes;
use crate::io::file::File;

/// One reader of detection's order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// A built-in reader whose detector the engine runs: its name, the
    /// version it is, and its detector.
    Native {
        name: String,
        version: String,
        detector: Detector,
    },
    /// A built-in reader of another kind of file, which never claims one
    /// starting with the HDF5 signature or a miniSEED header; dascore's to
    /// try on any other.
    RuledOut,
    /// Any other reader: dascore's to try.
    Python,
}

/// What walking the steps found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Found {
    /// The reader's name and the version its detector claimed.
    Format(String, String),
    /// No reader claims the file.
    Unknown,
    /// A step before any claim is dascore's to answer, so the whole call is.
    Dascore(String),
}

/// Walk the steps over a file: the first claim answers; an ask, a Python
/// step, or a ruled-out step over a file it may claim, before it makes the
/// call dascore's.
pub fn walk(file: &File, steps: &[Step]) -> Found {
    for step in steps {
        match step {
            Step::Native {
                name,
                version,
                detector,
            } => match detector.answer(file, version) {
                Answer::Claim(v) => return Found::Format(name.clone(), v),
                Answer::No => {}
                Answer::Ask(why) => return Found::Dascore(why),
            },
            Step::RuledOut if file.is_hdf5() || is_mseed(file) || is_arrow(file) => {}
            Step::RuledOut => return Found::Dascore("a reader of other files".into()),
            Step::Python => return Found::Dascore("a reader the engine does not judge".into()),
        }
    }
    Found::Unknown
}

/// Whether a file is miniSEED, as its first 48 bytes tell.
fn is_mseed(file: &File) -> bool {
    matches!(Detector::Mseed.answer(file, ""), Answer::Claim(_))
}

/// Whether a file is Arrow's, a table (Feather) or a patch, as its first
/// bytes tell.
fn is_arrow(file: &File) -> bool {
    bytes::read(file, 0, 6).is_ok_and(|head| head == b"ARROW1")
}
