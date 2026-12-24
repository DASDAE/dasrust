//! The formats' detectors: each answers as its dascore reader's
//! `get_version` judges a file, reading only what that reads. A detector
//! claims a version, says no (where the Python detector returns None or
//! raises, which detection reads as no), or asks: the file is the Python
//! detector's to judge, where it reads something this does not decide. An
//! HDF5 format's detector says no to a file h5py cannot open.

mod binary;
#[cfg(feature = "hdf5")]
pub mod hdf5;
mod sac;
pub mod steps;

use super::file::File;

/// A detector's answer for a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    Claim(String),
    No,
    Ask(String),
}

/// A detector's work: its answer as an error short-circuits the rest.
type D<T> = Result<T, Answer>;

/// The detectors, one per dascore `get_version` (with its `_version_check`
/// where a class states one).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Detector {
    Ai4eps,
    ApSensing,
    Aragon,
    Asdf,
    Dasarrow,
    Dasdae,
    Dashdf5,
    Dasvader,
    Febus,
    FebusBsl,
    FebusMtx,
    FebusT1,
    Gdr,
    H5Simple,
    Mseed,
    NetcdfCf,
    NetcdfNoCf,
    NeubrexDas,
    NeubrexRfs,
    NokiaH5,
    Odh4,
    OptoDas,
    Prodml,
    ProdmlFlat,
    Puniu,
    Sac,
    Segy,
    SilixaH5,
    SilixaCarina,
    SilixaIdas2,
    Tdms,
    Terra15,
    Uptech,
    Xdas,
}

impl Detector {
    /// Every detector.
    pub const ALL: [Detector; 34] = [
        Detector::Ai4eps,
        Detector::ApSensing,
        Detector::Aragon,
        Detector::Asdf,
        Detector::Dasarrow,
        Detector::Dasdae,
        Detector::Dashdf5,
        Detector::Dasvader,
        Detector::Febus,
        Detector::FebusBsl,
        Detector::FebusMtx,
        Detector::FebusT1,
        Detector::Gdr,
        Detector::H5Simple,
        Detector::Mseed,
        Detector::NetcdfCf,
        Detector::NetcdfNoCf,
        Detector::NeubrexDas,
        Detector::NeubrexRfs,
        Detector::NokiaH5,
        Detector::Odh4,
        Detector::OptoDas,
        Detector::Prodml,
        Detector::ProdmlFlat,
        Detector::Puniu,
        Detector::Sac,
        Detector::Segy,
        Detector::SilixaH5,
        Detector::SilixaCarina,
        Detector::SilixaIdas2,
        Detector::Tdms,
        Detector::Terra15,
        Detector::Uptech,
        Detector::Xdas,
    ];

    /// The answer for a file of the reader of version `version` (the
    /// version a reader answering its own claims).
    pub fn answer(self, file: &File, version: &str) -> Answer {
        if !file.is_hdf5() && !self.reads_bytes() {
            return Answer::No;
        }
        let out = match self {
            Detector::Dasarrow => binary::arrow(file),
            Detector::Mseed => binary::mseed(file),
            Detector::Sac => sac::detect(file),
            Detector::Segy => binary::segy(file),
            Detector::Tdms => binary::tdms(file),
            _ => self.answer_hdf5(file, version),
        };
        match out {
            Ok(x) | Err(x) => x,
        }
    }

    /// Whether the detector reads a file's bytes rather than its HDF5
    /// structure.
    pub fn reads_bytes(self) -> bool {
        matches!(
            self,
            Detector::Dasarrow | Detector::Mseed | Detector::Sac | Detector::Segy | Detector::Tdms
        )
    }
}

/// A build without the `hdf5` feature opens no file as HDF5, so no HDF5
/// format's detector is asked of one.
#[cfg(not(feature = "hdf5"))]
impl Detector {
    fn answer_hdf5(self, _file: &File, _version: &str) -> D<Answer> {
        Ok(Answer::No)
    }
}
