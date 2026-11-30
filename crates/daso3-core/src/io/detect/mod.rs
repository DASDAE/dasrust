//! The formats' detectors: each answers as its dascore reader's
//! `get_version` judges a file, reading only what that reads. A detector
//! claims a version, says no (where the Python detector returns None or
//! raises, which detection reads as no), or asks: the file is the Python
//! detector's to judge, where it reads something this does not decide. An
//! HDF5 format's detector says no to a file h5py cannot open.

mod ai4eps;
mod ap_sensing;
mod aragon;
mod asdf;
mod binary;
mod dasdae;
mod dashdf5;
mod dasvader;
mod febus;
mod gdr;
pub mod h5simple;
mod netcdf;
mod neubrex;
mod nokia;
mod odh4;
mod optodas;
mod prodml;
mod puniu;
pub mod py;
mod sac;
mod silixa;
pub mod steps;
mod terra15;
mod uptech;

use std::sync::Arc;

use super::h5::{File, Obj};

/// A detector's answer for a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    Claim(String),
    No,
    Ask(String),
}

/// A detector's work: its answer as an error short-circuits the rest.
type D<T> = Result<T, Answer>;

fn ask<T>(why: impl Into<String>) -> D<T> {
    Err(Answer::Ask(why.into()))
}

/// The detectors, one per dascore `get_version` (with its `_version_check`
/// where a class states one).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Detector {
    Ai4eps,
    ApSensing,
    Aragon,
    Asdf,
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
    pub const ALL: [Detector; 33] = [
        Detector::Ai4eps,
        Detector::ApSensing,
        Detector::Aragon,
        Detector::Asdf,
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
            Detector::Ai4eps => ai4eps::detect(file, version),
            Detector::ApSensing => ap_sensing::detect(file),
            Detector::Aragon => aragon::detect(file),
            Detector::Asdf => asdf::detect(file),
            Detector::Dasdae => dasdae::detect(file),
            Detector::Dashdf5 => dashdf5::detect(file),
            Detector::Dasvader => dasvader::detect(file, version),
            Detector::Febus => febus::a1(file),
            Detector::FebusBsl => febus::bsl(file, version),
            Detector::FebusMtx => febus::mtx(file, version),
            Detector::FebusT1 => febus::t1(file, version),
            Detector::Gdr => gdr::detect(file),
            Detector::H5Simple => h5simple::detect(file, version),
            Detector::Mseed => binary::mseed(file),
            Detector::NetcdfCf => netcdf::cf(file),
            Detector::NetcdfNoCf | Detector::Xdas => netcdf::marked(file),
            Detector::NeubrexDas => neubrex::das(file, version),
            Detector::NeubrexRfs => neubrex::rfs(file, version),
            Detector::NokiaH5 => nokia::detect(file, version),
            Detector::Odh4 => odh4::detect(file, version),
            Detector::OptoDas => optodas::detect(file),
            Detector::Prodml => prodml::detect(file),
            Detector::ProdmlFlat => prodml::flat(file, version),
            Detector::Puniu => puniu::detect(file, version),
            Detector::Sac => sac::detect(file),
            Detector::Segy => binary::segy(file),
            Detector::SilixaH5 => silixa::h5(file, version),
            Detector::SilixaCarina => silixa::carina(file, version),
            Detector::SilixaIdas2 => silixa::idas2(file, version),
            Detector::Tdms => binary::tdms(file),
            Detector::Terra15 => terra15::detect(file),
            Detector::Uptech => uptech::detect(file, version),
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
            Detector::Mseed | Detector::Sac | Detector::Segy | Detector::Tdms
        )
    }

    /// The names a detector checks, for the test that holds them to the
    /// dascore readers' constants.
    pub fn names(self) -> Vec<(&'static str, Vec<&'static str>)> {
        match self {
            Detector::Ai4eps => vec![("_REQUIRED_STRUCTURE", ai4eps::STRUCTURE.to_vec())],
            Detector::Dashdf5 => vec![("_REQUIRED_GROUPS", dashdf5::GROUPS.to_vec())],
            Detector::Dasvader => vec![
                ("EXPECTED", dasvader::EXPECTED.to_vec()),
                ("DATA_NAMES", dasvader::DATA.to_vec()),
            ],
            Detector::FebusBsl => vec![
                ("_BSL_H5_DATASETS", febus::BSL_DATASETS.to_vec()),
                ("_BSL_H5_ATTRS", febus::BSL_ATTRS.to_vec()),
            ],
            Detector::FebusMtx => vec![
                ("_MTX_H5_DATASETS", febus::MTX_DATASETS.to_vec()),
                ("_MTX_H5_ATTRS", febus::MTX_ATTRS.to_vec()),
            ],
            Detector::FebusT1 => vec![("_DATA", vec![febus::T1_GROUP])],
            Detector::Gdr => vec![("_BASE_STRUCTURE", gdr::STRUCTURE.to_vec())],
            Detector::H5Simple => vec![
                ("DATA_ARRAY_NAMES", h5simple::DATA.to_vec()),
                ("TIME_ARRAY_NAMES", h5simple::TIME.to_vec()),
                ("FILE_FORMAT_ATTR_NAMES", h5simple::FORMAT_ATTRS.to_vec()),
            ],
            Detector::Odh4 => vec![("_REQUIRED_ATTRS", odh4::ATTRS.to_vec())],
            Detector::Prodml => vec![
                ("_EXPECTED_ATTRS", prodml::ATTRS.to_vec()),
                ("_VERSION_ATTRS", prodml::VERSION_ATTRS.to_vec()),
            ],
            Detector::ProdmlFlat => vec![
                ("_FLAT_ATTRS", prodml::FLAT_ATTRS.to_vec()),
                ("_FLAT_DATASET", vec![prodml::FLAT]),
            ],
            Detector::Puniu => vec![
                ("_REQUIRED_ATTRS", puniu::ATTRS.to_vec()),
                ("_DATASET", vec![puniu::DATASET]),
            ],
            Detector::SilixaH5 => vec![("_EXPECTED_ATTRS", silixa::H5_ATTRS.to_vec())],
            Detector::SilixaCarina => vec![
                ("_CARINA_EXPECTED_ATTRS", silixa::CARINA_ATTRS.to_vec()),
                ("_CARINA_DATA_NAME", vec![silixa::CARINA_DATA]),
                ("_CARINA_CHANNEL_MAP", vec![silixa::CARINA_MAP]),
            ],
            Detector::SilixaIdas2 => vec![
                ("_IDAS2_EXPECTED_ATTRS", silixa::IDAS2_ATTRS.to_vec()),
                ("_IDAS2_DATA_NAME", vec![silixa::IDAS2_DATA]),
            ],
            Detector::Uptech => vec![
                ("_ATTRS", uptech::ATTRS.to_vec()),
                ("_DATASET", vec![uptech::DATASET]),
                ("_TIME", vec![uptech::TIME]),
            ],
            _ => vec![],
        }
    }
}

// --- the file's objects, as the Python detectors reach them -----------------

fn obj(file: &File, path: &str) -> D<Option<Arc<Obj>>> {
    file.obj(path).map_err(|e| Answer::Ask(e.0))
}

fn root(file: &File) -> D<Arc<Obj>> {
    file.root().map_err(|e| Answer::Ask(e.0))
}

/// `group.get(name)` of the root, by a path from it.
fn get(file: &File, name: &str) -> D<Option<Arc<Obj>>> {
    obj(file, &format!("/{name}"))
}

/// An object a listing or an earlier lookup found, by its path from the
/// root.
fn found(file: &File, path: &str) -> D<Arc<Obj>> {
    Ok(obj(file, path)?.expect("an object already found"))
}

/// A group's member names (`set(group)`), None for a dataset.
fn members(o: &Obj) -> D<Option<Vec<&str>>> {
    match o.members() {
        Ok(Some(x)) => Ok(Some(x.iter().map(|m| m.0.as_str()).collect())),
        Ok(None) => Ok(None),
        Err(why) => ask(why.0),
    }
}

fn root_members(file: &File) -> D<Vec<String>> {
    let r = root(file)?;
    Ok(members(&r)?
        .unwrap_or_default()
        .into_iter()
        .map(str::to_string)
        .collect())
}

/// Whether an object holds every attribute named.
fn has_all(o: &Obj, names: &[&str]) -> bool {
    names.iter().all(|x| o.attrs.contains_key(*x))
}

/// `len(getattr(x, "shape", None) or ())`: a dataset's rank, else 0.
fn rank(o: Option<&Obj>) -> usize {
    o.and_then(Obj::info).map_or(0, |x| x.shape.len())
}

/// `h5_matches_structure`: each "path" an object, each "path.attr" an
/// attribute of one.
fn matches_structure(file: &File, structure: &[&str]) -> D<bool> {
    for address in structure {
        let (base, attr) = match address.split_once('.') {
            Some((base, attr)) => (base, Some(attr)),
            None => (*address, None),
        };
        let Some(o) = get(file, base)? else {
            return Ok(false);
        };
        if attr.is_some_and(|a| !o.attrs.contains_key(a)) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// A reader claiming its own version.
fn claim(version: &str) -> D<Answer> {
    Ok(Answer::Claim(version.to_string()))
}

/// `str(version) or None`: a claim of non-empty text.
fn claim_text(version: String) -> D<Answer> {
    Ok(if version.is_empty() {
        Answer::No
    } else {
        Answer::Claim(version)
    })
}
