//! PRODML (`dascore.io.prodml.utils._get_prodml_version_str`) and its flat
//! layout (`_is_flat_prodml`).

use super::py::str_unbyte;
use super::{claim, claim_text, get, has_all};
use crate::io::detect::{Answer, D};
use crate::io::h5::File;

pub const ATTRS: [&str; 4] = [
    "NumberOfLoci",
    "SpatialSamplingInterval",
    "StartLocusIndex",
    "uuid",
];
pub const VERSION_ATTRS: [&str; 2] = ["schemaVersion", "SchemaVersion"];
pub const FLAT: &str = "DAS";
pub const FLAT_ATTRS: [&str; 12] = [
    "AmpScaling",
    "Count",
    "FibreLengthMultiplier",
    "GaugeLength",
    "NumberOfLoci",
    "OutputDataRate",
    "PartEndTime",
    "PartStartTime",
    "RawDataUnit",
    "SpatialResolution",
    "StartDistance",
    "StopDistance",
];

pub fn detect(file: &File) -> D<Answer> {
    let Some(acq) = get(file, "Acquisition")? else {
        return Ok(Answer::No);
    };
    let Some(name) = VERSION_ATTRS.iter().find(|x| acq.attrs.contains_key(**x)) else {
        return Ok(Answer::No);
    };
    if !has_all(&acq, &ATTRS) {
        return Ok(Answer::No);
    }
    claim_text(str_unbyte(&acq.attrs[*name])?)
}

pub fn flat(file: &File, version: &str) -> D<Answer> {
    match get(file, FLAT)? {
        Some(o) if !o.is_group() && has_all(&o, &FLAT_ATTRS) => claim(version),
        _ => Ok(Answer::No),
    }
}
