//! Neubrex DAS (`utils_das._is_neubrex`) and RFS (`utils_rfs._is_neubrex`).

use super::{claim, get, has_all, root_members};
use crate::io::detect::{Answer, D};
use crate::io::h5::File;

const DAS_ATTRS: [&str; 6] = [
    "NEUBRESCOPE.DAS.Model",
    "StartPosition",
    "StopPosition",
    "SpatialSamplingInterval",
    "GPSTimeStamp(UTC)",
    "CPUTimeStamp(UTC)",
];
const RFS_KEYS: [&str; 3] = ["data", "depth", "stamps"];
const RFS_ATTRS: [&str; 3] = ["DataUnitLabel", "StartDateTime", "EndDateTime"];

/// An object (`get(name)`) holding every attribute named.
fn attrs_of(file: &File, name: &str, attrs: &[&str], version: &str) -> D<Answer> {
    match get(file, name)? {
        Some(o) if has_all(&o, attrs) => claim(version),
        _ => Ok(Answer::No),
    }
}

pub fn das(file: &File, version: &str) -> D<Answer> {
    attrs_of(file, "Acoustic", &DAS_ATTRS, version)
}

pub fn rfs(file: &File, version: &str) -> D<Answer> {
    let names = root_members(file)?;
    if !RFS_KEYS.iter().all(|k| names.iter().any(|n| n == k)) {
        return Ok(Answer::No);
    }
    attrs_of(file, "data", &RFS_ATTRS, version)
}
