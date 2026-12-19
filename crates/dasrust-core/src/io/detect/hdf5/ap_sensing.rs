//! AP Sensing (`dascore.io.ap_sensing.utils._get_version_string`).

use super::py::{py_str, unpack};
use super::{claim_text, has_all, root, root_members};
use crate::io::detect::{Answer, D};
use crate::io::h5::File;

const ATTRS: [&str; 3] = ["AppVersion", "FileVersion", "OpticalChannelNumber"];
const GROUPS: [&str; 4] = ["DAQ", "Interrogator", "Metadata", "ProcessingServer"];

pub fn detect(file: &File) -> D<Answer> {
    let r = root(file)?;
    if !has_all(&r, &ATTRS) {
        return Ok(Answer::No);
    }
    let names = root_members(file)?;
    if !GROUPS.iter().all(|g| names.iter().any(|n| n == g)) {
        return Ok(Answer::No);
    }
    claim_text(py_str(&unpack(&r.attrs["FileVersion"]))?)
}
