//! Terra15 (`dascore.io.terra15.utils._get_terra15_version_str`).

use super::py::py_str;
use super::{claim_text, has_all, root};
use crate::io::detect::{Answer, D};
use crate::io::h5::File;

const ATTRS: [&str; 4] = [
    "acoustic_bandwidth_end",
    "amplifier_incoming_current",
    "file_start_computer_time",
    "file_version",
];

pub fn detect(file: &File) -> D<Answer> {
    let r = root(file)?;
    if !has_all(&r, &ATTRS) {
        return Ok(Answer::No);
    }
    claim_text(py_str(&r.attrs["file_version"])?)
}
