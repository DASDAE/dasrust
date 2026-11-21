//! Nokia OFDR HDF5 (`NokiaOFDRH5V1.get_version`).

use super::{Answer, D, claim, get, has_all};
use crate::io::h5::File;

const ATTRS: [&str; 2] = ["shm_type", "stream.proc_start"];

pub fn detect(file: &File, version: &str) -> D<Answer> {
    match get(file, "data")? {
        Some(o) if has_all(&o, &ATTRS) => claim(version),
        _ => Ok(Answer::No),
    }
}
