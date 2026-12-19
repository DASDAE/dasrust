//! ODH4 (`dascore.io.odh4.utils._is_odh4`).

use super::{claim, get, has_all, rank, root};
use crate::io::detect::{Answer, D};
use crate::io::h5::File;

pub const ATTRS: [&str; 9] = [
    "GL m",
    "channel spacing m",
    "channel_end",
    "channel_start",
    "endtime",
    "raw_data_units",
    "sampling rate Hz",
    "scale factor to strain",
    "starttime",
];

pub fn detect(file: &File, version: &str) -> D<Answer> {
    if rank(get(file, "raw_data")?.as_deref()) != 2 || !has_all(&*root(file)?, &ATTRS) {
        return Ok(Answer::No);
    }
    claim(version)
}
