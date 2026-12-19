//! AI4EPS (`dascore.io.ai4eps.utils._is_ai4eps`).

use super::{claim, get, matches_structure, rank};
use crate::io::detect::{Answer, D};
use crate::io::h5::File;

pub const STRUCTURE: [&str; 5] = [
    "data.begin_time",
    "data.end_time",
    "data.dt_s",
    "data.dx_m",
    "data.unit",
];

pub fn detect(file: &File, version: &str) -> D<Answer> {
    if !matches_structure(file, &STRUCTURE)? || rank(get(file, "data")?.as_deref()) != 2 {
        return Ok(Answer::No);
    }
    claim(version)
}
