//! Uptech (`dascore.io.uptech.utils._is_uptech`).

use super::{claim, get, has_all};
use crate::io::detect::{Answer, D};
use crate::io::h5::File;

pub const DATASET: &str = "Acquisition/StrainRate";
pub const TIME: &str = "Acquisition/Time";
pub const ATTRS: [&str; 5] = [
    "acquisition_frequency",
    "fiber_length",
    "gauge_length",
    "sampling_interval",
    "spatial_resolution",
];

pub fn detect(file: &File, version: &str) -> D<Answer> {
    let (Some(data), Some(time)) = (get(file, DATASET)?, get(file, TIME)?) else {
        return Ok(Answer::No);
    };
    let (Some(d), Some(t)) = (data.info(), time.info()) else {
        return Ok(Answer::No);
    };
    if d.shape.len() != 2 || t.shape.len() != 1 || t.shape[0] != d.shape[0] {
        return Ok(Answer::No);
    }
    if has_all(&data, &ATTRS) {
        claim(version)
    } else {
        Ok(Answer::No)
    }
}
