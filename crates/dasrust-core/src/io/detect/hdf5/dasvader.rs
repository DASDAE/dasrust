//! DASVader (`dascore.io.dasvader.utils._is_dasvader_jld2`).

use super::{claim, get};
use crate::io::detect::{Answer, D};
use crate::io::h5::File;

pub const EXPECTED: [&str; 3] = ["htime", "offset", "time"];
pub const DATA: [&str; 2] = ["data", "strainrate"];

pub fn detect(file: &File, version: &str) -> D<Answer> {
    let Some(o) = get(file, "dDAS")? else {
        return Ok(Answer::No);
    };
    // a group has no dtype, and a type of no fields raises building a set
    let Some(fields) = o.info().and_then(|x| x.fields.as_ref()) else {
        return Ok(Answer::No);
    };
    let has = |x: &&str| fields.iter().any(|f| f == x);
    if EXPECTED.iter().all(has) && DATA.iter().any(has) {
        claim(version)
    } else {
        Ok(Answer::No)
    }
}
