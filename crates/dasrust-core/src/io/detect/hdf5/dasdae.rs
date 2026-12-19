//! DASDAE (`DASDAEV1.get_version`).

use super::py::{text_is, unbyte};
use super::{ask, root};
use crate::io::detect::{Answer, D};
use crate::io::h5::File;

pub fn detect(file: &File) -> D<Answer> {
    let r = root(file)?;
    let format = match r.attrs.get("__format__") {
        None => false,
        Some(v) => text_is(v, "DASDAE")?,
    };
    if !format {
        return Ok(Answer::No);
    }
    match r.attrs.get("__DASDAE_version__") {
        None => Ok(Answer::Claim(String::new())),
        Some(v) => match unbyte(v)? {
            Some(s) => Ok(Answer::Claim(s)),
            None => ask("a version not text"),
        },
    }
}
