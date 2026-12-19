//! ASDF (`dascore.io.asdf.utils.get_asdf_version`).

use super::py::{str_unbyte, text_is};
use super::{root, root_members};
use crate::io::detect::{Answer, D};
use crate::io::h5::File;

const VERSION: &str = "1.0";

pub fn detect(file: &File) -> D<Answer> {
    let r = root(file)?;
    let format = match r.attrs.get("file_format") {
        None => false,
        Some(v) => text_is(v, "ASDF")?,
    };
    if !format || !root_members(file)?.iter().any(|n| n == "Waveforms") {
        return Ok(Answer::No);
    }
    let version = match r.attrs.get("file_format_version") {
        None => String::new(),
        Some(v) => str_unbyte(v)?,
    };
    let parts: Vec<&str> = version.split('.').take(2).collect();
    Ok(if parts == ["1", "0"] {
        Answer::Claim(VERSION.into())
    } else {
        Answer::No
    })
}
