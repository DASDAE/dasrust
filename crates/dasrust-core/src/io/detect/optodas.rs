//! OptoDAS (`dascore.io.optodas.utils._get_opto_das_version_str`).

use super::py::{scalar_value, str_unbyte};
use super::{Answer, D, claim_text, found, root_members};
use crate::io::h5::File;

const MEMBERS: [&str; 5] = ["acqSpec", "header", "cableSpec", "data", "fileVersion"];

pub fn detect(file: &File) -> D<Answer> {
    let names = root_members(file)?;
    if !MEMBERS.iter().all(|m| names.iter().any(|n| n == m)) {
        return Ok(Answer::No);
    }
    let o = found(file, "/fileVersion")?;
    claim_text(str_unbyte(&scalar_value(&o)?)?)
}
