//! SAC (`dascore.io.sac.utils._read_header`): the header's version, where
//! the file is a SAC binary file, HDF5 or not.

use super::{Answer, D};
use crate::io::file::File;
use crate::io::kernels::sac;

pub fn detect(file: &File) -> D<Answer> {
    match sac::header(file) {
        Ok(Some(header)) => Ok(Answer::Claim(header.version.to_string())),
        Ok(None) => Ok(Answer::No),
        Err(why) => Err(Answer::Ask(why.0)),
    }
}
