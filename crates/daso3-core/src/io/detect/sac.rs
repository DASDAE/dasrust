//! SAC (`dascore.io.sac.utils._read_header`): a 632-byte header whose
//! version is 6 or 7 in either byte order, a positive finite step, and a
//! file the size its samples (and a version 7 footer) make. An HDF5 file
//! passes only by coincidence; one that does is dascore's to judge.

use super::{Answer, D, ask};
use crate::io::h5::File;

const HEADER: usize = 632;
const INTS: usize = 280;
// positions in the header's block of 40 ints
const NVHDR: usize = 6;
const NPTS: usize = 9;
const IFTYPE: usize = 15;
const LEVEN: usize = 35;
/// Spectral files hold two data sections, as unevenly sampled ones do.
const SPECTRAL: [i32; 2] = [2, 3];
const FOOTER: i128 = 22 * 8;

pub fn detect(file: &File) -> D<Answer> {
    if file.stat.size < HEADER as u64 {
        return Ok(Answer::No);
    }
    let mut head = [0u8; HEADER];
    if file.read_at(&mut head, 0).is_err() {
        return ask("the SAC header could not be read");
    }
    let int = |at: usize, big: bool| {
        let b: [u8; 4] = head[INTS + 4 * at..INTS + 4 * at + 4]
            .try_into()
            .expect("4 bytes");
        if big {
            i32::from_be_bytes(b)
        } else {
            i32::from_le_bytes(b)
        }
    };
    let Some(big) = [false, true]
        .into_iter()
        .find(|&big| matches!(int(NVHDR, big), 6 | 7))
    else {
        return Ok(Answer::No);
    };
    let first: [u8; 4] = head[..4].try_into().expect("4 bytes");
    let delta = if big {
        f32::from_be_bytes(first)
    } else {
        f32::from_le_bytes(first)
    };
    let (npts, iftype, leven) = (int(NPTS, big), int(IFTYPE, big), int(LEVEN, big));
    let sections = if leven == 0 || SPECTRAL.contains(&iftype) {
        2
    } else {
        1
    };
    let footer = if int(NVHDR, big) == 7 { FOOTER } else { 0 };
    let data = file.stat.size as i128 - HEADER as i128 - footer;
    let sized = npts >= 0 && data == 4 * npts as i128 * sections;
    if sized && delta > 0.0 && delta.is_finite() {
        return ask("an HDF5 file holding a SAC header");
    }
    Ok(Answer::No)
}
