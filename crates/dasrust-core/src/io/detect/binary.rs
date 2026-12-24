//! The detectors of formats that are not HDF5, each reading the bytes its
//! dascore reader reads: TDMS's lead-in (`_get_version_str`), SEG-Y's
//! binary header (`_parse_binary_header`), MiniSEED's fixed header
//! (`_detect_format`) and the document of DASCore's Arrow patches
//! (`read_document`).

use super::{Answer, D};
use crate::io::bytes;
use crate::io::file::File;
use crate::io::kernels::{arrow, segy, tdms};

/// The first `len` bytes of a file, or fewer where it is shorter.
fn head(file: &File, len: usize) -> D<Vec<u8>> {
    let len = len.min(usize::try_from(file.stat.size).unwrap_or(len));
    bytes::read(file, 0, len).map_err(|why| Answer::Ask(why.0))
}

/// TDMS: the reader's version for a file stating any version, since the
/// parts it reads may not differ (`TDMSFormatterV4713.get_version`).
pub fn tdms(file: &File) -> D<Answer> {
    let head = head(file, tdms::LEAD_IN)?;
    Ok(match tdms::lead_in(&head) {
        Some(lead) if &lead.tag == b"TDSm" => Answer::Claim("4713".into()),
        _ => Answer::No,
    })
}

/// SEG-Y: the revision its binary header states.
pub fn segy(file: &File) -> D<Answer> {
    match segy::binary_header(file) {
        Ok(Some(found)) => Ok(Answer::Claim(found.version)),
        Ok(None) => Ok(Answer::No),
        Err(why) => Err(Answer::Ask(why.0)),
    }
}

/// DASCore's Arrow patches: an Arrow stream or file whose schema holds a
/// patch's document.
pub fn arrow(file: &File) -> D<Answer> {
    match arrow::Parsed::of(file) {
        Ok(parsed) if parsed.is_some() => Ok(Answer::Claim("1".into())),
        Ok(_) => Ok(Answer::No),
        Err(why) => Err(Answer::Ask(why.0)),
    }
}

/// `_is_seed_code`, but a blank one is a code too, and one in lower case, as
/// `write_mseed` writes it: only letters and digits (and spaces).
fn seed_code(value: &[u8], space: bool) -> bool {
    let allowed = |c: &u8| c.is_ascii_alphanumeric() || (space && *c == b' ');
    value.iter().all(allowed)
}

/// `_detect_mseed_v2_header`, the station and the network blank or not, as
/// it takes the channel: SEED pads a code that is absent with spaces.
fn mseed_v2(h: &[u8]) -> bool {
    if h.len() < 48 || !h[..6].iter().all(u8::is_ascii_digit) {
        return false;
    }
    if !b"DRQM".contains(&h[6]) || !matches!(h[7], 0 | 32) || !seed_code(&h[8..13], true) {
        return false;
    }
    let mut channel = &h[15..18];
    while let [rest @ .., b' '] = channel {
        channel = rest;
    }
    if !seed_code(channel, false) {
        return false;
    }
    if !seed_code(&h[18..20], true) {
        return false;
    }
    // the numbers are big-endian or, as some writers store them, little-endian
    [true, false]
        .into_iter()
        .any(|big| mseed_v2_numbers(h, big))
}

/// `_v2_numbers_valid`: a fixed header's time, sample count and offsets
/// plausible in one byte order.
fn mseed_v2_numbers(h: &[u8], big: bool) -> bool {
    let u16_at = |at: usize| match big {
        true => u16::from_be_bytes([h[at], h[at + 1]]),
        false => u16::from_le_bytes([h[at], h[at + 1]]),
    };
    let (year, day) = (u16_at(20), u16_at(22));
    let (hour, minute, second) = (h[24], h[25], h[26]);
    let (fraction, samples) = (u16_at(28), u16_at(30));
    let (data, blockette) = (u16_at(44), u16_at(46));
    let time = (1900..=2600).contains(&year)
        && (1..=366).contains(&day)
        && hour <= 23
        && minute <= 59
        && second <= 60
        && fraction <= 9_999;
    time && data >= 48 && (blockette == 0 || blockette >= 48) && samples > 0
}

/// MiniSEED: version 3 by its marker, version 2 by a plausible fixed header.
pub fn mseed(file: &File) -> D<Answer> {
    let head = head(file, 48)?;
    Ok(if head.starts_with(b"MS\x03") {
        Answer::Claim("3".into())
    } else if mseed_v2(&head) {
        Answer::Claim("2".into())
    } else {
        Answer::No
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_codes() {
        assert!(seed_code(b"AB 1 ", true));
        assert!(seed_code(b"   ", true));
        assert!(!seed_code(b"   ", false));
        assert!(seed_code(b"ab1", false));
        assert!(!seed_code(b"A-B", true));
        assert!(!seed_code(b"A B", false));
    }
}
