//! The built-in readers the engine runs no detector for, and the check
//! that rules each out of a file that is not HDF5: what its dascore
//! detector reads first, where any other answer is no. A file one of them
//! may claim is undecided. Moves to the core's `io::native` with
//! detection.

use std::path::Path;

/// The most of a file the checks read: RSF's header (`HEADER_MAX`).
pub const HEAD_BYTES: u64 = 1 << 16;

/// Whether the reader named cannot claim a file starting with `head` at
/// `path`, as its detector would find; false for a reader with no check.
pub fn rules_out(name: &str, head: &[u8], path: &Path) -> bool {
    match name {
        // `_check_head`: an Arrow IPC file's magic, or a stream's start
        "DASARROW" => !(head.starts_with(b"ARROW1") || head.starts_with(&[0xff; 4])),
        // `_is_g1_file`: a name of three parts, its lines opening `Param;`
        "febus_g1_csv" => !(parts(path) == 3 && head.starts_with(b"Param;")),
        "NETCDF3" => !(head.starts_with(b"CDF\x01") || head.starts_with(b"CDF\x02")),
        "NokiaOFDR" => !head.starts_with(b"OFDR1MAGIC"),
        // `_header_is_dascore`: a header naming a class of dascore's module
        "PICKLE" => !contains(&head[..head.len().min(256)], b"dascore."),
        // `read_header`: header text holds no NUL
        "rsf" => header(head).contains(&0),
        "sentek" => !sentek(head, path),
        "Sintela_Binary" => !sintela(head),
        // the first record's magic
        "Sintela_Protobuf" => !head.starts_with(b"PBUF"),
        "SR4731" => !head.starts_with(b"Map\0"),
        // no detector: `get_version` raises, so it never claims
        "WAV" => true,
        // `get_root`: an XML root element
        "WITSML" => !xml(head),
        _ => false,
    }
}

/// How many parts `_` splits a name's stem into (`Path.stem`).
fn parts(path: &Path) -> usize {
    let stem = path.file_stem().map(|s| s.to_string_lossy());
    stem.map_or(1, |s| s.split('_').count())
}

fn contains(bytes: &[u8], part: &[u8]) -> bool {
    bytes.windows(part.len()).any(|w| w == part)
}

/// An RSF header's text: what comes before the separator a binary follows.
fn header(head: &[u8]) -> &[u8] {
    let end = head.windows(3).position(|w| w == b"\x0c\x0c\x04");
    &head[..end.unwrap_or(head.len())]
}

/// `_get_version`: a name ending `.das`, then float32 counts of channels
/// and samples above one and a strain-rate flag `int` makes 0 or 1. Whether
/// the counts are near whole is the detector's to judge.
fn sentek(head: &[u8], path: &Path) -> bool {
    let named = path.as_os_str().as_encoded_bytes().ends_with(b".das");
    let float = |i: usize| {
        let bytes = head.get(4 * i..4 * i + 4)?;
        Some(f32::from_ne_bytes(bytes.try_into().ok()?))
    };
    let (Some(channels), Some(samples), Some(flag)) = (float(0), float(1), float(3)) else {
        return false;
    };
    named && channels > 1.0 && samples > 1.0 && flag > -1.0 && flag < 2.0
}

/// `SintelaBinaryV3.get_version`: the sync word and version 3 opening the
/// base header. Its stated size is the detector's to judge.
fn sintela(head: &[u8]) -> bool {
    let word = |i: usize| head.get(4 * i..4 * i + 4);
    word(0) == Some(&0x1122_3344u32.to_le_bytes()) && word(2) == Some(&3u32.to_le_bytes())
}

/// Whether an XML parser may find an element opening the file: a UTF-16
/// mark, or after a UTF-8 one and whitespace, `<` and a name, a comment, a
/// doctype or a declaration.
fn xml(head: &[u8]) -> bool {
    let wide = [&[0xfe, 0xff][..], &[0xff, 0xfe], &[0x3c, 0], &[0, 0x3c]];
    if wide.iter().any(|mark| head.starts_with(mark)) {
        return true;
    }
    let text = head.strip_prefix(b"\xef\xbb\xbf").unwrap_or(head);
    let at = text.iter().position(|b| !b" \t\r\n".contains(b));
    match at.and_then(|at| text.get(at..at + 2)) {
        Some([b'<', next]) => {
            next.is_ascii_alphabetic() || b"_:?!".contains(next) || (0xc2..=0xf4).contains(next)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn out(name: &str, head: &[u8], file: &str) -> bool {
        rules_out(name, head, Path::new(file))
    }

    #[test]
    fn magic_bytes_keep_their_readers() {
        assert!(!out("DASARROW", b"ARROW1\0\0", "x"));
        assert!(!out("NETCDF3", b"CDF\x02rest", "x"));
        assert!(!out("SR4731", b"Map\0", "x"));
        assert!(!out("Sintela_Protobuf", b"PBUF", "x"));
        assert!(!out("NokiaOFDR", b"OFDR1MAGIC\x01", "x"));
        let mut base = 0x1122_3344u32.to_le_bytes().to_vec();
        base.extend([0; 4]);
        base.extend(3u32.to_le_bytes());
        assert!(!out("Sintela_Binary", &base, "x"));
        assert!(out("Sintela_Binary", &base[..8], "x"));
        for name in [
            "DASARROW",
            "NETCDF3",
            "SR4731",
            "Sintela_Protobuf",
            "NokiaOFDR",
        ] {
            assert!(out(name, b"000001D XX STA", "x"), "{name}");
        }
    }

    #[test]
    fn named_formats_go_by_the_name() {
        let floats: Vec<u8> = [2.0f32, 2.0, 1.0, 0.0]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        assert!(!out(
            "sentek",
            &floats,
            "DASDMSShot00_20230328155652124.das"
        ));
        assert!(out("sentek", &floats, "DASDMSShot00_20230328155652124.DAS"));
        assert!(out("sentek", &floats[..12], "x.das"));
        let flagged: Vec<u8> = [2.0f32, 2.0, 1.0, 2.0]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        assert!(out("sentek", &flagged, "x.das"));
        assert!(!out(
            "febus_g1_csv",
            b"Param;a\n",
            "febg1_C1_2023-05-10T12.25.03+0000.bsl"
        ));
        assert!(out(
            "febus_g1_csv",
            b"Param;a\n",
            "XX.STA.00.HHZ.D.2020.001"
        ));
        assert!(out("febus_g1_csv", b"\0\0", "a_b_c.bsl"));
    }

    #[test]
    fn text_formats_need_their_text() {
        assert!(!out("rsf", b"in=x n1=2", "x"));
        assert!(out("rsf", b"in=x\0", "x"));
        assert!(!out("rsf", b"n1=2\x0c\x0c\x04\0\0", "x"));
        assert!(!out("WITSML", b"\xef\xbb\xbf \n<?xml version='1.0'?>", "x"));
        assert!(!out("WITSML", b"<logs>", "x"));
        assert!(!out("WITSML", b"\xff\xfe<\0", "x"));
        // a big-endian SAC file's step of 0.02 opens with `<`, then no name
        assert!(out("WITSML", &0.02f32.to_be_bytes(), "x"));
        assert!(out("WITSML", b"", "x"));
        assert!(!out(
            "PICKLE",
            b"\x80\x04\x95\x10\0\x8c\x12dascore.core.patch",
            "x"
        ));
        assert!(out("PICKLE", b"\x80\x04\x95\x10\0\x8c\x05numpy", "x"));
        assert!(out("WAV", b"RIFF", "x.wav"));
    }
}
