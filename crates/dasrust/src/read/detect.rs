//! A file's format, found as dascore's `get_format` finds it: each reader
//! dascore registers, in its detection order for the file's extension,
//! asked in turn. The engine runs the detectors of the built-in readers it
//! judges. The others are passed over for an HDF5 file, which none of them
//! claims, and for another file where a check of its first bytes or its
//! name rules them out (`ruled`); a file one of them may claim is
//! undecided. Moves to the core's `io::native` once the core's features
//! land.

use std::path::Path;

use dasrust_core::io::detect::Answer;
use dasrust_core::io::file::File;
use dasrust_core::io::readers::{Role, builtin};

use super::ruled::{HEAD_BYTES, rules_out};
use crate::error::{Error, Result};

/// The snap a reader reads with unless told otherwise: the default of its
/// `get_metadata`'s `snap` (`_default_snap`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Snapped {
    /// `True`: every dimension.
    All,
    /// The dimensions named; none is no snapping.
    Names(&'static [&'static str]),
    /// `None`: the reader's own choice, which ids read as `True`.
    Unstated,
}

/// A reader dascore registers: its format name and version, the
/// extensions it prefers, and its default snap.
#[derive(Debug)]
pub struct Reader {
    pub name: &'static str,
    pub version: &'static str,
    pub extensions: &'static [&'static str],
    pub snap: Snapped,
}

const fn reader(
    name: &'static str,
    version: &'static str,
    extensions: &'static [&'static str],
    snap: Snapped,
) -> Reader {
    Reader {
        name,
        version,
        extensions,
        snap,
    }
}

/// Every reader dascore registers at the pin, in its detection order for a
/// file of an extension none prefers: each format's newest version by
/// name, then the older ones, catch-alls last. Checked against dascore's
/// registry by the tests.
pub const READERS: &[Reader] = {
    use Snapped::{All, Names, Unstated};
    &[
        reader("AI4EPS", "1", &["hdf5", "h5"], Names(&[])),
        reader("APSensing", "10", &["hdf5", "h5"], Names(&[])),
        reader("ARAGON_NETCDF", "1", &["h5", "nc"], Names(&["time"])),
        reader("ASDF", "1.0", &["h5", "asdf"], Names(&[])),
        reader("DASARROW", "1", &["arrow", "arrows"], Names(&[])),
        reader("DASDAE", "2", &["h5", "hdf5"], Unstated),
        reader("DASHDF5", "1.0", &["hdf5", "h5"], Names(&["time"])),
        reader("DASVader", "1", &["jld2"], Names(&[])),
        reader("febus", "2", &["hdf5", "h5"], Names(&[])),
        reader(
            "febus_bsl_h5",
            "1",
            &["h5", "hdf5"],
            Names(&["time", "distance"]),
        ),
        reader("febus_g1_csv", "1", &["bsl", "mtx"], Names(&[])),
        reader(
            "febus_mtx_h5",
            "1",
            &["h5", "hdf5"],
            Names(&["time", "distance"]),
        ),
        reader(
            "FEBUS_T1",
            "1",
            &["hdf5", "h5"],
            Names(&["time", "distance"]),
        ),
        reader("GDR_DAS", "1", &["hdf5", "h5"], Names(&["time"])),
        reader("H5Simple", "1", &["hdf5", "h5"], All),
        reader("MSEED", "3", &["mseed", "msd", "miniseed"], Names(&[])),
        reader("NETCDF3", "1", &["nc"], Names(&[])),
        reader("NETCDF_CF", "1.8", &["nc", "nc4", "netcdf"], Names(&[])),
        reader("NeubrexDAS", "1", &["hdf5", "h5"], Names(&[])),
        reader("NeubrexRFS", "1", &["hdf5", "h5"], Names(&["distance"])),
        reader("NokiaOFDR", "1", &[], Names(&[])),
        reader("NokiaOFDRH5", "1", &["h5"], Names(&[])),
        reader("ODH4", "1", &["hdf5", "h5"], Names(&[])),
        reader("OptoDAS", "9", &["hdf5", "h5"], Names(&[])),
        reader("PICKLE", "", &["pkl", "pickle"], Names(&[])),
        reader("PRODML", "2.1", &["hdf5", "h5"], Names(&["time"])),
        reader("PRODML_FLAT", "1", &["hdf5", "h5"], Names(&[])),
        reader("PUNIU", "1", &["hdf5", "h5"], Names(&[])),
        reader("rsf", "1", &["rsf"], Names(&[])),
        reader("SAC", "7", &["sac"], Names(&[])),
        reader("segy", "2.1", &["segy", "sgy"], Names(&[])),
        reader("sentek", "5", &["das"], Names(&["time"])),
        reader("Silixa_H5", "3", &["hdf5", "h5"], Names(&[])),
        reader("Sintela_Binary", "3", &["raw"], Names(&[])),
        reader("Sintela_Protobuf", "1", &["pb"], Names(&["time"])),
        reader("SR4731", "200", &["sor"], Names(&[])),
        reader("TDMS", "4713", &["tdms"], Names(&[])),
        reader("TERRA15", "6", &["hdf5", "h5"], Names(&["time"])),
        reader("Uptech_H5", "1", &["hdf5", "h5"], Names(&["time"])),
        reader("WAV", "", &[], All),
        reader("WITSML", "1.4.1.1", &["xml"], Names(&["distance"])),
        reader("XDAS", "1", &["nc", "nc4", "netcdf"], Names(&[])),
        reader("DASDAE", "1", &["h5", "hdf5"], Unstated),
        reader("febus", "1", &["hdf5", "h5"], Names(&[])),
        reader("MSEED", "2", &["mseed", "msd", "miniseed"], Names(&[])),
        reader("OptoDAS", "8", &["hdf5", "h5"], Names(&[])),
        reader("OptoDAS", "7", &["hdf5", "h5"], Names(&[])),
        reader("OptoDAS", "11", &["hdf5", "h5"], Names(&[])),
        reader("OptoDAS", "10", &["hdf5", "h5"], Names(&[])),
        reader("PRODML", "2.0", &["hdf5", "h5"], Names(&["time"])),
        reader("SAC", "6", &["sac"], Names(&[])),
        reader("segy", "2.0", &["segy", "sgy"], Names(&[])),
        reader("segy", "1.0", &["segy", "sgy"], Names(&[])),
        reader("segy", "0.100", &["segy", "sgy"], Names(&[])),
        reader("segy", "0.0", &["segy", "sgy"], Names(&[])),
        reader("Silixa_H5", "2", &["hdf5", "h5"], Names(&[])),
        reader("Silixa_H5", "1", &["hdf5", "h5"], Names(&[])),
        reader("TERRA15", "5", &["hdf5", "h5"], Names(&["time"])),
        reader("TERRA15", "4", &["hdf5", "h5"], Names(&["time"])),
        reader("WITSML", "1.4.0.0", &["xml"], Names(&["distance"])),
        reader("NETCDF_CF", "0", &[], Names(&[])),
    ]
};

/// The readers in detection order for a file of an extension (`suffix[1:]`,
/// case kept): those preferring it first, each part in the table's order.
pub fn order(extension: Option<&str>) -> impl Iterator<Item = &'static Reader> {
    let prefers = move |r: &&Reader| extension.is_some_and(|e| r.extensions.contains(&e));
    let preferred = READERS.iter().filter(prefers);
    preferred.chain(READERS.iter().filter(move |r| !prefers(r)))
}

/// The reader of a format and version.
pub fn reader_of(name: &str, version: &str) -> Option<&'static Reader> {
    READERS
        .iter()
        .find(|r| r.name == name && r.version == version)
}

/// A path's extension as dascore reads it: the text after the last dot of
/// its name, None where that is empty.
pub fn extension(path: &Path) -> Option<&str> {
    path.extension()
        .and_then(|e| e.to_str())
        .filter(|e| !e.is_empty())
}

/// The format and version of an open file at `path`: the first claim of
/// the detectors of its extension's order; None where none claims it.
/// Undecided where a detector cannot tell without dascore, or a reader with
/// no detector here may claim the file before another does.
pub fn detect(file: &File, path: &Path) -> Result<Option<(&'static str, String)>> {
    let undecided = |why: String| Error::Undecided {
        path: path.to_path_buf(),
        why,
    };
    let mut head = None;
    for reader in order(extension(path)) {
        match builtin(reader.name, reader.version) {
            Some(Role::Detect(detector)) => match detector.answer(file, reader.version) {
                Answer::Claim(version) => return Ok(Some((reader.name, version))),
                Answer::No => {}
                Answer::Ask(why) => return Err(undecided(why)),
            },
            // a reader of other files, which never claims an HDF5 one
            _ if file.is_hdf5() => {}
            _ => {
                let head = match &head {
                    Some(head) => head,
                    None => head.insert(head_of(file)?),
                };
                if !rules_out(reader.name, head, path) {
                    let (name, version) = (reader.name, reader.version);
                    let why = format!("{name} {version}, which has no detector here, may claim it");
                    return Err(undecided(why));
                }
            }
        }
    }
    Ok(None)
}

/// The first bytes of a file, as many as the checks read.
fn head_of(file: &File) -> Result<Vec<u8>> {
    let mut head = vec![0; file.stat.size.min(HEAD_BYTES) as usize];
    file.read_at(&mut head, 0)?;
    Ok(head)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(extension: Option<&str>) -> Vec<(&str, &str)> {
        order(extension).map(|r| (r.name, r.version)).collect()
    }

    #[test]
    fn readers_preferring_an_extension_come_first() {
        let sac = names(Some("sac"));
        assert_eq!(sac[..2], [("SAC", "7"), ("SAC", "6")]);
        assert_eq!(sac[2], ("AI4EPS", "1"));
        assert_eq!(sac.len(), READERS.len());
    }

    #[test]
    fn an_extension_is_matched_as_spelled() {
        assert_eq!(names(Some("SAC")), names(None));
        assert_eq!(names(Some("xyz")), names(None));
    }

    #[test]
    fn every_reader_is_a_built_in() {
        for reader in READERS {
            assert!(builtin(reader.name, reader.version).is_some(), "{reader:?}");
        }
    }

    #[test]
    fn extensions_are_the_last_part_of_a_name() {
        fn ext(name: &str) -> Option<&str> {
            extension(Path::new(name))
        }
        assert_eq!(ext("XX.STA.00.HHZ.D.2020.001"), Some("001"));
        assert_eq!(ext("trace.SAC"), Some("SAC"));
        assert_eq!(ext("trace."), None);
        assert_eq!(ext(".hidden"), None);
        assert_eq!(ext("trace"), None);
    }
}
