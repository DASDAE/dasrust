//! GDR (`dascore.io.gdr.utils_das._get_version`): the metadata and raw
//! data standards the file states, looked up as a pair of text.

use super::{Answer, D, ask, get, matches_structure};
use crate::io::h5::{File, Value};

pub const STRUCTURE: [&str; 5] = [
    "DasMetadata/Interrogator/Acquisition",
    "DasRawData/DasTimeArray",
    "DasRawData/RawData",
    "DasMetadata.MetadataStandard",
    "DasMetadata.RawDataStandard",
];
/// (metadata standard, raw data standard) -> version (`_COMPOSITE_VERSIONS`).
pub const VERSIONS: [(&str, &str, &str); 1] = [("DAS-RCN v1.10", "PRODML v2.2", "1")];

pub fn detect(file: &File) -> D<Answer> {
    if !matches_structure(file, &STRUCTURE)? {
        return Ok(Answer::No);
    }
    let Some(meta) = get(file, "DasMetadata")? else {
        return Ok(Answer::No);
    };
    let (data, format) = (
        meta.attrs.get("RawDataStandard"),
        meta.attrs.get("MetadataStandard"),
    );
    // the pair keys a dict of text: only text finds it
    let (Some(Value::Text(data)), Some(Value::Text(format))) = (data, format) else {
        return match (data, format) {
            (Some(Value::Unsupported), _) | (_, Some(Value::Unsupported)) => {
                ask("a standard of a type not read natively")
            }
            _ => Ok(Answer::No),
        };
    };
    Ok(VERSIONS
        .iter()
        .find(|(m, d, _)| m == format && d == data)
        .map_or(Answer::No, |(_, _, v)| Answer::Claim((*v).into())))
}
