//! H5Simple (`dascore.io.h5simple.utils._is_h5simple`, and not an XDAS file).

use super::py::{text_is, unpack};
use super::{ask, claim, root, root_members};
use crate::io::detect::{Answer, D};
use crate::io::h5::{File, Value};

pub const DATA: [&str; 2] = ["data", "raw"];
pub const TIME: [&str; 3] = ["time", "timestamp", "timestamps"];
pub const FORMAT_ATTRS: [&str; 3] = ["__format__", "file_format", "format"];

pub fn detect(file: &File, version: &str) -> D<Answer> {
    let names = root_members(file)?;
    let has = |set: &[&str]| set.iter().any(|x| names.iter().any(|n| n == x));
    if !has(&DATA) || !has(&TIME) {
        return Ok(Answer::No);
    }
    let r = root(file)?;
    for name in FORMAT_ATTRS {
        let Some(v) = r.attrs.get(name) else {
            continue;
        };
        let v = unpack(v);
        let same = match &v {
            Value::Text(_) | Value::Bytes(_) | Value::Number(..) => text_is(&v, "h5simple")?,
            // compared elementwise, then judged: ambiguous, or false
            Value::Numbers(_) | Value::Strings { .. } => return Ok(Answer::No),
            Value::Unsupported => return ask("a format of a type not read natively"),
        };
        if !same {
            return Ok(Answer::No);
        }
    }
    // an XDAS file is not one, which takes parsing its variables
    if r.attrs.contains_key("_NCProperties") {
        return ask("a netCDF file, which may be XDAS");
    }
    claim(version)
}
