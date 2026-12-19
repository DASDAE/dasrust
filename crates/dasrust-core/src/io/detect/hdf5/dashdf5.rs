//! DAS-HDF5 (`dascore.io.dashdf5.utils._get_cf_version_str`).

use super::{ask, claim_text, root, root_members};
use crate::io::detect::{Answer, D};
use crate::io::h5::{File, Value};

pub const GROUPS: [&str; 7] = ["channel", "das", "t", "trace", "x", "y", "z"];

pub fn detect(file: &File) -> D<Answer> {
    let r = root(file)?;
    let items: Vec<String> = match r.attrs.get("Conventions") {
        None => return Ok(Answer::No),
        // the characters of text, the ints of bytes, a number: none an
        // item starting with "CF-", or one raising
        Some(Value::Text(_) | Value::Bytes(_) | Value::Number(..)) => return Ok(Answer::No),
        // rows of text are arrays, which raise on str.startswith
        Some(Value::Strings { shape, .. }) if shape.len() > 1 => return Ok(Answer::No),
        Some(Value::Strings {
            vlen: true, items, ..
        }) => items
            .iter()
            .map(|x| String::from_utf8_lossy(x).into_owned())
            .collect(),
        // bytes elements raise on str.startswith; numbers have none
        Some(Value::Strings { vlen: false, .. } | Value::Numbers(_)) => {
            return Ok(Answer::No);
        }
        Some(Value::Unsupported) => return ask("conventions of a type not read natively"),
    };
    let cf = items.iter().any(|x| x.starts_with("CF-"));
    let das: Vec<&String> = items.iter().filter(|x| x.starts_with("DAS-HDF5")).collect();
    let names = root_members(file)?;
    let groups = GROUPS.iter().all(|g| names.iter().any(|n| n == g));
    if !cf || das.is_empty() || !groups {
        return Ok(Answer::No);
    }
    claim_text(das[0].replace("DAS-HDF5-", ""))
}
