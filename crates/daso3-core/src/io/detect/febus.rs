//! Febus: A1 (`dascore.io.febus.a1utils._get_febus_version_str`), the G1
//! BSL and MTX files (`g1utils._get_g1_h5_version`) and T1
//! (`t1utils._is_t1_file`).

use std::collections::BTreeSet;

use super::py::{str_unbyte, unbyte, unpack};
use super::{Answer, D, ask, claim, get, has_all, members, obj, root, root_members};
use crate::io::h5::{File, Value};

const SOURCE_ATTRS: [&str; 4] = ["AmpliPower", "Hostname", "WholeExtent", "SamplingRate"];
pub const BSL_DATASETS: [&str; 5] = [
    "bsl_data",
    "distances",
    "end_times",
    "start_times",
    "temperatures",
];
pub const BSL_ATTRS: [&str; 5] = ["channel", "fiberFrom", "fiberTo", "formatVersion", "mode"];
pub const MTX_DATASETS: [&str; 5] = [
    "distances",
    "end_times",
    "mtx",
    "start_times",
    "temperatures",
];
pub const MTX_ATTRS: [&str; 3] = ["formatVersion", "freq_offset_abs", "freq_step"];
pub const T1_GROUP: &str = "Data";
const T1_DATASETS: [&str; 4] = ["Distance", "DistanceSignal", "Temperature", "Time"];

/// A1: every member of every instrument a source with the expected
/// attributes; the last stated `Version` (major part) sets the version.
pub fn a1(file: &File) -> D<Answer> {
    let insts = root_members(file)?;
    if insts.is_empty() {
        return Ok(Answer::No);
    }
    let mut is_febus = true;
    let mut version = String::from("1");
    let mut ambiguous = false;
    for inst in &insts {
        let Some(o) = get(file, inst)? else {
            return ask("a member not found");
        };
        // `keys()` of a dataset raises
        let Some(sources) = members(&o)? else {
            return Ok(Answer::No);
        };
        is_febus &= sources.iter().all(|x| x.starts_with("Source"));
        // the last source stating a version in a set's order sets it
        let mut stated = BTreeSet::new();
        for source in &sources {
            let Some(s) = obj(file, &format!("/{inst}/{source}"))? else {
                return ask("a member not found");
            };
            if let Some(v) = s.attrs.get("Version") {
                match unbyte(v)? {
                    Some(text) => {
                        stated.insert(text.split('.').next().unwrap_or("").to_string());
                    }
                    // a number has no split
                    None => return Ok(Answer::No),
                }
            }
            is_febus &= has_all(&s, &SOURCE_ATTRS);
        }
        if let Some(first) = stated.first() {
            ambiguous = stated.len() > 1;
            version = first.clone();
        }
    }
    if !is_febus {
        return Ok(Answer::No);
    }
    // which version comes last turns on the order a set iterates in
    if ambiguous {
        return ask("sources stating different versions");
    }
    if version.is_empty() {
        return Ok(Answer::No);
    }
    Ok(Answer::Claim(version))
}

/// G1 HDF5: the datasets and attributes, then `str(formatVersion)`.
fn g1(file: &File, datasets: &[&str], attrs: &[&str], version: &str) -> D<Answer> {
    let names = root_members(file)?;
    let r = root(file)?;
    if !datasets.iter().all(|x| names.iter().any(|n| n == x)) || !has_all(&r, attrs) {
        return Ok(Answer::No);
    }
    // every attribute is read (`dict(resource.attrs)`)
    if r.attrs.values().any(|v| matches!(v, Value::Unsupported)) {
        return ask("an attribute not read natively");
    }
    let stated = str_unbyte(&unpack(&r.attrs["formatVersion"]))?;
    if stated == version {
        claim(version)
    } else {
        Ok(Answer::No)
    }
}

pub fn bsl(file: &File, version: &str) -> D<Answer> {
    g1(file, &BSL_DATASETS, &BSL_ATTRS, version)
}

pub fn mtx(file: &File, version: &str) -> D<Answer> {
    g1(file, &MTX_DATASETS, &MTX_ATTRS, version)
}

/// T1: the data group holds the datasets.
pub fn t1(file: &File, version: &str) -> D<Answer> {
    let Some(data) = get(file, T1_GROUP)? else {
        return Ok(Answer::No);
    };
    let Some(names) = members(&data)? else {
        return Ok(Answer::No);
    };
    if T1_DATASETS.iter().all(|x| names.contains(x)) {
        claim(version)
    } else {
        Ok(Answer::No)
    }
}
