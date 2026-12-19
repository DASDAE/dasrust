//! PUNIU (`dascore.io.puniu.utils._is_puniu`): a 2-D dataset with the
//! schema's attributes, version 1 and a differential format.

use super::py::{parse_float, unpack};
use super::{claim, get, has_all, rank};
use crate::io::detect::{Answer, D, ask};
use crate::io::h5::{File, Value};
use crate::values::Num;

pub const DATASET: &str = "default";
pub const ATTRS: [&str; 13] = [
    "channel_count",
    "column_major_order",
    "end_channel",
    "epoch",
    "format",
    "ns",
    "row_major_order",
    "sampling_rate",
    "spatial_resolution",
    "spatial_sampling_rate",
    "start_channel",
    "step",
    "version",
];

pub fn detect(file: &File, version: &str) -> D<Answer> {
    let Some(o) = get(file, DATASET)? else {
        return Ok(Answer::No);
    };
    if rank(Some(&o)) != 2 || o.is_group() || !has_all(&o, &ATTRS) {
        return Ok(Answer::No);
    }
    // `float(_scalar(version)) == 1`, where a failure is no
    let stated = match unpack(&o.attrs["version"]) {
        Value::Number(x) => match x {
            Num::Bool(v) => v as u8 as f64,
            other => other.as_f64(),
        },
        Value::Text(s) => parse_float(&s)?,
        Value::Bytes(b) => match String::from_utf8(b) {
            Ok(s) => parse_float(&s)?,
            Err(_) => return Ok(Answer::No),
        },
        Value::Numbers(_) | Value::Strings { .. } => return Ok(Answer::No),
        Value::Unsupported => return ask("a version of a type not read natively"),
    };
    if stated != 1.0 {
        return Ok(Answer::No);
    }
    let format = match &o.attrs["format"] {
        Value::Text(s) => s == "differential",
        Value::Bytes(b) => match std::str::from_utf8(b) {
            Ok(s) => s == "differential",
            Err(_) => return Ok(Answer::No),
        },
        Value::Unsupported => return ask("a format of a type not read natively"),
        _ => false,
    };
    if format {
        claim(version)
    } else {
        Ok(Answer::No)
    }
}
