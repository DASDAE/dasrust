//! Aragón HDAS netCDF-4 exports (`AragonNetCDFV1.get_version`): marked
//! `das_type = "aragon"` with a `strain` variable, then judged as NETCDF_CF
//! version 0 judges a file.

use super::{get, netcdf, root};
use crate::io::detect::{Answer, D, ask};
use crate::io::h5::{File, Value};

pub fn detect(file: &File) -> D<Answer> {
    // `unbyte(attrs.get("das_type")) == "aragon"`, where a decoding failure
    // is no
    let marked = match root(file)?.attrs.get("das_type") {
        None => false,
        Some(Value::Text(s)) => s == "aragon",
        Some(Value::Bytes(b)) => b == b"aragon",
        Some(Value::Number(_)) => false,
        Some(_) => return ask("a das_type of a type not read natively"),
    };
    if !marked || get(file, "strain")?.is_none() {
        return Ok(Answer::No);
    }
    netcdf::marked(file)
}
