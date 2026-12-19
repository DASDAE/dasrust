//! netCDF-4: NETCDF_CF 1.8 (`_takes_cf`), and XDAS and NETCDF_CF 0, which
//! claim only a file netCDF wrote. Their variables are Python's to parse.

use super::{ask, root};
use crate::io::detect::{Answer, D};
use crate::io::h5::{File, Value};

/// XDAS and NETCDF_CF 0: a file netCDF wrote is asked, any other is not one.
pub fn marked(file: &File) -> D<Answer> {
    if root(file)?.attrs.contains_key("_NCProperties") {
        ask("a netCDF file")
    } else {
        Ok(Answer::No)
    }
}

/// NETCDF_CF 1.8: a file netCDF wrote, or stating CF conventions, is asked.
pub fn cf(file: &File) -> D<Answer> {
    let r = root(file)?;
    if r.attrs.contains_key("_NCProperties") {
        return ask("a netCDF file");
    }
    let text = match r.attrs.get("Conventions") {
        None => return Ok(Answer::No),
        Some(Value::Text(s)) => s.clone(),
        // decoded dropping what is not UTF-8
        Some(Value::Bytes(b)) => b.utf8_chunks().map(|c| c.valid()).collect(),
        // `"CF" in number` raises
        Some(Value::Number(..)) => return Ok(Answer::No),
        Some(_) => return ask("conventions of a type not read natively"),
    };
    if text.contains("CF") {
        ask("conventions stating CF")
    } else {
        Ok(Answer::No)
    }
}
