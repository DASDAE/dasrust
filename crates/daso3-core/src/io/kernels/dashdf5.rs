//! The native DASHDF5 kernel: version 1.0, its `das` dataset and the
//! coordinate datasets beside it, as dascore's reader describes them
//! (`dascore.io.dashdf5.utils`): channels and epoch-second times through
//! `stored_coord`, the trace numbers and positions as stored, in the dims
//! the data's shape is stored in.

use std::sync::Arc;

use super::found::{Constant, Ctx, Field, Fields, Found, Make, Named, Patch, Payload};
use super::{Kernel, dtype_of, fits, layout_of, manager, read_numbers};
use crate::coords::Coord;
use crate::coords::build;
use crate::coords::numeric::CoordDType;
use crate::coords::stored::{self, Ask, Decode};
use crate::io::h5::{Decline, File, Obj, Result, Value, declined};

const DATA: &str = "/das";
/// `_ROOT_ATTR_MAPPING`, `_DAS_ATTR_MAPPING` and `_CRS_MAPPING`.
const ROOT_MAP: &[(&str, &str)] = &[("project", "project")];
const DAS_MAP: &[(&str, &str)] = &[("long_name", "data_type")];
const CRS_MAP: &[(&str, &str)] = &[("epsg_code", "epsg_code")];
/// `_CF_DIMS`, the order the data is stored in unless only the other fits.
const DIMS: [&str; 2] = ["channel", "time"];

fn obj(file: &File, path: &str) -> Result<Arc<Obj>> {
    file.obj(path)?
        .ok_or_else(|| Decline::new(format!("no {path}")))
}

/// The labels of a 1-D dataset of numbers.
fn labels(node: &Obj) -> Result<crate::values::Column> {
    if node.info().map(|i| i.shape.len()) != Some(1) {
        return declined("labels that are not one-dimensional");
    }
    read_numbers(node)
}

/// `stored_coord` of a dataset.
fn stored(node: &Obj, name: &str, decode: Decode, ctx: &mut Ctx<'_>) -> Result<Coord> {
    let ask = Ask {
        snap: ctx.snap.names(name),
        decode,
        stated: None,
        count: None,
        units: None,
        max_shift: ctx.max_shift,
        max_shift_text: ctx.max_shift_text.clone(),
        limit: ctx.limit,
    };
    let out = stored::stored_coord(&labels(node)?, &ask)
        .ok_or_else(|| Decline::new(format!("{name} labels not read natively")))?;
    if let Some(kept) = out.kept {
        ctx.kept.push((name.into(), kept));
    }
    Ok(out.coord)
}

/// `get_coord(data=node[:], units=node.attrs["units"], snap=False)`.
fn exact(file: &File, name: &str, units: bool, ctx: &mut Ctx<'_>) -> Result<Coord> {
    let node = obj(file, &format!("/{name}"))?;
    let units = match units {
        true => match node.attrs.get("units") {
            Some(Value::Text(t)) => (ctx.units)(t)?,
            _ => return declined("units that are not text"),
        },
        false => None,
    };
    Ok(build::labelled(&labels(&node)?, units, ctx.limit)?)
}

/// An attr the reader passes on as h5py gives it, or None where absent;
/// declined for bytes, which the reader does not decode.
fn raw(node: Option<&Obj>, name: &str) -> Result<Field> {
    match node.and_then(|n| n.attrs.get(name)) {
        None => Ok(Field::None),
        Some(Value::Bytes(_)) => declined("an attr of bytes kept as bytes"),
        Some(v) => Ok(Field::Attr(v.clone(), false)),
    }
}

/// The attrs (`_get_cf_attrs`).
fn attrs(file: &File, data: &Obj) -> Result<Fields> {
    let mut out = Fields::default();
    let root = file.root()?;
    for (to, from) in ROOT_MAP {
        out.set(to, raw(Some(&root), from)?);
    }
    for (from, to) in DAS_MAP {
        if let Some(v) = data.attrs.get(*from) {
            out.set(to, Field::Attr(v.clone(), false));
        }
    }
    let crs = file.obj("/crs")?;
    for (to, from) in CRS_MAP {
        out.set(to, raw(crs.as_deref(), from)?);
    }
    Ok(out)
}

fn found(file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
    let channel = obj(file, "/channel")?;
    let time = obj(file, "/t")?;
    let coords = vec![
        (
            "channel",
            None,
            stored(&channel, "channel", Decode::Same, ctx)?,
        ),
        ("trace", Some("time"), exact(file, "trace", false, ctx)?),
        ("time", None, stored(&time, "time", Decode::Seconds, ctx)?),
        ("x", Some("channel"), exact(file, "x", true, ctx)?),
        ("y", Some("channel"), exact(file, "y", true, ctx)?),
        ("z", Some("channel"), exact(file, "z", true, ctx)?),
    ];
    let data = obj(file, DATA)?;
    // `_get_cf_dims`: the stored order, read off the data's shape
    let length = |o: &Obj| o.info().map_or(0, |i| i.shape[0]);
    let stated = [length(&channel), length(&time)];
    let dims: Vec<&str> = if data.info().is_some_and(|i| i.shape[..] == stated) {
        DIMS.to_vec()
    } else {
        DIMS.iter().rev().copied().collect()
    };
    let coords = manager(coords, &dims, ctx.limit)?;
    fits(&coords, &data)?;
    Ok(Found {
        shared: attrs(file, &data)?,
        then: vec![],
        patches: vec![Patch {
            coords,
            dtype: dtype_of(&data)?.name(),
            attrs: Payload {
                class: ("dascore.core.attrs", "PatchAttrs"),
                make: Make::FromDict,
                fields: Fields::default(),
                known: false,
            },
            source: Named::Dataset(data.path.clone(), layout_of(&data)),
        }],
    })
}

/// The DASHDF5 kernel.
pub struct Dashdf5;

pub static DASHDF5: Dashdf5 = Dashdf5;

impl Kernel for Dashdf5 {
    fn name(&self) -> &'static str {
        "dashdf5"
    }

    fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
        &[("DASHDF5", "1.0")]
    }

    fn found(&self, file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
        found(file, ctx)
    }

    fn read(
        &self,
        file: &File,
        key: &str,
        windows: &[(u64, u64)],
        dtype: &CoordDType,
        out: &mut [u8],
    ) -> Result<()> {
        super::keyed_window(file, key, DATA, windows, dtype, out)
    }
}

/// The dascore constants this kernel holds copies of.
pub const CONSTANTS: &[(&str, Constant)] = &[
    (
        "dascore.io.dashdf5.utils._ROOT_ATTR_MAPPING",
        Constant::Map(ROOT_MAP),
    ),
    (
        "dascore.io.dashdf5.utils._DAS_ATTR_MAPPING",
        Constant::Map(DAS_MAP),
    ),
    (
        "dascore.io.dashdf5.utils._CRS_MAPPING",
        Constant::Map(CRS_MAP),
    ),
    ("dascore.io.dashdf5.utils._CF_DIMS", Constant::Names(&DIMS)),
];
