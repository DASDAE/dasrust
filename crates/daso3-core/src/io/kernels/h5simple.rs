//! The native H5Simple kernel: a root data array and time array, the other
//! root arrays as coordinates, and every root attr but the format's own,
//! as dascore's reader describes them (`dascore.io.h5simple.utils`): the
//! dims stated, else guessed from the arrays' lengths with one left over
//! named "channel"; another array as long as one dimension riding it;
//! epoch-second times; the attrs and arrays in name order, the attrs held
//! as `drop_unheld_attrs` holds them, with units moved to the data units
//! where they parse.

use std::sync::Arc;

use super::found::{Constant, Ctx, Field, Fields, Found, Make, Named, Patch, Payload};
use super::header::unpack;
use super::{Kernel, child, dtype_of, layout_of, manager, members, read_numbers};
use crate::coords::Coord;
use crate::coords::numeric::CoordDType;
use crate::coords::stored::{self, Ask, Decode};
use crate::io::detect::h5simple::{DATA, FORMAT_ATTRS, TIME};
use crate::io::h5::{self, Decline, File, Obj, Result, Value, declined, read};
use crate::values::Column;

/// `DEFAULT_ATTRS`: PyTables' own root attrs.
const DEFAULT_ATTRS: &[&str] = &["CLASS", "PYTABLES_FORMAT_VERSION", "TITLE", "VERSION"];
/// `STORAGE_PROVENANCE_ATTRS`: what a spool states of a file, not its patch.
const PROVENANCE: &[&str] = &[
    "source_path",
    "source_format",
    "source_version",
    "path",
    "file_format",
    "file_version",
];

/// The arrays the format names as coordinates (`OTHER_COORD_ARRAY_NAMES`).
const COORD_ARRAYS: &[&str] = &["channels", "distance"];

/// Whether the reader skips a root attr.
fn skipped(name: &str) -> bool {
    DEFAULT_ATTRS
        .iter()
        .chain(&FORMAT_ATTRS)
        .chain(PROVENANCE)
        .any(|x| *x == name)
}

/// `unbyte(x)` as text, where it is text.
fn text(v: &Value) -> Option<String> {
    match v {
        Value::Text(_) | Value::Bytes(_) => v.text(),
        _ => None,
    }
}

/// Whether time units may state offsets in a unit (`_relative_time_unit`
/// matches `\s*(\w+) relative to`), which the engine leaves to dascore.
fn relative(v: &Value) -> bool {
    text(&unpack(v)).is_some_and(|t| t.to_lowercase().contains("relative to"))
}

/// The root attrs as the reader's dict holds them, in name order: each
/// `unbyte`d, the dims taken out, units that parse moved to the data
/// units. Declined where Python's handling of them is not followed here.
fn attrs(root: &Obj, ctx: &mut Ctx<'_>) -> Result<(Fields, Option<Value>)> {
    let stated = root.listed_attrs()?;
    let mut names: Vec<&String> = stated.keys().filter(|x| !skipped(x)).collect();
    names.sort();
    let mut out = Fields::default();
    let mut dims = None;
    for name in names {
        let value = &stated[name];
        if name == "dims" {
            dims = Some(value.clone());
        } else {
            out.set(name, Field::Attr(value.clone(), false));
        }
    }
    let value = |out: &Fields, name: &str| match out.get(name) {
        Some(Field::Attr(v, _)) => Some(v.clone()),
        _ => None,
    };
    if let Some(units) = value(&out, "units") {
        // held arrays become their element, which may be text
        if matches!(units, Value::Numbers(_) | Value::Strings { .. }) {
            return declined("units an array");
        }
        // parsed only where no data units are stated, as `and` reads it
        let parsed = out.get("data_units").is_none()
            && text(&units).is_some_and(|t| !t.is_empty() && (ctx.units)(&t).is_ok());
        if parsed {
            let moved = out.remove("units").expect("units are set");
            out.set("data_units", moved);
        }
    }
    if let Some(units) = value(&out, "data_units") {
        // prose dascore keeps as a description, with a warning
        let Some(t) = text(&units) else {
            return declined("data units that are not text");
        };
        (ctx.units)(&t)?;
    }
    if value(&out, "time_units").is_some_and(|v| relative(&v)) {
        return declined("times relative to an unstated origin");
    }
    ctx.held = true;
    Ok((out, dims))
}

/// The stated dims (`dims` text split at commas, or an array of names).
fn stated_dims(dims: &Value) -> Result<Option<Vec<String>>> {
    Ok(match dims {
        v @ (Value::Text(_) | Value::Bytes(_)) => {
            let t = v.text().ok_or_else(|| Decline::new("bytes not UTF-8"))?;
            (!t.is_empty()).then(|| t.split(',').map(str::to_string).collect())
        }
        Value::Strings { items, shape, .. } if shape.len() == 1 => Some(
            items
                .iter()
                .map(|b| String::from_utf8(b.clone()).map_err(|_| Decline::new("bytes not UTF-8")))
                .collect::<Result<_>>()?,
        ),
        _ => return declined("dims dascore does not read"),
    })
}

/// The dims each axis's length names (`_get_dims`' guess): of the 1-D
/// arrays as long as it, one the format names as a coordinate if any, else
/// the first by name; the time's; and one length left over named "channel".
fn guessed(data: &[u64], time: &[u64], others: &[(String, Arc<Obj>)]) -> Result<Vec<String>> {
    let mut distinct = data.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    if distinct.len() != data.len() || time.len() != 1 {
        return declined("a shape dascore cannot guess dims from");
    }
    let mut by_length: Vec<(u64, String)> = vec![];
    fn put(by_length: &mut Vec<(u64, String)>, length: u64, name: &str) {
        match by_length.iter_mut().find(|(n, _)| *n == length) {
            Some(slot) => slot.1 = name.into(),
            None => by_length.push((length, name.into())),
        }
    }
    let named = |n: &String| !COORD_ARRAYS.contains(&n.as_str());
    let mut ordered: Vec<&(String, Arc<Obj>)> = others.iter().collect();
    ordered.sort_by_key(|(n, _)| named(n));
    for (name, node) in ordered {
        if let Some([length]) = node.info().map(|i| &i.shape[..])
            && by_length.iter().all(|(n, _)| n != length)
        {
            by_length.push((*length, name.clone()));
        }
    }
    put(&mut by_length, time[0], "time");
    if by_length.len() != data.len() {
        let missing: Vec<u64> = distinct
            .iter()
            .copied()
            .filter(|n| by_length.iter().all(|(m, _)| m != n))
            .collect();
        let [length] = missing[..] else {
            return declined("more than one axis without a coordinate");
        };
        put(&mut by_length, length, "channel");
    }
    data.iter()
        .map(|n| {
            by_length
                .iter()
                .find(|(m, _)| m == n)
                .map(|(_, name)| name.clone())
                .ok_or_else(|| Decline::new("an axis no array names"))
        })
        .collect()
}

/// One coordinate from stored labels (`_get_coord`): times as epoch
/// seconds, the others as stored.
fn coord(
    name: &str,
    labels: &Column,
    decode: Decode,
    snap: bool,
    ctx: &mut Ctx<'_>,
) -> Result<Coord> {
    let ask = Ask {
        snap,
        decode,
        stated: None,
        count: None,
        units: None,
        max_shift: ctx.max_shift,
        max_shift_text: ctx.max_shift_text.clone(),
        limit: ctx.limit,
    };
    let out = stored::stored_coord(labels, &ask)
        .ok_or_else(|| Decline::new(format!("{name} labels not read natively")))?;
    if let Some(kept) = out.kept {
        ctx.kept.push((name.into(), kept));
    }
    Ok(out.coord)
}

/// `decode_cf_time` of a time node: its labels as epoch seconds where its
/// units state no CF origin; declined where they do.
fn time_decode(time: &Obj) -> Result<Decode> {
    let units = match time.attrs.get("units").map(unpack) {
        None | Some(Value::Number(_)) => String::new(),
        Some(v @ (Value::Text(_) | Value::Bytes(_))) => {
            v.text().ok_or_else(|| Decline::new("bytes not UTF-8"))?
        }
        Some(_) => return declined("time units not read natively"),
    };
    if units.to_lowercase().contains(" since ") {
        return declined("CF times, which pandas decodes");
    }
    Ok(Decode::Seconds)
}

/// The root's data array, its time array and its other arrays, the last in
/// name order (`_get_nodes`).
type Nodes = (Arc<Obj>, Arc<Obj>, Vec<(String, Arc<Obj>)>);

fn nodes(file: &File) -> Result<Nodes> {
    let root = file.root()?;
    let mut arrays: Vec<(String, Arc<Obj>)> = vec![];
    for (name, group) in members(&root)? {
        if !group {
            arrays.push((name.clone(), child(file, &root, &name)?));
        }
    }
    let one = |names: &[&str]| -> Result<(String, Arc<Obj>)> {
        let found: Vec<_> = arrays
            .iter()
            .filter(|(n, _)| names.contains(&n.as_str()))
            .collect();
        match found[..] {
            [only] => Ok(only.clone()),
            _ => declined("not exactly one array of a kind"),
        }
    };
    let (data_name, data) = one(&DATA)?;
    let (time_name, time) = one(&TIME)?;
    let mut others: Vec<(String, Arc<Obj>)> = arrays
        .into_iter()
        .filter(|(n, _)| *n != data_name && *n != time_name)
        .collect();
    others.sort_by(|a, b| a.0.cmp(&b.0));
    Ok((data, time, others))
}

fn found(file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
    let (shared, dims) = attrs(&*file.root()?, ctx)?;
    let (data, time, others) = nodes(file)?;
    let shape = |o: &Obj| -> Result<Vec<u64>> {
        Ok(o.info()
            .ok_or_else(|| Decline::new("a group"))?
            .shape
            .clone())
    };
    let data_shape = shape(&data)?;
    let dims = match dims.as_ref().map(stated_dims).transpose()?.flatten() {
        Some(dims) => dims,
        None => guessed(&data_shape, &shape(&time)?, &others)?,
    };
    if dims.len() != data_shape.len() {
        return declined("dims of another rank than the data");
    }
    let mut labels: Vec<(String, Column, Decode)> = vec![];
    for (name, node) in &others {
        if shape(node)?.len() != 1 {
            return declined("a coordinate that is not one-dimensional");
        }
        labels.push((name.clone(), read_numbers(node)?, Decode::Same));
    }
    if shape(&time)?.len() != 1 {
        return declined("times that are not one-dimensional");
    }
    labels.push(("time".into(), read_numbers(&time)?, time_decode(&time)?));
    let channel = dims.iter().position(|d| d == "channel");
    if let Some(axis) = channel.filter(|_| others.iter().all(|(n, _)| n != "channel")) {
        let count = h5::held(file.stat.size, data_shape[axis], 8)?;
        let numbers = (0..count as i64).collect();
        labels.push(("channel".into(), Column::i64s(numbers), Decode::Same));
    }
    let mut coords = vec![];
    for (name, values, decode) in &labels {
        let snap = dims.contains(name) && ctx.snap.names(name);
        coords.push((name.clone(), coord(name, values, *decode, snap, ctx)?));
    }
    // another array as long as one dimension is a coordinate along it
    let along = |name: &String, c: &Coord| -> Option<&str> {
        let sizes = dims.iter().zip(&data_shape);
        let found: Vec<&str> = match c.shape() {
            [n] => sizes
                .filter(|(_, s)| **s == *n as u64)
                .map(|(d, _)| d.as_str())
                .collect(),
            _ => vec![],
        };
        match found[..] {
            [dim] if !dims.contains(name) => Some(dim),
            _ => None,
        }
    };
    let coords = manager(
        coords
            .iter()
            .map(|(name, c)| (name.as_str(), along(name, c), c.clone()))
            .collect(),
        &dims,
        ctx.limit,
    )?;
    super::fits(&coords, &data)?;
    Ok(Found {
        shared,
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
            source: Named::Dataset(String::new(), layout_of(&data)),
        }],
    })
}

/// The H5Simple kernel.
pub struct H5Simple;

pub static H5SIMPLE: H5Simple = H5Simple;

impl Kernel for H5Simple {
    fn name(&self) -> &'static str {
        "h5simple"
    }

    fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
        &[("H5Simple", "1")]
    }

    fn found(&self, file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
        found(file, ctx)
    }

    /// A window of the dataset a key names, else of the one data array
    /// (`_prepare_array_reader`).
    fn read(
        &self,
        file: &File,
        key: &str,
        windows: &[(u64, u64)],
        dtype: &CoordDType,
        out: &mut [u8],
    ) -> Result<()> {
        let keyed = match key {
            "" => None,
            k => file.obj(k)?.filter(|o| !o.is_group()),
        };
        let data = match keyed {
            Some(o) => o,
            None => {
                let root = file.root()?;
                let found: Vec<_> = members(&root)?
                    .into_iter()
                    .filter(|(n, group)| !group && DATA.contains(&n.as_str()))
                    .collect();
                let [(name, _)] = &found[..] else {
                    return declined("not exactly one data array");
                };
                child(file, &root, name)?
            }
        };
        if dtype_of(&data)? != *dtype {
            return declined("data of another dtype");
        }
        let (ds, info) = data.dataset().ok_or_else(|| Decline::new("a group"))?;
        read::stored_window(file, ds, info, windows, out)
    }
}

/// The dascore constants this kernel holds copies of.
pub const CONSTANTS: &[(&str, Constant)] = &[
    (
        "dascore.io.h5simple.utils.DEFAULT_ATTRS",
        Constant::Names(DEFAULT_ATTRS),
    ),
    (
        "dascore.constants.STORAGE_PROVENANCE_ATTRS",
        Constant::Names(PROVENANCE),
    ),
];
