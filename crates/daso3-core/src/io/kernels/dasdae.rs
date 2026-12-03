//! The native DASDAE kernel: the patch groups of a file the current writer
//! made (attrs kept apart from coordinates), each group's dims,
//! coordinates and data node as dascore's reader decodes them
//! (`dascore.io.dasdae.utils`), and windows of its data.
//!
//! What this does not decode as dascore's reader would is declined, and the
//! whole file is dascore's: a legacy group (every PyTables-written file),
//! a member that is not what the format puts there, a coordinate node no
//! `_cdims_` declares, a value h5py maps otherwise, a snap naming dims, and
//! the rarer node forms (exact run lengths, string labels of other dtypes).

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{Kernel, layout_of};
use crate::coords::Coord;
use crate::coords::build::{self, Range, Step};
use crate::coords::float_grid::FloatGrid;
use crate::coords::request::{self, Data, Held, Request};
use crate::coords::run::Run;
use crate::coords::stored;
use crate::io::h5::{self, Attrs, Decline, Elem, File, Obj, Result, Value, declined, read, values};
use crate::lazy::source::Layout;
use crate::manager::CoordManager;
use crate::manager::build::{Form, Input, get_coord_manager};
use crate::values::{CoordDType, DType, Num, NumTy, Store, TimeTy};

const SEPARATE: &str = "__attrs_coords_separate__";
const COORD: &str = "_coord_";
const CDIMS: &str = "_cdims";
const RANGE: &str = "CoordRange";

/// How the read snaps stored labels (`snap`): dascore's default for DASDAE
/// (None), or not at all (False). Other settings are declined.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Snap {
    Default,
    Off,
}

/// One patch group, decoded.
pub struct Group {
    /// The group's name: the patch's source key.
    pub key: String,
    pub dims: Vec<String>,
    pub coords: CoordManager,
    /// Every attribute of the group, for dascore's attr decoding.
    pub attrs: Attrs,
    /// `str(data.dtype)`.
    pub dtype: String,
    /// The dims whose stored labels snapping moved.
    pub snapped: Vec<String>,
    /// Where plain reads find the data's rows, with its shape, where they
    /// do: the engine reads them so, though dascore's reader states none.
    pub plain: Option<(Layout, Vec<u64>)>,
}

/// The unit string dascore spells a stored unit as, or None for none;
/// declined where the unit does not parse.
pub type Units<'a> = dyn FnMut(&str) -> Result<Option<Arc<str>>> + 'a;

/// Python's truth of an attribute, as `attrs.get(name, False)` is tested;
/// an array's is ambiguous and declined.
fn truthy(attrs: &Attrs, name: &str) -> Result<bool> {
    match attrs.get(name) {
        None => Ok(false),
        Some(Value::Number(x)) => Ok(x.truthy()),
        Some(Value::Text(s)) => Ok(!s.is_empty()),
        Some(Value::Bytes(b)) => Ok(!b.is_empty()),
        Some(_) => declined(format!("the truth of attribute {name}")),
    }
}

/// `unbyte(attrs.get(name, default))` where it is text.
fn text(attrs: &Attrs, name: &str, default: Option<&str>) -> Result<String> {
    match attrs.get(name) {
        None => match default {
            Some(d) => Ok(d.to_string()),
            None => declined(format!("no attribute {name}")),
        },
        Some(v) => match v.text() {
            Some(t) => Ok(t),
            None => declined(format!("attribute {name} is not text")),
        },
    }
}

/// A scalar number an attribute holds.
fn number(attrs: &Attrs, name: &str) -> Result<Num> {
    match attrs.get(name) {
        Some(Value::Number(x)) => Ok(*x),
        _ => declined(format!("attribute {name} is not one number")),
    }
}

/// `int(attrs[name])`.
fn int(attrs: &Attrs, name: &str) -> Result<i128> {
    match attrs.get(name).and_then(Value::int) {
        Some(x) => Ok(x),
        None => declined(format!("attribute {name} is not a whole number")),
    }
}

static DECODED: AtomicUsize = AtomicUsize::new(0);

/// How many files this kernel has decoded so far.
pub fn decoded() -> usize {
    DECODED.load(Ordering::Relaxed)
}

/// The patch groups of a file, of `keys` only where given.
pub fn metadata(
    file: &File,
    keys: Option<&HashSet<String>>,
    snap: Snap,
    shift: Shift,
    units: &mut Units<'_>,
) -> Result<Vec<Group>> {
    let root = file.root()?;
    let legacy = !truthy(root.listed_attrs()?, SEPARATE)?;
    let Some(waveforms) = file.obj("/waveforms")? else {
        return Ok(vec![]);
    };
    let Some(members) = waveforms.listed()? else {
        return declined("waveforms is a dataset");
    };
    let mut out = vec![];
    for (name, is_group) in members {
        if keys.is_some_and(|k| !k.contains(name)) {
            continue;
        }
        if !is_group {
            return declined("a dataset among the patch groups");
        }
        let group = file
            .obj(&format!("/waveforms/{name}"))?
            .ok_or_else(|| Decline::new("a patch group not found"))?;
        out.push(patch_group(file, &group, name, legacy, snap, shift, units)?);
    }
    DECODED.fetch_add(1, Ordering::Relaxed);
    Ok(out)
}

fn patch_group(
    file: &File,
    group: &Obj,
    key: &str,
    legacy: bool,
    snap: Snap,
    shift: Shift,
    units: &mut Units<'_>,
) -> Result<Group> {
    let limit = shift.limit;
    let attrs = group.listed_attrs()?;
    if legacy && !truthy(attrs, SEPARATE)? {
        return declined("a legacy patch group");
    }
    if attrs.values().any(|v| matches!(v, Value::Unsupported)) {
        return declined("a patch group attribute not read natively");
    }
    let dims = dims_of(attrs)?;
    let members = group
        .listed()?
        .ok_or_else(|| Decline::new("a patch group that is a dataset"))?;
    let mut nodes = vec![];
    let mut data = None;
    for (name, is_group) in members {
        let is_node = name.starts_with(COORD);
        if !is_node && name != "data" {
            continue;
        }
        if *is_group {
            return declined("a group where a dataset belongs");
        }
        let obj = file
            .obj(&format!("{}/{name}", group.path))?
            .ok_or_else(|| Decline::new("a node not found"))?;
        if is_node {
            nodes.push((name[COORD.len()..].to_string(), obj));
        } else {
            data = Some(obj);
        }
    }
    let declared = declared(attrs)?;
    let names: HashSet<&str> = nodes.iter().map(|(n, _)| n.as_str()).collect();
    if declared.len() != names.len() || declared.iter().any(|(n, _)| !names.contains(n.as_str())) {
        return declined("coordinate nodes and their dims disagree");
    }
    if dims.iter().any(|d| !names.contains(d.as_str())) {
        return declined("a dim without a coordinate");
    }
    // a member listed as a dataset is one
    let Some((data, info)) = data.as_ref().and_then(|d| Some((d, d.info()?))) else {
        return declined("no data node");
    };
    let Elem::Num(num, big) = info.elem else {
        return declined("data of a type not read natively");
    };
    let dtype = CoordDType {
        dtype: num.dtype(),
        big_endian: big,
    };
    let mut inputs = vec![];
    let mut moved = vec![];
    for (name, on) in declared {
        let (_, node) = nodes
            .iter()
            .find(|(n, _)| *n == name)
            .expect("declared above");
        let coord = coordinate(node, units, limit, file.stat.size)?;
        let (coord, snapped) = snapped(coord, snap, dims.contains(&name), shift)?;
        if snapped {
            moved.push(name.clone());
        }
        inputs.push(Input {
            name,
            form: Form::Nested {
                dims: on,
                shape: coord.shape().to_vec(),
            },
            coord: Some(coord),
        });
    }
    let shape: Vec<i64> = info.shape.iter().map(|x| *x as i64).collect();
    let coords = get_coord_manager(&inputs, Some(dims.clone()), Some(shape), &[], limit)?;
    let stated: Vec<u64> = coords.shape()?.iter().map(|x| *x as u64).collect();
    if stated != info.shape {
        return declined("data and coordinate shapes disagree");
    }
    if dims.is_empty() {
        return declined("a patch without dims");
    }
    Ok(Group {
        key: key.to_string(),
        dims,
        coords,
        attrs: attrs.clone(),
        dtype: dtype.name(),
        snapped: moved,
        plain: layout_of(data),
    })
}

/// The patch's dims (`_get_dims`).
fn dims_of(attrs: &Attrs) -> Result<Vec<String>> {
    let dims = text(attrs, "_dims", None)?;
    Ok(if dims.is_empty() {
        vec![]
    } else {
        dims.split(',').map(str::to_string).collect()
    })
}

/// Each declared coordinate and the dims it rides, in the group's attr
/// order, as `_get_coords` reads `_cdims` attributes.
fn declared(attrs: &Attrs) -> Result<Vec<(String, Vec<String>)>> {
    let mut out = vec![];
    for (key, value) in attrs {
        if !key.starts_with(CDIMS) {
            continue;
        }
        if !key.starts_with("_cdims_") {
            return declined("a _cdims attribute of another spelling");
        }
        let name = key.replace("_cdims_", "");
        let Some(dims) = value.text() else {
            return declined("coordinate dims that are not text");
        };
        if out.iter().any(|(n, _): &(String, Vec<String>)| *n == name) {
            return declined("a coordinate declared twice");
        }
        out.push((name, dims.split(',').map(str::to_string).collect()));
    }
    Ok(out)
}

/// What snapping reads: dascore's `max_shift` and `max_index_runs`.
#[derive(Clone, Copy, Debug)]
pub struct Shift {
    pub max_shift: f64,
    pub limit: usize,
}

/// `_read_coord`'s snap: one list of a dim's one-dimensional numeric labels
/// comes back on the grid spanning them where every label is near it,
/// under the default snap; with whether that moved any label.
fn snapped(coord: Coord, snap: Snap, is_dim: bool, shift: Shift) -> Result<(Coord, bool)> {
    let Coord::Numeric(c) = &coord else {
        return Ok((coord, false));
    };
    let plain = c.ndim() != 1 || c.len().unwrap_or(0) < 2;
    if snap == Snap::Off || !is_dim || plain || c.evenly_sampled() || c.runs_count() > 1 {
        return Ok((coord, false));
    }
    let found = stored::snapped(c, shift.max_shift, shift.limit)?;
    Ok(match found {
        Some((grid, moved)) => (Coord::Numeric(grid), moved),
        None => (coord, false),
    })
}

/// The units a node states (`node.attrs.get("units") or None`).
fn units_of(attrs: &Attrs, units: &mut Units<'_>) -> Result<Option<Arc<str>>> {
    match attrs.get("units") {
        None => Ok(None),
        Some(v) => match v.text() {
            Some(t) if t.is_empty() => Ok(None),
            Some(t) => units(&t),
            None => declined("units that are not text"),
        },
    }
}

/// `_read_stored_coord` of a node of a file of `size` bytes.
fn coordinate(node: &Obj, units: &mut Units<'_>, limit: usize, size: u64) -> Result<Coord> {
    let attrs = &node.attrs;
    let units = units_of(attrs, units)?;
    let object_type = text(attrs, "object_type", Some(""))?;
    if object_type == RANGE && attrs.contains_key("start") {
        return grid_fields(attrs, units);
    }
    let step = node_step(attrs)?;
    let shape = &node
        .info()
        .ok_or_else(|| Decline::new("a node that is a group"))?
        .shape;
    if !object_type.is_empty() {
        if attrs.contains_key("exact") {
            return declined("a node of exact run lengths");
        }
        let array = stored_array(node, size)?;
        return labels(array, units, step, limit);
    }
    let fast = step.is_some() && !truthy(attrs, "is_string")? && shape.len() == 1 && shape[0] > 0;
    if let (true, Some(step)) = (fast, step) {
        let start = first_sample(node)?;
        let count = Num::PyInt(shape[0] as i128);
        let stop = (step * count).and_then(|span| start + span);
        let stop = stop.map_err(|_| Decline::new("a range's stop overflows"))?;
        let range = Range::new(Some(start), Some(stop), Some(Step::Num(step)), None);
        return Ok(build::range_coord(&range, units, None)?.into());
    }
    let array = stored_array(node, size)?;
    // a stated step names the spacing only for a single sample
    let step = step.filter(|_| array.len() == 1 && array.ndim() == 1);
    labels(array, units, step, limit)
}

/// `get_coord(data=array, ...)`: exactly as stored for one dimension,
/// snapped (dascore's released snap) for any other.
fn labels(
    array: Arc<Store>,
    units: Option<Arc<str>>,
    step: Option<Num>,
    limit: usize,
) -> Result<Coord> {
    let one_d = array.ndim() == 1;
    let req = Request {
        data: Some(Some(Data {
            held: Held::Labels(array),
            units: None,
        })),
        units: Some(units),
        step: if one_d {
            Some(step.map(Step::Num))
        } else {
            None
        },
        snap: Some(Some(!one_d)),
        limit,
        ..Request::default()
    };
    Ok(request::get_coord(&req)?)
}

/// The step an array node declares (`_node_step`).
fn node_step(attrs: &Attrs) -> Result<Option<Num>> {
    if !attrs.contains_key("step") {
        return Ok(None);
    }
    let step = number(attrs, "step")?;
    if !truthy(attrs, "step_is_timedelta64")? {
        return Ok(Some(step));
    }
    // one past an int64 is no duration: dascore's reader raises
    match step {
        Num::Int(v, _) => match i64::try_from(v) {
            Ok(v) => Ok(Some(Num::Time(v, TimeTy::ns(true)))),
            Err(_) => declined("a time step past an int64"),
        },
        _ => declined("a time step that is not whole"),
    }
}

/// The time dtype an int64 node's flags name, if any.
fn time_view(attrs: &Attrs) -> Result<Option<TimeTy>> {
    Ok(if truthy(attrs, "is_timedelta64")? {
        Some(TimeTy::ns(true))
    } else if truthy(attrs, "is_datetime64")? {
        Some(TimeTy::ns(false))
    } else {
        None
    })
}

/// A node's first sample (`_read_array_sample(node, 0)`).
fn first_sample(node: &Obj) -> Result<Num> {
    let (ds, info) = node.dataset().ok_or_else(|| Decline::new("a group"))?;
    let Elem::Num(num, big) = info.elem else {
        return declined("labels of a type not read natively");
    };
    let raw = ds.read_raw_bytes()?;
    let first = values::decode(&raw[..num.size().min(raw.len())], num, big);
    let Some(&first) = first.first() else {
        return declined("an empty node");
    };
    Ok(match time_view(&node.attrs)? {
        // its stored bits viewed as nanoseconds, as numpy views them
        Some(ty) if num.size() == 8 && !big => {
            let bits: [u8; 8] = raw[..8].try_into().expect("a sample of eight bytes");
            Num::Time(i64::from_le_bytes(bits), ty)
        }
        Some(_) => return declined("times not stored as native int64"),
        None => first,
    })
}

/// A node's values as `_read_array` gives them: numbers in their stored
/// order, int64 viewed as nanosecond times where flagged, text decoded.
fn stored_array(node: &Obj, size: u64) -> Result<Arc<Store>> {
    let (ds, info) = node.dataset().ok_or_else(|| Decline::new("a group"))?;
    let shape = h5::sizes(&info.shape)?;
    let attrs = &node.attrs;
    if truthy(attrs, "is_string")? {
        return text_array(node, shape, size);
    }
    let Elem::Num(num, big) = info.elem else {
        return declined("labels of a type not read natively");
    };
    let size = h5::bytes_of(&info.shape, num.size())?;
    // in its stored order, which the coordinate's dtype keeps
    let bytes = ds.read_raw_bytes()?;
    if bytes.len() != size {
        return declined("labels of another size");
    }
    let dtype = match time_view(attrs)? {
        Some(ty) if num.size() == 8 && !big => DType::Time(ty),
        Some(_) => return declined("times not stored as native int64"),
        None => num.dtype(),
    };
    Ok(Arc::new(Store::new(dtype, big, shape, bytes)))
}

/// Text labels: bytes decoded as UTF-8, as numpy's `<U` of the dtype the
/// writer recorded, held only where a file of `size` bytes could hold
/// that many characters.
fn text_array(node: &Obj, shape: Vec<usize>, size: u64) -> Result<Arc<Store>> {
    let (ds, info) = node.dataset().ok_or_else(|| Decline::new("a group"))?;
    let Elem::Fixed(width, padding) = info.elem else {
        return declined("text labels of another type");
    };
    let count = h5::bytes_of(&info.shape, 1)?;
    let raw = ds.read_raw_bytes()?;
    if width == 0 || raw.len() / width < count || count == 0 {
        return declined("text labels not read natively");
    }
    let items: Vec<String> = raw
        .chunks_exact(width)
        .take(count)
        .map(|b| String::from_utf8(values::fixed_bytes(b, padding)).ok())
        .collect::<Option<_>>()
        .ok_or_else(|| Decline::new("text labels that are not UTF-8"))?;
    let longest = items
        .iter()
        .map(|s| s.chars().count())
        .max()
        .unwrap_or(0)
        .max(1);
    let original = text(&node.attrs, "original_string_dtype", Some(""))?;
    let chars = if original.is_empty() {
        longest
    } else {
        match original
            .strip_prefix("<U")
            .or_else(|| original.strip_prefix('U'))
            .and_then(|n| n.parse::<usize>().ok())
        {
            Some(n) => n,
            None => return declined("text labels of another dtype"),
        }
    };
    let room = count
        .checked_mul(chars)
        .map(|n| h5::held(size, n as u64, 4));
    let room = room.ok_or_else(|| Decline::new("text labels too wide to hold"))??;
    let mut bytes = Vec::new();
    if bytes.try_reserve_exact(room * 4).is_err() {
        return declined("text labels too wide to hold");
    }
    for item in &items {
        let mut taken = 0;
        for c in item.chars().take(chars) {
            bytes.extend_from_slice(&(c as u32).to_le_bytes());
            taken += 1;
        }
        bytes.extend(std::iter::repeat_n(0u8, (chars - taken) * 4));
    }
    Ok(Arc::new(Store::new(DType::Str(chars), false, shape, bytes)))
}

/// `read_grid_fields`: a version 2 range from its stored description.
fn grid_fields(attrs: &Attrs, units: Option<Arc<str>>) -> Result<Coord> {
    let name = text(attrs, "dtype", None)?;
    let Some(dtype) = DType::named(&name) else {
        return declined("a range of a dtype not read natively");
    };
    // the byte order the writer stated, which the coordinate keeps
    let big_endian = DType::parse(&name).is_some_and(|(_, big)| big);
    let Some(ty) = dtype.num_ty() else {
        return declined("a range of a dtype that holds no numbers");
    };
    let start = number(attrs, "start")?.cast(ty);
    let length = int(attrs, "length")?;
    let shape = vec![usize::try_from(length).map_err(|_| Decline::new("a negative length"))?];
    let cdtype = CoordDType {
        dtype: dtype.clone(),
        big_endian,
    };
    if attrs.contains_key("step_numerator") {
        let terms = (
            int(attrs, "step_numerator")?,
            int(attrs, "step_denominator")?,
            int(attrs, "origin_offset")?,
        );
        let range = Range {
            start: Some(start),
            shape: Some(shape),
            terms: Some(terms),
            ..Range::default()
        };
        let out = build::grid_coord(range, units, Some(cdtype));
        return Ok(out.map(Coord::from)?);
    }
    let origin = if attrs.contains_key("parent_count") {
        number(attrs, "grid_origin")?.cast(ty)
    } else {
        start
    };
    if !attrs.contains_key("step") {
        return declined("a range without a step");
    }
    let stated = if attrs.contains_key("grid_step") {
        number(attrs, "grid_step")?
    } else {
        number(attrs, "step")?
    };
    let step = match (&dtype, stated) {
        // a time step is the matching duration
        (DType::Time(t), stated) => stated.cast(NumTy::Time(t.with_delta(true))),
        // the python float it was written from, unless a numpy scalar was
        (_, Num::Float(x, _)) if !truthy(attrs, "grid_step_is_numpy")? => Num::PyFloat(x),
        (_, other) => other,
    };
    let k0 = if attrs.contains_key("k0") {
        int(attrs, "k0")?
    } else {
        0
    };
    let stride = if attrs.contains_key("stride") {
        int(attrs, "stride")?
    } else {
        1
    };
    let parent = if attrs.contains_key("parent_count") {
        Some(int(attrs, "parent_count")? as i64)
    } else {
        None
    };
    let grid = FloatGrid::new(
        origin,
        step,
        length as i64,
        k0 as i64,
        parent,
        stride as i64,
    )?;
    Ok(build::from_runs(vec![Run::Float(grid)], Some(cdtype), units, None)?.into())
}

/// The DASDAE kernel.
pub struct Dasdae;

pub static DASDAE: Dasdae = Dasdae;

impl Kernel for Dasdae {
    fn name(&self) -> &'static str {
        "dasdae"
    }

    fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
        &[("DASDAE", "1"), ("DASDAE", "2")]
    }

    /// The data of the patch group a key names (the only group for an empty
    /// key), in its stored dtype.
    fn read(
        &self,
        file: &File,
        key: &str,
        windows: &[(u64, u64)],
        dtype: &CoordDType,
        out: &mut [u8],
    ) -> Result<()> {
        if key.contains('/') {
            return declined("a key naming a path");
        }
        let waveforms = file
            .obj("/waveforms")?
            .ok_or_else(|| Decline::new("no waveforms"))?;
        let members = waveforms
            .members()?
            .ok_or_else(|| Decline::new("waveforms is a dataset"))?;
        let name = if key.is_empty() {
            match members {
                [(only, true)] => only.clone(),
                _ => return declined("a key that names no one patch"),
            }
        } else {
            key.to_string()
        };
        let data = file
            .obj(&format!("/waveforms/{name}/data"))?
            .ok_or_else(|| Decline::new("no data node"))?;
        let (ds, info) = data
            .dataset()
            .ok_or_else(|| Decline::new("data is a group"))?;
        let Elem::Num(num, big) = info.elem else {
            return declined("data of a type not read natively");
        };
        let swapped = big && num.size() > 1;
        if num.dtype() != dtype.dtype || swapped != (dtype.big_endian && num.size() > 1) {
            return declined("data of another dtype");
        }
        read::stored_window(file, ds, info, windows, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn label_node() -> (File, Obj) {
        let file = h5::layout_fixture();
        let node = file.obj("cases/labels").unwrap().unwrap();
        let (ds, info) = node.dataset().unwrap();
        let labels = Obj {
            path: node.path.clone(),
            address: node.address,
            kind: h5::tree::Kind::Dataset {
                ds: Box::new(ds.clone()),
                info: info.clone(),
            },
            attrs: Attrs::from([("is_string".into(), Value::Number(Num::Bool(true)))]),
            attrs_ordered: false,
        };
        (file, labels)
    }

    #[test]
    fn attribute_defaults_preserve_truth_and_text() {
        let mut attrs = Attrs::default();
        assert!(!truthy(&attrs, "flag").unwrap());
        assert_eq!(text(&attrs, "unit", Some("default")).unwrap(), "default");
        assert!(text(&attrs, "unit", None).is_err());
        attrs.insert("flag".into(), Value::Number(Num::Bool(true)));
        attrs.insert("unit".into(), Value::Bytes(b"metres".to_vec()));
        assert!(truthy(&attrs, "flag").unwrap());
        assert_eq!(text(&attrs, "unit", None).unwrap(), "metres");
    }

    #[test]
    fn fixed_text_labels_decode_with_their_shape_and_width() {
        let (file, node) = label_node();
        let labels = stored_array(&node, file.stat.size).unwrap();
        assert_eq!(labels.dtype, DType::Str(2));
        assert_eq!(labels.shape, [2]);
        let expected: Vec<u8> = b"abcd"
            .iter()
            .flat_map(|&byte| u32::from(byte).to_le_bytes())
            .collect();
        assert_eq!(labels.bytes(), expected);
    }

    #[test]
    fn text_labels_decline_empty_widths_counts_and_short_storage() {
        let (file, mut node) = label_node();
        let Elem::Fixed(_, padding) = node.info().unwrap().elem else {
            panic!("the labels fixture must contain fixed-width text");
        };
        for (width, count) in [(0, 2), (2, 0), (2, 3)] {
            let h5::tree::Kind::Dataset { info, .. } = &mut node.kind else {
                panic!("the labels fixture must be a dataset");
            };
            info.elem = Elem::Fixed(width, padding);
            info.shape = vec![count];
            assert!(text_array(&node, vec![count as usize], file.stat.size).is_err());
        }
    }

    #[test]
    fn text_labels_wider_than_the_file_could_hold_decline() {
        // three one-byte labels a writer recorded as 25,000,000 characters
        // wide: 300 MB of padding from a 6 KB file
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/data/fuzz/wide_text.h5"
        );
        let file = File::open(std::path::Path::new(path)).unwrap().unwrap();
        let node = file.obj("/labels").unwrap().unwrap();
        assert!(stored_array(&node, file.stat.size).is_err());
    }
}
