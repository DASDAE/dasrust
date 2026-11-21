//! The native Terra15 kernel: versions 4, 5 and 6, their written rows as
//! dascore's reader describes them (`dascore.io.terra15.utils`), and windows
//! of those rows. An unfinished file's trailing rows, whose times are still
//! zero, are left out, as dascore leaves them.

use super::found::{Ctx, Found, Make, Named, Patch, Payload};
use super::header::{items, need, str_of};
use super::{Kernel, read_numbers};
use crate::coords::build::Step;
use crate::coords::numeric::CoordDType;
use crate::coords::request::{self, Made, Request};
use crate::coords::stored::{self, Ask, Decode};
use crate::io::h5::{Decline, Elem, File, Obj, Result, Value, read};
use crate::io::readers::Mirror;
use crate::manager::Coord;
use crate::manager::build::{Form, Input, get_coord_manager};
use crate::values::{Column, DType, FloatTy, Num};

fn declined<T>(why: impl Into<String>) -> Result<T> {
    Err(Decline::new(why))
}

const ROOT_ATTRS: &[(&str, &str)] = &[
    ("data_product", "data_type"),
    ("serial_number", "interrogator.serial_number"),
    ("data_product_units", "data_units"),
    ("pulse_rate", "pulse_rate"),
    ("pulse_length", "pulse_length"),
    ("gauge_length", "gauge_length"),
];

/// The data node (`_get_version_data_node`).
fn data_node(file: &File) -> Result<std::sync::Arc<Obj>> {
    let root = file.root()?;
    let version = str_of(need(&root.attrs, "file_version")?)?;
    let path = match version.as_str() {
        "4" => match need(&root.attrs, "data_product")? {
            v @ (Value::Text(_) | Value::Bytes(_)) => {
                format!(
                    "/{}",
                    v.text().ok_or_else(|| Decline::new("a product name"))?
                )
            }
            _ => return declined("a data product that is not text"),
        },
        "5" | "6" => "/data_product".into(),
        // dascore's reader raises NotImplementedError, which its scan warns of
        _ => return declined("an unknown version"),
    };
    file.obj(&path)?.ok_or_else(|| Decline::new("no data node"))
}

fn child(file: &File, node: &Obj, name: &str) -> Result<Option<std::sync::Arc<Obj>>> {
    file.obj(&format!("{}/{name}", node.path))
}

/// The times: GPS where the node has them, else POSIX (`_get_time_node`).
fn time_node(file: &File, node: &Obj) -> Result<std::sync::Arc<Obj>> {
    match child(file, node, "gps_time")? {
        Some(t) => Ok(t),
        None => child(file, node, "posix_time")?.ok_or_else(|| Decline::new("no times")),
    }
}

/// How many leading rows the file wrote (`_get_written_count`).
fn written(times: &Column) -> usize {
    let n = times.len();
    if n > 1 && times.get(0).as_f64() > times.get(n - 1).as_f64() {
        return (0..n).filter(|i| times.get(*i).as_f64() > 0.0).count();
    }
    n
}

/// The times of the written rows, as labels.
fn times(file: &File, node: &Obj) -> Result<Column> {
    let time = time_node(file, node)?;
    let info = time
        .info()
        .ok_or_else(|| Decline::new("times are a group"))?;
    if info.shape.len() != 1 {
        return declined("times that are not one-dimensional");
    }
    let values = read_numbers(&time)?;
    if values.dtype() != DType::Float(FloatTy::F64) {
        return declined("times that are not float64");
    }
    Ok(values)
}

/// The distance coordinate (`_get_distance_coord`).
fn distance(file: &File, ctx: &mut Ctx<'_>) -> Result<Made> {
    let root = file.root()?;
    let number = |name: &str| -> Result<Num> {
        match need(&root.attrs, name)? {
            Value::Number(x) => Ok(*x),
            _ => declined(format!("attribute {name} is not one number")),
        }
    };
    let (start, step, count) = (number("sensing_range_start")?, number("dx")?, number("nx")?);
    let float = |x: Num| matches!(x, Num::Float(_, FloatTy::F64));
    if !float(start) || !float(step) || !matches!(count, Num::Int(..)) {
        return declined("a range of other types");
    }
    let (a, d) = (start.as_f64(), step.as_f64());
    let stop = a + (count.as_f64() - 1.0) * d;
    let units = (ctx.units)("m")?;
    request::get_coord(&Request {
        start: Some(Some(Num::Float(a, FloatTy::F64))),
        stop: Some(Some(Num::Float(stop + d, FloatTy::F64))),
        step: Some(Some(Step::Num(Num::Float(d, FloatTy::F64)))),
        units: Some(units),
        limit: ctx.limit,
        ..Request::default()
    })
    .map_err(|e| Decline::new(e.to_string()))
}

fn found(file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
    let root = file.root()?;
    let fields = items(&root.attrs, ROOT_ATTRS, &[])?;
    let node = data_node(file)?;
    let labels = times(file, &node)?;
    let units = (ctx.units)("s")?;
    let ask = Ask {
        snap: ctx.snap.names("time"),
        decode: Decode::Seconds,
        stated: None,
        count: Some(written(&labels)),
        units,
        max_shift: ctx.max_shift,
        max_shift_text: ctx.max_shift_text.clone(),
        limit: ctx.limit,
    };
    let time = stored::stored_coord(&labels, &ask)
        .ok_or_else(|| Decline::new("time labels not read natively"))?;
    if let Some(kept) = time.kept {
        ctx.kept.push(("time".into(), kept));
    }
    let distance = distance(file, ctx)?;
    let inputs: Vec<Input> = [("time", time.coord), ("distance", distance)]
        .into_iter()
        .map(|(name, made)| Input {
            name: name.into(),
            form: Form::Simple,
            coord: Some(match made {
                Made::Numeric(c) => Coord::Numeric(c),
                Made::Text(t) => Coord::Text(t),
            }),
        })
        .collect();
    let dims = vec!["time".into(), "distance".into()];
    let coords = get_coord_manager(&inputs, Some(dims), None, &[], ctx.limit)
        .map_err(|e| Decline::new(e.to_string()))?;
    let data = child(file, &node, "data")?.ok_or_else(|| Decline::new("no data"))?;
    Ok(Found {
        patches: vec![Patch {
            coords,
            dtype: dtype_of(&data)?.name(),
            attrs: Payload {
                class: ("dascore.core.attrs", "PatchAttrs"),
                make: Make::FromDict,
                fields,
                known: false,
            },
            source: Named::Nothing,
        }],
        ..Found::default()
    })
}

fn dtype_of(obj: &Obj) -> Result<CoordDType> {
    let Some(Elem::Num(num, big)) = obj.info().map(|i| i.elem) else {
        return declined("data of a type not read natively");
    };
    Ok(CoordDType {
        dtype: num.dtype(),
        big_endian: big,
    })
}

/// The Terra15 kernel.
pub struct Terra15;

pub static TERRA15: Terra15 = Terra15;

impl Kernel for Terra15 {
    fn name(&self) -> &'static str {
        "terra15"
    }

    fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
        &[("TERRA15", "4"), ("TERRA15", "5"), ("TERRA15", "6")]
    }

    fn mirrors(&self) -> &'static [Mirror] {
        MIRRORS
    }

    fn found(&self, file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
        found(file, ctx)
    }

    /// A window of the written rows.
    fn read(
        &self,
        file: &File,
        _key: &str,
        windows: &[(u64, u64)],
        dtype: &CoordDType,
        out: &mut [u8],
    ) -> Result<()> {
        let node = data_node(file)?;
        let data = child(file, &node, "data")?.ok_or_else(|| Decline::new("no data"))?;
        if dtype_of(&data)? != *dtype {
            return declined("data of another dtype");
        }
        let rows = written(&times(file, &node)?) as u64;
        let inside = matches!(windows, [(_, z), _] if *z <= rows);
        if !inside {
            return declined("a window past the written rows");
        }
        let (ds, info) = data.dataset().ok_or_else(|| Decline::new("a group"))?;
        read::stored_window(file, ds, info, windows, out)
    }
}

/// The dascore definitions the kernel stands for.
pub const MIRRORS: &[Mirror] = &[
    Mirror::attr("_prepare_read", "dascore.io.core.FiberIO._prepare_read"),
    Mirror::attr(
        "_prepare_array_reader",
        "dascore.io.core.FiberIO._prepare_array_reader",
    ),
    Mirror::attr("scan", "dascore.io.core.FiberIO.scan"),
    Mirror::attr("read", "dascore.io.core.FiberIO.read"),
    Mirror::attr(
        "get_metadata",
        "dascore.io.terra15.core.Terra15FormatterV4.get_metadata",
    ),
    Mirror::attr(
        "read_array",
        "dascore.io.terra15.core.Terra15FormatterV4.read_array",
    ),
    Mirror::function("dascore.io.terra15.utils._get_time_node"),
    Mirror::function("dascore.io.terra15.utils._get_written_count"),
    Mirror::function("dascore.io.terra15.utils._get_version_data_node"),
    Mirror::function("dascore.io.terra15.utils._scan_terra15"),
    Mirror::function("dascore.io.terra15.utils._get_default_attrs"),
    Mirror::function("dascore.io.terra15.utils._get_time_coord"),
    Mirror::function("dascore.io.terra15.utils._get_distance_coord"),
    Mirror::function("dascore.io.utils.stored_coord"),
    Mirror::function("dascore.io.utils.slice_dataset"),
    Mirror::function("dascore.io.utils.windows_to_slices"),
    Mirror::function("dascore.utils.misc.maybe_get_items"),
    Mirror::function("dascore.utils.time._array_to_datetime64"),
    Mirror::function("dascore.utils.time._float_array_to_ns"),
];
