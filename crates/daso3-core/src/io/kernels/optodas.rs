//! The native OptoDAS kernel: versions 7 to 11, the header's dimension
//! table (version 7 has none) and attrs as dascore's reader reads them
//! (`dascore.io.optodas.utils`), and windows of the data scaled by the
//! header's storage scale in numpy's arithmetic.

use std::sync::Arc;

use super::found::{Ctx, Field, Fields, Found, Make, Named, Patch, Payload};
use super::header::{self, int_of};
use super::{Kernel, read_numbers};
use crate::coords::build::Step;
use crate::coords::numeric::CoordDType;
use crate::coords::request::{self, Made, Request};
use crate::coords::stored::{self, Ask, Decode};
use crate::io::detect::py::scalar_value;
use crate::io::h5::{Decline, Elem, File, Obj, Result, Value, read, values};
use crate::io::readers::Mirror;
use crate::lazy::cast::Plan;
use crate::manager::Coord;
use crate::manager::build::{Form, Input, get_coord_manager};
use crate::values::{DType, FloatTy, Frac, Num, TimeTy};

fn declined<T>(why: impl Into<String>) -> Result<T> {
    Err(Decline::new(why))
}

fn obj(file: &File, path: &str) -> Result<Arc<Obj>> {
    file.obj(path)?
        .ok_or_else(|| Decline::new(format!("no {path}")))
}

/// `_scalar(node)`: a header field holding exactly one value.
fn scalar(file: &File, path: &str) -> Result<Value> {
    let node = obj(file, path)?;
    let info = node
        .info()
        .ok_or_else(|| Decline::new("a group where a value is"))?;
    if info.shape.iter().product::<u64>() != 1 {
        return declined("a header field of other than one value");
    }
    if info.shape.is_empty() {
        return scalar_value(&node).map_err(|_| Decline::new("a value not read natively"));
    }
    match read_numbers(&node)? {
        c if c.len() == 1 => Ok(Value::Number(c.get(0))),
        _ => declined("a header field of other than one value"),
    }
}

fn number(v: &Value) -> Result<Num> {
    match v {
        Value::Number(x) => Ok(*x),
        _ => declined("a header number that is not a number"),
    }
}

/// The text of a dataset of strings, one per element.
fn strings(file: &File, path: &str) -> Result<Vec<String>> {
    let node = obj(file, path)?;
    let (ds, info) = node.dataset().ok_or_else(|| Decline::new("a group"))?;
    if info.shape.len() != 1 {
        return declined("names that are not one-dimensional");
    }
    let raw: Vec<Vec<u8>> = match info.elem {
        Elem::Vlen => ds
            .read_strings()
            .map_err(|e| Decline::new(e.to_string()))?
            .into_iter()
            .map(String::into_bytes)
            .collect(),
        Elem::Fixed(width, padding) => {
            let bytes = ds.read_raw_bytes()?;
            if width == 0 {
                return declined("names of no width");
            }
            bytes
                .chunks_exact(width)
                .map(|b| values::fixed_bytes(b, padding))
                .collect()
        }
        _ => return declined("names of another type"),
    };
    raw.into_iter()
        .map(|b| String::from_utf8(b).map_err(|_| Decline::new("names that are not UTF-8")))
        .collect()
}

/// One dimension's range: its step, and its first and last index.
struct Range {
    step: Value,
    first: Option<i128>,
    last: Option<i128>,
}

/// The stored dims, their units and ranges (`_get_dimensions`).
fn dimensions(file: &File) -> Result<(Vec<String>, Vec<String>, Vec<Range>)> {
    let header = obj(file, "/header")?;
    let names = header
        .members()?
        .ok_or_else(|| Decline::new("a header that is a dataset"))?;
    let has = |n: &str| names.iter().any(|(m, _)| m == n);
    if !has("dimensionNames") {
        let last = int_of(&scalar(file, "/header/nSamples")?)? - 1;
        let time = Range {
            step: scalar(file, "/header/dt")?,
            first: Some(0),
            last: Some(last),
        };
        let distance = Range {
            step: scalar(file, "/header/dx")?,
            first: None,
            last: None,
        };
        return Ok((
            vec!["time".into(), "distance".into()],
            vec!["s".into(), "m".into()],
            vec![time, distance],
        ));
    }
    let dims = strings(file, "/header/dimensionNames")?;
    let units = strings(file, "/header/dimensionUnits")?;
    let mut ranges = vec![];
    for i in 0..dims.len() {
        let at = format!("/header/dimensionRanges/dimension{i}");
        let bound = |name: &str| -> Result<Option<i128>> {
            Ok(Some(int_of(&scalar(file, &format!("{at}/{name}"))?)?))
        };
        ranges.push(Range {
            step: scalar(file, &format!("{at}/unitScale"))?,
            first: bound("min")?,
            last: bound("max")?,
        });
    }
    Ok((dims, units, ranges))
}

/// The coordinates (`_get_coord_manager`).
fn coords(file: &File, ctx: &mut Ctx<'_>) -> Result<crate::manager::CoordManager> {
    let (dims, units, ranges) = dimensions(file)?;
    if units.len() < dims.len() {
        return declined("fewer units than dims");
    }
    let mut inputs = vec![];
    for ((dim, unit), range) in dims.iter().zip(&units).zip(&ranges) {
        let step = number(&range.step)?;
        let units = (ctx.units)(unit)?;
        let made = if dim == "time" {
            let step = stored::step_from_interval(step.as_f64())
                .ok_or_else(|| Decline::new("an interval past range"))?;
            let t1 = number(&scalar(file, "/header/time")?)?.as_f64();
            let ns = (t1 * 1e9).round_ties_even();
            if !ns.is_finite() || ns.abs() >= 2f64.powi(63) {
                return declined("a start past range");
            }
            let (first, last) = (range.first.unwrap_or(0), range.last.unwrap_or(0));
            let offset = offset(first, &step)?;
            let start = (ns as i64)
                .checked_add(offset)
                .ok_or_else(|| Decline::new("a start past range"))?;
            let count =
                usize::try_from(last - first + 1).map_err(|_| Decline::new("no samples"))?;
            request::get_coord(&Request {
                start: Some(Some(Num::Time(start, TimeTy::ns(false)))),
                step: Some(Some(step)),
                shape: Some(Some(vec![count])),
                units: Some(units),
                limit: ctx.limit,
                ..Request::default()
            })
            .map_err(|e| Decline::new(e.to_string()))?
        } else {
            let channels = obj(file, "/header/channels")?;
            if channels.info().map(|i| i.shape.len()) != Some(1) {
                return declined("channels that are not one-dimensional");
            }
            let labels = read_numbers(&channels)?;
            // numpy keeps narrow ints times a float32 in float32
            let narrow = matches!(labels.dtype(), DType::Int(t) if t.bits <= 16);
            let float32 = matches!(step, Num::Float(_, FloatTy::F32));
            if !matches!(labels.dtype(), DType::Int(_)) || !matches!(step, Num::Float(..)) {
                return declined("channels or a step of other types");
            }
            if narrow && float32 {
                return declined("channels scaled in float32");
            }
            let ask = Ask {
                snap: ctx.snap.names(dim),
                decode: Decode::Times(step.as_f64()),
                stated: None,
                count: None,
                units,
                max_shift: ctx.max_shift,
                max_shift_text: ctx.max_shift_text.clone(),
                limit: ctx.limit,
            };
            let out = stored::stored_coord(&labels, &ask)
                .ok_or_else(|| Decline::new("channels not read natively"))?;
            if let Some(kept) = out.kept {
                ctx.kept.push((dim.clone(), kept));
            }
            out.coord
        };
        inputs.push(Input {
            name: dim.clone(),
            form: Form::Simple,
            coord: Some(match made {
                Made::Numeric(c) => Coord::Numeric(c),
                Made::Text(t) => Coord::Text(t),
            }),
        });
    }
    get_coord_manager(&inputs, Some(dims), None, &[], ctx.limit)
        .map_err(|e| Decline::new(e.to_string()))
}

/// The time `index` steps from the start, in nanoseconds (`_time_offset`).
fn offset(index: i128, step: &Step) -> Result<i64> {
    let out = match step {
        Step::Num(Num::Time(ns, _)) => (*ns as i128).checked_mul(index),
        Step::Frac(f) => f
            .checked_mul(Frac::int(index))
            .and_then(|x| x.checked_mul(Frac::int(1_000_000_000)))
            .map(stored::round_even),
        _ => None,
    };
    out.and_then(|x| i64::try_from(x).ok())
        .ok_or_else(|| Decline::new("an offset past range"))
}

/// The header's attrs (`_get_attr_dict`).
fn attrs(file: &File) -> Result<Fields> {
    let header = obj(file, "/header")?;
    let names = header
        .members()?
        .ok_or_else(|| Decline::new("a header that is a dataset"))?;
    let experiment = if names.iter().any(|(n, _)| n == "experiment") {
        "experiment"
    } else {
        "exp"
    };
    let mut out = Fields::default();
    out.set("data_category", Field::Text("DAS".into()));
    for (head, name) in [
        ("gaugeLength", "gauge_length"),
        ("unit", "data_units"),
        ("instrument", "interrogator.name"),
        (experiment, "experiment"),
    ] {
        let value = scalar(file, &format!("/header/{head}"))?;
        out.set(name, Field::Attr(value, false));
    }
    Ok(out)
}

/// The storage scale, where the header states one (`_get_data_scale`).
fn scale(file: &File) -> Result<Option<f64>> {
    let header = obj(file, "/header")?;
    let names = header
        .members()?
        .ok_or_else(|| Decline::new("a header that is a dataset"))?;
    if !names.iter().any(|(n, _)| n == "dataScale") {
        return Ok(None);
    }
    Ok(Some(header::float_of(&scalar(file, "/header/dataScale")?)?))
}

/// The stored dtype, and the dtype once scaled (`_get_data_dtype`):
/// `np.result_type(stored, np.float32)` where there is a scale.
fn dtypes(file: &File) -> Result<(CoordDType, CoordDType, Option<f64>)> {
    let data = obj(file, "/data")?;
    let Some(Elem::Num(num, big)) = data.info().map(|i| i.elem) else {
        return declined("data of a type not read natively");
    };
    let stored = CoordDType {
        dtype: num.dtype(),
        big_endian: big,
    };
    let scale = scale(file)?;
    if scale.is_none() {
        return Ok((stored.clone(), stored, None));
    }
    let wide = match &stored.dtype {
        DType::Int(t) if t.bits <= 16 => FloatTy::F32,
        DType::Float(FloatTy::F32) => FloatTy::F32,
        DType::Int(_) | DType::Float(FloatTy::F64) => FloatTy::F64,
        _ => return declined("data of a type numpy promotes otherwise"),
    };
    Ok((stored, CoordDType::native(DType::Float(wide)), scale))
}

fn found(file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
    let coords = coords(file, ctx)?;
    let fields = attrs(file)?;
    let (_, dtype, _) = dtypes(file)?;
    Ok(Found {
        patches: vec![Patch {
            coords,
            dtype: dtype.name(),
            attrs: Payload {
                class: ("dascore.io.optodas.core", "OptoDASPatchAttrs"),
                make: Make::FromDict,
                fields,
                known: false,
            },
            source: Named::Nothing,
        }],
        ..Found::default()
    })
}

/// A window of the data as numpy scales it: `astype` to the scaled dtype,
/// times the scale in that dtype.
fn scaled_read(
    file: &File,
    windows: &[(u64, u64)],
    dtype: &CoordDType,
    out: &mut [u8],
) -> Result<()> {
    let (stored, wide, scale) = dtypes(file)?;
    if wide != *dtype {
        return declined("data of another dtype");
    }
    let data = obj(file, "/data")?;
    let (ds, info) = data.dataset().ok_or_else(|| Decline::new("a group"))?;
    let Some(scale) = scale else {
        return read::stored_window(file, ds, info, windows, out);
    };
    let count = windows.iter().map(|(a, z)| z - a).product::<u64>() as usize;
    let mut raw = vec![0u8; count * stored.dtype.itemsize()];
    read::window(file, ds, info, windows, &mut raw)?;
    scaled(&raw, &CoordDType::native(stored.dtype), dtype, scale, out)
}

/// `raw`'s samples of `from` as `dtype`, `astype` then times the scale in
/// that dtype, into `out`, which holds exactly as many.
fn scaled(
    raw: &[u8],
    from: &CoordDType,
    dtype: &CoordDType,
    scale: f64,
    out: &mut [u8],
) -> Result<()> {
    let Some(cast) = Plan::new(from, None, dtype) else {
        return declined("data numpy converts otherwise");
    };
    let count = raw.len() / cast.from_size();
    if count * cast.from_size() != raw.len() || Some(out.len()) != count.checked_mul(cast.to_size())
    {
        return declined("a buffer of another size");
    }
    // SAFETY: `raw` holds `count` samples of `from`, `out` as many of `dtype`.
    unsafe {
        let (step, size) = (cast.from_size() as isize, cast.to_size() as isize);
        cast.run(raw.as_ptr(), step, out.as_mut_ptr(), size, count);
    }
    match dtype.dtype {
        DType::Float(FloatTy::F32) => {
            let s = scale as f32;
            for slot in out.chunks_exact_mut(4) {
                let x = f32::from_ne_bytes(slot.try_into().expect("four bytes"));
                slot.copy_from_slice(&(x * s).to_ne_bytes());
            }
        }
        _ => {
            for slot in out.chunks_exact_mut(8) {
                let x = f64::from_ne_bytes(slot.try_into().expect("eight bytes"));
                slot.copy_from_slice(&(x * scale).to_ne_bytes());
            }
        }
    }
    Ok(())
}

/// The OptoDAS kernel.
pub struct OptoDas;

pub static OPTODAS: OptoDas = OptoDas;

impl Kernel for OptoDas {
    fn name(&self) -> &'static str {
        "optodas"
    }

    fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
        &[
            ("OptoDAS", "7"),
            ("OptoDAS", "8"),
            ("OptoDAS", "9"),
            ("OptoDAS", "10"),
            ("OptoDAS", "11"),
        ]
    }

    fn mirrors(&self) -> &'static [Mirror] {
        MIRRORS
    }

    fn found(&self, file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
        found(file, ctx)
    }

    fn read(
        &self,
        file: &File,
        _key: &str,
        windows: &[(u64, u64)],
        dtype: &CoordDType,
        out: &mut [u8],
    ) -> Result<()> {
        scaled_read(file, windows, dtype, out)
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
        "dascore.io.optodas.core.OptoDASV8.get_metadata",
    ),
    Mirror::attr("read_array", "dascore.io.optodas.core.OptoDASV8.read_array"),
    Mirror::function("dascore.io.optodas.utils._scalar"),
    Mirror::function("dascore.io.optodas.utils._time_offset"),
    Mirror::function("dascore.io.optodas.utils._get_dimensions"),
    Mirror::function("dascore.io.optodas.utils._get_coord_manager"),
    Mirror::function("dascore.io.optodas.utils._get_attr_dict"),
    Mirror::function("dascore.io.optodas.utils._get_opto_das_attrs"),
    Mirror::function("dascore.io.optodas.utils._get_data_scale"),
    Mirror::function("dascore.io.optodas.utils._get_data_dtype"),
    Mirror::function("dascore.io.optodas.utils._apply_data_scale"),
    Mirror::function("dascore.io.utils.step_from_interval"),
    Mirror::function("dascore.io.utils.stored_coord"),
    Mirror::function("dascore.io.utils.slice_dataset"),
    Mirror::function("dascore.io.utils.windows_to_slices"),
    Mirror::function("dascore.utils.misc._maybe_unpack"),
    Mirror::function("dascore.utils.time.to_exact_fraction"),
    Mirror::function("dascore.utils.time._seconds_to_ns"),
    Mirror::function("dascore.utils.time._float_to_timedelta64"),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::values::IntTy;

    #[test]
    fn scaled_into_exactly_its_buffer() {
        let int16 = CoordDType::native(DType::Int(IntTy::I16));
        let float32 = CoordDType::native(DType::Float(FloatTy::F32));
        let raw: Vec<u8> = [1i16, -2, 3].iter().flat_map(|x| x.to_ne_bytes()).collect();
        let mut out = vec![0u8; 12];
        scaled(&raw, &int16, &float32, 0.5, &mut out).unwrap();
        let got: Vec<f32> = out
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got, [0.5, -1.0, 1.5]);
        // a buffer of another size is declined, nothing written
        for len in [8, 16] {
            let mut other = vec![7u8; len];
            assert!(scaled(&raw, &int16, &float32, 0.5, &mut other).is_err());
            assert!(other.iter().all(|x| *x == 7));
        }
    }
}
