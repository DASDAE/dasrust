//! The native Silixa H5 kernels: version 1 (the `Acoustic` dataset), its
//! Carina netCDF-shell variant (version 2: root attrs, a `Fiber` dataset
//! and a `ChannelMap`) and its iDAS v2 variant (version 3:
//! `raw_das_data`), each as dascore's reader describes it
//! (`dascore.io.silixah5.utils`). The header states both grids; only a
//! Carina channel map with holes leaves distances as labels.

use super::found::{Constant, Ctx, Fields, Found, Make, Named, Patch, Payload, Then};
use super::header::{self, dayfirst, float_of, int_of, items, text_of};
use super::{Kernel, layout_of, read_numbers};
use crate::coords::build::Step;
use crate::coords::numeric::CoordDType;
use crate::coords::request::{self, Made, Request};
use crate::coords::stored::{self, Ask, Decode};
use crate::io::h5::{Attrs, Decline, Elem, File, Obj, Result, read};
use crate::io::readers::Mirror;
use crate::manager::build::{Form, Input, get_coord_manager};
use crate::manager::{Coord, CoordManager};
use crate::values::{Column, FloatTy, Num, TimeTy};

fn declined<T>(why: impl Into<String>) -> Result<T> {
    Err(Decline::new(why))
}

const ATTR_MAP: &[(&str, &str)] = &[
    ("GaugeLength", "gauge_length"),
    ("SamplingFrequency[Hz]", "sampling_frequency"),
    ("Fibre Length Multiplier", "fiber_length_multiplier"),
    ("Start Distance (m)", "start_distance"),
    ("Stop Distance (m)", "stop_distance"),
    ("Fibre Length per Metre", "fiber_length_per_metre"),
    ("GPSTimeStamp", "gps_timestamp"),
    ("CPUTimeStamp", "cpu_timestamp"),
    ("Tags", "tag"),
    ("PulseWidth[ns]", "pulse_width"),
    ("MeasureLength[m]", "measured_length"),
    ("StartPosition[m]", "start_position"),
    ("SpatialResolution[m]", "spatial_resolution"),
    ("SystemInfomation.OS.HostName", "interrogator.name"),
];

const CARINA_ATTR_MAP: &[(&str, &str)] = &[
    ("GaugeLength", "gauge_length"),
    ("SamplingFrequency[Hz]", "sampling_frequency"),
    ("Fibre Length Multiplier", "fiber_length_multiplier"),
    ("Start Distance (m)", "start_distance"),
    ("Stop Distance (m)", "stop_distance"),
    ("Fibre Length per Metre", "fiber_length_per_metre"),
    ("GPSTimeStamp", "gps_timestamp"),
    ("CPUTimeStamp", "cpu_timestamp"),
    ("PulseWidth[ns]", "pulse_width"),
    ("MeasureLength[m]", "measured_length"),
    ("StartPosition[m]", "start_position"),
    ("SpatialResolution[m]", "spatial_resolution"),
    ("SystemInfomation.OS.HostName", "interrogator.name"),
    ("StartTime", "start_time_us"),
    ("Samplerate", "sample_rate"),
];

const IDAS2_ATTR_MAP: &[(&str, &str)] = &[
    ("gauge_length_m", "gauge_length"),
    ("sampling_frequency_Hz", "sampling_frequency"),
    ("fibre_length_multiplier", "fiber_length_multiplier"),
    ("start_distance_m", "start_distance"),
    ("gps_time_stamp", "gps_timestamp"),
    ("cpu_time_stamp", "cpu_timestamp"),
    ("pulse_width_ns", "pulse_width"),
    ("spatial_resolution_m", "spatial_resolution"),
    ("host_name", "interrogator.name"),
];

const BLANKABLE: &[&str] = &["interrogator.name"];
const PULSE_WIDTH_UNITS: &str = "ns";
const CARINA_DATA: &str = "Fiber";
const CHANNEL_MAP: &str = "ChannelMap";
const IDAS2_DATA: &str = "raw_das_data";

/// A field's value as h5py gives it, unpacked as flagged.
fn value(fields: &Fields, name: &str) -> Result<crate::io::h5::Value> {
    fields
        .get(name)
        .and_then(header::value)
        .ok_or_else(|| Decline::new(format!("no {name}")))
}

fn float(fields: &Fields, name: &str) -> Result<f64> {
    float_of(&value(fields, name)?)
}

/// `drop_blank_attrs(attrs, ("interrogator.name",))`.
fn drop_blank(fields: &mut Fields) -> Result<()> {
    for name in BLANKABLE {
        let blank = match fields.get(name).and_then(header::value) {
            None => fields.get(name).is_some(),
            Some(v @ (crate::io::h5::Value::Text(_) | crate::io::h5::Value::Bytes(_))) => {
                text_of(&v)?.trim().is_empty()
            }
            Some(_) => false,
        };
        if blank {
            fields.remove(name);
        }
    }
    Ok(())
}

fn made(out: crate::coords::error::Result<Made>) -> Result<Made> {
    out.map_err(|e| Decline::new(e.to_string()))
}

fn manager(time: Made, distance: Made, limit: usize) -> Result<CoordManager> {
    let inputs: Vec<Input> = [("time", time), ("distance", distance)]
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
    get_coord_manager(&inputs, Some(dims), None, &[], limit)
        .map_err(|e| Decline::new(e.to_string()))
}

/// `_read_time_string`: a `DD/MM/YYYY` time with its " (UTC)" removed.
fn time_string(fields: &Fields, name: &str) -> Result<Option<i64>> {
    let text = text_of(&value(fields, name)?)?;
    dayfirst(&text.replace(" (UTC)", ""))
}

/// The coordinates of versions 1 and 3 (`_get_coords`).
fn grid_coords(fields: &Fields, shape: &[u64], ctx: &mut Ctx<'_>) -> Result<CoordManager> {
    let gps = time_string(fields, "gps_timestamp")?;
    let cpu = time_string(fields, "cpu_timestamp")?;
    let Some(start) = gps.or(cpu) else {
        return declined("no time stated");
    };
    let step = stored::step_from_rate(float(fields, "sampling_frequency")?)
        .ok_or_else(|| Decline::new("a rate Python refuses"))?;
    let [rows, columns] = shape[..] else {
        return declined("data that is not two-dimensional");
    };
    let time = made(request::get_coord(&Request {
        start: Some(Some(Num::Time(start, TimeTy::ns(false)))),
        step: Some(Some(step)),
        shape: Some(Some(vec![rows as usize])),
        limit: ctx.limit,
        ..Request::default()
    }))?;
    let multiplier = float(fields, "fiber_length_multiplier")?;
    let first = float(fields, "start_distance")?;
    let spacing = float(fields, "spatial_resolution")? * multiplier;
    let units = (ctx.units)("m")?;
    let distance = made(request::get_coord(&Request {
        start: Some(Some(Num::PyFloat(first))),
        step: Some(Some(Step::Num(Num::PyFloat(spacing)))),
        shape: Some(Some(vec![columns as usize])),
        units: Some(units),
        limit: ctx.limit,
        ..Request::default()
    }))?;
    manager(time, distance, ctx.limit)
}

/// The Carina variant's coordinates (`_get_carina_attrs_and_coords`).
fn carina_coords(
    file: &File,
    fields: &Fields,
    shape: &[u64],
    ctx: &mut Ctx<'_>,
) -> Result<CoordManager> {
    let [rows, columns] = shape[..] else {
        return declined("data that is not two-dimensional");
    };
    let start_us = int_of(&value(fields, "start_time_us")?)?;
    let rate = float(fields, "sample_rate")?;
    if !(rate.is_finite() && rate > 0.0) {
        return declined("an unusable sample rate");
    }
    let start = i64::try_from(start_us)
        .ok()
        .and_then(|us| us.checked_mul(1000))
        .ok_or_else(|| Decline::new("a start past range"))?;
    let step = stored::step_from_rate(rate).ok_or_else(|| Decline::new("a rate Python refuses"))?;
    let time = made(request::get_coord(&Request {
        start: Some(Some(Num::Time(start, TimeTy::ns(false)))),
        step: Some(Some(step)),
        shape: Some(Some(vec![rows as usize])),
        limit: ctx.limit,
        ..Request::default()
    }))?;
    let spacing = float(fields, "spatial_resolution")? * float(fields, "fiber_length_multiplier")?;
    let first = float(fields, "start_distance")?;
    let node = file
        .obj(&format!("/{CHANNEL_MAP}"))?
        .ok_or_else(|| Decline::new("no channel map"))?;
    if node.info().map(|i| i.shape.len()) != Some(1) {
        return declined("a channel map that is not one-dimensional");
    }
    let map = read_numbers(&node)?;
    let mut placed: Vec<(i128, usize)> = vec![];
    for i in 0..map.len() {
        let column = map
            .get(i)
            .int_value()
            .ok_or_else(|| Decline::new("a map of other numbers"))?;
        if column >= 0 {
            placed.push((column, i));
        }
    }
    placed.sort();
    let bijective = placed.len() as u64 == columns
        && placed.iter().enumerate().all(|(k, (c, _))| *c == k as i128);
    if placed.is_empty() || !bijective {
        return declined("a channel map dascore refuses");
    }
    let physical: Vec<usize> = placed.iter().map(|(_, p)| *p).collect();
    let units = (ctx.units)("m")?;
    let distance = if physical.windows(2).all(|w| w[1] == w[0] + 1) {
        made(request::get_coord(&Request {
            start: Some(Some(Num::Float(
                first + physical[0] as f64 * spacing,
                FloatTy::F64,
            ))),
            step: Some(Some(Step::Num(Num::PyFloat(spacing)))),
            shape: Some(Some(vec![columns as usize])),
            units: Some(units),
            limit: ctx.limit,
            ..Request::default()
        }))?
    } else {
        let values = Column::f64s(
            physical
                .iter()
                .map(|p| first + *p as f64 * spacing)
                .collect(),
        );
        let ask = Ask {
            snap: ctx.snap.names("distance"),
            decode: Decode::Same,
            stated: None,
            count: None,
            units,
            max_shift: ctx.max_shift,
            max_shift_text: ctx.max_shift_text.clone(),
            limit: ctx.limit,
        };
        let out = stored::stored_coord(&values, &ask)
            .ok_or_else(|| Decline::new("distances not read natively"))?;
        if let Some(kept) = out.kept {
            ctx.kept.push(("distance".into(), kept));
        }
        out.coord
    };
    manager(time, distance, ctx.limit)
}

/// Which variant a kernel reads.
#[derive(Clone, Copy, PartialEq)]
enum Variant {
    Acoustic,
    Carina,
    Idas2,
}

impl Variant {
    fn data(self) -> &'static str {
        match self {
            Variant::Acoustic => "Acoustic",
            Variant::Carina => CARINA_DATA,
            Variant::Idas2 => IDAS2_DATA,
        }
    }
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

fn mapped(attrs: &Attrs, map: &[(&str, &str)], unpack: bool) -> Result<Fields> {
    let names: Vec<&str> = if unpack {
        map.iter().map(|(n, _)| *n).collect()
    } else {
        vec![]
    };
    items(attrs, map, &names)
}

fn found(file: &File, ctx: &mut Ctx<'_>, variant: Variant) -> Result<Found> {
    let data = file
        .obj(&format!("/{}", variant.data()))?
        .ok_or_else(|| Decline::new("no data"))?;
    let shape = data
        .info()
        .ok_or_else(|| Decline::new("data is a group"))?
        .shape
        .clone();
    let mut fields = match variant {
        Variant::Acoustic => mapped(&data.attrs, ATTR_MAP, false)?,
        Variant::Idas2 => mapped(&data.attrs, IDAS2_ATTR_MAP, false)?,
        Variant::Carina => mapped(&file.root()?.attrs, CARINA_ATTR_MAP, true)?,
    };
    drop_blank(&mut fields)?;
    let coords = match variant {
        Variant::Carina => carina_coords(file, &fields, &shape, ctx)?,
        _ => grid_coords(&fields, &shape, ctx)?,
    };
    let then = vec![Then {
        name: "pulse_width",
        to: "s",
        from: PULSE_WIDTH_UNITS,
    }];
    Ok(Found {
        shared: fields,
        then,
        patches: vec![Patch {
            coords,
            dtype: dtype_of(&data)?.name(),
            attrs: Payload {
                class: ("dascore.io.silixah5.core", "SilixaPatchAttrs"),
                make: Make::Validate,
                fields: Fields::default(),
                known: true,
            },
            source: Named::Dataset(data.path.clone(), layout_of(&data)),
        }],
    })
}

/// A window of the dataset a key names, or of the variant's own.
fn keyed_read(
    file: &File,
    variant: Variant,
    key: &str,
    windows: &[(u64, u64)],
    dtype: &CoordDType,
    out: &mut [u8],
) -> Result<()> {
    let path = if key.is_empty() {
        format!("/{}", variant.data())
    } else {
        key.to_string()
    };
    let data = file
        .obj(&path)?
        .ok_or_else(|| Decline::new("no dataset at the key"))?;
    if dtype_of(&data)? != *dtype {
        return declined("data of another dtype");
    }
    let (ds, info) = data.dataset().ok_or_else(|| Decline::new("a group"))?;
    read::stored_window(file, ds, info, windows, out)
}

macro_rules! silixa_kernel {
    ($kind:ident, $static:ident, $name:literal, $version:literal, $variant:expr, $mirrors:ident) => {
        /// A Silixa H5 kernel.
        pub struct $kind;

        pub static $static: $kind = $kind;

        impl Kernel for $kind {
            fn name(&self) -> &'static str {
                $name
            }

            fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
                &[("Silixa_H5", $version)]
            }

            fn mirrors(&self) -> &'static [Mirror] {
                $mirrors
            }

            fn found(&self, file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
                found(file, ctx, $variant)
            }

            fn read(
                &self,
                file: &File,
                key: &str,
                windows: &[(u64, u64)],
                dtype: &CoordDType,
                out: &mut [u8],
            ) -> Result<()> {
                keyed_read(file, $variant, key, windows, dtype, out)
            }
        }
    };
}

silixa_kernel!(
    SilixaH5,
    SILIXA_H5,
    "silixa_h5",
    "1",
    Variant::Acoustic,
    V1_MIRRORS
);
silixa_kernel!(
    SilixaCarina,
    SILIXA_CARINA,
    "silixa_carina",
    "2",
    Variant::Carina,
    CARINA_MIRRORS
);
silixa_kernel!(
    SilixaIdas2,
    SILIXA_IDAS2,
    "silixa_idas2",
    "3",
    Variant::Idas2,
    IDAS2_MIRRORS
);

/// The dascore constants these kernels hold copies of.
pub const CONSTANTS: &[(&str, Constant)] = &[
    (
        "dascore.io.silixah5.utils._ATTR_MAP",
        Constant::Map(ATTR_MAP),
    ),
    (
        "dascore.io.silixah5.utils._CARINA_ATTR_MAP",
        Constant::Map(CARINA_ATTR_MAP),
    ),
    (
        "dascore.io.silixah5.utils._IDAS2_ATTR_MAP",
        Constant::Map(IDAS2_ATTR_MAP),
    ),
    (
        "dascore.io.silixah5.utils._BLANKABLE_ATTRS",
        Constant::Names(BLANKABLE),
    ),
    (
        "dascore.io.silixah5.utils._PULSE_WIDTH_UNITS",
        Constant::Names(&[PULSE_WIDTH_UNITS]),
    ),
    (
        "dascore.io.silixah5.utils._CARINA_DATA_NAME",
        Constant::Names(&[CARINA_DATA]),
    ),
    (
        "dascore.io.silixah5.utils._CARINA_CHANNEL_MAP",
        Constant::Names(&[CHANNEL_MAP]),
    ),
    (
        "dascore.io.silixah5.utils._IDAS2_DATA_NAME",
        Constant::Names(&[IDAS2_DATA]),
    ),
];

macro_rules! mirrors {
    ($name:ident, $($extra:expr),* $(,)?) => {
        /// The dascore definitions a Silixa kernel stands for.
        pub const $name: &[Mirror] = &[
            Mirror::attr("_prepare_read", "dascore.io.core.FiberIO._prepare_read"),
            Mirror::attr(
                "_prepare_array_reader",
                "dascore.io.core.FiberIO._prepare_array_reader",
            ),
            Mirror::attr("scan", "dascore.io.core.FiberIO.scan"),
            Mirror::attr("read", "dascore.io.core.FiberIO.read"),
            Mirror::attr(
                "get_metadata",
                "dascore.io.silixah5.core.SilixaH5V1.get_metadata",
            ),
            Mirror::attr("read_array", "dascore.io.core.H5ArrayMixin.read_array"),
            Mirror::attr("_dataset_meta", "dascore.io.core.H5ArrayMixin._dataset_meta"),
            Mirror::function("dascore.io.core._dataset_source"),
            Mirror::function("dascore.io.silixah5.utils._validate_attrs"),
            Mirror::function("dascore.io.utils.drop_blank_attrs"),
            Mirror::function("dascore.io.utils.step_from_rate"),
            Mirror::function("dascore.io.utils.slice_dataset"),
            Mirror::function("dascore.io.utils.windows_to_slices"),
            Mirror::function("dascore.utils.misc.maybe_get_items"),
            Mirror::function("dascore.utils.time.to_exact_fraction"),
            Mirror::function("dascore.utils.time._float_to_timedelta64"),
            $($extra),*
        ];
    };
}

mirrors!(
    V1_MIRRORS,
    Mirror::attr("_attr_getter", "dascore.io.silixah5.utils._get_attr"),
    Mirror::function("dascore.io.silixah5.utils._get_attr_dict"),
    Mirror::function("dascore.io.silixah5.utils._get_coords"),
    Mirror::function("dascore.io.silixah5.utils._get_time_coord"),
    Mirror::function("dascore.io.silixah5.utils._get_distance_coord"),
    Mirror::function("dascore.io.silixah5.utils._read_time_string"),
    Mirror::function("dascore.utils.time._pandas_timestamp"),
);
mirrors!(
    CARINA_MIRRORS,
    Mirror::attr("_attr_getter", "dascore.io.silixah5.utils._get_carina_attr"),
    Mirror::function("dascore.io.silixah5.utils._get_carina_attrs_and_coords"),
    Mirror::function("dascore.io.silixah5.utils._get_carina_time_coord"),
    Mirror::function("dascore.io.silixah5.utils._get_carina_distance_coord"),
    Mirror::function("dascore.io.utils.stored_coord"),
    Mirror::function("dascore.utils.misc._maybe_unpack"),
);
mirrors!(
    IDAS2_MIRRORS,
    Mirror::attr("_attr_getter", "dascore.io.silixah5.utils._get_idas2_attr"),
    Mirror::function("dascore.io.silixah5.utils._get_attr_dict"),
    Mirror::function("dascore.io.silixah5.utils._get_coords"),
    Mirror::function("dascore.io.silixah5.utils._get_time_coord"),
    Mirror::function("dascore.io.silixah5.utils._get_distance_coord"),
    Mirror::function("dascore.io.silixah5.utils._read_time_string"),
    Mirror::function("dascore.utils.time._pandas_timestamp"),
);
