//! The document of a DASCore Arrow patch: its dims, shape and dtype, checked
//! as dascore checks them (`read_document`); and the coordinates and attrs it
//! states, made as dascore makes them (`document_meta`).

use std::collections::HashSet;
use std::sync::Arc;

use super::super::found::{Ctx, Field, Fields, Make, Payload, STORED_ORIGIN_ID};
use super::json;
use crate::coords::Coord;
use crate::coords::blank::Blank;
use crate::coords::build::{self, Step};
use crate::coords::exact_grid::ExactGrid;
use crate::coords::float_grid::FloatGrid;
use crate::coords::numeric::NumericCoord;
use crate::coords::run::Run;
use crate::coords::stored::{self, Ask, Decode};
use crate::coords::string::StringCoord;
use crate::coords::window::Window;
use crate::io::decline::{Decline, Result, declined, sizes};
use crate::io::value::Value;
use crate::manager::CoordManager;
use crate::manager::build::{Form, Input, get_coord_manager};
use crate::values::ids::Json;
use crate::values::{Column, CoordDType, DType, Num, NumTy, Store};

/// The key the document has in the schema's metadata.
pub const KEY: &str = "dascore:patch";

/// The widest text labels read, in characters: an array takes the width its
/// dtype states for each label, however short that is.
const WIDEST: usize = 1024;

/// What a patch's document states, its coordinates and attrs as JSON still.
pub struct Document {
    pub dims: Vec<String>,
    pub shape: Vec<u64>,
    coords: Json,
    attrs: Json,
    class: Option<String>,
}

impl Document {
    /// The document a text holds, of a patch whose data is a column of
    /// `dtype`.
    pub fn read(text: &str, dtype: &str) -> Result<Document> {
        let doc = json::read(text)?;
        let format = string(get(&doc, "format")?)?;
        if format.split_once('.') != Some(("dascore", "patch")) {
            return declined(format!("a document of the format {format}"));
        }
        let version = string(get(&doc, "version")?)?;
        if version.split('.').next() != Some("1") {
            return declined(format!("version {version} of DASCore's Arrow patch format"));
        }
        let dims = strings(get(&doc, "dims")?)?;
        let shape = lengths(get(&doc, "shape")?)?;
        let distinct = dims.iter().collect::<HashSet<_>>().len() == dims.len();
        let named = !dims.is_empty() && dims.iter().all(|d| !d.is_empty());
        if !distinct || !named || shape.len() != dims.len() {
            return declined("bad dims or shape");
        }
        let stated = string(get(&doc, "dtype")?)?;
        if stated != dtype {
            return declined(format!("data of dtype {stated} in a column of {dtype}"));
        }
        let class = match get(&doc, "attrs_class")? {
            Json::Null => None,
            tag => Some(string(tag)?.to_string()),
        };
        Ok(Document {
            dims,
            shape,
            coords: get(&doc, "coords")?.clone(),
            attrs: get(&doc, "attrs")?.clone(),
            class,
        })
    }

    /// The patch's coordinates, a dimension's labels on a grid where a snap
    /// asked for finds one.
    pub fn coords(&self, ctx: &mut Ctx<'_>) -> Result<CoordManager> {
        let mut inputs = vec![];
        for (name, stated) in object(&self.coords)? {
            let coord = match coord(stated, ctx)? {
                Coord::Numeric(c) if !c.evenly_sampled() && self.snaps(name, ctx) => {
                    snapped(name, &c, ctx)?
                }
                coord => coord,
            };
            let (dims, shape) = (strings(get(stated, "dims")?)?, coord.shape().to_vec());
            inputs.push(Input {
                name: name.clone(),
                form: Form::Nested { dims, shape },
                coord: Some(coord),
            });
        }
        if !(self.dims.iter()).all(|dim| inputs.iter().any(|i| i.name == *dim)) {
            return declined("a dimension with no coordinate");
        }
        let dims = Some(self.dims.clone());
        let coords = get_coord_manager(&inputs, dims, None, &[], ctx.limit)?;
        match coords.shape()? == sizes(&self.shape)? {
            true => Ok(coords),
            false => declined("coordinates that don't fit the shape"),
        }
    }

    fn snaps(&self, name: &String, ctx: &Ctx<'_>) -> bool {
        self.dims.contains(name) && ctx.snap.names(name)
    }

    /// The patch's attrs, with the origin id stored beside its own, as a
    /// DASDAE file's.
    pub fn attrs(&self) -> Result<Payload> {
        let stated = object(&self.attrs)?.iter();
        let fields = stated.map(|(name, x)| Ok((name.clone(), field(x)?)));
        let mut fields = Fields(fields.collect::<Result<_>>()?);
        if let Some(Field::Text(id)) = fields.get("origin_id").cloned()
            && !id.is_empty()
        {
            fields.set(STORED_ORIGIN_ID, Field::Text(id));
        }
        let (class, make) = match &self.class {
            None => ("PatchAttrs".into(), Make::Dict),
            Some(tag) => (tag.clone().into(), Make::FromDict),
        };
        Ok(Payload {
            class,
            make,
            fields,
            known: false,
        })
    }
}

/// What a value is declined with that is not the one asked for.
fn other<T>(than: &str) -> Result<T> {
    declined(format!(
        "a document with other than {than} where one belongs"
    ))
}

fn object(value: &Json) -> Result<&[(String, Json)]> {
    match value {
        Json::Dict(items) => Ok(items),
        _ => other("an object"),
    }
}

fn list(value: &Json) -> Result<&[Json]> {
    match value {
        Json::List(items) => Ok(items),
        _ => other("a list"),
    }
}

fn string(value: &Json) -> Result<&str> {
    match value {
        Json::Str(text) => Ok(text),
        _ => other("text"),
    }
}

/// A whole number of 64 bits.
fn whole(value: &Json) -> Result<i64> {
    match value {
        Json::Int(x) => i64::try_from(*x).or_else(|_| other("a number of 64 bits")),
        _ => other("a whole number"),
    }
}

fn strings(value: &Json) -> Result<Vec<String>> {
    let items = list(value)?.iter();
    items.map(|x| string(x).map(str::to_string)).collect()
}

fn lengths(value: &Json) -> Result<Vec<u64>> {
    let length = |x| u64::try_from(whole(x)?).or_else(|_| other("a length"));
    list(value)?.iter().map(length).collect()
}

/// The value an object holds under a name.
fn get<'a>(value: &'a Json, name: &str) -> Result<&'a Json> {
    let found = object(value)?.iter().find(|(n, _)| n == name);
    let found = found.map(|(_, value)| value);
    found.ok_or_else(|| Decline::new(format!("a document with no {name}")))
}

/// The values an object holds under `names`, which are all that it holds.
fn exactly<'a, const N: usize>(value: &'a Json, names: [&str; N]) -> Result<[&'a Json; N]> {
    if object(value)?.len() != N {
        return other("the terms of a run");
    }
    let mut out = [value; N];
    for (found, name) in out.iter_mut().zip(names) {
        *found = get(value, name)?;
    }
    Ok(out)
}

/// The tag of an object holding one value that JSON holds no other way, and
/// what it tags (`_TAGS`).
fn tagged(value: &Json) -> Option<(&str, &Json)> {
    match value {
        Json::Dict(items) => match &items[..] {
            [(tag, value)] => ["$float", "$scalar", "$array", "$quantity", "$unit"]
                .contains(&&**tag)
                .then_some((tag, value)),
            _ => None,
        },
        _ => None,
    }
}

/// A float, one that is not finite tagged.
fn float(value: &Json) -> Result<f64> {
    match (value, tagged(value)) {
        (Json::Float(x), _) => Ok(*x),
        (Json::Int(x), _) => Ok(*x as f64),
        (_, Some(("$float", Json::Str(text)))) => match &**text {
            "nan" => Ok(f64::NAN),
            "inf" => Ok(f64::INFINITY),
            "-inf" => Ok(f64::NEG_INFINITY),
            _ => other("a float"),
        },
        _ => other("a float"),
    }
}

/// A number: Python's, or numpy's where it is tagged with its dtype.
fn number(value: &Json) -> Result<Num> {
    match (value, tagged(value)) {
        (Json::Int(x), _) => Ok(Num::PyInt(*x)),
        (_, Some(("$scalar", stated))) => scalar(stated),
        _ => float(value).map(Num::PyFloat),
    }
}

fn optional(value: &Json) -> Result<Option<Num>> {
    match value {
        Json::Null => Ok(None),
        _ => number(value).map(Some),
    }
}

/// The number a `$scalar` holds.
fn scalar(stated: &Json) -> Result<Num> {
    let store = array(stated)?;
    match store.column().filter(|_| store.shape.is_empty()) {
        Some(column) => Ok(column.get(0)),
        None => other("one number"),
    }
}

/// The array a `$array` or a `$scalar` holds: its dtype and its values, in
/// a list an axis, as numpy makes it of them.
fn array(stated: &Json) -> Result<Store> {
    let [descr, values] = list(stated)? else {
        return other("a dtype and its values");
    };
    let descr = string(descr)?;
    let unread = || Decline::new(format!("labels of dtype {descr}"));
    let Some((dtype, false)) = DType::parse(descr) else {
        return Err(unread());
    };
    let (mut shape, mut values) = (vec![], vec![values]);
    while let Some(Json::List(first)) = values.first() {
        let mut within = vec![];
        for part in &values {
            let part = list(part)?;
            if part.len() != first.len() {
                return other("lists of one length");
            }
            within.extend(part);
        }
        shape.push(first.len());
        values = within;
    }
    if let DType::Str(width) = dtype {
        if width > WIDEST {
            return Err(unread());
        }
        let mut bytes = vec![];
        for value in values {
            let text = string(value)?;
            if text.chars().count() > width {
                return other("text as short as its dtype");
            }
            let points = text.chars().map(u32::from);
            let padded = points.chain(std::iter::repeat(0)).take(width);
            bytes.extend(padded.flat_map(u32::to_le_bytes));
        }
        return Ok(Store::new(dtype, false, shape, bytes));
    }
    let numbers = values.into_iter().map(|x| element(x, &dtype));
    let numbers = numbers.collect::<Result<Vec<_>>>()?;
    let column = Column::from_nums(&dtype, numbers).ok_or_else(unread)?;
    Ok(Store::from_column(&column, shape))
}

/// An array's element, a time as the count of its dtype's unit.
fn element(value: &Json, dtype: &DType) -> Result<Num> {
    Ok(match (dtype.num_ty(), value) {
        (Some(NumTy::Bool), Json::Bool(x)) => Num::Bool(*x),
        (Some(NumTy::Int(ty)), Json::Int(x)) if ty.holds(*x) => Num::Int(*x, ty),
        (Some(NumTy::Float(ty)), _) => Num::Float(ty.round(float(value)?), ty),
        (Some(NumTy::Time(ty)), _) => Num::Time(whole(value)?, ty),
        _ => return other("a value its dtype holds"),
    })
}

/// A coordinate (`json_to_coord`).
fn coord(stated: &Json, ctx: &mut Ctx<'_>) -> Result<Coord> {
    if let Ok(values) = get(stated, "values") {
        return match tagged(values) {
            Some(("$array", labels)) => {
                let labels = StringCoord::new(Arc::new(array(labels)?))?;
                Ok(Coord::Text(Arc::new(labels)))
            }
            _ => other("an array of text"),
        };
    }
    let dtype = string(get(stated, "dtype")?)?;
    let Some((dtype, big_endian)) = DType::parse(dtype) else {
        return declined(format!("a coordinate of dtype {dtype}"));
    };
    let units = match get(stated, "units")? {
        Json::Null => None,
        text => (ctx.units)(string(text)?)?,
    };
    let step = optional(get(stated, "step")?)?.map(Step::Num);
    let runs = list(get(stated, "runs")?)?.iter().map(run);
    let dtype = CoordDType { dtype, big_endian };
    let coord = build::from_runs(runs.collect::<Result<_>>()?, Some(dtype), units, step)?;
    Ok(Coord::from(coord))
}

/// A dimension's labels as every reader snaps those it stores.
fn snapped(name: &str, coord: &NumericCoord, ctx: &mut Ctx<'_>) -> Result<Coord> {
    let ask = Ask {
        snap: true,
        decode: Decode::Same,
        stated: None,
        count: None,
        units: coord.units.clone(),
        max_shift: ctx.max_shift,
        max_shift_text: ctx.max_shift_text.clone(),
        limit: ctx.limit,
    };
    let labels = coord.labels().ok().filter(|_| !coord.dtype.big_endian);
    let found = labels.and_then(|labels| stored::stored_coord(labels, &ask));
    let found = found.ok_or_else(|| Decline::new(format!("{name} labels to snap")))?;
    if let Some(kept) = found.kept {
        ctx.kept.push((name.into(), kept));
    }
    Ok(found.coord)
}

/// A run of a numeric coordinate: labels, a blank, or a grid, an exact one
/// where its step has a denominator.
fn run(stated: &Json) -> Result<Run> {
    if let Some(("$array", labels)) = tagged(stated) {
        return Ok(Run::Labels(Window::whole(Arc::new(array(labels)?))));
    }
    if get(stated, "shape").is_ok() {
        let [shape, start, stop] = exactly(stated, ["shape", "start", "stop"])?;
        let shape = sizes(&lengths(shape)?)?;
        return Ok(Run::Blank(Blank::new(
            shape,
            optional(start)?,
            optional(stop)?,
        )));
    }
    let names = [
        "origin",
        "step_num",
        "step_den",
        "count",
        "k0",
        "phase",
        "parent_count",
        "stride",
    ];
    let [origin, step, den, count, k0, phase, parent, stride] = exactly(stated, names)?;
    let (den, count, k0) = (whole(den)?, whole(count)?, whole(k0)?);
    if den > 0 {
        let origin = match origin {
            // an unsigned one may be past what is signed
            Json::Int(x) if u64::try_from(*x).is_ok() => *x,
            _ => whole(origin)?.into(),
        };
        let (step, phase) = (whole(step)?.into(), whole(phase)?.into());
        let grid = ExactGrid::new(origin, step, den.into(), count, k0.into(), phase)?;
        return Ok(Run::Exact(grid));
    }
    let parent = match parent {
        Json::Null => None,
        _ => Some(whole(parent)?),
    };
    let (origin, step) = (number(origin)?, number(step)?);
    let grid = FloatGrid::new(origin, step, count, k0, parent, whole(stride)?)?;
    Ok(Run::Float(grid))
}

/// An attr's value (`_decode`).
fn field(value: &Json) -> Result<Field> {
    Ok(match (value, tagged(value)) {
        (_, Some(("$scalar", stated))) => Field::Attr(Value::Number(scalar(stated)?), false),
        (_, Some(("$quantity", text))) => Field::Quantity(string(text)?.into()),
        (_, Some(("$unit", text))) => Field::Unit(string(text)?.into()),
        (_, Some(("$float", _))) | (Json::Float(_), _) => Field::Float(float(value)?),
        (Json::Null, _) => Field::None,
        (Json::Bool(x), _) => Field::Bool(*x),
        (Json::Int(x), _) => Field::Int(*x),
        (Json::Str(text), _) => Field::Text(text.clone()),
        (Json::List(_), _) => Field::List(strings(value)?),
        (Json::Dict(_), _) => return declined("an attr that is an array or an object"),
    })
}
