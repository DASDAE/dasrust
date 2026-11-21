//! What a `get_coord`, `new`, `update` or `update_limits` call asks for,
//! and the coordinate it gives: dascore's dispatch, over arguments the edge
//! has converted (units to their strings, quantities to magnitudes, text to
//! `<U` arrays, other coordinates to engine ones).

use std::sync::Arc;

use crate::coords::build::{self, Range, Snap, Step};
use crate::coords::error::{Arg, Error, Kind, Result};
use crate::coords::index::{self, Slice};
use crate::coords::numeric::{CoordDType, NumericCoord};
use crate::coords::run::Run;
use crate::coords::string::StringCoord;
use crate::coords::{change, concat};
use crate::values::{DType, Num, NumTy, Store, TimeTy};

/// A coordinate of either class.
#[derive(Clone)]
pub enum Made {
    Numeric(Arc<NumericCoord>),
    Text(Arc<StringCoord>),
}

impl std::fmt::Debug for Made {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Made::Numeric(c) => c.fmt(f),
            Made::Text(t) => write!(f, "StringCoord{:?}", t.shape()),
        }
    }
}

impl From<NumericCoord> for Made {
    fn from(coord: NumericCoord) -> Made {
        Made::Numeric(Arc::new(coord))
    }
}

impl From<Arc<NumericCoord>> for Made {
    fn from(coord: Arc<NumericCoord>) -> Made {
        Made::Numeric(coord)
    }
}

/// What `data=` or `values=` held.
#[derive(Clone)]
pub enum Held {
    /// An int: a blank of that length.
    Length(usize),
    /// A coordinate, which is the answer itself.
    Coord(Made),
    /// An array: text labels make a string coordinate, numbers a numeric one.
    Labels(Arc<Store>),
}

/// `data=` or `values=`, with the units of the quantity it was, if any.
#[derive(Clone)]
pub struct Data {
    pub held: Held,
    pub units: Option<Arc<str>>,
}

/// One input of `concat_coords`.
#[derive(Clone)]
pub enum Item {
    Coord(Made),
    /// Not a coordinate: the repr of its type.
    Other(String),
}

/// An argument: absent (None), given as None (`Some(None)`), or given.
pub type Given<T> = Option<Option<T>>;

fn value<T: Clone>(given: &Given<T>) -> Option<T> {
    given.clone().flatten()
}

/// `get_coord`'s keyword arguments; `new` lays them over what a
/// coordinate states.
#[derive(Clone, Default)]
pub struct Request {
    pub data: Given<Data>,
    pub values: Given<Data>,
    pub start: Given<Num>,
    pub min: Given<Num>,
    pub stop: Given<Num>,
    pub max: Given<Num>,
    pub step: Given<Step>,
    pub units: Given<Arc<str>>,
    pub shape: Given<Vec<usize>>,
    pub dtype: Given<CoordDType>,
    pub segments: Given<Vec<Item>>,
    pub runs: Given<Vec<Run>>,
    pub snap: Given<bool>,
    /// `max_index_runs`.
    pub limit: usize,
    /// Whether the units given name the coordinate's own (`units_match`).
    pub same_units: bool,
    /// Why a bound given (start, stop, min or max) is no number, raised
    /// only where get_coord reads the bounds.
    pub unread: Option<Error>,
}

impl Request {
    /// These arguments over `base`'s: each one given here wins.
    fn over(&self, base: &Request) -> Request {
        fn pick<T: Clone>(a: &Given<T>, b: &Given<T>) -> Given<T> {
            a.clone().or_else(|| b.clone())
        }
        Request {
            data: pick(&self.data, &base.data),
            values: pick(&self.values, &base.values),
            start: pick(&self.start, &base.start),
            min: pick(&self.min, &base.min),
            stop: pick(&self.stop, &base.stop),
            max: pick(&self.max, &base.max),
            step: pick(&self.step, &base.step),
            units: pick(&self.units, &base.units),
            shape: pick(&self.shape, &base.shape),
            dtype: pick(&self.dtype, &base.dtype),
            segments: pick(&self.segments, &base.segments),
            runs: pick(&self.runs, &base.runs),
            snap: pick(&self.snap, &base.snap),
            limit: self.limit,
            same_units: self.same_units,
            unread: self.unread.clone().or_else(|| base.unread.clone()),
        }
    }

    /// The bounds, refused where one given is no number.
    fn bounds(&self) -> Result<(Option<Num>, Option<Num>)> {
        if let Some(e) = &self.unread {
            return Err(e.clone());
        }
        Ok((value(&self.start), value(&self.stop)))
    }

    /// The bounds, start and stop standing in for missing min and max.
    fn limits(&self) -> Result<(Option<Num>, Option<Num>)> {
        let (start, stop) = self.bounds()?;
        Ok((start.or(value(&self.min)), stop.or(value(&self.max))))
    }

    /// The names given, in get_coord's order.
    fn given(&self) -> Vec<&'static str> {
        let flags = [
            ("data", self.data.is_some()),
            ("values", self.values.is_some()),
            ("start", self.start.is_some()),
            ("min", self.min.is_some()),
            ("stop", self.stop.is_some()),
            ("max", self.max.is_some()),
            ("step", self.step.is_some()),
            ("units", self.units.is_some()),
            ("shape", self.shape.is_some()),
            ("dtype", self.dtype.is_some()),
            ("segments", self.segments.is_some()),
            ("runs", self.runs.is_some()),
            ("snap", self.snap.is_some()),
        ];
        flags.iter().filter(|(_, x)| *x).map(|(n, _)| *n).collect()
    }
}

/// A step that states something: a fraction, or a number that is not null.
fn stated(step: &Given<Step>) -> Option<Step> {
    value(step).filter(|s| !matches!(s, Step::Num(n) if n.is_null()))
}

/// `get_coord`.
pub fn get_coord(req: &Request) -> Result<Made> {
    let units = value(&req.units);
    if let Some(items) = value(&req.segments) {
        return segmented(req, items);
    }
    let (dtype, step) = (value(&req.dtype), value(&req.step));
    if let Some(runs) = value(&req.runs) {
        return build::from_runs(runs, dtype, units, step).map(Made::from);
    }
    if value(&req.data).is_some() && value(&req.values).is_some() {
        return Err(Error::coord(
            "Cannot specify both data and values. Use only data.",
        ));
    }
    let data = value(&req.data).or_else(|| value(&req.values));
    let Some(data) = data else {
        if let Some(shape) = value(&req.shape) {
            let (start, stop) = req.bounds()?;
            let range = Range::new(start, stop, step, None);
            return build::from_shape(shape, range, units, dtype).map(Made::from);
        }
        let (start, stop) = req.limits()?;
        if start.is_none() || stop.is_none() || step.is_none() {
            let msg = "When data is not defined, start, stop, and step must be.";
            return Err(Error::coord(msg));
        }
        let range = Range::new(start, stop, step, None);
        return build::range_coord(&range, units, None).map(Made::from);
    };
    let units = units.or(data.units);
    match data.held {
        Held::Length(n) => {
            let (start, stop) = req.limits()?;
            NumericCoord::blank(vec![n], start, stop, step, units, dtype).map(Made::from)
        }
        Held::Coord(made) => Ok(made),
        Held::Labels(store) if matches!(store.dtype, DType::Str(_)) => {
            if units.is_some() {
                return Err(string_refusal("unit conversion"));
            }
            if stated(&req.step).is_some() {
                return Err(string_refusal("range operations"));
            }
            Ok(Made::Text(Arc::new(StringCoord::new(store)?)))
        }
        Held::Labels(store) => {
            let snap = if value(&req.snap) == Some(true) {
                Snap::Released
            } else {
                Snap::Exact
            };
            build::from_data(store, step, snap, units, dtype, req.limit).map(Made::from)
        }
    }
}

fn string_refusal(operation: &str) -> Error {
    Error::coord(format!("String coordinates do not support {operation}."))
}

/// `get_coord(segments=...)`: their concatenation, refused where a stated
/// step contradicts a segment's.
fn segmented(req: &Request, items: Vec<Item>) -> Result<Made> {
    let values = [&req.data, &req.values].map(|x| value(x).is_some());
    let bounds = [&req.start, &req.min, &req.stop, &req.max].map(|x| value(x).is_some());
    if values.iter().chain(&bounds).any(|x| *x) {
        let msg = "segments cannot be combined with other coordinate value inputs.";
        return Err(Error::coord(msg));
    }
    let out = concat_items(items)?;
    let Some(Step::Num(step)) = stated(&req.step) else {
        return Ok(out.into());
    };
    let mut steps: Vec<Num> = vec![];
    for part in out.segments()? {
        if let Some(s) = part.step.filter(|s| !s.is_null()) {
            if !steps.iter().any(|x| x.num_eq(s.abs())) {
                steps.push(s.abs());
            }
        }
    }
    if steps.iter().any(|s| !s.num_eq(step.abs())) {
        let template = "step {} contradicts the segments' steps {}.";
        return Err(Error::new(
            Kind::Coord,
            template,
            vec![Arg::Num(step), Arg::NumSet(steps)],
        ));
    }
    Ok(out.into())
}

/// `concat_coords` of what the edge made of its inputs, which already
/// carry the units asked for: degenerate ones are skipped, and anything
/// else not numeric is refused, in order.
pub fn concat_items(items: Vec<Item>) -> Result<Arc<NumericCoord>> {
    let mut parts = vec![];
    for item in items {
        match item {
            Item::Other(kind) => {
                let template = "concat_coords requires coordinates, got {}.";
                return Err(Error::new(Kind::Coord, template, vec![Arg::Str(kind)]));
            }
            Item::Coord(Made::Numeric(c)) if c.degenerate() => {}
            Item::Coord(Made::Text(c)) if c.degenerate() => {}
            Item::Coord(Made::Text(_)) => {
                let msg = "concat_coords only supports numeric, monotonic coordinates, got <class 'dascore.core.coords.CoordString'>.";
                return Err(Error::coord(msg));
            }
            Item::Coord(Made::Numeric(c)) => parts.push(c),
        }
    }
    concat::concat(&parts)
}

/// `NumericCoord.new(**kwargs)`: the coordinate rebuilt from what it
/// states with `kw` laid over it; its runs are kept unless the labels change.
pub fn new(coord: &Arc<NumericCoord>, kw: &Request) -> Result<Made> {
    let units = match &kw.units {
        Some(given) => given.clone(),
        None => coord.units.clone(),
    };
    let base = Request {
        units: Some(units.clone()),
        limit: kw.limit,
        ..Request::default()
    };
    if kw.data.is_some() || kw.values.is_some() {
        let data = kw.data.clone().or_else(|| kw.values.clone());
        let ask = Request {
            data,
            step: kw.step,
            ..base
        };
        return get_coord(&ask);
    }
    if kw.segments.is_some() {
        let ask = Request {
            segments: kw.segments.clone(),
            ..base
        };
        return get_coord(&ask);
    }
    let mut kw = kw.clone();
    if matches!(&kw.dtype, Some(Some(d)) if *d == coord.dtype) {
        kw.dtype = None;
    }
    match kw.given()[..] {
        [] => return Ok(coord.clone().into()),
        ["units"] if kw.same_units => return Ok(coord.clone().into()),
        ["units"] => return change::with_units(coord, units).map(Made::from),
        _ => {}
    }
    let mut info = base;
    if let Some(blank) = coord.blank_run() {
        info.shape = Some(Some(coord.shape.clone()));
        info.dtype = Some(Some(coord.dtype.clone()));
        info.start = Some(blank.start);
        info.stop = Some(blank.stop);
        info.step = Some(coord.fraction_step.or(coord.step.map(Step::Num)));
        return get_coord(&kw.over(&info));
    }
    if !coord.evenly_sampled() {
        let values = coord.labels()?;
        let store = index::stored_shaped(values, &coord.dtype, coord.shape.clone());
        info.data = Some(Some(Data {
            held: Held::Labels(Arc::new(store)),
            units: None,
        }));
        return get_coord(&kw.over(&info));
    }
    let grid = coord
        .grid()
        .expect("an evenly sampled coordinate is one grid");
    let n = coord.len()? as i64;
    let ends = grid.grid_labels(&[0, n], coord.num_dtype())?;
    info.start = Some(Some(ends.get(0)));
    info.stop = Some(Some(ends.get(1)));
    info.step = Some(coord.step.map(Step::Num));
    if kw.stop.is_none() && kw.step.is_none() {
        info.shape = Some(Some(coord.shape.clone()));
    }
    let terms = match grid {
        Run::Exact(g) => Some(g.terms(coord.num_dtype())?),
        _ => None,
    };
    let spec = kw.over(&info);
    let (Some(terms), None) = (terms, &kw.step) else {
        return get_coord(&spec);
    };
    let range = Range {
        start: value(&spec.start),
        stop: value(&spec.stop),
        step: value(&spec.step),
        shape: value(&spec.shape),
        terms: Some(terms),
    };
    let kind = coord.is_time().then(|| coord.dtype.clone());
    build::grid_coord(range, value(&spec.units), kind).map(Made::from)
}

/// `update_limits(min, max, step, **kwargs)`, its bounds in the
/// coordinate's kind: a blank takes only a new step.
pub fn update_limits(
    coord: &Arc<NumericCoord>,
    min: Option<Num>,
    max: Option<Num>,
    step: Option<Step>,
    kw: &Request,
) -> Result<Made> {
    if coord.is_blank() {
        let mut kw = kw.clone();
        if step.is_some() {
            kw.step = Some(step);
        }
        return new(coord, &kw);
    }
    let out = change::update_limits(coord, min, max, step)?;
    if kw.given().is_empty() {
        return Ok(out.into());
    }
    new(&out, kw)
}

/// `update(**kwargs)`, where `changed` holds the arguments the edge found
/// to differ from the coordinate (`all_close` against its dump): a blank
/// goes to `new` with them all. Units are converted afterwards, by the edge.
pub fn update(coord: &Arc<NumericCoord>, all: &Request, changed: &Request) -> Result<Made> {
    if coord.is_blank() {
        return new(coord, all);
    }
    let mut fields = changed.clone();
    let units = fields.units.take().flatten();
    fields.dtype = None;
    if fields.given().is_empty() {
        return Ok(coord.clone().into());
    }
    // the limits update even with nothing left once the values are taken
    let values = fields.values.take().flatten();
    let (min, max, step) = (
        fields.min.take().flatten(),
        fields.max.take().flatten(),
        fields.step.take().flatten(),
    );
    let out = update_limits(coord, min, max, step, &fields)?;
    let Some(values) = values else {
        return Ok(out);
    };
    let ask = Request {
        data: Some(Some(values)),
        units: Some(units.or_else(|| coord.units.clone())),
        limit: changed.limit,
        ..Request::default()
    };
    get_coord(&ask)
}

/// How `sort` reorders the data.
pub enum Sorted {
    /// Not at all: `slice(None)`.
    Same,
    /// Backwards: `slice(None, None, -1)`.
    Reversed,
    /// By numpy's argsort, which the edge gave.
    Argsort,
}

/// `sort(reverse)`; unordered labels come sorted from the edge, which
/// keeps numpy's (unstable) argsort.
pub fn sort(
    coord: &Arc<NumericCoord>,
    reverse: bool,
    sorted: Option<Arc<Store>>,
    limit: usize,
) -> Result<(Arc<NumericCoord>, Sorted)> {
    if coord.is_blank() {
        return Ok((coord.clone(), Sorted::Same));
    }
    let direction = coord.direction()?;
    if direction != 0 {
        if (direction < 0) == reverse {
            return Ok((coord.clone(), Sorted::Same));
        }
        let back = Slice {
            start: None,
            stop: None,
            step: Some(-1),
        };
        return Ok((index::sliced(coord, back)?, Sorted::Reversed));
    }
    let store = sorted.ok_or_else(|| Error::assertion("unordered labels sort at the edge"))?;
    let out = build::from_data(store, None, Snap::Exact, coord.units.clone(), None, limit)?;
    Ok((out, Sorted::Argsort))
}

/// What a `CoordSummary` states, for `to_coord`.
pub struct Summary {
    pub range_like: bool,
    pub min: Num,
    pub max: Num,
    pub step: Option<Num>,
    pub dtype: Option<DType>,
    pub len: Option<usize>,
    /// `step_numerator`, `step_denominator`, `origin_offset`.
    pub terms: Option<(i128, Option<i128>, Option<i128>)>,
    pub units: Option<Arc<str>>,
}

/// `CoordSummary.to_coord`: the evenly sampled coordinate a summary states.
pub fn summary_coord(s: &Summary) -> Result<Arc<NumericCoord>> {
    if !s.range_like {
        let msg = "Cannot convert summary which is not evenly sampled to coord.";
        return Err(Error::coord(msg));
    }
    if let Some((num, den, offset)) = s.terms {
        let Some(len) = s.len else {
            let msg = "An exact grid summary needs its length to rebuild a coord.";
            return Err(Error::coord(msg));
        };
        let terms = (
            num,
            den.filter(|d| *d != 0).unwrap_or(1),
            offset.unwrap_or(0),
        );
        let range = Range {
            start: Some(if num >= 0 { s.min } else { s.max }),
            shape: Some(vec![len]),
            terms: Some(terms),
            ..Range::default()
        };
        return build::grid_coord(range, s.units.clone(), None).map(Arc::new);
    }
    let mut step = s
        .step
        .ok_or_else(|| Error::assertion("a range-like summary has a step"))?;
    let (mut start, mut stop) = (s.min, (s.max + step)?);
    if step.lt(step.zero()) {
        (start, stop) = (s.max, (s.min + step)?);
    }
    if let Some(DType::Time(t)) = s.dtype {
        (start, stop) = (start.cast(NumTy::Time(t)), stop.cast(NumTy::Time(t)));
        step = step.cast(NumTy::Time(TimeTy { delta: true, ..t }));
    }
    let range = Range::new(Some(start), Some(stop), Some(Step::Num(step)), None);
    build::range_coord(&range, s.units.clone(), None).map(Arc::new)
}

/// How `reduce_coord` reduces a dimension.
pub enum Reduce {
    /// "empty": a blank of length one, unless the coordinate has that length.
    Empty,
    /// "squeeze": no coordinate.
    Squeeze,
    /// An aggregation: the labels the edge reduced.
    Values(Arc<Store>),
}

/// `reduce_coord(dim_reduce)`.
pub fn reduce(coord: &Arc<NumericCoord>, how: Reduce, limit: usize) -> Result<Option<Made>> {
    match how {
        Reduce::Squeeze => Ok(None),
        Reduce::Empty if coord.len()? == 1 => Ok(Some(coord.clone().into())),
        Reduce::Empty => {
            let (units, dtype) = (coord.units.clone(), Some(coord.dtype.clone()));
            let out = build::from_shape(vec![1], Range::default(), units, dtype)?;
            Ok(Some(out.into()))
        }
        Reduce::Values(store) => {
            let held = Held::Labels(store);
            let ask = Request {
                values: Some(Some(Data { held, units: None })),
                limit,
                ..Request::default()
            };
            update(coord, &ask, &ask).map(Some)
        }
    }
}

/// `reduce_coord(dim_reduce)` of a string coordinate.
pub fn reduce_text(coord: &Arc<StringCoord>, how: Reduce, limit: usize) -> Result<Option<Made>> {
    match how {
        Reduce::Squeeze => Ok(None),
        Reduce::Empty if coord.shape().first() == Some(&1) => Ok(Some(Made::Text(coord.clone()))),
        Reduce::Empty => {
            let dtype = CoordDType {
                dtype: coord.store.dtype.clone(),
                big_endian: coord.store.big_endian,
            };
            let out = build::from_shape(vec![1], Range::default(), None, Some(dtype))?;
            Ok(Some(out.into()))
        }
        Reduce::Values(store) => {
            let held = Held::Labels(store);
            let ask = Request {
                data: Some(Some(Data { held, units: None })),
                limit,
                ..Request::default()
            };
            get_coord(&ask).map(Some)
        }
    }
}
