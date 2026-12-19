//! What a `get_coord`, `new`, `update` or `update_limits` call asks for,
//! and the coordinate it gives: dascore's dispatch, over arguments the edge
//! has converted (units to their strings, quantities to magnitudes, text to
//! `<U` arrays, other coordinates to engine ones).

use std::sync::Arc;

use crate::coords::build::{self, Range, Snap, Step};
use crate::coords::float_grid::FloatTerms;
use crate::coords::index::{self, Slice};
use crate::coords::numeric::NumericCoord;
use crate::coords::run::Run;
use crate::coords::string::StringCoord;
use crate::coords::{Coord, change, concat};
use crate::error::{Arg, Error, Kind, Result};
use crate::values::{CoordDType, DType, Frac, Num, NumTy, Store, TimeTy};

/// What `data=` or `values=` held.
#[derive(Clone)]
pub enum Held {
    /// An int: a blank of that length.
    Length(usize),
    /// A coordinate, which is the answer itself.
    Coord(Coord),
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
    Coord(Coord),
    /// Not a coordinate: the repr of its type.
    Other(String),
}

/// The inputs of `concat_coords`, and whether the numeric ones it joins
/// have one units: dascore compares the quantities it holds for them,
/// which the edge reads.
#[derive(Clone)]
pub struct Items {
    pub items: Vec<Item>,
    pub same_units: bool,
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
    pub segments: Given<Items>,
    pub runs: Given<Vec<Run>>,
    pub snap: Given<bool>,
    /// `max_index_runs`.
    pub limit: usize,
    /// Whether the units given name the coordinate's own (`units_match`).
    pub same_units: bool,
    /// The arguments given that the edge could not convert, each with why;
    /// the error is raised only where dispatch reads the argument.
    pub unread: Vec<(&'static str, Error)>,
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
            unread: self
                .unread
                .iter()
                .chain(base.unread.iter().filter(|(n, _)| !self.is_unread(n)))
                .cloned()
                .collect(),
        }
    }

    fn is_unread(&self, name: &str) -> bool {
        self.unread.iter().any(|(n, _)| *n == name)
    }

    /// An argument as dispatch reads it: its value, or why the edge could
    /// not convert it.
    pub fn get<T: Clone>(&self, name: &str, field: &Given<T>) -> Result<Option<T>> {
        match self.unread.iter().find(|(n, _)| *n == name) {
            Some((_, e)) => Err(e.clone()),
            None => Ok(value(field)),
        }
    }

    /// Whether an argument states something: a value, or one that failed.
    fn states<T: Clone>(&self, name: &str, field: &Given<T>) -> bool {
        value(field).is_some() || self.is_unread(name)
    }

    /// The bounds start and stop.
    fn bounds(&self) -> Result<(Option<Num>, Option<Num>)> {
        Ok((
            self.get("start", &self.start)?,
            self.get("stop", &self.stop)?,
        ))
    }

    /// The bounds, min and max read only where start and stop are missing.
    fn limits(&self) -> Result<(Option<Num>, Option<Num>)> {
        let (start, stop) = self.bounds()?;
        let start = match start {
            Some(s) => Some(s),
            None => self.get("min", &self.min)?,
        };
        let stop = match stop {
            Some(s) => Some(s),
            None => self.get("max", &self.max)?,
        };
        Ok((start, stop))
    }

    /// The step, read.
    fn step(&self) -> Result<Option<Step>> {
        self.get("step", &self.step)
    }

    /// The dtype, read.
    fn dtype(&self) -> Result<Option<CoordDType>> {
        self.get("dtype", &self.dtype)
    }

    /// The units, read.
    fn units(&self) -> Result<Option<Arc<str>>> {
        self.get("units", &self.units)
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
fn stated(step: Option<Step>) -> Option<Step> {
    step.filter(|s| !matches!(s, Step::Num(n) if n.is_null()))
}

/// `get_coord`. Each branch reads only the arguments it uses.
pub fn get_coord(req: &Request) -> Result<Coord> {
    if let Some(items) = req.get("segments", &req.segments)? {
        return segmented(req, items);
    }
    if let Some(runs) = req.get("runs", &req.runs)? {
        return build::from_runs(runs, req.dtype()?, req.units()?, req.step()?).map(Coord::from);
    }
    if req.states("data", &req.data) && req.states("values", &req.values) {
        return Err(Error::coord(
            "Cannot specify both data and values. Use only data.",
        ));
    }
    let data = match req.get("data", &req.data)? {
        Some(d) => Some(d),
        None => req.get("values", &req.values)?,
    };
    let Some(data) = data else {
        if let Some(shape) = req.get("shape", &req.shape)? {
            let (start, stop) = req.bounds()?;
            let range = Range::new(start, stop, req.step()?, None);
            return build::from_shape(shape, range, req.units()?, req.dtype()?).map(Coord::from);
        }
        let (start, stop) = req.limits()?;
        let step = req.step()?;
        if start.is_none() || stop.is_none() || step.is_none() {
            let msg = "When data is not defined, start, stop, and step must be.";
            return Err(Error::coord(msg));
        }
        let range = Range::new(start, stop, step, None);
        return build::range_coord(&range, req.units()?, None).map(Coord::from);
    };
    if let Held::Coord(made) = data.held {
        return Ok(made);
    }
    let units = req.units()?.or(data.units);
    match data.held {
        Held::Length(n) => {
            let (start, stop) = req.limits()?;
            NumericCoord::blank(vec![n], start, stop, req.step()?, units, req.dtype()?)
                .map(Coord::from)
        }
        Held::Coord(_) => unreachable!("a coordinate is returned above"),
        Held::Labels(store) if matches!(store.dtype, DType::Str(_)) => {
            if units.is_some() {
                return Err(string_refusal("unit conversion"));
            }
            if stated(req.step()?).is_some() {
                return Err(string_refusal("range operations"));
            }
            Ok(Coord::Text(Arc::new(StringCoord::new(store)?)))
        }
        Held::Labels(store) => {
            let snap = if req.get("snap", &req.snap)? == Some(true) {
                Snap::Released
            } else {
                Snap::Exact
            };
            // data of no values, which is a blank, takes the dtype
            let dtype = match build::valueless(&store) {
                true => req.dtype()?,
                false => None,
            };
            build::from_data(store, req.step()?, snap, units, dtype, req.limit).map(Coord::from)
        }
    }
}

fn string_refusal(operation: &str) -> Error {
    Error::coord(format!("String coordinates do not support {operation}."))
}

/// `get_coord(segments=...)`: their concatenation, refused where a stated
/// step contradicts a segment's.
fn segmented(req: &Request, items: Items) -> Result<Coord> {
    let values = [("data", &req.data), ("values", &req.values)].map(|(n, x)| req.states(n, x));
    let bounds = [
        ("start", &req.start),
        ("min", &req.min),
        ("stop", &req.stop),
        ("max", &req.max),
    ]
    .map(|(n, x)| req.states(n, x));
    if values.iter().chain(&bounds).any(|x| *x) {
        let msg = "segments cannot be combined with other coordinate value inputs.";
        return Err(Error::coord(msg));
    }
    let out = concat_items(items)?;
    let given = stated(req.step()?);
    if let Some(Step::Pair(..)) = given {
        let msg = "bad operand type for abs(): 'tuple'";
        return Err(Error::new(Kind::Type, msg, vec![]));
    }
    if let Some(Step::Frac(f)) = given {
        return fraction_contradicts(out, f);
    }
    let Some(Step::Num(step)) = given else {
        return Ok(out.into());
    };
    let steps = segment_steps(&out)?;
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

/// The segments' distinct steps, as magnitudes.
fn segment_steps(out: &NumericCoord) -> Result<Vec<Num>> {
    let mut steps: Vec<Num> = vec![];
    for part in out.segments()? {
        if let Some(s) = part.step.filter(|s| !s.is_null())
            && !steps.iter().any(|x| x.num_eq(s.abs()))
        {
            steps.push(s.abs());
        }
    }
    Ok(steps)
}

/// A `Fraction` step against the segments' steps, compared as Python
/// compares a fraction with a number.
fn fraction_contradicts(out: Arc<NumericCoord>, f: Frac) -> Result<Coord> {
    let f = Frac::new(f.num.abs(), f.den);
    let steps = segment_steps(&out)?;
    // exactly, as Python compares them: a float as the fraction it is
    let equal = |s: &Num| match s.int_value() {
        Some(i) => i.checked_mul(f.den) == Some(f.num),
        None => crate::coords::query::float_fraction(s.as_f64()).is_ok_and(|x| x == f),
    };
    if steps.iter().all(equal) {
        return Ok(out.into());
    }
    let template = "step {} contradicts the segments' steps {}.";
    let args = vec![Arg::Str(build::frac_text(f)), Arg::NumSet(steps)];
    Err(Error::new(Kind::Coord, template, args))
}

/// `concat_coords` of what the edge made of its inputs, which already
/// carry the units asked for: degenerate ones are skipped, and anything
/// else not numeric is refused, in order.
pub fn concat_items(items: Items) -> Result<Arc<NumericCoord>> {
    let mut parts = vec![];
    for item in items.items {
        match item {
            Item::Other(kind) => {
                let template = "concat_coords requires coordinates, got {}.";
                return Err(Error::new(Kind::Coord, template, vec![Arg::Str(kind)]));
            }
            Item::Coord(Coord::Numeric(c)) if c.degenerate() => {}
            Item::Coord(Coord::Text(c)) if c.degenerate() => {}
            Item::Coord(Coord::Text(_)) => {
                let msg = "concat_coords only supports numeric, monotonic coordinates, got <class 'dascore.core.coords.CoordString'>.";
                return Err(Error::coord(msg));
            }
            Item::Coord(Coord::Numeric(c)) => parts.push(c),
        }
    }
    concat::concat(&parts, items.same_units)
}

/// `NumericCoord.new(**kwargs)`: the coordinate rebuilt from what it
/// states with `kw` laid over it; its runs are kept unless the labels change.
pub fn new(coord: &Arc<NumericCoord>, kw: &Request) -> Result<Coord> {
    let units = match &kw.units {
        Some(_) => kw.units()?,
        None => coord.units.clone(),
    };
    let base = Request {
        units: Some(units.clone()),
        limit: kw.limit,
        ..Request::default()
    };
    if kw.data.is_some() || kw.values.is_some() {
        let (data, name) = match &kw.data {
            Some(_) => (kw.data.clone(), "data"),
            None => (kw.values.clone(), "values"),
        };
        let carried = ["step", "units"];
        let unread = kw
            .unread
            .iter()
            .filter(|(n, _)| *n == name || carried.contains(n));
        let ask = Request {
            data,
            step: kw.step,
            unread: unread
                .map(|(n, e)| (if *n == name { "data" } else { n }, e.clone()))
                .collect(),
            ..base
        };
        return get_coord(&ask);
    }
    if kw.segments.is_some() {
        let unread = kw
            .unread
            .iter()
            .filter(|(n, _)| ["segments", "units"].contains(n));
        let ask = Request {
            segments: kw.segments.clone(),
            unread: unread.cloned().collect(),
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
        ["units"] => return change::with_units(coord, units).map(Coord::from),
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
        start: spec.get("start", &spec.start)?,
        stop: spec.get("stop", &spec.stop)?,
        step: spec.step()?,
        shape: spec.get("shape", &spec.shape)?,
        terms: Some(terms),
    };
    let kind = coord.is_time().then(|| coord.dtype.clone());
    build::grid_coord(range, spec.units()?, kind).map(Coord::from)
}

/// `update_limits(min, max, step, **kwargs)`, its bounds (in `limits`) in
/// the coordinate's kind: a blank takes only a new step.
pub fn update_limits(coord: &Arc<NumericCoord>, limits: &Request, kw: &Request) -> Result<Coord> {
    if coord.is_blank() {
        let mut kw = kw.clone();
        if limits.states("step", &limits.step) {
            kw.step = limits.step;
            let failed = limits.unread.iter().filter(|(n, _)| *n == "step");
            kw.unread.extend(failed.cloned());
        }
        return new(coord, &kw);
    }
    let (min, max) = (
        limits.get("min", &limits.min)?,
        limits.get("max", &limits.max)?,
    );
    let out = change::update_limits(coord, min, max, limits.step()?)?;
    if kw.given().is_empty() {
        return Ok(out.into());
    }
    new(&out, kw)
}

/// `update(**kwargs)`, where `changed` holds the arguments the edge found
/// to differ from the coordinate (`all_close` against its dump): a blank
/// goes to `new` with them all. Units are converted afterwards, by the edge.
pub fn update(coord: &Arc<NumericCoord>, all: &Request, changed: &Request) -> Result<Coord> {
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
    let values = fields.get("values", &fields.values)?;
    fields.values = None;
    let limits = Request {
        min: fields.min.take(),
        max: fields.max.take(),
        step: fields.step.take(),
        unread: fields.unread.clone(),
        ..Request::default()
    };
    let taken = ["values", "min", "max", "step"];
    fields.unread.retain(|(n, _)| !taken.contains(n));
    let out = update_limits(coord, &limits, &fields)?;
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

/// `sort(reverse)` of labels running `direction` (the edge's to tell, as
/// it tells object labels' through numpy); unordered labels come sorted
/// from the edge, which keeps numpy's (unstable) argsort.
pub fn sort(
    coord: &Arc<NumericCoord>,
    (reverse, direction): (bool, i8),
    sorted: Option<Arc<Store>>,
    limit: usize,
) -> Result<(Arc<NumericCoord>, Sorted)> {
    if coord.is_blank() {
        return Ok((coord.clone(), Sorted::Same));
    }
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
    /// A float grid's own terms (`_FLOAT_GRID_FIELDS`).
    pub float: Option<FloatTerms>,
    pub units: Option<Arc<str>>,
}

/// `CoordSummary.to_coord`: the evenly sampled coordinate a summary states.
pub fn summary_coord(s: &Summary) -> Result<Arc<NumericCoord>> {
    if !s.range_like {
        let msg = "Cannot convert summary which is not evenly sampled to coord.";
        return Err(Error::coord(msg));
    }
    // a float grid's own labels, bit for bit
    if let (Some(terms), Some(len), Some(dtype)) = (s.float, s.len, &s.dtype) {
        let grid = terms
            .grid(len as i64, dtype)
            .ok_or_else(|| Error::coord("A float grid summary needs a float dtype."))?;
        let dtype = Some(CoordDType::native(dtype.clone()));
        return build::from_runs(vec![Run::Float(grid)], dtype, s.units.clone(), None)
            .map(Arc::new);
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
pub fn reduce(coord: &Arc<NumericCoord>, how: Reduce, limit: usize) -> Result<Option<Coord>> {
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
pub fn reduce_text(coord: &Arc<StringCoord>, how: Reduce, limit: usize) -> Result<Option<Coord>> {
    match how {
        Reduce::Squeeze => Ok(None),
        Reduce::Empty if coord.shape().first() == Some(&1) => Ok(Some(Coord::Text(coord.clone()))),
        Reduce::Empty => {
            let dtype = CoordDType {
                dtype: coord.store().dtype.clone(),
                big_endian: coord.store().big_endian,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coords::exact_grid::ExactGrid;
    use crate::values::Column;

    #[test]
    fn an_aggregation_keeps_the_labels_it_reduced_to() {
        // dc.get_coord(start=0, stop=10, step=1, units="m").reduce_coord("mean")
        let grid = Run::Exact(ExactGrid::new(0, 1, 1, 10, 0, 0).unwrap());
        let i64s = Some(CoordDType::native(DType::I64));
        let coord = NumericCoord::new(vec![grid], i64s, Some("m".into()), None).unwrap();
        let mean = Arc::new(Store::from_column(&Column::f64s(vec![4.5]), vec![1]));
        let reduced = reduce(&Arc::new(coord), Reduce::Values(mean), 256).unwrap();
        let Some(Coord::Numeric(out)) = reduced else {
            panic!("a numeric coordinate")
        };
        assert_eq!(out.labels().unwrap(), &Column::f64s(vec![4.5]));
        assert_eq!(out.units.as_deref(), Some("m"));
    }
}
