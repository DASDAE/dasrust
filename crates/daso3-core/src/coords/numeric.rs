//! The numeric coordinate: an ordered sequence of runs, with the dtype,
//! units and shape they imply, and what follows from them (labels,
//! bounds, direction, step).

use std::sync::{Arc, OnceLock};

use crate::coords::blank::Blank;
use crate::coords::build::Step;
use crate::coords::error::{Error, Kind, Result, Warning, WarningKind, warn};
use crate::coords::run::{Run, fuse};
use crate::coords::window::Window;
use crate::err;
use crate::values::{Column, DType, Frac, Num, NumTy, Store, TimeTy};

/// A dtype with the byte order a coordinate states it in; dascore keeps a
/// stored array's order (`>f8`) where the dtype comes from the array.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CoordDType {
    pub dtype: DType,
    pub big_endian: bool,
}

impl CoordDType {
    pub fn native(dtype: DType) -> CoordDType {
        CoordDType {
            dtype,
            big_endian: false,
        }
    }

    /// `str(np.dtype(..))`.
    pub fn name(&self) -> String {
        let swapped = self.big_endian && self.dtype.itemsize() > 1;
        if swapped || matches!(self.dtype, DType::Str(_)) {
            self.dtype.descr(self.big_endian)
        } else {
            self.dtype.to_string()
        }
    }
}

#[derive(Default)]
struct Cache {
    offsets: OnceLock<Vec<usize>>,
    labels: OnceLock<std::result::Result<Column, Error>>,
    direction: OnceLock<i8>,
    min: OnceLock<Num>,
    max: OnceLock<Num>,
    data_id: OnceLock<String>,
}

/// A coordinate whose labels are held as runs. Immutable; what it derives
/// is cached.
pub struct NumericCoord {
    runs: Vec<Run>,
    pub dtype: CoordDType,
    /// The unit string, as `get_quantity_str` spells it.
    pub units: Option<Arc<str>>,
    pub shape: Vec<usize>,
    /// The step: one grid's, or the one a blank states; None otherwise.
    pub step: Option<Num>,
    /// A blank's step stated as a fraction or a tuple, kept as given.
    pub fraction_step: Option<Step>,
    cache: Cache,
}

impl std::fmt::Debug for NumericCoord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NumericCoord")
            .field("runs", &self.runs)
            .field("dtype", &self.dtype)
            .field("units", &self.units)
            .field("shape", &self.shape)
            .finish()
    }
}

/// The value that stands for a missing label of a dtype (`_get_nullish`):
/// NaT in its own unit for time, else a Python NaN.
pub fn nullish(dtype: &DType) -> Num {
    match dtype {
        DType::Time(t) => Num::Time(crate::values::NAT, *t),
        _ => Num::PyFloat(f64::NAN),
    }
}

impl NumericCoord {
    /// A coordinate of these runs, validated as `_validate_runs` does.
    pub fn new(
        runs: Vec<Run>,
        dtype: Option<CoordDType>,
        units: Option<Arc<str>>,
        step: Option<Num>,
    ) -> Result<NumericCoord> {
        if runs.is_empty() {
            return Err(Error::coord("A numeric coordinate needs at least one run."));
        }
        let mut runs = runs;
        if runs.len() > 1 {
            // an empty run states nothing, not even a seam
            let first = runs[0].clone();
            runs.retain(|x| !x.is_empty());
            if runs.is_empty() {
                runs.push(first);
            }
        }
        let blank = match &runs[0] {
            Run::Blank(b) => Some(b.clone()),
            _ => None,
        };
        if runs.len() > 1 && runs.iter().any(|x| matches!(x, Run::Blank(_))) {
            return Err(Error::coord(
                "A blank run must be its coordinate's only run.",
            ));
        }
        let runs = fuse(runs)?;
        let stored: Vec<&Window> = runs
            .iter()
            .filter_map(|x| match x {
                Run::Labels(w) => Some(w),
                _ => None,
            })
            .collect();
        let dtype = match dtype {
            Some(d) => d,
            None => {
                if stored.is_empty() && blank.is_none() {
                    let msg = "A coordinate built only from grids must state its dtype.";
                    return Err(Error::coord(msg));
                }
                let mut dtypes: Vec<DType> = stored.iter().map(|w| w.store.dtype.clone()).collect();
                if dtypes.is_empty() {
                    if let Some(b) = &blank {
                        let known = [b.start, b.stop, step];
                        dtypes = known
                            .iter()
                            .flatten()
                            .map(|x| x.dtype())
                            .filter(DType::is_time)
                            .collect();
                    }
                }
                if dtypes.is_empty() {
                    dtypes.push(DType::F64);
                }
                let promoted = DType::promote_all(&dtypes).ok_or_else(|| promote_error(&dtypes))?;
                CoordDType::native(promoted)
            }
        };
        for run in &runs {
            if let Run::Exact(g) = run {
                g.check_named(&dtype.dtype, dtype.name())?;
            }
        }
        let units = if dtype.dtype.is_time() {
            Some(Arc::from("s"))
        } else {
            units
        };
        let (shape, step) = if let Some(b) = &blank {
            (b.shape.clone(), step.filter(|x| !x.is_null()))
        } else {
            let shape = match &runs[..] {
                [Run::Labels(w)] => w.shape(),
                _ => {
                    if stored.iter().any(|w| w.store.ndim() > 1) {
                        let msg = "An N-dimensional coordinate holds exactly one run.";
                        return Err(Error::coord(msg));
                    }
                    vec![runs.iter().map(Run::len).sum()]
                }
            };
            // only one grid has a step; labels and segments state none
            let step = match &runs[..] {
                [run] if run.is_grid() => Some(run.grid_step(&dtype.dtype)?),
                _ => None,
            };
            (shape, step)
        };
        let cache = Cache::default();
        Ok(NumericCoord {
            runs,
            dtype,
            units,
            shape,
            step,
            fraction_step: None,
            cache,
        })
    }

    /// `new` as called from `site`, so a validation error shows its input.
    pub fn at(
        site: crate::coords::error::Site,
        runs: Vec<Run>,
        dtype: Option<CoordDType>,
        units: Option<Arc<str>>,
        step: Option<Num>,
    ) -> Result<NumericCoord> {
        NumericCoord::shown(site, false, runs, dtype, units, step)
    }

    /// `at`, stating whether stored runs were given as arrays.
    pub fn shown(
        site: crate::coords::error::Site,
        arrays: bool,
        runs: Vec<Run>,
        dtype: Option<CoordDType>,
        units: Option<Arc<str>>,
        step: Option<Num>,
    ) -> Result<NumericCoord> {
        let validator = crate::coords::error::Validator {
            site,
            runs: runs.clone(),
            arrays,
            dtype: dtype.clone(),
            units: units.clone(),
            step,
        };
        NumericCoord::new(runs, dtype, units, step).map_err(|e| e.in_validator(validator))
    }

    /// One stored run holding these labels exactly (`from_labels`).
    pub fn from_labels(store: Arc<Store>, units: Option<Arc<str>>) -> Result<NumericCoord> {
        let dtype = CoordDType {
            dtype: store.dtype.clone(),
            big_endian: store.big_endian,
        };
        NumericCoord::new(
            vec![Run::Labels(Window::whole(store))],
            Some(dtype),
            units,
            None,
        )
    }

    /// A blank coordinate (`_blank_coord`).
    pub fn blank(
        shape: Vec<usize>,
        start: Option<Num>,
        stop: Option<Num>,
        step: Option<Step>,
        units: Option<Arc<str>>,
        dtype: Option<CoordDType>,
    ) -> Result<NumericCoord> {
        let run = Run::Blank(Blank::new(shape, start, stop));
        let site = crate::coords::error::Site::Blank;
        NumericCoord::at(site, vec![run], dtype, units, step.and_then(Step::num))?.stating(step)
    }

    /// This blank stating a fraction or tuple step as it was given.
    pub fn stating(mut self, step: Option<Step>) -> Result<NumericCoord> {
        if self.is_blank() {
            self.fraction_step = step.filter(|s| s.num().is_none());
        }
        Ok(self)
    }

    /// A coordinate of these runs with this one's units, dtype and step
    /// (`_with_runs`).
    pub fn with_runs(&self, runs: Vec<Run>, dtype: Option<CoordDType>) -> Result<NumericCoord> {
        let dtype = dtype.unwrap_or_else(|| self.dtype.clone());
        let site = crate::coords::error::Site::WithRuns;
        NumericCoord::at(site, runs, Some(dtype), self.units.clone(), self.step)?
            .stating(self.fraction_step)
    }

    pub fn runs(&self) -> &[Run] {
        &self.runs
    }

    pub fn runs_count(&self) -> usize {
        self.runs.len()
    }

    /// The one grid the coordinate is, or None.
    pub fn grid(&self) -> Option<&Run> {
        match &self.runs[..] {
            [run] if run.is_grid() => Some(run),
            _ => None,
        }
    }

    /// The blank run the coordinate is, or None.
    pub fn blank_run(&self) -> Option<&Blank> {
        match &self.runs[0] {
            Run::Blank(b) => Some(b),
            _ => None,
        }
    }

    /// Whether the labels are unknown (`_partial`).
    pub fn is_blank(&self) -> bool {
        self.blank_run().is_some()
    }

    /// The one stored run the coordinate is, or None.
    pub fn lone_window(&self) -> Option<&Window> {
        match &self.runs[..] {
            [Run::Labels(w)] => Some(w),
            _ => None,
        }
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn size(&self) -> usize {
        self.shape.iter().product()
    }

    /// `len(coord)`: the first axis; a 0-d coordinate has none.
    pub fn len(&self) -> Result<usize> {
        self.shape
            .first()
            .copied()
            .ok_or_else(|| err!(Index, "tuple index out of range"))
    }

    pub fn is_empty(&self) -> bool {
        self.size() == 0
    }

    /// A 0-d or empty shape.
    pub fn degenerate(&self) -> bool {
        self.shape.is_empty() || self.size() == 0
    }

    pub fn evenly_sampled(&self) -> bool {
        self.grid().is_some()
    }

    pub fn num_dtype(&self) -> &DType {
        &self.dtype.dtype
    }

    pub fn is_time(&self) -> bool {
        self.dtype.dtype.is_time()
    }

    /// The first sample index of each run.
    pub fn offsets(&self) -> &[usize] {
        self.cache.offsets.get_or_init(|| {
            let mut total = 0;
            self.runs
                .iter()
                .map(|r| {
                    let start = total;
                    total += r.len();
                    start
                })
                .collect()
        })
    }

    /// The labels of one run, at these indices or all of them (`_run_labels`).
    pub fn run_labels(&self, run: &Run, indices: Option<&[i64]>) -> Result<Column> {
        let dtype = &self.dtype.dtype;
        match run {
            Run::Labels(w) => {
                let values = w.values(dtype).ok_or_else(|| opaque(dtype))?;
                Ok(match indices {
                    None => values,
                    Some(idx) => {
                        let n = values.len() as i64;
                        let at: Vec<usize> = idx
                            .iter()
                            .map(|i| if *i < 0 { i + n } else { *i } as usize)
                            .collect();
                        values.take(&at)
                    }
                })
            }
            Run::Blank(_) => unreachable!("a blank has no labels"),
            grid => match indices {
                Some(idx) => grid.grid_labels(idx, dtype),
                None => grid.grid_labels(&(0..grid.len() as i64).collect::<Vec<_>>(), dtype),
            },
        }
    }

    /// Every label, joined (`_labels`); a blank's are nulls.
    pub fn labels(&self) -> Result<&Column> {
        let computed = self.cache.labels.get_or_init(|| {
            if let Some(b) = self.blank_run() {
                let null = nullish(self.num_dtype());
                let dtype = match self.num_dtype() {
                    DType::Float(_) | DType::Time(_) => self.num_dtype().clone(),
                    _ => DType::F64,
                };
                let mut out = Column::empty(&dtype, b.shape.iter().product())
                    .ok_or_else(|| opaque(&dtype))?;
                for _ in 0..b.shape.iter().product::<usize>() {
                    out.push(null);
                }
                return Ok(out);
            }
            if let [run] = &self.runs[..] {
                return self.run_labels(run, None);
            }
            let parts = self
                .runs
                .iter()
                .map(|r| self.run_labels(r, None))
                .collect::<Result<Vec<_>>>()?;
            Column::concat(self.num_dtype(), &parts).ok_or_else(|| opaque(self.num_dtype()))
        });
        computed.as_ref().map_err(Clone::clone)
    }

    /// The labels at these sample indices, negative ones from the end,
    /// evaluating only those (`_get_index_values`).
    pub fn index_values(&self, indices: &[i64]) -> Result<Column> {
        let n = self.len()? as i64;
        let wrapped: Vec<i64> = indices
            .iter()
            .map(|i| if *i < 0 { i + n } else { *i })
            .collect();
        if let Some(grid) = self.grid() {
            return grid.grid_labels(&wrapped, self.num_dtype());
        }
        if self.runs.len() == 1 {
            let values = self.labels()?;
            let at: Vec<usize> = wrapped.iter().map(|i| *i as usize).collect();
            return Ok(values.take(&at));
        }
        let offsets = self.offsets();
        let mut out = Column::empty(self.num_dtype(), wrapped.len())
            .ok_or_else(|| opaque(self.num_dtype()))?;
        for i in &wrapped {
            let which = offsets.partition_point(|o| *o as i64 <= *i) - 1;
            let local = *i - offsets[which] as i64;
            out.push(self.run_labels(&self.runs[which], Some(&[local]))?.get(0));
        }
        Ok(out)
    }

    /// The first and last label of a run (`_run_edges`).
    pub fn run_edges(&self, run: &Run) -> Result<(Num, Num)> {
        let values = match run {
            Run::Labels(_) => self.run_labels(run, None)?,
            grid => grid.grid_labels(&[0, grid.len() as i64 - 1], self.num_dtype())?,
        };
        Ok((values.get(0), values.get(values.len() - 1)))
    }

    /// The extreme labels of every run (`_bounds`).
    fn bounds(&self) -> Result<Vec<Num>> {
        let mut out = vec![];
        for run in &self.runs {
            if run.is_grid() {
                let ends = run.grid_labels(&[0, run.len() as i64 - 1], self.num_dtype())?;
                out.extend(ends.nums());
            } else {
                let values = self.run_labels(run, None)?;
                if !values.is_empty() {
                    out.push(nan_extreme(&values, false));
                    out.push(nan_extreme(&values, true));
                }
            }
        }
        Ok(out)
    }

    fn extreme(&self, upper: bool) -> Result<Num> {
        if let Some(b) = self.blank_run() {
            let end = if upper { b.stop } else { b.start };
            return Ok(end.unwrap_or_else(|| nullish(self.num_dtype())));
        }
        let bounds = self.bounds()?;
        if bounds.is_empty() {
            return Ok(nullish(self.num_dtype()));
        }
        let column =
            Column::from_nums(self.num_dtype(), bounds).ok_or_else(|| opaque(self.num_dtype()))?;
        Ok(nan_extreme(&column, upper))
    }

    /// The least label (`min()`), cached.
    pub fn min(&self) -> Result<Num> {
        cached(&self.cache.min, || self.extreme(false))
    }

    /// The greatest label (`max()`), cached.
    pub fn max(&self) -> Result<Num> {
        cached(&self.cache.max, || self.extreme(true))
    }

    /// 1 for ascending labels, -1 for descending, 0 for neither (`_direction`).
    pub fn direction(&self) -> Result<i8> {
        if let Some(d) = self.cache.direction.get() {
            return Ok(*d);
        }
        let out = self.compute_direction()?;
        Ok(*self.cache.direction.get_or_init(|| out))
    }

    fn compute_direction(&self) -> Result<i8> {
        if let [run] = &self.runs[..] {
            return self.run_direction(run);
        }
        // runs are never assumed to chain: each must run one way and every
        // seam must continue it
        let mut edges = vec![];
        for run in &self.runs {
            let (a, b) = self.run_edges(run)?;
            edges.push(a);
            edges.push(b);
        }
        let ascending = edges[0].lt(edges[edges.len() - 1]);
        let chained = (1..self.runs.len()).all(|k| {
            let (end, start) = (edges[2 * k - 1], edges[2 * k]);
            if ascending {
                start.gt(end)
            } else {
                start.lt(end)
            }
        });
        let want = if ascending { 1 } else { -1 };
        for run in self.runs.iter().filter(|r| r.len() > 1) {
            if self.run_direction(run)? != want {
                return Ok(0);
            }
        }
        Ok(if chained { want } else { 0 })
    }

    fn run_direction(&self, run: &Run) -> Result<i8> {
        match run {
            Run::Blank(_) => Ok(0),
            Run::Labels(w) => {
                if w.store.ndim() != 1 {
                    return Ok(0);
                }
                let values = self.run_labels(run, None)?;
                Ok(match values.len() {
                    0 => 0,
                    1 => 1,
                    _ if !strictly_monotonic(&values) => 0,
                    n if values.get(0).lt(values.get(n - 1)) => 1,
                    _ => -1,
                })
            }
            grid => {
                let step = grid.grid_step(self.num_dtype())?;
                Ok(if step.lt(step.zero()) { -1 } else { 1 })
            }
        }
    }

    pub fn sorted(&self) -> Result<bool> {
        Ok(self.direction()? > 0)
    }

    pub fn reverse_sorted(&self) -> Result<bool> {
        Ok(self.direction()? < 0)
    }

    /// The exact spacing in coordinate units (seconds for time), or None.
    pub fn step_exact(&self) -> Option<Frac> {
        if let Some(Run::Exact(g)) = self.grid() {
            return Some(g.step_exact(self.num_dtype()));
        }
        match self.step {
            Some(step) if !step.is_null() => match step {
                Num::Time(..) if step.is_timedelta() => {
                    Some(Frac::new(step.ns_ticks()? as i128, 1_000_000_000))
                }
                Num::Int(v, _) | Num::PyInt(v) => Some(Frac::int(v)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Each run as a coordinate of its own (`segments`).
    pub fn segments(&self) -> Result<Vec<NumericCoord>> {
        self.runs
            .iter()
            .map(|r| self.with_runs(vec![r.clone()], None))
            .collect()
    }

    /// The data id, cached (see `identity`).
    pub fn data_id(&self) -> Result<String> {
        if let Some(id) = self.cache.data_id.get() {
            return Ok(id.clone());
        }
        let id = crate::coords::identity::numeric_id(self)?;
        Ok(self.cache.data_id.get_or_init(|| id).clone())
    }

    /// The time type of a time coordinate.
    pub fn time_ty(&self) -> Option<TimeTy> {
        match self.num_dtype() {
            DType::Time(t) => Some(*t),
            _ => None,
        }
    }

    /// The number type of the coordinate's scalars.
    pub fn num_ty(&self) -> Result<NumTy> {
        self.num_dtype()
            .num_ty()
            .ok_or_else(|| opaque(self.num_dtype()))
    }
}

fn cached(cell: &OnceLock<Num>, compute: impl FnOnce() -> Result<Num>) -> Result<Num> {
    if let Some(v) = cell.get() {
        return Ok(*v);
    }
    let v = compute()?;
    Ok(*cell.get_or_init(|| v))
}

/// The refusal for operations the stored-only families do not support.
pub fn opaque(dtype: &DType) -> Error {
    err!(
        NotImplemented,
        "daso3 coordinates of dtype {} support values, indexing, equality and ids only.",
        dtype.clone()
    )
}

fn promote_error(dtypes: &[DType]) -> Error {
    Error::new(
        Kind::Type,
        "The DType of these labels could not be promoted: {}",
        vec![crate::coords::error::Arg::DTypeSet(dtypes.to_vec())],
    )
}

/// Whether labels strictly rise or strictly fall (`is_strictly_monotonic`).
pub fn strictly_monotonic(values: &Column) -> bool {
    let n = values.len();
    if n < 2 {
        return true;
    }
    match values {
        Column::Float(v, _) => {
            v.windows(2).all(|w| w[1] > w[0]) || v.windows(2).all(|w| w[0] > w[1])
        }
        Column::Int(v, _) => v.windows(2).all(|w| w[1] > w[0]) || v.windows(2).all(|w| w[0] > w[1]),
        Column::Time(v, _) => {
            let nat = v.contains(&crate::values::NAT);
            !nat && (v.windows(2).all(|w| w[1] > w[0]) || v.windows(2).all(|w| w[0] > w[1]))
        }
        _ => {
            let rising = (1..n).all(|i| values.get(i).gt(values.get(i - 1)));
            rising || (1..n).all(|i| values.get(i).lt(values.get(i - 1)))
        }
    }
}

/// `np.nanmin`/`np.nanmax` of a non-empty column, warning for one of only
/// nulls as numpy does.
pub fn nan_extreme(values: &Column, upper: bool) -> Num {
    let mut best: Option<Num> = None;
    for v in values.nums() {
        if v.is_null() {
            continue;
        }
        best = Some(match best {
            None => v,
            Some(b) if (upper && v.gt(b)) || (!upper && v.lt(b)) => v,
            Some(b) => b,
        });
    }
    best.unwrap_or_else(|| {
        warn(Warning {
            kind: WarningKind::Runtime,
            template: "All-NaN slice encountered".into(),
            args: vec![],
        });
        values.get(0)
    })
}
