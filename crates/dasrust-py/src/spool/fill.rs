//! `Spool.fill_gaps`: a merge of each stretch whose gaps up to the size
//! given are filled, planned as chunk plans (each stretch on its first
//! row's grid); its outputs load as dascore's `fill_on_grid` fills them.

use std::sync::{Arc, OnceLock};

use dasrust_core::assemble::Merge;
use dasrust_core::plan::output::{Conflict, Stretch};
use pyo3::PyTraverseError;
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::chunk::{Fill, Options, Planned, Rows, assembled, plan_chunk, spec, value_of};
use super::residuals::{erased, merge_dict, merge_of};
use super::{spool_of, state};
use crate::errors::dascore;
use crate::py::{Maybe, none};

/// Fill the gaps within and between patches along a dimension.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#fill_gaps>.
#[pyfunction]
#[pyo3(signature = (spool, *args, fill_value = None, samples = None, conflict = Maybe::Omitted, **kwargs))]
pub fn spool_fill_gaps<'py>(
    spool: &Bound<'py, PyAny>,
    args: &Bound<'py, PyTuple>,
    fill_value: Option<Bound<'py, PyAny>>,
    samples: Option<Bound<'py, PyAny>>,
    conflict: Maybe<'py>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
    if args.len() + kwargs.len() != 1 {
        let msg = "fill_gaps fills along one dimension, eg fill_gaps(time=10).";
        return Err(dascore(py, "ParameterError", msg));
    }
    let (dim, size) = match args.len() {
        1 => (args.get_item(0)?, none(py)),
        _ => kwargs.items().get_item(0)?.extract()?,
    };
    let gap = python!(py, "dascore.extensions", "GapTolerance")?;
    let given = PyDict::new(py);
    given.set_item("nearest", true)?;
    let samples = samples.map(|x| x.is_truthy()).transpose()?.unwrap_or(false);
    if size.is_none() {
        given.set_item("count", f64::INFINITY)?;
    } else if samples {
        let integral = python!(py, "numbers", "Integral")?;
        let bad = size.is_instance_of::<pyo3::types::PyBool>() || !size.is_instance(integral)?;
        if bad || size.lt(0)? {
            let msg = format!(
                "A sample count must be a non-negative integer, got {}.",
                size.repr()?
            );
            return Err(dascore(py, "ParameterError", msg));
        }
        // a gap's spacing in steps
        given.set_item("count", size.add(1)?.extract::<f64>()?)?;
    } else {
        given.set_item("excess", &size)?; // past one step
    }
    let tolerance = gap.call((), Some(&given))?;
    let value = match fill_value.filter(|x| !x.is_none()) {
        Some(x) => x,
        None => python!(py, "numpy", "nan")?.clone(),
    };
    let conflict = conflict.or(pyo3::types::PyString::new(py, "raise").into_any());
    // a later segment moves onto the grid by under half a step
    let max_shift = 0.5f64.next_down();
    let dim: String = dim.extract()?;
    // a policy dascore's validator refuses leaves no fill to chunk again;
    // the fill fails when first asked for, as its plan says
    let policy = python!(py, "dasrust._borrowed", "validate_conflict")?
        .call1((&conflict,))
        .is_ok();
    let s = state(spool)?;
    s.get().check(py)?;
    let rows = Rows::read(&s, &dim, false)?;
    let pending = match policy {
        false => None,
        true => Some(super::Held::new(
            py,
            Pending {
                origin: spool.clone().unbind(),
                dim: dim.clone(),
                merge: Merge {
                    conflict: Conflict::named(&conflict.extract::<String>()?),
                    tolerance: Some(erased(&tolerance)),
                    max_shift,
                    fill: Some(erased(&value)),
                },
                rows: OnceLock::from(rows.clone()),
            },
        )?),
    };
    let max_shift = max_shift.into_pyobject(py)?.into_any();
    let options = Options {
        conflict: Maybe::Given(conflict),
        tolerance: Some(tolerance),
        max_shift: Some(max_shift),
        fill: Some(Fill {
            value,
            rows,
            pending: pending.as_ref().map(|p| p.clone_ref(py)),
        }),
        ..Options::default()
    };
    // the fill is built when first asked for, so its failure is raised
    // then; a chunk of it plans the fill's rows all the same
    plan_chunk(spool, &s, (dim, none(py)), options).or_else(|e| {
        let mut out = s.get().derive(py, s.get().view.spec.clone(), None);
        out.failed = Some(e.value(py).clone().into_any().unbind());
        out.pending = pending;
        spool_of(spool, out)
    })
}

/// What a fill was asked (`_PendingFill`): the spool, the dimension and
/// the merge's options, which a chunk of the fill along it plans with.
#[pyclass(frozen, module = "dasrust._engine")]
pub struct Pending {
    pub origin: Py<PyAny>,
    pub dim: String,
    pub merge: Merge,
    /// The rows it plans over; an unpickled fill's are read again.
    rows: OnceLock<Arc<Rows>>,
}

#[pymethods]
impl Pending {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.origin)?;
        if let Some(rows) = self.rows.get() {
            visit.call(&rows.over.parent)?;
            super::residuals::visit(&visit, rows.over.outer.sole_values())?;
        }
        super::residuals::visit(&visit, self.merge.sole_values())
    }
}

impl Pending {
    /// The rows the fill plans over, which a chunk of it plans over too.
    pub fn rows(&self, py: Python<'_>) -> PyResult<Arc<Rows>> {
        if let Some(rows) = self.rows.get() {
            return Ok(rows.clone());
        }
        let origin = state(self.origin.bind(py))?;
        origin.get().check(py)?;
        let rows = Rows::read(&origin, &self.dim, false)?;
        Ok(self.rows.get_or_init(|| rows).clone())
    }

    /// As a pickle holds it.
    pub fn as_tuple<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let merge = merge_dict(py, Some(&self.merge))?;
        let items = [
            self.origin.bind(py).clone(),
            pyo3::types::PyString::new(py, &self.dim).into_any(),
            merge.into_any(),
        ];
        PyTuple::new(py, items)
    }

    /// From a pickle's tuple, or None.
    pub fn of(given: &Bound<'_, PyAny>) -> PyResult<Option<Pending>> {
        if given.is_none() {
            return Ok(None);
        }
        Ok(Some(Pending {
            origin: given.get_item(0)?.unbind(),
            dim: given.get_item(1)?.extract()?,
            merge: merge_of(&given.get_item(2)?.cast_into::<PyDict>()?)?
                .expect("a fill's merge options"),
            rows: OnceLock::new(),
        }))
    }
}

/// Output `output` of a fill: its members merged, filled as
/// `Patch.fill_gaps` fills, onto its slice of the stretch's grid (none for
/// a whole stretch, which keeps the grid its members fill onto), in the
/// dtype its row states; under a view's `trim`, the part of that slice it
/// asks for, from the members reaching it.
pub fn load<'py>(
    py: Python<'py>,
    planned: &Planned,
    output: usize,
    dtype: Option<&str>,
    trim: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let plan = &planned.plan;
    let dim = plan.dim.as_str();
    let stretch = plan.stretches[output].as_ref();
    // labels on no grid are loaded whole, and cut as the view's log runs
    let gridless = matches!(stretch, None | Some(Stretch::Labels));
    let trim = trim.filter(|t| !t.is_empty() && !gridless);
    let whole = match stretch {
        Some(Stretch::Exact {
            grid, first, size, ..
        }) => *first == 0 && *size == grid.count,
        Some(Stretch::Float {
            grid, first, size, ..
        }) => *first == 0 && *size == grid.count,
        _ => true,
    };
    // a view's trim cuts the stretch's grid, which states it, whole or not
    let mut grid = match (whole && trim.is_none(), stretch) {
        (false, Some(s)) => sliced(py, planned, output, s)?,
        _ => none(py),
    };
    let mut keep = None;
    if let Some(window) = trim.map(|t| t.get_item(dim)).transpose()?.flatten() {
        // other policies settle attrs over every member
        if planned
            .merge
            .as_ref()
            .is_some_and(|m| m.conflict == Conflict::Raise)
        {
            keep = Some(reached(py, planned, output, &window)?);
        }
        if !grid.is_none() {
            let window = PyTuple::new(py, window.try_iter()?.collect::<PyResult<Vec<_>>>()?)?;
            grid = grid.call_method1("select", (window,))?.get_item(0)?;
        }
    }
    // a sample read beside a window inside a gap is no sample of it, so it
    // is placed by position, not relabelled
    let one = !grid.is_none() && grid.len()? == 1;
    let backend = super::backend::lazy_reader(py)?;
    let mut learned = vec![];
    let indexed = match backend.filter(|_| keep.as_ref().is_none_or(|k| k.iter().all(|x| *x))) {
        Some(backend) => super::indexed::merged(py, planned, output, &mut learned, Some(&backend))?,
        None => None,
    };
    let patch = match indexed {
        Some(patch) if !one => super::chunk::on_grid(py, plan, output, patch)?,
        Some(patch) => patch,
        None => assembled(py, planned, output, !one, (keep.as_deref(), learned))?,
    };
    // NaN is no whole number, so members of these that hold every sample of
    // the grid are cut to it, and leave no cell to fill
    let mut patch = patch;
    let value = planned.merge_py(py)?.as_any().get_item("fill_value")?;
    let kind: String = patch
        .getattr("data")?
        .getattr("dtype")?
        .getattr("kind")?
        .extract()?;
    let refused = "biu".contains(&kind) && value.ne(&value)?;
    let held = patch.call_method1("get_coord", (dim,))?;
    if refused && !one && !grid.is_none() && held.getattr("evenly_sampled")?.is_truthy()? {
        let ends = PyDict::new(py);
        ends.set_item(dim, (grid.call_method0("min")?, grid.call_method0("max")?))?;
        let cut = patch.call_method("select", (), Some(&ends))?;
        if cut.call_method1("get_coord", (dim,))?.len()? == grid.len()? {
            patch = cut;
        }
    }
    // fill_on_grid owns the lazy policy; only dasrust arrays need numpy views.
    let dasrust = patch
        .getattr("data")?
        .is_instance_of::<crate::array::Array>();
    let filled = python!(py, "dasrust._borrowed", "fill_on_grid")?.call1((
        crate::viewed::as_numpy(&patch)?,
        dim,
        grid,
        planned.merge_py(py)?,
        dtype,
    ))?;
    match dasrust {
        true => crate::viewed::on_dasrust_again(filled),
        false => Ok(filled),
    }
}

/// Output `output`'s slice of its stretch's grid, in its members' units.
fn sliced<'py>(
    py: Python<'py>,
    planned: &Planned,
    output: usize,
    stretch: &Stretch,
) -> PyResult<Bound<'py, PyAny>> {
    let units = planned.plan.members[output][0].units.as_deref();
    let units = python!(py, "dasrust._borrowed", "stated_units")?.call1((units,))?;
    python!(py, "dasrust._borrowed", "stretch_coordinate")?.call1((spec(py, stretch)?, units))
}

/// The grid a fill's output states (`_row_coordinate`), where it has one.
pub fn grid<'py>(
    py: Python<'py>,
    planned: &Planned,
    output: usize,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    match &planned.plan.stretches[output] {
        Some(s @ (Stretch::Exact { .. } | Stretch::Float { .. })) => {
            sliced(py, planned, output, s).map(Some)
        }
        _ => Ok(None),
    }
}

/// Which members of output `output` lie within half a step of `window`,
/// or, where none does, the nearest (`planned.reached`).
fn reached<'py>(
    py: Python<'py>,
    planned: &Planned,
    output: usize,
    window: &Bound<'py, PyAny>,
) -> PyResult<Vec<bool>> {
    let plan = &planned.plan;
    let members = &plan.members[output];
    let mut ends = vec![];
    for m in members {
        let time = plan.time(m);
        let step = m
            .step
            .as_ref()
            .map(|b| value_of(py, b, Some(false)))
            .transpose()?;
        ends.push((value_of(py, &m.lo, time)?, value_of(py, &m.hi, time)?, step));
    }
    let edge = |k: usize, low: bool| -> PyResult<Bound<'py, PyAny>> {
        let given = window.get_item(k)?;
        if !given.is_none() {
            return Ok(given);
        }
        let mut out = if low {
            ends[0].0.clone()
        } else {
            ends[0].1.clone()
        };
        for (lo, hi, _) in &ends[1..] {
            let x = if low { lo } else { hi };
            if (low && x.lt(&out)?) || (!low && x.gt(&out)?) {
                out = x.clone();
            }
        }
        Ok(out)
    };
    let (start, stop) = (edge(0, true)?, edge(1, false)?);
    let mut half: Option<Bound<'py, PyAny>> = None;
    for (_, _, step) in &ends {
        if let Some(step) = step {
            let size = step.call_method0("__abs__")?;
            if half.as_ref().is_none_or(|h| size.gt(h).unwrap_or(false)) {
                half = Some(size);
            }
        }
    }
    // members of one sample each state no step
    let mut keep = vec![false; ends.len()];
    if let Some(half) = half {
        let half = half.call_method1("__truediv__", (2,))?;
        let (low, high) = (start.sub(&half)?, stop.add(&half)?);
        for (kept, (lo, hi, _)) in keep.iter_mut().zip(&ends) {
            *kept = hi.ge(&low)? && lo.le(&high)?;
        }
    }
    if !keep.iter().any(|&x| x) {
        let gap = |lo: &Bound<'py, PyAny>| lo.sub(&start)?.call_method0("__abs__");
        let gaps: Vec<Bound<'py, PyAny>> = ends
            .iter()
            .map(|(lo, _, _)| gap(lo))
            .collect::<PyResult<_>>()?;
        let least = gaps
            .iter()
            .try_fold(gaps[0].clone(), |a, b| -> PyResult<_> {
                Ok(if b.lt(&a)? { b.clone() } else { a })
            })?;
        keep = gaps.iter().map(|g| g.eq(&least)).collect::<PyResult<_>>()?;
    }
    Ok(keep)
}
