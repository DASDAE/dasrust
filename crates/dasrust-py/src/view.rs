//! The dascore view of dasrust coordinates, and conversion from dascore's.
//!
//! dascore's processing reads coordinates through their runs, sources and
//! dump, so a dasrust coordinate states them in dascore's own classes: runs
//! as its `Grid`, `Labels` and `Blank` dataclasses built by keyword, and a
//! dump, a repr and a manager's repr section read from a dascore twin built
//! once.

use std::collections::HashMap;
use std::sync::Arc;

use dasrust_core::coords::blank::Blank;
use dasrust_core::coords::exact_grid::ExactGrid;
use dasrust_core::coords::float_grid::FloatGrid;
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::run::Run;
use dasrust_core::coords::window::Window;
use dasrust_core::error::Error;
use dasrust_core::values::{Num, Store};
use pyo3::exceptions::PyImportError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::convert::{num_in, num_out, opt_num, store_borrow, store_copy};
use crate::coord::Coord;
use crate::errors::to_py;
use crate::string::StringCoord;

/// A run class: its tag, dascore's dataclass, and its fields.
type RunClass<'py> = (&'static str, Bound<'py, PyAny>, &'static [&'static str]);

/// The fields the engine states each run with, in dascore's order.
const GRID: [&str; 8] = [
    "origin",
    "step_num",
    "step_den",
    "count",
    "k0",
    "phase",
    "parent_count",
    "stride",
];
const LABELS: [&str; 4] = ["id", "count", "offset", "stride"];
const BLANK: [&str; 3] = ["shape", "start", "stop"];

fn classes(py: Python<'_>) -> PyResult<[RunClass<'_>; 3]> {
    Ok([
        (
            "grid",
            python!(py, "dascore.extensions", "Grid")?.clone(),
            &GRID,
        ),
        (
            "labels",
            python!(py, "dascore.extensions", "Labels")?.clone(),
            &LABELS,
        ),
        (
            "blank",
            python!(py, "dascore.extensions", "Blank")?.clone(),
            &BLANK,
        ),
    ])
}

/// `{"grid": fields, "labels": fields, "blank": fields}`, as the engine states runs.
#[pyfunction]
pub fn run_fields(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let out = PyDict::new(py);
    for (tag, _, fields) in classes(py)? {
        out.set_item(tag, PyTuple::new(py, fields)?)?;
    }
    Ok(out)
}

/// Refuse a dascore whose runs have other fields than these (the engine's
/// own by default), so a field renamed or reordered fails at import.
#[pyfunction]
#[pyo3(signature = (fields=None))]
pub fn check_fields(py: Python<'_>, fields: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    let fields = match fields {
        Some(f) => f.clone(),
        None => run_fields(py)?,
    };
    let names = python!(py, "dataclasses", "fields")?;
    for (tag, class, _) in classes(py)? {
        let found: Vec<String> = names
            .call1((&class,))?
            .try_iter()?
            .map(|f| f?.getattr("name")?.extract())
            .collect::<PyResult<_>>()?;
        let want: Vec<String> = fields.get_item(tag)?.map_or(Ok(vec![]), |x| x.extract())?;
        if found != want {
            let msg = format!(
                "dascore's {} has fields {}, not {}",
                class.getattr("__name__")?,
                PyTuple::new(py, &found)?.repr()?,
                PyTuple::new(py, &want)?.repr()?
            );
            return Err(PyImportError::new_err(msg));
        }
    }
    Ok(())
}

/// A run as dascore's dataclass, built by keyword.
fn run_out<'py>(py: Python<'py>, run: &Run) -> PyResult<Bound<'py, PyAny>> {
    let none = || crate::py::none(py);
    let int = |x: i128| crate::py::obj(py, x);
    let n = |x: Num| num_out(py, x);
    let (class, fields, values): (_, &[&str], Vec<Bound<'py, PyAny>>) = match run {
        Run::Exact(g) => (
            python!(py, "dascore.extensions", "Grid")?,
            &GRID,
            vec![
                int(g.origin)?,
                int(g.num)?,
                int(g.den)?,
                int(g.count as i128)?,
                int(0)?,
                int(g.phase)?,
                none(),
                int(1)?,
            ],
        ),
        Run::Float(g) => (
            python!(py, "dascore.extensions", "Grid")?,
            &GRID,
            vec![
                n(g.origin)?,
                n(g.step)?,
                int(0)?,
                int(g.count as i128)?,
                int(g.k0 as i128)?,
                int(0)?,
                g.parent.map_or_else(|| Ok(none()), |p| int(p as i128))?,
                int(g.stride as i128)?,
            ],
        ),
        Run::Labels(w) => (
            python!(py, "dascore.extensions", "Labels")?,
            &LABELS,
            vec![
                crate::py::obj(py, w.store.id().to_string())?,
                int(w.count as i128)?,
                int(w.offset as i128)?,
                int(w.stride as i128)?,
            ],
        ),
        Run::Blank(b) => {
            let end = |x: Option<Num>| x.map_or_else(|| Ok(none()), n);
            (
                python!(py, "dascore.extensions", "Blank")?,
                &BLANK,
                vec![
                    PyTuple::new(py, &b.shape)?.into_any(),
                    end(b.start)?,
                    end(b.stop)?,
                ],
            )
        }
    };
    let kwargs = PyDict::new(py);
    for (name, value) in fields.iter().zip(values) {
        kwargs.set_item(name, value)?;
    }
    class.call((), Some(&kwargs))
}

/// The runs as dascore's dataclasses.
pub fn runs_out<'py>(py: Python<'py>, coord: &NumericCoord) -> PyResult<Bound<'py, PyTuple>> {
    let runs = coord
        .runs()
        .iter()
        .map(|r| run_out(py, r))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, runs)
}

/// The arrays the stored runs read, by id.
pub fn sources_out<'py>(py: Python<'py>, coord: &NumericCoord) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    for run in coord.runs() {
        if let Run::Labels(w) = run {
            out.set_item(
                w.store.id().to_string(),
                crate::convert::store_array(py, &w.store)?,
            )?;
        }
    }
    Ok(out)
}

/// Stores read once each, by id, from the sources given.
struct Sources<'a, 'py> {
    given: &'a Bound<'py, PyAny>,
    read: HashMap<String, Arc<Store>>,
}

impl Sources<'_, '_> {
    fn store(&mut self, id: &Bound<'_, PyAny>) -> PyResult<Arc<Store>> {
        let key: String = id.extract()?;
        if let Some(found) = self.read.get(&key) {
            return Ok(found.clone());
        }
        let array = match self.given.get_item(&key) {
            Ok(a) => a,
            Err(_) => {
                let msg = format!("A run names labels no source holds: {}.", id.repr()?);
                return Err(to_py(id.py(), Error::coord(msg).validated(), None));
            }
        };
        let store = store_borrow(&array, &key)?;
        self.read.insert(key, store.clone());
        Ok(store)
    }
}

/// One run: dascore's dataclass, its dump, or an array of labels to store.
fn run_in(run: &Bound<'_, PyAny>, sources: &mut Sources<'_, '_>) -> PyResult<Run> {
    let py = run.py();
    if run.is_instance(crate::convert::numpy(py)?.getattr("ndarray")?.as_any())? {
        return Ok(Run::Labels(Window::whole(store_copy(run)?)));
    }
    let run = if run.is_instance_of::<PyDict>() {
        let class = if run.contains("id")? {
            python!(py, "dascore.extensions", "Labels")?
        } else if run.contains("shape")? {
            python!(py, "dascore.extensions", "Blank")?
        } else {
            python!(py, "dascore.extensions", "Grid")?
        };
        class.call((), Some(run.cast::<PyDict>()?))?
    } else {
        run.clone()
    };
    let field = |name: &str| run.getattr(name);
    let int = |name: &str| -> PyResult<i64> { field(name)?.extract() };
    // a run is read inside dascore's validator, which wraps its refusals
    let fail = |e: Error| to_py(py, e.validated(), None);
    if run.is_instance(python!(py, "dascore.extensions", "Grid")?)? {
        let (den, count, k0) = (int("step_den")?, int("count")?, int("k0")?);
        if den > 0 {
            let origin: i128 = field("origin")?.call_method0("__int__")?.extract()?;
            let num: i128 = field("step_num")?.call_method0("__int__")?.extract()?;
            let phase: i128 = field("phase")?.extract()?;
            let grid = ExactGrid::new(origin, num, den as i128, count, k0 as i128, phase);
            return Ok(Run::Exact(grid.map_err(fail)?));
        }
        let parent: Option<i64> = field("parent_count")?.extract()?;
        let (origin, step) = (num_in(&field("origin")?)?, num_in(&field("step_num")?)?);
        let grid = FloatGrid::new(origin, step, count, k0, parent, int("stride")?);
        return Ok(Run::Float(grid.map_err(fail)?));
    }
    if run.is_instance(python!(py, "dascore.extensions", "Labels")?)? {
        let window = Window {
            store: sources.store(&field("id")?)?,
            count: int("count")?,
            offset: int("offset")?,
            stride: int("stride")?,
        };
        window.check().map_err(fail)?;
        return Ok(Run::Labels(window));
    }
    if run.is_instance(python!(py, "dascore.extensions", "Blank")?)? {
        return Ok(Run::Blank(Blank::new(
            crate::convert::shape_in(&field("shape")?)?,
            opt_num(Some(&field("start")?))?,
            opt_num(Some(&field("stop")?))?,
        )));
    }
    let msg = format!(
        "Runs must be a Grid, Labels or Blank, got {}.",
        run.get_type().repr()?
    );
    Err(fail(Error::coord(msg)))
}

/// Runs (dascore's, their dumps, or arrays to store; one of them alone too)
/// over these sources.
pub fn runs_in(runs: &Bound<'_, PyAny>, sources: &Bound<'_, PyAny>) -> PyResult<Vec<Run>> {
    let py = runs.py();
    let one = runs.is_instance_of::<PyDict>()
        || runs.is_instance(crate::convert::numpy(py)?.getattr("ndarray")?.as_any())?
        || runs.is_instance(python!(py, "dascore.extensions", "Grid")?)?
        || runs.is_instance(python!(py, "dascore.extensions", "Labels")?)?
        || runs.is_instance(python!(py, "dascore.extensions", "Blank")?)?;
    let mut read = Sources {
        given: sources,
        read: HashMap::new(),
    };
    if one {
        return Ok(vec![run_in(runs, &mut read)?]);
    }
    runs.try_iter()?.map(|r| run_in(&r?, &mut read)).collect()
}

/// The dasrust coordinate of a dascore one, converted, its sources' ids
/// trusted.
pub fn from_dascore<'py>(coord: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = coord.py();
    if coord.is_instance(python!(py, "dascore.extensions", "CoordString")?)? {
        let values = crate::edge::text(&coord.getattr("values")?)?;
        return Ok(Bound::new(py, StringCoord::of(&values)?)?.into_any());
    }
    // read in dascore's order, so what lacks a part fails at the same one
    let (runs, sources) = (coord.getattr("runs")?, coord.getattr("sources")?);
    let dtype = coord.getattr("dtype")?;
    let unit_str: Option<String> = coord.getattr("unit_str")?.extract()?;
    let step = coord.getattr("step")?;
    // dascore's manager dumps a blank's Fraction step as its text, '1/40'
    let step = match step.is_instance_of::<pyo3::types::PyString>() {
        true => python!(py, "fractions", "Fraction")?.call1((step,))?,
        false => step,
    };
    let units = coord.getattr("units")?;
    let out = crate::coord::coord_new(
        py,
        &runs,
        &sources,
        Some(&dtype),
        unit_str,
        Some(&step),
        Some(&units),
    )?;
    Ok(Bound::new(py, out)?.into_any())
}

/// The dascore twin of a numeric coordinate: the same runs and sources.
pub fn numeric_twin<'py>(slf: &Bound<'py, Coord>) -> PyResult<Bound<'py, PyAny>> {
    let py = slf.py();
    let coord = &slf.get().inner;
    let kwargs = [
        ("runs", runs_out(py, coord)?.into_any()),
        ("sources", sources_out(py, coord)?.into_any()),
        ("dtype", slf.getattr("dtype")?),
        ("units", crate::py::obj(py, slf.getattr("unit_str")?)?),
        ("step", slf.getattr("step")?),
    ];
    crate::py::call_kw(
        python!(py, "dascore.extensions", "NumericCoord")?,
        (),
        &kwargs,
    )
}

/// Whether a coordinate holds a grid whose origin passes an int64, which
/// dascore's grids compute their labels from; dascore holds such labels
/// stored.
pub fn past_int64(coord: &Bound<'_, PyAny>) -> bool {
    coord.cast::<Coord>().is_ok_and(|c| {
        let runs = c.get().inner.runs();
        runs.iter()
            .any(|r| matches!(r, Run::Exact(g) if i64::try_from(g.origin).is_err()))
    })
}

/// The twin dascore prints of either coordinate: a coordinate of its
/// labels where a grid's origin passes an int64, else its twin.
pub fn shown_of<'py>(coord: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if !past_int64(coord) {
        return twin_of(coord);
    }
    let py = coord.py();
    let kwargs = [
        (
            "runs",
            PyTuple::new(py, [coord.getattr("values")?])?.into_any(),
        ),
        ("dtype", coord.getattr("dtype")?),
        ("units", crate::py::obj(py, coord.getattr("unit_str")?)?),
    ];
    let class = python!(py, "dascore.extensions", "NumericCoord")?;
    crate::py::call_kw(class, (), &kwargs)
}

/// The dascore twin of a string coordinate.
pub fn string_twin<'py>(slf: &Bound<'py, StringCoord>) -> PyResult<Bound<'py, PyAny>> {
    let py = slf.py();
    let kwargs = [("values", slf.getattr("values")?)];
    crate::py::call_kw(
        python!(py, "dascore.extensions", "CoordString")?,
        (),
        &kwargs,
    )
}

/// dascore's `model_copy` of a coordinate's twin, as a dasrust coordinate.
pub fn copied<'py>(
    twin: Bound<'py, PyAny>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let out = twin.call_method("model_copy", (), kwargs)?;
    Ok(crate::public::public(&out)?.expect("a copy of a coordinate is one"))
}

/// The dascore twin of either coordinate.
pub fn twin_of<'py>(coord: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(c) = coord.cast::<Coord>() {
        return Coord::twin(c);
    }
    StringCoord::twin(coord.cast::<StringCoord>()?)
}
