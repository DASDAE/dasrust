//! `chunk_plan`: the plan a chunk makes, as dascore's `ChunkPlan` states
//! it. Its outputs are the chunked spool's rows as its frame shows them,
//! reduced to the columns dascore's plan carries; its members are the
//! engine's, each with why it starts where it does.

use daso3_core::plan::chunk::{Member, Plan};
use daso3_core::relation::Relation;
use daso3_core::relation::defs::Bound as End;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use super::chunk::spec;
use super::frame::{floats, object_series, written};

/// What a plan records of the call beyond what the engine resolved, in
/// dascore's order.
pub struct Asked<'py> {
    pub overlap: Option<Bound<'py, PyAny>>,
    pub keep_partial: bool,
    pub tolerance: Option<Bound<'py, PyAny>>,
    pub max_shift: f64,
    pub fill_value: Option<Bound<'py, PyAny>>,
    pub conflict: Bound<'py, PyAny>,
    pub on_missing_dim: Bound<'py, PyAny>,
    /// The sampling tolerance in effect: a fill's joins any steps.
    pub sampling: f64,
}

/// dascore's `ChunkPlan` of `plan`, made over `rel` along `name` for
/// `value`, its outputs the rows of `chunked`, the spool it makes; a
/// `collapsed` plan's rows numbered by their positions.
pub fn chunk_plan<'py>(
    chunked: &Bound<'py, PyAny>,
    (plan, rel, collapsed): (&Plan, &Relation, bool),
    (name, value): (&str, &Bound<'py, PyAny>),
    asked: Asked<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = chunked.py();
    let params = params(py, plan, value, asked)?;
    let pd = py.import("pandas")?;
    let ends = [format!("{name}_min"), format!("{name}_max")];
    let (outputs, members) = if plan.outputs.is_empty() {
        let frame = |cols: Vec<&str>| {
            let kwargs = PyDict::new(py);
            kwargs.set_item("columns", cols)?;
            pd.getattr("DataFrame")?.call((), Some(&kwargs))
        };
        let (lo, hi) = (ends[0].as_str(), ends[1].as_str());
        (
            frame(vec![lo, hi, "output_id"])?,
            frame(vec!["output_id", "_patch_row", lo, hi, "_modified"])?,
        )
    } else {
        let outputs = outputs(chunked, plan, name)?;
        let rows: Vec<i64> = match collapsed {
            true => (0..rel.len() as i64).collect(),
            false => rel.rows.patch_row.values().to_vec(),
        };
        let members = members(py, plan, &rows, name, &outputs)?;
        (outputs, members)
    };
    python!(py, "dascore.utils.chunk_plan", "ChunkPlan")?
        .call1((outputs, members, name, value, params))
}

/// The resolved parameters, as dascore's plan records them.
fn params<'py>(
    py: Python<'py>,
    plan: &Plan,
    value: &Bound<'py, PyAny>,
    asked: Asked<'py>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("overlap", asked.overlap)?;
    out.set_item("keep_partial", asked.keep_partial)?;
    out.set_item("tolerance", asked.tolerance)?;
    out.set_item("max_shift", asked.max_shift)?;
    out.set_item("fill_value", asked.fill_value)?;
    out.set_item("conflict", asked.conflict)?;
    out.set_item("on_missing_dim", asked.on_missing_dim)?;
    out.set_item("group", PyTuple::new(py, &plan.group)?)?;
    out.set_item("sampling_group_tolerance", asked.sampling)?;
    if plan.sizes.is_empty() {
        return Ok(out);
    }
    let parts = plan.sizes.iter().map(|x| {
        let part = PyDict::new(py);
        part.set_item("first_output_id", x.first_output)?;
        part.set_item("dtype", &*x.dtype)?;
        part.set_item("itemsize", x.itemsize)?;
        part.set_item("slab_samples", x.slab)?;
        part.set_item("bytes_per_sample", x.itemsize * x.slab)?;
        part.set_item("n_samples", x.samples)?;
        part.set_item("packing", x.packing)?;
        part.set_item("clamped", x.clamped)?;
        Ok(part)
    });
    let size = PyDict::new(py);
    let bytes = python!(py, "dascore.units", "get_byte_count")?.call1((value,))?;
    size.set_item("requested_bytes", bytes)?;
    let parts: Vec<Bound<'py, PyDict>> = parts.collect::<PyResult<_>>()?;
    size.set_item("partitions", PyTuple::new(py, parts)?)?;
    out.set_item("size", size)?;
    Ok(out)
}

/// The outputs: each one's envelope and step along `name`, the columns it
/// carries (as objects, as dascore's plan holds them), and its id.
fn outputs<'py>(
    chunked: &Bound<'py, PyAny>,
    plan: &Plan,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let py = chunked.py();
    let frame = chunked.getattr("_df")?;
    let columns: Vec<String> = frame.getattr("columns")?.extract()?;
    // a column no output carries is left out
    let carried: Vec<&String> = plan
        .policed
        .iter()
        .enumerate()
        .filter(|(c, x)| columns.contains(x) && plan.outputs.iter().any(|o| o.carried[*c]))
        .map(|(_, x)| x)
        .collect();
    let mut kept: Vec<String> = ["_min", "_max", "_step"]
        .iter()
        .map(|end| format!("{name}{end}"))
        .collect();
    kept.extend(carried.iter().map(|x| x.to_string()));
    let out = frame.get_item(PyList::new(py, &kept)?)?;
    let objects = PyDict::new(py);
    for x in &carried {
        objects.set_item(x, "object")?;
    }
    let out = out.call_method1("astype", (objects,))?;
    // "" and null are one missing value, which the plan holds as null
    let held = PyList::new(py, &carried)?;
    let known = python!(py, "dascore.utils.attrs", "known_only")?;
    out.set_item(&held, known.call1((out.get_item(&held)?,))?)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("drop", true)?;
    let out = out.call_method("reset_index", (), Some(&kwargs))?;
    let ids = plan.outputs.iter().map(|o| o.id.to_ne_bytes());
    out.set_item("output_id", written(py, ids, "int64")?)?;
    Ok(out)
}

/// The members: each one's output, row (numbered by `rows`), trim along
/// `name` in the outputs' dtypes, units, slice of its stretch's grid, and
/// record.
fn members<'py>(
    py: Python<'py>,
    plan: &Plan,
    rows: &[i64],
    name: &str,
    outputs: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let ms = &plan.members;
    let as_of = |values: Vec<Option<&End>>, column: String| -> PyResult<Bound<'py, PyAny>> {
        let dtype = outputs.get_item(column)?.getattr("dtype")?;
        let mut held = values.iter().flatten().peekable();
        let ticks = held.peek().is_some() && held.all(|x| matches!(x, End::Ticks(_)));
        let column = match ticks {
            true => written(
                py,
                values.into_iter().map(|x| match x {
                    Some(End::Ticks(t)) => t.to_ne_bytes(),
                    _ => daso3_core::values::NAT.to_ne_bytes(),
                }),
                "int64",
            )?,
            false => floats(
                py,
                values.into_iter().map(|x| match x {
                    Some(End::Num(v)) => Some(*v),
                    Some(End::Ticks(t)) => Some(*t as f64),
                    _ => None,
                }),
            )?,
        };
        column.call_method1("astype", (dtype,))
    };
    let stretches: std::collections::HashMap<i64, _> = plan
        .outputs
        .iter()
        .map(|o| (o.id, o.stretch.as_ref()))
        .collect();
    let units = ms.iter().map(|m| match &m.units {
        Some(u) => Ok(pyo3::types::PyString::new(py, u).into_any()),
        None => Ok(py.None().into_bound(py)),
    });
    let stretch = ms.iter().map(|m| match stretches[&m.output] {
        Some(s) => Ok(spec(py, s)?.unwrap_or_else(|| py.None().into_bound(py))),
        None => Ok(py.None().into_bound(py)),
    });
    let record = |m: &Member| m.record.expect("a chunk's member records how it starts");
    let reasons: Vec<&str> = ms.iter().map(|m| record(m).reason.name()).collect();
    let data = PyDict::new(py);
    let ids = ms.iter().map(|m| m.output.to_ne_bytes());
    data.set_item("output_id", written(py, ids, "int64")?)?;
    let rows = ms.iter().map(|m| rows[m.row].to_ne_bytes());
    data.set_item("_patch_row", written(py, rows, "int64")?)?;
    let (lo, hi) = (format!("{name}_min"), format!("{name}_max"));
    data.set_item(
        &lo,
        as_of(ms.iter().map(|m| Some(&m.lo)).collect(), lo.clone())?,
    )?;
    data.set_item(
        &hi,
        as_of(ms.iter().map(|m| Some(&m.hi)).collect(), hi.clone())?,
    )?;
    let step = format!("{name}_step");
    let steps = ms.iter().map(|m| m.step.as_ref()).collect();
    data.set_item(&step, as_of(steps, step.clone())?)?;
    let modified = PyList::new(py, ms.iter().map(|m| m.modified))?;
    data.set_item("_modified", modified)?;
    data.set_item(
        format!("_{name}_units"),
        object_series(py, units.collect::<PyResult<_>>()?)?,
    )?;
    data.set_item(
        format!("_{name}_stretch"),
        object_series(py, stretch.collect::<PyResult<_>>()?)?,
    )?;
    data.set_item("reason", PyList::new(py, reasons)?)?;
    let dropped = ms.iter().map(|m| record(m).dropped.to_ne_bytes());
    data.set_item("dropped", written(py, dropped, "int64")?)?;
    data.set_item(
        "shift",
        floats(py, ms.iter().map(|m| Some(record(m).shift)))?,
    )?;
    python!(py, "pandas", "DataFrame")?.call1((data,))
}
