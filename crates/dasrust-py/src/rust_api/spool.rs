//! Spools of the Rust API on dasrust patches: each patch rebuilt as P1a's
//! hooks rebuild one, a spool of them selected and its members given back
//! as those hooks give a patch; and the relation a memory spool of them
//! reads given back column by column, beside the bindings' own of the
//! same patches.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::path::PathBuf;

use arrow_array::{BooleanArray, Int64Array, StringArray};
use dasrust::{
    Concatenate, Conflict, Merge, Missing, Patch, Query, Range, Spool, Tolerance, Value,
};
use dasrust_core::catalog::frame::framed;
use dasrust_core::relation::{AttrValues, Bounds, Relation};
use pyo3::exceptions::PyTypeError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFrozenSet, PyList, PySet, PyString, PyTuple};

use super::patch::{answer, end_in, patch_in, raised, samples_in, value_in};
use super::process::{amount_in, labels_in};
use crate::spool::memory;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(spool, m)?)?;
    m.add_function(wrap_pyfunction!(relation, m)?)?;
    m.add_function(wrap_pyfunction!(merge_defaults, m)?)?;
    Ok(())
}

/// The config a merge plans with: `patch_kind_attrs`,
/// `sampling_group_tolerance` and `max_shift`.
#[pyfunction]
fn merge_defaults() -> (Vec<&'static str>, f64, f64) {
    (
        dasrust::KINDS.to_vec(),
        dasrust::SAMPLING_TOLERANCE,
        dasrust::MAX_SHIFT.0,
    )
}

/// A Rust spool of `patches`, an instance given twice given once, or of
/// the patches the Rust API reads at `path`, put through `steps` in turn,
/// each `(queries, samples)`, each spool's members read after it is made
/// where `realize`, then through `after` in turn, each `("merge", dim)` or
/// `("merge", dim, options)`, `chunk`'s keywords for a merge,
/// `("select", queries)`, `("iselect", queries)` or `("update",)`: its
/// length, its members
/// as the patch hooks give a patch, made by `members` (`"iter"`, `"get"` or
/// `"load_all"`, or `"each"`, each by `get` or the error it raised), and
/// whether every member was lazy as made. A query reads
/// as the patch hooks read one; a list of other than text, a set, a number,
/// a time, a bool or None as a `Query::Value`. A refusal is raised.
#[pyfunction]
#[pyo3(signature = (patches, steps, realize=false, members="iter", path=None, after=None))]
fn spool<'py>(
    py: Python<'py>,
    patches: &Bound<'py, PyList>,
    steps: &Bound<'py, PyList>,
    realize: bool,
    members: &str,
    path: Option<PathBuf>,
    after: Option<&Bound<'py, PyList>>,
) -> PyResult<(usize, Vec<Bound<'py, PyAny>>, bool)> {
    let given = match path {
        Some(path) => dasrust::read(&path).map_err(|e| raised(py, e))?,
        None => instances(patches)?,
    };
    let spool = Spool::new(given).map_err(|e| raised(py, e))?;
    let spool = stepped(py, spool, steps, realize, after)?;
    members_of(py, &spool, members)
}

/// A spool put through `steps` in turn, each `(queries, samples)`, as the
/// `spool` hook takes them, each spool's members read after it is made
/// where `realize`, then through `after` in turn, as the hook takes it.
pub(super) fn stepped<'py>(
    py: Python<'py>,
    mut spool: Spool,
    steps: &Bound<'py, PyList>,
    realize: bool,
    after: Option<&Bound<'py, PyList>>,
) -> PyResult<Spool> {
    for step in steps.iter() {
        let (queries, samples): (Bound<'py, PyDict>, bool) = step.extract()?;
        spool = selected(&spool, &queries, samples)?.map_err(|e| raised(py, e))?;
        if realize {
            let read: dasrust::Result<Vec<Patch>> = spool.iter().collect();
            read.map_err(|e| raised(py, e))?;
        }
    }
    for op in after.into_iter().flat_map(|a| a.iter()) {
        let op = op.cast_into::<PyTuple>()?;
        let kind: String = op.get_item(0)?.extract()?;
        if kind == "update" {
            spool = py.detach(|| spool.update()).map_err(|e| raised(py, e))?;
            continue;
        }
        let arg = op.get_item(1)?;
        spool = match kind.as_str() {
            "merge" => {
                let options = op.get_item(2).ok();
                let options = options.map(|o| merge_in(o.cast()?)).transpose()?;
                Ok(spool.merge_with(arg.extract::<&str>()?, &options.unwrap_or_default()))
            }
            "concatenate" => {
                let options = op.get_item(2).ok();
                let options = options.map(|o| concatenate_in(o.cast()?)).transpose()?;
                Ok(spool.concatenate(arg.extract::<&str>()?, &options.unwrap_or_default()))
            }
            "select" => selected(&spool, arg.cast::<PyDict>()?, false),
            "iselect" => selected(&spool, arg.cast::<PyDict>()?, true),
            other => return Err(PyTypeError::new_err(format!("no step {other:?}"))),
        }?
        .map_err(|e| raised(py, e))?;
    }
    Ok(spool)
}

/// A spool's length, its members as the patch hooks give a patch, made by
/// `members` as the `spool` hook takes it, and whether every member was
/// lazy as made.
pub(super) fn members_of<'py>(
    py: Python<'py>,
    spool: &Spool,
    members: &str,
) -> PyResult<(usize, Vec<Bound<'py, PyAny>>, bool)> {
    let len = spool.len().map_err(|e| raised(py, e))?;
    if members == "each" {
        let each = (0..len).map(|i| match spool.get(i) {
            Ok(p) => answer(py, &p).map(Bound::into_any),
            Err(e) => Ok(raised(py, e).into_value(py).into_bound(py).into_any()),
        });
        return Ok((len, each.collect::<PyResult<_>>()?, false));
    }
    let made: dasrust::Result<Vec<Patch>> = match members {
        "iter" => spool.iter().collect(),
        "get" => (0..len).map(|i| spool.get(i)).collect(),
        "load_all" => spool.load_all(),
        other => return Err(PyTypeError::new_err(format!("no members by {other:?}"))),
    };
    let made = made.map_err(|e| raised(py, e))?;
    let lazy = made.iter().all(|p| !p.is_loaded());
    let answers = made
        .iter()
        .map(|p| answer(py, p).map(Bound::into_any))
        .collect::<PyResult<_>>()?;
    Ok((len, answers, lazy))
}

/// The spool's members these queries select, by their values, or by their
/// samples where `samples`.
fn selected(
    spool: &Spool,
    queries: &Bound<'_, PyDict>,
    samples: bool,
) -> PyResult<dasrust::Result<Spool>> {
    let names: Vec<String> = queries.keys().extract()?;
    let value = |n: &String| queries.as_any().get_item(n);
    Ok(if samples {
        let asked = (names.iter())
            .map(|n| Ok((n.as_str(), samples_in(&value(n)?)?)))
            .collect::<PyResult<Vec<_>>>()?;
        spool.iselect(&asked)
    } else {
        let asked = (names.iter())
            .map(|n| Ok((n.as_str(), spool_query_in(&value(n)?)?)))
            .collect::<PyResult<Vec<_>>>()?;
        spool.select(&asked)
    })
}

/// `chunk`'s options as Rust ones, the dimension's own as `length`: a
/// tolerance a number of steps or a quantity's text, `group` a name or
/// several; None the default.
fn merge_in(options: &Bound<'_, PyDict>) -> PyResult<Merge> {
    let mut merge = Merge::default();
    for (name, value) in options.iter().filter(|(_, v)| !v.is_none()) {
        merge = match name.extract::<&str>()? {
            "tolerance" => merge.tolerance(match value.extract::<String>() {
                Ok(text) => Tolerance::Quantity(text),
                Err(_) => Tolerance::Steps(value.extract()?),
            }),
            "conflict" => merge.conflict(conflict_in(&value)?),
            "group" => match value.extract::<String>() {
                Ok(one) => merge.group([one]),
                Err(_) => merge.group(value.extract::<Vec<String>>()?),
            },
            "on_missing_dim" => merge.on_missing_dim(match value.extract::<&str>()? {
                "raise" => Missing::Raise,
                _ => Missing::Drop,
            }),
            "max_shift" => merge.max_shift(value.extract()?),
            "max_drift" => merge.max_drift(value.extract()?),
            given @ ("length" | "overlap") => match (given, amount_in(&value)?) {
                (_, None) => merge,
                ("length", Some(length)) => merge.length(length),
                (_, Some(overlap)) => merge.overlap(overlap),
            },
            "keep_partial" => merge.keep_partial(value.extract()?),
            "align" => merge.align(value.extract()?),
            other => return Err(PyTypeError::new_err(format!("no merge option {other:?}"))),
        };
    }
    Ok(merge)
}

fn conflict_in(value: &Bound<'_, PyAny>) -> PyResult<Conflict> {
    Ok(match value.extract::<&str>()? {
        "raise" => Conflict::Raise,
        "drop" => Conflict::Drop,
        _ => Conflict::KeepFirst,
    })
}

/// `concatenate`'s options as Rust ones, the dimension's own as `count`.
fn concatenate_in(options: &Bound<'_, PyDict>) -> PyResult<Concatenate> {
    let mut made = Concatenate::default();
    for (name, value) in options.iter().filter(|(_, v)| !v.is_none()) {
        made = match name.extract::<&str>()? {
            "count" => made.count(value.extract()?),
            "conflict" => made.conflict(conflict_in(&value)?),
            "group" => match value.extract::<String>() {
                Ok(one) => made.group([one]),
                Err(_) => made.group(value.extract::<Vec<String>>()?),
            },
            other => return Err(PyTypeError::new_err(format!("no option {other:?}"))),
        };
    }
    Ok(made)
}

/// Dasrust patches as Rust ones, each instance once: those dascore's
/// `_instance_id` names alike are one, as a copy of a patch is.
fn instances(patches: &Bound<'_, PyList>) -> PyResult<Vec<Patch>> {
    let mut made: HashMap<String, Patch> = HashMap::new();
    let mut given = vec![];
    for patch in patches.iter() {
        let id: String = patch
            .getattr(intern!(patches.py(), "_instance_id"))?
            .str()?
            .extract()?;
        let made = match made.entry(id) {
            Entry::Occupied(seen) => seen.into_mut(),
            Entry::Vacant(new) => new.insert(patch_in(&patch)?),
        };
        given.push(made.clone());
    }
    Ok(given)
}

/// A spool selector as a Rust query: a str a glob where it holds `*`, `?`
/// or `[`, else a label; text in a list or set labels; a pair a range; any
/// other value an attr's.
fn spool_query_in(value: &Bound<'_, PyAny>) -> PyResult<Query> {
    if let Ok(text) = value.cast::<PyString>() {
        let text = text.to_str()?.to_string();
        return Ok(match text.contains(['*', '?', '[']) {
            true => Query::Glob(text),
            false => Query::Equal(text),
        });
    }
    let set = value.is_instance_of::<PySet>() || value.is_instance_of::<PyFrozenSet>();
    if value.is_instance_of::<PyList>() || set {
        let items = value.try_iter()?.collect::<PyResult<Vec<_>>>()?;
        let texts = items.iter().map(|item| item.extract::<String>());
        if let Ok(mut labels) = texts.collect::<PyResult<Vec<_>>>() {
            labels.sort();
            return Ok(Query::In(labels));
        }
        let list = PyList::new(value.py(), items)?;
        return Ok(Query::Value(given_value(list.as_any())?));
    }
    if value.hasattr("dtype")? && value.getattr("ndim")?.extract::<usize>()? == 1 {
        return Ok(Query::Labels(labels_in(value)?));
    }
    if let Ok(pair) = value.cast::<PyTuple>()
        && pair.len() == 2
    {
        let (start, stop) = (pair.get_item(0)?, pair.get_item(1)?);
        return Ok(Query::Range(Range::new(end_in(&start)?, end_in(&stop)?)));
    }
    Ok(Query::Value(given_value(value)?))
}

fn given_value(value: &Bound<'_, PyAny>) -> PyResult<Value> {
    value_in(value)?.ok_or_else(|| PyTypeError::new_err(format!("no Rust value of {value}")))
}

/// The relation the bindings' memory spool of `patches` reads, as its
/// frame holds the rows, and the one the Rust API builds of the same
/// patches, or of the patches it reads at `path` where given (`patches`
/// then dasrust's read of it), its rows named as the bindings name them:
/// each as a dict of columns.
#[pyfunction]
#[pyo3(signature = (patches, path=None))]
fn relation<'py>(
    py: Python<'py>,
    patches: &Bound<'py, PyList>,
    path: Option<PathBuf>,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let live = memory::registry(py, patches.as_any())?
        .ok_or_else(|| PyTypeError::new_err("a list of patches"))?;
    let built = memory::relation(py, &live)?.relation;
    // the rows as a fresh spool's frame holds them (`framed_rows`)
    let python = framed(&built, &built).unwrap_or(built);
    let given: Vec<Patch> = match path {
        Some(path) => dasrust::read(&path).map_err(|e| raised(py, e))?,
        None => (live.given.iter())
            .map(|path| patch_in(live.patches[path].bind(py)))
            .collect::<PyResult<_>>()?,
    };
    let paths: Vec<&str> = live.given.iter().map(|p| &**p).collect();
    let rust = dasrust::relation(&given, &paths).map_err(|e| raised(py, e))?;
    Ok((columns(py, &python)?, columns(py, &rust)?))
}

/// A relation's columns by name: the rows', then each coordinate's and
/// attr's, named with their family or kind, a definition by its fields.
fn columns<'py>(py: Python<'py>, rel: &Relation) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let r = &rel.rows;
    let ints = |a: &Int64Array| a.iter().collect::<Vec<_>>();
    let texts = |a: &StringArray| a.iter().map(|x| x.map(String::from)).collect::<Vec<_>>();
    let flags = |a: &BooleanArray| a.iter().collect::<Vec<_>>();
    out.set_item("patch_row", ints(&r.patch_row))?;
    out.set_item("resolver", r.resolver.values().to_vec())?;
    out.set_item("ordinal", ints(&r.ordinal))?;
    for (name, a) in [
        ("source_path", &r.source_path),
        ("source_format", &r.source_format),
        ("source_version", &r.source_version),
        ("source_patch_key", &r.source_patch_key),
        ("dims", &r.dims),
        ("dtype", &r.dtype),
    ] {
        out.set_item(name, texts(a))?;
    }
    for (name, a) in [
        ("mtime_ns", &r.mtime_ns),
        ("size_bytes", &r.size_bytes),
        ("data_size", &r.data_size),
    ] {
        out.set_item(name, ints(a))?;
    }
    for (name, a) in [
        ("modified", &r.modified),
        ("forgot", &r.forgot),
        ("emptied", &r.emptied),
        ("attrs_complete", &r.attrs_complete),
    ] {
        out.set_item(name, flags(a))?;
    }
    let shown = |b: &Bounds| {
        (0..rel.len())
            .map(|i| format!("{:?}", b.get(i)))
            .collect::<Vec<_>>()
    };
    for c in &rel.coords {
        let at = |field: &str| format!("coord {} {:?} {field}", c.name, c.family);
        let defs: Vec<Option<String>> = (0..rel.len())
            .map(|i| {
                c.held(i)
                    .then(|| format!("{:?}", rel.defs.get(c.def.value(i))))
            })
            .collect();
        out.set_item(at("def"), defs)?;
        out.set_item(at("dims"), texts(&c.dims))?;
        out.set_item(at("dtype"), texts(&c.dtype))?;
        out.set_item(at("units"), texts(&c.units))?;
        out.set_item(at("len"), ints(&c.len))?;
        out.set_item(at("complete"), flags(&c.complete))?;
        out.set_item(at("lo"), shown(&c.lo))?;
        out.set_item(at("hi"), shown(&c.hi))?;
        out.set_item(at("step"), shown(&c.step))?;
        out.set_item(at("terms"), (ints(&c.num), ints(&c.den), ints(&c.phase)))?;
    }
    for a in &rel.attrs {
        let at = |field: &str| format!("attr {} {} {field}", a.name, a.kind.name());
        out.set_item(at("units"), a.units.as_deref())?;
        let values: Vec<String> = match &a.values {
            AttrValues::Num(v) => v.iter().map(|x| format!("{x:?}")).collect(),
            AttrValues::Str(v) => v.iter().map(|x| format!("{x:?}")).collect(),
            AttrValues::Bool(v) => v.iter().map(|x| format!("{x:?}")).collect(),
            AttrValues::Ticks(v) => v.iter().map(|x| format!("{x:?}")).collect(),
        };
        out.set_item(at("values"), values)?;
    }
    Ok(out)
}
