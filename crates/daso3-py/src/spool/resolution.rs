//! The questions a spool asks its inventory, each asked once. Rows alike in
//! what a question reads make one request of dascore's resolution
//! (`resolution_columns`, then `resolve_contexts` or `resolve_row_epochs`),
//! and the answers it hands out alike (one object per epoch) are one,
//! fanned out to every row that asked.

use std::collections::HashMap;

use daso3_core::plan::cells::{Key, values};
use daso3_core::relation::Relation;
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use super::State;
use super::frame::{Rels, frame, objects};
use super::inventory;

/// What a request of the inventory reads of a row.
pub const REQUEST: [&str; 3] = ["acquisition_key", "time_min", "time_max"];

/// The first of each set of the `n` rows alike in these keys, and each
/// row's code into them.
pub fn distinct(keys: &[Vec<Key>], n: usize) -> (Vec<usize>, Vec<usize>) {
    let mut seen: HashMap<Vec<Key>, usize> = HashMap::new();
    let (mut firsts, mut codes) = (vec![], vec![]);
    for i in 0..n {
        let key = keys.iter().map(|k| k[i].clone()).collect();
        let code = *seen.entry(key).or_insert_with(|| {
            firsts.push(i);
            firsts.len() - 1
        });
        codes.push(code);
    }
    (firsts, codes)
}

/// These rows' presented frame, as `get_contents` types it.
pub fn framed<'py>(
    py: Python<'py>,
    s: &State,
    rel: &Relation,
    rows: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let sub = rel.take(rows);
    let cands = s.engine(py, |v| v.ordered())?;
    let rels = Rels {
        rel: &sub,
        cands: &cands,
        matched: &sub,
        replayed: false,
    };
    Ok(frame(py, &rels)?.0)
}

/// Each row's answer, as a code into the distinct ones.
#[derive(Default)]
pub struct Answers<'py> {
    pub codes: Vec<usize>,
    pub distinct: Vec<Bound<'py, PyAny>>,
}

impl<'py> Answers<'py> {
    /// Each row's answer read through codes into `rows`, the same object
    /// given alike once.
    fn of(rows: Vec<usize>, given: Vec<Bound<'py, PyAny>>) -> Answers<'py> {
        let mut at: HashMap<usize, usize> = HashMap::new();
        let mut distinct = vec![];
        let mut code = vec![];
        for x in given {
            code.push(*at.entry(x.as_ptr() as usize).or_insert_with(|| {
                distinct.push(x);
                distinct.len() - 1
            }));
        }
        Answers {
            codes: rows.into_iter().map(|r| code[r]).collect(),
            distinct,
        }
    }

    /// The distinct answers as an object array.
    pub fn array(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        objects(py, self.distinct.clone())
    }

    /// Each row's value of an array holding one per distinct answer.
    pub fn fanned(&self, per: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let codes: Vec<i64> = self.codes.iter().map(|&c| c as i64).collect();
        per.get_item(PyArray1::from_vec(per.py(), codes))
    }

    /// Per row: its answer is None.
    pub fn none(&self) -> Vec<bool> {
        let blank: Vec<bool> = self.distinct.iter().map(|x| x.is_none()).collect();
        self.codes.iter().map(|&c| blank[c]).collect()
    }
}

/// Each row's request of dascore's `func` (`resolve_contexts` or
/// `resolve_row_epochs`), asked once for the rows alike; `none` for each
/// where the rows offer nothing to resolve with.
pub fn asked<'py>(
    spool: &Bound<'py, PyAny>,
    s: &State,
    rel: &Relation,
    func: &str,
    none: Bound<'py, PyAny>,
) -> PyResult<Answers<'py>> {
    let py = spool.py();
    let mut keys = REQUEST.map(|c| values(rel, c, true)).to_vec();
    // instants and durations of equal ticks are different requests
    let family = |i: usize| {
        rel.coords_named("time")
            .find(|c| c.held(i))
            .map(|c| c.family)
    };
    keys.push(
        (0..rel.len())
            .map(|i| Key::Str(format!("{:?}", family(i)).into()))
            .collect(),
    );
    let (firsts, codes) = distinct(&keys, rel.len());
    let module = py.import("dascore.core._spool_inventory")?;
    let frame = framed(py, s, rel, &firsts)?;
    let pending = spool.getattr("_enrich_kwargs")?;
    let columns = module.call_method1("resolution_columns", (frame, pending))?;
    let given: Vec<Bound<'py, PyAny>> = match columns.is_none() {
        true => vec![none; firsts.len()],
        false => {
            let attached = inventory::read(&spool.getattr("_inventory")?)?;
            let mut args = vec![attached];
            args.extend(columns.try_iter()?.collect::<PyResult<Vec<_>>>()?);
            let found = module
                .getattr(func)?
                .call1(pyo3::types::PyTuple::new(py, args)?)?;
            found.try_iter()?.collect::<PyResult<_>>()?
        }
    };
    Ok(Answers::of(codes, given))
}

/// Each row's one context, None where it has none (`resolve_contexts`).
pub fn contexts<'py>(
    spool: &Bound<'py, PyAny>,
    s: &State,
    rel: &Relation,
) -> PyResult<Answers<'py>> {
    asked(
        spool,
        s,
        rel,
        "resolve_contexts",
        spool.py().None().into_bound(spool.py()),
    )
}

/// Run `f`, saying each warning it gives again at the caller's line: a
/// dascore report points two frames above itself, where daso3's verbs
/// add none.
pub fn said<'py, T>(py: Python<'py>, f: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    let warnings = py.import("warnings")?;
    let record = PyDict::new(py);
    record.set_item("record", true)?;
    let caught = warnings.call_method("catch_warnings", (), Some(&record))?;
    let log = caught.call_method0("__enter__")?;
    warnings.call_method1("simplefilter", ("always",))?;
    let out = f();
    let none = py.None();
    caught.call_method1("__exit__", (&none, &none, &none))?;
    let out = out?;
    for w in log.cast_into::<PyList>()?.iter() {
        let category = w.getattr("category")?;
        let message = w.getattr("message")?.str()?.to_string();
        PyErr::warn(py, &category, &std::ffi::CString::new(message)?, 1)?;
    }
    Ok(out)
}

/// Warn once that `count` patches no single context described were taken
/// as not matching (`report_unjudged`).
pub fn unjudged(py: Python<'_>, count: usize) -> PyResult<()> {
    let report = python!(py, "dascore.core._spool_inventory", "report_unjudged")?;
    said(py, || report.call1((count,)).map(drop))
}
