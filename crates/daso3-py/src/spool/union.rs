//! `+` and `==`. A union holds its parts' rows in one relation and loads
//! each through the part it came from; a part whose view a table transfer
//! would lose (a selection log, a sort, an order its index does not keep)
//! enters as a plan of its presented rows. Equality compares the
//! presented rows with provenance left out, and the data ids of rows that
//! both state one.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use daso3_core::catalog::union::{Origin, Part, union};
use daso3_core::catalog::view::{Memory, Spec, View};
use daso3_core::plan::derived::identity;
use daso3_core::relation::{AttrValues, Relation};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use super::{Source, State, state};

/// A union's parts, and where each of its rows loads from.
pub struct Union {
    /// Each part's state and the rows it loads, by position.
    pub parts: Vec<(Py<State>, Arc<Relation>)>,
    /// Each union row's part and position there, by the row's id less one.
    pub origins: Vec<Origin>,
}

/// A fresh plan token: sixteen hex digits, never repeated in a process.
pub fn token() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let count = NEXT.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let seed =
        nanos ^ (u64::from(std::process::id()) << 32) ^ count.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    daso3_core::ids::digest(&[&seed.to_le_bytes()])[..16].to_string()
}

/// The dimensions a state's selections trim, which its rows' definitions
/// no longer describe (`_trimmed_dims`): read from its residuals, which a
/// pickle keeps where the view's log is not.
pub fn trimmed(py: Python<'_>, s: &State, rel: &Relation) -> PyResult<HashSet<String>> {
    trimmed_by(s.residuals.bind(py), rel)
}

/// The dimensions these selections trim on the rows.
pub fn trimmed_by(residuals: &Bound<'_, PyTuple>, rel: &Relation) -> PyResult<HashSet<String>> {
    let mut out = HashSet::new();
    for r in residuals.iter() {
        for name in r.get_item(0)?.cast_into::<PyDict>()?.keys() {
            let name: String = name.extract()?;
            let mut found = false;
            for c in rel.coords_named(&name) {
                for d in c.dims.iter().flatten() {
                    found = true;
                    out.extend(d.split(',').map(String::from));
                }
            }
            if !found {
                out.insert(name);
            }
        }
    }
    Ok(out)
}

/// Whether a table transfer of the view loses what it presents: its
/// selections or sort, or a default order its sources' order differs from.
fn lossy(py: Python<'_>, s: &State) -> PyResult<bool> {
    let spec = &s.view.spec;
    if !spec.log.is_empty() || spec.order.is_some() {
        return Ok(true);
    }
    if s.view.base.default_order().is_none() {
        return Ok(false);
    }
    let rel = s.engine(py, |v| v.matched())?;
    let ids = rel.rows.patch_row.values().to_vec();
    let mut by_ordinal: Vec<usize> = (0..rel.len()).collect();
    by_ordinal.sort_by_key(|&i| (rel.rows.ordinal.value(i), rel.rows.patch_row.value(i)));
    Ok(by_ordinal.iter().map(|&i| ids[i]).collect::<Vec<_>>() != ids)
}

/// One part's rows as the union takes them, and the rows it loads.
fn part_of(
    py: Python<'_>,
    s: &Bound<'_, State>,
) -> PyResult<(Relation, Arc<Relation>, Option<String>)> {
    let state = s.get();
    state.check(py)?;
    // a view, or a spool baked into one, moves the rows its frame presents
    let lossy = lossy(py, state)?;
    let rel = match state.is_view() || lossy {
        false => state.engine(py, |v| v.realized())?,
        true => state.framed_rows(py)?,
    };
    if lossy {
        let dims = trimmed(py, state, &rel)?;
        let cands = state.engine(py, |v| v.ordered())?;
        return Ok((identity(&rel, &cands, &dims, &token()), rel, None));
    }
    // a table moves in its sources' order
    let mut order: Vec<usize> = (0..rel.len()).collect();
    order.sort_by_key(|&i| (rel.rows.ordinal.value(i), rel.rows.patch_row.value(i)));
    let rows = Arc::new(rel.take(&order));
    let root = match &state.source {
        Source::Directory(dir) => Some(dir.root.to_string_lossy().to_string()),
        _ => None,
    };
    Ok(((*rows).clone(), rows, root))
}

/// The spools as one, in a single union.
pub fn union_of<'py>(
    cls: &Bound<'py, PyAny>,
    spools: &[Bound<'py, PyAny>],
) -> PyResult<Bound<'py, PyAny>> {
    let py = cls.py();
    let mut parts = vec![];
    for x in spools {
        let s = state(x)?;
        let (rel, rows, root) = part_of(py, &s)?;
        parts.push((s.unbind(), rel, rows, root));
    }
    let taken: Vec<Part<'_>> = parts
        .iter()
        .map(|(_, rel, _, root)| Part {
            rel,
            root: root.as_deref(),
        })
        .collect();
    let (rel, origins) = union(&taken);
    let source = Union {
        parts: parts.into_iter().map(|(s, _, rows, _)| (s, rows)).collect(),
        origins,
    };
    let view = View::new(Arc::new(Memory::of(rel)), Spec::default());
    let state = State::new(
        view,
        Source::Union(Arc::new(source)),
        PyTuple::empty(py).unbind(),
    );
    let out = python!(py, "builtins", "object")?.call_method1("__new__", (cls,))?;
    out.setattr(pyo3::intern!(py, "_state"), Bound::new(py, state)?)?;
    Ok(out)
}

/// Combine two spools into one containing the patches of both.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#__add__>.
#[pyfunction]
pub fn spool_add<'py>(
    spool: &Bound<'py, PyAny>,
    other: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    if !other.is_instance(python!(py, "dascore", "Spool")?)? {
        return Ok(py.NotImplemented().into_bound(py));
    }
    let cls = python!(py, "daso3.core.spool", "Spool")?;
    union_of(cls, &[spool.clone(), other.clone()])
}

/// The columns equality leaves out: identity, provenance and sizes.
const NOT_COMPARED: [&str; 7] = [
    "source_path",
    "origin_id",
    "data_id",
    "source_patch_key",
    "source_format",
    "source_version",
    "data_size",
];

/// What a spool's equality compares (dascore's `_eq_state`): its presented
/// rows, with the hive pairs and each coordinate's dims beside them, and
/// identity and provenance left out, columns sorted; and its rows.
fn eq_state<'py>(spool: &Bound<'py, PyAny>) -> PyResult<(Bound<'py, PyAny>, Arc<Relation>)> {
    let py = spool.py();
    let s = state(spool)?;
    let frame = s.get().frame(py)?.call_method0("copy")?;
    let rel = s.get().engine(py, |v| v.realized())?;
    let r = &rel.rows;
    let paths: Vec<Option<String>> = (0..rel.len())
        .map(|i| {
            rel.side
                .get(r.patch_row.value(i))
                .path_attrs
                .map(|x| x.to_string())
        })
        .collect();
    frame.set_item("_path_attrs", objects(py, paths)?)?;
    let mut names: Vec<Arc<str>> = rel
        .coords
        .iter()
        .filter(|c| (0..rel.len()).any(|i| c.held(i)))
        .map(|c| c.name.clone())
        .collect();
    names.sort();
    names.dedup();
    for name in names {
        let dims: Vec<Option<String>> = (0..rel.len())
            .map(|i| {
                use arrow_array::Array;
                rel.coords_named(&name)
                    .find(|c| c.held(i))
                    .and_then(|c| c.dims.is_valid(i).then(|| c.dims.value(i).to_string()))
            })
            .collect();
        frame.set_item(format!("_{name}_dims"), objects(py, dims)?)?;
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("columns", PyList::new(py, NOT_COMPARED)?)?;
    kwargs.set_item("errors", "ignore")?;
    let out = frame.call_method("drop", (), Some(&kwargs))?;
    let columns = out.getattr("columns")?;
    let sorted = python!(py, "builtins", "sorted")?.call1((columns,))?;
    Ok((out.get_item(sorted)?, rel))
}

/// Each row's data id, where it states one: a plan output, or a row a
/// trim made it untrue for, states none.
fn data_ids(rel: &Relation) -> Vec<Option<&str>> {
    use arrow_array::Array;
    let ids = rel.attrs_named("data_id").find_map(|a| match &a.values {
        AttrValues::Str(v) => Some(v),
        _ => None,
    });
    (0..rel.len())
        .map(|i| {
            let v = ids?;
            let stated = v.is_valid(i) && !v.value(i).is_empty() && !rel.rows.forgot.value(i);
            stated.then(|| v.value(i))
        })
        .collect()
}

/// Python values as an object array.
fn objects<'py>(py: Python<'py>, values: Vec<Option<String>>) -> PyResult<Bound<'py, PyAny>> {
    let list = PyList::new(py, values)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", "object")?;
    python!(py, "pandas", "Series")?.call((list,), Some(&kwargs))
}

/// Equality check which ignores the state of lazy realization.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#__eq__>.
#[pyfunction]
pub fn spool_eq<'py>(spool: &Bound<'py, PyAny>, other: &Bound<'py, PyAny>) -> PyResult<bool> {
    let py = spool.py();
    if spool.is(other) {
        return Ok(true);
    }
    let check = python!(py, "dascore.utils.misc", "deep_equality_check")?;
    if !other.is_instance(python!(py, "dascore", "Spool")?)? {
        let mine = spool.getattr("__dict__")?;
        let theirs = other
            .getattr_opt("__dict__")?
            .unwrap_or_else(|| PyDict::new(py).into_any());
        return check.call1((mine, theirs))?.is_truthy();
    }
    let wrap = |x: Bound<'py, PyAny>| -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("rows", x)?;
        Ok(d)
    };
    let (a, mine) = eq_state(spool)?;
    let (b, theirs) = eq_state(other)?;
    if !check.call1((wrap(a)?, wrap(b)?))?.is_truthy()? {
        return Ok(false);
    }
    // rows over different data differ where both state their data
    let differ = data_ids(&mine)
        .into_iter()
        .zip(data_ids(&theirs))
        .any(|pair| matches!(pair, (Some(x), Some(y)) if x != y));
    Ok(!differ)
}
