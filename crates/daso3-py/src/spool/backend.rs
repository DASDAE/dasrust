//! The backend a spool hands its patches out on (`Spool.set_backend`): held
//! as dascore holds it, in the spool's `_backend`, which every view of the
//! spool keeps; each patch read under it and made its own, and the members
//! a plan joins put on it first. A daso3 spool is on daso3's backend until
//! it is set to another, or to none.

use pyo3::prelude::*;

use pyo3::types::PyDict;

use crate::array::Pending;
use crate::lazy::LazyArray;
use crate::py::within;

/// The backend a spool was set to, None where it was set to none.
pub fn of<'py>(spool: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let backend = spool.getattr(pyo3::intern!(spool.py(), "_backend"))?;
    Ok((!backend.is_none()).then_some(backend))
}

/// `out` on the backend `like` is on, none included, as each view of a
/// spool is.
pub fn keep<'py>(like: &Bound<'py, PyAny>, out: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let on = pyo3::intern!(like.py(), "_backend");
    out.setattr(on, like.getattr(on)?)?;
    Ok(out)
}

/// Return the backend the spool is on: daso3's unless it was set to
/// another, None if it was set to none.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#backend>.
#[pyfunction]
pub fn spool_backend<'py>(spool: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    spool.getattr(pyo3::intern!(spool.py(), "_backend"))
}

/// Return a spool whose patches hold arrays a backend makes.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#set_backend>.
#[pyfunction]
pub fn spool_set_backend<'py>(
    spool: &Bound<'py, PyAny>,
    backend: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let backend = match backend.is_none() {
        true => py.None().into_bound(py),
        false => {
            let found = python!(py, "dascore.backends", "get_backend")?.call1((backend,))?;
            // refused here, not at the first patch, if it cannot be used
            found.call_method0("_check")?;
            found
        }
    };
    let new = spool.get_type().call1((spool,))?;
    new.setattr(pyo3::intern!(py, "_backend"), backend)?;
    Ok(new)
}

/// The patch `read` gets, on the backend (`_handed_out`): read under it,
/// then made its own.
pub fn handed_out<'py>(
    backend: Option<&Bound<'py, PyAny>>,
    read: impl FnOnce() -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let Some(backend) = backend else {
        return read();
    };
    let py = backend.py();
    let context = python!(py, "dascore.backends", "reading_onto")?.call1((backend,))?;
    let patch = within(&context, |_| read())?;
    on(patch, backend)
}

/// Whether the backend reads are handed to (`read_backend`), or the one a
/// lazy one computes on, makes its arrays its own way: from a recipe or a
/// source, rather than from the array a read fills. daso3's own backend
/// overrides neither, so it reads natively.
pub fn reads_its_own_way(py: Python<'_>) -> PyResult<bool> {
    let backend = python!(py, "dascore.backends", "read_backend")?.call0()?;
    if backend.is_none() {
        return Ok(false);
    }
    let backend = match backend.is_instance(python!(py, "dascore.backends", "LazyBackend")?)? {
        true => backend.getattr("compute")?,
        false => backend,
    };
    let base = python!(py, "dascore.backends", "ArrayBackend")?;
    let kind = backend.get_type();
    let differs =
        |name: &str| -> PyResult<bool> { Ok(!kind.getattr(name)?.is(base.getattr(name)?)) };
    Ok(differs("from_recipe")? || differs("from_source")?)
}

/// A member of a plan, put on the backend of the spool handing the plan's
/// output out before it is joined (`_of_the_spool`).
pub fn of_the_spool<'py>(patch: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = patch.py();
    let backend = python!(py, "dascore.backends", "spool_backend")?.call0()?;
    match backend.is_none() {
        true => Ok(patch),
        false => on(patch, &backend),
    }
}

/// Members to join: where any holds a daso3 array, those of no backend
/// holding another (numpy's, or a lazy array of the opt-out) are taken in
/// by daso3's backend, wrapped without a copy, so the join is of one array
/// library (`docs/design/kernels.md` §8).
pub fn taken_in<'py>(patches: Vec<Bound<'py, PyAny>>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let Some(py) = patches.first().map(|p| p.py()) else {
        return Ok(patches);
    };
    let data = pyo3::intern!(py, "_data");
    let daso3s = |p: &Bound<'py, PyAny>| -> PyResult<bool> {
        Ok(p.getattr(data)?.is_instance_of::<crate::array::Array>())
    };
    if !patches
        .iter()
        .try_fold(false, |any, p| Ok::<_, PyErr>(any || daso3s(p)?))?
    {
        return Ok(patches);
    }
    let backend = python!(py, "dascore.backends", "get_backend")?.call1(("daso3",))?;
    patches
        .into_iter()
        .map(
            |p| match p.getattr(pyo3::intern!(py, "_backend"))?.is_none() && !daso3s(&p)? {
                true => on(p, &backend),
                false => Ok(p),
            },
        )
        .collect()
}

/// The patch as one of the backend's (`Patch._with_backend`). daso3's lazy
/// array is the lazy backend's own: such a patch takes the backend unread,
/// as dascore's lazy patch does.
pub fn on<'py>(
    patch: Bound<'py, PyAny>,
    backend: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = patch.py();
    let lazy = backend.is_instance(python!(py, "dascore.backends", "LazyBackend")?)?;
    let data = patch.getattr(pyo3::intern!(py, "_data"))?;
    let unread = data
        .cast::<LazyArray>()
        .ok()
        .filter(|x| !x.get().is_filled(py));
    if let Some(unread) = unread.filter(|_| {
        backend
            .getattr("name")
            .is_ok_and(|n| n.eq("daso3").unwrap_or(false))
    }) {
        return pending_on(&patch, unread, backend);
    }
    if !(lazy && data.is_instance_of::<LazyArray>()) {
        return patch.call_method1(pyo3::intern!(py, "_with_backend"), (backend,));
    }
    if patch.getattr(pyo3::intern!(py, "_backend"))?.eq(backend)? {
        return Ok(patch);
    }
    let out = python!(py, "copy", "copy")?.call1((&patch,))?;
    // another patch than the one it was made from
    let id = python!(py, "uuid", "uuid4")?.call0()?.getattr("hex")?;
    out.setattr(pyo3::intern!(py, "_instance_id"), id)?;
    out.setattr(pyo3::intern!(py, "_backend"), backend)?;
    Ok(out)
}

/// The patch on daso3's backend, its unread lazy array made pending values
/// of the same recipe, nothing read: an operation on it chains its step.
fn pending_on<'py>(
    patch: &Bound<'py, PyAny>,
    unread: &Bound<'py, LazyArray>,
    backend: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = patch.py();
    let recipe = unread.get().recipe().slice(&[]);
    let array = Bound::new(py, Pending::of_recipe(py, recipe)?)?;
    let out = python!(py, "copy", "copy")?.call1((patch,))?;
    let id = python!(py, "uuid", "uuid4")?.call0()?.getattr("hex")?;
    out.setattr(pyo3::intern!(py, "_instance_id"), id)?;
    out.setattr(pyo3::intern!(py, "_backend"), py.None())?;
    // inside an operation, so the attrs are taken to describe the array
    let context = python!(py, "dascore.utils.identity", "operation_context")?.call0()?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("data", array)?;
    let out = within(&context, |_| out.call_method("update", (), Some(&kwargs)))?;
    out.setattr(
        pyo3::intern!(py, "_source"),
        patch.getattr(pyo3::intern!(py, "_source"))?,
    )?;
    out.setattr(pyo3::intern!(py, "_backend"), backend)?;
    Ok(out)
}

/// The backend a union of spools is on (`Spool._union`): the first its
/// operands were set to, refused where they make arrays of several array
/// libraries, a lazy one counting as the one it computes on.
pub fn of_union<'py>(spools: &[Bound<'py, PyAny>]) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(first) = spools.iter().map(of).find_map(|b| b.transpose()) else {
        return Ok(None);
    };
    let first = first?;
    let py = first.py();
    let lazy = python!(py, "dascore.backends", "LazyBackend")?;
    let mut kinds: Vec<String> = vec![];
    for backend in spools.iter().map(of) {
        let Some(backend) = backend? else { continue };
        let inner = match backend.is_instance(lazy)? {
            true => backend.getattr("compute")?,
            false => backend,
        };
        let kind: String = inner.getattr("_native")?.extract()?;
        if !kinds.contains(&kind) {
            kinds.push(kind);
        }
    }
    if kinds.len() > 1 {
        kinds.sort();
        let msg = format!(
            "Spools whose backends make arrays of different array libraries cannot be \
             added: {}. Set them to one backend first.",
            kinds.join(", ")
        );
        return Err(crate::errors::dascore(py, "ParameterError", msg));
    }
    Ok(Some(first))
}
