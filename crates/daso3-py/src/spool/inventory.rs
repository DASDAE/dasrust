//! The inventory a spool carries, held as dascore holds it: the attachment
//! in `_inventory` (an `Inventory`, or dascore's `InventoryRef`, which reads
//! one at the first question), the pending `enrich` arguments in
//! `_enrich_kwargs` (None where the spool does not enrich), the policy for
//! a patch the inventory does not describe in `_on_unresolved`, and whether
//! the spool has said so in `_warned_unresolved`. Every view of a spool
//! keeps them, and each patch it hands out is enriched by dascore's
//! `Patch.enrich`, which is metadata only, so a lazy patch stays unread.

use pyo3::PyTraverseError;
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PyString, PyTuple};

use crate::errors::dascore;
use crate::py::{Maybe, none};

/// The slots and their defaults, which a spool starts with.
pub fn defaults(ns: &Bound<'_, PyDict>) -> PyResult<()> {
    let py = ns.py();
    ns.set_item("_inventory", py.None())?;
    ns.set_item("_enrich_kwargs", py.None())?;
    ns.set_item("_on_unresolved", "warn")?;
    ns.set_item("_warned_unresolved", false)
}

/// A spool as `spool` stands, which a verb then changes (`Spool(spool)`).
fn copied<'py>(spool: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    spool.get_type().call1((spool,))
}

/// Attach a DASDAE inventory to this spool.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#attach_inventory>.
#[pyfunction]
#[pyo3(signature = (spool, inventory = None))]
pub fn spool_attach_inventory<'py>(
    spool: &Bound<'py, PyAny>,
    inventory: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let named = PyTuple::new(
        py,
        [
            python!(py, "builtins", "str")?,
            python!(py, "os", "PathLike")?,
        ],
    )?;
    let attached = match inventory.filter(|x| !x.is_none()) {
        None => blessed(spool, true)?,
        Some(x) if x.is_instance(&named)? => {
            let path = python!(py, "pathlib", "Path")?.call1((x,))?;
            // eager, though the read is not: a path not there is the
            // caller's mistake, whichever call first asked a question
            if !path.call_method0("exists")?.is_truthy()? {
                let msg = format!("No inventory at {}.", path.str()?);
                return Err(dascore(py, "InvalidInventoryError", msg));
            }
            python!(py, "dascore.core._spool_inventory", "InventoryRef")?.call1((path,))?
        }
        Some(x) if x.is_instance(python!(py, "dascore", "Inventory")?)? => x.clone(),
        Some(x) => {
            let msg = format!(
                "attach_inventory needs an Inventory or the path of one, got {}.",
                x.get_type().str()?
            );
            return Err(dascore(py, "ParameterError", msg));
        }
    };
    let new = copied(spool)?;
    new.setattr("_inventory", attached)?;
    new.setattr("_enrich_kwargs", py.None())?;
    Ok(new)
}

/// The reference to the inventory the spool's directory carries, None
/// where it carries none; refused there when `demanded`
/// (`_blessed_inventory`).
pub fn blessed<'py>(spool: &Bound<'py, PyAny>, demanded: bool) -> PyResult<Bound<'py, PyAny>> {
    let theirs = python!(spool.py(), "dascore", "Spool")?.getattr("_blessed_inventory")?;
    theirs.call1((spool, demanded))
}

/// Return a spool carrying no inventory.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#remove_inventory>.
#[pyfunction]
pub fn spool_remove_inventory<'py>(spool: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let new = copied(spool)?;
    new.setattr("_inventory", py.None())?;
    new.setattr("_enrich_kwargs", py.None())?;
    Ok(new)
}

/// Enrich each patch this spool yields from an inventory.
#[pyfunction]
#[pyo3(signature = (
    spool, inventory = None, *, attrs = Maybe::Omitted, coords = Maybe::Omitted,
    acquisition_key = None, time = None, on_missing = Maybe::Omitted,
    conflict = Maybe::Omitted, on_unresolved = Maybe::Omitted,
))]
#[allow(clippy::too_many_arguments)]
pub fn spool_enrich<'py>(
    spool: &Bound<'py, PyAny>,
    inventory: Option<&Bound<'py, PyAny>>,
    attrs: Maybe<'py>,
    coords: Maybe<'py>,
    acquisition_key: Option<Bound<'py, PyAny>>,
    time: Option<Bound<'py, PyAny>>,
    on_missing: Maybe<'py>,
    conflict: Maybe<'py>,
    on_unresolved: Maybe<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let spool = match inventory.filter(|x| !x.is_none()) {
        Some(x) => spool_attach_inventory(spool, Some(x))?,
        None => spool.clone(),
    };
    let normalize = python!(
        py,
        "dascore.core._spool_inventory",
        "normalize_enrich_kwargs"
    )?;
    let (yes, raise) = (
        PyBool::new(py, true).to_owned().into_any(),
        PyString::new(py, "raise"),
    );
    let given = PyDict::new(py);
    given.set_item("attrs", attrs.or(yes.clone()))?;
    given.set_item("coords", coords.or(yes))?;
    given.set_item("acquisition_key", acquisition_key)?;
    given.set_item("time", time)?;
    given.set_item("on_missing", on_missing.or(raise.clone().into_any()))?;
    given.set_item("conflict", conflict.or(raise.into_any()))?;
    let kwargs = normalize.call((), Some(&given))?;
    let policy = on_unresolved.or(PyString::new(py, "warn").into_any());
    python!(py, "dascore", "Spool")?
        .getattr("_check_inventory_policy")?
        .call1((&spool, &policy, "enrich"))?;
    let new = copied(&spool)?;
    new.setattr("_enrich_kwargs", kwargs)?;
    new.setattr("_on_unresolved", policy)?;
    // what this enrichment leaves unresolved is worth saying once more
    new.setattr("_warned_unresolved", false)?;
    Ok(new)
}

/// `enrich`'s docstring: daso3's, with the descriptions of the options
/// `Patch.enrich` shares, which dascore composes both methods' from.
pub fn enrich_doc(py: Python<'_>) -> PyResult<String> {
    let shared = |name: &str| -> PyResult<String> {
        py.import("dascore.constants")?.getattr(name)?.extract()
    };
    Ok(format!(
        "Enrich each patch this spool yields from an inventory.\n\n\
         The enrichment is pending: every view of the spool keeps it, and each \
         patch it hands out is enriched by `Patch.enrich` as it goes. No patch \
         is removed.\n\n\
         Parameters\n----------\n\
         inventory\n    The inventory to enrich from, or its path, attached first; \
         None uses the one attached.\n\
         {}\n{}\n\
         acquisition_key\n    The inventory identity to resolve, for patches which \
         state none.\n\
         time\n    The instant to resolve at, for patches whose time axis is not \
         physical.\n\
         {}\n{}\n\
         on_unresolved\n    What to do with a patch the inventory does not describe: \
         \"warn\" (the default) says so once per spool, \"ignore\" leaves it \
         silently, and \"raise\" fails.\n\n\
         See <https://dascore.org/api/dascore/core/spool/Spool.html#enrich>.",
        shared("enrich_attrs_description")?,
        shared("enrich_coords_description")?,
        shared("enrich_on_missing_description")?,
        shared("enrich_conflict_description")?,
    ))
}

/// How the spool enriches (`_enrichment`): its pending arguments and
/// policy, or None where it carries no inventory or enriches nothing.
pub fn pending<'py>(spool: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let kwargs = spool.getattr(pyo3::intern!(py, "_enrich_kwargs"))?;
    if kwargs.is_none() || spool.getattr(pyo3::intern!(py, "_inventory"))?.is_none() {
        return Ok(none(py));
    }
    let policy = spool.getattr(pyo3::intern!(py, "_on_unresolved"))?;
    Ok(PyTuple::new(py, [kwargs, policy])?.into_any())
}

/// Whether two spools carry the same inventory and enrich alike, as
/// dascore compares them: by `==`, reading neither attachment.
pub fn same(one: &Bound<'_, PyAny>, two: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = one.py();
    let held = |s: &Bound<'_, PyAny>| -> PyResult<Py<PyTuple>> {
        let inventory = s.getattr(pyo3::intern!(py, "_inventory"))?;
        Ok(PyTuple::new(py, [inventory, pending(s)?])?.unbind())
    };
    held(one)?.bind(py).eq(held(two)?.bind(py))
}

/// Give a union of spools the inventory and enrichment its operands carry
/// (`combine_inventories`, which sees only dascore's spools' enrichment):
/// the one they agree on, refused where they carry two.
pub fn combined<'py>(spools: &[Bound<'py, PyAny>], out: &Bound<'py, PyAny>) -> PyResult<()> {
    let py = out.py();
    let combine = python!(py, "dascore.core._spool_inventory", "_combine_state")?;
    let attached = spools.iter().map(|s| s.getattr("_inventory"));
    let attached = PyList::new(py, attached.collect::<PyResult<Vec<_>>>()?)?;
    out.setattr("_inventory", combine.call1((attached, "inventories"))?)?;
    let enrichments = spools.iter().map(pending).collect::<PyResult<Vec<_>>>()?;
    let enrichment = combine.call1((PyList::new(py, enrichments)?, "enrich arguments"))?;
    if !enrichment.is_none() {
        out.setattr("_enrich_kwargs", enrichment.get_item(0)?)?;
        out.setattr("_on_unresolved", enrichment.get_item(1)?)?;
    }
    Ok(())
}

/// A spool of the patches `spool` loaded, carrying its inventory and
/// policy; its patches are enriched already.
pub fn loaded<'py>(
    spool: &Bound<'py, PyAny>,
    out: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    for name in ["_inventory", "_on_unresolved"] {
        out.setattr(name, spool.getattr(name)?)?;
    }
    Ok(out)
}

/// The inventory an attachment holds, read at the first question, once: an
/// `InventoryRef` keeps it (`_resolved_inventory`).
pub fn read<'py>(attached: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = attached.py();
    let lazy = python!(py, "dascore.core._spool_inventory", "InventoryRef")?;
    match attached.is_instance(lazy)? {
        true => attached.call_method0("resolve"),
        false => Ok(attached.clone()),
    }
}

/// How a spool enriches the patches it hands out: from its inventory,
/// with its pending arguments, under its policy.
pub struct Enrichment {
    /// The spool, which says once that a patch went undescribed.
    spool: Py<PyAny>,
    inventory: Py<PyAny>,
    kwargs: Py<PyDict>,
    policy: String,
}

impl Enrichment {
    /// How the spool enriches, None where it does not.
    pub fn of(spool: &Bound<'_, PyAny>) -> PyResult<Option<Enrichment>> {
        let found = pending(spool)?;
        if found.is_none() {
            return Ok(None);
        }
        Ok(Some(Enrichment {
            spool: spool.clone().unbind(),
            inventory: spool.getattr("_inventory")?.unbind(),
            kwargs: found.get_item(0)?.cast_into::<PyDict>()?.unbind(),
            policy: found.get_item(1)?.extract()?,
        }))
    }

    /// What the collector visits.
    pub fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.spool)?;
        visit.call(&self.inventory)?;
        visit.call(&self.kwargs)
    }

    /// The patch enriched (`_maybe_enrich`); one the inventory does not
    /// describe comes out as it went in, with a warning once per spool,
    /// silently, or refused, as the policy says.
    pub fn applied<'py>(&self, patch: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = patch.py();
        let inventory = read(self.inventory.bind(py))?;
        let enrich = patch.getattr(pyo3::intern!(py, "enrich"))?;
        let error = match enrich.call((inventory,), Some(self.kwargs.bind(py))) {
            Ok(out) => return Ok(out),
            Err(e) => e,
        };
        let unresolved = python!(py, "dascore.exceptions", "UnresolvedPatchError")?;
        if !error.is_instance(py, unresolved) || self.policy == "raise" {
            return Err(error);
        }
        let spool = self.spool.bind(py);
        let warned = pyo3::intern!(py, "_warned_unresolved");
        if self.policy == "warn" && !spool.getattr(warned)?.is_truthy()? {
            spool.setattr(warned, true)?;
            // once per spool: Python's registry would silence every spool
            // after the first, and naming the patch would warn once per key
            let message = python!(py, "dascore.core._spool_inventory", "UNRESOLVED_WARNING")?;
            let category = py.get_type::<pyo3::exceptions::PyUserWarning>();
            let file = python!(py, "daso3.core.spool", "__file__")?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("registry", py.None())?;
            python!(py, "warnings", "warn_explicit")?
                .call((message, category, file, 0), Some(&kwargs))?;
        }
        Ok(patch)
    }
}

/// `enrich` as the spool shows it: its signature dascore's, since it takes
/// the same arguments, and its docstring `enrich_doc`.
pub fn described<'py>(py: Python<'py>, func: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let theirs = python!(py, "dascore", "Spool")?.getattr("enrich")?;
    let signature = python!(py, "inspect", "signature")?.call1((theirs,))?;
    let described = Described {
        func: func.unbind(),
        doc: enrich_doc(py)?,
        signature: signature.unbind(),
    };
    Ok(Bound::new(py, described)?.into_any())
}

// A verb shown with a signature and docstring given to it rather than its
// function's. Not a doc comment: the class's docstring would hide the
// `__doc__` getter.
#[pyclass(frozen, module = "daso3._engine")]
pub struct Described {
    func: Py<PyAny>,
    doc: String,
    signature: Py<PyAny>,
}

#[pymethods]
impl Described {
    #[pyo3(signature = (*args, **kwargs))]
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.func.bind(py).call(args, kwargs)
    }

    #[getter]
    fn __doc__(&self) -> &str {
        &self.doc
    }

    #[getter]
    fn __signature__(&self, py: Python<'_>) -> Py<PyAny> {
        self.signature.clone_ref(py)
    }

    #[getter]
    fn __name__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.func.bind(py).getattr("__name__")
    }
}
