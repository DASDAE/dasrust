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
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::py::none;

/// The reference to the inventory the spool's directory carries, None
/// where it carries none; refused there when `demanded`
/// (`_blessed_inventory`).
pub fn blessed<'py>(spool: &Bound<'py, PyAny>, demanded: bool) -> PyResult<Bound<'py, PyAny>> {
    let theirs = python!(spool.py(), "dascore", "Spool")?.getattr("_blessed_inventory")?;
    theirs.call1((spool, demanded))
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
