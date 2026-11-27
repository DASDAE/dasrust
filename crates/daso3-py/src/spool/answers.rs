//! Selecting a spool which carries an inventory, as dascore's
//! `_select_counted` and `unselect` do with one attached. What a call names
//! is split between the index and the inventory (`_classify_query`): the
//! index's part is selected as without one, and each name the inventory
//! could state is judged row by row (`_select_from_inventory`), by the
//! row's header unless pending enrichment rewrites it, else by the
//! inventory's answer in the row's context. The answers are asked once per
//! distinct context and fanned out.

use std::collections::HashSet;

use numpy::{PyArray1, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySet};

use super::fiber;
use super::resolution::{self, Answers};
use super::select::{Names, plain};
use super::{spool_of, state, with_ids};
use crate::errors::dascore;

/// How one call splits between the index and the inventory.
pub struct Query<'py> {
    /// The selectors naming coordinates the inventory defines along the
    /// fiber.
    pub channels: Bound<'py, PyDict>,
    /// The attr names an inventory could state.
    pub selectable: Bound<'py, PyAny>,
    pub known_attrs: Bound<'py, PyAny>,
    pub known_coords: Bound<'py, PyAny>,
    pub requested: Bound<'py, PyAny>,
    /// `_coords` and the keywords, the channels taken out.
    pub coords: Bound<'py, PyAny>,
    pub kwargs: Bound<'py, PyDict>,
}

impl<'py> Query<'py> {
    /// The call's attr and coordinate selectors, by the names the index
    /// and the inventory know (`resolve_selector_namespaces`).
    pub fn split(&self, attrs: Option<&Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
        let py = self.kwargs.py();
        let call = PyDict::new(py);
        call.set_item("_attrs", attrs)?;
        call.set_item("_coords", &self.coords)?;
        call.set_item("kwargs", &self.kwargs)?;
        let known = self.known_attrs.bitor(&self.selectable)?;
        python!(py, "dascore.utils.pd", "resolve_selector_namespaces")?
            .call((known, &self.known_coords), Some(&call))
    }
}

/// The names a call asks about, split as dascore splits them: a name the
/// index knows keeps its meaning, a system fact is the inventory's to
/// answer, and only a call naming something else reads the inventory, for
/// the coordinates it defines along the fiber.
pub fn classified<'py>(
    spool: &Bound<'py, PyAny>,
    names: &Names,
    (attrs, coords): (Option<&Bound<'py, PyAny>>, Option<&Bound<'py, PyAny>>),
    kwargs: &Bound<'py, PyDict>,
) -> PyResult<Query<'py>> {
    let py = spool.py();
    let pd = py.import("dascore.utils.pd")?;
    let requested = pd.call_method1("requested_selector_names", (attrs, coords, kwargs))?;
    let known_attrs = names.attr_set(py)?.into_any();
    let known_coords = names.coord_set(py)?.into_any();
    let attached = !spool.getattr("_inventory")?.is_none();
    let facts = match attached {
        true => python!(py, "dascore.core.inventory", "_SYSTEM_FACT_NAMES")?.try_iter()?,
        false => PySet::empty(py)?.try_iter()?,
    };
    let facts = PySet::new(py, facts.collect::<PyResult<Vec<_>>>()?)?;
    let selectable = facts.into_any().sub(&known_coords)?;
    let tagged = pd.call_method1("selector_spec_names", (coords,))?;
    let outside = requested
        .sub(&known_attrs)?
        .sub(&known_coords)?
        .sub(&selectable)?
        .bitor(tagged.sub(&known_coords)?)?;
    let channels = match attached && outside.is_truthy()? {
        true => {
            let known = known_attrs.bitor(&known_coords)?.bitor(&selectable)?;
            along_fiber(
                spool,
                (&requested, &known, &known_coords, &tagged),
                coords,
                kwargs,
            )?
        }
        false => PyDict::new(py),
    };
    let kept = PyDict::new(py);
    for (k, v) in kwargs.iter() {
        if !channels.contains(&k)? {
            kept.set_item(k, v)?;
        }
    }
    let coords = pd.call_method1("drop_selector_names", (coords, &channels))?;
    Ok(Query {
        channels,
        selectable,
        known_attrs,
        known_coords,
        requested,
        coords,
        kwargs: kept,
    })
}

/// The selectors naming coordinates the inventory runs along the fiber
/// (`_channel_selectors`): a bare name the index knows as an attr stays
/// one, so only `_coords` names a group sharing an acquisition field's
/// name.
fn along_fiber<'py>(
    spool: &Bound<'py, PyAny>,
    (requested, known, known_coords, tagged): (
        &Bound<'py, PyAny>,
        &Bound<'py, PyAny>,
        &Bound<'py, PyAny>,
        &Bound<'py, PyAny>,
    ),
    coords: Option<&Bound<'py, PyAny>>,
    kwargs: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let py = spool.py();
    let fiber = PySet::new(py, fiber_names(spool)?)?
        .into_any()
        .sub(known_coords)?;
    let candidates = requested.sub(known)?.bitor(tagged.bitand(&fiber)?)?;
    let wanted = python!(py, "builtins", "sorted")?.call1((candidates.bitand(&fiber)?,))?;
    let stated = PyDict::new(py);
    // the tag form of `_coords` names bare kwargs; a mapping holds selectors
    let mapping = python!(py, "collections.abc", "Mapping")?;
    if let Some(c) = coords
        && c.is_instance(mapping)?
    {
        stated.update(c.cast::<pyo3::types::PyMapping>()?)?;
    }
    stated.update(kwargs.as_mapping())?;
    let out = PyDict::new(py);
    let mut named = vec![];
    for name in wanted.try_iter()? {
        let name = name?;
        match stated.get_item(&name)? {
            Some(v) => out.set_item(&name, v)?,
            None => named.push(name.repr()?.to_string()),
        }
    }
    if !named.is_empty() {
        let msg = format!(
            "[{}] name coordinates the attached inventory defines along the fiber. They are \
             selected as ordinary keywords or through _coords, not through _attrs, since they \
             describe channels rather than whole patches.",
            named.join(", ")
        );
        return Err(dascore(py, "InvalidSpoolQueryError", msg));
    }
    Ok(out)
}

/// The coordinates the spool's inventory defines along the fiber.
pub fn fiber_names<'py>(spool: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let attached = super::inventory::read(&spool.getattr("_inventory")?)?;
    let names = attached.call_method0("get_names")?.getattr("coords")?;
    names.try_iter()?.collect()
}

/// Select as dascore's `_select_counted` does with an inventory attached:
/// the spool, and how many patches no single context could judge.
pub fn counted<'py>(
    spool: &Bound<'py, PyAny>,
    (attrs, coords): (Option<&Bound<'py, PyAny>>, Option<&Bound<'py, PyAny>>),
    (samples, relative): (bool, bool),
    kwargs: &Bound<'py, PyDict>,
) -> PyResult<(Bound<'py, PyAny>, usize)> {
    let py = spool.py();
    let names = Names::of(py, state(spool)?.get())?;
    let q = classified(spool, &names, (attrs, coords), kwargs)?;
    // explicit windows are requests of their own, made of the rest's rows
    let wide = names.widened(&q.selectable)?;
    if let Some(found) = super::windows::of(py, &wide, (attrs, Some(&q.coords)), &q.kwargs)? {
        let out =
            super::windows::select(spool, (attrs, coords), (samples, relative), kwargs, found)?;
        return Ok((out, 0));
    }
    let module = py.import("dascore.core._spool_inventory")?;
    let channels = module.call_method1("stated_channels", (&q.channels,))?;
    // a coordinate some rows hold, the inventory answering for the others
    let partial = fiber::partly(spool, &q.split(attrs)?.get_item(1)?)?;
    for (flag, label) in [(samples, "samples"), (relative, "relative")] {
        if flag && (channels.is_truthy()? || !partial.is_empty()) {
            let named = channels.call_method0("copy")?.cast_into::<PyDict>()?;
            named.update(partial.as_mapping())?;
            let named = python!(py, "builtins", "sorted")?.call1((named,))?;
            let msg = format!(
                "{} name coordinates the inventory defines along the fiber, which {label}=True \
                 cannot describe: it asks about the patch's own axis, and these say what is \
                 attached to each channel of it.",
                named.repr()?
            );
            return Err(dascore(py, "InvalidSpoolQueryError", msg));
        }
    }
    let coords = python!(py, "dascore.utils.pd", "drop_selector_names")?;
    let coords = coords.call1((&q.coords, &partial))?;
    let kwargs = PyDict::new(py);
    for (k, v) in q.kwargs.iter() {
        if !partial.contains(&k)? {
            kwargs.set_item(k, v)?;
        }
    }
    let q = Query {
        coords,
        kwargs,
        ..q
    };
    let (mut a, mut c, mut k) = (attrs.cloned(), Some(q.coords.clone()), q.kwargs.clone());
    let asked = PyDict::new(py);
    if !samples && q.requested.bitand(&q.selectable)?.is_truthy()? {
        let split = q.split(attrs)?;
        let index = split.get_item(0)?.cast_into::<PyDict>()?;
        for (name, value) in index.copy()?.iter() {
            if !q.selectable.contains(&name)? {
                continue;
            }
            index.del_item(&name)?;
            // a bare None or ... selects everything, here as everywhere
            if !value.is_none() && !value.is(py.Ellipsis()) {
                asked.set_item(name, value)?;
            }
        }
        (a, c, k) = (
            Some(index.into_any()),
            Some(split.get_item(1)?),
            PyDict::new(py),
        );
    }
    let mut out = plain(spool, a.as_ref(), c.as_ref(), samples, relative, Some(&k))?;
    let mut count = 0;
    if !asked.is_empty() {
        (out, count) = by_answers(&out, &asked)?;
    }
    for (name, value) in partial.iter() {
        let more;
        (out, more) = fiber::partly_selected(&out, &name, &value)?;
        count += more;
    }
    if channels.is_truthy()? {
        let more;
        (out, more) = fiber::channels(&out, &channels, false, None)?;
        count += more;
    }
    Ok((out, count))
}

/// The rows of `out` whose ids `keep` marks, presented as before; `out`
/// itself where they are every row it holds.
pub fn restricted<'py>(
    out: &Bound<'py, PyAny>,
    ids: &[i64],
    keep: &[bool],
) -> PyResult<Bound<'py, PyAny>> {
    let s = state(out)?;
    if keep.iter().all(|k| *k) && s.get().engine(out.py(), |v| v.ordered_ids())?.len() == ids.len()
    {
        return Ok(out.clone());
    }
    let kept = ids.iter().zip(keep).filter(|(_, k)| **k).map(|(i, _)| *i);
    let spec = with_ids(s.get(), kept.collect());
    spool_of(out, s.get().derive(out.py(), spec, None))
}

/// Booleans as a numpy array.
fn bools<'py>(py: Python<'py>, v: &[bool]) -> Bound<'py, PyAny> {
    PyArray1::from_slice(py, v).into_any()
}

/// A boolean array as booleans.
fn read_bools(x: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
    let np = crate::convert::numpy(x.py())?;
    let x = np.call_method1("ascontiguousarray", (x, "bool"))?;
    Ok(x.cast::<PyArray1<bool>>()?.readonly().as_slice()?.to_vec())
}

/// Keep the rows whose values of names the inventory could state match,
/// as extraction will give them (`_select_from_inventory`); with the
/// count of rows unmatched only because the inventory had to answer for
/// them and had no context to.
fn by_answers<'py>(
    out: &Bound<'py, PyAny>,
    query: &Bound<'py, PyDict>,
) -> PyResult<(Bound<'py, PyAny>, usize)> {
    let py = out.py();
    let s = state(out)?;
    s.get().check(py)?;
    let rel = s.get().framed_rows(py)?;
    let n = rel.len();
    if n == 0 {
        return Ok((out.clone(), 0));
    }
    let names = Names::of(py, s.get())?;
    let module = py.import("dascore.core._spool_inventory")?;
    // how pending enrichment rewrites a stated header, if at all
    let pending = out.getattr("_enrich_kwargs")?;
    let conflict = match pending.is_none() {
        true => py.None().into_bound(py),
        false => pending.call_method1("get", ("conflict",))?,
    };
    let rewrites = !conflict.is_none()
        && !["raise", "keep_first"].contains(&conflict.extract::<String>()?.as_str());
    let rewritten: HashSet<String> = match rewrites {
        true => module
            .call_method1("enriched_attr_names", (pending.get_item("attrs")?,))?
            .extract()?,
        false => HashSet::new(),
    };
    let mut contexts: Option<Answers<'py>> = None;
    let (mut mask, mut unjudged, mut missed) = (vec![true; n], vec![false; n], vec![false; n]);
    for (name, selector) in query.iter() {
        let name: String = name.extract()?;
        let stated: Vec<bool> = (0..n)
            .map(|i| rel.attrs_named(&name).any(|a| a.values.states(i)))
            .collect();
        // the index's verdict; it matches no row which states nothing
        let mut matched = vec![false; n];
        if names.attrs.contains(&name) {
            let one = PyDict::new(py);
            one.set_item(&name, &selector)?;
            let picked = plain(out, Some(one.as_any()), None, false, false, None)?;
            let picked = state(&picked)?;
            picked.get().check(py)?;
            let kept: HashSet<i64> = picked
                .get()
                .engine(py, |v| v.ordered_ids())?
                .into_iter()
                .collect();
            matched = (0..n)
                .map(|i| kept.contains(&rel.rows.patch_row.value(i)))
                .collect();
        }
        let mut asked = vec![false; n];
        let rewriting = rewritten.contains(&name);
        if stated.iter().any(|x| !x) || rewriting {
            let c = match &contexts {
                Some(c) => c,
                None => contexts.insert(resolution::contexts(out, s.get(), &rel)?),
            };
            let none = c.none();
            asked = (0..n).map(|i| !stated[i] && none[i]).collect();
            let inventory = super::inventory::read(&out.getattr("_inventory")?)?;
            let answers =
                module.call_method1("get_attr_values", (&inventory, c.array(py)?, &name))?;
            let answers = super::frame::objects(py, answers.try_iter()?.collect::<PyResult<_>>()?)?;
            let units = PyDict::new(py);
            for a in names.meta.attrs.iter().filter(|a| *a.name == *name) {
                let u = a.units.as_deref().map(|u| u.to_string());
                let u = python!(py, "dascore.utils.misc", "stated_units")?.call1((u,))?;
                units.set_item(a.kind.to_string(), u)?;
            }
            let by_inventory =
                module.call_method1("match_resolved", (&answers, &name, &selector, units))?;
            let headers = match rewriting {
                true => headers(py, s.get(), &name, n)?,
                false => py.None().into_bound(py),
            };
            let effective = module.call_method1(
                "effective_matches",
                (
                    bools(py, &stated),
                    bools(py, &matched),
                    c.fanned(&answers)?,
                    c.fanned(&by_inventory)?,
                    headers,
                    if rewriting {
                        conflict.clone()
                    } else {
                        py.None().into_bound(py)
                    },
                ),
            )?;
            matched = read_bools(&effective)?;
        }
        for i in 0..n {
            mask[i] &= matched[i];
            unjudged[i] |= asked[i];
            missed[i] |= !matched[i] && !asked[i];
        }
    }
    let count = (0..n).filter(|&i| unjudged[i] && !missed[i]).count();
    let ids = rel.rows.patch_row.values();
    Ok((restricted(out, ids, &mask)?, count))
}

/// Each row's own value of a name, None where its frame has none
/// (`_row_headers`).
fn headers<'py>(
    py: Python<'py>,
    s: &super::State,
    name: &str,
    n: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let frame = s.frame(py)?;
    let column = frame.call_method1("get", (name,))?;
    if column.is_none() {
        return super::frame::objects(py, vec![py.None().into_bound(py); n]);
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", "object")?;
    column.call_method("to_numpy", (), Some(&kwargs))
}

/// The spool without the patches a selection keeps (dascore's `unselect`),
/// a coordinate the inventory defines along the fiber removing channels.
pub fn unselect<'py>(
    spool: &Bound<'py, PyAny>,
    (attrs, coords): (Option<&Bound<'py, PyAny>>, Option<&Bound<'py, PyAny>>),
    kwargs: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let s = state(spool)?;
    let names = Names::of(py, s.get())?;
    let q = classified(spool, &names, (attrs, coords), kwargs)?;
    let split = q.split(attrs)?;
    let named = split.get_item(1)?.cast_into::<PyDict>()?;
    if !named.is_empty() {
        let mut keys: Vec<String> = named.keys().extract()?;
        keys.sort();
        let shown: Vec<String> = keys.iter().map(|k| format!("'{k}'")).collect();
        let msg = format!(
            "[{}] name coordinates of the patches themselves, which unselect cannot take: \
             removing a range means cutting every patch into the pieces outside it rather \
             than choosing between patches. Select the ranges to keep instead, or use \
             Patch.unselect on each patch. The coordinates an inventory defines along the \
             fiber are different -- removing one of those chooses channels.",
            shown.join(", ")
        );
        return Err(dascore(py, "InvalidSpoolQueryError", msg));
    }
    let stated = PyDict::new(py);
    for (k, v) in split.get_item(0)?.cast_into::<PyDict>()?.iter() {
        if !v.is_none() && !v.is(py.Ellipsis()) {
            stated.set_item(k, v)?;
        }
    }
    let module = py.import("dascore.core._spool_inventory")?;
    let channels = module.call_method1("stated_channels", (&q.channels,))?;
    if stated.is_empty() && !channels.is_truthy()? {
        let requested = python!(py, "builtins", "sorted")?.call1((&q.requested,))?;
        let requested: Vec<String> = requested.extract()?;
        let shown = match requested.is_empty() {
            true => "nothing".to_string(),
            false => {
                let items: Vec<String> = requested.iter().map(|k| format!("'{k}'")).collect();
                format!("[{}]", items.join(", "))
            }
        };
        let msg = format!(
            "unselect needs something to remove; {shown} names no selection. Naming nothing \
             could mean the whole spool (the complement of selecting all of it) or none of \
             it, so it says neither."
        );
        return Err(dascore(py, "ParameterError", msg));
    }
    // the complement is taken against select itself, so the two never drift
    let (matched, count) = match stated.is_empty() {
        true => (spool.clone(), 0),
        false => match spool.getattr("_inventory")?.is_none() {
            true => (
                plain(spool, Some(stated.as_any()), None, false, false, None)?,
                0,
            ),
            false => counted(
                spool,
                (Some(stated.as_any()), None),
                (false, false),
                &PyDict::new(py),
            )?,
        },
    };
    let matched = state(&matched)?;
    matched.get().check(py)?;
    s.get().check(py)?;
    let held: HashSet<i64> = matched
        .get()
        .engine(py, |v| v.ordered_ids())?
        .into_iter()
        .collect();
    if q.channels.is_empty() {
        let ids = s.get().engine(py, |v| v.ordered_ids())?;
        let keep: Vec<bool> = ids.iter().map(|x| !held.contains(x)).collect();
        resolution::unjudged(py, count)?;
        return restricted(spool, &ids, &keep);
    }
    // a patch the attrs never matched keeps every channel: one complement
    let (out, more) = fiber::channels(spool, &channels, true, Some(&held))?;
    resolution::unjudged(py, count + more)?;
    Ok(out)
}
