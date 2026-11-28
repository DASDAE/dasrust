//! A spool subdivided along the fiber or at epoch changes, as dascore's
//! `_select_channels`, `_select_partly_stated`, `expand_by` and
//! `conform_to_inventory` subdivide one. Each row's pieces are dascore's
//! (`resolve_channel_pieces`, `resolve_split_pieces`, `subdivision_pieces`),
//! asked once per distinct placement: rows alike in context, dimensions,
//! fiber envelopes, steps and units are placed alike. The pieces become a
//! plan of one output per piece, each one member trimmed on load, which
//! never collapses onto its sources (`build_subdivision_plan`).

use std::collections::HashSet;

use arrow_array::Array;
use daso3_core::plan::cells::{Key, values};
use daso3_core::plan::cut::{self, Stamp};
use daso3_core::plan::windows as core_windows;
use daso3_core::relation::Relation;
use daso3_core::relation::defs::Bound as End;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use super::answers::{fiber_names, restricted};
use super::chunk::{Over, presented, unemptied};
use super::frame::objects;
use super::resolution::{self, Answers, distinct, framed};
use super::windows::{Layer, layer};
use super::{State, spool_of, state};
use crate::errors::dascore;
use crate::py::Maybe;

/// One row's pieces along a dimension, inclusive.
type Pieces = Vec<(End, End)>;

/// The rows a subdivision plans over, and what each resolves to.
struct Placed<'py> {
    s: Bound<'py, State>,
    over: Over,
    contexts: Answers<'py>,
}

impl<'py> Placed<'py> {
    /// The rows `spool` presents, none a selection emptied, resolved to
    /// their contexts where `resolved`.
    fn of(spool: &Bound<'py, PyAny>, dim: &str, resolved: bool) -> PyResult<Placed<'py>> {
        let py = spool.py();
        let s = state(spool)?;
        s.get().check(py)?;
        let (over, reads) = unemptied(py, &s, presented(py, &s, dim)?)?;
        reads.warn(py)?;
        let contexts = match resolved {
            true => resolution::contexts(spool, s.get(), &over.rel)?,
            false => Answers::default(),
        };
        Ok(Placed { s, over, contexts })
    }

    /// The rows planned along `dim`, as they were placed.
    fn along(mut self, spool: &Bound<'py, PyAny>, dim: &str) -> PyResult<Placed<'py>> {
        let py = spool.py();
        (self.over, _) = unemptied(py, &self.s, presented(py, &self.s, dim)?)?;
        Ok(self)
    }

    fn rel(&self) -> &Relation {
        &self.over.rel
    }

    fn ids(&self) -> &[i64] {
        self.rel().rows.patch_row.values()
    }

    /// The rows placed alike, and each row's code into the first of them:
    /// by context, dimensions, and the envelope, step and units of every
    /// coordinate a distance map is read on.
    fn alike(&self, py: Python<'py>, codes: &[usize]) -> PyResult<(Vec<usize>, Vec<usize>)> {
        let rel = self.rel();
        let axes = python!(py, "dascore.core._spool_inventory", "AXIS_COORDS")?;
        let mut keys = vec![
            codes.iter().map(|&c| Key::Ticks(c as i64, false)).collect(),
            values(rel, "dims", true),
        ];
        for names in axes.call_method0("values")?.try_iter()? {
            for name in names?.try_iter()? {
                let name: String = name?.extract()?;
                for end in ["_min", "_max", "_step"] {
                    keys.push(values(rel, &format!("{name}{end}"), true));
                }
                let units = (0..rel.len()).map(|i| {
                    let c = rel
                        .coords_named(&name)
                        .find(|c| c.held(i) && c.units.is_valid(i));
                    c.map_or(Key::Missing, |c| Key::Str(c.units.value(i).into()))
                });
                keys.push(units.collect());
            }
        }
        Ok(distinct(&keys, rel.len()))
    }

    /// Raise naming the rows dascore's resolution gave a reason to refuse.
    fn refuse(
        &self,
        py: Python<'py>,
        reasons: &[Bound<'py, PyAny>],
        summary: &str,
    ) -> PyResult<()> {
        if reasons.iter().all(|r| r.is_none()) {
            return Ok(());
        }
        let refuse = python!(py, "dascore.core._spool_inventory", "refuse_rows")?;
        refuse.call1((self.paths(py, None)?, PyList::new(py, reasons)?, summary))?;
        Ok(())
    }

    /// The rows' paths, all or those `keep` marks, as a frame of them reads.
    fn paths(&self, py: Python<'py>, keep: Option<&[bool]>) -> PyResult<Bound<'py, PyDict>> {
        let p = &self.rel().rows.source_path;
        let kept = (0..p.len()).filter(|&i| keep.is_none_or(|k| k[i]));
        let paths: Vec<&str> = kept.map(|i| p.value(i)).collect();
        let out = PyDict::new(py);
        out.set_item("source_path", paths)?;
        Ok(out)
    }

    /// Row `i`'s envelope on `dim`.
    fn envelope(&self, dim: &str, i: usize) -> Option<(End, End)> {
        core_windows::envelope(self.rel(), dim, i)
    }

    /// The spool of these pieces of the rows, stamped as given; unless a
    /// `split`, the rows themselves where each is whole or left out.
    fn subdivided(
        &self,
        spool: &Bound<'py, PyAny>,
        dim: &str,
        pieces: Vec<Pieces>,
        (split, stamp): (bool, Option<(&str, Vec<Stamp>)>),
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = spool.py();
        let whole = |i: usize, p: &[(End, End)]| {
            p.len() == 1 && Some(&p[0]) == self.envelope(dim, i).as_ref()
        };
        if !split
            && pieces
                .iter()
                .enumerate()
                .all(|(i, p)| p.is_empty() || whole(i, p))
        {
            let kept: Vec<bool> = pieces.iter().map(|p| !p.is_empty()).collect();
            return restricted(spool, self.ids(), &kept);
        }
        let mut rows = vec![];
        let mut cuts = vec![];
        for (i, p) in pieces.iter().enumerate() {
            for piece in p {
                rows.push(i);
                cuts.push((!whole(i, std::slice::from_ref(piece))).then(|| piece.clone()));
            }
        }
        let mut rel = self.rel().take(&rows);
        let mut stamps = vec![];
        if let Some((name, kinds)) = stamp {
            let columns: Vec<(&str, Stamp)> = kinds.into_iter().map(|k| (name, k)).collect();
            rel = cut::stamped(rel, &columns);
            stamps.push(name.to_string());
        }
        let policed = daso3_core::plan::chunk::policed(&rel, &self.over.cands, dim);
        let plan = core_windows::plan(&rel, dim, &cuts, policed);
        let trimmed: HashSet<String> = cuts
            .iter()
            .any(Option::is_some)
            .then(|| dim.to_string())
            .into_iter()
            .collect();
        let at = (&self.over, rows.as_slice());
        let with = Layer {
            stamps,
            ..Layer::default()
        };
        let made = layer(py, &self.s, at, (dim, vec![], &trimmed), rel, plan, with)?;
        spool_of(spool, made)
    }
}

/// A piece as a pair of the dimension's bounds.
fn piece(x: &Bound<'_, PyAny>, timed: bool) -> PyResult<(End, End)> {
    let end = |v: Bound<'_, PyAny>| -> PyResult<End> {
        Ok(match timed {
            true => End::Ticks(
                python!(v.py(), "pandas", "Timestamp")?
                    .call1((v,))?
                    .getattr("value")?
                    .extract()?,
            ),
            false => End::Num(v.extract()?),
        })
    };
    Ok((end(x.get_item(0)?)?, end(x.get_item(1)?)?))
}

/// One row's pieces as dascore gives them.
fn pieces_of(x: &Bound<'_, PyAny>, timed: bool) -> PyResult<Pieces> {
    x.try_iter()?.map(|p| piece(&p?, timed)).collect()
}

/// Trim each patch to the channels the inventory says match, a patch whose
/// matching channels are disjoint becoming one per run (`_select_channels`);
/// `complement` keeps the others, and only the rows `judged` names (all
/// where None) are judged, the rest kept whole. With the count of judged
/// rows no single context described.
pub fn channels<'py>(
    spool: &Bound<'py, PyAny>,
    query: &Bound<'py, PyAny>,
    complement: bool,
    judged: Option<&HashSet<i64>>,
) -> PyResult<(Bound<'py, PyAny>, usize)> {
    let py = spool.py();
    let placed = Placed::of(spool, "distance", true)?;
    let n = placed.rel().len();
    if n == 0 {
        return Ok((spool.clone(), 0));
    }
    let module = py.import("dascore.core._spool_inventory")?;
    let c = &placed.contexts;
    let kept: Vec<bool> = placed
        .ids()
        .iter()
        .map(|x| judged.is_none_or(|j| j.contains(x)))
        .collect();
    let kwargs = PyDict::new(py);
    kwargs.set_item("along_fiber", true)?;
    let outside = module
        .getattr("unjudged_rows")?
        .call((c.array(py)?,), Some(&kwargs))?;
    let outside: Vec<bool> = c.fanned(&outside)?.extract()?;
    let count = (0..n).filter(|&i| outside[i] && kept[i]).count();
    // a row the selection never held is judged by no context
    let mut distinct = c.distinct.clone();
    let none = distinct
        .iter()
        .position(|x| x.is_none())
        .unwrap_or_else(|| {
            distinct.push(py.None().into_bound(py));
            distinct.len() - 1
        });
    let codes: Vec<usize> = (0..n)
        .map(|i| if kept[i] { c.codes[i] } else { none })
        .collect();
    let (firsts, of) = placed.alike(py, &codes)?;
    let frame = framed(py, placed.s.get(), placed.rel(), &firsts)?;
    let contexts = objects(
        py,
        firsts.iter().map(|&f| distinct[codes[f]].clone()).collect(),
    )?;
    let inventory = super::inventory::read(&spool.getattr("_inventory")?)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("complement", complement)?;
    let found = module
        .getattr("resolve_channel_pieces")?
        .call((inventory, contexts, frame, query), Some(&kwargs))?;
    let reasons: Vec<Bound<'py, PyAny>> = found.get_item(2)?.extract()?;
    let reasons: Vec<_> = of.iter().map(|&k| reasons[k].clone()).collect();
    placed.refuse(
        py,
        &reasons,
        &module.getattr("UNPLACEABLE")?.extract::<String>()?,
    )?;
    let name = found.get_item(0)?;
    if name.is_none() {
        // no judged row has a fiber, so none matched
        let out = match complement {
            true => spool.clone(),
            false => restricted(
                spool,
                placed.ids(),
                &kept.iter().map(|k| !k).collect::<Vec<_>>(),
            )?,
        };
        return Ok((out, count));
    }
    let dim: String = name.extract()?;
    let placed = placed.along(spool, &dim)?;
    let found: Vec<Bound<'py, PyAny>> = found.get_item(1)?.extract()?;
    let found: Vec<Pieces> = found
        .iter()
        .map(|x| pieces_of(x, false))
        .collect::<PyResult<_>>()?;
    let pieces = (0..n).map(|i| match kept[i] {
        true => found[of[i]].clone(),
        false => placed.envelope(&dim, i).into_iter().collect(),
    });
    Ok((
        placed.subdivided(spool, &dim, pieces.collect(), (false, None))?,
        count,
    ))
}

/// The coordinates a call selects which some presented rows do not hold
/// and the inventory defines along the fiber (`_partly_stated_coords`):
/// those rows are the inventory's to judge, the others their own.
pub fn partly<'py>(
    spool: &Bound<'py, PyAny>,
    coords: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let py = spool.py();
    let out = PyDict::new(py);
    let stated =
        python!(py, "dascore.core._spool_inventory", "stated_channels")?.call1((coords,))?;
    let stated = stated.cast_into::<PyDict>()?;
    if stated.iter().all(|(_, v)| v.is_none()) {
        return Ok(out);
    }
    let rel = state(spool)?.get().framed_rows(py)?;
    let mut fiber: Option<Vec<String>> = None;
    for (name, value) in stated.iter() {
        let name: String = name.extract()?;
        let lacking = (0..rel.len()).any(|i| !rel.coords_named(&name).any(|c| c.held(i)));
        if value.is_none() || !lacking {
            continue;
        }
        let fiber = match &fiber {
            Some(f) => f,
            None => fiber.insert(
                fiber_names(spool)?
                    .iter()
                    .map(|x| x.extract())
                    .collect::<PyResult<_>>()?,
            ),
        };
        if fiber.contains(&name) {
            out.set_item(name, value)?;
        }
    }
    Ok(out)
}

/// Select on a coordinate some rows hold and the inventory defines
/// (`_select_partly_stated`): a row holding it by its own values, which
/// enrichment never overwrites, any other by the inventory's projection.
pub fn partly_selected<'py>(
    spool: &Bound<'py, PyAny>,
    name: &Bound<'py, PyAny>,
    value: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, usize)> {
    let py = spool.py();
    let one = PyDict::new(py);
    one.set_item(name, value)?;
    let s = state(spool)?;
    let rel = s.get().framed_rows(py)?;
    let key: String = name.extract()?;
    let lacking: Vec<bool> = (0..rel.len())
        .map(|i| !rel.coords_named(&key).any(|c| c.held(i)))
        .collect();
    if lacking.iter().all(|x| *x) {
        return channels(spool, &one, false, None);
    }
    let picked = super::select::plain(spool, None, Some(one.as_any()), false, false, None)?;
    let picked = state(&picked)?;
    picked.get().check(py)?;
    let matched: HashSet<i64> = picked
        .get()
        .engine(py, |v| v.ordered_ids())?
        .into_iter()
        .collect();
    let ids = rel.rows.patch_row.values();
    let keep: Vec<bool> = (0..rel.len())
        .map(|i| lacking[i] || matched.contains(&ids[i]))
        .collect();
    // the trim leaves the rows lacking the coordinate whole on load
    let trimmed = super::select::trimmed(spool, &one)?;
    let trimmed = restricted(&trimmed, ids, &keep)?;
    let judged: HashSet<i64> = (0..rel.len())
        .filter(|&i| lacking[i])
        .map(|i| ids[i])
        .collect();
    channels(&trimmed, &one, false, Some(&judged))
}

/// Expand the spool into one patch per value of an inventory coordinate.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#expand_by>.
#[pyfunction]
#[pyo3(signature = (spool, name, *, include = None, exclude = None, stamp = true))]
pub fn spool_expand_by<'py>(
    spool: &Bound<'py, PyAny>,
    name: &str,
    include: Option<Bound<'py, PyAny>>,
    exclude: Option<Bound<'py, PyAny>>,
    stamp: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    if spool.getattr("_inventory")?.is_none() {
        let msg = "Spool.expand_by needs an inventory to expand by: the values it expands into \
                   are the ones an inventory states along the fiber. Attach one with \
                   Spool.attach_inventory.";
        return Err(dascore(py, "ParameterError", msg));
    }
    if !fiber_names(spool)?
        .iter()
        .any(|x| x.eq(name).unwrap_or(false))
    {
        let msg = format!(
            "'{name}' is not a coordinate the attached inventory defines along the fiber, so \
             there is nothing to expand by. Inventory.get_names().coords lists the names it \
             could."
        );
        return Err(dascore(py, "InvalidSpoolQueryError", msg));
    }
    let module = py.import("dascore.core._spool_inventory")?;
    let placed = Placed::of(spool, "distance", true)?;
    if stamp {
        module.call_method1("check_stampable", (name, placed.s.get().frame(py)?))?;
    }
    let n = placed.rel().len();
    let c = &placed.contexts;
    let (firsts, of) = placed.alike(py, &c.codes)?;
    let frame = framed(py, placed.s.get(), placed.rel(), &firsts)?;
    let contexts = objects(
        py,
        firsts
            .iter()
            .map(|&f| c.distinct[c.codes[f]].clone())
            .collect(),
    )?;
    let keep = module.call_method1("glob_filter", (include, exclude))?;
    let inventory = super::inventory::read(&spool.getattr("_inventory")?)?;
    let found = module.call_method1(
        "resolve_split_pieces",
        (inventory, contexts, frame, name, keep),
    )?;
    let reasons: Vec<Bound<'py, PyAny>> = found.get_item(2)?.extract()?;
    let reasons: Vec<_> = of.iter().map(|&k| reasons[k].clone()).collect();
    placed.refuse(
        py,
        &reasons,
        &module.getattr("UNPLACEABLE")?.extract::<String>()?,
    )?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("along_fiber", true)?;
    let outside = module
        .getattr("unjudged_rows")?
        .call((c.array(py)?,), Some(&kwargs))?;
    let outside: Vec<bool> = c.fanned(&outside)?.extract()?;
    resolution::unjudged(py, outside.iter().filter(|x| **x).count())?;
    let dim = found.get_item(0)?;
    if dim.is_none() {
        return restricted(spool, placed.ids(), &vec![false; n]);
    }
    let dim: String = dim.extract()?;
    let placed = placed.along(spool, &dim)?;
    let rows: Vec<Bound<'py, PyAny>> = found.get_item(1)?.extract()?;
    let (mut pieces, mut marks) = (vec![], vec![]);
    for i in 0..n {
        let mut row = vec![];
        for pair in rows[of[i]].try_iter()? {
            let pair = pair?;
            row.push(piece(&pair.get_item(1)?, false)?);
            marks.push(pair.get_item(0)?);
        }
        pieces.push(row);
    }
    let stamp = match stamp {
        true => Some((name, stamped(py, &marks)?)),
        false => None,
    };
    placed.subdivided(spool, &dim, pieces, (true, stamp))
}

/// The values a split stamps, one column per kind they hold (text,
/// booleans, numbers), each blank where a value is of another: a group may
/// hold one kind on one path and another on the next.
fn stamped<'py>(py: Python<'py>, values: &[Bound<'py, PyAny>]) -> PyResult<Vec<Stamp>> {
    let np = crate::convert::numpy(py)?;
    let flags = PyTuple::new(
        py,
        [python!(py, "builtins", "bool")?, &np.getattr("bool_")?],
    )?;
    let kind = |x: &Bound<'py, PyAny>| -> PyResult<u8> {
        Ok(match () {
            _ if x.is_instance(&flags)? => 0,
            _ if x.is_instance_of::<pyo3::types::PyString>() => 1,
            _ => 2,
        })
    };
    let kinds: Vec<u8> = values.iter().map(kind).collect::<PyResult<_>>()?;
    let mut out = vec![];
    for k in [0, 1, 2].into_iter().filter(|k| kinds.contains(k)) {
        let of = |x: &Bound<'py, PyAny>, at: u8| if at == k { Some(x.clone()) } else { None };
        let picked: Vec<_> = values
            .iter()
            .zip(&kinds)
            .map(|(x, &at)| of(x, at))
            .collect();
        out.push(match k {
            0 => Stamp::Bool(picked.iter().map(pick).collect()),
            1 => Stamp::Str(picked.iter().map(pick).collect()),
            _ => Stamp::Float(picked.iter().map(pick).collect()),
        });
    }
    Ok(out)
}

/// A value of one kind, None where blank.
fn pick<'py, T: for<'a> FromPyObject<'a, 'py>>(x: &Option<Bound<'py, PyAny>>) -> Option<T> {
    x.as_ref().and_then(|v| v.extract().ok())
}

/// Return a spool the inventory describes exactly, patch for patch.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#conform_to_inventory>.
#[pyfunction]
#[pyo3(signature = (spool, *, on_unresolved = Maybe::Omitted))]
pub fn spool_conform_to_inventory<'py>(
    spool: &Bound<'py, PyAny>,
    on_unresolved: Maybe<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let policy = on_unresolved.or(pyo3::types::PyString::new(py, "raise").into_any());
    python!(py, "dascore", "Spool")?
        .getattr("_check_inventory_policy")?
        .call1((spool, &policy, "conform_to_inventory"))?;
    let module = py.import("dascore.core._spool_inventory")?;
    // conformed by epochs alone, as dascore resolves no contexts for it
    let placed = Placed::of(spool, "time", false)?;
    let n = placed.rel().len();
    let none = module.getattr("NO_EPOCHS")?;
    let epochs = resolution::asked(
        spool,
        placed.s.get(),
        placed.rel(),
        "resolve_row_epochs",
        none,
    )?;
    let epochs: Vec<Bound<'py, PyAny>> = epochs
        .codes
        .iter()
        .map(|&k| epochs.distinct[k].clone())
        .collect();
    let conflicts = module.call_method1("acquisition_conflicts", (PyList::new(py, &epochs)?,))?;
    placed.refuse(
        py,
        &conflicts.extract::<Vec<_>>()?,
        "span a change of acquisition, which subdividing cannot reconcile; select the side \
         you want, or correct the inventory",
    )?;
    let mut described: Vec<bool> = epochs
        .iter()
        .map(|e| e.getattr("described")?.is_truthy())
        .collect::<PyResult<_>>()?;
    let rows: Vec<usize> = (0..n).filter(|&i| described[i]).collect();
    let candidates = framed(py, placed.s.get(), placed.rel(), &rows)?;
    let cuts = PyList::new(
        py,
        rows.iter()
            .map(|&i| epochs[i].getattr("cuts"))
            .collect::<PyResult<Vec<_>>>()?,
    )?;
    let unsplit = module.call_method1("unsubdividable", (&candidates, &cuts, "time"))?;
    let mut reasons = vec![py.None().into_bound(py); n];
    for (k, r) in rows.iter().zip(unsplit.try_iter()?) {
        reasons[*k] = r?;
    }
    placed.refuse(
        py,
        &reasons,
        "must be subdivided at an epoch boundary but state no time step to find their \
         samples with",
    )?;
    let any_cut = cuts.iter().any(|x| x.is_truthy().unwrap_or(false));
    let split = match any_cut {
        true => Some(
            python!(py, "dascore.utils.chunk_plan", "subdivision_pieces")?.call1((
                &candidates,
                &cuts,
                "time",
            ))?,
        ),
        false => None,
    };
    let mut pieces: Vec<Pieces> = vec![vec![]; n];
    for (index, &row) in rows.iter().enumerate() {
        let (starts, these) = match &split {
            // only a row with cuts has its pieces read, as instants
            Some(split) if cuts.get_item(index)?.is_truthy()? => {
                let these = split.get_item(index)?;
                let starts: Vec<Bound<'py, PyAny>> = these
                    .try_iter()?
                    .map(|p| p?.get_item(0))
                    .collect::<PyResult<_>>()?;
                (starts, pieces_of(&these, true)?)
            }
            _ => (vec![], placed.envelope("time", row).into_iter().collect()),
        };
        described[row] = !epochs[row]
            .call_method1("pathless", (starts,))?
            .is_truthy()?;
        if described[row] {
            pieces[row] = these;
        }
    }
    if described.iter().any(|d| !d) {
        let gone: Vec<bool> = described.iter().map(|d| !d).collect();
        let report = module.getattr("report_unconformed")?;
        resolution::said(py, || {
            report
                .call1((placed.paths(py, Some(&gone))?, &policy))
                .map(drop)
        })?;
    }
    placed.subdivided(spool, "time", pieces, (any_cut, None))
}
