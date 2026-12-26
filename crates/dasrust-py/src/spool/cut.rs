//! `Spool.cut`: one lazy patch per window, its pieces joined across the
//! patches it reaches as `chunk` joins them (dascore's `Spool.cut`). Each
//! group of rows holding the same dimensions is cut into pieces along the
//! dimension its rows start in the most places, an earlier row owning the
//! samples it shares with a later one (rule 6); the first pass joins the
//! pieces of a window alike on every other dimension straight from their
//! sources, and each later pass, along another dimension, joins what the
//! one before made. Outputs state their window and come in window order.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::Array;
use dasrust_core::assemble::Merge;
use dasrust_core::plan::along::Origin;
use dasrust_core::plan::cells::{Key, envelope_values, frame_columns};
use dasrust_core::plan::cut::{self, Parts, STAMPS, Stamp};
use dasrust_core::plan::output::{Conflict, Member, Plan};
use dasrust_core::plan::police::policed;
use dasrust_core::plan::windows::{self as core_windows, Piece};
use dasrust_core::relation::Relation;
use dasrust_core::relation::defs::Bound as End;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString, PyTuple};

use super::chunk::{self, Frames, Over, merge_plan, presented, unemptied};
use super::report::config_kinds;
use super::windows::{Layer, Pieces, layer, pieces};
use super::{Source, State, spool_holding, spool_of, state, with_ids};
use crate::errors::{Raised, dascore};
use crate::py::Maybe;

/// One window: per dimension it bounds, its bounds as given.
type Window<'py> = Vec<(String, Bound<'py, PyAny>)>;

/// The attrs a cut's windows state, each by name, one value per window.
type Stamps = Vec<(&'static str, Stamp)>;

/// A join pass: the rows it plans over, its plan, the options its outputs
/// merge with, and each row's window.
type Pass = (Over, Plan, Option<Merge>, Vec<usize>);

/// Return one lazy patch per window, from explicit windows or annotations.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#cut>.
#[pyfunction]
#[pyo3(signature = (spool, annotations = None, /, *, tolerance = None, max_shift = None, conflict = Maybe::Omitted, **kwargs))]
pub fn spool_cut<'py>(
    spool: &Bound<'py, PyAny>,
    annotations: Option<Bound<'py, PyAny>>,
    tolerance: Option<Bound<'py, PyAny>>,
    max_shift: Option<Bound<'py, PyAny>>,
    conflict: Maybe<'py>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let s = state(spool)?;
    s.get().check(py)?;
    let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
    let rel = s.get().framed_rows(py)?;
    let groups = groups(&rel);
    let mut present: Vec<String> = groups.iter().flat_map(|(h, _)| h.clone()).collect();
    present.sort();
    present.dedup();
    let annotations = annotations.filter(|a| !a.is_none());
    if let Some(a) = &annotations
        && !a.is_instance(python!(py, "dascore", "AnnotationSet")?)?
    {
        let msg = "cut's windows are keywords, eg cut(time=windows); its only positional \
                   argument is an annotation set.";
        return Err(dascore(py, "ParameterError", msg));
    }
    let (windows, stamps) = match &annotations {
        None => {
            let windows = window_rows(py, &kwargs, &present)?;
            let rows = (0..windows.len() as i64).map(Some).collect();
            (windows, vec![("window", Stamp::Num(rows))])
        }
        Some(a) => annotation_windows(py, a, &present, &kwargs)?,
    };
    let conflict = conflict.or(PyString::new(py, "raise").into_any());
    python!(py, "dasrust._borrowed", "validate_conflict")?.call1((&conflict,))?;
    // a cut replaces every cut label: its own kind's, and the other's blank
    let own = |x: &&str| stamps.iter().any(|(n, _)| n == x);
    let shown = s.get().presented(py);
    let blank = STAMPS
        .into_iter()
        .filter(|x| !own(x) && (rel.frames_attr(x) || shown.iter().any(|n| n == x)))
        .collect();
    let cut = Cut {
        windows,
        stamps,
        blank,
        tolerance,
        max_shift,
        conflict,
    };
    let mut parts = vec![];
    for (have, rows) in &groups {
        // patches of no dimensions are left out of a cut
        if have.is_empty() {
            continue;
        }
        let asks: Vec<usize> = (0..cut.windows.len())
            .filter(|&w| cut.windows[w].iter().all(|(d, _)| have.contains(d)))
            .collect();
        if asks.is_empty() {
            continue;
        }
        let part = match rows.len() == rel.len() {
            true => s.clone(),
            false => {
                let ids = rows.iter().map(|&i| rel.rows.patch_row.value(i)).collect();
                Bound::new(py, s.get().derive(py, with_ids(s.get(), ids), None))?
            }
        };
        parts.extend(cut.group(py, &part, have, &asks)?);
    }
    let spools: Vec<_> = parts
        .iter()
        .map(|p| spool_holding(spool, p.state.bind(py).clone()))
        .collect::<PyResult<_>>()?;
    let out = match spools.as_slice() {
        [] => return spool_of(spool, cut.empty(py, &s, &rel)?),
        [one] => one.clone(),
        many => super::union::union_of(&spool.get_type().into_any(), many)?,
    };
    cut.ordered(py, &out, &parts, &rel, &present)
}

/// The rows by the dimensions they hold, sorted by name, in the order
/// each set is first held.
fn groups(rel: &Relation) -> Vec<(Vec<String>, Vec<usize>)> {
    let mut out: Vec<(Vec<String>, Vec<usize>)> = vec![];
    for i in 0..rel.len() {
        let dims = rel.rows.dims.is_valid(i).then(|| rel.rows.dims.value(i));
        let mut have: Vec<String> = dims.unwrap_or("").split(',').map(String::from).collect();
        have.retain(|d| !d.is_empty());
        have.sort();
        match out.iter_mut().find(|(h, _)| *h == have) {
            Some((_, rows)) => rows.push(i),
            None => out.push((have, vec![i])),
        }
    }
    out
}

/// Explicit windows, one per row of the `(n, 2)` arrays, each bounding the
/// dimensions it is not open on, other forms refused, by dascore's
/// `_window_rows`.
fn window_rows<'py>(
    py: Python<'py>,
    kwargs: &Bound<'py, PyDict>,
    present: &[String],
) -> PyResult<Vec<Window<'py>>> {
    let present = pyo3::types::PySet::new(py, present)?;
    let rows = python!(py, "dasrust._borrowed", "_window_rows")?.call1((kwargs, present))?;
    let mut windows = vec![];
    for row in rows.try_iter()? {
        let row = row?.cast_into::<PyDict>()?;
        let bounds = row.iter().map(|(k, v)| Ok((k.extract()?, v)));
        windows.push(bounds.collect::<PyResult<_>>()?);
    }
    Ok(windows)
}

/// An annotation set's windows and their stamps: each feature, lone rows
/// included, cut to its bounds along the dimensions it constrains, the
/// ends which are values padded (`_annotation_windows`). A feature at a
/// single value with no pad, or bounding a dimension no patch has, is
/// refused before any planning; one holding an empty range gives none.
fn annotation_windows<'py>(
    py: Python<'py>,
    annotations: &Bound<'py, PyAny>,
    present: &[String],
    pads: &Bound<'py, PyDict>,
) -> PyResult<(Vec<Window<'py>>, Stamps)> {
    let extents = annotations.call_method0("_extents")?;
    let (bounds, closed) = (extents.get_item(0)?, extents.get_item(1)?);
    let dims: Vec<String> = annotations.getattr("dims")?.extract()?;
    let mut padded = HashMap::new();
    for (dim, pad) in pads.iter() {
        let dim: String = dim.extract()?;
        let known = dims.contains(&dim) && present.contains(&dim);
        let kind = |d: &str| -> PyResult<String> {
            let column = bounds.get_item(format!("{d}_min"))?;
            column.getattr("dtype")?.getattr("kind")?.extract()
        };
        let timed = known && matches!(kind(&dim)?.as_str(), "m" | "M");
        let pad = python!(py, "dasrust._borrowed", "_cut_pad")?.call1((&dim, pad, known, timed))?;
        padded.insert(dim.clone(), (pad.get_item(0)?, pad.get_item(1)?));
    }
    let isna = python!(py, "pandas", "isna")?;
    let blank = |x: &Bound<'py, PyAny>| -> PyResult<bool> { isna.call1((x,))?.is_truthy() };
    let value = |column: String, k: usize| -> PyResult<bool> {
        closed.get_item(column)?.get_item(k)?.is_truthy()
    };
    let (mut windows, mut features, mut lone) = (vec![], vec![], vec![]);
    let rows = bounds.call_method1("to_dict", ("records",))?;
    for (k, row) in rows.try_iter()?.enumerate() {
        let row = row?;
        let (feature, annotation) = (row.get_item("feature_id")?, row.get_item("annotation")?);
        let name = match blank(&annotation)? {
            true => feature.str()?.to_string(),
            false => format!("annotation {}", annotation.str()?),
        };
        let mut window: Option<Window<'py>> = Some(vec![]);
        for dim in &dims {
            let mut low = row.get_item(format!("{dim}_min"))?;
            let mut high = row.get_item(format!("{dim}_max"))?;
            if blank(&low)? {
                continue; // the feature spans it
            }
            if !present.contains(dim) {
                let dim = PyString::new(py, dim).repr()?;
                let msg = format!("{name} constrains {dim}, which the spool lacks.");
                return Err(dascore(py, "ParameterError", msg));
            }
            let shut = value(format!("{dim}_max"), k)?;
            let pad = padded.get(dim);
            if pad.is_none() && shut && low.eq(&high)? {
                let msg = format!("{name} is a single {dim}; pass {dim}=(before, after).");
                return Err(dascore(py, "ParameterError", msg));
            }
            if let Some((before, after)) = pad {
                if value(format!("{dim}_min"), k)? {
                    low = low.add(before)?;
                }
                if shut {
                    high = high.add(after)?;
                }
            }
            let held = shut || low.lt(&high)?;
            let ends = PyTuple::new(py, [low, high])?.into_any();
            window = window.filter(|_| held).map(|mut w| {
                w.push((dim.clone(), ends));
                w
            });
        }
        if let Some(w) = window {
            windows.push(w);
            features.push(Some(match blank(&feature)? {
                true => String::new(),
                false => feature.str()?.to_string(),
            }));
            lone.push(match blank(&annotation)? {
                true => None,
                false => Some(annotation.extract::<i64>()?),
            });
        }
    }
    let stamps = vec![
        ("feature_id", Stamp::Str(features)),
        ("annotation", Stamp::Num(lone)),
    ];
    Ok((windows, stamps))
}

/// A cut's request: its windows, what each states, and how pieces join.
struct Cut<'py> {
    windows: Vec<Window<'py>>,
    stamps: Stamps,
    /// The other kind's stamps the rows held, which the cut blanks.
    blank: Vec<&'static str>,
    tolerance: Option<Bound<'py, PyAny>>,
    max_shift: Option<Bound<'py, PyAny>>,
    conflict: Bound<'py, PyAny>,
}

/// The dimensions of a group's rows.
struct Dims {
    /// Those its pieces join along, the one they are planned along first.
    along: Vec<String>,
    /// Those holding text, which has no order to join along, that no window
    /// bounds.
    texts: Vec<String>,
}

impl Dims {
    /// The dimensions pieces join along beside `dim`.
    fn beside(&self, dim: &str) -> Vec<&String> {
        let mut others: Vec<&String> = self.along.iter().filter(|x| *x != dim).collect();
        others.sort();
        others
    }

    /// The columns pieces that join along `dim` share: the ends of every
    /// other dimension, and the steps of those pieces join along.
    fn alike(&self, dim: &str) -> (Vec<String>, Vec<String>) {
        let mut others = self.beside(dim);
        let steps = others.iter().map(|x| format!("{x}_step")).collect();
        others.extend(&self.texts);
        (ends(&others), steps)
    }
}

/// The columns of the dimensions' ends.
fn ends(dims: &[&String]) -> Vec<String> {
    let both = |x: &&String| [format!("{x}_min"), format!("{x}_max")];
    dims.iter().flat_map(both).collect()
}

/// A layer of a group's cut: its spool state, and each output's window.
struct Made {
    state: Py<State>,
    windows: Vec<usize>,
}

/// What a join plans over: the rows, its frame's candidates, where the
/// rows' samples count from, the dimensions whose identities are stale,
/// and each row's window.
struct Joining<'a> {
    rel: &'a Relation,
    cands: &'a Relation,
    origins: &'a [Origin],
    trimmed: &'a [String],
    windows: &'a [usize],
}

impl<'py> Cut<'py> {
    /// The window `w` bounds `dim`.
    fn bounds(&self, w: usize, dim: &str) -> bool {
        self.windows[w].iter().any(|(d, _)| d == dim)
    }

    /// Each of these windows' stamps as a row's, the blanked ones too.
    fn columns(&self, of: &[usize]) -> Vec<(&str, Stamp)> {
        let mut out: Vec<(&str, Stamp)> = self
            .stamps
            .iter()
            .map(|(name, values)| (*name, values.picked(of)))
            .collect();
        for name in &self.blank {
            let blank = match *name {
                "feature_id" => Stamp::Str(vec![None; of.len()]),
                _ => Stamp::Num(vec![None; of.len()]),
            };
            out.push((*name, blank));
        }
        out
    }

    /// What a layer of the cut holds beyond its plan.
    fn layered(&self, merge: Option<Merge>) -> PyResult<Layer> {
        let own = self.stamps.iter().map(|(n, _)| *n);
        Ok(Layer {
            conflict: Some(Conflict::named(&self.conflict.extract::<String>()?)),
            merge,
            stamps: own
                .chain(self.blank.iter().copied())
                .map(String::from)
                .collect(),
        })
    }

    /// The cut of one group of rows, holding the dimensions `have`, by
    /// the windows `asks`; None where no window holds a sample of them.
    fn group(
        &self,
        py: Python<'py>,
        s: &Bound<'py, State>,
        have: &[String],
        asks: &[usize],
    ) -> PyResult<Option<Made>> {
        let dims = self.dims(&*s.get().framed_rows(py)?, have, asks);
        let Some(main) = dims.along.first() else {
            let msg = format!(
                "cut joins patches along the dimensions which hold no text; some hold only {}.",
                dims.texts.join(", ")
            );
            return Err(dascore(py, "ParameterError", msg));
        };
        let mut frames = unemptied(py, s, presented(py, s, main)?, main)?;
        // the labels an earlier cut stated are replaced
        frames.over.working = Arc::new(cut::unstamped((*frames.over.working).clone()));
        // pieces never span a hole: rows are cut between their runs first
        let (over, parts) = segmented(py, frames, &dims.along)?;
        let found = PyDict::new(py);
        let ranges = python!(py, "dasrust._borrowed", "ExplicitRanges")?;
        let open = PyTuple::new(py, [py.None(), py.None()])?.into_any();
        for x in &dims.along {
            let rows = asks.iter().map(|&w| {
                let bound = self.windows[w].iter().find(|(d, _)| d == x);
                bound.map_or(open.clone(), |(_, b)| b.clone())
            });
            found.set_item(x, ranges.call1((PyTuple::new(py, rows)?,))?)?;
        }
        let (cands, origins) = (over.cands.clone(), over.origins.clone());
        let planned = over.working.clone();
        let own = |_: &Relation, asked: &[core_windows::Dim], pieces: &mut Vec<Piece>| {
            cut::begun(&planned, main, pieces);
            let rows = (&*planned, &*cands, origins.as_slice());
            self.owned(py, rows, &dims, &asked[0].spans, pieces)
        };
        let mut made = pieces(py, s.get(), over, &dims.along, &found, own)?;
        let of = |&i: &usize| planned.rows.patch_row.value(i);
        let kept: HashSet<i64> = made.cut.rows.iter().map(of).collect();
        let parts = parts
            .into_iter()
            .filter(|(_, rows)| !rows.is_disjoint(&kept));
        made.cut.trimmed.extend(parts.map(|(x, _)| x));
        if made.cut.pieces.is_empty() {
            return Ok(None);
        }
        let mut out = self.first_pass(py, s, &made, (asks, &dims))?;
        // a later pass joins pieces alike only once the one before joined
        let mut passes = dims.along.clone();
        let mut num = 1;
        while num < passes.len() {
            let dim = passes[num].clone();
            let prev = out.state.bind(py).clone();
            if let Some((next, joined)) = self.pass(py, &prev, &out.windows, &dims, &dim)? {
                if joined {
                    let mut again: Vec<String> = dims.along.clone();
                    again.retain(|x| *x != dim && !passes[num + 1..].contains(x));
                    passes.extend(again);
                }
                out = next;
            }
            num += 1;
        }
        Ok(Some(out))
    }

    /// The dimensions `have` of a group's rows, `rel`, cut by the windows
    /// `asks`.
    fn dims(&self, rel: &Relation, have: &[String], asks: &[usize]) -> Dims {
        let bounded = |x: &String| asks.iter().filter(|&&w| self.bounds(w, x)).count();
        let text = |x: &String| bounded(x) == 0 && cut::holds_text(rel, x);
        let (texts, mut along): (Vec<String>, Vec<String>) = have.iter().cloned().partition(text);
        if !along.is_empty() {
            let counts: Vec<usize> = along.iter().map(bounded).collect();
            let main = along.remove(cut::main_dim(rel, &along, &counts));
            along.insert(0, main);
        }
        Dims { along, texts }
    }

    /// Each window's pieces cut to the samples their rows own along the
    /// first dimension: where rows a window reaches overlap, an earlier
    /// row's samples are its own (`_owned`), as a merge of the rows judges.
    fn owned(
        &self,
        py: Python<'py>,
        (rel, cands, origins): (&Relation, &Relation, &[Origin]),
        dims: &Dims,
        spans: &[bool],
        pieces: &mut Vec<Piece>,
    ) -> PyResult<()> {
        let main = &dims.along[0];
        // windows reaching the same rows share their judgement
        let mut reach: HashMap<usize, Vec<usize>> = HashMap::new();
        for p in pieces.iter() {
            reach.entry(p.window).or_default().push(p.row);
        }
        let mut sets: HashMap<(Vec<usize>, bool), Vec<usize>> = HashMap::new();
        for (w, rows) in reach.into_iter().filter(|(_, r)| r.len() > 1) {
            sets.entry((rows, spans[w])).or_default().push(w);
        }
        let envelope = |i: usize| core_windows::envelope(rel, main, i);
        let units = |i: usize| {
            let col = rel.coords_named(main).find(|c| c.held(i));
            col.filter(|c| c.units.is_valid(i))
                .map(|c| c.units.value(i))
        };
        let mut group = kinds_of(py, rel, cands)?;
        group.extend(ends(&dims.beside(main)));
        let mut owned: HashMap<(usize, usize), Option<(End, End)>> = HashMap::new();
        for ((rows, spanned), windows) in sets {
            // envelopes compare as they stand only in one unit
            let one = rows.iter().all(|&i| units(i) == units(rows[0]));
            if one && !cut::overlapping(rows.iter().filter_map(|&i| envelope(i)).collect()) {
                continue;
            }
            let sub = rel.take(&rows);
            let shift = (!spanned).then(|| self.max_shift.clone()).flatten();
            let origins: Vec<_> = rows.iter().map(|&i| origins[i].clone()).collect();
            let (plan, _) = merge_plan(
                py,
                (&sub, cands),
                (main, &origins, &[]),
                (&group, &self.conflict),
                (None, shift),
            )?;
            let mut kept: HashMap<usize, (End, End)> = HashMap::new();
            for m in &plan.members {
                let (lo, hi) = in_own_units(py, &sub, main, m)?;
                let e = kept.entry(rows[m.row]).or_insert((lo.clone(), hi.clone()));
                (e.0, e.1) = (e.0.clone().min(lo), e.1.clone().max(hi));
            }
            for (&w, &i) in windows
                .iter()
                .flat_map(|w| rows.iter().map(move |i| (w, i)))
            {
                owned.insert((w, i), kept.get(&i).cloned());
            }
        }
        pieces.retain_mut(|p| {
            let Some(own) = owned.get(&(p.window, p.row)) else {
                return true;
            };
            let Some((lo, hi)) = own.clone() else {
                return false;
            };
            let cut = match p.cuts[0].clone() {
                Some((a, b)) => (a.max(lo), b.min(hi)),
                None if Some((lo.clone(), hi.clone())) == envelope(p.row) => return true,
                None => (lo, hi),
            };
            let kept = cut.0 <= cut.1;
            p.cuts[0] = Some(cut);
            kept
        });
        Ok(())
    }

    /// The pieces as one plan from their sources: each window's joined
    /// along the first dimension where alike on the others, else alone.
    /// The join is planned over the pieces as outputs, which state each
    /// its slice of its row's grid, then made of their rows (`_composed`).
    fn first_pass(
        &self,
        py: Python<'py>,
        s: &Bound<'py, State>,
        made: &Pieces,
        (asks, dims): (&[usize], &Dims),
    ) -> PyResult<Made> {
        let (over, made) = (&made.over, &made.cut);
        let main = &made.names[0];
        let of: Vec<usize> = made.pieces.iter().map(|p| asks[p.window]).collect();
        let rel = cut::stamped(made.rel.clone(), &self.columns(&of));
        let policed = policed(&rel, &over.cands, main);
        let origins: Vec<_> = made.rows.iter().map(|&i| over.origins[i].clone()).collect();
        let alone = core_windows::plan(&rel, (main, &origins), &made.first, policed);
        let at = (over, made.rows.as_slice());
        let trims = (main.as_str(), made.later(), &made.trimmed);
        let pieces = layer(
            py,
            s,
            at,
            trims.clone(),
            rel.clone(),
            alone.clone(),
            self.layered(None)?,
        )?;
        let pieces = Bound::new(py, pieces)?;
        let mut rows = chunk::over(py, &pieces, main)?.over;
        let from = (&*over.working, made.rows.as_slice());
        let names = (made.names.as_slice(), &made.trimmed);
        rows.working = Arc::new(cut::riding(&rows.working, from, names));
        let Some((_, mut plan, merge, _)) = self.planned(py, (&pieces, rows), &of, dims, main)?
        else {
            return Ok(Made {
                state: pieces.unbind(),
                windows: of,
            });
        };
        // each member is its piece's row, cut along the join as planned
        for m in plan.members.iter_mut() {
            let piece = &alone.members[m.row];
            m.modified |= piece.modified;
            m.units = m.units.clone().or_else(|| piece.units.clone());
        }
        let windows = outputs_windows(&plan, &of);
        let state = layer(py, s, at, trims, rel, plan, self.layered(merge)?)?;
        Ok(Made {
            state: Bound::new(py, state)?.unbind(),
            windows,
        })
    }

    /// The pass along `dim` over what the one before made: None where no
    /// two of its outputs can join; with the new layer, whether it joined
    /// any.
    fn pass(
        &self,
        py: Python<'py>,
        prev: &Bound<'py, State>,
        windows: &[usize],
        dims: &Dims,
        dim: &str,
    ) -> PyResult<Option<(Made, bool)>> {
        let one = [dim.to_string()];
        let (over, _) = segmented(py, chunk::over(py, prev, dim)?, &one)?;
        let planned = self.planned(py, (prev, over), windows, dims, dim)?;
        let Some((over, plan, merge, of)) = planned else {
            return Ok(None);
        };
        let rel = over.rel.clone();
        let joined = plan.outputs.len() < rel.len();
        let windows = outputs_windows(&plan, &of);
        let rows: Vec<usize> = (0..rel.len()).collect();
        let none = HashSet::new();
        let at = (&over, rows.as_slice());
        let with = self.layered(merge)?;
        let state = layer(
            py,
            prev,
            at,
            (dim, vec![], &none),
            (*rel).clone(),
            plan,
            with,
        )?;
        let made = Made {
            state: Bound::new(py, state)?.unbind(),
            windows,
        };
        Ok(Some((made, joined)))
    }

    /// The join along `dim` of the outputs of `prev`, `over` its rows, each
    /// of the window `windows` gives it: the rows planned over, the plan, the
    /// options its outputs merge with, and each row's window; None where no
    /// two rows can join.
    fn planned(
        &self,
        py: Python<'py>,
        (prev, over): (&Bound<'py, State>, Over),
        windows: &[usize],
        dims: &Dims,
        dim: &str,
    ) -> PyResult<Option<Pass>> {
        let rel = over.working.clone();
        let of: Vec<usize> = (0..rel.len())
            .map(|i| windows[(rel.rows.patch_row.value(i) - 1) as usize])
            .collect();
        let trimmed: Vec<String> = over
            .trimmed(prev.get().residuals(py)?)
            .into_iter()
            .collect();
        let at = Joining {
            rel: &rel,
            cands: &over.cands,
            origins: &over.origins,
            trimmed: &trimmed,
            windows: &of,
        };
        let Some((plan, merge)) = self.joined(py, &at, dims, dim)? else {
            return Ok(None);
        };
        Ok(Some((over, plan, merge, of)))
    }

    /// The plan joining the rows of one window alike on every dimension
    /// but `dim` along it, the caller's seam options applying to windows
    /// bounding it, the rest each its own output (`_joined`); None where
    /// no two rows can join. With it, the options its outputs merge with,
    /// the first part's, as dascore's stacked plan keeps them.
    fn joined(
        &self,
        py: Python<'py>,
        at: &Joining<'_>,
        dims: &Dims,
        dim: &str,
    ) -> PyResult<Option<(Plan, Option<Merge>)>> {
        let rel = at.rel;
        let (alike, steps) = dims.alike(dim);
        let columns: Vec<Vec<Key>> = alike
            .iter()
            .map(|c| envelope_values(rel, c, None, true).unwrap_or_default())
            .collect();
        let keys: Vec<Vec<Key>> = (0..rel.len())
            .map(|i| {
                let ends = columns
                    .iter()
                    .map(|c| c.get(i).cloned().unwrap_or(Key::Missing));
                std::iter::once(Key::Ticks(at.windows[i] as i64, false))
                    .chain(ends)
                    .collect()
            })
            .collect();
        let many = cut::shared(&keys);
        if !many.iter().any(|x| *x) {
            return Ok(None);
        }
        let mut group = kinds_of(py, rel, at.cands)?;
        group.extend(
            self.stamps
                .iter()
                .map(|(n, _)| n.to_string())
                .filter(|n| rel.frames_attr(n)),
        );
        group.extend(alike.into_iter().chain(steps));
        let (mut plans, mut merge) = (vec![], None);
        for bounding in [true, false] {
            let keep: Vec<bool> = (0..rel.len())
                .map(|i| many[i] && self.bounds(at.windows[i], dim) == bounding)
                .collect();
            if !keep.contains(&true) {
                continue;
            }
            let seams = match bounding {
                true => (self.tolerance.clone(), self.max_shift.clone()),
                false => (None, None),
            };
            let rows = (&cut::among(rel, &keep), at.cands);
            let options = (dim, at.origins, at.trimmed);
            let grouping = (group.as_slice(), &self.conflict);
            let unit_error = python!(py, "dascore.exceptions", "UnitError")?;
            let (plan, options) = match merge_plan(py, rows, options, grouping, seams.clone()) {
                // a tolerance with units joins dimensions of its kind only
                Err(e) if seams.0.is_some() && e.is_instance(py, unit_error) => {
                    merge_plan(py, rows, options, grouping, (None, seams.1))?
                }
                x => x?,
            };
            merge.get_or_insert(options);
            plans.push(plan);
        }
        let rest: Vec<bool> = many.iter().map(|x| !x).collect();
        if rest.contains(&true) {
            let policed = policed(rel, at.cands, dim);
            let alone = core_windows::plan(rel, (dim, at.origins), &vec![None; rel.len()], policed);
            plans.push(cut::only(alone, &rest));
        }
        Ok(Some((cut::stacked(plans), merge)))
    }

    /// No output, the stamps' columns stated all the same.
    fn empty(&self, py: Python<'py>, s: &Bound<'py, State>, rel: &Relation) -> PyResult<State> {
        let none = rel.take(&[]);
        let plan = core_windows::plan(&none, ("", &[]), &[], vec![]);
        let mut over = presented(py, s, "")?;
        over.take(&[]);
        let at = (&over, &[][..]);
        layer(
            py,
            s,
            at,
            ("", vec![], &HashSet::new()),
            none,
            plan,
            self.layered(None)?,
        )
    }

    /// The spool's outputs in window order, each window's in the order of
    /// their least labels along the dimensions starting in the most places.
    fn ordered(
        &self,
        py: Python<'py>,
        out: &Bound<'py, PyAny>,
        parts: &[Made],
        rel: &Relation,
        present: &[String],
    ) -> PyResult<Bound<'py, PyAny>> {
        let s = state(out)?;
        let got = s.get().framed_rows(py)?;
        let at = |rows: &Relation, i: usize| (rows.rows.patch_row.value(i) - 1) as usize;
        let rank: Vec<usize> = (0..got.len())
            .map(|i| match &s.get().source {
                Source::Union(u) => {
                    let o = u.origins[at(&got, i)];
                    parts[o.part].windows[at(&u.parts[o.part].1, o.row)]
                }
                _ => parts[0].windows[at(&got, i)],
            })
            .collect();
        let mut dims: Vec<(usize, &String)> = present
            .iter()
            .map(|x| (cut::distinct_starts(rel, x), x))
            .collect();
        dims.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
        let dims: Vec<String> = dims.into_iter().map(|(_, x)| x.clone()).collect();
        let order = cut::ranked(&got, &rank, &dims);
        if order.iter().enumerate().all(|(k, &i)| k == i) {
            return Ok(out.clone());
        }
        let ids = order.iter().map(|&i| got.rows.patch_row.value(i)).collect();
        spool_of(out, s.get().derive(py, with_ids(s.get(), ids), None))
    }
}

/// The rows cut between the runs they hold along each of `names`, and by
/// the dimension the patches it cuts (`cut::parts`): the first, and others
/// where it cuts any.
fn segmented(
    py: Python<'_>,
    mut frames: Frames<'_, '_>,
    names: &[String],
) -> PyResult<(Over, Parts)> {
    let mut parts = Parts::from([(names[0].clone(), HashSet::new())]);
    for x in names {
        frames.cut(x, false).raised(py)?;
        let over = &mut frames.over;
        let segments = cut::segments(&over.working, x);
        if segments.iter().all(|(_, c)| c.is_none()) {
            continue;
        }
        let (positions, runs): (Vec<usize>, Vec<_>) = segments.into_iter().unzip();
        over.take(&positions);
        let mut rows = cut::split((*over.working).clone(), x, &runs);
        let of = cut::parts(&rows, &over.rel, x);
        if *x == names[0] || !of.is_empty() {
            rows = cut::parted(rows, &over.rel, x);
            parts.insert(x.clone(), of);
        }
        over.working = Arc::new(rows);
        // along the plan's dimension a segment's samples count from its
        // run's first label
        for (k, run) in runs.into_iter().enumerate().filter(|_| *x == names[0]) {
            if let Some(run) = run {
                over.origins[k] = run.first.map_or(Origin::Unplaced, Origin::Label);
            }
        }
    }
    frames.sources.warn()?;
    let mut over = frames.over;
    over.rel = Arc::new(cut::published(&over.working, &over.rel, names, &parts));
    Ok((over, parts))
}

/// A member's ends in its row's own units, which a plan may state in
/// others.
fn in_own_units(py: Python<'_>, rel: &Relation, name: &str, m: &Member) -> PyResult<(End, End)> {
    let own = rel
        .coords_named(name)
        .find(|c| c.held(m.row) && c.units.is_valid(m.row))
        .map(|c| c.units.value(m.row));
    match (own, m.units.as_deref(), &m.lo, &m.hi) {
        (Some(to), Some(from), End::Num(lo), End::Num(hi)) if to != from => {
            let back = |x: f64| -> PyResult<End> {
                let value = x.into_pyobject(py)?.into_any();
                Ok(End::Num(
                    super::report::convert(py, &value, to, from)?.extract()?,
                ))
            };
            Ok((back(*lo)?, back(*hi)?))
        }
        _ => Ok((m.lo.clone(), m.hi.clone())),
    }
}

/// Each output's window: its first member's.
fn outputs_windows(plan: &Plan, of: &[usize]) -> Vec<usize> {
    let at: HashMap<i64, usize> = plan
        .outputs
        .iter()
        .enumerate()
        .map(|(j, o)| (o.id, j))
        .collect();
    let mut out: Vec<Option<usize>> = vec![None; plan.outputs.len()];
    for m in &plan.members {
        out[at[&m.output]].get_or_insert(of[m.row]);
    }
    out.into_iter().map(|w| w.unwrap_or_default()).collect()
}

/// The kinds of patch the config names, where the frame holds them.
fn kinds_of(py: Python<'_>, rel: &Relation, cands: &Relation) -> PyResult<Vec<String>> {
    let columns = frame_columns(rel, cands);
    let (kinds, _) = config_kinds(py)?;
    Ok(kinds.into_iter().filter(|k| columns.contains(k)).collect())
}
