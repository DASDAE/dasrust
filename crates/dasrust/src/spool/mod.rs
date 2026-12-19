//! Spools: patches gathered, selected and loaded as dascore's spool does.
//!
//! A spool is a view of the catalog over a base of rows, a row a patch,
//! and the selections made of it since. A selection narrows the view: its
//! attrs and coordinate ranges become the view's predicates, which keep
//! the rows that could hold a match, and its coordinate ranges and samples
//! enter the view's log, which trims each row's envelopes as the patch
//! will be trimmed. A member is its row's patch with each selection of the
//! log applied in turn by `Patch::select`, as dascore applies its residual
//! selections to a loaded patch.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use dasrust_core::catalog::live::SCHEME;
use dasrust_core::catalog::replay::SourceRuns;
use dasrust_core::catalog::residual::trimmed_by;
use dasrust_core::catalog::view::{Memory, Meta, Spec, View, meta_of};
use dasrust_core::coords::Coord;
use dasrust_core::error::Kind;
use dasrust_core::plan::derived::identity;
use dasrust_core::pool;
use dasrust_core::relation::{Bounds, CoordCol, Def, Family, Relation};

use crate::coords::MAX_INDEX_RUNS;
use crate::error::{Error, Result};
use crate::merge::Merge;
use crate::patch::Patch;
use crate::select::{Patterns, Query, Samples};

pub(crate) mod memory;
mod planning;
mod query;

pub(crate) use planning::Planning;

use query::{Narrowing, Step};

/// Patches, selected by their attrs and coordinates as dascore's spool
/// selects them. Cheap to clone; a selection gives a new spool and leaves
/// this one as it was. Members are made when asked for, by `get`, `iter`
/// or `load_all`, each from its patch with the selections applied.
#[derive(Clone)]
pub struct Spool(Arc<Inner>);

struct Inner {
    source: Arc<dyn Source>,
    view: View,
    /// The selections members are made with, in the order made.
    steps: Vec<Step>,
    /// The members' rows, in order, once asked for.
    rows: OnceLock<Vec<i64>>,
}

/// Whether a patch holds no sample along a dimension of a text asked.
fn emptied(patch: &Patch, asked: &[(Arc<str>, Query)]) -> bool {
    let along = |dim: &String| patch.dims().iter().position(|d| d == dim);
    (asked.iter())
        .filter_map(|(name, _)| patch.coords().entry(name))
        .flat_map(|entry| entry.dims.iter().filter_map(along))
        .any(|axis| patch.shape()[axis] == 0)
}

/// What a spool's rows stand for: the patch of each.
pub(crate) trait Source: Send + Sync {
    /// The patch of a row, untrimmed.
    fn patch(&self, row: i64) -> Result<Patch>;

    /// The merge whose outputs the rows are, where they are one's.
    fn merged(&self) -> Option<&crate::merge::Merged> {
        None
    }

    /// Whether the rows restate others', whose riders a cut left of
    /// unknown range though no selection is left to apply, as dascore's
    /// plan rows are.
    fn restated(&self) -> bool {
        false
    }
}

/// A memory spool's patches, its row `k` the patch at `k - 1`.
struct Patches(Vec<Patch>);

impl Source for Patches {
    fn patch(&self, row: i64) -> Result<Patch> {
        let k = row.checked_sub(1).and_then(|k| usize::try_from(k).ok());
        let found = k.and_then(|k| self.0.get(k));
        found
            .cloned()
            .ok_or_else(|| Error::select(Kind::Index, format!("No patch is row {row}.")))
    }
}

/// The members of another spool's rows, a row each in their order: the
/// rows of a restatement.
struct Restated {
    spool: Spool,
    rows: Vec<i64>,
}

impl Source for Restated {
    fn patch(&self, row: i64) -> Result<Patch> {
        let k = row.checked_sub(1).and_then(|k| usize::try_from(k).ok());
        let found = k.and_then(|k| self.rows.get(k));
        let row =
            found.ok_or_else(|| Error::select(Kind::Index, format!("No patch is row {row}.")))?;
        self.spool.member(*row)
    }

    fn restated(&self) -> bool {
        true
    }
}

/// How many of a row's labels a text matches, fewest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Fit {
    None,
    Some,
    All,
}

impl Fit {
    fn of(matched: &[bool]) -> Fit {
        match (matched.iter().any(|&m| m), matched.iter().all(|&m| m)) {
            (false, _) => Fit::None,
            (true, true) => Fit::All,
            (true, false) => Fit::Some,
        }
    }
}

/// What a row states of a text coordinate's labels: none held, one label
/// they all are, or labels only its member tells.
enum Stated<'r> {
    None,
    One(&'r str),
    Unknown,
}

/// What row `i` of a coordinate's text columns states; one label only
/// where its text is the label's, not U+FFFD for a code point text cannot
/// hold.
fn stated<'r>(cols: &[&'r CoordCol], i: usize) -> Stated<'r> {
    let Some(col) = cols.iter().find(|c| c.held(i)) else {
        return Stated::None;
    };
    match (&col.lo, &col.hi) {
        (Bounds::Str(lo), Bounds::Str(hi)) if !col.lo.is_null(i) && !col.hi.is_null(i) => {
            let label = lo.value(i);
            match label == hi.value(i) && !label.contains(char::REPLACEMENT_CHARACTER) {
                true => Stated::One(label),
                false => Stated::Unknown,
            }
        }
        _ => Stated::Unknown,
    }
}

/// A name for a restatement's or a plan's rows that no other in the
/// process has.
pub(crate) fn token() -> String {
    static RESTATED: AtomicU64 = AtomicU64::new(0);
    format!("{:016x}", RESTATED.fetch_add(1, Ordering::Relaxed))
}

impl Spool {
    /// A spool of these patches, in this order, each once: a patch given
    /// again, or a clone of one given, is the member it already is, as
    /// dascore's spool holds an instance once. Each row's path names its
    /// patch's instance, the same in every spool.
    pub fn new(patches: impl IntoIterator<Item = Patch>) -> Result<Spool> {
        let mut seen = HashSet::new();
        let patches: Vec<Patch> = (patches.into_iter())
            .filter(|p| seen.insert(p.instance()))
            .collect();
        let paths: Vec<String> = (patches.iter())
            .map(|p| format!("{SCHEME}{}", p.instance()))
            .collect();
        let paths: Vec<&str> = paths.iter().map(String::as_str).collect();
        let rows = memory::rows(&patches, &paths)?;
        Ok(Spool::based(Arc::new(Patches(patches)), rows))
    }

    /// A spool of these rows, each standing for `source`'s patch of it.
    fn based(source: Arc<dyn Source>, rows: Relation) -> Spool {
        Spool(Arc::new(Inner {
            source,
            view: View::new(Arc::new(Memory::of(rows)), Spec::default()),
            steps: vec![],
            rows: OnceLock::new(),
        }))
    }

    /// How many members the spool holds.
    pub fn len(&self) -> Result<usize> {
        if let Some(rows) = self.0.rows.get() {
            return Ok(rows.len());
        }
        self.runs()?;
        Ok(self.0.view.len()?)
    }

    pub fn is_empty(&self) -> Result<bool> {
        Ok(self.len()? == 0)
    }

    /// The member at `index`, its data still lazy where its patch's is.
    pub fn get(&self, index: usize) -> Result<Patch> {
        let Some(row) = self.rows()?.get(index) else {
            let message = format!("index of [{index}] is out of bounds for spool.");
            return Err(Error::select(Kind::Index, message));
        };
        self.member(*row)
    }

    /// The members in order, each made as it is reached.
    pub fn iter(&self) -> impl Iterator<Item = Result<Patch>> + '_ {
        let (rows, failed) = match self.rows() {
            Ok(rows) => (rows, None),
            Err(e) => (&[][..], Some(e)),
        };
        let members = rows.iter().map(|row| self.member(*row));
        failed.map(Err).into_iter().chain(members)
    }

    /// Every member, its data read, in order: on the engine's threads
    /// where there are some, a member a task. Members enough to keep every
    /// thread busy each fill on their own thread alone, so the pool holds
    /// a member's samples a thread rather than starting others' while one
    /// waits on its parts.
    pub fn load_all(&self) -> Result<Vec<Patch>> {
        let rows = self.rows()?;
        let alone = rows.len() >= pool::threads();
        let loaded = pool::each(rows.len(), |k| {
            let load = || self.member(rows[k])?.load();
            match alone {
                true => pool::alone(load),
                false => load(),
            }
        });
        loaded.into_iter().collect()
    }

    /// The spool of the members merged along `dim` under dascore's defaults:
    /// `merge_with(dim, &Merge::default())`.
    pub fn merge(&self, dim: &str) -> Result<Spool> {
        self.merge_with(dim, &Merge::default())
    }

    /// The spool of the members merged along `dim` by these options
    /// (`Spool.chunk(dim=None, ...)`): an output each stretch of members that
    /// touch or overlap along it, of one kind and with equal other
    /// coordinates, in the planner's order. It plans over the rows the view
    /// presents under its selections, as dascore's spool plans over its
    /// frame, those a selection emptied left out, and refuses here what
    /// dascore refuses when planning. Each output is assembled when a read
    /// of the merged spool reaches it, and refused there where its members
    /// cannot merge, as dascore assembles one; its samples are read only
    /// when viewed or loaded. What needs units converted or dtypes promoted
    /// is declined as `Error::Unmerged`, and an option set to what only
    /// dascore merges by as `Error::NeedsDascore` (`docs/design/rust-api.md`,
    /// §2.7).
    pub fn merge_with(&self, dim: &str, options: &Merge) -> Result<Spool> {
        let (merged, rows) = crate::merge::merged(self, dim, options)?;
        Ok(Spool::based(Arc::new(merged), rows))
    }

    /// The spool of the members these queries select (`Spool.select`): a
    /// name an attr of some patch selects its values, else a coordinate's
    /// selects its range, as dascore resolves bare names. Attrs take text
    /// (equal, one of, a glob), a value of any kind, or a range of numbers
    /// or times; coordinates take a range, which trims each member to it,
    /// and text coordinates text, which keeps the members holding a label
    /// it matches, each trimmed to those labels (dascore#1833).
    pub fn select(&self, queries: &[(&str, Query)]) -> Result<Spool> {
        let meta = self.0.view.base.meta()?;
        let spool = self.resolving(&query::bounded(&meta, queries, query::bounds))?;
        let meta = spool.0.view.base.meta()?;
        let held = spool.held()?;
        let mut narrowing = query::values(&meta, held.as_ref().unwrap_or(&meta), queries)?;
        let labels = std::mem::take(&mut narrowing.labels);
        let spool = spool.narrowed(narrowing);
        match labels.is_empty() {
            true => Ok(spool),
            false => spool.labelled(&labels),
        }
    }

    /// This spool's members holding a label each text asked of a text
    /// coordinate matches, in order: where every label a row holds
    /// matches, its row kept; where some do, every member made and trimmed
    /// to them, a spool of the members as they are. A row whose labels its
    /// envelope states as one (one label, or several alike) is judged by
    /// it, another by its member's labels, so the length is exact.
    fn labelled(&self, asked: &[(Arc<str>, Query)]) -> Result<Spool> {
        let rows = self.realized()?;
        let ids = rows.rows.patch_row.values();
        // each text's labels, and the text columns of its coordinate
        let tests: Vec<(&str, Patterns, Vec<&CoordCol>)> = (asked.iter())
            .map(|(name, query)| {
                let labels = Patterns::of(query).expect("text was asked");
                let cols = rows.coords_named(name).filter(|c| c.family == Family::Str);
                (&**name, labels, cols.collect())
            })
            .collect();
        let (mut kept, mut members, mut trimmed) = (vec![], vec![], false);
        for i in 0..rows.len() {
            let (mut member, mut fit) = (None, Fit::All);
            for (name, labels, cols) in &tests {
                let this = match stated(cols, i) {
                    Stated::None => Fit::None,
                    Stated::One(label) => Fit::of(&[labels.matches(label)]),
                    Stated::Unknown => {
                        let made = match &mut member {
                            Some(made) => made,
                            None => member.insert(self.member(ids[i])?),
                        };
                        match made.coords().entry(name).map(|e| &e.coord) {
                            Some(Coord::Text(t)) => Fit::of(&labels.mask(t)),
                            _ => Fit::None,
                        }
                    }
                };
                fit = fit.min(this);
            }
            if fit != Fit::None {
                trimmed |= fit == Fit::Some;
                kept.push((i, fit));
                members.push(member);
            }
        }
        if !trimmed {
            // the rows fixed anew, which `narrowed` would not refilter
            let mut spec = self.0.view.spec.clone();
            spec.ids = Some(Arc::new(kept.iter().map(|&(i, _)| ids[i]).collect()));
            return Ok(Spool(Arc::new(Inner {
                source: self.0.source.clone(),
                view: self.0.view.with(spec),
                steps: self.0.steps.clone(),
                rows: OnceLock::new(),
            })));
        }
        let queries: Vec<(&str, Query)> = (asked.iter())
            .map(|(name, query)| (&**name, query.clone()))
            .collect();
        let (mut patches, mut paths) = (vec![], vec![]);
        for ((i, fit), member) in kept.into_iter().zip(members) {
            let member = match member {
                Some(made) => made,
                None => self.member(ids[i])?,
            };
            let patch = member.select(&queries)?;
            // texts each matching some labels of one dimension, none alike,
            // keep none, as they do one select after another
            if fit == Fit::Some && emptied(&patch, asked) {
                continue;
            }
            patches.push(patch);
            paths.push(rows.rows.source_path.value(i));
        }
        let rows = memory::rows(&patches, &paths)?;
        Ok(Spool::based(Arc::new(Patches(patches)), rows))
    }

    /// The coordinate variants the rows a selection kept hold, where one
    /// has narrowed the base: the rows its replay keeps, as members.
    fn held(&self) -> Result<Option<Meta>> {
        let spec = &self.0.view.spec;
        if spec.preds.is_empty() && spec.log.is_empty() && spec.ids.is_none() {
            return Ok(None);
        }
        Ok(Some(meta_of(&*self.realized()?)))
    }

    /// The spool of the samples these select of each member
    /// (`Spool.select(samples=True)`), counted in each member as
    /// `Patch::iselect` counts them; a coordinate's names only.
    pub fn iselect(&self, queries: &[(&str, Samples)]) -> Result<Spool> {
        let meta = self.0.view.base.meta()?;
        let bounded = query::bounded(&meta, queries, |s| *s != Samples::Range(None, None));
        let spool = self.resolving(&bounded)?;
        let meta = spool.0.view.base.meta()?;
        Ok(spool.narrowed(query::samples(&meta, queries)?))
    }

    /// This spool, or where a selection bounds a rider some row states of
    /// unknown range, as a cut leaves one its replay cannot place on the
    /// rider's labels, its rows restated, each such rider's labels read
    /// from the members (`_resolving`, `load_coords`): a spool of the
    /// members as they are, with no selection left to apply.
    fn resolving(&self, bounded: &[&str]) -> Result<Spool> {
        let cut = !self.0.steps.is_empty() || self.0.source.restated();
        if !cut || bounded.is_empty() {
            return Ok(self.clone());
        }
        // which names ride is the base's to say, before any row is read
        let riders = self.0.view.base.associated()?;
        let bounded: Vec<&str> = (bounded.iter().copied())
            .filter(|n| riders.iter().any(|r| &**r == *n))
            .collect();
        if bounded.is_empty() {
            return Ok(self.clone());
        }
        let rows = self.realized()?;
        let ids = rows.rows.patch_row.values();
        let mut members: HashMap<usize, Patch> = HashMap::new();
        let mut snapped: HashMap<(usize, Arc<str>), Def> = HashMap::new();
        for name in &bounded {
            let unknown = rows.unknown(name);
            for i in (0..rows.len()).filter(|&i| unknown[i]) {
                let member = match members.entry(i) {
                    Entry::Occupied(made) => made.into_mut(),
                    Entry::Vacant(new) => new.insert(self.member(ids[i])?),
                };
                let def = match member.coords().entry(name).map(|e| &e.coord) {
                    Some(Coord::Numeric(c)) => Def::of_numeric(c, MAX_INDEX_RUNS)?,
                    Some(Coord::Text(t)) => Def::of_text(t, &t.store().descr()),
                    None => continue,
                };
                snapped.insert((i, Arc::from(*name)), def);
            }
        }
        if snapped.is_empty() {
            return Ok(self.clone());
        }
        let view = &self.0.view;
        let trimmed = trimmed_by(&view.spec.log, &rows);
        let cands = view.ordered()?;
        let restated = identity(&rows, &cands, &trimmed, &token(), &snapped);
        let source = Restated {
            spool: self.clone(),
            rows: ids.to_vec(),
        };
        Ok(Spool::based(Arc::new(source), restated))
    }

    fn narrowed(&self, narrowing: Narrowing) -> Spool {
        let mut spec = self.0.view.spec.clone();
        spec.preds.extend(narrowing.preds);
        let mut steps = self.0.steps.clone();
        if let Some((selection, step)) = narrowing.logged {
            spec.log.push(selection);
            steps.push(step);
        }
        Spool(Arc::new(Inner {
            source: self.0.source.clone(),
            view: self.0.view.narrowed(spec),
            steps,
            rows: OnceLock::new(),
        }))
    }

    /// The members' rows, in order: those the view presents, its log
    /// replayed, as a read of dascore's frame reads them.
    fn rows(&self) -> Result<&[i64]> {
        if let Some(rows) = self.0.rows.get() {
            return Ok(rows);
        }
        let rows = self.realized()?.rows.patch_row.values().to_vec();
        Ok(self.0.rows.get_or_init(|| rows))
    }

    /// The rows the view presents, the runs its ranges clip to given first.
    fn realized(&self) -> Result<Arc<Relation>> {
        self.runs()?;
        Ok(self.0.view.realized()?)
    }

    /// This spool's rows, their members taking `then`'s selections after
    /// this spool's own, as a collapsed merge's members take the view's.
    pub(crate) fn taking(&self, then: &Spool) -> Spool {
        let steps = [&self.0.steps[..], &then.0.steps[..]].concat();
        Spool(Arc::new(Inner {
            source: self.0.source.clone(),
            view: self.0.view.narrowed(self.0.view.spec.clone()),
            steps,
            rows: OnceLock::new(),
        }))
    }

    /// The member of a row: its patch, each selection applied in turn.
    pub(crate) fn member(&self, row: i64) -> Result<Patch> {
        let mut patch = self.0.source.patch(row)?;
        for step in &self.0.steps {
            patch = step.apply(&patch)?;
        }
        Ok(patch)
    }

    /// Give the view, once, the runs a range clips rows to whose
    /// coordinates hold more runs than the index stores, read from their
    /// patches (`_clipped_to_runs`).
    fn runs(&self) -> Result<()> {
        let view = &self.0.view;
        if view.runs_known() {
            return Ok(());
        }
        let wanted = view.unstored_runs()?;
        let mut runs = SourceRuns::new();
        if !wanted.is_empty() {
            let matched = view.matched()?;
            let rows = matched.rows.patch_row.values();
            for (name, at) in wanted {
                let mut found = HashMap::new();
                for i in at {
                    let patch = self.0.source.patch(rows[i])?;
                    if let Some(Coord::Numeric(c)) = patch.coords().entry(&name).map(|e| &e.coord) {
                        found.insert(i, Def::of_numeric(c, usize::MAX)?.runs);
                    }
                }
                runs.insert(name, found);
            }
        }
        view.give_runs(runs);
        Ok(())
    }
}

impl std::fmt::Debug for Spool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Spool").finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Attrs, Data, manager, range};

    fn patch(start: i64) -> Patch {
        let coords = manager(&["x"], vec![("x", None, range(start, 1, 3, None).unwrap())]);
        let data = Data::from_vec(vec![0f32; 3], vec![3]).unwrap();
        Patch::new(data, coords.unwrap(), Attrs::new()).unwrap()
    }

    fn paths(spool: &Spool) -> Vec<String> {
        let rows = spool.realized().unwrap();
        (rows.rows.source_path.iter())
            .map(|p| p.unwrap().to_string())
            .collect()
    }

    #[test]
    fn a_row_is_named_by_its_patch_in_every_spool() {
        let (a, b) = (patch(0), patch(0));
        let first = paths(&Spool::new([a.clone(), b.clone()]).unwrap());
        let second = paths(&Spool::new([b.clone(), patch(5)]).unwrap());
        assert_eq!(first[1], second[0]);
        assert_ne!(first[0], first[1]);
        assert_ne!(second[1], first[0]);
        assert!(first.iter().all(|p| p.starts_with(SCHEME)));
    }
}
