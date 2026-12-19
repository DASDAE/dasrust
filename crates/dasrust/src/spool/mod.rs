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

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use dasrust_core::catalog::live::SCHEME;
use dasrust_core::catalog::replay::SourceRuns;
use dasrust_core::catalog::view::{Memory, Spec, View};
use dasrust_core::coords::Coord;
use dasrust_core::error::Kind;
use dasrust_core::relation::Def;

use crate::error::{Error, Result};
use crate::patch::Patch;
use crate::select::{Query, Samples};

pub(crate) mod memory;
mod query;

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

/// What a spool's rows stand for: the patch of each.
trait Source: Send + Sync {
    /// The patch of a row, untrimmed.
    fn patch(&self, row: i64) -> Result<Patch>;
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

impl Spool {
    /// A spool of these patches, in this order, each once: a patch given
    /// again, or a clone of one given, is the member it already is, as
    /// dascore's spool holds an instance once.
    pub fn new(patches: impl IntoIterator<Item = Patch>) -> Result<Spool> {
        let mut seen = HashSet::new();
        let patches: Vec<Patch> = (patches.into_iter())
            .filter(|p| seen.insert(p.instance()))
            .collect();
        let paths: Vec<String> = (0..patches.len()).map(|k| format!("{SCHEME}{k}")).collect();
        let paths: Vec<&str> = paths.iter().map(String::as_str).collect();
        let base = Memory::of(memory::relation(&patches, &paths)?);
        Ok(Spool(Arc::new(Inner {
            source: Arc::new(Patches(patches)),
            view: View::new(Arc::new(base), Spec::default()),
            steps: vec![],
            rows: OnceLock::new(),
        })))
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
    /// where there are some, a member a task.
    pub fn load_all(&self) -> Result<Vec<Patch>> {
        let rows = self.rows()?;
        let loaded = dasrust_core::pool::each(rows.len(), |k| self.member(rows[k])?.load());
        loaded.into_iter().collect()
    }

    /// The spool of the members merged along `dim` (`Spool.chunk(dim=None)`
    /// under dascore's defaults): an output each stretch of members that
    /// touch or overlap along it, of one kind and with equal other
    /// coordinates, in the planner's order, lazy until viewed or loaded.
    /// What needs units converted, dtypes promoted or riders joined is
    /// declined as `Error::Unmerged` (`docs/design/rust-api.md`, §2.7).
    /// Members a selection left no samples along `dim` are left out, as
    /// dascore drops the rows a selection empties.
    #[cfg(feature = "readers")]
    pub fn merge(&self, dim: &str) -> Result<Spool> {
        let mut members = vec![];
        for &row in self.rows()? {
            let member = self.member(row)?;
            if along(&member, dim) != Some(0) || along(&self.0.source.patch(row)?, dim) == Some(0) {
                members.push(member);
            }
        }
        Spool::new(crate::merge::merge(&members, dim)?)
    }

    /// The spool of the members these queries select (`Spool.select`): a
    /// name an attr of some patch selects its values, else a coordinate's
    /// selects its range, as dascore resolves bare names. Attrs take text
    /// (equal, one of, a glob), a value of any kind, or a range of numbers
    /// or times; coordinates take a range, which trims each member to it.
    pub fn select(&self, queries: &[(&str, Query)]) -> Result<Spool> {
        let meta = self.0.view.base.meta()?;
        Ok(self.narrowed(query::values(&meta, queries)?))
    }

    /// The spool of the samples these select of each member
    /// (`Spool.select(samples=True)`), counted in each member as
    /// `Patch::iselect` counts them; a coordinate's names only.
    pub fn iselect(&self, queries: &[(&str, Samples)]) -> Result<Spool> {
        let meta = self.0.view.base.meta()?;
        Ok(self.narrowed(query::samples(&meta, queries)?))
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
        self.runs()?;
        let rows = self.0.view.realized()?.rows.patch_row.values().to_vec();
        Ok(self.0.rows.get_or_init(|| rows))
    }

    /// The member of a row: its patch, each selection applied in turn.
    fn member(&self, row: i64) -> Result<Patch> {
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

/// How many samples a patch holds along `dim`, None where it has no such
/// dimension.
#[cfg(feature = "readers")]
fn along(patch: &Patch, dim: &str) -> Option<usize> {
    let axis = patch.dims().iter().position(|d| d == dim)?;
    Some(patch.shape()[axis])
}

impl std::fmt::Debug for Spool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Spool").finish_non_exhaustive()
    }
}
