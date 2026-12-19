//! What a plan along a dimension plans over in a spool, as the bindings'
//! chunk plans over theirs: the rows the view presents, framed as dascore's
//! contents frame holds them, under the view's selections, or, where it
//! merges a merge's outputs again along its dimension, that merge's
//! members (`collapse_working_df`); the rows a selection emptied left out;
//! and the runs it cuts each row at.

use std::collections::HashMap;
use std::sync::Arc;

use dasrust_core::assemble::over::{self, Collapsing, Over};
use dasrust_core::catalog::frame;
use dasrust_core::catalog::replay::Selection;
use dasrust_core::catalog::residual::{Given, Residuals};
use dasrust_core::coords::Coord;
use dasrust_core::relation::defs::{Def, RunRow};
use dasrust_core::relation::{Relation, unread_runs};

use super::{Spool, read_empty};
use crate::error::{Error, Result};
use crate::patch::Patch;

/// The rows a plan along a dimension plans over, the selections they load
/// under, and the runs it cuts them at.
pub(crate) struct Planning {
    pub over: Over<()>,
    pub residuals: Residuals,
    /// The spool whose members the rows are, each made with every selection
    /// it takes.
    pub parent: Spool,
    /// Per row of `over.rel`, the runs of the dimension where the relation
    /// holds more than it keeps; none under a selection by samples, which
    /// resolves against each whole patch, so its runs are not planned apart.
    pub runs: HashMap<usize, Vec<RunRow>>,
}

impl Spool {
    /// What a plan along `dim` plans over (`collapse::over`, `presented`
    /// and `unemptied` of the bindings): the view's realized rows, its log
    /// their residuals.
    pub(crate) fn planning(&self, dim: &str) -> Result<Planning> {
        let view = &self.0.view;
        let residuals = residuals(&view.spec.log);
        if let Some(collapsed) = self.collapsed(dim, &residuals)? {
            return Ok(collapsed);
        }
        let realized = self.realized()?;
        let cands = view.ordered()?;
        let rel = frame::framed(&realized, &cands).map_or(realized, Arc::new);
        let enveloped = over::enveloped(view, &residuals, dim)?;
        let presented = over::presented((rel, cands), &residuals, (dim, enveloped), ());
        let rows = presented.rel.clone();
        let over = over::unemptied(presented, view, &residuals, |i, name| {
            emptied(self.member(&rows, i), name)
        })?;
        let runs = match residuals.local() {
            true => HashMap::new(),
            false => self.runs_along(&over.rel, dim)?,
        };
        Ok(Planning {
            over,
            residuals,
            parent: self.clone(),
            runs,
        })
    }

    /// What a merge along `dim` of a merge's outputs, selected by this
    /// spool's `residuals`, plans over where dascore re-plans the first
    /// merge's members (`Collapsing`, as the bindings' `collapse`): each
    /// cut to its window and the view's selections replayed onto it, made
    /// by the first merge's parent and then taking this spool's selections.
    /// None where the rows are no merge's, or where the selections forbid
    /// it: one by samples, or one on a coordinate riding `dim`.
    fn collapsed(&self, dim: &str, residuals: &Residuals) -> Result<Option<Planning>> {
        let Some(merged) = self.0.source.merged() else {
            return Ok(None);
        };
        let parent = self::residuals(&merged.parent().0.view.spec.log);
        let collapsing = Collapsing {
            plan: merged.plan(),
            pieces: false,
            fills: false,
            outer: merged.outer(),
            parent: &parent,
            view: residuals,
            log: &self.0.view.spec.log,
        };
        if !collapsing.eligible(dim) {
            return Ok(None);
        }
        let Some(over) = collapsing.collapsed(dim, self.realized()?)? else {
            return Ok(None);
        };
        let parent = merged.parent().taking(self);
        let rows = over.rel.clone();
        let over = over::unemptied(over, &self.0.view, residuals, |i, name| {
            emptied(parent.member(&rows, i), name)
        })?;
        let runs = over.index_runs(dim);
        Ok(Some(Planning {
            over,
            residuals: residuals.clone(),
            parent,
            runs,
        }))
    }

    /// The runs along `dim` of the rows whose definitions the relation
    /// holds without them, read from each row's member (`source_runs`).
    fn runs_along(&self, rel: &Relation, dim: &str) -> Result<HashMap<usize, Vec<RunRow>>> {
        let mut out = HashMap::new();
        for i in unread_runs(rel, dim, false) {
            // a row whose source is gone states none
            let member = match self.member(rel, i) {
                Err(e) if gone(&e) => continue,
                member => member?,
            };
            if let Some(Coord::Numeric(c)) = member.coords().entry(dim).map(|e| &e.coord) {
                out.insert(i, Def::of_numeric(c, usize::MAX)?.runs);
            }
        }
        Ok(out)
    }
}

/// Whether a member holds no label of `name`; one its read cut to nothing
/// holds none, as the bindings judge it (`Reads::coord`).
fn emptied(member: Result<Patch>, name: &str) -> Result<bool> {
    let member = match member {
        Err(e) if read_empty(&e) => return Ok(true),
        member => member?,
    };
    let held = member
        .coords()
        .entry(name)
        .map(|e| e.coord.shape().iter().product());
    Ok(held == Some(0))
}

/// Whether a member's source is gone or its read cut to nothing
/// (`runs_of`).
fn gone(e: &Error) -> bool {
    match e {
        Error::Io(io) => io.kind() == std::io::ErrorKind::NotFound,
        e => read_empty(e),
    }
}

/// A log's selections as residuals: each coordinate's value a range of
/// bare bounds, plain unless it counts samples.
fn residuals(log: &[Selection]) -> Residuals {
    let given = |s: &Selection| {
        let each = || Given {
            plain: !s.samples,
            value: Arc::new(()),
        };
        s.coords.iter().map(|_| each()).collect()
    };
    Residuals::new(log.iter().map(|s| (s.clone(), given(s))).collect())
}
