//! What a plan along a dimension plans over in a spool, as the bindings'
//! chunk plans over theirs: the rows the view presents, framed as dascore's
//! contents frame holds them, under the view's selections, the rows a
//! selection emptied left out; and the runs it cuts each row at.

use std::collections::HashMap;
use std::sync::Arc;

use dasrust_core::assemble::over::{self, Over};
use dasrust_core::catalog::frame;
use dasrust_core::catalog::replay::Selection;
use dasrust_core::catalog::residual::{Given, Residuals};
use dasrust_core::coords::Coord;
use dasrust_core::relation::defs::{Def, RunRow};
use dasrust_core::relation::{Relation, unread_runs};

use super::Spool;
use crate::error::{Error, Result};

/// The rows a plan along a dimension plans over, the selections they load
/// under, and the runs it cuts them at.
pub(crate) struct Planning {
    pub over: Over<()>,
    pub residuals: Residuals,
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
        let realized = self.realized()?;
        let cands = view.ordered()?;
        let rel = frame::framed(&realized, &cands).map_or(realized, Arc::new);
        let residuals = residuals(&view.spec.log);
        let enveloped = over::enveloped(view, &residuals, dim)?;
        let presented = over::presented((rel, cands), &residuals, (dim, enveloped), ());
        let rows = presented.rel.clone();
        let over = over::unemptied(presented, view, &residuals, |i, name| {
            let member = self.member(rows.rows.patch_row.value(i))?;
            let held = member
                .coords()
                .entry(name)
                .map(|e| e.coord.shape().iter().product());
            Ok::<_, Error>(held == Some(0))
        })?;
        let runs = match residuals.local() {
            true => HashMap::new(),
            false => self.runs_along(&over.rel, dim)?,
        };
        Ok(Planning {
            over,
            residuals,
            runs,
        })
    }

    /// The runs along `dim` of the rows whose definitions the relation
    /// holds without them, read from each row's member (`source_runs`).
    fn runs_along(&self, rel: &Relation, dim: &str) -> Result<HashMap<usize, Vec<RunRow>>> {
        let mut out = HashMap::new();
        for i in unread_runs(rel, dim, false) {
            let member = self.member(rel.rows.patch_row.value(i))?;
            if let Some(Coord::Numeric(c)) = member.coords().entry(dim).map(|e| &e.coord) {
                out.insert(i, Def::of_numeric(c, usize::MAX)?.runs);
            }
        }
        Ok(out)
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
