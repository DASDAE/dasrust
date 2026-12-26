//! What a plan along a dimension plans over in a spool, as the bindings'
//! chunk plans over theirs: the rows the view presents, framed as dascore's
//! contents frame holds them, under the view's selections, or, where it
//! merges a merge's outputs again along its dimension, that merge's
//! members (`collapse_working_df`); the rows a selection emptied left out;
//! and what the plan reads of the members its rows stand for.

use std::sync::Arc;

use dasrust_core::assemble::frames::{Frames, Sources};
use dasrust_core::assemble::over::{self, Collapsing, Over};
use dasrust_core::catalog::frame;
use dasrust_core::catalog::replay::{Sel, Selection};
use dasrust_core::catalog::residual::{Given, Residuals, trimmed_by};
use dasrust_core::coords::build::labelled;
use dasrust_core::manager::CoordManager;
use dasrust_core::manager::build::of_coords;
use dasrust_core::plan::output::Mode;
use dasrust_core::relation::Relation;
use dasrust_core::values::Column;

use super::{Spool, missing, read_empty};
use crate::error::{Error, Result};

/// The rows a plan along a dimension plans over.
pub(crate) struct Planning {
    pub frames: Frames<(), Members>,
    /// The spool whose members the rows are, each made with every selection
    /// it takes.
    pub parent: Spool,
}

impl Spool {
    /// What a plan along `dim` plans over (`collapse::over` of the
    /// bindings): the view's realized rows, its log their residuals.
    pub(crate) fn planning(&self, dim: &str) -> Result<Planning> {
        let view = &self.0.view;
        let residuals = residuals(&view.spec.log);
        let (over, parent) = match self.collapsed(dim, &residuals)? {
            Some(collapsed) => collapsed,
            None => {
                let realized = self.realized()?;
                let cands = view.ordered()?;
                let rel = frame::framed(&realized, &cands).map_or(realized, Arc::new);
                let over = over::presented((rel, cands), &residuals, dim, ());
                (over, self.clone())
            }
        };
        let mut frames = Frames::new(over, &residuals, Members(self.clone()));
        frames.unemptied(dim, |name| self.told(name))?;
        frames.beside(dim)?;
        Ok(Planning { frames, parent })
    }

    /// What a merge along `dim` of a merge's outputs, selected by this
    /// spool's `residuals`, plans over where dascore re-plans the first
    /// merge's members (`Collapsing`, as the bindings' `collapse`): each
    /// cut to its window and the view's selections replayed onto it, made
    /// by the first merge's parent and then taking this spool's selections.
    /// None where the rows are no merge's, or where the plan and the
    /// selections forbid it.
    fn collapsed(&self, dim: &str, residuals: &Residuals) -> Result<Option<(Over<()>, Spool)>> {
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
        let over = collapsing.collapsed(dim, self.realized()?, self.cut_before(dim)?)?;
        Ok(over.map(|over| (over, merged.parent().taking(self))))
    }

    /// Whether the rows are of a merge or a restatement made after a
    /// selection cut `name`, its own or one of a merge it was made over; a
    /// chunk along `name` read the labels left (`cut_before_plans`).
    fn cut_before(&self, name: &str) -> Result<bool> {
        let source = &self.0.source;
        if let Some(merged) = source.merged() {
            let (plan, parent) = (merged.plan(), merged.parent());
            if plan.mode == Mode::Chunk && plan.dim == name {
                return Ok(false);
            }
            let log = match plan.raw {
                true => merged.outer().log(),
                false => &parent.0.view.spec.log,
            };
            return Ok(trimmed_by(log, &plan.rows).contains(name) || parent.cut_before(name)?);
        }
        let Some(of) = source.restates() else {
            return Ok(false);
        };
        let log = &of.0.view.spec.log;
        Ok(trimmed_by(log, &*of.realized()?).contains(name) || of.cut_before(name)?)
    }

    /// Whether making a member reads a file.
    fn reads(&self) -> bool {
        let source = &self.0.source;
        let of = (source.merged().map(|m| m.parent())).or(source.restates());
        of.map_or(source.reads(), Spool::reads)
    }

    /// Whether a merge is among the spools the rows were made of.
    fn merges(&self) -> bool {
        let source = &self.0.source;
        source.merged().is_some() || source.restates().is_some_and(Spool::merges)
    }
}

/// A spool's members, as a plan of its rows reads them.
pub(crate) struct Members(Spool);

impl Sources for Members {
    type Error = Error;

    fn coords(
        &mut self,
        rel: &Relation,
        i: usize,
        name: &str,
        _: bool,
    ) -> Result<Option<Arc<CoordManager>>> {
        let member = match self.0.member(rel, i) {
            // one its read cut to nothing holds no label
            Err(e) if read_empty(&e) => {
                let none = labelled(&Column::f64s(vec![]), None, usize::MAX)?;
                let coords = of_coords(vec![(name, None, none)], &[name], usize::MAX)?;
                return Ok(Some(Arc::new(coords)));
            }
            Err(e) if missing(&e) => return Ok(None),
            member => member?,
        };
        Ok(Some(Arc::new(member.coords().clone())))
    }

    fn at_hand(&mut self, rel: &Relation, i: usize) -> Result<Option<Arc<CoordManager>>> {
        match self.0.reads() {
            true => Ok(None),
            false => {
                let member = self.0.member(rel, i).ok();
                Ok(member.map(|p| Arc::new(p.coords().clone())))
            }
        }
    }

    fn cut_before(&self, rel: &Relation, name: &str) -> Result<Vec<bool>> {
        Ok(vec![self.0.cut_before(name)?; rel.len()])
    }

    fn shares(&self) -> bool {
        !self.0.merges()
    }
}

/// A log's selections as residuals: each coordinate's value a range of
/// bare bounds, plain unless it counts samples.
fn residuals(log: &[Selection]) -> Residuals {
    let given = |s: &Selection| {
        let each = |sel: &Sel| Given {
            plain: !s.samples,
            all: matches!(sel, Sel::Samples(Some(0), None)),
            value: Arc::new(()),
        };
        s.coords.iter().map(|(_, sel)| each(sel)).collect()
    };
    Residuals::new(log.iter().map(|s| (s.clone(), given(s))).collect())
}
