//! A merge's plan: the core's chunk planner in merge mode over the
//! patches' relation, as `chunk(dim=None)` plans it under dascore's
//! defaults: no tolerance, its `max_shift`, kind attrs and sampling
//! tolerance, and conflicts raised. Nothing here converts units, so a plan
//! that would respell the dimension's is declined.

use std::collections::HashMap;
use std::sync::Arc;

use dasrust_core::assemble::{self, over};
use dasrust_core::catalog::live::SCHEME;
use dasrust_core::catalog::residual::Residuals;
use dasrust_core::coords::Coord;
use dasrust_core::error::{Error as CoreError, Kind, Result as CoreResult};
use dasrust_core::plan::along::Units;
use dasrust_core::plan::chunk::{self, Args, Host, Length, PartInfo};
use dasrust_core::plan::output::{Conflict, Mode};
use dasrust_core::plan::report::{LabelKind, Tolerances};
use dasrust_core::plan::seams::Tolerance;
use dasrust_core::relation::defs::{Def, RunRow};
use dasrust_core::relation::{Relation, unread_runs};
use dasrust_core::values::tolerance::MAX_SHIFT;

use crate::error::{Error, Result};
use crate::patch::Patch;
use crate::spool::memory;

/// dascore's `patch_kind_attrs`: attrs patches of one kind share, which a
/// merge never joins across.
pub const KINDS: [&str; 5] = [
    "acquisition_key",
    "data_category",
    "tag",
    "network",
    "station",
];

/// dascore's `sampling_group_tolerance`: steps further apart than this,
/// relatively, are never merged.
pub const SAMPLING_TOLERANCE: f64 = 0.05;

/// The plan merging `patches` along `dim`: its outputs, each one's members
/// (rows of the relation, a row a patch in the order given) and its slice
/// of its stretch's grid.
pub(crate) fn planned(patches: &[Patch], dim: &str) -> Result<assemble::Planned> {
    let paths: Vec<String> = (0..patches.len()).map(|k| format!("{SCHEME}{k}")).collect();
    let paths: Vec<&str> = paths.iter().map(String::as_str).collect();
    let rel = Arc::new(memory::relation(patches, &paths)?);
    let over = over::presented(
        (rel.clone(), rel.clone()),
        &Residuals::default(),
        (dim, false),
        (),
    );
    let kinds: Vec<String> = KINDS.iter().map(|k| k.to_string()).collect();
    let args = Args {
        name: dim,
        merge: true,
        keep_partial: false,
        conflict: Conflict::Raise,
        group: None,
        kind_names: &kinds,
        sampling_tolerance: SAMPLING_TOLERANCE,
        raise_missing: true,
        starts: &over.starts,
        runs: &runs(patches, &rel, dim)?,
        labels: &HashMap::new(),
        cut: true,
        per_partition: false,
        data_size: false,
        trimmed: &[],
        fill: false,
    };
    let mut host = Plain::default();
    let planned = chunk::plan(&rel, &rel, &args, &mut host, &mut false);
    if let Some(why) = host.declined {
        return Err(Error::unmerged(why));
    }
    let plan = planned?.coalesced();
    Ok(assemble::Planned {
        mode: Mode::Chunk,
        count: None,
        conflict: Conflict::Raise,
        rows: rel,
        dim: dim.to_string(),
        raw: false,
        ranged: over.ranged,
        origins: over.origins,
        restated: over.restated,
        stretches: plan.outputs.iter().map(|o| o.stretch.clone()).collect(),
        members: plan.members_by_output(),
    })
}

/// The runs of the rows whose definitions the relation holds without
/// them, more than it keeps, read from each row's patch.
fn runs(patches: &[Patch], rel: &Relation, dim: &str) -> Result<HashMap<usize, Vec<RunRow>>> {
    let mut out = HashMap::new();
    for i in unread_runs(rel, dim, false) {
        if let Some(Coord::Numeric(c)) = patches[i].coords().entry(dim).map(|e| &e.coord) {
            out.insert(i, Def::of_numeric(c, usize::MAX)?.runs);
        }
    }
    Ok(out)
}

/// The planner's host without Python: dascore's defaults, and no units
/// converted; the first conversion asked for is declined, and planning
/// stops there.
#[derive(Default)]
struct Plain {
    declined: Option<String>,
}

impl Plain {
    fn decline(&mut self, why: String) -> CoreError {
        let error = CoreError::text(Kind::NotImplemented, why.clone());
        self.declined.get_or_insert(why);
        error
    }
}

impl Units for Plain {
    fn base(&mut self, unit: &str) -> CoreResult<String> {
        let why = format!(
            "the members state the dimension in several units, {unit:?} among them, which \
             would be converted to one"
        );
        Err(self.decline(why))
    }

    fn convert(&mut self, _: &[f64], from: &str, to: &str) -> CoreResult<Vec<f64>> {
        Err(self.decline(format!("labels in {from:?} would be converted to {to:?}")))
    }
}

impl Tolerances for Plain {
    fn begin(&mut self) -> CoreResult<f64> {
        Ok(MAX_SHIFT.0)
    }

    fn resolve(&mut self, _: LabelKind, _: Option<Option<&str>>) -> CoreResult<Option<Tolerance>> {
        Ok(None)
    }
}

impl Host for Plain {
    /// Asked only of a policy other than "raise", which a merge here never
    /// is.
    fn converted_dtype(&mut self, _: &str, from: &str, to: &str) -> CoreResult<Option<Arc<str>>> {
        Err(self.decline(format!("data in {from:?} would be converted to {to:?}")))
    }

    /// Asked only of dtypes the engine cannot read, which no patch here
    /// holds: numpy, which would read them, is not here.
    fn promoted_dtype(&mut self, _: &[Arc<str>], _: bool) -> CoreResult<Option<Arc<str>>> {
        Ok(None)
    }

    /// Asked only of a chunk with a length, which a merge has not.
    fn lengths(&mut self, _: &PartInfo<'_>) -> CoreResult<(Length, Option<Length>)> {
        Err(self.decline("a length was asked of a merge".into()))
    }
}
