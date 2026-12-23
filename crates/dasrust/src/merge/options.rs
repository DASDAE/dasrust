//! How a merge plans: the arguments dascore's `Spool.chunk(<dim>=None,
//! ...)` takes for a merge, each at dascore's default until set. Those this
//! crate merges by are checked as dascore checks them; one set to what only
//! dascore merges by is refused with `Error::NeedsDascore`, naming it
//! (`docs/design/rust-api.md`, §2.7).

use dasrust_core::error::{Error as CoreError, Kind, Result as CoreResult};
use dasrust_core::plan::output::Conflict as Policy;
use dasrust_core::plan::seams::Tolerance as Seams;
use dasrust_core::values::text::{py_float, py_repr};
use dasrust_core::values::tolerance::MAX_SHIFT;

use crate::error::{Error, Result};
use crate::process::Amount;

/// The options of `Spool::merge_with`, dascore's defaults by `Default`, each
/// set by its builder method:
///
/// ```
/// use dasrust::{Merge, Missing};
///
/// let options = Merge::default().group(["tag"]).on_missing_dim(Missing::Drop);
/// ```
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct Merge {
    /// The widest seam joined, past those `max_shift` joins; None, the
    /// default, joins none. Along a dimension other than `time` it bridges a
    /// gap of a sample or more only with a `max_drift` as well: the merged
    /// patch is spread over the gap, which moves labels by more than the
    /// fifth of a step that is the default there. Without one the gap stays.
    pub tolerance: Option<Tolerance>,
    /// What an attr or coordinate the members disagree on does.
    pub conflict: Conflict,
    /// The names whose values part members into separate outputs; None
    /// for dascore's `patch_kind_attrs`. Each is some member's attr, or
    /// its text coordinate along a dimension that is not merged, as a
    /// miniSEED patch's `station` is: members merge where they hold the
    /// same labels in the same order. dascore takes attrs alone.
    pub group: Option<Vec<String>>,
    /// What a member lacking the dimension does.
    pub on_missing_dim: Missing,
    /// How far, as a fraction of a step, a seam may be from one step and
    /// join; None for dascore's `max_shift` (`MAX_SHIFT`).
    pub max_shift: Option<f64>,
    /// The most steps, any number of them, a label may be moved onto the
    /// one even grid of its merged patch, counted over the whole of it and
    /// not at a seam alone. A member that touches the ones before it, but
    /// whose labels no even grid from the patch's first label would keep so
    /// near, starts a patch of its own.
    ///
    /// None, the default, is dascore's rule along `time`: any number. Along
    /// every other dimension it is `max_shift`, a fifth of a step: sections
    /// join only if one spacing keeps every label within that. No clock
    /// drifts there. `f64::INFINITY` is dascore's rule there too.
    ///
    /// The bound is that of one merge: merging what was merged moves labels
    /// anew. Where steps differ by per cents a second merge may take the
    /// first sample of the next member for the last of the merged patch,
    /// which was moved near to it, and drop it.
    ///
    /// Along `time`, of files whose steps differ slightly, as
    /// those of a clock that drifts do, those join that fit one step: under
    /// a small number, a recording whose drift changes from day to day
    /// stays apart day by day, as two days of 100 Hz fit within a fifth of
    /// a step only where their steps agree to some 7 parts in 10^8.
    /// `Spool::label_shifts` gives how far labels were moved.
    pub max_drift: Option<f64>,
    /// The length of the windows each stretch is cut into; None, the
    /// default, for one patch of it.
    pub length: Option<Amount>,
    /// How far each window reaches into the one before it.
    pub overlap: Option<Amount>,
    /// Whether the end of a stretch that fills no window is kept, as a
    /// shorter one.
    pub keep_partial: bool,
    /// Whether windows start at whole multiples of the distance between
    /// them.
    pub align: bool,
}

/// A merge's `tolerance`.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Tolerance {
    /// Seams up to this many steps wide join, each stretch's grid refit
    /// across them (`tolerance=1.5`); along a dimension other than `time`
    /// only as far as `Merge::max_drift` allows.
    Steps(f64),
    /// Seams up to this wide join, a quantity in dascore's spelling
    /// (`tolerance=dascore.get_quantity("2 s")`).
    Quantity(String),
}

/// A merge's `conflict`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Conflict {
    /// Members that disagree are refused (`"raise"`).
    #[default]
    Raise,
    /// What members disagree on is dropped (`"drop"`).
    Drop,
    /// The first member's is kept (`"keep_first"`).
    KeepFirst,
}

impl Conflict {
    pub(super) fn policy(self) -> Policy {
        match self {
            Conflict::Raise => Policy::Raise,
            Conflict::Drop => Policy::Drop,
            Conflict::KeepFirst => Policy::KeepFirst,
        }
    }
}

/// A merge's `on_missing_dim`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Missing {
    /// A member lacking the dimension is refused (`"raise"`).
    #[default]
    Raise,
    /// It is left out (`"drop"`).
    Drop,
}

impl Merge {
    pub fn tolerance(mut self, tolerance: Tolerance) -> Merge {
        self.tolerance = Some(tolerance);
        self
    }

    pub fn conflict(mut self, conflict: Conflict) -> Merge {
        self.conflict = conflict;
        self
    }

    pub fn group<S: Into<String>>(mut self, names: impl IntoIterator<Item = S>) -> Merge {
        self.group = Some(names.into_iter().map(Into::into).collect());
        self
    }

    pub fn on_missing_dim(mut self, missing: Missing) -> Merge {
        self.on_missing_dim = missing;
        self
    }

    pub fn max_shift(mut self, max_shift: f64) -> Merge {
        self.max_shift = Some(max_shift);
        self
    }

    pub fn max_drift(mut self, steps: f64) -> Merge {
        self.max_drift = Some(steps);
        self
    }

    /// Outputs of this length along the dimension, not whole stretches
    /// (`chunk(<dim>=length)`): seconds along times, a number of the
    /// dimension's units along others, an amount of units, or a size of the
    /// data in memory (`(25, "MB")`). What fills no window is left out
    /// (`keep_partial`).
    ///
    /// Windows end at a gap and start again at the first sample after it.
    /// Labels that state no step, as times given one by one, and a patch
    /// that itself holds a gap and was cut by samples (`iselect`) are cut
    /// by their labels alone, so a window of those may hold the gap.
    ///
    /// Planning takes some 2 kB of memory a window. Cut a long archive into
    /// short windows a month or so at a time (`select` before the merge).
    ///
    /// ```
    /// use dasrust::Merge;
    ///
    /// let minutes = Merge::default().length(60.0).overlap((2, "s"));
    /// ```
    pub fn length(mut self, length: impl Into<Amount>) -> Merge {
        self.length = Some(length.into());
        self
    }

    /// Windows that each reach this far into the one before; a negative
    /// overlap leaves samples out between them.
    pub fn overlap(mut self, overlap: impl Into<Amount>) -> Merge {
        self.overlap = Some(overlap.into());
        self
    }

    /// Whether to keep the last window of a stretch where it is shorter.
    /// That of labels with no step is kept either way, as dascore keeps it.
    pub fn keep_partial(mut self, keep: bool) -> Merge {
        self.keep_partial = keep;
        self
    }

    /// Whether windows start at whole multiples of the distance between
    /// their starts, the length less the overlap, counted from zero, which
    /// for times is midnight UTC of 1970-01-01: hours on the hour, whatever
    /// gaps the members have, so that those of members apart lie together.
    /// dascore's, the default, count from the first sample of each stretch.
    /// A window's first sample is its first at or past its start; one whose
    /// beginning a stretch lacks is left out as one whose end it lacks is
    /// (`keep_partial`). Along labels without a step no window can be judged
    /// incomplete: each that holds a sample is kept.
    ///
    /// ```
    /// use dasrust::Merge;
    ///
    /// let hours = Merge::default().length(3600.0).align(true);
    /// ```
    pub fn align(mut self, align: bool) -> Merge {
        self.align = align;
        self
    }

    /// The options as the planner takes them, refused where only dascore
    /// merges by them. What dascore refuses of them is refused as its
    /// planner reads them (`checked`).
    pub(crate) fn resolved(&self) -> Result<Resolved> {
        let steps = match &self.tolerance {
            None => None,
            Some(Tolerance::Steps(steps)) => Some(*steps),
            Some(Tolerance::Quantity(_)) => return Err(needs("a tolerance that is a quantity")),
        };
        Ok(Resolved {
            conflict: self.conflict.policy(),
            steps,
            max_shift: self.max_shift,
            max_drift: self.max_drift,
            group: self.group.clone(),
            raise_missing: self.on_missing_dim == Missing::Raise,
        })
    }
}

/// The options a merge plans by.
pub(crate) struct Resolved {
    steps: Option<f64>,
    max_shift: Option<f64>,
    pub max_drift: Option<f64>,
    pub conflict: Policy,
    pub group: Option<Vec<String>>,
    pub raise_missing: bool,
}

impl Resolved {
    /// The most steps a label may be moved along `dim`, None for any number.
    pub fn drift(&self, dim: &str) -> Option<f64> {
        let still = self.max_shift.unwrap_or(MAX_SHIFT.0);
        self.max_drift.or((dim != "time").then_some(still))
    }

    /// The tolerance and `max_shift`, refused where dascore refuses them
    /// (`GapTolerance.from_user`, `resolve_max_shift`), tolerance first,
    /// then `max_drift`, which dascore has not.
    pub fn checked(&self, dim: &str) -> CoreResult<(Option<Seams>, f64)> {
        let tolerance = self.steps.map(|steps| steps_wide(steps, dim)).transpose()?;
        let max_shift = self.max_shift.unwrap_or(MAX_SHIFT.0);
        if !(0.0..0.5).contains(&max_shift) {
            let message = format!(
                "max_shift must be a plain number of steps with 0 <= max_shift < 0.5, got {}.",
                py_float(max_shift)
            );
            return Err(CoreError::text(Kind::Parameter, message));
        }
        if let Some(most) = self.max_drift.filter(|most| most.is_nan() || *most < 0.0) {
            let message = format!(
                "max_drift must be a number of steps, 0 or more, got {}.",
                py_float(most)
            );
            return Err(CoreError::text(Kind::Parameter, message));
        }
        Ok((tolerance, max_shift))
    }
}

/// A tolerance of `steps`: a seam's whole width, in steps, neither NaN nor
/// negative.
fn steps_wide(steps: f64, dim: &str) -> CoreResult<Seams> {
    let refused = |why: &str| {
        let (name, shown) = (py_repr(dim), py_float(steps));
        let message = format!("The tolerance for {name} must {why}, got {shown}.");
        Err(CoreError::text(Kind::Parameter, message))
    };
    if steps.is_nan() {
        return refused("be finite");
    }
    if steps < 0.0 {
        return refused("not be negative");
    }
    Ok(Seams {
        count: Some(steps),
        excess: 0.0,
        seam: true,
        nearest: false,
    })
}

/// An option only dascore merges by.
fn needs(option: &str) -> Error {
    Error::NeedsDascore {
        why: format!("a merge with {option} is made only by dascore"),
    }
}
