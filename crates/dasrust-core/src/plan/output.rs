//! A plan's outputs along a dimension and the members feeding them, as
//! `chunk` and `concatenate` plan them and assembly reads them.

use std::collections::HashMap;
use std::sync::Arc;

use super::along::Origin;
use super::seams;
use crate::coords::exact_grid::ExactGrid;
use crate::coords::float_grid::{FloatTerms, Linspace};
use crate::error::Warning;
use crate::relation::Family;
use crate::relation::defs::{Bound, RunRow, Terms};

/// How conflicting attrs within an output are settled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conflict {
    Raise,
    Drop,
    KeepFirst,
}

impl Conflict {
    /// A policy by dascore's name for it; any other raises.
    pub fn named(name: &str) -> Conflict {
        match name {
            "drop" => Conflict::Drop,
            "keep_first" => Conflict::KeepFirst,
            _ => Conflict::Raise,
        }
    }

    /// The policy's name as dascore spells it.
    pub fn name(self) -> &'static str {
        match self {
            Conflict::Raise => "raise",
            Conflict::Drop => "drop",
            Conflict::KeepFirst => "keep_first",
        }
    }
}

/// How a plan's outputs are assembled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// Members laid end to end, labelled on their stretch's grid.
    #[default]
    Chunk,
    /// Members joined as dascore's `concatenate_planned` joins them.
    Concat,
}

/// An output's slice of its stretch's grid, as assembly relabels with it:
/// the grid's terms, the slice's first position and size, and the dtype
/// its labels are stated in.
#[derive(Clone, Debug, PartialEq)]
pub enum Stretch {
    /// The stretch has no grid; the output keeps the labels as recorded.
    Labels,
    Exact {
        grid: ExactGrid,
        first: i64,
        size: i64,
        dtype: Arc<str>,
    },
    Float {
        grid: Linspace,
        first: i64,
        size: i64,
        dtype: Arc<str>,
    },
}

impl Stretch {
    /// How far apart its grid's samples lie, in whole ticks where they are
    /// a `time`'s; None without a grid.
    pub fn step(&self, time: bool) -> Option<Bound> {
        match self {
            Stretch::Labels => None,
            Stretch::Float { grid, .. } => Some(Bound::Num(grid.step.abs())),
            Stretch::Exact { grid, .. } if time => {
                let ticks = i64::try_from((grid.num / grid.den).abs());
                ticks.ok().map(Bound::Ticks)
            }
            Stretch::Exact { grid, .. } => {
                Some(Bound::Num((grid.num as f64 / grid.den as f64).abs()))
            }
        }
    }
}

/// One output of a plan.
#[derive(Clone, Debug)]
pub struct Output {
    pub id: i64,
    /// The family its rows hold the dimension in.
    pub family: Family,
    /// The relation row its carried columns are read from: the member it
    /// loads first, else its partition's first.
    pub first: usize,
    /// Its envelope; none where its members state no values along the
    /// dimension, which only a concatenation plans.
    pub lo: Option<Bound>,
    pub hi: Option<Bound>,
    pub step: Option<Bound>,
    /// An exact grid's `(num, den, phase, len)` the envelope cannot state.
    pub grid: Option<Terms>,
    /// A float grid of which its samples are a part, and its length.
    pub float: Option<(FloatTerms, i64)>,
    pub stretch: Option<Stretch>,
    pub dtype: Arc<str>,
    /// The stated numeric dtype of the dimension, where every row states one.
    pub coord_dtype: Option<Arc<str>>,
    pub units: Option<Arc<str>>,
    /// Which policed columns it carries.
    pub carried: Vec<bool>,
    /// Its one whole member's size.
    pub size: Option<i64>,
    /// A concatenation's: the dimension is one its members lack.
    pub new_dim: bool,
    /// A concatenation's: the joined coordinate's segments, where it has
    /// more than one.
    pub runs: Vec<RunRow>,
    /// A concatenation's: the identity of a dimension its members hold
    /// without values, a lone member's own or a digest of those it joins.
    pub key: Option<Arc<str>>,
}

/// One member: a slice of a relation row feeding an output.
#[derive(Clone, Debug)]
pub struct Member {
    pub output: i64,
    pub row: usize,
    pub lo: Bound,
    pub hi: Bound,
    pub step: Option<Bound>,
    pub modified: bool,
    pub units: Option<Arc<str>>,
    /// Where planning cut its row at the row's runs, where its segment's
    /// samples count from (`_{dim}_source_envelope`).
    pub segment: Option<Origin>,
    /// What a chunk's plan records of it; other plans' members have none.
    pub record: Option<Record>,
}

/// What a chunk plan says of a member (`_describe_pieces`): why it starts
/// where it does, how far its stretch's grid moved its labels at most, in
/// steps, how many of its samples an earlier row's overlap dropped, and how
/// many it holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Record {
    pub reason: Reason,
    pub shift: f64,
    pub dropped: i64,
    /// How many positions of its output's slice of the grid it holds
    /// samples at.
    pub held: i64,
}

/// Why a member starts where it does: where its row's kept samples do, as
/// its row met the row before it, or where a window starts inside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    Stretch,
    Gap,
    Seam,
    Tolerance,
    Window,
}

impl Reason {
    /// The reason as dascore's plan names it.
    pub fn name(self) -> &'static str {
        match self {
            Reason::Stretch => "stretch",
            Reason::Gap => "gap",
            Reason::Seam => "seam",
            Reason::Tolerance => "tolerance",
            Reason::Window => "window",
        }
    }

    /// The reason of a row's first kept sample, from how the seam test
    /// joined it.
    pub(super) fn joined(code: u8) -> Reason {
        match code {
            seams::STRETCH => Reason::Stretch,
            seams::SEAM => Reason::Seam,
            seams::TOLERANCE => Reason::Tolerance,
            _ => Reason::Gap,
        }
    }
}

/// A data size resolved into a length over one partition, as dascore's
/// plan records it (`params["size"]["partitions"]`).
#[derive(Clone, Debug, PartialEq)]
pub struct Size {
    /// The id of the partition's first output.
    pub first_output: i64,
    pub dtype: Arc<str>,
    pub itemsize: i64,
    /// Samples in one slab across the dimension.
    pub slab: i64,
    /// Samples along it the size holds, at least one.
    pub samples: i64,
    pub packing: f64,
    /// One sample already exceeds the size.
    pub clamped: bool,
}

/// A plan of outputs along a dimension, as `chunk` and `concatenate` make one.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub mode: Mode,
    /// The frame columns policed per partition, in frame order.
    pub policed: Vec<String>,
    /// The group attrs it partitions by.
    pub group: Vec<String>,
    pub outputs: Vec<Output>,
    /// Per output of a chunk's plan, the first label and the least patch
    /// row of its stretch, which put the stretches in order.
    pub places: Vec<(Bound, i64)>,
    /// Where the outputs of each kind but the first begin, where kinds
    /// plan apart.
    pub kinds: Vec<usize>,
    pub members: Vec<Member>,
    pub warnings: Vec<Warning>,
    /// A seam only `tolerance` joins is wider than 1.5 steps.
    pub tolerance_spread: bool,
    /// Each partition's resolved data size, for a length given as one.
    pub sizes: Vec<Size>,
    /// A fill's plan, whose outputs hold samples no member does.
    pub fill: bool,
}

/// How an output's samples lie on the grid its labels are set to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placed {
    /// The positions its members hold samples at, and those it has: a fill
    /// gives the others its value.
    pub held: i64,
    pub size: i64,
    /// Its labels are set anew, which discards the bounds of its cells.
    pub regridded: bool,
}

impl Plan {
    /// How each output's samples lie on its grid, its `members` as `grouped`
    /// gives them. One without a grid keeps its labels as recorded, so nothing
    /// is filled there; a fill's output of one recorded sample, cut from a
    /// longer stretch, loads as it was.
    pub fn placed(&self, members: &[Vec<&Member>]) -> Vec<Placed> {
        let placed = |(o, members): (&Output, &Vec<&Member>)| {
            let (size, count) = match &o.stretch {
                Some(Stretch::Exact { grid, size, .. }) => (*size, grid.count),
                Some(Stretch::Float { grid, size, .. }) => (*size, grid.count),
                Some(Stretch::Labels) | None => {
                    return Placed {
                        held: 1,
                        size: 1,
                        regridded: false,
                    };
                }
            };
            let held = match self.fill {
                true => (members.iter().filter_map(|m| m.record))
                    .map(|r| r.held)
                    .sum(),
                false => size,
            };
            let kept = self.fill && held > 0 && size == 1 && count > 1;
            Placed {
                held,
                size,
                regridded: !kept,
            }
        };
        self.outputs.iter().zip(members).map(placed).collect()
    }

    /// The plan with each output's consecutive members cut from one row's
    /// runs read as one member spanning them (`coalesce_runs`).
    pub fn coalesced(mut self) -> Plan {
        let mut out: Vec<Member> = Vec::with_capacity(self.members.len());
        for m in self.members.drain(..) {
            match out.last_mut() {
                Some(last) if last.output == m.output && last.row == m.row => {
                    last.lo = super::concat::min_bound(&last.lo, &m.lo);
                    last.hi = super::concat::max_bound(&last.hi, &m.hi);
                    if let (Some(all), Some(more)) = (&mut last.record, &m.record) {
                        all.held += more.held;
                    }
                }
                _ => out.push(m),
            }
        }
        self.members = out;
        self
    }

    /// Each output's members, outputs and members in plan order.
    pub fn grouped(&self) -> Vec<Vec<&Member>> {
        let at: HashMap<i64, usize> = self
            .outputs
            .iter()
            .enumerate()
            .map(|(j, o)| (o.id, j))
            .collect();
        let mut out = vec![vec![]; self.outputs.len()];
        for m in &self.members {
            out[at[&m.output]].push(m);
        }
        out
    }

    /// `grouped`, the members copied, as assembly holds them.
    pub fn members_by_output(&self) -> Vec<Vec<Member>> {
        let copied = |g: Vec<&Member>| g.into_iter().cloned().collect();
        self.grouped().into_iter().map(copied).collect()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn member(output: i64, row: usize) -> Member {
        Member {
            output,
            row,
            lo: Bound::Num(0.0),
            hi: Bound::Num(1.0),
            step: None,
            modified: false,
            units: None,
            segment: None,
            record: None,
        }
    }

    pub(crate) fn output(id: i64, first: usize) -> Output {
        Output {
            id,
            family: Family::Num,
            first,
            lo: None,
            hi: None,
            step: None,
            grid: None,
            float: None,
            stretch: None,
            dtype: Arc::from("float64"),
            coord_dtype: None,
            units: None,
            carried: vec![],
            size: None,
            new_dim: false,
            runs: vec![],
            key: None,
        }
    }

    #[test]
    fn members_group_by_output_in_plan_order() {
        // outputs not in id order, their members interleaved
        let plan = Plan {
            outputs: vec![output(3, 0), output(1, 0)],
            members: vec![member(1, 0), member(3, 1), member(1, 2)],
            ..Default::default()
        };
        let rows = |g: &[Vec<Member>]| -> Vec<Vec<usize>> {
            g.iter()
                .map(|ms| ms.iter().map(|m| m.row).collect())
                .collect()
        };
        assert_eq!(rows(&plan.members_by_output()), [vec![1], vec![0, 2]]);
        let borrowed: Vec<usize> = plan.grouped()[1].iter().map(|m| m.row).collect();
        assert_eq!(borrowed, [0, 2]);
    }
    fn recorded(output: i64, row: usize, held: i64) -> Member {
        let record = Record {
            reason: Reason::Window,
            shift: 0.0,
            dropped: 0,
            held,
        };
        Member {
            record: Some(record),
            ..member(output, row)
        }
    }

    #[test]
    fn a_fill_counts_what_its_members_hold() {
        let grid = Linspace {
            origin: 0.0,
            step: 1.0,
            count: 9,
        };
        let slice = |first, size| {
            Some(Stretch::Float {
                grid,
                first,
                size,
                dtype: Arc::from("float64"),
            })
        };
        let stretches = [slice(0, 6), slice(6, 1), slice(7, 1), Some(Stretch::Labels)];
        let outputs = stretches
            .into_iter()
            .enumerate()
            .map(|(i, stretch)| Output {
                stretch,
                ..output(i as i64, 0)
            });
        // two segments of row 0 on either side of a missing sample
        let members = vec![
            recorded(0, 0, 2),
            recorded(0, 0, 3),
            recorded(1, 0, 1),
            recorded(2, 0, 0),
            recorded(3, 1, 0),
        ];
        let plan = Plan {
            outputs: outputs.collect(),
            members,
            fill: true,
            ..Default::default()
        }
        .coalesced();
        assert_eq!(plan.members.len(), 4);
        let seen = |plan: &Plan| -> Vec<(i64, i64, bool)> {
            let placed = plan.placed(&plan.grouped());
            let each = placed.iter().map(|p| (p.held, p.size, p.regridded));
            each.collect()
        };
        let kept = (1, 1, false);
        assert_eq!(seen(&plan), [(5, 6, true), kept, (0, 1, true), kept]);
        // a merge has no sample its members lack
        let plan = Plan {
            fill: false,
            ..plan
        };
        let whole = (1, 1, true);
        assert_eq!(seen(&plan), [(6, 6, true), whole, whole, kept]);
    }
}
