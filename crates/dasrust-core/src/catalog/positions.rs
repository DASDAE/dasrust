//! A view's positions, and the rows a window of them holds.
//!
//! Positions are of the rows a view presents. Where the replay drops
//! matches that dascore's index still counts, as it takes positions from
//! its candidates (`PatchCatalog.ordered_rows`), a window also holds the
//! dropped rows the same window over the matches holds, in the matches'
//! order. They replay to nothing, so the window presents the rows it picks,
//! framed on the rows dascore's window is framed on: their columns, an
//! empty window that lists none where dascore's does, and windows of it
//! framed as dascore's windows of its own are.

use std::collections::{HashMap, HashSet};

/// A view's positions.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Positions {
    /// The presented rows' ids, in presentation order.
    kept: Vec<i64>,
    counted: Option<Counted>,
}

/// The matches dascore's positions count, where the replay dropped some.
#[derive(Clone, Debug, Default, PartialEq)]
struct Counted {
    /// Their ids, in presentation order.
    rows: Vec<i64>,
    /// Whether the replay dropped each.
    dropped: Vec<bool>,
    /// Where each kept row is among them.
    kept_at: Vec<usize>,
}

impl Positions {
    /// Positions of the kept rows, and of the matches dascore's count where
    /// the replay dropped some of them.
    pub fn new(kept: Vec<i64>, counted: Option<Vec<i64>>) -> Positions {
        let counted = counted.map(|rows| {
            let at: HashMap<i64, usize> = rows.iter().enumerate().map(|(i, &r)| (r, i)).collect();
            let held: HashSet<i64> = kept.iter().copied().collect();
            Counted {
                dropped: rows.iter().map(|r| !held.contains(r)).collect(),
                // a kept row is a match, so it is always found
                kept_at: kept
                    .iter()
                    .map(|r| at.get(r).copied().unwrap_or(usize::MAX))
                    .collect(),
                rows,
            }
        });
        Positions { kept, counted }
    }

    /// The presented rows' ids, in presentation order.
    pub fn kept(&self) -> &[i64] {
        &self.kept
    }

    /// How many rows dascore's positions count.
    pub fn counted(&self) -> usize {
        self.counted
            .as_ref()
            .map_or(self.kept.len(), |c| c.rows.len())
    }

    /// The ids a window holds: the kept rows `kept` takes of their list and
    /// the dropped rows `counted` takes of the matches', in the matches'
    /// order, or its reverse for a window `backward`. Each is given its
    /// list's length and gives the positions it takes. A window of no kept
    /// row where dascore's takes some is framed on a dropped row, so it
    /// lists none, as its positions say, rather than holding none to replay.
    pub fn window<E>(
        &self,
        kept: impl Fn(usize) -> Result<Vec<usize>, E>,
        counted: impl Fn(usize) -> Result<Vec<usize>, E>,
        backward: bool,
    ) -> Result<Vec<i64>, E> {
        let picks = kept(self.kept.len())?;
        let Some(c) = &self.counted else {
            return Ok(picks.into_iter().map(|i| self.kept[i]).collect());
        };
        let taken = counted(c.rows.len())?;
        let mut held: Vec<(usize, i64)> = picks
            .into_iter()
            .map(|i| (c.kept_at[i], self.kept[i]))
            .collect();
        held.extend(
            taken
                .iter()
                .filter(|&&j| c.dropped[j])
                .map(|&j| (j, c.rows[j])),
        );
        if held.is_empty() && !taken.is_empty() {
            let first = c.dropped.iter().position(|d| *d);
            held.extend(first.map(|j| (j, c.rows[j])));
        }
        held.sort_unstable_by_key(|(at, _)| *at);
        if backward {
            held.reverse();
        }
        Ok(held.into_iter().map(|(_, r)| r).collect())
    }

    /// The ids left once `other`'s are taken away, as an unselect takes the
    /// rows a selection of these keeps: the rows these count that `other`
    /// does not, in this view's order, as dascore's positions take them;
    /// None where `other` counts none of these, which leaves the view whole.
    pub fn without(&self, other: &Positions) -> Option<Vec<i64>> {
        let theirs: HashSet<i64> = other.counts().iter().copied().collect();
        let ours = self.counts();
        let left: Vec<i64> = ours
            .iter()
            .copied()
            .filter(|r| !theirs.contains(r))
            .collect();
        (left.len() != ours.len()).then_some(left)
    }

    /// The rows dascore's positions count, in order.
    fn counts(&self) -> &[i64] {
        self.counted.as_ref().map_or(&self.kept, |c| &c.rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows 1 to 4, the replay dropping 2.
    fn dropping() -> Positions {
        Positions::new(vec![1, 3, 4], Some(vec![1, 2, 3, 4]))
    }

    fn slice(start: usize, stop: usize) -> impl Fn(usize) -> Result<Vec<usize>, ()> {
        move |n| Ok((start.min(n)..stop.min(n)).collect())
    }

    #[test]
    fn a_window_picks_the_kept_and_frames_on_the_counted_in_their_order() {
        let p = dropping();
        let window = |start, stop| p.window(slice(start, stop), slice(start, stop), false);
        assert_eq!(window(0, 4), Ok(vec![1, 2, 3, 4]));
        // the second and third kept, after the second counted
        assert_eq!(window(1, 3), Ok(vec![2, 3, 4]));
        let reversed = |n: usize| Ok::<_, ()>((0..n).rev().collect());
        assert_eq!(p.window(reversed, reversed, true), Ok(vec![4, 3, 2, 1]));
        // each list taken its own way, as a split steps through each
        assert_eq!(p.window(slice(0, 1), slice(0, 2), false), Ok(vec![1, 2]));
        // where the counted are the kept, only the kept
        let plain = Positions::new(vec![1, 3, 4], None);
        assert_eq!(
            plain.window(slice(1, 9), slice(0, 9), false),
            Ok(vec![3, 4])
        );
        assert_eq!((p.counted(), plain.counted()), (4, 3));
    }

    #[test]
    fn a_window_past_the_kept_is_framed_on_a_dropped_row() {
        let p = Positions::new(vec![1, 3], Some(vec![1, 2, 3]));
        // dascore's takes 3, a kept row this one does not reach
        assert_eq!(p.window(slice(2, 3), slice(2, 3), false), Ok(vec![2]));
        // dascore's takes none either
        assert_eq!(p.window(slice(5, 9), slice(5, 9), false), Ok(vec![]));
    }

    #[test]
    fn taking_away_leaves_what_the_other_does_not_count() {
        let p = dropping();
        // nothing counted in common leaves the view whole
        assert_eq!(p.without(&Positions::new(vec![], None)), None);
        assert_eq!(p.without(&Positions::new(vec![9], Some(vec![9, 8]))), None);
        // a kept row taken away; the dropped one stays to frame on
        assert_eq!(
            p.without(&Positions::new(vec![3], None)),
            Some(vec![1, 2, 4])
        );
        // the dropped row, counted by the other, goes too
        let other = Positions::new(vec![3], Some(vec![2, 3]));
        assert_eq!(p.without(&other), Some(vec![1, 4]));
    }
}
