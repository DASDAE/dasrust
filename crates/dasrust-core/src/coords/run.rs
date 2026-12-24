//! Runs: the pieces a numeric coordinate holds, and how neighbours fuse.

use crate::coords::blank::Blank;
use crate::coords::exact_grid::ExactGrid;
use crate::coords::float_grid::FloatGrid;
use crate::coords::window::Window;
use crate::error::Result;
use crate::values::{Column, DType, Num};

#[derive(Clone, Debug)]
pub enum Run {
    Exact(ExactGrid),
    Float(FloatGrid),
    Labels(Window),
    Blank(Blank),
}

impl Run {
    pub fn len(&self) -> usize {
        match self {
            Run::Exact(g) => g.count as usize,
            Run::Float(g) => g.count as usize,
            Run::Labels(w) => w.count as usize,
            Run::Blank(b) => b.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_grid(&self) -> bool {
        matches!(self, Run::Exact(_) | Run::Float(_))
    }

    /// The labels at these indices of a grid, as `dtype`.
    pub fn grid_labels(&self, indices: &[i64], dtype: &DType) -> Result<Column> {
        match self {
            Run::Exact(g) => g.labels(indices, dtype),
            Run::Float(g) => g.labels(indices, dtype),
            _ => unreachable!("only grids compute labels"),
        }
    }

    /// The spacing a grid states between neighbouring labels.
    pub fn grid_step(&self, dtype: &DType) -> Result<Num> {
        match self {
            Run::Exact(g) => g.step(dtype),
            Run::Float(g) => g.step(),
            _ => unreachable!("only grids have a step"),
        }
    }

    /// A grid at another length (`Grid.resized`).
    pub fn grid_resized(&self, count: i64, dtype: &DType) -> Result<Run> {
        Ok(match self {
            Run::Exact(g) => Run::Exact(g.resized(count)?),
            Run::Float(g) => Run::Float(g.resized(count, dtype)?),
            _ => unreachable!("only grids resize"),
        })
    }

    /// A grid's samples `first, first + stride, ...` (count of them).
    pub fn grid_sliced(&self, first: i64, stride: i64, count: i64) -> Result<Run> {
        Ok(match self {
            Run::Exact(g) => Run::Exact(g.sliced(first as i128, stride as i128, count)?),
            Run::Float(g) => Run::Float(g.sliced(first, stride, count)?),
            _ => unreachable!("only grids slice"),
        })
    }
}

/// Fuse each run which is exactly the next samples of its predecessor
/// (`_fuse_runs`): grids continuing one another's arithmetic, and windows
/// reading on through one store.
pub fn fuse(runs: Vec<Run>) -> Result<Vec<Run>> {
    let mut out: Vec<Run> = Vec::with_capacity(runs.len());
    for run in runs {
        let fused = match (out.last(), &run) {
            (Some(Run::Exact(prev)), Run::Exact(next)) if continues_exact(prev, next) => {
                Some(Run::Exact(prev.sliced(0, 1, prev.count + next.count)?))
            }
            (Some(Run::Float(prev)), Run::Float(next)) if continues_float(prev, next)? => {
                let count = prev.count + next.count;
                Some(Run::Float(
                    if prev.parent.is_none() && next.parent.is_none() {
                        FloatGrid::new(prev.origin, prev.step, count, prev.k0, None, prev.stride)?
                    } else {
                        prev.sliced(0, 1, count)?
                    },
                ))
            }
            (Some(Run::Labels(prev)), Run::Labels(next)) if next.abuts(prev) => {
                Some(Run::Labels(Window {
                    count: prev.count + next.count,
                    ..prev.clone()
                }))
            }
            _ => None,
        };
        match fused {
            Some(run) => *out.last_mut().expect("a run fused onto one") = run,
            None => out.push(run),
        }
    }
    // the room for runs that fused would stay with the coordinate
    out.shrink_to_fit();
    Ok(out)
}

fn continues_exact(prev: &ExactGrid, next: &ExactGrid) -> bool {
    if (prev.num, prev.den) != (next.num, next.den) {
        return false;
    }
    let step = prev.step_ticks();
    let end = crate::values::Frac::int(prev.count as i128)
        .checked_mul(step)
        .and_then(|x| prev.ideal_origin().checked_add(x));
    end == Some(next.ideal_origin())
}

fn continues_float(prev: &FloatGrid, next: &FloatGrid) -> Result<bool> {
    if !prev.step.num_eq(next.step) {
        return Ok(false);
    }
    if prev.parent.is_some() || next.parent.is_some() {
        let first = prev.parent.unwrap_or(prev.count);
        let second = next.parent.unwrap_or(next.count);
        return Ok(prev.origin.num_eq(next.origin)
            && first == second
            && prev.stride == next.stride
            && next.k0 == prev.k0 + prev.count * prev.stride);
    }
    let end = (prev.origin + (Num::PyInt(prev.count as i128) * prev.step)?)?;
    Ok(end.num_eq(next.origin))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::values::Store;
    use std::sync::Arc;

    fn exact(origin: i128, num: i128, den: i128, count: i64, phase: i128) -> Run {
        Run::Exact(ExactGrid::new(origin, num, den, count, 0, phase).unwrap())
    }

    #[test]
    fn continuing_exact_grids_fuse() {
        let fused = fuse(vec![exact(0, 3, 2, 4, 0), exact(6, 3, 2, 5, 0)]).unwrap();
        assert_eq!(fused.len(), 1);
        assert!(matches!(&fused[0], Run::Exact(g) if g.count == 9));
        // a gap of one sample keeps them apart
        let apart = fuse(vec![exact(0, 3, 2, 4, 0), exact(7, 3, 2, 5, 1)]).unwrap();
        assert_eq!(apart.len(), 2);
    }

    #[test]
    fn fused_exact_labels_are_the_parts() {
        let a = ExactGrid::new(0, 7, 3, 5, 0, 1).unwrap();
        let b = a.sliced(5, 1, 6).unwrap();
        let fused = fuse(vec![Run::Exact(a), Run::Exact(b)]).unwrap();
        let Run::Exact(whole) = &fused[0] else {
            panic!("fused into one grid")
        };
        for k in 0..11 {
            assert_eq!(whole.tick(k), a.tick(k));
        }
    }

    #[test]
    fn continuing_float_grids_fuse() {
        let a = FloatGrid::plain(Num::PyFloat(0.0), Num::PyFloat(0.5), 4).unwrap();
        let b = FloatGrid::plain(Num::PyFloat(2.0), Num::PyFloat(0.5), 4).unwrap();
        let fused = fuse(vec![Run::Float(a), Run::Float(b)]).unwrap();
        assert!(matches!(&fused[..], [Run::Float(g)] if g.count == 8));
        let c = FloatGrid::plain(Num::PyFloat(2.5), Num::PyFloat(0.5), 4).unwrap();
        assert_eq!(fuse(vec![Run::Float(a), Run::Float(c)]).unwrap().len(), 2);
    }

    #[test]
    fn slices_of_one_parent_fuse() {
        let g = FloatGrid::plain(Num::PyFloat(0.1), Num::PyFloat(0.1), 50).unwrap();
        let (a, b) = (g.sliced(0, 1, 20).unwrap(), g.sliced(20, 1, 10).unwrap());
        let fused = fuse(vec![Run::Float(a), Run::Float(b)]).unwrap();
        assert!(matches!(&fused[..], [Run::Float(g)] if g.count == 30));
        // every other sample, the second slice where the first stops
        let (a, b) = (g.sliced(0, 2, 10).unwrap(), g.sliced(20, 2, 10).unwrap());
        let fused = fuse(vec![Run::Float(a), Run::Float(b)]).unwrap();
        assert!(matches!(&fused[..], [Run::Float(g)] if (g.count, g.stride) == (20, 2)));
    }

    #[test]
    fn abutting_windows_fuse() {
        let column = Column::i64s(vec![0, 1, 5, 9, 10]);
        let store = Arc::new(Store::from_column(&column, vec![5]));
        let whole = Window::whole(store);
        let (a, b) = (whole.window(0, 1, 2), whole.window(2, 1, 3));
        let fused = fuse(vec![Run::Labels(a.clone()), Run::Labels(b)]).unwrap();
        assert!(matches!(&fused[..], [Run::Labels(w)] if w.count == 5 && w.is_whole()));
        let gap = whole.window(3, 1, 2);
        assert_eq!(
            fuse(vec![Run::Labels(a), Run::Labels(gap)]).unwrap().len(),
            2
        );
    }
}
