//! A recipe: an array made of members, and a view of it. Slicing,
//! transposing, squeezing and expanding change only the view, so chained
//! operations compose into one clip, made when the members are needed.

use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

use super::block::{Block, Member, NEW_AXIS};
use super::identity;
use super::source::{Source, Stored};
use crate::coords::numeric::CoordDType;
use crate::error::{Error, Kind, Result};

/// One output axis of a view: an axis of the base, or one inserted, of
/// length 1 or (sliced away) 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    Base(usize),
    New(bool),
}

#[derive(Debug)]
struct Base {
    block: Block,
    concat_axis: Option<usize>,
}

/// An array a block describes, seen through a window of it.
///
/// The window holds a start and stop per base axis. A base axis no output
/// axis shows is squeezed: its window holds one sample.
#[derive(Debug)]
pub struct Recipe {
    base: Arc<Base>,
    window: Vec<(i64, i64)>,
    axes: Vec<Axis>,
    /// The members the window can touch.
    rows: (usize, usize),
    id: OnceLock<Result<Arc<str>>>,
}

impl Recipe {
    /// The whole array a block describes; nothing is checked until a fill.
    pub fn new(block: Block) -> Recipe {
        let window = block.shape.iter().map(|&n| (0, n)).collect();
        let axes = (0..block.ndim()).map(Axis::Base).collect();
        let rows = (0, block.len());
        let concat_axis = block.concat_axis();
        Recipe {
            base: Arc::new(Base { block, concat_axis }),
            window,
            axes,
            rows,
            id: OnceLock::new(),
        }
    }

    /// One source read in order into an output of `shape`: its window from
    /// `starts`, in a source `extent` long along each axis.
    pub fn of_source(
        source: Source,
        shape: Vec<i64>,
        starts: Vec<i64>,
        extent: Vec<i64>,
    ) -> Recipe {
        let ndim = shape.len();
        let mut block = Block::empty(
            shape.clone(),
            source.dtype().clone(),
            Arc::from(vec![source]),
            Arc::from(vec![]),
        );
        block.push(Member {
            source: 0,
            cast: None,
            out_start: vec![0; ndim],
            out_stop: shape,
            src_axis: (0..ndim as i64).collect(),
            src_start: starts,
            src_extent: extent,
        });
        Recipe::new(block)
    }

    /// The array a block describes whose first `shown` axes are the
    /// output's; the rest, each of length 1, are squeezed.
    pub fn shown(block: Block, shown: usize) -> Recipe {
        assert!(
            block.shape[shown..].iter().all(|&n| n == 1),
            "squeezed axes of length 1"
        );
        let mut recipe = Recipe::new(block);
        recipe.axes.truncate(shown);
        recipe
    }

    fn viewed(&self, window: Vec<(i64, i64)>, axes: Vec<Axis>, rows: (usize, usize)) -> Recipe {
        Recipe {
            base: self.base.clone(),
            window,
            axes,
            rows,
            id: OnceLock::new(),
        }
    }

    fn length(&self, axis: Axis) -> i64 {
        match axis {
            Axis::Base(b) => self.window[b].1 - self.window[b].0,
            Axis::New(full) => full as i64,
        }
    }

    pub fn shape(&self) -> Vec<i64> {
        self.axes.iter().map(|a| self.length(*a)).collect()
    }

    pub fn ndim(&self) -> usize {
        self.axes.len()
    }

    pub fn size(&self) -> i64 {
        self.shape().iter().product()
    }

    pub fn dtype(&self) -> &CoordDType {
        &self.base.block.dtype
    }

    /// The stored arrays the members read, which a fill reads from files.
    pub fn stored(&self) -> impl Iterator<Item = &Stored> {
        self.base.block.sources.iter().filter_map(|s| match s {
            Source::Stored(stored) => Some(stored),
            _ => None,
        })
    }

    /// The samples `spans` select on the leading axes, each a `(start,
    /// stop)` within the axis.
    pub fn slice(&self, spans: &[(i64, i64)]) -> Recipe {
        assert!(spans.len() <= self.ndim(), "a span per axis at most");
        let (mut window, mut axes) = (self.window.clone(), self.axes.clone());
        for (axis, &(start, stop)) in axes.iter_mut().zip(spans) {
            let length = self.length(*axis);
            assert!(
                0 <= start && start <= stop && stop <= length,
                "a span inside its axis"
            );
            match axis {
                Axis::Base(b) => {
                    let low = window[*b].0;
                    window[*b] = (low + start, low + stop);
                }
                Axis::New(full) => *full = stop > start,
            }
        }
        let rows = self.candidates(&window);
        self.viewed(window, axes, rows)
    }

    /// The members a window can touch, narrowed by binary search along the
    /// axis the members are laid along.
    fn candidates(&self, window: &[(i64, i64)]) -> (usize, usize) {
        let (low, high) = self.rows;
        let Some(axis) = self.base.concat_axis else {
            return (low, high);
        };
        let block = &self.base.block;
        let (start, stop) = window[axis];
        let first = partition(low, high, |m| block.out_stop(m)[axis] <= start);
        let last = partition(low, high, |m| block.out_start(m)[axis] < stop);
        (first, first.max(last))
    }

    /// The output axes in a new order, as numpy's `transpose(axes)` takes
    /// it: negative axes count from the end.
    pub fn transpose(&self, order: &[i64]) -> Result<Recipe> {
        let ndim = self.ndim() as i64;
        if order.len() != self.ndim() {
            return Err(Error::text(Kind::Value, "axes don't match array"));
        }
        let mut seen = vec![false; self.ndim()];
        let mut axes = Vec::with_capacity(order.len());
        for &axis in order {
            let at = if axis < 0 { axis + ndim } else { axis };
            if !(0..ndim).contains(&at) {
                let msg = format!("axis {axis} is out of bounds for array of dimension {ndim}");
                return Err(Error::text(Kind::Axis, msg));
            }
            if std::mem::replace(&mut seen[at as usize], true) {
                return Err(Error::text(Kind::Value, "repeated axis in transpose"));
            }
            axes.push(self.axes[at as usize]);
        }
        Ok(self.viewed(self.window.clone(), axes, self.rows))
    }

    /// The array without one output axis of length 1.
    pub fn squeeze(&self, axis: usize) -> Result<Recipe> {
        if axis >= self.ndim() || self.length(self.axes[axis]) != 1 {
            let msg = "cannot select an axis to squeeze out which has size not equal to one";
            return Err(Error::text(Kind::Value, msg));
        }
        let mut axes = self.axes.clone();
        axes.remove(axis);
        Ok(self.viewed(self.window.clone(), axes, self.rows))
    }

    /// The array without the length-1 axes numpy's `squeeze(axis)` names,
    /// negative ones counting from the end, or without every length-1 axis
    /// for None; refused in numpy's words.
    pub fn squeezed(&self, axes: Option<&[i64]>) -> Result<Recipe> {
        let ndim = self.ndim() as i64;
        let mut chosen = match axes {
            None => (0..self.ndim())
                .filter(|&a| self.length(self.axes[a]) == 1)
                .collect(),
            Some(given) => {
                let mut out: Vec<usize> = Vec::with_capacity(given.len());
                for &axis in given {
                    let at = if axis < 0 { axis + ndim } else { axis };
                    if !(0..ndim).contains(&at) {
                        let msg =
                            format!("axis {axis} is out of bounds for array of dimension {ndim}");
                        return Err(Error::text(Kind::Axis, msg));
                    }
                    if out.contains(&(at as usize)) {
                        return Err(Error::text(Kind::Value, "duplicate value in 'axis'"));
                    }
                    out.push(at as usize);
                }
                out
            }
        };
        chosen.sort_unstable();
        let mut out = self.slice(&[]);
        for axis in chosen.into_iter().rev() {
            out = out.squeeze(axis)?;
        }
        Ok(out)
    }

    /// The array with a new axis of length 1 before output axis `axis`
    /// (`ndim` for the end).
    pub fn expand(&self, axis: usize) -> Recipe {
        assert!(axis <= self.ndim(), "an axis to insert before");
        let mut axes = self.axes.clone();
        axes.insert(axis, Axis::New(true));
        self.viewed(self.window.clone(), axes, self.rows)
    }

    /// The base axes no output axis shows, in base order.
    fn hidden(&self) -> Vec<usize> {
        (0..self.base.block.ndim())
            .filter(|b| !self.axes.contains(&Axis::Base(*b)))
            .collect()
    }

    fn is_whole(&self) -> bool {
        let block = &self.base.block;
        self.rows == (0, block.len())
            && self
                .axes
                .iter()
                .copied()
                .eq((0..block.ndim()).map(Axis::Base))
            && self
                .window
                .iter()
                .zip(&block.shape)
                .all(|(w, &n)| *w == (0, n))
    }

    /// The members the view shows, clipped to it, in canonical order.
    ///
    /// The axes are the output's and then each squeezed base axis, of
    /// length 1, so the block's C-order layout is the output's.
    pub fn block(&self) -> Cow<'_, Block> {
        if self.is_whole() {
            return Cow::Borrowed(&self.base.block);
        }
        let base = &self.base.block;
        let full: Vec<Axis> = self
            .axes
            .iter()
            .copied()
            .chain(self.hidden().into_iter().map(Axis::Base))
            .collect();
        let shape: Vec<i64> = full.iter().map(|a| self.length(*a)).collect();
        let mut out = Block::empty(
            shape.clone(),
            base.dtype.clone(),
            base.sources.clone(),
            base.casts.clone(),
        );
        if shape.contains(&0) {
            return Cow::Owned(out);
        }
        let clipped = self
            .window
            .iter()
            .zip(&base.shape)
            .any(|(w, &n)| *w != (0, n));
        for m in self.rows.0..self.rows.1 {
            if let Some(member) = self.clip(m, &full) {
                out.push(member);
            }
        }
        if clipped {
            out.flatten_constants();
        }
        Cow::Owned(out.canonical())
    }

    /// One base member clipped to the window, on the output's axes, or None
    /// where the window misses it.
    fn clip(&self, m: usize, full: &[Axis]) -> Option<Member> {
        let base = &self.base.block;
        let (start, stop) = (base.out_start(m), base.out_stop(m));
        let low: Vec<i64> = (0..base.ndim())
            .map(|b| start[b].max(self.window[b].0))
            .collect();
        let high: Vec<i64> = (0..base.ndim())
            .map(|b| stop[b].min(self.window[b].1))
            .collect();
        if low.iter().zip(&high).any(|(l, h)| h <= l) {
            return None;
        }
        let (src_axis, src_start, src_extent) =
            (base.src_axis(m), base.src_start(m), base.src_extent(m));
        let mut member = Member {
            source: base.source[m],
            cast: base.cast[m],
            out_start: vec![],
            out_stop: vec![],
            src_axis: vec![],
            src_start: vec![],
            src_extent: vec![],
        };
        for axis in full {
            let (a, z, s, w, e) = match *axis {
                Axis::Base(b) => {
                    let moved = if src_axis[b] >= 0 {
                        low[b] - start[b]
                    } else {
                        0
                    };
                    let origin = self.window[b].0;
                    (
                        low[b] - origin,
                        high[b] - origin,
                        src_axis[b],
                        src_start[b] + moved,
                        src_extent[b],
                    )
                }
                Axis::New(_) => (0, 1, NEW_AXIS, 0, 0),
            };
            member.out_start.push(a);
            member.out_stop.push(z);
            member.src_axis.push(s);
            member.src_start.push(w);
            member.src_extent.push(e);
        }
        Some(member)
    }

    /// The id of the array, worked out once; see `identity`.
    pub fn data_id(&self) -> Result<Arc<str>> {
        self.id
            .get_or_init(|| identity::data_id(&self.block(), self.ndim()).map(Arc::from))
            .clone()
    }
}

/// The first of `low..high` where `holds` fails, for a `holds` true up to
/// some point and false after, as numpy's `searchsorted` finds it.
fn partition(mut low: usize, mut high: usize, holds: impl Fn(usize) -> bool) -> usize {
    while low < high {
        let mid = low + (high - low) / 2;
        if holds(mid) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    low
}
