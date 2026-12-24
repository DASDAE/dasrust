//! A recipe: an array made of members, and a view of it. Slicing,
//! transposing, squeezing and expanding change only the view, so chained
//! operations compose into one clip, made when the members are needed.

use std::sync::{Arc, OnceLock};

use super::block::{Block, Member, NEW_AXIS};
use super::identity;
use super::members::{Edge, Members, Part};
use super::source::Source;
use crate::error::{Error, Kind, Result};
use crate::values::CoordDType;

/// One output axis of a view: an axis of the base, or one inserted, of
/// length 1 or (sliced away) 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    Base(usize),
    New(bool),
}

#[derive(Debug)]
struct Base {
    members: Members,
    shape: Vec<i64>,
    dtype: CoordDType,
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
        let members = Members::of_block(&block);
        Recipe::of_members(members, block.shape, block.dtype)
    }

    /// The whole array of `shape` and `dtype` members describe.
    pub fn of_members(members: Members, shape: Vec<i64>, dtype: CoordDType) -> Recipe {
        assert_eq!(
            members.ndim(),
            shape.len(),
            "a member's place on every axis"
        );
        let window = shape.iter().map(|&n| (0, n)).collect();
        let axes = (0..shape.len()).map(Axis::Base).collect();
        let rows = (0, members.len());
        Recipe {
            base: Arc::new(Base {
                members,
                shape,
                dtype,
            }),
            window,
            axes,
            rows,
            id: OnceLock::new(),
        }
    }

    /// One source read in order into an output of `shape`: its window from
    /// `starts`, in a source `extent` long along each axis. An output of no
    /// samples reads none.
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
        if !shape.contains(&0) {
            block.push(Member {
                source: 0,
                cast: None,
                out_start: vec![0; ndim],
                out_stop: shape,
                src_axis: (0..ndim as i64).collect(),
                src_start: starts,
                src_extent: extent,
            });
        }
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

    /// The output axis the base's members are joined along, where they
    /// are joined along one axis and the view shows it.
    pub fn joined_axis(&self) -> Option<usize> {
        let joined = self.base.members.axis()?;
        self.axes.iter().position(|a| *a == Axis::Base(joined))
    }

    pub fn shape(&self) -> Vec<i64> {
        self.axes.iter().map(|a| self.length(*a)).collect()
    }

    /// The length of output axis `axis`.
    pub fn length_of(&self, axis: usize) -> i64 {
        self.length(self.axes[axis])
    }

    pub fn ndim(&self) -> usize {
        self.axes.len()
    }

    /// The number of samples, counted past an i64.
    pub fn size(&self) -> i128 {
        self.shape()
            .iter()
            .fold(1, |n, &x| n.saturating_mul(i128::from(x)))
    }

    pub fn dtype(&self) -> &CoordDType {
        &self.base.dtype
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
        let members = &self.base.members;
        let Some(axis) = members.axis() else {
            return (low, high);
        };
        let (start, stop) = window[axis];
        let first = members.first_past(axis, (low, high), Edge::Stop, start);
        let last = members.first_past(axis, (low, high), Edge::Start, stop);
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
        (0..self.base.shape.len())
            .filter(|b| !self.axes.contains(&Axis::Base(*b)))
            .collect()
    }

    fn is_whole(&self) -> bool {
        let base = &self.base;
        self.rows == (0, base.members.len())
            && self
                .axes
                .iter()
                .copied()
                .eq((0..base.shape.len()).map(Axis::Base))
            && self
                .window
                .iter()
                .zip(&base.shape)
                .all(|(w, &n)| *w == (0, n))
    }

    /// The members the view shows, clipped to it, in canonical order.
    ///
    /// The axes are the output's and then each squeezed base axis, of
    /// length 1, so the block's C-order layout is the output's.
    pub fn block(&self) -> Result<Block> {
        self.made_block(false)
    }

    /// The block a fill reads: `block`, its sources shared where their
    /// chunk keeps them made, and made with no origin id otherwise.
    pub fn fill_block(&self) -> Result<Block> {
        self.made_block(true)
    }

    fn made_block(&self, fill: bool) -> Result<Block> {
        let base = &self.base;
        let (shape, dtype) = (base.shape.clone(), base.dtype.clone());
        if self.is_whole() {
            return base
                .members
                .block(shape, dtype, self.rows, fill, |m, out| out.push_ref(m));
        }
        let full: Vec<Axis> = self
            .axes
            .iter()
            .copied()
            .chain(self.hidden().into_iter().map(Axis::Base))
            .collect();
        let shape: Vec<i64> = full.iter().map(|a| self.length(*a)).collect();
        if shape.contains(&0) {
            let none: Arc<[Source]> = Arc::from(vec![]);
            return Ok(Block::empty(shape, dtype, none, Arc::from(vec![])));
        }
        let clipped = self
            .window
            .iter()
            .zip(&base.shape)
            .any(|(w, &n)| *w != (0, n));
        let mut out = (base.members).block(shape, dtype, self.rows, fill, |m, out| {
            self.clip(m, &full, out)
        })?;
        if clipped {
            out.flatten_constants();
        }
        Ok(out.canonical())
    }

    /// One base member clipped to the window onto the end of `out`, on the
    /// output's axes; nothing where the window misses it.
    fn clip(&self, base: &Member, full: &[Axis], out: &mut Block) {
        let ndim = self.base.shape.len();
        let (start, stop) = (&base.out_start, &base.out_stop);
        let low = |b: usize| start[b].max(self.window[b].0);
        let high = |b: usize| stop[b].min(self.window[b].1);
        if (0..ndim).any(|b| high(b) <= low(b)) {
            return;
        }
        out.source.push(base.source);
        out.cast.push(base.cast);
        for axis in full {
            let (a, z, s, w, e) = match *axis {
                Axis::Base(b) => {
                    let moved = if base.src_axis[b] >= 0 {
                        low(b) - start[b]
                    } else {
                        0
                    };
                    let origin = self.window[b].0;
                    (
                        low(b) - origin,
                        high(b) - origin,
                        base.src_axis[b],
                        base.src_start[b] + moved,
                        base.src_extent[b],
                    )
                }
                Axis::New(_) => (0, 1, NEW_AXIS, 0, 0),
            };
            out.out_start.push(a);
            out.out_stop.push(z);
            out.src_axis.push(s);
            out.src_start.push(w);
            out.src_extent.push(e);
        }
    }

    /// Whether joining along `axis` can share this array's members as they
    /// lie: its axes in order, whole on every other axis, and its members
    /// whole slabs laid in order along `axis`.
    pub fn stacks_along(&self, axis: usize) -> bool {
        let base = &self.base;
        self.axes
            .iter()
            .copied()
            .eq((0..base.shape.len()).map(Axis::Base))
            && self
                .window
                .iter()
                .zip(&base.shape)
                .enumerate()
                .all(|(b, (w, &n))| b == axis || *w == (0, n))
            && base.members.stacked_along(axis)
            && base.members.moved_along(axis)
    }

    /// Whether the members the view shows are whole slabs of it laid end
    /// to end along `axis`, as dascore's `rechunk` asks (`_check_stack`).
    pub fn slabs_along(&self, axis: usize) -> Result<bool> {
        if self.stacks_along(axis) {
            return Ok(true);
        }
        let block = self.block()?;
        let shape = &block.shape;
        let whole = (0..block.len()).all(|m| {
            let (start, stop) = (block.out_start(m), block.out_stop(m));
            (0..shape.len()).all(|b| b == axis || (start[b] == 0 && stop[b] == shape[b]))
        });
        let mut at = 0;
        let tiles = (0..block.len()).all(|m| {
            let starts = block.out_start(m)[axis] == at;
            at = block.out_stop(m)[axis];
            starts
        }) && at == shape[axis];
        Ok(whole && (tiles || block.size() == 0))
    }

    /// The parts holding the members this view shows, clipped to it and
    /// moved to start at `offset` along `axis`, onto the end of `out`; see
    /// `stacks_along`.
    pub fn parts_along(&self, axis: usize, offset: i64, out: &mut Vec<Part>) {
        let window = self.window[axis];
        let moved = (axis, window, offset - window.0);
        self.base.members.parts_in(self.rows, moved, out);
    }

    /// Where the members the view shows start and stop along output axis
    /// `axis`, in order, and whether each reads a stored array: the pieces
    /// a read of the view can be cut into without one reading two members.
    pub fn spans_along(&self, axis: usize) -> Result<Vec<(i64, i64, bool)>> {
        let block = self.block()?;
        let mut spans: Vec<(i64, i64, bool)> = (0..block.len())
            .map(|m| {
                let stored = matches!(block.source_of(m), Source::Stored(_));
                (block.out_start(m)[axis], block.out_stop(m)[axis], stored)
            })
            .collect();
        spans.sort_by_key(|&(start, stop, _)| (start, stop));
        // members tiling the other axes share a span
        spans.dedup_by(|later, kept| {
            let same = (later.0, later.1) == (kept.0, kept.1);
            kept.2 &= !same || later.2;
            same
        });
        Ok(spans)
    }

    /// How many members the view can touch.
    pub fn touched(&self) -> usize {
        self.rows.1 - self.rows.0
    }

    /// The bytes the base's members hold.
    pub fn heap_bytes(&self) -> usize {
        self.base.members.heap_bytes()
    }

    #[cfg(test)]
    pub fn members(&self) -> &Members {
        &self.base.members
    }

    /// How many of `other`'s parts read a chunk this array's parts read.
    #[cfg(test)]
    pub fn chunks_shared(&self, other: &Recipe) -> usize {
        let mine: Vec<_> = (self.base.members.parts().iter())
            .map(|p| Arc::as_ptr(&p.chunk))
            .collect();
        (other.base.members.parts().iter())
            .filter(|p| mine.contains(&Arc::as_ptr(&p.chunk)))
            .count()
    }

    /// The id of the array, worked out once; see `identity`.
    pub fn data_id(&self) -> Result<Arc<str>> {
        self.id
            .get_or_init(|| {
                let block = self.block()?;
                identity::data_id(&block, self.ndim()).map(Arc::from)
            })
            .clone()
    }
}
