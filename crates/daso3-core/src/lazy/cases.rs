//! Generated recipes and a dense reference: the array numpy would hold,
//! for tests of composition and of fills.

use std::collections::HashMap;
use std::sync::Arc;

use super::block::{Block, Member, NEW_AXIS};
use super::recipe::Recipe;
use super::source::{Constant, Memory, OnChange, Source, Stored};
use crate::coords::numeric::CoordDType;
use crate::values::column::owned_buffer;
use crate::values::{DType, Num};

/// SplitMix64: seeded, so every failure names its case.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    pub fn range(&mut self, low: i64, high: i64) -> i64 {
        low + self.below((high - low) as usize) as i64
    }

    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i + 1));
        }
    }
}

pub fn dt(text: &str) -> CoordDType {
    let (dtype, big_endian) = DType::parse(text).unwrap();
    CoordDType { dtype, big_endian }
}

/// A dense C-order array of integers: numpy's answer.
#[derive(Clone, Debug, PartialEq)]
pub struct Dense {
    pub shape: Vec<i64>,
    pub values: Vec<i64>,
}

impl Dense {
    pub fn strides(&self) -> Vec<i64> {
        let mut out = vec![1; self.shape.len()];
        for a in (0..self.shape.len().saturating_sub(1)).rev() {
            out[a] = out[a + 1] * self.shape[a + 1];
        }
        out
    }

    pub fn get(&self, index: &[i64]) -> i64 {
        let at: i64 = index.iter().zip(self.strides()).map(|(i, s)| i * s).sum();
        self.values[at as usize]
    }

    pub fn build(shape: Vec<i64>, mut f: impl FnMut(&[i64]) -> i64) -> Dense {
        let count: i64 = shape.iter().product();
        let mut values = Vec::with_capacity(count as usize);
        let mut index = vec![0i64; shape.len()];
        for _ in 0..count {
            values.push(f(&index));
            for a in (0..shape.len()).rev() {
                index[a] += 1;
                if index[a] < shape[a] {
                    break;
                }
                index[a] = 0;
            }
        }
        Dense { shape, values }
    }

    pub fn slice(&self, spans: &[(i64, i64)]) -> Dense {
        let mut full: Vec<(i64, i64)> = spans.to_vec();
        full.extend(self.shape[spans.len()..].iter().map(|&n| (0, n)));
        let shape = full.iter().map(|(a, z)| z - a).collect();
        Dense::build(shape, |i| {
            let at: Vec<i64> = i.iter().zip(&full).map(|(x, (a, _))| x + a).collect();
            self.get(&at)
        })
    }

    pub fn transpose(&self, order: &[usize]) -> Dense {
        let shape = order.iter().map(|&a| self.shape[a]).collect();
        Dense::build(shape, |i| {
            let mut at = vec![0; i.len()];
            for (k, &a) in order.iter().enumerate() {
                at[a] = i[k];
            }
            self.get(&at)
        })
    }

    pub fn squeeze(&self, axis: usize) -> Dense {
        let mut shape = self.shape.clone();
        shape.remove(axis);
        Dense {
            shape,
            values: self.values.clone(),
        }
    }

    pub fn concat(&self, other: &Dense, axis: usize) -> Dense {
        let mut shape = self.shape.clone();
        shape[axis] += other.shape[axis];
        let split = self.shape[axis];
        Dense::build(shape, |i| {
            let mut at = i.to_vec();
            if at[axis] < split {
                return self.get(&at);
            }
            at[axis] -= split;
            other.get(&at)
        })
    }

    pub fn expand(&self, axis: usize) -> Dense {
        let mut shape = self.shape.clone();
        shape.insert(axis, 1);
        Dense {
            shape,
            values: self.values.clone(),
        }
    }
}

/// The arrays stored sources hold, by path, and how many reads they took.
#[derive(Default)]
pub struct MapHost {
    pub arrays: HashMap<String, Dense>,
    pub reads: usize,
}

pub fn memory(dense: &Dense, dtype: &str) -> Memory {
    let dtype = dt(dtype);
    let item = dtype.dtype.itemsize();
    let bytes: Vec<u8> = match item {
        8 => dense.values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        _ => dense
            .values
            .iter()
            .flat_map(|v| (*v as i32).to_le_bytes())
            .collect(),
    };
    let shape = dense.shape.iter().map(|&n| n as usize).collect();
    let strides = dense
        .strides()
        .iter()
        .map(|&s| (s as usize * item) as isize)
        .collect();
    Memory::new(owned_buffer(bytes), 0, shape, strides, dtype, "".into()).unwrap()
}

pub fn stored(path: &str) -> Stored {
    Stored {
        path: path.into(),
        format: "TEST".into(),
        version: "1".into(),
        key: "".into(),
        origin_id: "".into(),
        dtype: dt("<i8"),
        layout: None,
        stat: None,
        on_change: OnChange::Refuse,
    }
}

/// A generated recipe, the dense array it describes, and a host holding its
/// stored arrays.
pub struct Case {
    pub recipe: Recipe,
    pub dense: Dense,
    pub host: MapHost,
}

/// Cut points along an axis of `n`: 0, some interior points, n.
fn cuts(rng: &mut Rng, n: i64) -> Vec<i64> {
    let mut out = vec![0, n];
    for _ in 0..rng.below(3) {
        out.push(rng.range(0, n + 1));
    }
    out.sort_unstable();
    out.dedup();
    out
}

pub fn case(seed: u64) -> Case {
    let mut rng = Rng(seed);
    let ndim = 1 + rng.below(3);
    let shape: Vec<i64> = (0..ndim).map(|_| rng.range(1, 7)).collect();
    let grid: Vec<Vec<i64>> = shape.iter().map(|&n| cuts(&mut rng, n)).collect();
    let mut sources: Vec<Source> = vec![];
    let mut host = MapHost::default();
    let mut members: Vec<Member> = vec![];
    let mut cell = vec![0usize; ndim];
    loop {
        let start: Vec<i64> = (0..ndim).map(|a| grid[a][cell[a]]).collect();
        let stop: Vec<i64> = (0..ndim).map(|a| grid[a][cell[a] + 1]).collect();
        let lengths: Vec<i64> = (0..ndim).map(|a| stop[a] - start[a]).collect();
        // A source axis per output axis, in a random order; an axis of
        // length 1 may be inserted instead.
        let mut order: Vec<usize> = (0..ndim).collect();
        rng.shuffle(&mut order);
        let inserted: Vec<bool> = (0..ndim)
            .map(|a| lengths[a] == 1 && rng.below(3) == 0)
            .collect();
        let stored_axes: Vec<usize> = order.iter().copied().filter(|&a| !inserted[a]).collect();
        let mut src_axis = vec![NEW_AXIS; ndim];
        for (s, &a) in stored_axes.iter().enumerate() {
            src_axis[a] = s as i64;
        }
        let kind = rng.below(4);
        let id = sources.len() as i64;
        if kind == 0 {
            let value = 1_000_000 + id;
            sources.push(Source::Constant(Constant {
                value: Num::PyInt(value as i128),
                dtype: dt("<i8"),
            }));
            members.push(Member {
                source: id as u32,
                cast: None,
                out_start: start,
                out_stop: stop,
                src_axis,
                src_start: vec![0; ndim],
                src_extent: (0..ndim)
                    .map(|a| if inserted[a] { 0 } else { lengths[a] })
                    .collect(),
            });
        } else {
            let margin: Vec<i64> = stored_axes.iter().map(|_| rng.range(0, 3)).collect();
            let extent: Vec<i64> = stored_axes
                .iter()
                .zip(&margin)
                .map(|(&a, m)| lengths[a] + m)
                .collect();
            let offset: Vec<i64> = margin.iter().map(|&m| rng.range(0, m + 1)).collect();
            let base = id * 10_000;
            let array = Dense::build(extent.clone(), |i| {
                base + i.iter().fold(0, |acc, x| acc * 10 + x)
            });
            let mut src_start = vec![0; ndim];
            let mut src_extent = vec![0; ndim];
            for (s, &a) in stored_axes.iter().enumerate() {
                src_start[a] = offset[s];
                src_extent[a] = extent[s];
            }
            let source = match kind {
                1 => Source::Memory(memory(&array, "<i8")),
                2 => Source::Memory(memory(&array, "<i4")),
                _ => {
                    let path = format!("file{id}");
                    host.arrays.insert(path.clone(), array);
                    Source::Stored(stored(&path))
                }
            };
            sources.push(source);
            members.push(Member {
                source: id as u32,
                cast: None,
                out_start: start,
                out_stop: stop,
                src_axis,
                src_start,
                src_extent,
            });
        }
        // the next cell, last axis fastest
        let mut axis = ndim;
        loop {
            if axis == 0 {
                break;
            }
            axis -= 1;
            cell[axis] += 1;
            if cell[axis] + 1 < grid[axis].len() {
                break;
            }
            cell[axis] = 0;
        }
        if cell.iter().all(|&c| c == 0) {
            break;
        }
    }
    let mut block = Block::empty(shape, dt("<i8"), Arc::from(sources), Arc::from(vec![]));
    for member in members {
        block.push(member);
    }
    let block = block.canonical();
    let dense = evaluate(&block, &host);
    Case {
        recipe: Recipe::new(block),
        dense,
        host,
    }
}

/// One operation drawn for a recipe of this shape, applied to both.
pub fn step(rng: &mut Rng, recipe: &Recipe, dense: &Dense) -> (Recipe, Dense) {
    let shape = recipe.shape();
    let ndim = shape.len();
    match rng.below(5) {
        4 if ndim > 0 => {
            let axis = rng.below(ndim);
            let joined = super::join::concat(&[recipe, recipe], axis as i64, None).unwrap();
            (joined, dense.concat(dense, axis))
        }
        0 if ndim > 0 => {
            let count = 1 + rng.below(ndim);
            let spans: Vec<(i64, i64)> = shape[..count]
                .iter()
                .map(|&n| {
                    let a = rng.range(0, n + 1);
                    (a, rng.range(a, n + 1))
                })
                .collect();
            (recipe.slice(&spans), dense.slice(&spans))
        }
        1 => {
            let mut order: Vec<usize> = (0..ndim).collect();
            rng.shuffle(&mut order);
            let given: Vec<i64> = order.iter().map(|&a| a as i64).collect();
            (recipe.transpose(&given).unwrap(), dense.transpose(&order))
        }
        2 => match (0..ndim).find(|&a| shape[a] == 1) {
            Some(axis) => (recipe.squeeze(axis).unwrap(), dense.squeeze(axis)),
            None => (recipe.slice(&[]), dense.clone()),
        },
        _ if ndim < 4 => {
            let axis = rng.below(ndim + 1);
            (recipe.expand(axis), dense.expand(axis))
        }
        _ => (recipe.slice(&[]), dense.clone()),
    }
}

/// The array a block describes, sample by sample: what a fill must give.
pub fn evaluate(block: &Block, host: &MapHost) -> Dense {
    Dense::build(block.shape.clone(), |i| {
        let m = (0..block.len())
            .find(|&m| {
                (0..i.len()).all(|a| block.out_start(m)[a] <= i[a] && i[a] < block.out_stop(m)[a])
            })
            .expect("a valid block covers every sample");
        let (axes, start, window) = (block.src_axis(m), block.out_start(m), block.src_start(m));
        let stored = axes.iter().filter(|&&s| s >= 0).count();
        let mut at = vec![0i64; stored];
        for a in 0..i.len() {
            if axes[a] >= 0 {
                at[axes[a] as usize] = window[a] + i[a] - start[a];
            }
        }
        match block.source_of(m) {
            Source::Constant(c) => c.value.int_value().expect("integer constants") as i64,
            Source::Memory(memory) => {
                let ptr = memory.at(&at);
                // SAFETY: the index is inside the array.
                unsafe {
                    match memory.dtype.dtype.itemsize() {
                        8 => ptr.cast::<i64>().read_unaligned(),
                        _ => ptr.cast::<i32>().read_unaligned() as i64,
                    }
                }
            }
            Source::Stored(s) => host.arrays[&*s.path].get(&at),
        }
    })
}
