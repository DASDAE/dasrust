//! Arrays in memory as the sources and recipes the engine reads in place.

use std::any::Any;
use std::sync::Arc;

use daso3_core::lazy::block::{Block, Member};
use daso3_core::lazy::recipe::Recipe;
use daso3_core::lazy::source::{Memory, Region, Source};
use pyo3::prelude::*;

use super::sample_dtype;
use crate::errors::to_py;

/// A numpy array a memory source reads in place, kept alive with it: the
/// bytes from its lowest element to the end of its highest.
pub(super) struct Holder {
    pub(super) array: Py<PyAny>,
    start: *const u8,
    size: usize,
}

// SAFETY: `start` only names memory the array keeps alive; any thread may
// read it, as `Region` reads it.
unsafe impl Send for Holder {}
unsafe impl Sync for Holder {}

// SAFETY: the array keeps its memory alive at its address, and numpy never
// moves an array's data while a reference is held; the span lies inside it
// (`memory_source`). That nothing writes it during a fill is the caller's,
// as for numpy's own kernels that run without the interpreter: daso3 does
// not copy the array to exclude a writer on another thread.
unsafe impl Region for Holder {
    fn start(&self) -> *const u8 {
        self.start
    }

    fn size(&self) -> usize {
        self.size
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// An array's first element, shape and byte strides, as numpy states them.
pub(super) fn layout_of(array: &Bound<'_, PyAny>) -> PyResult<(usize, Vec<usize>, Vec<isize>)> {
    let interface = array.getattr("__array_interface__")?;
    let ptr: usize = interface.get_item("data")?.get_item(0)?.extract()?;
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    let strides: Vec<isize> = array.getattr("strides")?.extract()?;
    Ok((ptr, shape, strides))
}

/// A memory source reading an array where it lies.
fn memory_source(array: &Bound<'_, PyAny>) -> PyResult<Memory> {
    let dtype = sample_dtype(&array.getattr("dtype")?)?;
    let (ptr, shape, strides) = layout_of(array)?;
    let item = dtype.dtype.itemsize() as isize;
    let (mut low, mut high) = (0isize, item);
    if shape.contains(&0) {
        high = 0;
    } else {
        for (&n, &s) in shape.iter().zip(&strides) {
            let reach = (n as isize - 1) * s;
            low += reach.min(0);
            high += reach.max(0);
        }
    }
    let holder = Holder {
        array: array.clone().unbind(),
        start: (ptr as isize + low) as *const u8,
        size: (high - low) as usize,
    };
    Memory::new(
        Arc::new(holder),
        (-low) as usize,
        shape,
        strides,
        dtype,
        "".into(),
    )
    .map_err(|e| to_py(array.py(), e, None))
}

/// The recipe of an array in memory: one member reading all of it.
pub(super) fn memory_recipe(array: &Bound<'_, PyAny>) -> PyResult<Recipe> {
    let memory = memory_source(array)?;
    let shape: Vec<i64> = memory.shape().iter().map(|&n| n as i64).collect();
    let ndim = shape.len();
    let dtype = memory.dtype().clone();
    let mut block = Block::empty(
        shape.clone(),
        dtype,
        Arc::from(vec![Source::Memory(memory)]),
        Arc::from(vec![]),
    );
    if shape.iter().all(|&n| n > 0) {
        block.push(Member {
            source: 0,
            cast: None,
            out_start: vec![0; ndim],
            out_stop: shape.clone(),
            src_axis: (0..ndim as i64).collect(),
            src_start: vec![0; ndim],
            src_extent: shape,
        });
    }
    Ok(Recipe::new(block))
}
