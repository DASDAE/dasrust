//! Arrays in memory as the sources and recipes the engine reads in place.

use std::any::Any;
use std::sync::Arc;

use daso3_core::lazy::block::{Block, Member};
use daso3_core::lazy::recipe::Recipe;
use daso3_core::lazy::source::{Memory, Source};
use daso3_core::values::store::{Buffer, Held};
use pyo3::prelude::*;

use super::{sample_dtype, to_py};

/// A numpy array a memory source reads in place, kept alive with it: the
/// bytes from its lowest element to the end of its highest.
pub(super) struct Holder {
    pub(super) array: Py<PyAny>,
    start: usize,
    len: usize,
}

// SAFETY: the array keeps its memory alive at its address, and numpy never
// moves an array's data while a reference is held. A write through another
// array sharing the memory during a fill gives unspecified values, which is
// numpy's own contract for kernels that release the interpreter.
unsafe impl Held for Holder {
    fn bytes(&self) -> &[u8] {
        // SAFETY: the span lies inside the array's memory (see `held`).
        unsafe { std::slice::from_raw_parts(self.start as *const u8, self.len) }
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
    let start = (ptr as isize + low) as usize;
    let holder = Holder {
        array: array.clone().unbind(),
        start,
        len: (high - low) as usize,
    };
    let buffer: Buffer = Arc::new(holder);
    Memory::new(buffer, (-low) as usize, shape, strides, dtype, "".into())
        .map_err(|e| to_py(array.py(), e))
}

/// The recipe of an array in memory: one member reading all of it.
pub(super) fn memory_recipe(array: &Bound<'_, PyAny>) -> PyResult<Recipe> {
    let memory = memory_source(array)?;
    let shape: Vec<i64> = memory.shape.iter().map(|&n| n as i64).collect();
    let ndim = shape.len();
    let dtype = memory.dtype.clone();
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
