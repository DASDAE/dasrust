//! Arrays in memory as the sources and recipes the engine reads in place.

use std::any::Any;
use std::sync::Arc;

use dasrust_core::lazy::block::Block;
use dasrust_core::lazy::recipe::Recipe;
use dasrust_core::lazy::source::{Memory, Region, Source};
use pyo3::prelude::*;

use super::sample_dtype;
use crate::buffer::layout;
use crate::errors::Raised;
use dasrust_core::kernels::dense::reach;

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
// as for numpy's own kernels that run without the interpreter: dasrust does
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

/// A memory source reading an array where it lies.
fn memory_source(array: &Bound<'_, PyAny>) -> PyResult<Memory> {
    let dtype = sample_dtype(&array.getattr("dtype")?)?;
    let (ptr, shape, strides, _) = layout(array)?;
    let (low, high) =
        reach(dtype.dtype.itemsize(), &shape, &strides).expect("numpy's elements span an isize");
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
    .raised(array.py())
}

/// The recipe of an array in memory: one member reading all of it.
pub(super) fn memory_recipe(array: &Bound<'_, PyAny>) -> PyResult<Recipe> {
    let memory = memory_source(array)?;
    let shape: Vec<i64> = memory.shape().iter().map(|&n| n as i64).collect();
    if shape.contains(&0) {
        // no box fits an empty array
        let dtype = memory.dtype().clone();
        let sources = Arc::from(vec![Source::Memory(memory)]);
        return Ok(Recipe::new(Block::empty(
            shape,
            dtype,
            sources,
            Arc::from(vec![]),
        )));
    }
    let starts = vec![0; shape.len()];
    Ok(Recipe::of_source(
        Source::Memory(memory),
        shape.clone(),
        starts,
        shape,
    ))
}
