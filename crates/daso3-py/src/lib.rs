//! Python bindings for the daso3 engine, built as `daso3._engine`.

mod buffer;
mod convert;
pub mod coord;
mod errors;
mod pool;
mod string;

use pyo3::prelude::*;

#[pymodule(gil_used = false)]
fn _engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", daso3_core::version::VERSION)?;
    m.add_class::<buffer::Bytes>()?;
    m.add_class::<coord::Coord>()?;
    m.add_class::<string::StringCoord>()?;
    m.add_function(wrap_pyfunction!(coord::coord_from_range, m)?)?;
    m.add_function(wrap_pyfunction!(coord::coord_from_shape, m)?)?;
    m.add_function(wrap_pyfunction!(coord::coord_from_data, m)?)?;
    m.add_function(wrap_pyfunction!(coord::coord_from_runs, m)?)?;
    m.add_function(wrap_pyfunction!(coord::coord_from_labels, m)?)?;
    m.add_function(wrap_pyfunction!(coord::coord_blank, m)?)?;
    m.add_function(wrap_pyfunction!(coord::coord_new, m)?)?;
    m.add_function(wrap_pyfunction!(coord::concat_coords, m)?)?;
    m.add_function(wrap_pyfunction!(coord::grid_coord, m)?)?;
    m.add_function(wrap_pyfunction!(buffer::owned_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(pool::set_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(pool::get_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(pool::set_worker, m)?)?;
    Ok(())
}
