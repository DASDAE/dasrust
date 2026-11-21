//! Python bindings for the daso3 engine, built as `daso3._engine`: the
//! public coordinates and manager, the conversion of Python values, and the
//! dascore view. The logic is the core's; these translate types.

#[macro_use]
mod py;

mod buffer;
mod convert;
mod coord;
mod edge;
mod errors;
mod managed;
mod manager;
mod pool;
mod request;
mod string;
mod twin;
mod view;

use pyo3::prelude::*;

#[pymodule(gil_used = false)]
fn _engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", daso3_core::version::VERSION)?;
    view::check_fields(m.py(), None)?;
    m.add_class::<buffer::Bytes>()?;
    m.add_class::<coord::Coord>()?;
    m.add_class::<string::StringCoord>()?;
    m.add_class::<manager::Manager>()?;
    m.add_function(wrap_pyfunction!(coord::get_coord, m)?)?;
    m.add_function(wrap_pyfunction!(coord::concat_coords, m)?)?;
    m.add_function(wrap_pyfunction!(coord::summary_coord, m)?)?;
    m.add_function(wrap_pyfunction!(manager::get_coord_manager, m)?)?;
    m.add_function(wrap_pyfunction!(manager::manager_from_parts, m)?)?;
    m.add_function(wrap_pyfunction!(string::string_coord, m)?)?;
    m.add_function(wrap_pyfunction!(view::coord_from_runs, m)?)?;
    m.add_function(wrap_pyfunction!(view::run_fields, m)?)?;
    m.add_function(wrap_pyfunction!(view::check_fields, m)?)?;
    m.add_function(wrap_pyfunction!(buffer::owned_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(pool::set_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(pool::get_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(pool::set_worker, m)?)?;
    Ok(())
}
