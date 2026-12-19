//! Python bindings for the dasrust engine, built as `dasrust._engine`: the
//! public coordinates and manager, lazy arrays and what a patch adds for
//! them, the conversion of Python values, and the dascore view. The logic is
//! the core's; these translate types.

#[macro_use]
mod py;

mod array;
mod buffer;
mod convert;
pub mod coord;
mod errors;
mod examples;
mod helpers;
mod io;
mod lazy;
mod manager;
mod patch;
mod pool;
mod public;
mod request;
mod rust_api;
mod spool;
mod string;
mod twin;
mod typed;
mod units;
pub(crate) mod viewed;

// Python values as the engine reads them, and the dascore view.
mod edge;
mod managed;
mod view;

use pyo3::prelude::*;

#[pymodule(gil_used = false)]
fn _engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    helpers::register(m)?;
    typed::register(m)?;
    m.add("__version__", dasrust_core::version::VERSION)?;
    m.add_class::<buffer::Bytes>()?;
    m.add_class::<array::Array>()?;
    m.add_class::<array::Namespace>()?;
    m.add_class::<array::Forward>()?;
    m.add_function(wrap_pyfunction!(array::as_array, m)?)?;
    m.add_function(wrap_pyfunction!(array::register_kernels, m)?)?;
    m.add_function(wrap_pyfunction!(array::kernel_counts, m)?)?;
    m.add_class::<coord::Coord>()?;
    m.add_class::<string::StringCoord>()?;
    m.add_class::<manager::Manager>()?;
    m.add_class::<lazy::LazyArray>()?;
    m.add_class::<lazy::LazyPieces>()?;
    m.add_class::<patch::Lazily>()?;
    m.add_class::<viewed::Viewed>()?;
    m.add_function(wrap_pyfunction!(viewed::viewed_methods, m)?)?;
    m.add_function(wrap_pyfunction!(viewed::viewed_namespace, m)?)?;
    m.add_function(wrap_pyfunction!(viewed::as_numpy, m)?)?;
    m.add_function(wrap_pyfunction!(viewed::write, m)?)?;
    m.add_class::<examples::Example>()?;
    m.add_class::<spool::State>()?;
    m.add_class::<spool::Method>()?;
    m.add_class::<spool::Patches>()?;
    m.add_class::<spool::Split>()?;
    m.add_class::<spool::DirectoryIndexer>()?;
    m.add_function(wrap_pyfunction!(coord::coord_new, m)?)?;
    m.add_function(wrap_pyfunction!(coord::concat_coords, m)?)?;
    m.add_function(wrap_pyfunction!(coord::get_coord, m)?)?;
    m.add_function(wrap_pyfunction!(coord::summary_coord, m)?)?;
    m.add_function(wrap_pyfunction!(manager::manager_new, m)?)?;
    m.add_function(wrap_pyfunction!(manager::get_coord_manager, m)?)?;
    m.add_function(wrap_pyfunction!(lazy::lazy_filled, m)?)?;
    m.add_function(wrap_pyfunction!(lazy::lazy_concat, m)?)?;
    m.add_function(wrap_pyfunction!(lazy::lazy_reads, m)?)?;
    m.add_function(wrap_pyfunction!(lazy::lazy_held, m)?)?;
    m.add_function(wrap_pyfunction!(patch::patch_data, m)?)?;
    m.add(
        "patch_load",
        spool::method(m.py(), wrap_pyfunction!(patch::patch_load, m)?.into_any())?,
    )?;
    m.add(
        "patch_drop_data",
        spool::method(
            m.py(),
            wrap_pyfunction!(patch::patch_drop_data, m)?.into_any(),
        )?,
    )?;
    m.add(
        "patch_reattach",
        spool::method(
            m.py(),
            wrap_pyfunction!(patch::patch_reattach, m)?.into_any(),
        )?,
    )?;
    m.add_function(wrap_pyfunction!(spool::backend::patch_backend, m)?)?;
    m.add(
        "patch_set_backend",
        spool::method(
            m.py(),
            wrap_pyfunction!(spool::backend::patch_set_backend, m)?.into_any(),
        )?,
    )?;
    m.add_function(wrap_pyfunction!(patch::from_dascore, m)?)?;
    m.add_function(wrap_pyfunction!(examples::get_example_patch, m)?)?;
    m.add_function(wrap_pyfunction!(examples::get_example_spool, m)?)?;
    m.add_function(wrap_pyfunction!(spool::spool_methods, m)?)?;
    m.add_function(wrap_pyfunction!(spool::chunk::assembly_coords, m)?)?;
    m.add_function(wrap_pyfunction!(spool::chunk::assembly_join, m)?)?;
    m.add_function(wrap_pyfunction!(spool::chunk::assembly_patch, m)?)?;
    m.add_function(wrap_pyfunction!(spool::spool, m)?)?;
    m.add_function(wrap_pyfunction!(spool::spool_restore, m)?)?;
    m.add_function(wrap_pyfunction!(spool::selector_flags, m)?)?;
    m.add_function(wrap_pyfunction!(spool::xarray::refuse_pending, m)?)?;
    m.add_function(wrap_pyfunction!(spool::xarray::sized_output, m)?)?;
    m.add_function(wrap_pyfunction!(examples::example, m)?)?;
    m.add_function(wrap_pyfunction!(buffer::owned_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(pool::set_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(pool::get_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(pool::set_integer_wrapping, m)?)?;
    m.add_class::<pool::IntegerWrapping>()?;
    m.add_function(wrap_pyfunction!(string::string_coord, m)?)?;
    m.add_class::<io::switch::NativeReaders>()?;
    m.add_function(wrap_pyfunction!(io::format::get_format, m)?)?;
    m.add_function(wrap_pyfunction!(io::read::read, m)?)?;
    m.add_function(wrap_pyfunction!(io::native_counts, m)?)?;
    m.add_function(wrap_pyfunction!(io::kernel_parses, m)?)?;
    m.add_function(wrap_pyfunction!(units::units_core, m)?)?;
    m.add_function(wrap_pyfunction!(io::scan::scan, m)?)?;
    m.add_function(wrap_pyfunction!(io::scan::scan_to_df, m)?)?;
    m.add_function(wrap_pyfunction!(io::format::native_format, m)?)?;
    m.add_function(wrap_pyfunction!(io::format::detector_names, m)?)?;
    m.add_function(wrap_pyfunction!(io::kernel_constants, m)?)?;
    m.add_function(wrap_pyfunction!(io::h5::h5_dump, m)?)?;
    m.add_function(wrap_pyfunction!(io::h5::h5_window, m)?)?;
    m.add_function(wrap_pyfunction!(view::run_fields, m)?)?;
    m.add_function(wrap_pyfunction!(view::check_fields, m)?)?;
    view::check_fields(m.py(), None)?;
    rust_api::register(m)?;
    register(m.py())?;
    pool::note_worker(m.py())?;
    spool::memory::note_negative_zero(m.py())?;
    io::eligible::check_pin(m.py())?;
    units::check(m.py())?;
    Ok(())
}

/// Register dasrust's classes with the interfaces dascore checks the objects
/// it did not build against.
fn register(py: Python<'_>) -> PyResult<()> {
    for (interface, class) in [
        (
            python!(py, "dascore.extensions", "BaseNumericCoord")?,
            py.get_type::<coord::Coord>(),
        ),
        (
            python!(py, "dascore.extensions", "BaseStringCoord")?,
            py.get_type::<string::StringCoord>(),
        ),
        (
            python!(py, "dascore.extensions", "BaseCoordManager")?,
            py.get_type::<manager::Manager>(),
        ),
        (
            python!(py, "dascore.extensions", "BaseLazyArray")?,
            py.get_type::<lazy::LazyArray>(),
        ),
    ] {
        interface.call_method1("register", (class,))?;
    }
    Ok(())
}
