//! The tolerances dascore's grid and read rules are written with, each
//! under the name it mirrors, and the ticks of a second.

/// The float allowance's relative part (`dascore.core.coords._GRID_RTOL`).
pub const GRID_RTOL: f64 = 1e-6;
/// The float allowance's ulps (`dascore.core.coords._GRID_ULPS`).
pub const GRID_ULPS: f64 = 4.0;
/// Slack, in steps, so an edge a float rounding short of a label holds it
/// (`dascore.utils.chunk._GRID_SNAP_RTOL`).
pub const GRID_SNAP_RTOL: f64 = 1e-9;
/// The smallest fractional tick step (`dascore.core.coords._MIN_FRACTION_TICKS`).
pub const MIN_FRACTION_TICKS: f64 = 100.0;
/// The share of a step a float read window widens by
/// (`dascore.utils.chunk._READ_PAD`).
pub const READ_PAD: f64 = 0.1;
/// dascore's default `max_shift` (`dascore.config`), the share of a step a
/// read or a merge moves labels by onto a grid, and its text, as warnings
/// name it.
pub const MAX_SHIFT: (f64, &str) = (0.2, "0.2");
/// Nanoseconds in a second.
pub const NS_PER_S: i128 = 1_000_000_000;
