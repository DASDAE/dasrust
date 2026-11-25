//! What the backend's kernels have done since the process started, counted
//! so tests and benches can see where work ran without spying on it.

use std::sync::atomic::{AtomicUsize, Ordering};

/// One count.
pub struct Count(AtomicUsize);

impl Count {
    const fn new() -> Count {
        Count(AtomicUsize::new(0))
    }

    pub fn add(&self, n: usize) {
        self.0.fetch_add(n, Ordering::Relaxed);
    }

    pub fn get(&self) -> usize {
        self.0.load(Ordering::Relaxed)
    }
}

/// Steps the engine computed.
pub static COMPUTED: Count = Count::new();
/// Operations run by dascore's numpy kernel, through a bridge.
pub static BRIDGED: Count = Count::new();

/// Chains run: each a fill and its steps, in one engine call.
pub static RUNS: Count = Count::new();
/// Recipes filled for a chain.
pub static FILLS: Count = Count::new();
/// Slabs of a recipe filled and computed in jobs, a chain's run filling
/// none or several.
pub static JOBS: Count = Count::new();
/// Chained arrays whose values were made, handed to Python.
pub static MATERIALIZED: Count = Count::new();
/// Calls back into Python inside a chain's run: a step the engine
/// declined, run by dascore's numpy kernel.
pub static REENTRIES: Count = Count::new();

/// Every count, by name.
pub fn counts() -> Vec<(&'static str, usize)> {
    vec![
        ("computed", COMPUTED.get()),
        ("bridged", BRIDGED.get()),
        ("runs", RUNS.get()),
        ("fills", FILLS.get()),
        ("jobs", JOBS.get()),
        ("materialized", MATERIALIZED.get()),
        ("reentries", REENTRIES.get()),
    ]
}
