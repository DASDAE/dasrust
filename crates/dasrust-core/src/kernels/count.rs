//! What the backend's kernels have done since the process started, counted
//! so tests and benches can see where work ran without spying on it.

use std::sync::atomic::{AtomicUsize, Ordering};

/// One count.
pub struct Count(AtomicUsize);

impl Count {
    pub fn add(&self, n: usize) {
        self.0.fetch_add(n, Ordering::Relaxed);
    }

    pub fn get(&self) -> usize {
        self.0.load(Ordering::Relaxed)
    }
}

/// Steps the engine computed.
pub static COMPUTED: Count = Count(AtomicUsize::new(0));
/// Operations run by dascore's numpy kernel, through a bridge.
pub static BRIDGED: Count = Count(AtomicUsize::new(0));

/// Chains run: each a fill and its steps, in one engine call.
pub static RUNS: Count = Count(AtomicUsize::new(0));
/// Recipes filled for a chain.
pub static FILLS: Count = Count(AtomicUsize::new(0));
/// Slabs of a recipe filled and computed in jobs, a chain's run filling
/// none or several.
pub static JOBS: Count = Count(AtomicUsize::new(0));
/// Chained arrays whose values were made, handed to Python.
pub static MATERIALIZED: Count = Count(AtomicUsize::new(0));
/// Calls back into Python inside a chain's run: a step the engine
/// declined, run by dascore's numpy kernel.
pub static REENTRIES: Count = Count(AtomicUsize::new(0));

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
