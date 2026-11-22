//! The engine's one thread pool, which every parallel kernel runs on.
//!
//! Its size is `DASO3_NUM_THREADS` where that is set, else the size set
//! through `set_threads` before first use, else one thread inside a worker
//! process and every core elsewhere. Kernels split work only past
//! `PARALLEL` items, and run on the calling thread where there are no
//! threads (wasm). The size and the pool belong to the process that made
//! them: a forked child, which has none of its parent's threads, is a
//! worker and starts its own.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

/// A lock taken, recovered where a thread panicked holding it: what it
/// guards is whole between the steps that write it.
pub fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The fewest items a kernel splits across threads.
pub const PARALLEL: usize = 1 << 16;

static CHOSEN: AtomicUsize = AtomicUsize::new(0);
static WORKER: AtomicBool = AtomicBool::new(false);
/// The process the size was fixed in, and the size.
static SIZE: Mutex<Option<(u32, usize)>> = Mutex::new(None);

/// Ask for `threads` threads, or the default for `None`; true where the
/// pool has not started or already has that many.
pub fn set_threads(threads: Option<usize>) -> bool {
    CHOSEN.store(threads.unwrap_or(0), Ordering::Relaxed);
    started().is_none_or(|n| n == size_for(threads))
}

/// Say that this process is a worker, which starts one thread by default.
pub fn set_worker(worker: bool) {
    WORKER.store(worker, Ordering::Relaxed);
}

/// The size fixed in this process, if any; a size inherited through a fork
/// is forgotten, and the child marked a worker.
fn started() -> Option<usize> {
    let mut size = locked(&SIZE);
    match *size {
        Some((pid, n)) if pid == std::process::id() => Some(n),
        Some(_) => {
            WORKER.store(true, Ordering::Relaxed);
            *size = None;
            None
        }
        None => None,
    }
}

/// How many threads the pool runs, starting it if it has not started.
pub fn threads() -> usize {
    if let Some(n) = started() {
        return n;
    }
    let chosen = CHOSEN.load(Ordering::Relaxed);
    let n = size_for((chosen > 0).then_some(chosen));
    let mut size = locked(&SIZE);
    size.get_or_insert((std::process::id(), n)).1
}

fn size_for(chosen: Option<usize>) -> usize {
    let from_env = std::env::var("DASO3_NUM_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|n| *n > 0);
    let default = || {
        if WORKER.load(Ordering::Relaxed) {
            1
        } else {
            std::thread::available_parallelism().map_or(1, usize::from)
        }
    };
    from_env.or(chosen).unwrap_or_else(default)
}

#[cfg(not(target_family = "wasm"))]
mod threaded {
    use std::sync::{Arc, Mutex};

    use super::locked;

    use rayon::prelude::*;

    /// The process the pool was started in, and the pool.
    static POOL: Mutex<Option<(u32, Arc<rayon::ThreadPool>)>> = Mutex::new(None);

    /// This process's pool. One inherited through a fork has no threads
    /// behind it; it is left alone, since dropping it would wait on them.
    fn pool() -> Arc<rayon::ThreadPool> {
        let pid = std::process::id();
        let mut held = locked(&POOL);
        if let Some((owner, pool)) = held.as_ref() {
            if *owner == pid {
                return pool.clone();
            }
        }
        if let Some((_, inherited)) = held.take() {
            std::mem::forget(inherited);
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(super::threads())
            .thread_name(|i| format!("daso3-{i}"))
            .build()
            .expect("the engine pool starts");
        let pool = Arc::new(pool);
        *held = Some((pid, pool.clone()));
        pool
    }

    pub fn map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
        let min = super::PARALLEL;
        pool().install(|| (0..n).into_par_iter().with_min_len(min).map(f).collect())
    }

    pub fn each<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
        pool().install(|| (0..n).into_par_iter().map(f).collect())
    }

    pub fn all(n: usize, f: impl Fn(usize) -> bool + Sync + Send) -> bool {
        let min = super::PARALLEL;
        pool().install(|| (0..n).into_par_iter().with_min_len(min).all(f))
    }

    pub fn alongside<R>(
        n: usize,
        work: impl Fn(usize) + Sync + Send,
        meanwhile: impl FnOnce() -> R,
    ) -> R {
        pool().in_place_scope(|scope| {
            scope.spawn(|_| (0..n).into_par_iter().for_each(&work));
            meanwhile()
        })
    }
}

/// `f` of `0..n`, in order, split across the pool past `PARALLEL` items.
pub fn map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    #[cfg(not(target_family = "wasm"))]
    if n >= PARALLEL && threads() > 1 {
        return threaded::map(n, f);
    }
    (0..n).map(f).collect()
}

/// `f` of `0..n`, in order, one item a task: for few items that each wait
/// on the system, such as listing directories.
pub fn each<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    #[cfg(not(target_family = "wasm"))]
    if n > 1 && threads() > 1 {
        return threaded::each(n, f);
    }
    (0..n).map(f).collect()
}

/// Whether `f` holds for all of `0..n`, split across the pool past
/// `PARALLEL` items.
pub fn all(n: usize, f: impl Fn(usize) -> bool + Sync + Send) -> bool {
    #[cfg(not(target_family = "wasm"))]
    if n >= PARALLEL && threads() > 1 {
        return threaded::all(n, f);
    }
    (0..n).all(f)
}

/// `work` of each of `0..n` on the pool, one item a task, while the calling
/// thread runs `meanwhile`; returns once both are done.
pub fn alongside<R>(
    n: usize,
    work: impl Fn(usize) + Sync + Send,
    meanwhile: impl FnOnce() -> R,
) -> R {
    #[cfg(not(target_family = "wasm"))]
    return threaded::alongside(n, work, meanwhile);
    #[cfg(target_family = "wasm")]
    {
        (0..n).for_each(work);
        meanwhile()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernels_match_their_sequential_forms() {
        let n = 3 * PARALLEL + 7;
        let squares = map(n, |i| i * i);
        assert!(squares.iter().enumerate().all(|(i, x)| *x == i * i));
        assert!(all(n, |i| i < n));
        assert!(!all(n, |i| i != n - 1));
    }

    #[test]
    fn alongside_runs_both() {
        let done = AtomicUsize::new(0);
        let calling = std::thread::current().id();
        let out = alongside(
            8,
            |_| {
                done.fetch_add(1, Ordering::Relaxed);
            },
            || std::thread::current().id() == calling,
        );
        assert!(out);
        assert_eq!(done.into_inner(), 8);
    }

    #[test]
    fn the_size_is_fixed_once_started() {
        let started = threads();
        assert!(started >= 1);
        assert!(set_threads(Some(started)));
        assert!(!set_threads(Some(started + 1)) || std::env::var("DASO3_NUM_THREADS").is_ok());
        set_threads(None);
    }
}
