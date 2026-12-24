//! The engine's one thread pool, which every parallel kernel runs on.
//!
//! Its size is `DASRUST_NUM_THREADS` where that is set, else the size set
//! through `set_threads` before first use, else one thread inside a worker
//! process and every core elsewhere. Kernels split work only past
//! `PARALLEL` items. The size and the pool belong to the process that made
//! them: a forked child, which has none of its parent's threads, is a
//! worker and starts its own.
//!
//! Where there are no threads (wasm, or a build without the `parallel`
//! feature) the pool is the calling thread: one thread, whatever size was
//! asked, and no work is split.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

/// A lock taken, recovered where a thread panicked holding it: what it
/// guards is whole between the steps that write it.
pub fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The fewest items a kernel splits across threads.
#[cfg(any(threaded, test))]
const PARALLEL: usize = 1 << 16;

thread_local! {
    /// Whether this thread runs a job among enough others to keep the
    /// pool busy, whose kernels then stay on it.
    static ALONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `f` run with the kernels it calls kept to this thread: one job of many
/// on the pool, which would otherwise start other jobs while it waits on
/// its own parts, and hold their memory too.
pub fn alone<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            ALONE.set(self.0);
        }
    }
    let _restore = Restore(ALONE.replace(true));
    f()
}

/// Whether this thread is of a pool: one that waits for another thread
/// takes no jobs, also not those the other waits for.
pub fn worker() -> bool {
    #[cfg(threaded)]
    return rayon::current_thread_index().is_some();
    #[cfg(not(threaded))]
    false
}

/// Whether this thread is of a pool other than the engine's: one whose jobs
/// it goes on to take while it waits for the engine's threads.
pub fn guest() -> bool {
    #[cfg(threaded)]
    return worker() && (started().is_none() || !threaded::member());
    #[cfg(not(threaded))]
    worker()
}

/// Whether a kernel splits `n` items across the pool: past `PARALLEL`,
/// outside a job kept to its thread, and where the pool has threads to
/// split them across, started (rayon's own pool would take them otherwise).
#[cfg(threaded)]
pub fn splits(n: usize) -> bool {
    n >= PARALLEL && !ALONE.get() && threaded::parallel().is_some()
}

/// Never, where there are no threads.
#[cfg(not(threaded))]
pub fn splits(_n: usize) -> bool {
    false
}

static CHOSEN: AtomicUsize = AtomicUsize::new(0);
/// The process told whether it is a worker and what it was told, a pid's
/// high bits over the answer's low one: a child forked since is a worker.
static WORKER: AtomicU64 = AtomicU64::new(0);
/// The process the size was fixed in and the size, a pid's high bits over
/// a size's low ones, zero before it is fixed: atomic, not locked, so a
/// child forked while another thread reads it cannot wait on a lock no
/// thread of its own holds.
static SIZE: AtomicU64 = AtomicU64::new(0);

fn sized(pid: u32, n: usize) -> u64 {
    (u64::from(pid) << 32) | n.min(u32::MAX as usize) as u64
}

/// Ask for `threads` threads, or the default for `None`; true where the
/// pool has not started or already has that many.
pub fn set_threads(threads: Option<usize>) -> bool {
    CHOSEN.store(threads.unwrap_or(0), Ordering::Relaxed);
    started().is_none_or(|n| n == size_for(threads))
}

/// Say that this process is a worker, which starts one thread by default.
pub fn set_worker(worker: bool) {
    WORKER.store(sized(std::process::id(), worker.into()), Ordering::Relaxed);
}

/// Whether this process is a worker: told so, or forked from the process
/// that was told.
fn is_worker() -> bool {
    let told = WORKER.load(Ordering::Relaxed);
    let pid = (told >> 32) as u32;
    told & 1 == 1 || (pid != 0 && pid != std::process::id())
}

/// The size fixed in this process, if any; a size inherited through a fork
/// is forgotten, and the child marked a worker.
fn started() -> Option<usize> {
    let size = SIZE.load(Ordering::Acquire);
    match (size >> 32) as u32 {
        0 => None,
        pid if pid == std::process::id() => Some((size & u64::from(u32::MAX)) as usize),
        _ => {
            set_worker(true);
            let _ = SIZE.compare_exchange(size, 0, Ordering::AcqRel, Ordering::Acquire);
            None
        }
    }
}

/// How many threads the pool runs, starting it if it has not started.
#[cfg(threaded)]
pub fn threads() -> usize {
    if let Some(n) = started() {
        return n;
    }
    let mine = sized(std::process::id(), wanted());
    let fixed = match SIZE.compare_exchange(0, mine, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => mine,
        Err(first) => first,
    };
    (fixed & u64::from(u32::MAX)) as usize
}

/// How many threads the pool runs, or would start with now, fixing neither.
#[cfg(threaded)]
pub fn planned() -> usize {
    started().unwrap_or_else(wanted)
}

/// How many threads a kernel would split `n` items across, starting none.
#[cfg(threaded)]
pub fn planned_for(n: usize) -> usize {
    if n < PARALLEL { 1 } else { planned() }
}

/// One, where there are no threads.
#[cfg(not(threaded))]
pub fn planned_for(_n: usize) -> usize {
    1
}

/// One, where there are no threads.
#[cfg(not(threaded))]
pub fn threads() -> usize {
    1
}

/// One, where there are no threads.
#[cfg(not(threaded))]
pub fn planned() -> usize {
    1
}

#[cfg(threaded)]
fn wanted() -> usize {
    let chosen = CHOSEN.load(Ordering::Relaxed);
    size_for((chosen > 0).then_some(chosen))
}

fn size_for(chosen: Option<usize>) -> usize {
    let from_env = std::env::var("DASRUST_NUM_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|n| *n > 0);
    let default = || {
        if is_worker() {
            1
        } else {
            std::thread::available_parallelism().map_or(1, usize::from)
        }
    };
    from_env.or(chosen).unwrap_or_else(default)
}

#[cfg(threaded)]
mod threaded {
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Arc, Mutex, TryLockError};

    use super::locked;

    use rayon::prelude::*;

    /// The process the pool was started in, and the pool.
    pub(super) static POOL: Mutex<Option<(u32, Arc<rayon::ThreadPool>)>> = Mutex::new(None);
    /// The process whose pool `POOL` holds, read without the lock.
    static OWNER: AtomicU32 = AtomicU32::new(0);

    /// This process's pool, None where its threads could not start (the
    /// system's limits), which leaves the work to the calling thread and
    /// the next call to try again. One inherited through a fork has no
    /// threads behind it; it is left alone, since dropping it would wait on
    /// them.
    pub fn pool() -> Option<Arc<rayon::ThreadPool>> {
        let pid = std::process::id();
        // another process's lock, inherited through a fork, may be held by
        // a thread the child does not have: only tried, the work then left
        // to the calling thread
        let mut held = match POOL.try_lock() {
            Ok(held) => held,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) if OWNER.load(Ordering::Acquire) == pid => locked(&POOL),
            Err(TryLockError::WouldBlock) => return None,
        };
        if let Some((owner, pool)) = held.as_ref()
            && *owner == pid
        {
            return Some(pool.clone());
        }
        if let Some((_, inherited)) = held.take() {
            std::mem::forget(inherited);
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(super::threads())
            .spawn_handler(spawn)
            .build()
            .ok()?;
        let pool = Arc::new(pool);
        // wait until each thread has done a job: as they start they take
        // locks of the standard library's and of rayon's, which a child
        // forked meanwhile would wait on for ever; one that finds this lock
        // taken works without a pool
        pool.broadcast(|_| ());
        *held = Some((pid, pool.clone()));
        OWNER.store(pid, Ordering::Release);
        Some(pool)
    }

    #[cfg(test)]
    thread_local! {
        /// Whether this thread's pool starts refuse their threads.
        pub static REFUSE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Start one of the pool's threads.
    fn spawn(thread: rayon::ThreadBuilder) -> std::io::Result<()> {
        #[cfg(test)]
        if REFUSE.get() {
            return Err(std::io::Error::other("the system refused a thread"));
        }
        let name = format!("dasrust-{}", thread.index());
        std::thread::Builder::new()
            .name(name)
            .spawn(|| thread.run())?;
        Ok(())
    }

    /// Whether this thread is one of the pool's.
    pub fn member() -> bool {
        parallel().is_some_and(|pool| pool.current_thread_index().is_some())
    }

    /// The pool to split work across, None for one thread.
    pub fn parallel() -> Option<Arc<rayon::ThreadPool>> {
        if super::threads() > 1 { pool() } else { None }
    }

    pub fn map<T: Send>(
        pool: &rayon::ThreadPool,
        n: usize,
        f: impl Fn(usize) -> T + Sync + Send,
    ) -> Vec<T> {
        let min = super::PARALLEL;
        pool.install(|| (0..n).into_par_iter().with_min_len(min).map(f).collect())
    }

    pub fn each<T: Send>(
        pool: &rayon::ThreadPool,
        n: usize,
        f: impl Fn(usize) -> T + Sync + Send,
    ) -> Vec<T> {
        pool.install(|| (0..n).into_par_iter().map(f).collect())
    }

    pub fn all(
        pool: &rayon::ThreadPool,
        n: usize,
        f: impl Fn(usize) -> bool + Sync + Send,
    ) -> bool {
        let min = super::PARALLEL;
        pool.install(|| (0..n).into_par_iter().with_min_len(min).all(f))
    }

    pub fn alongside<R>(
        pool: &rayon::ThreadPool,
        n: usize,
        work: impl Fn(usize) + Sync + Send,
        meanwhile: impl FnOnce() -> R,
    ) -> R {
        pool.in_place_scope(|scope| {
            scope.spawn(|_| (0..n).into_par_iter().for_each(&work));
            meanwhile()
        })
    }
}

/// `f` run with the pool as rayon's current one, so the parallel iterators
/// inside it (ndarray's among them) split across the engine's threads; on
/// the calling thread where there is one thread.
pub fn install<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    #[cfg(threaded)]
    if let Some(pool) = threaded::parallel() {
        return pool.install(f);
    }
    f()
}

/// `f` of `0..n`, in order, split across the pool past `PARALLEL` items.
pub fn map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    #[cfg(threaded)]
    if splits(n)
        && let Some(pool) = threaded::parallel()
    {
        return threaded::map(&pool, n, f);
    }
    (0..n).map(f).collect()
}

/// `f` of `0..n`, in order, one item a task: for few items that each wait
/// on the system, such as listing directories.
pub fn each<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    #[cfg(threaded)]
    if n > 1
        && !ALONE.get()
        && let Some(pool) = threaded::parallel()
    {
        return threaded::each(&pool, n, f);
    }
    (0..n).map(f).collect()
}

/// Whether `f` holds for all of `0..n`, split across the pool past
/// `PARALLEL` items.
pub fn all(n: usize, f: impl Fn(usize) -> bool + Sync + Send) -> bool {
    #[cfg(threaded)]
    if splits(n)
        && let Some(pool) = threaded::parallel()
    {
        return threaded::all(&pool, n, f);
    }
    (0..n).all(f)
}

/// `work` of each of `0..n` on the pool, one item a task, while the calling
/// thread runs `meanwhile`; returns once both are done. Without a pool the
/// calling thread runs the work first.
pub fn alongside<R>(
    n: usize,
    work: impl Fn(usize) + Sync + Send,
    meanwhile: impl FnOnce() -> R,
) -> R {
    #[cfg(threaded)]
    if let Some(pool) = threaded::pool() {
        return threaded::alongside(&pool, n, work, meanwhile);
    }
    (0..n).for_each(work);
    meanwhile()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Held by the test that takes the pool away, and by the one that asks
    /// a thread whether it is of the pool there is.
    #[cfg(threaded)]
    static TAKEN: Mutex<()> = Mutex::new(());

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
    #[cfg(threaded)]
    fn a_guest_is_of_another_pool() {
        let _pool = locked(&TAKEN);
        assert!(!worker() && !guest());
        let other = rayon::ThreadPoolBuilder::new().num_threads(1).build();
        assert!(other.unwrap().install(guest));
        if let Some(own) = threaded::parallel() {
            assert!(own.install(|| worker() && !guest()));
        }
    }

    #[test]
    #[cfg(threaded)]
    fn work_runs_here_when_no_thread_starts() {
        let _pool = locked(&TAKEN);
        threaded::REFUSE.set(true);
        locked(&threaded::POOL).take();
        let n = 2 * PARALLEL;
        assert_eq!(map(n, |i| i).len(), n);
        assert_eq!(each(3, |i| i), [0, 1, 2]);
        assert!(all(n, |i| i < n));
        let calling = std::thread::current().id();
        assert!(alongside(
            2,
            |_| (),
            || std::thread::current().id() == calling
        ));
        threaded::REFUSE.set(false);
    }

    #[test]
    #[cfg(all(unix, threaded))]
    fn no_split_where_no_thread_starts() {
        alone("no_split_where_no_thread_starts", || {
            // a child, so the pool it refuses is its own
            let pid = forked(|| {
                set_threads(Some(2));
                threaded::REFUSE.set(true);
                threads() < 2 || !splits(2 * PARALLEL)
            });
            assert!(exits_well(pid));
        });
    }

    #[test]
    #[cfg(all(unix, threaded))]
    fn a_child_forked_before_the_size_is_fixed_is_a_worker() {
        alone(
            "a_child_forked_before_the_size_is_fixed_is_a_worker",
            || {
                set_worker(false);
                let pid = forked(|| {
                    SIZE.store(0, Ordering::Release);
                    CHOSEN.store(0, Ordering::Relaxed);
                    std::env::var_os("DASRUST_NUM_THREADS").is_some() || planned() == 1
                });
                assert!(exits_well(pid));
            },
        );
    }

    /// Run `test`, the test `name`, alone in a run of this test binary of
    /// its own: a child forked while other tests' threads run can inherit
    /// a lock one of them holds, and wait on it for ever. The run is given
    /// a minute, then killed with the children it forked.
    #[cfg(all(unix, threaded))]
    fn alone(name: &str, test: fn()) {
        use std::io::Read;
        use std::os::unix::process::CommandExt;
        use std::process::{Command, Stdio};
        use std::time::{Duration, Instant};

        const ALONE: &str = "DASRUST_TEST_ALONE";
        if std::env::var_os(ALONE).is_some_and(|n| n == name) {
            return test();
        }
        let exe = std::env::current_exe().expect("the test binary");
        let mut run = Command::new(exe)
            .args([
                &format!("pool::tests::{name}"),
                "--exact",
                "--test-threads=1",
            ])
            .env(ALONE, name)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            // a group of its own, so a kill reaches the children it forked
            .process_group(0)
            .spawn()
            .expect("the test binary runs");
        let drain = |mut pipe: Box<dyn Read + Send>| {
            std::thread::spawn(move || {
                let mut bytes = vec![];
                let _ = pipe.read_to_end(&mut bytes);
                String::from_utf8_lossy(&bytes).into_owned()
            })
        };
        let out = drain(Box::new(run.stdout.take().expect("piped")));
        let err = drain(Box::new(run.stderr.take().expect("piped")));
        let deadline = Instant::now() + Duration::from_secs(60);
        let status = loop {
            if let Some(status) = run.try_wait().expect("the run is waited on") {
                break Some(status);
            }
            if Instant::now() > deadline {
                let group = libc::pid_t::try_from(run.id()).expect("a pid");
                // SAFETY: the run's own group, which only it and the
                // children it forked are in.
                unsafe { libc::kill(-group, libc::SIGKILL) };
                run.wait().expect("the killed run is reaped");
                break None;
            }
            std::thread::sleep(Duration::from_millis(50));
        };
        let (out, err) = (out.join().unwrap(), err.join().unwrap());
        let passed = status.is_some_and(|s| s.success()) && out.contains("1 passed");
        let how = if status.is_none() {
            "ran past a minute"
        } else {
            "failed"
        };
        assert!(passed, "{name} {how}:\n{out}\n{err}");
    }

    /// A child forked to run `f`, which leaves with `_exit`.
    #[cfg(all(unix, threaded))]
    fn forked(f: fn() -> bool) -> libc::pid_t {
        // SAFETY: the child runs `f`, which takes only the engine's own
        // locks, and leaves with `_exit`.
        let pid = unsafe { libc::fork() };
        assert!(pid >= 0, "fork failed");
        if pid == 0 {
            let ok = f();
            // SAFETY: leaves the child without its copy of the tests.
            unsafe { libc::_exit(if ok { 0 } else { 1 }) };
        }
        pid
    }

    /// Whether the child `pid` exits well within 30 s; killed and reaped
    /// where it does not.
    #[cfg(all(unix, threaded))]
    fn exits_well(pid: libc::pid_t) -> bool {
        let mut status = 0;
        for _ in 0..600 {
            // SAFETY: waits on the child forked by `forked`, and only on it.
            match unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) } {
                0 => std::thread::sleep(std::time::Duration::from_millis(50)),
                done => {
                    return done == pid
                        && libc::WIFEXITED(status)
                        && libc::WEXITSTATUS(status) == 0;
                }
            }
        }
        // SAFETY: the child forked by `forked` (pid > 0), killed and reaped.
        unsafe {
            (
                libc::kill(pid, libc::SIGKILL),
                libc::waitpid(pid, &mut status, 0),
            )
        };
        false
    }

    /// Whether a child forked while another thread holds `mutex` gets
    /// through `f`: the lock it inherits has no thread to let it go.
    #[cfg(all(unix, threaded))]
    fn forked_past<T: Send>(mutex: &'static Mutex<T>, f: fn() -> bool) -> bool {
        let (held, holding) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            let _guard = locked(mutex);
            held.send(()).unwrap();
            released.recv().unwrap();
        });
        holding.recv().unwrap();
        let pid = forked(f);
        release.send(()).unwrap();
        holder.join().unwrap();
        exits_well(pid)
    }

    /// A child's work on a pool of two threads, as the environment allows.
    #[cfg(all(unix, threaded))]
    fn two_threads() -> bool {
        set_threads(Some(2));
        let n = 2 * PARALLEL;
        threads() == size_for(Some(2)) && map(n, |i| i).len() == n
    }

    #[test]
    #[cfg(all(unix, threaded))]
    fn a_child_forked_while_the_pool_is_taken_runs_its_work() {
        alone(
            "a_child_forked_while_the_pool_is_taken_runs_its_work",
            || {
                threaded::pool();
                assert!(forked_past(&threaded::POOL, two_threads));
                let n = 2 * PARALLEL;
                assert_eq!(map(n, |i| i).len(), n);
            },
        );
    }

    #[test]
    #[cfg(all(unix, threaded))]
    fn a_child_of_a_started_pool_starts_its_own() {
        alone("a_child_of_a_started_pool_starts_its_own", || {
            threaded::pool();
            assert!(exits_well(forked(two_threads)));
        });
    }

    #[test]
    #[cfg(not(threaded))]
    fn without_threads_the_pool_is_the_calling_thread() {
        assert!(set_threads(Some(4)));
        assert_eq!((threads(), planned()), (1, 1));
        assert!(!splits(4 * PARALLEL));
        let calling = std::thread::current().id();
        let here = |_| std::thread::current().id() == calling;
        let n = 2 * PARALLEL;
        assert!(map(n, here).into_iter().all(|x| x));
        assert!(each(3, here).into_iter().all(|x| x));
        assert!(all(n, here));
        assert!(install(|| here(0)));
        assert!(alongside(2, |i| assert!(here(i)), || here(0)));
        set_threads(None);
    }

    #[test]
    #[cfg(threaded)]
    fn the_size_is_fixed_once_started() {
        let started = threads();
        assert!(started >= 1);
        assert!(set_threads(Some(started)));
        assert!(!set_threads(Some(started + 1)) || std::env::var("DASRUST_NUM_THREADS").is_ok());
        set_threads(None);
    }
}
