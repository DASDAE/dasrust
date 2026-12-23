//! A fill's output buffer, initialized, so that a reader may be lent the
//! part of it that it fills. On Linux one of 128 KiB to 32 MiB is a mapping
//! of its own, and freed it is kept for the next fill of its size, the
//! newest up to 32 MiB in all: from glibc's heap, which glibc trims as they
//! are freed, each member's fill faulted every page in again. A larger one is
//! a mapping there and on macOS, whose pages are zero without being touched:
//! one a damaged file states, and no reader fills, takes no memory.

use arrow_buffer::{Buffer, MutableBuffer};

use crate::error::{Error, Kind};

/// The refusal of a buffer of `len` bytes the system cannot give, or Arrow
/// cannot lay out once it rounds the length up to its 64-byte alignment.
pub fn unallocated(len: usize) -> Error {
    Error::new(
        Kind::Memory,
        "Unable to allocate {} bytes for an array",
        vec![len.into()],
    )
}

/// A new buffer of `len` bytes, 64-byte aligned, that `fill` writes through
/// the address of its first byte, the bytes initialized before; refused
/// where it cannot be allocated.
///
/// # Safety
/// `fill` writes every one of the `len` bytes wherever it returns `Ok`.
pub unsafe fn written<E: From<Error>>(
    len: usize,
    fill: impl FnOnce(*mut u8) -> Result<(), E>,
) -> Result<Buffer, E> {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    if let Some(mapping) = kept::Mapping::of(len) {
        let at = mapping.at;
        fill(at.as_ptr())?;
        let owner = std::sync::Arc::new(kept::Kept(Some(mapping)));
        // SAFETY: the mapping holds `len` written bytes (the caller's
        // contract). The buffer's every clone and slice, an Arrow export and
        // the dasrust array a numpy view keeps as its base all hold `owner`,
        // which gives the mapping back only when the last of them drops.
        return Ok(unsafe { Buffer::from_custom_allocation(at, len, owner) });
    }
    let mut bytes = MutableBuffer::try_from_len_zeroed(len).map_err(|_| unallocated(len))?;
    fill(bytes.as_mut_ptr())?;
    Ok(bytes.into())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod kept {
    use std::ptr::NonNull;
    use std::sync::Mutex;

    use libc::{MAP_ANONYMOUS, MAP_FAILED, MAP_PRIVATE, PROT_READ, PROT_WRITE};

    /// Freed outputs' mappings, oldest first.
    static KEPT: Mutex<Vec<Mapping>> = Mutex::new(Vec::new());

    /// The most bytes kept: all an idle process holds for outputs.
    pub const KEEP: usize = 32 << 20;

    /// The fewest bytes an output is mapped for: glibc's first map threshold,
    /// and elsewhere only what is not kept.
    const LEAST: usize = match cfg!(target_os = "linux") {
        true => 128 << 10,
        false => KEEP + 1,
    };

    /// An output's own anonymous mapping of `len` bytes, whole pages,
    /// unmapped when it drops. Each has one owner at a time: a fill, the
    /// `Kept` under its buffer, or `KEPT`, which hands it out by removing it.
    pub struct Mapping {
        pub at: NonNull<u8>,
        pub len: usize,
    }

    /// The whole pages a mapping of `len` bytes takes.
    fn pages(len: usize) -> usize {
        // SAFETY: reads a constant of the system.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(1) as usize;
        len.div_ceil(page) * page
    }

    /// Whether a kept mapping of `have` bytes serves one of `want`: at most
    /// an eighth more.
    fn fits(want: usize, have: usize) -> bool {
        (want..=want + want / 8).contains(&have)
    }

    // SAFETY: a `Mapping` is its pages' one owner, and any thread may write
    // or unmap them.
    unsafe impl Send for Mapping {}
    // SAFETY: a shared `Mapping` gives no access to its pages.
    unsafe impl Sync for Mapping {}

    impl Mapping {
        /// A kept mapping that fits `len` bytes' whole pages, else a new one;
        /// none for a size not mapped, or where the system refuses. The lock is
        /// only tried: a child forked while it was held cannot hang.
        pub fn of(len: usize) -> Option<Mapping> {
            if !(LEAST..=isize::MAX as usize / 2).contains(&len) {
                return None;
            }
            let len = pages(len);
            let kept = KEPT.try_lock().ok().and_then(|mut kept| {
                let at = kept.iter().position(|m| fits(len, m.len))?;
                Some(kept.remove(at))
            });
            kept.or_else(|| {
                let (rw, flags) = (PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS);
                // SAFETY: a new private mapping where the system chooses,
                // touching no memory already mapped.
                let at = unsafe { libc::mmap(std::ptr::null_mut(), len, rw, flags, -1, 0) };
                let at = NonNull::new(at.cast()).filter(|_| at != MAP_FAILED)?;
                Some(Mapping { at, len })
            })
        }
    }

    impl Drop for Mapping {
        fn drop(&mut self) {
            // SAFETY: the pages are this mapping's alone (its one owner), and
            // it drops only where nothing views them: a fill that failed, or
            // once its buffer's last view dropped and it was not kept, or was
            // put out of `KEPT` for newer ones.
            unsafe { libc::munmap(self.at.as_ptr().cast(), self.len) };
        }
    }

    /// The owner of an output's mapping: when the buffer's last view drops,
    /// the mapping is kept, but one larger than `KEEP`, and the oldest kept
    /// unmapped past that.
    pub struct Kept(pub Option<Mapping>);

    impl Drop for Kept {
        fn drop(&mut self) {
            let mapping = self.0.take().filter(|m| m.len <= KEEP);
            let (Some(mapping), Ok(mut kept)) = (mapping, KEPT.try_lock()) else {
                return;
            };
            kept.push(mapping);
            while kept.iter().map(|m| m.len).sum::<usize>() > KEEP {
                kept.remove(0);
            }
        }
    }

    #[cfg(all(test, target_os = "linux"))]
    mod tests {
        use super::*;
        use crate::kernels::dense::Dense;
        use crate::lazy::cases::{self, MapHost, memory};
        use crate::lazy::fill::{NoReaders, Prepared, prepare};
        use crate::lazy::recipe::Recipe;
        use crate::lazy::source::Source;

        /// The tests share `KEPT`, so they run one at a time.
        static ALONE: Mutex<()> = Mutex::new(());

        fn kept() -> Vec<(*const u8, usize)> {
            let kept = KEPT.lock().unwrap();
            kept.iter()
                .map(|m| (m.at.as_ptr().cast_const(), m.len))
                .collect()
        }

        fn counting(n: i64, first: i64) -> (Prepared, cases::Dense) {
            let values = cases::Dense::build(vec![n], |i| first + i[0]);
            let source = Source::Memory(memory(&values, "<i8"));
            let recipe = Recipe::of_source(source, vec![n], vec![0], vec![n]);
            (prepare(&recipe).unwrap(), values)
        }

        fn fill(p: &Prepared) -> Dense {
            p.dense(&mut MapHost::default(), &NoReaders).unwrap()
        }

        #[test]
        fn a_member_sized_output_is_kept_for_the_next_fill() {
            let _alone = ALONE.lock().unwrap();
            KEPT.lock().unwrap().clear();
            let ((one, _), (two, values)) = (counting(500_000, 0), counting(500_000, 7));
            let (first, member) = (fill(&one), pages(4_000_000));
            let at = first.ptr();
            std::thread::spawn(move || drop(first)).join().unwrap();
            assert_eq!(
                kept(),
                [(at, member)],
                "a freed output is kept, on any thread"
            );
            let second = fill(&two);
            assert_eq!((second.ptr(), kept().len()), (at, 0), "and taken");
            assert_eq!(second.values::<i64>().unwrap(), values.values.as_slice());
            // a small output is today's buffer, as every output off Linux
            drop(fill(&counting(1_000, 0).0));
            assert!(kept().is_empty());
            // the newest are kept, up to KEEP bytes of pages, whatever their size
            let many: Vec<_> = (0..12).map(|_| fill(&one)).collect();
            let eight = fill(&counting(1_000_000, 0).0);
            let mut newest: Vec<_> = many[6..].iter().map(|d| (d.ptr(), member)).collect();
            newest.push((eight.ptr(), pages(8_000_000)));
            drop((second, many, eight));
            assert_eq!(kept(), newest);
            let held: usize = newest.iter().map(|(_, len)| len).sum();
            assert!((KEEP - member..=KEEP).contains(&held), "{held}");
            drop(Mapping::of(1_000_000));
            assert_eq!(kept(), newest, "none is given to a quarter its size");
        }

        #[test]
        fn the_smallest_mapped_output_holds_its_fill_when_kept_and_taken() {
            let _alone = ALONE.lock().unwrap();
            let n = (LEAST / 8) as i64;
            let ((one, first), (two, second)) = (counting(n, 0), counting(n, 7));
            let filled = fill(&one);
            assert_eq!(filled.values::<i64>().unwrap(), first.values.as_slice());
            drop(filled);
            let again = fill(&two);
            assert_eq!(again.values::<i64>().unwrap(), second.values.as_slice());
            drop(Mapping::of(LEAST));
        }

        #[test]
        fn a_kept_mapping_serves_up_to_an_eighth_less() {
            assert!(fits(800, 800) && fits(800, 900));
            assert!(!fits(800, 799) && !fits(800, 901));
        }

        #[test]
        fn a_child_forked_while_the_lock_is_held_still_fills() {
            let _alone = ALONE.lock().unwrap();
            let len = 4_000_000;
            let write = |at: *mut u8| {
                // SAFETY: the output holds `len` bytes.
                unsafe { std::ptr::write_bytes(at, 7, len) };
                Ok::<_, crate::error::Error>(())
            };
            // SAFETY: the fill writes every byte.
            drop(unsafe { super::super::written(len, write) });
            let held = KEPT.lock().unwrap();
            // SAFETY: the child maps, writes, allocates and unmaps (the
            // allocator is fork-safe, the keep only tried), and leaves with
            // `_exit`; it takes no other lock another thread could hold.
            let pid = unsafe { libc::fork() };
            assert!(pid >= 0, "fork failed");
            if pid == 0 {
                // SAFETY: the fill writes every byte.
                let filled = unsafe { super::super::written(len, write) };
                let ok = filled.is_ok_and(|b| b.len() == len && b.iter().all(|&x| x == 7));
                // SAFETY: leaves the child without its copy of the test.
                unsafe { libc::_exit(if ok { 0 } else { 1 }) };
            }
            drop(held);
            let mut status = 0;
            for _ in 0..600 {
                // SAFETY: waits on the child forked above, and only on it.
                match unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) } {
                    0 => std::thread::sleep(std::time::Duration::from_millis(50)),
                    done => {
                        assert_eq!(done, pid, "the child waited on");
                        return assert!(libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0);
                    }
                }
            }
            // SAFETY: the child forked above (pid > 0), killed and reaped.
            unsafe {
                (
                    libc::kill(pid, libc::SIGKILL),
                    libc::waitpid(pid, &mut status, 0),
                )
            };
            panic!("the forked child hung filling");
        }
    }
}
