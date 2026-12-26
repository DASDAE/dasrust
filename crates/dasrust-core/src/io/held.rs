//! What is held of the files read last: the files a fill keeps open
//! (`kernels::Natives`) and those kept past it (`kernels::Files`), and what
//! kernels parsed of files, kept past the fills that parsed them (`Parses`).
//! Past a fill, either is held only of a file last changed three seconds or
//! more before it was opened, longer than any tick of a file system's clock,
//! so that a write since shows by its time. When it changed is its ctime,
//! which no one sets, unlike the time of its last write; that only where
//! the platform states no other.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, TryLockError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use super::decline::Result;
use super::file::{File, Parse};
use crate::lazy::source::{Identity, Stat};

/// The most files anything is held of; the one used longest ago is let go
/// for another.
pub const HELD_FILES: usize = 64;

/// How long before it was opened a file that is held was changed, in
/// nanoseconds: FAT's tick of two seconds, and the lag of a system's clock.
const SETTLED: i128 = 3_000_000_000;

/// Whether a file of this stat and identity, opened now, was last changed
/// so long before that a write from now on shows by its time.
pub(super) fn settled(stat: Stat, identity: Option<Identity>, now: SystemTime) -> bool {
    let changed = identity.map_or(stat.mtime_ns, |id| id.ctime_ns);
    now.duration_since(UNIX_EPOCH)
        .is_ok_and(|now| i128::from(changed) + SETTLED <= now.as_nanos() as i128)
}

/// How often a lock is tried before going on without what it guards, at
/// first at once and then after waits: some two milliseconds in all.
const TRIES: usize = 40;
const WAIT: Duration = Duration::from_micros(20);

/// A thing held of each file, by its path, with when it was last asked for.
pub struct Held<T> {
    files: HashMap<PathBuf, (T, u64)>,
    clock: u64,
}

impl<T> Default for Held<T> {
    fn default() -> Held<T> {
        Held {
            files: HashMap::new(),
            clock: 0,
        }
    }
}

impl<T> Held<T> {
    /// What is held of a file, its last use left as it was.
    pub fn peek(&self, path: &Path) -> Option<&T> {
        self.files.get(path).map(|(held, _)| held)
    }

    /// What is held of a file, used now.
    pub fn get(&mut self, path: &Path) -> Option<&T> {
        self.clock += 1;
        let (held, used) = self.files.get_mut(path)?;
        *used = self.clock;
        Some(held)
    }

    /// Hold a thing of a file, in place of any held of it; what is let go
    /// for it, for the caller to drop past a lock.
    pub fn put(&mut self, path: &Path, held: T) -> Option<T> {
        self.clock += 1;
        let mut gone = None;
        if !self.files.contains_key(path) && self.files.len() >= HELD_FILES {
            let oldest = self.files.iter().min_by_key(|(_, (_, used))| *used);
            if let Some(path) = oldest.map(|(p, _)| p.clone()) {
                gone = self.files.remove(&path);
            }
        }
        let before = self.files.insert(path.to_path_buf(), (held, self.clock));
        before.or(gone).map(|(held, _)| held)
    }

    /// Let go of what is held of a file, for the caller to drop past a lock.
    pub fn remove(&mut self, path: &Path) -> Option<T> {
        self.files.remove(path).map(|(held, _)| held)
    }
}

/// What a kernel parsed of a file, and the file it was then.
struct Kept {
    file: (Stat, Identity),
    parse: Parse,
}

/// What kernels parsed of the files read last, so that a file whose records
/// a kernel looks through first (`File::parsed`) is looked through once,
/// however many reads take a window of it. The files themselves are not
/// held: one deleted is gone. So none is held where the platform does not
/// tell a file from another of its size and time put in its place. Nor is
/// the lock waited for: in a child forked while another thread had it, no
/// thread gives it back.
#[derive(Default)]
pub struct Parses(Mutex<Held<Kept>>);

impl Parses {
    /// `File::open`, the file with its parse where one is held of it and it
    /// is unchanged since; else what a kernel parses of it is held from
    /// then on.
    pub fn open(&'static self, path: &Path) -> Result<Option<File>> {
        self.open_at(path, SystemTime::now())
    }

    /// `open`, at this time by the system's clock.
    fn open_at(&'static self, path: &Path, now: SystemTime) -> Result<Option<File>> {
        let Some(file) = File::open_at(path, || now)? else {
            return Ok(None);
        };
        let parse = self.held().and_then(|mut held| {
            let kept = held.get(path)?;
            (Some(kept.file) == file.told()).then(|| kept.parse.clone())
        });
        Ok(Some(match parse {
            Some(parse) => file.with_parse(parse),
            None if file.settled => file.kept_by(self),
            None => file,
        }))
    }

    /// What is held, or None where its lock is not had after a few tries.
    fn held(&self) -> Option<MutexGuard<'_, Held<Kept>>> {
        for tries in 0..TRIES {
            match self.0.try_lock() {
                Ok(held) => return Some(held),
                Err(TryLockError::Poisoned(held)) => return Some(held.into_inner()),
                Err(TryLockError::WouldBlock) if tries < TRIES / 2 => std::thread::yield_now(),
                Err(TryLockError::WouldBlock) => std::thread::sleep(WAIT),
            }
        }
        None
    }

    /// Hold what a kernel parsed of a file.
    pub(super) fn keep(&self, file: &File, parse: Parse) {
        let Some(told) = file.told() else {
            return;
        };
        let kept = Kept { file: told, parse };
        // a parse let go, of a long file, is freed past the lock
        let _gone = (self.held()).map(|mut held| held.put(&file.path, kept));
    }

    /// Let go of the parse of a file that failed to read, as that may pass.
    pub fn forget(&self, path: &Path) {
        if let Some(mut held) = self.held() {
            held.remove(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_files_let_the_oldest_go() {
        let mut held = Held::default();
        let path = |i: usize| PathBuf::from(format!("f{i}"));
        for i in 0..HELD_FILES {
            held.put(&path(i), i);
        }
        // asked again, the first is the newest
        assert_eq!(held.get(&path(0)), Some(&0));
        assert_eq!(held.peek(&path(1)), Some(&1));
        held.put(&path(HELD_FILES), HELD_FILES);
        assert_eq!(held.files.len(), HELD_FILES);
        assert_eq!(held.get(&path(1)), None);
        assert_eq!(held.get(&path(0)), Some(&0));
        // held of a file already, a thing takes the place of the one before
        held.put(&path(0), 7);
        assert_eq!(
            (held.files.len(), held.get(&path(0))),
            (HELD_FILES, Some(&7))
        );
    }

    #[cfg(unix)]
    const MINUTE: Duration = Duration::from_secs(60);

    #[cfg(target_os = "linux")]
    #[test]
    fn a_child_forked_while_the_lock_is_held_still_reads() {
        static PARSES: std::sync::LazyLock<Parses> = std::sync::LazyLock::new(Parses::default);
        let dir = crate::tempdir::Dir::new("forked");
        let path = dir.path().join("rows.bin");
        std::fs::write(&path, [1u8; 8]).unwrap();
        let later = SystemTime::now() + MINUTE;
        let held = PARSES.0.lock().unwrap();
        // SAFETY: the child opens, parses and allocates (the allocator is
        // fork-safe, the lock only tried), and leaves with `_exit`; the
        // alarm ends it where it hangs.
        let child = unsafe { libc::fork() };
        assert!(child >= 0, "fork failed");
        if child == 0 {
            // SAFETY: sets the child's own alarm.
            unsafe { libc::alarm(20) };
            let read = PARSES.open_at(&path, later).is_ok_and(|file| {
                file.is_some_and(|file| file.parsed(|file| Ok(file.stat.size)).is_ok())
            });
            PARSES.forget(&path);
            // SAFETY: leaves the child without its copy of the test.
            unsafe { libc::_exit(if read { 0 } else { 1 }) };
        }
        let mut status = -1;
        // SAFETY: waits on the child forked above, and only on it.
        assert_eq!(unsafe { libc::waitpid(child, &mut status, 0) }, child);
        assert_eq!(status, 0);
        drop(held);
    }

    #[cfg(unix)] // elsewhere no file is told from one in its place
    #[test]
    fn a_file_unchanged_is_parsed_once() {
        static PARSES: std::sync::LazyLock<Parses> = std::sync::LazyLock::new(Parses::default);
        let dir = crate::tempdir::Dir::new("parses");
        let path = dir.path().join("rows.bin");
        let write = |bytes: &[u8]| std::fs::write(&path, bytes).unwrap();
        write(&[1; 8]);
        // a minute after it was written: no test sets when a file changed
        let later = || PARSES.open_at(&path, SystemTime::now() + MINUTE);
        let opened = || later().unwrap().unwrap();
        let parsed = |file: &File| *file.parsed(|file| Ok(file.stat.size)).unwrap();
        let unparsed = |file: &File| *file.parsed(|_| -> Result<u64> { panic!() }).unwrap();
        assert_eq!(parsed(&opened()), 8);
        assert_eq!(unparsed(&opened()), 8);
        // a decline is not held, as it may pass
        PARSES.forget(&path);
        let declined = opened().parsed(|_| super::super::decline::declined::<u64>("no"));
        assert!(declined.is_err());
        assert_eq!(parsed(&opened()), 8);
        // nor is a file that changed what it was
        write(&[2; 16]);
        assert_eq!(parsed(&opened()), 16);
        assert_eq!(unparsed(&opened()), 16);
        // nor one written so lately that a coarse clock would not tell it
        // from the file written over it in the same tick, be its time of
        // writing put back, as a copy's is
        let looks = || {
            let mut looked = 0;
            for _ in 0..2 {
                let look = |_: &File| {
                    looked += 1;
                    Ok(looked)
                };
                let file = PARSES.open(&path).unwrap().unwrap();
                file.parsed(look).unwrap();
            }
            looked
        };
        write(&[3; 24]);
        assert_eq!(looks(), 2);
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        file.set_modified(SystemTime::now() - MINUTE).unwrap();
        assert_eq!(looks(), 2);
        // but one whose time of writing is ahead, as a recorder's clock can
        // be, is held as any other
        file.set_modified(SystemTime::now() + 60 * MINUTE).unwrap();
        assert_eq!(parsed(&opened()), 24);
        assert_eq!(unparsed(&opened()), 24);
        // the file is not kept open
        std::fs::remove_file(&path).unwrap();
        assert!(PARSES.open(&path).unwrap().is_none());
    }
}
