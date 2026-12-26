//! One fill: a recipe's samples written into an output buffer.
//!
//! The block is checked first, so every output sample belongs to exactly
//! one member, which is what makes parallel writes into one buffer sound.
//! Constants and memory fill on the engine pool while the calling thread
//! serves the host, which reads every member the engine cannot (stored
//! arrays without a native kernel, conversions numpy must make).

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::block::Block;
use super::cast::Plan;
use super::coalesce::coalesce;
use super::jobs::{self, Native, Piece, RUN_BYTES, Task, for_rows};
use super::output;
use super::recipe::Recipe;
use super::source::{OnChange, Source, Stat, Stored, changed, stat_from};
use super::validate::validate;
use crate::error::{Error, Kind};
use crate::io::kernels::grown;
use crate::kernels::dense::{Dense, advise_huge};
use crate::pool;
use crate::pool::locked;

static READS: AtomicUsize = AtomicUsize::new(0);

/// How many stored members fills have read so far, natively or by the host.
pub fn reads() -> usize {
    READS.load(Ordering::Relaxed)
}

/// Native work below this many bytes runs on the calling thread.
const INLINE_BYTES: i64 = 1 << 20;

/// An array the host read, in the output's dtype: its first sample, and
/// the shape and byte strides of each source axis. Only `new` makes one,
/// so a host cannot hand the engine memory it has not vouched for.
///
/// ```compile_fail
/// let array = dasrust_core::lazy::fill::Strided {
///     ptr: std::ptr::null(),
///     shape: &[1],
///     strides: &[8],
/// };
/// ```
pub struct Strided<'a> {
    ptr: *const u8,
    shape: &'a [usize],
    strides: &'a [isize],
}

impl<'a> Strided<'a> {
    /// # Safety
    /// Every sample `ptr` and the strides address within `shape` is
    /// readable, initialized and of the output's dtype for as long as the
    /// value lives.
    pub unsafe fn new(ptr: *const u8, shape: &'a [usize], strides: &'a [isize]) -> Strided<'a> {
        Strided {
            ptr,
            shape,
            strides,
        }
    }
}

/// Where the host hands each array it read: its place in the task, and the
/// array, copied into the output before the call returns.
pub type Place<'a> = dyn FnMut(usize, Strided<'_>) -> Result<(), Error> + Send + 'a;

/// What reads the members the engine cannot; what it raises, it carries in
/// an `Error::host`.
pub trait Host {
    /// Read each member of `task`, converted to the output's dtype, and hand
    /// it to `place` with its place in the task; the array need live only
    /// for that call.
    fn read(&mut self, task: &Task<'_>, place: &mut Place<'_>) -> Result<(), Error>;

    /// The array a task's one member reads, which fills the whole output
    /// in its own axis order, held as the output itself; None, before
    /// reading it, to have it read and copied into a new buffer.
    fn whole(&mut self, _task: &Task<'_>) -> Result<Option<Dense>, Error> {
        Ok(None)
    }
}

/// What reads stored members natively: a kernel's format read on the
/// engine's threads. A member it declines is read by the host.
pub trait Readers: Sync {
    /// Whether this reads a stored source.
    fn claims(&self, stored: &Stored) -> bool;
    /// Read a window (per source axis) of a stored source whose whole
    /// array has `extent`, as stored (its dtype and byte order), into
    /// `out`; false where it declines.
    fn read(&self, stored: &Stored, windows: &[(i64, i64)], extent: &[i64], out: &mut [u8])
    -> bool;
    /// Whether rows of a source no layout locates cost no more read apart
    /// than together.
    fn rows_apart(&self, _stored: &Stored) -> bool {
        false
    }
}

/// A host with nothing to read, which notes that it was asked and places
/// nothing.
struct Unhosted(bool);

impl Host for Unhosted {
    fn read(&mut self, _: &Task<'_>, _: &mut Place<'_>) -> Result<(), Error> {
        self.0 = true;
        Ok(())
    }
}

/// No native readers: the host reads every stored member.
pub struct NoReaders;

impl Readers for NoReaders {
    fn claims(&self, _: &Stored) -> bool {
        false
    }

    fn read(&self, _: &Stored, _: &[(i64, i64)], _: &[i64], _: &mut [u8]) -> bool {
        false
    }
}

/// The output buffer: C-ordered, of the recipe's shape and dtype.
pub struct Dest {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: each piece writes only its own box, and a valid block's boxes do
// not overlap.
unsafe impl Send for Dest {}
unsafe impl Sync for Dest {}

impl Dest {
    /// # Safety
    /// `ptr` is valid for reads and writes of `len` initialized bytes,
    /// aligned for the output's dtype, and nothing else reads or writes them
    /// until the fill returns.
    pub unsafe fn new(ptr: *mut u8, len: usize) -> Dest {
        Dest { ptr, len }
    }
}

/// The output's layout: its byte strides, C order.
struct Layout {
    item: usize,
    strides: Vec<isize>,
}

impl Layout {
    fn of(block: &Block) -> Layout {
        let item = block.dtype.dtype.itemsize();
        let mut strides = vec![item as isize; block.ndim()];
        for a in (0..block.ndim().saturating_sub(1)).rev() {
            strides[a] = strides[a + 1] * block.shape[a + 1] as isize;
        }
        Layout { item, strides }
    }

    fn offset(&self, index: &[i64]) -> isize {
        index
            .iter()
            .zip(&self.strides)
            .map(|(i, s)| *i as isize * s)
            .sum()
    }
}

/// A recipe checked and ready to fill: its rules kept, abutting windows
/// merged, and its files what their metadata were read from.
pub struct Prepared {
    block: Block,
    /// The recipe's shape: the block's, less the squeezed axes it ends with.
    shape: Vec<usize>,
}

/// Check a recipe before any output is made for it.
pub fn prepare(recipe: &Recipe) -> Result<Prepared, Error> {
    let shown = recipe.fill_block()?;
    validate(&shown)?;
    let block = coalesce(&shown).unwrap_or(shown);
    check_stats(&block)?;
    let shape = recipe.shape().iter().map(|&n| n as usize).collect();
    Ok(Prepared { block, shape })
}

/// Fill `dest` with the array `recipe` describes.
pub fn fill<H: Host>(recipe: &Recipe, dest: &Dest, host: &mut H) -> Result<(), Error> {
    prepare(recipe)?.run(dest, host)
}

impl Prepared {
    /// The stored array each member reads, a member at a time.
    pub fn stored(&self) -> impl Iterator<Item = &Stored> {
        (0..self.block.len()).filter_map(|m| match self.block.source_of(m) {
            Source::Stored(stored) => Some(stored),
            _ => None,
        })
    }

    /// Whether the engine fills every member itself, stored members
    /// through `readers`, so the host has nothing to read.
    pub fn fills_alone(&self, readers: &dyn Readers) -> bool {
        jobs::engine_fills(&self.block, readers)
    }

    /// The array, filled into a new buffer with `host` reading what the
    /// engine cannot.
    pub fn dense<H: Host>(&self, host: &mut H, readers: &dyn Readers) -> Result<Dense, Error> {
        let item = self.block.dtype.dtype.itemsize();
        let len = self.shape.iter().product::<usize>() * item;
        if let Some(task) = self.whole_task(readers) {
            let held = host.whole(&task);
            if !matches!(held, Ok(None)) {
                READS.fetch_add(1, Ordering::Relaxed);
            }
            if let Some(dense) = held? {
                return held_whole(dense, &self.block.shape, &self.shape, item);
            }
        }
        let fill = |at: *mut u8| {
            // SAFETY: the buffer's allocation holds `len` bytes.
            unsafe { advise_huge(at, len) };
            // SAFETY: the buffer holds `len` initialized bytes, 64-byte
            // aligned, and only the fill writes them until it returns.
            let dest = unsafe { Dest::new(at, len) };
            self.run_with(&dest, host, readers)
        };
        // SAFETY: a checked recipe's members cover every sample of the
        // output once (`prepare`), and each was filled natively or placed
        // by the host (`serve` fails a read it left unplaced), so a fill
        // that returns wrote all `len` bytes.
        let buffer = unsafe { output::written(len, fill) }?;
        Ok(Dense::contiguous(buffer, self.shape.clone(), item))
    }

    /// The host's task where one stored member it reads fills the output in
    /// its own axis order.
    fn whole_task(&self, readers: &dyn Readers) -> Option<Task<'_>> {
        let block = &self.block;
        if block.len() != 1 || !matches!(block.source_of(0), Source::Stored(_)) {
            return None;
        }
        let ordered = (block.src_axis(0).iter().enumerate()).all(|(a, s)| *s == a as i64);
        if !ordered {
            return None;
        }
        let work = jobs::tasked(block, vec![jobs::native(block, 0, readers)], |_| true);
        work.tasks.into_iter().next()
    }

    /// Fill `dest` by the engine alone; false where a member is the host's
    /// to read after all (a native reader declined it), and `dest` is then
    /// not whole.
    pub fn run_alone(&self, dest: &Dest, readers: &dyn Readers) -> Result<bool, Error> {
        let mut host = Unhosted(false);
        let ran = self.run_with(dest, &mut host, readers);
        // a host asked and placing nothing fails the fill
        match host.0 {
            true => Ok(false),
            false => ran.map(|()| true),
        }
    }

    /// Fill `dest`, which holds the recipe's array, C-ordered.
    pub fn run<H: Host>(&self, dest: &Dest, host: &mut H) -> Result<(), Error> {
        self.run_with(dest, host, &NoReaders)
    }

    /// Fill `dest`, stored members `readers` claims read natively.
    pub fn run_with<H: Host>(
        &self,
        dest: &Dest,
        host: &mut H,
        readers: &dyn Readers,
    ) -> Result<(), Error> {
        let block: &Block = &self.block;
        let expected = block.size() as usize * block.dtype.dtype.itemsize();
        assert_eq!(dest.len, expected, "the output holds the recipe's array");
        let work = jobs::plan(block, readers, pool::planned());
        let layout = Layout::of(block);
        let declined: Mutex<Vec<usize>> = Mutex::new(vec![]);
        let natives = |band: usize| {
            let mut scratch = vec![];
            for piece in &work.bands[band] {
                let how = work.natives[piece.member].as_ref().expect("a native piece");
                let read = Reading {
                    readers,
                    scratch: &mut scratch,
                };
                // SAFETY: the piece is inside its member's box, inside the output.
                if !unsafe { fill_piece(block, piece, how, dest, &layout, read) } {
                    let mut declined = locked(&declined);
                    declined.push(piece.member);
                }
            }
        };
        let serve_all = |host: &mut H| -> Result<(), Error> {
            for task in &work.tasks {
                serve(block, task, dest, &layout, host)?;
            }
            Ok(())
        };
        // one band runs here where it is small or the host has nothing to
        // read beside it: the pool would only add a hand-off
        if work.bands.len() <= 1 && (work.native_bytes < INLINE_BYTES || work.tasks.is_empty()) {
            (0..work.bands.len()).for_each(natives);
            serve_all(host)?;
        } else {
            pool::alongside(work.bands.len(), natives, || serve_all(host))?;
        }
        // what a native reader declined, the host reads, whole
        let mut declined = declined.into_inner().unwrap_or_else(|e| e.into_inner());
        declined.sort_unstable();
        declined.dedup();
        let read = (0..block.len())
            .filter(|m| matches!(work.natives[*m], Some(Native::Read(_))))
            .filter(|m| declined.binary_search(m).is_err())
            .count();
        READS.fetch_add(read, Ordering::Relaxed);
        if declined.is_empty() {
            return Ok(());
        }
        let unread = jobs::tasked(block, vec![None; block.len()], |m| {
            declined.binary_search(&m).is_ok()
        });
        for task in &unread.tasks {
            serve(block, task, dest, &layout, host)?;
        }
        Ok(())
    }
}

/// The array a host read whole, of the block's shape, as the output: the
/// recipe's shape, less the trailing axes of one the recipe squeezes.
fn held_whole(dense: Dense, block: &[i64], shape: &[usize], item: usize) -> Result<Dense, Error> {
    let read = dense
        .shape()
        .iter()
        .map(|&k| k as i64)
        .eq(block.iter().copied());
    if !read || dense.itemsize() != item {
        let msg = format!(
            "A reader gave an array of shape {:?} for a window of {:?}.",
            dense.shape(),
            block
        );
        return Err(Error::text(Kind::Value, msg));
    }
    dense.truncated(shape.len()).ok_or_else(|| {
        let msg = "A reader gave an array whose squeezed axes hid elements outside its buffer.";
        Error::text(Kind::Value, msg)
    })
}

/// Stat each distinct stored file once; one that is not what a patch's own
/// source records its metadata were read from refuses it, but one that may
/// only have grown.
fn check_stats(block: &Block) -> Result<(), Error> {
    let mut seen: HashMap<&str, Option<Option<Stat>>> = HashMap::new();
    for m in 0..block.len() {
        let Source::Stored(stored) = block.source_of(m) else {
            continue;
        };
        let Some(stat) = stored.stat.filter(|_| stored.on_change == OnChange::Refuse) else {
            continue;
        };
        let measured = seen
            .entry(&stored.path)
            .or_insert_with(|| measured(&stored.path));
        let Some(now) = *measured else {
            continue;
        };
        let grown = |now| grown(&stored.format, &stored.version, stat, now);
        if now != Some(stat) && !now.is_some_and(grown) {
            return Err(changed(&stored.path, now));
        }
    }
    Ok(())
}

/// A local file's stat now, a `file://` URL's among them; None for what is
/// read as it is, unmeasured: another URL (or a `file://` one escaping its
/// characters, which its reader decodes), or a directory, whose stats
/// dascore takes through its filesystem or of its members.
fn measured(path: &str) -> Option<Option<Stat>> {
    let local = match path.strip_prefix("file://") {
        Some(url) if url.contains('%') => return None,
        Some(url) => url_path(url.strip_prefix("localhost").unwrap_or(url), cfg!(windows)),
        None if path.contains("://") => return None,
        None => path,
    };
    match std::fs::metadata(local) {
        Ok(meta) if meta.is_dir() => None,
        Ok(meta) => Some(stat_from(meta)),
        Err(_) => Some(None),
    }
}

/// The local path a `file://` URL's path names, as fsspec takes it: on
/// Windows, `/C:/data` is `C:/data`.
fn url_path(path: &str, windows: bool) -> &str {
    match path.as_bytes() {
        [b'/', _, b':', ..] if windows => &path[1..],
        _ => path,
    }
}

/// Hand a task to the host and place what it reads.
fn serve<H: Host>(
    block: &Block,
    task: &Task<'_>,
    dest: &Dest,
    layout: &Layout,
    host: &mut H,
) -> Result<(), Error> {
    let stored = task
        .reads
        .iter()
        .filter(|r| matches!(r.source, Source::Stored(_)))
        .count();
    READS.fetch_add(stored, Ordering::Relaxed);
    let mut placed = vec![false; task.reads.len()];
    let mut place = |i: usize, array: Strided<'_>| -> Result<(), Error> {
        let read = &task.reads[i];
        let lengths: Vec<usize> = read.windows.iter().map(|(a, z)| (z - a) as usize).collect();
        if array.shape != lengths.as_slice() || array.strides.len() != lengths.len() {
            let msg = format!(
                "A reader gave an array of shape {:?} for a window of {:?}.",
                array.shape, lengths
            );
            return Err(Error::text(Kind::Value, msg));
        }
        let m = read.member;
        let strides = out_strides(block.src_axis(m), array.strides);
        let piece = Piece {
            member: m,
            start: block.out_start(m).to_vec(),
            stop: block.out_stop(m).to_vec(),
        };
        // SAFETY: the host's array has the window's shape and strides, and
        // the member's box is inside the output.
        unsafe { copy_box(&piece, array.ptr, &strides, None, dest, layout) };
        placed[i] = true;
        Ok(())
    };
    host.read(task, &mut place)?;
    // every sample is written before a fill's output is read
    if placed.contains(&false) {
        let msg = "A reader gave no array for a window it was asked for.";
        return Err(Error::text(Kind::Value, msg));
    }
    Ok(())
}

/// The byte stride of each output axis in a source's array: its source
/// axis's, or none for an inserted axis.
fn out_strides(axes: &[i64], strides: &[isize]) -> Vec<isize> {
    axes.iter()
        .map(|&s| usize::try_from(s).map_or(0, |s| strides[s]))
        .collect()
}

/// What reads a band's stored pieces: the native readers, and the buffer
/// each run is read into, kept for the band.
struct Reading<'a> {
    readers: &'a dyn Readers,
    scratch: &'a mut Vec<u8>,
}

/// Read a piece of a stored member natively and place it, a run of rows
/// at a time: into its place, where the output holds a run as it is read,
/// else into a buffer first; false where the reader declines.
///
/// # Safety
/// The piece is inside its member's box, which is inside the output.
unsafe fn read_piece(
    block: &Block,
    piece: &Piece,
    plan: Option<&Plan>,
    dest: &Dest,
    layout: &Layout,
    read: Reading<'_>,
) -> bool {
    let m = piece.member;
    let Source::Stored(stored) = block.source_of(m) else {
        unreachable!("only stored members are read")
    };
    let (axes, out, window) = (block.src_axis(m), block.out_start(m), block.src_start(m));
    let rank = axes.iter().filter(|&&s| s >= 0).count();
    let (mut windows, mut extent) = (vec![(0i64, 0i64); rank], vec![0; rank]);
    for a in 0..block.ndim() {
        if let Ok(s) = usize::try_from(axes[a]) {
            let start = window[a] + piece.start[a] - out[a];
            windows[s] = (start, start + piece.stop[a] - piece.start[a]);
            extent[s] = block.src_extent(m)[a];
        }
    }
    let item = stored.dtype.dtype.itemsize();
    let mut strides = vec![item as isize; rank];
    for s in (0..rank.saturating_sub(1)).rev() {
        strides[s] = strides[s + 1] * (windows[s + 1].1 - windows[s + 1].0) as isize;
    }
    // runs of the first stored axis's rows, where reading them apart costs
    // no more than reading them together
    let rows = windows.first().map_or(1, |(a, z)| (z - a) as usize);
    let row = strides.first().map_or(item, |&s| s as usize);
    let per = if stored.layout.is_some() || read.readers.rows_apart(stored) {
        (RUN_BYTES / row.max(1)).max(1)
    } else {
        rows.max(1)
    };
    let first = axes.iter().position(|&s| s == 0);
    let strides = out_strides(axes, &strides);
    let as_read = plan.is_none()
        && (0..block.ndim()).all(|a| {
            let length = match first == Some(a) {
                true => per.min(rows),
                false => (piece.stop[a] - piece.start[a]) as usize,
            };
            length <= 1 || strides[a] == layout.strides[a]
        });
    let mut part = piece.clone();
    let mut done = 0;
    loop {
        let count = per.min(rows - done);
        let mut run = windows.clone();
        if let (Some(a), Some(w)) = (first, run.first_mut()) {
            w.0 += done as i64;
            w.1 = w.0 + count as i64;
            part.start[a] = piece.start[a] + done as i64;
            part.stop[a] = part.start[a] + count as i64;
        }
        let bytes = count * row;
        if as_read {
            // SAFETY: the run's box is inside the output, initialized, which
            // holds it end to end as its strides are the run's, and no other
            // piece has a byte of it.
            let place = unsafe {
                let at = dest.ptr.offset(layout.offset(&part.start));
                std::slice::from_raw_parts_mut(at, bytes)
            };
            if !read.readers.read(stored, &run, &extent, place) {
                return false;
            }
        } else {
            if read.scratch.len() < bytes {
                *read.scratch = vec![0; bytes];
            }
            let buf = &mut read.scratch[..bytes];
            if !read.readers.read(stored, &run, &extent, buf) {
                return false;
            }
            // SAFETY: the buffer holds the run's window, the run is in the
            // piece.
            unsafe { copy_box(&part, buf.as_ptr(), &strides, plan, dest, layout) };
        }
        done += count;
        if done >= rows {
            return true;
        }
    }
}

/// Fill one piece natively; false where a reader declines it.
///
/// # Safety
/// The piece is inside its member's box, which is inside the output.
unsafe fn fill_piece(
    block: &Block,
    piece: &Piece,
    how: &Native,
    dest: &Dest,
    layout: &Layout,
    read: Reading<'_>,
) -> bool {
    let plan = match how {
        // SAFETY: the caller's contract.
        Native::Read(plan) => {
            return unsafe { read_piece(block, piece, plan.as_ref(), dest, layout, read) };
        }
        Native::Fill(sample) => {
            let pattern: Vec<u8> = sample.repeat(row_length(piece));
            for_rows(&piece.start, &piece.stop, |index| {
                let at = layout.offset(index);
                // SAFETY: a row of the piece, inside the output.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        pattern.as_ptr(),
                        dest.ptr.offset(at),
                        pattern.len(),
                    )
                };
            });
            return true;
        }
        Native::Copy => None,
        Native::Convert(plan) => Some(plan),
    };
    let m = piece.member;
    let Source::Memory(memory) = block.source_of(m) else {
        unreachable!("only memory is copied")
    };
    let (axes, out, window) = (block.src_axis(m), block.out_start(m), block.src_start(m));
    let mut index = vec![0i64; memory.shape().len()];
    for a in 0..block.ndim() {
        if let Ok(s) = usize::try_from(axes[a]) {
            index[s] = window[a] + piece.start[a] - out[a];
        }
    }
    let strides = out_strides(axes, memory.strides());
    // SAFETY: the window is inside the array, the piece inside the output.
    unsafe { copy_box(piece, memory.at(&index), &strides, plan, dest, layout) };
    true
}

fn row_length(piece: &Piece) -> usize {
    match (piece.start.last(), piece.stop.last()) {
        (Some(a), Some(z)) => (z - a) as usize,
        _ => 1,
    }
}

/// Copy a strided array of the piece's lengths into the piece's place:
/// byte for byte, or through a conversion plan.
///
/// # Safety
/// `src` with `strides` (one per output axis) addresses an array of the
/// piece's lengths, and the piece is inside the output.
unsafe fn copy_box(
    piece: &Piece,
    src: *const u8,
    strides: &[isize],
    plan: Option<&Plan>,
    dest: &Dest,
    layout: &Layout,
) {
    let n = piece.start.len();
    let (mut row, item) = (row_length(piece), layout.item);
    let (src_step, dst_step) = match n {
        0 => (0, item as isize),
        _ => (strides[n - 1], layout.strides[n - 1]),
    };
    let bytes = (row * item) as isize;
    let plain = plan.is_none() && src_step == item as isize && dst_step == item as isize;
    // rows lying end to end in both arrays are copied as one
    let mut stop = Cow::Borrowed(&piece.stop);
    if plain && n >= 2 && strides[n - 2] == bytes && layout.strides[n - 2] == bytes {
        let rows = piece.stop[n - 2] - piece.start[n - 2];
        row *= rows as usize;
        stop.to_mut()[n - 2] = piece.start[n - 2] + rows.min(1);
    }
    for_rows(&piece.start, &stop, |index| {
        let from: isize = (0..n)
            .map(|a| (index[a] - piece.start[a]) as isize * strides[a])
            .sum();
        // SAFETY: the caller's contract covers this row.
        unsafe {
            let (s, d) = (src.offset(from), dest.ptr.offset(layout.offset(index)));
            match plan {
                Some(plan) => plan.run(s, src_step, d, dst_step, row),
                None if plain => std::ptr::copy_nonoverlapping(s, d, row * item),
                None => strided_copy(s, src_step, d, dst_step, row, item),
            }
        }
    });
}

/// Copy `n` samples of `item` bytes, `src_step` and `dst_step` bytes apart.
///
/// # Safety
/// Every sample read and written lies in memory valid for it.
unsafe fn strided_copy(
    src: *const u8,
    src_step: isize,
    dst: *mut u8,
    dst_step: isize,
    n: usize,
    item: usize,
) {
    macro_rules! typed {
        ($t:ty) => {
            for i in 0..n as isize {
                // SAFETY: the caller's contract covers sample i.
                unsafe {
                    let value = src.offset(i * src_step).cast::<$t>().read_unaligned();
                    dst.offset(i * dst_step).cast::<$t>().write_unaligned(value);
                }
            }
        };
    }
    match item {
        1 => typed!(u8),
        2 => typed!(u16),
        4 => typed!(u32),
        8 => typed!(u64),
        16 => typed!(u128),
        _ => {
            for i in 0..n as isize {
                // SAFETY: the caller's contract covers sample i.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.offset(i * src_step),
                        dst.offset(i * dst_step),
                        item,
                    )
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::url_path;

    #[test]
    fn a_file_url_names_its_drive_on_windows() {
        assert_eq!(url_path("/C:/data/a.h5", true), "C:/data/a.h5");
        assert_eq!(url_path("/C:/data/a.h5", false), "/C:/data/a.h5");
        assert_eq!(url_path("/data/a.h5", true), "/data/a.h5");
        assert_eq!(url_path("/data/a.h5", false), "/data/a.h5");
    }
}
