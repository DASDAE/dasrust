//! Fills against the dense reference: every generated recipe and its views
//! fill as numpy would hold them, read by the host or natively, abutting
//! windows read once, plain arrays read in runs, a changed file is refused
//! or read again, and large fills run on the pool.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::block::{Block, Member, NEW_AXIS};
use super::cases::{Case, Dense, MapHost, Rng, case, dt, evaluate, memory, step, stored};
use super::fill::{Dest, Host, Place, Readers, Strided, fill, prepare};
use super::jobs::{RUN_BYTES, Task};
use super::recipe::Recipe;
use super::source::{Layout, Memory, OnChange, Source, Stat, Stored};
use super::validate::validate;
use crate::error::{Error, Kind};
use crate::values::{CoordDType, DType, IntTy};

impl Host for MapHost {
    fn read(&mut self, task: &Task<'_>, place: &mut Place<'_>) -> Result<(), Error> {
        for (i, read) in task.reads.iter().enumerate() {
            let Source::Stored(stored) = read.source else {
                return Err(Error::value("the host reads stored arrays only"));
            };
            self.reads += 1;
            let array = &self.arrays[&*stored.path];
            let window = array.slice(&read.windows);
            let shape: Vec<usize> = window.shape.iter().map(|&n| n as usize).collect();
            let strides: Vec<isize> = window.strides().iter().map(|&s| s as isize * 8).collect();
            // SAFETY: the window's values, which live through the call.
            let array = unsafe { Strided::new(window.values.as_ptr().cast(), &shape, &strides) };
            place(i, array)?;
        }
        Ok(())
    }
}

/// A native reader of stored arrays held by path, in their stored byte
/// order, declining some paths (after as many reads of them as given),
/// counting its reads and the largest, and noting where each was put.
#[derive(Default)]
struct MapReaders {
    arrays: HashMap<String, Dense>,
    declines: Vec<(String, usize)>,
    reads: AtomicUsize,
    largest: AtomicUsize,
    apart: bool,
    places: Mutex<Vec<usize>>,
}

impl Readers for MapReaders {
    fn claims(&self, stored: &Stored) -> bool {
        self.arrays.contains_key(&*stored.path)
    }

    fn read(&self, stored: &Stored, windows: &[(i64, i64)], _: &[i64], out: &mut [u8]) -> bool {
        if let Some((_, after)) = self.declines.iter().find(|(p, _)| **p == *stored.path) {
            if *after == 0 {
                return false;
            }
            let reads = self.reads.load(Ordering::Relaxed);
            if reads >= *after {
                return false;
            }
        }
        let window = self.arrays[&*stored.path].slice(windows);
        let bytes: Vec<u8> = match stored.dtype.big_endian {
            true => window.values.iter().flat_map(|v| v.to_be_bytes()).collect(),
            false => window.values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        out.copy_from_slice(&bytes);
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.largest.fetch_max(out.len(), Ordering::Relaxed);
        self.places.lock().unwrap().push(out.as_ptr() as usize);
        true
    }

    fn rows_apart(&self, _: &Stored) -> bool {
        self.apart
    }
}

fn filled(recipe: &Recipe, host: &mut MapHost) -> Result<Dense, Error> {
    let shape = recipe.shape();
    let count: i64 = shape.iter().product();
    let mut values = vec![0i64; count as usize];
    let dest = unsafe { Dest::new(values.as_mut_ptr().cast(), values.len() * 8) };
    fill(recipe, &dest, host)?;
    Ok(Dense { shape, values })
}

fn read_natively(
    recipe: &Recipe,
    host: &mut MapHost,
    readers: &MapReaders,
) -> Result<Dense, Error> {
    let shape = recipe.shape();
    let count: i64 = shape.iter().product();
    let mut values = vec![0i64; count as usize];
    let dest = unsafe { Dest::new(values.as_mut_ptr().cast(), values.len() * 8) };
    prepare(recipe)?.run_with(&dest, host, readers)?;
    Ok(Dense { shape, values })
}

#[test]
fn fills_agree_with_numpy() {
    let seeds = if cfg!(miri) { 8 } else { 3_000 };
    for seed in 0..seeds {
        let Case {
            recipe,
            dense,
            mut host,
        } = case(seed);
        let mut rng = Rng(seed ^ 0xa5a5);
        let (mut recipe, mut dense) = (recipe, dense);
        assert_eq!(filled(&recipe, &mut host).unwrap(), dense, "seed {seed}");
        for depth in 0..1 + rng.below(5) {
            (recipe, dense) = step(&mut rng, &recipe, &dense);
            let got = filled(&recipe, &mut host).unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
            assert_eq!(got, dense, "seed {seed} step {depth}");
            let mut expected = evaluate(&recipe.block().unwrap(), &host);
            expected.shape = recipe.shape();
            assert_eq!(got, expected, "seed {seed} step {depth}");
        }
    }
}

#[test]
fn native_reads_agree_with_numpy() {
    let seeds = if cfg!(miri) { 8 } else { 1_000 };
    for seed in 0..seeds {
        let Case {
            recipe,
            dense,
            mut host,
        } = case(seed);
        let mut rng = Rng(seed ^ 0x5a5a);
        // every third stored array declined, which the host then reads
        let declines = host.arrays.keys().filter(|_| rng.below(3) == 0);
        let declines = declines.map(|p| (p.clone(), 0));
        let readers = MapReaders {
            arrays: host.arrays.clone(),
            declines: declines.collect(),
            apart: seed % 2 == 0,
            ..MapReaders::default()
        };
        let (mut recipe, mut dense) = (recipe, dense);
        for depth in 0..1 + rng.below(4) {
            let got = read_natively(&recipe, &mut host, &readers);
            let got = got.unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
            assert_eq!(got, dense, "seed {seed} step {depth}");
            (recipe, dense) = step(&mut rng, &recipe, &dense);
        }
    }
}

#[test]
fn plain_arrays_are_read_in_runs() {
    // Two stored big-endian arrays of 1,200 rows by 150, transposed, an axis
    // inserted between, and laid end to end along the output's last axis:
    // past the size filled on the pool, converted to little-endian.
    let (rows, cols) = if cfg!(miri) { (120, 15) } else { (1_200, 150) };
    let arrays: Vec<Dense> = (0..2)
        .map(|k| Dense::build(vec![rows, cols], |i| k * 1_000_000 + i[0] * 1_000 + i[1]))
        .collect();
    let expected = arrays[0]
        .transpose(&[1, 0])
        .concat(&arrays[1].transpose(&[1, 0]), 1)
        .expand(1);
    let whole = (rows * cols * 8) as usize;
    let per = RUN_BYTES / (cols as usize * 8);
    let runs = (rows as usize).div_ceil(per);
    // (plain, reads of "b" before it declines): its first run read and the
    // rest declined, the host reads it whole
    for (plain, declines) in [(false, None), (true, None), (true, Some(runs + 1))] {
        let sources: Vec<Source> = ["a", "b"]
            .iter()
            .map(|path| {
                let mut source = stored(path);
                source.dtype = dt(">i8");
                source.layout = plain.then(|| Layout {
                    offsets: vec![0],
                    chunk_rows: rows,
                });
                Source::Stored(source)
            })
            .collect();
        let mut block = Block::empty(
            vec![cols, 1, 2 * rows],
            dt("<i8"),
            Arc::from(sources),
            Arc::from(vec![]),
        );
        for k in 0..2 {
            block.push(Member {
                source: k as u32,
                cast: None,
                out_start: vec![0, 0, k * rows],
                out_stop: vec![cols, 1, (k + 1) * rows],
                src_axis: vec![1, NEW_AXIS, 0],
                src_start: vec![0, 0, 0],
                src_extent: vec![cols, 0, rows],
            });
        }
        let readers = MapReaders {
            arrays: HashMap::from([
                ("a".into(), arrays[0].clone()),
                ("b".into(), arrays[1].clone()),
            ]),
            declines: declines.map(|n| ("b".into(), n)).into_iter().collect(),
            ..MapReaders::default()
        };
        let mut host = MapHost::default();
        host.arrays.insert("b".into(), arrays[1].clone());
        let got = read_natively(&Recipe::new(block), &mut host, &readers).unwrap();
        assert_eq!(got, expected, "plain {plain}, declines {declines:?}");
        let (reads, largest) = (readers.reads.into_inner(), readers.largest.into_inner());
        match (plain, declines) {
            (false, _) => assert_eq!((reads, largest, host.reads), (2, whole, 0)),
            (true, None) => {
                assert_eq!((reads, host.reads), (2 * runs, 0));
                assert!(largest <= RUN_BYTES);
            }
            (true, Some(_)) => assert_eq!((reads, host.reads), (runs + 1, 1)),
        }
    }
}

#[test]
fn a_run_is_read_into_its_place() {
    // A stored array of three rows, each a run, twice side by side: a row
    // lies in the output as it is read, and the array does not.
    let (rows, cols) = (3, RUN_BYTES as i64 / 8);
    let array = Dense::build(vec![rows, cols], |i| i[0] * cols + i[1]);
    let sources = Arc::from(vec![Source::Stored(stored("a"))]);
    let mut block = Block::empty(vec![rows, 2 * cols], dt("<i8"), sources, Arc::from(vec![]));
    for k in 0..2 {
        block.push(Member {
            source: 0,
            cast: None,
            out_start: vec![0, k * cols],
            out_stop: vec![rows, (k + 1) * cols],
            src_axis: vec![0, 1],
            src_start: vec![0, 0],
            src_extent: vec![rows, cols],
        });
    }
    let recipe = Recipe::new(block);
    let expected = Dense::build(vec![rows, 2 * cols], |i| i[0] * cols + i[1] % cols);
    for apart in [true, false] {
        let readers = MapReaders {
            arrays: HashMap::from([("a".into(), array.clone())]),
            apart,
            ..MapReaders::default()
        };
        let mut values = vec![0i64; expected.values.len()];
        let bytes = values.len() * 8;
        let output = values.as_mut_ptr() as usize..values.as_mut_ptr() as usize + bytes;
        let dest = unsafe { Dest::new(values.as_mut_ptr().cast(), bytes) };
        let checked = prepare(&recipe).unwrap();
        (checked.run_with(&dest, &mut MapHost::default(), &readers)).unwrap();
        assert_eq!(values, expected.values);
        let places = readers.places.into_inner().unwrap();
        assert!(places.len() >= if apart { 6 } else { 2 });
        assert!(places.iter().all(|at| output.contains(at) == apart));
    }
}

#[test]
fn coalescing_reads_abutting_windows_once() {
    // Four members of one stored array, laid end to end along axis 0.
    let array = Dense::build(vec![8, 3], |i| i[0] * 10 + i[1]);
    let mut host = MapHost::default();
    host.arrays.insert("f".into(), array.clone());
    let mut block = Block::empty(
        vec![8, 3],
        dt("<i8"),
        Arc::from(vec![Source::Stored(stored("f"))]),
        Arc::from(vec![]),
    );
    for k in 0..4 {
        block.push(Member {
            source: 0,
            cast: None,
            out_start: vec![2 * k, 0],
            out_stop: vec![2 * k + 2, 3],
            src_axis: vec![0, 1],
            src_start: vec![2 * k, 0],
            src_extent: vec![8, 3],
        });
    }
    let recipe = Recipe::new(block);
    assert_eq!(filled(&recipe, &mut host).unwrap(), array);
    assert_eq!(host.reads, 1);
    assert_eq!(
        filled(&recipe.slice(&[(1, 5)]), &mut host).unwrap(),
        array.slice(&[(1, 5)])
    );
    assert_eq!(host.reads, 2);
}

#[test]
fn a_changed_file_refuses_a_patch_and_rereads_a_row() {
    let dir = std::env::temp_dir().join(format!("dasrust-lazy-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("changed.bin");
    std::fs::write(&path, b"one").unwrap();
    let path_text = path.to_str().unwrap().to_string();
    let recipe_for = |on_change| {
        let mut source = stored(&path_text);
        source.on_change = on_change;
        source.stat = Some(Stat {
            mtime_ns: 0,
            size: 3,
        });
        let mut block = Block::empty(
            vec![2],
            dt("<i8"),
            Arc::from(vec![Source::Stored(source)]),
            Arc::from(vec![]),
        );
        block.push(Member {
            source: 0,
            cast: None,
            out_start: vec![0],
            out_stop: vec![2],
            src_axis: vec![0],
            src_start: vec![0],
            src_extent: vec![2],
        });
        Recipe::new(block)
    };
    let mut host = MapHost::default();
    host.arrays
        .insert(path_text.clone(), Dense::build(vec![2], |i| i[0]));
    match filled(&recipe_for(OnChange::Refuse), &mut host) {
        Err(e) => {
            assert_eq!(e.kind, Kind::Patch);
            assert!(e.message().contains("changed after the patch was read"));
        }
        other => panic!("expected a refusal, got {:?}", other.map(|d| d.values)),
    }
    assert_eq!(host.reads, 0);
    let read = filled(&recipe_for(OnChange::Reread), &mut host).unwrap();
    assert_eq!(read.values, vec![0, 1]);
    assert_eq!(host.reads, 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn each_source_of_a_file_is_checked_against_it() {
    // Two sources of one file, one stating its stat now and one an earlier
    // one: the patch the earlier one belongs to refuses, in either order.
    let dir = std::env::temp_dir().join(format!("dasrust-two-stats-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("two.bin");
    std::fs::write(&path, b"one").unwrap();
    let path_text = path.to_str().unwrap().to_string();
    let now = crate::lazy::source::stat_of(&path).unwrap();
    let old = Stat {
        mtime_ns: now.mtime_ns - 1,
        size: now.size,
    };
    let recipe_of = |stats: [Stat; 2]| {
        let sources: Vec<Source> = stats
            .iter()
            .map(|&stat| {
                let mut source = stored(&path_text);
                source.stat = Some(stat);
                Source::Stored(source)
            })
            .collect();
        let mut block = Block::empty(vec![2], dt("<i8"), Arc::from(sources), Arc::from(vec![]));
        for k in 0..2 {
            block.push(Member {
                source: k,
                cast: None,
                out_start: vec![k as i64],
                out_stop: vec![k as i64 + 1],
                src_axis: vec![0],
                src_start: vec![0],
                src_extent: vec![1],
            });
        }
        Recipe::new(block)
    };
    let mut host = MapHost::default();
    host.arrays
        .insert(path_text.clone(), Dense::build(vec![1], |i| i[0]));
    for stats in [[now, old], [old, now]] {
        match filled(&recipe_of(stats), &mut host) {
            Err(e) => assert_eq!(e.kind, Kind::Patch),
            other => panic!("expected a refusal, got {:?}", other.map(|d| d.values)),
        }
    }
    assert_eq!(
        filled(&recipe_of([now, now]), &mut host).unwrap().values,
        vec![0, 0]
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn rows_end_to_end_fill_as_rows_apart() {
    // a member's rows lying end to end in memory and in the output, copied
    // as one, and rows apart
    let (rows, width) = (9, 1_001);
    let dense = Dense::build(vec![rows, width], |i| i[0] * width + i[1]);
    for skip in [0, 3] {
        let mut block = Block::empty(
            vec![rows, width - skip],
            dt("<i8"),
            Arc::from(vec![Source::Memory(memory(&dense, "<i8"))]),
            Arc::from(vec![]),
        );
        block.push(Member {
            source: 0,
            cast: None,
            out_start: vec![0, 0],
            out_stop: vec![rows, width - skip],
            src_axis: vec![0, 1],
            src_start: vec![0, skip],
            src_extent: vec![rows, width],
        });
        let recipe = Recipe::new(block);
        let got = filled(&recipe, &mut MapHost::default()).unwrap();
        assert_eq!(got, dense.slice(&[(0, rows), (skip, width)]), "skip {skip}");
    }
}

#[test]
fn large_memory_fills_on_the_pool_as_inline() {
    // Big enough to be cut into pieces and filled on the pool.
    let n = 1 << 19;
    let dense = Dense::build(vec![n, 2], |i| i[0] * 3 + i[1]);
    let mut block = Block::empty(
        vec![2, n],
        dt("<i8"),
        Arc::from(vec![Source::Memory(memory(&dense, "<i4"))]),
        Arc::from(vec![]),
    );
    block.push(Member {
        source: 0,
        cast: None,
        out_start: vec![0, 0],
        out_stop: vec![2, n],
        src_axis: vec![1, 0],
        src_start: vec![0, 0],
        src_extent: vec![2, n],
    });
    let recipe = Recipe::new(block);
    let got = filled(&recipe, &mut MapHost::default()).unwrap();
    assert_eq!(got, dense.transpose(&[1, 0]));
}

#[test]
fn dtype_ints_hold_their_bytes() {
    // An int8 output from int16 memory wraps, as numpy's astype does.
    let source = Dense::build(vec![3], |i| [300, -129, 5][i[0] as usize]);
    let bytes: Vec<u8> = source
        .values
        .iter()
        .flat_map(|v| (*v as i16).to_le_bytes())
        .collect();
    let memory = Memory::new(Arc::new(bytes), 0, vec![3], vec![2], dt("<i2"), "".into()).unwrap();
    let mut block = Block::empty(
        vec![3],
        CoordDType::native(DType::Int(IntTy::I8)),
        Arc::from(vec![Source::Memory(memory)]),
        Arc::from(vec![]),
    );
    block.push(Member {
        source: 0,
        cast: None,
        out_start: vec![0],
        out_stop: vec![3],
        src_axis: vec![0],
        src_start: vec![0],
        src_extent: vec![3],
    });
    let mut out = [0i8; 3];
    let dest = unsafe { Dest::new(out.as_mut_ptr().cast(), 3) };
    fill(&Recipe::new(block), &dest, &mut MapHost::default()).unwrap();
    assert_eq!(out, [44, 127, 5]);
}

#[test]
fn memory_bounds_its_windows() {
    // One byte in memory, which a member claiming two must not reach.
    let memory = Memory::new(
        Arc::new(vec![7u8]),
        0,
        vec![1],
        vec![1],
        dt("|u1"),
        "".into(),
    );
    let memory = memory.unwrap();
    let mut block = Block::empty(
        vec![2],
        dt("|u1"),
        Arc::from(vec![Source::Memory(memory.clone())]),
        Arc::from(vec![]),
    );
    block.push(Member {
        source: 0,
        cast: None,
        out_start: vec![0],
        out_stop: vec![2],
        src_axis: vec![0],
        src_start: vec![0],
        src_extent: vec![2],
    });
    let mut out = [0u8; 2];
    let dest = unsafe { Dest::new(out.as_mut_ptr(), 2) };
    let error = fill(&Recipe::new(block), &dest, &mut MapHost::default()).unwrap_err();
    assert_eq!(
        error.message(),
        "Some windows fall outside the source they read."
    );
    let outside = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| memory.at(&[1])));
    assert!(outside.is_err(), "an index past the array is refused");
}

#[test]
fn windows_and_shapes_past_a_word_are_refused() {
    let memory = Memory::new(
        Arc::new(vec![7u8]),
        0,
        vec![1],
        vec![1],
        dt("|u1"),
        "".into(),
    );
    let sources: Arc<[Source]> = Arc::from(vec![Source::Memory(memory.unwrap())]);
    let mut far = Block::empty(vec![2], dt("|u1"), sources.clone(), Arc::from(vec![]));
    far.push(Member {
        source: 0,
        cast: None,
        out_start: vec![0],
        out_stop: vec![2],
        src_axis: vec![0],
        src_start: vec![i64::MAX],
        src_extent: vec![1],
    });
    assert!(validate(&far).is_err(), "a window's end past an i64");
    let huge = Block::empty(
        vec![(1 << 62) + 1, 4],
        dt("|u1"),
        sources,
        Arc::from(vec![]),
    );
    assert!(validate(&huge).is_err(), "a size past an i64");
}

/// A host that answers every task without placing anything.
struct SilentHost;

impl Host for SilentHost {
    fn read(&mut self, _: &Task<'_>, _: &mut Place<'_>) -> Result<(), Error> {
        Ok(())
    }
}

/// A fill of one stored array of two rows of three.
fn one_stored() -> super::fill::Prepared {
    let mut block = Block::empty(
        vec![2, 3],
        dt("<i8"),
        Arc::from(vec![Source::Stored(stored("f"))]),
        Arc::from(vec![]),
    );
    block.push(Member {
        source: 0,
        cast: None,
        out_start: vec![0, 0],
        out_stop: vec![2, 3],
        src_axis: vec![0, 1],
        src_start: vec![0, 0],
        src_extent: vec![2, 3],
    });
    prepare(&Recipe::new(block)).unwrap()
}

#[test]
fn a_host_placing_nothing_fails_the_fill() {
    let prepared = one_stored();
    let error = prepared
        .dense(&mut SilentHost, &super::fill::NoReaders)
        .unwrap_err();
    assert_eq!(error.kind, Kind::Value);
}

/// A host that places each window as an array of another shape, then
/// answers as though each place took.
struct IgnoringHost;

impl Host for IgnoringHost {
    fn read(&mut self, task: &Task<'_>, place: &mut Place<'_>) -> Result<(), Error> {
        let values = [0i64];
        for i in 0..task.reads.len() {
            // SAFETY: one value, which lives through the call.
            let array = unsafe { Strided::new(values.as_ptr().cast(), &[1], &[8]) };
            let _ = place(i, array);
        }
        Ok(())
    }
}

#[test]
fn a_host_ignoring_a_refused_place_fails_the_fill() {
    // the refused window was never written, so its samples are not handed out
    let prepared = one_stored();
    let filled = prepared.dense(&mut IgnoringHost, &super::fill::NoReaders);
    assert_eq!(filled.map(|_| ()).unwrap_err().kind, Kind::Value);
}

/// A host holding one stored array, C-ordered, which it hands back whole
/// as `given` shapes it, or places window by window.
struct WholeHost {
    buffer: arrow_buffer::Buffer,
    shape: Vec<usize>,
    given: Vec<usize>,
    wholes: usize,
    reads: usize,
}

impl WholeHost {
    fn new(shape: &[usize], given: &[usize]) -> WholeHost {
        let values: Vec<i64> = (0..shape.iter().product::<usize>() as i64).collect();
        WholeHost {
            buffer: arrow_buffer::Buffer::from_vec(values),
            shape: shape.to_vec(),
            given: given.to_vec(),
            wholes: 0,
            reads: 0,
        }
    }
}

impl Host for WholeHost {
    fn read(&mut self, task: &Task<'_>, place: &mut Place<'_>) -> Result<(), Error> {
        self.reads += 1;
        let strides: Vec<isize> = (0..self.shape.len())
            .map(|a| 8 * self.shape[a + 1..].iter().product::<usize>() as isize)
            .collect();
        for (i, read) in task.reads.iter().enumerate() {
            let lengths: Vec<usize> = read.windows.iter().map(|(a, z)| (z - a) as usize).collect();
            let at: isize = (read.windows.iter().zip(&strides))
                .map(|((a, _), s)| *a as isize * s)
                .sum();
            // SAFETY: the window lies inside the held array, alive meanwhile.
            let ptr = unsafe { self.buffer.as_ptr().offset(at) };
            place(i, unsafe { Strided::new(ptr, &lengths, &strides) })?;
        }
        Ok(())
    }

    fn whole(&mut self, _: &Task<'_>) -> Result<Option<crate::kernels::dense::Dense>, Error> {
        self.wholes += 1;
        let given = self.given.clone();
        let held = crate::kernels::dense::Dense::contiguous(self.buffer.clone(), given, 8);
        Ok(Some(held))
    }
}

/// One stored member of a (2, 3) output, reading its source's axes in
/// `order`.
fn one_member(order: [i64; 2]) -> Recipe {
    let mut block = Block::empty(
        vec![2, 3],
        dt("<i8"),
        Arc::from(vec![Source::Stored(stored("f"))]),
        Arc::from(vec![]),
    );
    block.push(Member {
        source: 0,
        cast: None,
        out_start: vec![0, 0],
        out_stop: vec![2, 3],
        src_axis: order.to_vec(),
        src_start: vec![0, 0],
        src_extent: vec![2, 3],
    });
    Recipe::new(block)
}

#[test]
fn a_member_filling_the_output_in_order_is_held_as_read() {
    let mut host = WholeHost::new(&[2, 3], &[2, 3]);
    let prepared = prepare(&one_member([0, 1])).unwrap();
    let dense = prepared.dense(&mut host, &super::fill::NoReaders).unwrap();
    assert_eq!((host.wholes, host.reads), (1, 0));
    assert_eq!(dense.shape(), vec![2, 3]);
    assert_eq!(dense.buffer().as_ptr(), host.buffer.as_ptr(), "not copied");
    // the member in another axis order is read and placed
    let mut host = WholeHost::new(&[3, 2], &[3, 2]);
    let prepared = prepare(&one_member([1, 0])).unwrap();
    let dense = prepared.dense(&mut host, &super::fill::NoReaders).unwrap();
    assert_eq!((host.wholes, host.reads), (0, 1));
    let values: &[i64] = dense.buffer().typed_data();
    assert_eq!(values, &[0, 2, 4, 1, 3, 5]);
}

#[test]
fn a_whole_array_of_another_shape_fails_the_fill() {
    for (shape, given) in [([2, 3], vec![3, 2]), ([6, 1], vec![2, 3, 1])] {
        let mut host = WholeHost::new(&shape, &given);
        let prepared = prepare(&one_member([0, 1])).unwrap();
        let error = (prepared.dense(&mut host, &super::fill::NoReaders)).unwrap_err();
        assert_eq!(error.kind, Kind::Value, "{given:?}");
    }
}

#[test]
fn an_output_of_no_samples_and_no_members_fills() {
    let block = Block::empty(vec![0, 3], dt("<i8"), Arc::from(vec![]), Arc::from(vec![]));
    let prepared = prepare(&Recipe::new(block)).unwrap();
    let mut host = WholeHost::new(&[0, 3], &[0, 3]);
    let dense = prepared.dense(&mut host, &super::fill::NoReaders).unwrap();
    assert_eq!(
        (dense.shape(), host.wholes, host.reads),
        (&[0, 3][..], 0, 0)
    );
}

#[test]
fn samples_of_odd_widths_copy_one_at_a_time() {
    // two rows of three "<U3" strings (12 bytes each), filled transposed:
    // the output's rows step through the source's columns
    let chars: Vec<u8> = (0..18u32).flat_map(u32::to_le_bytes).collect();
    let memory = Memory::new(
        Arc::new(chars),
        0,
        vec![2, 3],
        vec![36, 12],
        dt("<U3"),
        "".into(),
    );
    let source = Source::Memory(memory.unwrap());
    let recipe = Recipe::of_source(source, vec![2, 3], vec![0, 0], vec![2, 3]);
    let recipe = recipe.transpose(&[1, 0]).unwrap();
    let mut out = vec![0u32; 18];
    // SAFETY: `out` holds the 3x2 strings, aligned for their characters.
    let dest = unsafe { Dest::new(out.as_mut_ptr().cast(), 72) };
    let prepared = prepare(&recipe).unwrap();
    assert!(prepared.run_alone(&dest, &super::fill::NoReaders).unwrap());
    let string = |k: u32| 3 * k..3 * k + 3;
    let expected: Vec<u32> = [0, 3, 1, 4, 2, 5].into_iter().flat_map(string).collect();
    assert_eq!(out, expected);
}
