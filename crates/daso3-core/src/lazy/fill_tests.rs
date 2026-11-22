//! Fills against the dense reference: every generated recipe and its views
//! fill as numpy would hold them, abutting windows read once, a changed
//! file is refused or read again, and large fills run on the pool.

use std::sync::Arc;

use super::block::{Block, Member};
use super::cases::{Case, Dense, MapHost, Rng, case, dt, evaluate, memory, step, stored};
use super::fill::{Dest, Host, Place, Strided, fill};
use super::jobs::Task;
use super::recipe::Recipe;
use super::source::{Memory, OnChange, Source, Stat};
use super::validate::validate;
use crate::coords::numeric::CoordDType;
use crate::error::{Error, Kind};
use crate::values::{DType, IntTy};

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

fn filled(recipe: &Recipe, host: &mut MapHost) -> Result<Dense, Error> {
    let shape = recipe.shape();
    let count: i64 = shape.iter().product();
    let mut values = vec![0i64; count as usize];
    let dest = unsafe { Dest::new(values.as_mut_ptr().cast(), values.len() * 8) };
    fill(recipe, &dest, host)?;
    Ok(Dense { shape, values })
}

#[test]
fn fills_agree_with_numpy() {
    for seed in 0..3_000 {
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
            let mut expected = evaluate(&recipe.block(), &host);
            expected.shape = recipe.shape();
            assert_eq!(got, expected, "seed {seed} step {depth}");
        }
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
    let dir = std::env::temp_dir().join(format!("daso3-lazy-{}", std::process::id()));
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
