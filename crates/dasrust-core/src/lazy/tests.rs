//! The model against numpy: composition gives the array numpy's own
//! operations give, ids do not depend on the path taken, and validation
//! refuses what does not tile the output.

use std::sync::Arc;

use super::block::{Block, Member};
use super::cases::{Case, Dense, MapHost, Rng, case, dt, evaluate, step};
use super::recipe::Recipe;
use super::source::{Constant, Layout, Memory, Region, Source, Stat};
use super::validate::validate;
use crate::error::Kind;
use crate::values::Num;

#[test]
fn composition_agrees_with_numpy() {
    for seed in 0..3_000 {
        let Case {
            recipe,
            dense,
            host,
        } = case(seed);
        let mut rng = Rng(seed ^ 0xa5a5);
        let (mut recipe, mut dense) = (recipe, dense);
        assert_eq!(
            evaluate(&recipe.block().unwrap(), &host),
            dense,
            "seed {seed}"
        );
        for depth in 0..1 + rng.below(5) {
            (recipe, dense) = step(&mut rng, &recipe, &dense);
            assert_eq!(recipe.shape(), dense.shape, "seed {seed} step {depth}");
            let block = recipe.block().unwrap();
            validate(&block).unwrap_or_else(|e| panic!("seed {seed} step {depth}: {e}"));
            let mut shown = evaluate(&block, &host);
            shown.shape = recipe.shape();
            assert_eq!(shown, dense, "seed {seed} step {depth}");
        }
    }
}

#[test]
fn ids_do_not_depend_on_the_path_taken() {
    for seed in 0..500 {
        let Case { recipe, .. } = case(seed);
        let shape = recipe.shape();
        let spans: Vec<(i64, i64)> = shape.iter().map(|&n| (0, n.min(2))).collect();
        let once = recipe.slice(&spans);
        let half: Vec<(i64, i64)> = shape.iter().map(|&n| (0, n.min(4))).collect();
        let twice = recipe.slice(&half).slice(&spans);
        assert_eq!(
            once.data_id().unwrap(),
            twice.data_id().unwrap(),
            "seed {seed}"
        );
        let order: Vec<i64> = (0..shape.len() as i64).rev().collect();
        let back = recipe.transpose(&order).unwrap().transpose(&order).unwrap();
        assert_eq!(
            back.data_id().unwrap(),
            recipe.data_id().unwrap(),
            "seed {seed}"
        );
    }
}

#[test]
fn validation_refuses_shapes_numpy_cannot_hold() {
    // dascore's `_validate` words: a negative length, or past a machine word
    let mut block = pair(0, 2, 2, 4);
    block.shape = vec![-1];
    assert_eq!(refusal(block), "A lazy array cannot have shape (-1,).");
    let huge = 1i64 << 60;
    let mut block = Block::empty(
        vec![huge, 4],
        dt("<i8"),
        Arc::from(vec![Source::Constant(Constant {
            value: Num::PyInt(1),
            dtype: dt("<i8"),
        })]),
        Arc::from(vec![]),
    );
    block.push(Member {
        source: 0,
        cast: None,
        out_start: vec![0, 0],
        out_stop: vec![huge, 4],
        src_axis: vec![0, 1],
        src_start: vec![0, 0],
        src_extent: vec![huge, 4],
    });
    assert_eq!(
        refusal(block),
        format!("A lazy array cannot have shape ({huge}, 4).")
    );
}

#[test]
fn members_and_chunks_say_when_they_are_none() {
    let none = Block::empty(vec![0], dt("<i8"), Arc::from(vec![]), Arc::from(vec![]));
    assert!(super::chunk::Chunk::of_block_whole(&none).is_empty());
    assert!(super::members::Members::of_parts(1, vec![], None, 0).is_empty());
    let Case { recipe, .. } = case(3);
    let members = recipe.members();
    assert!(!members.is_empty() && !members.parts()[0].chunk.is_empty());
}

#[test]
fn arrays_in_memory_stay_inside_their_buffer() {
    // a column of three float64s, its second axis read by no member
    let region: Arc<dyn Region> = Arc::new(vec![0u8; 24]);
    let memory = |shape: Vec<usize>, offset| {
        Memory::new(
            region.clone(),
            offset,
            shape,
            vec![8, 8],
            dt("<f8"),
            "".into(),
        )
    };
    let column = memory(vec![3, 1], 0).unwrap();
    assert!(column.region().as_any().is::<Vec<u8>>());
    let shown = format!("{column:?}");
    assert!(
        shown.starts_with("Memory { shape: [3, 1], strides: [8, 8]"),
        "{shown}"
    );
    let error = memory(vec![3, 1], 8).unwrap_err();
    assert_eq!(
        error.message(),
        "An array in memory falls outside the buffer it is read from."
    );
    let read = |memory: Memory| {
        let mut block = Block::empty(
            vec![3],
            dt("<f8"),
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
        block
    };
    validate(&read(column)).unwrap();
    let none = memory(vec![3, 0], 0).unwrap();
    assert_eq!(
        refusal(read(none)),
        "Some windows fall outside the source they read."
    );
}

fn refusal(block: Block) -> String {
    let error = validate(&block).expect_err("a refusal");
    assert_eq!(error.kind, Kind::Parameter);
    error.message()
}

/// Two constant members of a 1-d output of 4: `[a, b)` and `[c, d)`.
fn pair(a: i64, b: i64, c: i64, d: i64) -> Block {
    let constant = |v| {
        Source::Constant(Constant {
            value: Num::PyInt(v),
            dtype: dt("<i8"),
        })
    };
    let mut block = Block::empty(
        vec![4],
        dt("<i8"),
        Arc::from(vec![constant(1), constant(2)]),
        Arc::from(vec![]),
    );
    for (source, (start, stop)) in [(a, b), (c, d)].into_iter().enumerate() {
        block.push(Member {
            source: source as u32,
            cast: None,
            out_start: vec![start],
            out_stop: vec![stop],
            src_axis: vec![0],
            src_start: vec![0],
            src_extent: vec![stop - start],
        });
    }
    block
}

#[test]
fn validation_refuses_overlaps_and_holes() {
    assert_eq!(
        refusal(pair(0, 3, 2, 4)),
        "The members cover 5 of 4 samples, so they overlap."
    );
    assert_eq!(
        refusal(pair(0, 2, 3, 4)),
        "The members cover 3 of 4 samples, so they leave a hole, which must be a member."
    );
    assert_eq!(
        refusal(pair(2, 4, 0, 2)),
        "The members are not in canonical placement order."
    );
    assert_eq!(
        refusal(pair(0, 2, 3, 5)),
        "Some boxes are empty or fall outside an array of (4,)."
    );
    // Overlap and hole at once: the count matches, the boxes do not tile.
    let sources = pair(0, 1, 1, 4).sources;
    let mut padded = Block::empty(vec![2, 4], dt("<i8"), sources, Arc::from(vec![]));
    for (row, (a, b)) in [(0, (0, 2)), (0, (1, 3)), (1, (0, 4))] {
        padded.push(Member {
            source: 0,
            cast: None,
            out_start: vec![row, a],
            out_stop: vec![row + 1, b],
            src_axis: vec![0, 1],
            src_start: vec![0, 0],
            src_extent: vec![1, b - a],
        });
    }
    let mut empty_box = padded.clone();
    empty_box.push(Member {
        source: 0,
        cast: None,
        out_start: vec![1, 0],
        out_stop: vec![1, 0],
        src_axis: vec![0, 1],
        src_start: vec![0, 0],
        src_extent: vec![0, 0],
    });
    assert_eq!(
        refusal(padded),
        "Some members overlap, so the boxes do not tile the array."
    );
    assert_eq!(
        refusal(empty_box),
        "Some boxes are empty or fall outside an array of (2, 4)."
    );
}

#[test]
fn generated_tilings_refuse_a_moved_box() {
    for seed in 0..1_000 {
        let Case { recipe, .. } = case(seed);
        let block = recipe.block().unwrap();
        if block.len() < 2 {
            continue;
        }
        let mut rng = Rng(seed);
        let mut broken = block.clone();
        let m = rng.below(broken.len());
        let ndim = broken.ndim();
        let a = rng.below(ndim);
        // Grow one box by a sample where it can: it overlaps a neighbour or
        // leaves the output.
        broken.out_stop[m * ndim + a] += 1;
        if broken.src_axis[m * ndim + a] >= 0 {
            broken.src_extent[m * ndim + a] += 1;
        }
        let message = refusal(broken);
        assert!(
            message.contains("overlap") || message.contains("fall outside"),
            "seed {seed}: {message}"
        );
        let mut holed = block.clone();
        let dropped = rng.below(holed.len());
        holed = holed.take((0..holed.len()).filter(|&i| i != dropped));
        assert!(refusal(holed).contains("leave a hole"), "seed {seed}");
    }
}

#[test]
fn joins_refuse_what_does_not_line_up() {
    let Case { recipe, .. } = case(11);
    let other = recipe.expand(0);
    let error = super::join::concat(&[&recipe, &other], 0, None).unwrap_err();
    assert!(
        error.message().ends_with("dimensions cannot be combined."),
        "{}",
        error.message()
    );
    let error = super::join::concat(&[&recipe], 9, None).unwrap_err();
    assert!(
        error.message().starts_with("Axis 9 is outside"),
        "{}",
        error.message()
    );
    let wide = recipe.expand(0);
    let longer = super::join::concat(&[&wide, &wide], 1, None).unwrap();
    let error = super::join::concat(&[&wide, &longer], 0, None).unwrap_err();
    assert!(
        error.message().contains("cannot be joined on axis 0"),
        "{}",
        error.message()
    );
    let error = super::join::concat(&[], 0, None).unwrap_err();
    assert_eq!(error.message(), "At least one array is needed.");
}

#[test]
fn an_array_that_is_one_source_is_named_by_it() {
    // an array in memory given an id of its own; cast, it is another array
    let region: Arc<dyn Region> = Arc::new(vec![0u8; 24]);
    let memory = Memory::new(region, 0, vec![3, 1], vec![8, 8], dt("<f8"), "an id".into());
    let extent = vec![3, 1];
    let source = Source::Memory(memory.unwrap());
    let recipe = Recipe::of_source(source, extent.clone(), vec![0, 0], extent);
    assert_eq!(&*recipe.data_id().unwrap(), "an id");
    let cast = super::join::concat(&[&recipe], 0, Some(dt("<f4"))).unwrap();
    assert_ne!(&*cast.data_id().unwrap(), "an id");
}

#[test]
fn numpy_refusals_of_transpose_and_squeeze() {
    let Case { recipe, .. } = case(7);
    let ndim = recipe.ndim() as i64;
    let error = recipe.transpose(&vec![0; recipe.ndim() + 1]).unwrap_err();
    assert_eq!(
        (error.kind, error.message()),
        (Kind::Value, "axes don't match array".into())
    );
    let mut far: Vec<i64> = (0..ndim).collect();
    far[0] = ndim;
    let error = recipe.transpose(&far).unwrap_err();
    assert_eq!(error.kind, Kind::Axis);
    assert_eq!(
        error.message(),
        format!("axis {ndim} is out of bounds for array of dimension {ndim}")
    );
    let wide = recipe.expand(0);
    let error = wide.transpose(&vec![0; wide.ndim()]).unwrap_err();
    assert_eq!(error.message(), "repeated axis in transpose");
    let long = recipe.shape().iter().position(|&n| n != 1);
    if let Some(axis) = long {
        assert_eq!(recipe.squeeze(axis).unwrap_err().kind, Kind::Value);
    }
}

#[test]
fn squeezing_named_axes_as_numpy() {
    let mut named = 0;
    for seed in 0..500 {
        let Case { recipe, dense, .. } = case(seed);
        let shape = recipe.shape();
        let ndim = shape.len() as i64;
        let ones: Vec<usize> = (0..shape.len()).filter(|&a| shape[a] == 1).collect();
        let all = recipe.squeezed(None).unwrap();
        let mut expected = dense.clone();
        for &axis in ones.iter().rev() {
            expected = expected.squeeze(axis);
        }
        assert_eq!(all.shape(), expected.shape, "seed {seed}");
        if let Some(&axis) = ones.first() {
            named += 1;
            let one = recipe.squeezed(Some(&[axis as i64 - ndim])).unwrap();
            assert_eq!(one.shape(), dense.squeeze(axis).shape, "seed {seed}");
            let twice = recipe.squeezed(Some(&[axis as i64, axis as i64 - ndim]));
            let twice = twice.unwrap_err();
            let duplicate = "duplicate value in 'axis'";
            assert_eq!(
                (twice.kind, twice.message()),
                (Kind::Value, duplicate.into())
            );
        }
        let far = recipe.squeezed(Some(&[ndim])).unwrap_err();
        assert_eq!(far.kind, Kind::Axis, "seed {seed}");
        if let Some(axis) = shape.iter().position(|&n| n != 1) {
            let long = recipe.squeezed(Some(&[axis as i64])).unwrap_err();
            assert_eq!(long.kind, Kind::Value, "seed {seed}");
        }
    }
    assert!(named > 50, "{named} cases had an axis of length 1");
}

/// A long array of whole slabs laid along one axis, each read from a
/// source of its own of every kind, with the array numpy would hold; the
/// slabs alike in length where `uniform`.
fn stack(rng: &mut Rng, uniform: bool) -> (Recipe, Dense, MapHost, usize) {
    let ndim = 1 + rng.below(3);
    let axis = rng.below(ndim);
    let widths: Vec<i64> = (0..ndim).map(|_| rng.range(1, 4)).collect();
    let count = 17 + rng.below(40);
    let (mut sources, mut members, mut host) = (vec![], vec![], MapHost::default());
    let mut at = 0;
    let steady = rng.range(1, 4);
    for i in 0..count {
        let mut lengths = widths.clone();
        lengths[axis] = if uniform { steady } else { rng.range(1, 4) };
        let margin: Vec<i64> = (0..ndim).map(|_| rng.range(0, 2)).collect();
        let extent: Vec<i64> = lengths.iter().zip(&margin).map(|(n, m)| n + m).collect();
        let offset: Vec<i64> = margin.iter().map(|&m| rng.range(0, m + 1)).collect();
        let base = i as i64 * 10_000;
        let array = Dense::build(extent.clone(), |x| {
            base + x.iter().fold(0, |a, v| a * 10 + v)
        });
        let mut out_start = vec![0; ndim];
        out_start[axis] = at;
        let mut out_stop = widths.clone();
        out_stop[axis] = at + lengths[axis];
        at += lengths[axis];
        let (src_start, src_extent) = match rng.below(6) {
            0 => {
                sources.push(Source::Constant(Constant {
                    value: Num::PyInt(1_000_000 + i as i128),
                    dtype: dt("<i8"),
                }));
                (vec![0; ndim], lengths.clone())
            }
            1 => {
                sources.push(Source::Memory(super::cases::memory(&array, "<i8")));
                (offset, extent)
            }
            _ => {
                let path = format!("/data/run/file{i:03}.h5");
                host.arrays.insert(path.clone(), array);
                let mut stored = super::cases::stored(&path);
                stored.key = ["", "a", "b"][i % 3].into();
                if rng.below(2) == 0 {
                    stored.origin_id = format!("{:032x}", i * 7919).into();
                }
                if rng.below(2) == 0 {
                    stored.layout = Some(Layout {
                        offsets: vec![i as i64 * 64, i as i64 * 64 + 32],
                        chunk_rows: 1,
                    });
                }
                if rng.below(2) == 0 {
                    stored.stat = Some(Stat {
                        mtime_ns: i as i64,
                        size: 640,
                    });
                }
                sources.push(Source::Stored(stored));
                (offset, extent)
            }
        };
        members.push(Member {
            source: i as u32,
            cast: None,
            out_start,
            out_stop,
            src_axis: (0..ndim as i64).collect(),
            src_start,
            src_extent,
        });
    }
    let mut shape = widths;
    shape[axis] = at;
    let mut block = Block::empty(shape, dt("<i8"), Arc::from(sources), Arc::from(vec![]));
    for member in members {
        block.push(member);
    }
    let dense = evaluate(&block, &host);
    (Recipe::new(block), dense, host, axis)
}

/// A random window of `recipe` along `axis`, and the same of `dense`.
fn window(rng: &mut Rng, recipe: &Recipe, dense: &Dense, axis: usize) -> (Recipe, Dense) {
    let shape = recipe.shape();
    let a = rng.range(0, shape[axis] + 1);
    let z = rng.range(a, shape[axis] + 1);
    let mut spans: Vec<(i64, i64)> = shape[..axis].iter().map(|&n| (0, n)).collect();
    spans.push((a, z));
    (recipe.slice(&spans), dense.slice(&spans))
}

fn agrees(recipe: &Recipe, dense: &Dense, host: &MapHost, what: &str) {
    assert_eq!(recipe.shape(), dense.shape, "{what}");
    let block = recipe.block().unwrap();
    validate(&block).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert_eq!(&evaluate(&block, host), dense, "{what}");
}

#[test]
fn long_stacks_agree_with_numpy() {
    for seed in 0..300 {
        let mut rng = Rng(seed);
        let (mut recipe, mut dense, host, axis) = stack(&mut rng, seed % 3 == 0);
        agrees(&recipe, &dense, &host, &format!("seed {seed}"));
        for depth in 0..4 {
            (recipe, dense) = window(&mut rng, &recipe, &dense, axis);
            agrees(&recipe, &dense, &host, &format!("seed {seed} step {depth}"));
        }
    }
}

#[test]
fn stored_sources_hold_few_bytes_a_member() {
    let count = 5_000;
    let sources: Vec<Source> = (0..count)
        .map(|i| {
            let mut stored = super::cases::stored(&format!("/data/run/file{i:05}.h5"));
            stored.origin_id = format!("{:032x}", i * 7919).into();
            Source::Stored(stored)
        })
        .collect();
    let mut block = Block::empty(
        vec![3, 10 * count as i64],
        dt("<i8"),
        Arc::from(sources),
        Arc::from(vec![]),
    );
    for i in 0..count as i64 {
        block.push(Member {
            source: i as u32,
            cast: None,
            out_start: vec![0, 10 * i],
            out_stop: vec![3, 10 * i + 10],
            src_axis: vec![0, 1],
            src_start: vec![0, 0],
            src_extent: vec![3, 10],
        });
    }
    let recipe = Recipe::new(block);
    // the path after its shared root and the id's 16 bytes; placement none
    let each = recipe.heap_bytes() / count;
    assert!(each <= 26, "{each} bytes a member");
    let first = recipe.slice(&[(0, 3), (0, 10)]).block().unwrap();
    let Source::Stored(stored) = first.source_of(0) else {
        panic!("a stored member")
    };
    assert_eq!(&*stored.path, "/data/run/file00000.h5");
    assert_eq!(&*stored.origin_id, "00000000000000000000000000000000");
}

#[test]
fn joins_of_long_stacks_share_chunks_and_agree_with_numpy() {
    let mut shared_joins = 0;
    for seed in 0..300 {
        let mut rng = Rng(seed);
        let (mut recipe, mut dense, host, axis) = stack(&mut rng, seed % 3 == 0);
        agrees(&recipe, &dense, &host, &format!("seed {seed}"));
        for depth in 0..6 {
            let what = format!("seed {seed} step {depth}");
            if rng.below(3) == 0 {
                (recipe, dense) = window(&mut rng, &recipe, &dense, axis);
            } else {
                let pieces: Vec<(Recipe, Dense)> = (0..2 + rng.below(2))
                    .map(|_| window(&mut rng, &recipe, &dense, axis))
                    .collect();
                let refs: Vec<&Recipe> = pieces.iter().map(|p| &p.0).collect();
                let shared = super::join::concat(&refs, axis as i64, None).unwrap();
                let mut shape = recipe.shape();
                shape[axis] = refs.iter().map(|r| r.shape()[axis]).sum();
                let copied = super::join::copied(&refs, axis, shape, dt("<i8")).unwrap();
                assert_eq!(
                    shared.data_id().unwrap(),
                    copied.data_id().unwrap(),
                    "{what}"
                );
                shared_joins += (recipe.chunks_shared(&shared) > 0) as usize;
                dense = pieces[1..]
                    .iter()
                    .fold(pieces[0].1.clone(), |d, p| d.concat(&p.1, axis));
                recipe = shared;
            }
            agrees(&recipe, &dense, &host, &what);
        }
    }
    assert!(shared_joins > 100, "{shared_joins} joins shared chunks");
}

#[test]
fn joining_halves_copies_no_member() {
    let mut rng = Rng(3);
    let (recipe, dense, host, axis) = loop {
        let made = stack(&mut rng, true);
        if made.0.touched() >= 40 {
            break made;
        }
    };
    let n = recipe.shape()[axis];
    let mut spans: Vec<(i64, i64)> = recipe.shape()[..axis].iter().map(|&n| (0, n)).collect();
    spans.push((0, n / 2 + 1));
    let low = recipe.slice(&spans);
    spans[axis] = (n / 2 + 1, n);
    let high = recipe.slice(&spans);
    let joined = super::join::concat(&[&low, &high], axis as i64, None).unwrap();
    // the halves are two parts of the whole array's one chunk
    assert_eq!(recipe.chunks_shared(&joined), 2);
    agrees(&joined, &dense, &host, "halves");
    assert_eq!(joined.data_id().unwrap(), recipe.data_id().unwrap());
}

#[test]
fn searches_find_what_a_scan_finds() {
    use super::members::Edge;
    let mut checked = 0;
    for seed in 0..200 {
        let mut rng = Rng(seed);
        let (recipe, dense, _, axis) = stack(&mut rng, seed % 2 == 0);
        // joined windows, so parts are moved and clipped
        let pieces: Vec<(Recipe, Dense)> = (0..3)
            .map(|_| window(&mut rng, &recipe, &dense, axis))
            .collect();
        let refs: Vec<&Recipe> = pieces.iter().map(|p| &p.0).collect();
        for array in [
            recipe.slice(&[]),
            super::join::concat(&refs, axis as i64, None).unwrap(),
        ] {
            let members = array.members();
            let n = members.len();
            let length = array.shape()[axis];
            for _ in 0..20 {
                let x = rng.range(-1, length + 2);
                let (low, high) = (rng.below(n + 1), n);
                let low = low.min(high);
                for edge in [Edge::Start, Edge::Stop] {
                    let scan = (low..high)
                        .find(|&m| {
                            let (start, stop) = members.bounds(m, axis);
                            match edge {
                                Edge::Start => start >= x,
                                Edge::Stop => stop > x,
                            }
                        })
                        .unwrap_or(high);
                    assert_eq!(
                        members.first_past(axis, (low, high), edge, x),
                        scan,
                        "seed {seed}"
                    );
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 10_000);
}

#[test]
fn joins_of_windows_near_the_end_of_i64() {
    // a constant of i64::MAX samples, its long head joined to a short one
    let big = i64::MAX;
    let constant = Source::Constant(Constant {
        value: Num::PyInt(7),
        dtype: dt("|u1"),
    });
    let whole = Recipe::of_source(constant, vec![big], vec![0], vec![big]);
    let (head, short) = (whole.slice(&[(0, big - 1000)]), whole.slice(&[(0, 100)]));
    let joined = super::join::concat(&[&head, &short], 0, None).unwrap();
    let tail = joined.slice(&[(big - 1050, big - 900)]);
    let block = tail.block().unwrap();
    validate(&block).unwrap();
    let covered: i64 = (0..block.len())
        .map(|m| block.out_stop(m)[0] - block.out_start(m)[0])
        .sum();
    assert_eq!(covered, 150);
    assert!(tail.data_id().is_ok());
}
