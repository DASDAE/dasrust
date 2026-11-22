//! The model against numpy: composition gives the array numpy's own
//! operations give, ids do not depend on the path taken, and validation
//! refuses what does not tile the output.

use std::sync::Arc;

use super::block::{Block, Member};
use super::cases::{Case, Rng, case, dt, evaluate, step};
use super::source::{Constant, Source};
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
        assert_eq!(evaluate(&recipe.block(), &host), dense, "seed {seed}");
        for depth in 0..1 + rng.below(5) {
            (recipe, dense) = step(&mut rng, &recipe, &dense);
            assert_eq!(recipe.shape(), dense.shape, "seed {seed} step {depth}");
            let block = recipe.block();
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
        let block = recipe.block().into_owned();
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
    let longer = super::join::concat(&[&recipe, &recipe], 0, None).unwrap();
    if recipe.ndim() > 1 {
        let error = super::join::concat(&[&recipe, &longer], 1, None).unwrap_err();
        assert!(
            error.message().contains("cannot be joined on axis 1"),
            "{}",
            error.message()
        );
    }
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
    if ndim > 1 {
        let error = recipe.transpose(&vec![0; ndim as usize]).unwrap_err();
        assert_eq!(error.message(), "repeated axis in transpose");
    }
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
