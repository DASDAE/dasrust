//! A stepped read along one axis: the step-one box of an array the
//! samples lie in, and that box read a block at a time, each block's
//! samples taken with the step.

/// The rows `lo..hi` a slice's `count` samples from `start` by `step`
/// lie in, and where its first sample is among them.
pub fn bounding(start: i64, step: i64, count: i64) -> (i64, i64, i64) {
    if count <= 0 {
        return (0, 0, 0);
    }
    let last = start + (count - 1) * step;
    let (lo, hi) = (start.min(last), start.max(last) + 1);
    (lo, hi, start - lo)
}

/// One block of a stepped read: the output's samples `out`, the rows
/// `rows` they come from, and where the first of them is among those rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub out: (i64, i64),
    pub rows: (i64, i64),
    pub first: i64,
}

/// The blocks a read of `count` samples from `start` by `step` takes, at
/// most `per` samples each, in output order, made as they are asked for.
pub fn blocks(start: i64, step: i64, count: i64, per: i64) -> impl Iterator<Item = Block> {
    let per = per.max(1);
    (0..count.max(0)).step_by(per as usize).map(move |j0| {
        let j1 = (j0 + per).min(count);
        let (lo, hi, first) = bounding(start + j0 * step, step, j1 - j0);
        Block {
            out: (j0, j1),
            rows: (lo, hi),
            first,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The samples a slice takes, as Python counts them.
    fn taken(start: i64, step: i64, count: i64) -> Vec<i64> {
        (0..count).map(|k| start + k * step).collect()
    }

    #[test]
    fn blocks_take_the_samples_in_order() {
        for (start, step, count) in [(0, 10, 100), (995, -10, 100), (3, 7, 1), (9, -1, 10)] {
            for per in [1, 3, 7, 100, 1000] {
                let mut got = vec![];
                for b in blocks(start, step, count, per) {
                    assert!(b.out.1 - b.out.0 <= per);
                    // each block's rows are its own samples' box alone
                    let span = (b.out.1 - b.out.0 - 1) * step.abs() + 1;
                    assert_eq!(b.rows.1 - b.rows.0, span);
                    let rows: Vec<i64> = (b.rows.0..b.rows.1).collect();
                    let mut at = b.first;
                    for _ in b.out.0..b.out.1 {
                        got.push(rows[at as usize]);
                        at += step;
                    }
                }
                assert_eq!(
                    got,
                    taken(start, step, count),
                    "{start} {step} {count} {per}"
                );
            }
        }
    }

    #[test]
    fn the_box_holds_the_samples_alone() {
        assert_eq!(bounding(1000, 10, 100), (1000, 1991, 0));
        assert_eq!(bounding(1990, -10, 100), (1000, 1991, 990));
        assert_eq!(bounding(5, 3, 0), (0, 0, 0));
        assert_eq!(blocks(5, 3, 0, 4).count(), 0);
    }
}
