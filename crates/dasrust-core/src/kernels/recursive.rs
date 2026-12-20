//! Recursive filters run along an axis: each sample waits on the result of
//! the one before, so a lane alone runs no faster than a plain loop. The
//! engine runs lanes side by side, their samples interleaved, so each step
//! is one vector operation over them. The lanes are read, filtered and
//! written some rows at a time, which stay in the processor's nearest
//! cache; the results of the first pass lie where those of the second go,
//! unless these are of a narrower float.

use ndarray::{ArrayBase, ArrayView1, ArrayViewMut1, Data, Ix1};

use super::lanes::{Sample, in_blocks, width};

/// Lanes filtered side by side, where there are as many.
pub(super) const LANES: usize = 8;

/// Rows, a sample of each lane, filtered at a time.
const ROWS: usize = 64;

/// A recursive filter computed in `C`.
pub(super) trait Recurrence<C>: Sync {
    /// What the next row's results need of the rows before it.
    type State<const W: usize>;

    /// The state before a row of the samples `first`.
    fn state<const W: usize>(&self, first: [C; W]) -> Self::State<W>;

    /// The results of a row, in its place.
    fn step<const W: usize>(&self, state: &mut Self::State<W>, row: &mut [C; W]);
}

/// Each lane of `outs` filtered into it, from the lane of `ins` beside it
/// or, where there are none, from itself: once, or with the samples of odd
/// extension at each end that `back` gives forward and back. False where a
/// result is not finite, unless `any` may be, the lanes then part written.
pub(super) fn filtered<I, C, O, F>(
    filter: &F,
    back: Option<usize>,
    ins: Option<&[ArrayView1<'_, I>]>,
    outs: &mut [ArrayViewMut1<'_, O>],
    any: bool,
) -> bool
where
    I: Sample,
    C: Sample,
    O: Sample,
    F: Recurrence<C>,
{
    let samples = outs.iter().map(|out| out.len()).sum();
    in_blocks(outs, LANES, samples, |at, outs| {
        let ins = ins.map(|ins| &ins[at..at + outs.len()]);
        block(filter, back, ins, outs, any)
    })
}

/// `filtered` of one block of lanes, in the processor's wider vectors where
/// it has them.
fn block<I: Sample, C: Sample, O: Sample, F: Recurrence<C>>(
    filter: &F,
    back: Option<usize>,
    ins: Option<&[ArrayView1<'_, I>]>,
    outs: &mut [ArrayViewMut1<'_, O>],
    any: bool,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        /// `run` compiled for AVX2.
        #[target_feature(enable = "avx2")]
        fn avx2<I: Sample, C: Sample, O: Sample, F: Recurrence<C>>(
            filter: &F,
            back: Option<usize>,
            ins: Option<&[ArrayView1<'_, I>]>,
            outs: &mut [ArrayViewMut1<'_, O>],
            any: bool,
        ) -> bool {
            run(filter, back, ins, outs, any)
        }
        // SAFETY: the processor has AVX2.
        return unsafe { avx2(filter, back, ins, outs, any) };
    }
    #[inline(always)]
    fn run<I: Sample, C: Sample, O: Sample, F: Recurrence<C>>(
        filter: &F,
        back: Option<usize>,
        ins: Option<&[ArrayView1<'_, I>]>,
        outs: &mut [ArrayViewMut1<'_, O>],
        any: bool,
    ) -> bool {
        match width(outs.len()) {
            1 => passes::<I, C, O, F, 1>(filter, back, ins, outs, any),
            2 => passes::<I, C, O, F, 2>(filter, back, ins, outs, any),
            4 => passes::<I, C, O, F, 4>(filter, back, ins, outs, any),
            _ => passes::<I, C, O, F, LANES>(filter, back, ins, outs, any),
        }
    }
    run(filter, back, ins, outs, any)
}

/// `block` over rows of `W` lanes.
#[inline(always)]
fn passes<I: Sample, C: Sample, O: Sample, F: Recurrence<C>, const W: usize>(
    filter: &F,
    back: Option<usize>,
    ins: Option<&[ArrayView1<'_, I>]>,
    outs: &mut [ArrayViewMut1<'_, O>],
    any: bool,
) -> bool {
    let n = outs[0].len();
    let chunks = || (0..n).step_by(ROWS);
    let (mut head, mut tail) = match (ins, back) {
        (_, None) => (vec![], vec![]),
        (Some(ins), Some(edge)) => extension::<_, C, W>(ins, edge),
        (None, Some(edge)) => extension(outs, edge),
    };
    // whether the results' place holds the first pass's
    let held = back.is_none() || size_of::<C>() == size_of::<O>();
    let mut line = vec![[C::zero(); W]; if held { n.min(ROWS) } else { n }];
    let rows = |at: usize| {
        let len = (n - at).min(ROWS);
        if held { 0..len } else { at..at + len }
    };
    let finite = |rows: &[[C; W]]| {
        let all = |all: bool, v: &C| all & v.is_finite();
        any || rows.as_flattened().iter().fold(true, all)
    };

    let mut state = filter.state(head.first().copied().unwrap_or([C::zero(); W]));
    for row in &mut head {
        filter.step(&mut state, row);
    }
    for at in chunks() {
        let rows = &mut line[rows(at)];
        match ins {
            Some(ins) => gather(ins, at, rows),
            None => gather(outs, at, rows),
        }
        for row in rows.iter_mut() {
            filter.step(&mut state, row);
        }
        if back.is_none() && !finite(rows) {
            return false;
        }
        if held {
            scatter(rows, outs, at);
        }
    }
    let Some(last) = tail.len().checked_sub(1) else {
        return true;
    };
    for row in &mut tail {
        filter.step(&mut state, row);
    }
    state = filter.state(tail[last]);
    for row in tail.iter_mut().rev() {
        filter.step(&mut state, row);
    }
    for at in chunks().rev() {
        let rows = &mut line[rows(at)];
        if held {
            gather(outs, at, rows);
        }
        for row in rows.iter_mut().rev() {
            filter.step(&mut state, row);
        }
        if !finite(rows) {
            return false;
        }
        scatter(rows, outs, at);
    }
    true
}

/// The rows of the lanes' odd extension at their starts and at their ends,
/// made in the lanes' own float.
fn extension<S, C: Sample, const W: usize>(
    lanes: &[ArrayBase<S, Ix1>],
    edge: usize,
) -> (Vec<[C; W]>, Vec<[C; W]>)
where
    S: Data<Elem: Sample>,
{
    let mut ends = (vec![[C::zero(); W]; edge], vec![[C::zero(); W]; edge]);
    let turned = |end: S::Elem, v: S::Elem| C::narrow((end + end - v).wide());
    for (g, x) in lanes.iter().enumerate() {
        let last = x.len() - 1;
        for k in 0..edge {
            ends.0[k][g] = turned(x[0], x[edge - k]);
            ends.1[k][g] = turned(x[last], x[last - 1 - k]);
        }
    }
    ends
}

/// The lanes' samples from `at` on, a row of them in turn.
#[inline(always)]
fn gather<S, C: Sample, const W: usize>(lanes: &[ArrayBase<S, Ix1>], at: usize, rows: &mut [[C; W]])
where
    S: Data<Elem: Sample>,
{
    if lanes.iter().all(|lane| lane.as_slice().is_some()) {
        for (g, lane) in lanes.iter().enumerate() {
            let lane = &lane.as_slice().expect("a contiguous lane")[at..];
            for (row, v) in rows.iter_mut().zip(lane) {
                row[g] = C::narrow(v.wide());
            }
        }
        return;
    }
    // lanes beside each other in memory, as those across the first axis
    for (k, row) in rows.iter_mut().enumerate() {
        for (v, lane) in row.iter_mut().zip(lanes) {
            *v = C::narrow(lane[at + k].wide());
        }
    }
}

/// Rows written to the lanes from `at` on, in the lanes' float.
#[inline(always)]
fn scatter<C: Sample, O: Sample, const W: usize>(
    rows: &[[C; W]],
    lanes: &mut [ArrayViewMut1<'_, O>],
    at: usize,
) {
    for (g, lane) in lanes.iter_mut().enumerate() {
        match lane.as_slice_mut() {
            Some(lane) => {
                for (row, v) in rows.iter().zip(&mut lane[at..]) {
                    *v = O::narrow(row[g].wide());
                }
            }
            None => {
                for (k, row) in rows.iter().enumerate() {
                    lane[at + k] = O::narrow(row[g].wide());
                }
            }
        }
    }
}
