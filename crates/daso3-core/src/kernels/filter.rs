//! A recursive filter of second-order sections run along an axis, as
//! scipy's `sosfilt` runs it (`Patch.pass_filter`), and forward and back
//! from scipy's start states over scipy's odd extension, as its
//! `sosfiltfilt` does. The sections and the start states are designed in
//! Python, by scipy, where dascore designs them; the engine runs the
//! recurrence only, each operation in scipy's order, so the results are
//! scipy's bit for bit.
//!
//! The recurrence waits on its own last result at every sample, so a lane
//! alone runs no faster than scipy's loop. The engine runs `LANES` lanes
//! side by side instead, their samples interleaved, so each step is one
//! vector operation over the lanes and no lane waits on another.

use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::Relaxed;

use ndarray::{ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, ArrayViewMutD, Axis};

use super::lanes::{Sample, laid};
use super::ops::finite;

/// Lanes filtered side by side.
const LANES: usize = 8;

/// Second-order sections and how they are run.
#[derive(Clone, Debug, PartialEq)]
pub struct Sections {
    /// Each section's b0, b1, b2, a1 and a2; a0 is one.
    pub coefficients: Vec<[f64; 5]>,
    /// The start state of each section for a step of one (scipy's
    /// `sosfilt_zi`), run forward and back; None for one pass from rest.
    pub start: Option<Vec<[f64; 2]>>,
    /// The samples of odd extension at each end, forward and back.
    pub edge: usize,
    /// Whether the sections are float32, for float32 data.
    pub single: bool,
}

/// Each section's two states, a lane's beside each other lane's.
type States<T> = Vec<[[T; LANES]; 2]>;

impl Sections {
    /// Whether a lane of `n` samples is one these sections run on: forward
    /// and back, longer than its extension (scipy refuses others).
    pub fn fits(&self, n: usize) -> bool {
        n > 0 && (self.start.is_none() || n > self.edge)
    }

    /// The lanes of `x` along `axis` filtered, laid out as scipy lays its
    /// result (the other axes in order, the filtered one innermost); None
    /// where a lane is not finite (scipy's to run) or does not fit.
    pub fn filtered<T: Sample>(&self, x: &ArrayViewD<'_, T>, axis: usize) -> Option<ArrayD<T>> {
        let axes: Vec<usize> = (0..x.ndim()).filter(|&a| a != axis).chain([axis]).collect();
        let mut out = laid(x.shape(), &axes);
        let ins: Vec<ArrayView1<'_, T>> = x.lanes(Axis(axis)).into_iter().collect();
        let mut outs: Vec<ArrayViewMut1<'_, T>> = out.lanes_mut(Axis(axis)).into_iter().collect();
        let fine = self.blocks(&mut outs, x.len(), |block, at| {
            let mut buffer = vec![];
            if !self.block(&ins[at..at + block.len()], &mut buffer) {
                return false;
            }
            self.scatter(&buffer, block);
            true
        });
        fine.then_some(out)
    }

    /// The lanes of `x` along `axis` filtered in place; false where one is
    /// not finite or does not fit, `x` then part written.
    pub fn filter_in_place<T: Sample>(&self, x: &mut ArrayViewMutD<'_, T>, axis: usize) -> bool {
        let len = x.len();
        let mut lanes: Vec<ArrayViewMut1<'_, T>> = x.lanes_mut(Axis(axis)).into_iter().collect();
        self.blocks(&mut lanes, len, |block, _| {
            let views: Vec<ArrayView1<'_, T>> = block.iter().map(|l| l.view()).collect();
            let mut buffer = vec![];
            if !self.block(&views, &mut buffer) {
                return false;
            }
            drop(views);
            self.scatter(&buffer, block);
            true
        })
    }

    /// `f(block, first)` for each block of `LANES` lanes (the last maybe
    /// fewer) of an array of `len` samples, on the engine's pool once it
    /// is large; false where any gave false.
    fn blocks<T: Sample>(
        &self,
        lanes: &mut [ArrayViewMut1<'_, T>],
        len: usize,
        f: impl Fn(&mut [ArrayViewMut1<'_, T>], usize) -> bool + Sync + Send,
    ) -> bool {
        let declined = AtomicBool::new(false);
        let each = |(k, block): (usize, &mut [ArrayViewMut1<'_, T>])| {
            if !declined.load(Relaxed) && !f(block, k * LANES) {
                declined.store(true, Relaxed);
            }
        };
        #[cfg(not(target_family = "wasm"))]
        if crate::pool::splits(len) {
            use rayon::prelude::*;
            crate::pool::install(|| lanes.par_chunks_mut(LANES).enumerate().for_each(each));
            return !declined.into_inner();
        }
        let _ = len;
        lanes.chunks_mut(LANES).enumerate().for_each(each);
        !declined.into_inner()
    }

    /// A block of lanes extended and filtered into `buffer`, their samples
    /// interleaved (a sample of each lane in turn); false where a lane is
    /// not finite or does not fit.
    fn block<T: Sample>(&self, lanes: &[ArrayView1<'_, T>], buffer: &mut Vec<T>) -> bool {
        let n = lanes[0].len();
        if !self.fits(n) || !lanes.iter().all(|lane| finite(*lane)) {
            return false;
        }
        let edge = self.reach();
        let len = n + 2 * edge;
        buffer.resize(len * LANES, T::zero());
        let two = T::one() + T::one();
        for (g, x) in lanes.iter().enumerate() {
            let (first, last) = (x[0], x[n - 1]);
            for j in 0..edge {
                buffer[j * LANES + g] = two * first - x[edge - j];
                buffer[(edge + n + j) * LANES + g] = two * last - x[n - 2 - j];
            }
            for (k, &v) in x.iter().enumerate() {
                buffer[(edge + k) * LANES + g] = v;
            }
        }
        let sections: Vec<[T; 5]> = (self.coefficients.iter())
            .map(|c| c.map(T::narrow))
            .collect();
        let start: Option<Vec<[T; 2]>> =
            (self.start.as_ref()).map(|s| s.iter().map(|z| z.map(T::narrow)).collect());
        passes(&sections, start.as_deref(), buffer);
        true
    }

    /// The samples of odd extension at each end as run: none from rest.
    fn reach(&self) -> usize {
        match self.start {
            Some(_) => self.edge,
            None => 0,
        }
    }

    /// The lanes' filtered samples, past the extension, written out.
    fn scatter<T: Sample>(&self, buffer: &[T], block: &mut [ArrayViewMut1<'_, T>]) {
        let edge = self.reach();
        for (g, lane) in block.iter_mut().enumerate() {
            for (k, o) in lane.iter_mut().enumerate() {
                *o = buffer[(edge + k) * LANES + g];
            }
        }
    }
}

/// The interleaved lanes run forward, from each section's start state
/// times each lane's first sample, then, where there is a start, back from
/// it times each lane's last result; from rest, once forward. In the
/// processor's wider vectors where it has them.
fn passes<T: Sample>(sections: &[[T; 5]], start: Option<&[[T; 2]]>, buffer: &mut [T]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        /// `run` compiled for AVX2.
        #[target_feature(enable = "avx2")]
        fn wide<T: Sample>(sections: &[[T; 5]], start: Option<&[[T; 2]]>, buffer: &mut [T]) {
            run(sections, start, buffer);
        }
        // SAFETY: the processor has AVX2.
        return unsafe { wide(sections, start, buffer) };
    }
    #[inline(always)]
    fn run<T: Sample>(sections: &[[T; 5]], start: Option<&[[T; 2]]>, buffer: &mut [T]) {
        let row = |buffer: &[T], at: usize| -> [T; LANES] {
            buffer[at..at + LANES].try_into().expect("a row")
        };
        let mut state = states(sections.len(), start, row(buffer, 0));
        for row in buffer.chunks_exact_mut(LANES) {
            step(sections, &mut state, row.try_into().expect("a row"));
        }
        if start.is_some() {
            let last = row(buffer, buffer.len() - LANES);
            let mut state = states(sections.len(), start, last);
            for row in buffer.chunks_exact_mut(LANES).rev() {
                step(sections, &mut state, row.try_into().expect("a row"));
            }
        }
    }
    run(sections, start, buffer);
}

/// Each section's states: its start state times each lane's sample `at`,
/// or rest.
fn states<T: Sample>(n: usize, start: Option<&[[T; 2]]>, at: [T; LANES]) -> States<T> {
    match start {
        Some(start) => (start.iter())
            .map(|z| [at.map(|v| z[0] * v), at.map(|v| z[1] * v)])
            .collect(),
        None => vec![[[T::zero(); LANES]; 2]; n],
    }
}

/// A sample of each lane through every section in turn (transposed direct
/// form II), each operation in scipy's order.
#[inline(always)]
fn step<T: Sample>(sections: &[[T; 5]], state: &mut States<T>, row: &mut [T; LANES]) {
    let mut current = *row;
    for (c, [z0, z1]) in sections.iter().zip(state.iter_mut()) {
        let mut made = [T::zero(); LANES];
        for g in 0..LANES {
            made[g] = c[0] * current[g] + z0[g];
            z0[g] = c[1] * current[g] - c[3] * made[g] + z1[g];
            z1[g] = c[2] * current[g] - c[4] * made[g];
        }
        current = made;
    }
    *row = current;
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, IxDyn};

    fn filtered(sections: &Sections, rows: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
        let n = rows[0].len();
        let flat: Vec<f64> = rows.concat();
        let x = Array2::from_shape_vec((flat.len() / n, n), flat).unwrap();
        let out = sections.filtered(&x.view().into_dyn(), 1).unwrap();
        (out.outer_iter())
            .map(|r| r.iter().copied().collect())
            .collect()
    }

    #[test]
    fn one_section_from_rest_is_its_difference_equation() {
        // y[n] = 0.5 x[n] + 0.25 y[n-1], lanes beyond a block too
        let sections = Sections {
            coefficients: vec![[0.5, 0.0, 0.0, -0.25, 0.0]],
            start: None,
            edge: 0,
            single: false,
        };
        let out = filtered(&sections, vec![vec![1.0, 0.0, 0.0]; LANES + 3]);
        assert!(out.iter().all(|r| r == &[0.5, 0.125, 0.03125]));
    }

    #[test]
    fn forward_and_back_keeps_a_constant() {
        // a lowpass from its steady state passes a constant unchanged
        let sections = Sections {
            coefficients: vec![[0.5, 0.0, 0.0, -0.5, 0.0]],
            start: Some(vec![[0.5, 0.0]]),
            edge: 3,
            single: false,
        };
        assert!(!sections.fits(3) && sections.fits(4));
        assert_eq!(filtered(&sections, vec![vec![2.0; 5]]), [[2.0; 5]]);
        let mut short = ArrayD::<f64>::zeros(IxDyn(&[2, 3]));
        assert!(!sections.filter_in_place(&mut short.view_mut(), 1));
    }
}
