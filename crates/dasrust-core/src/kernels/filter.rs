//! A recursive filter of second-order sections run along an axis, as
//! scipy's `sosfilt` runs it (`Patch.pass_filter`), and forward and back
//! from scipy's start states over scipy's odd extension, as its
//! `sosfiltfilt` does. The sections and the start states are designed in
//! Python, by scipy, where dascore designs them; the engine runs the
//! recurrence only, each operation in scipy's order, so the results are
//! scipy's bit for bit. Float32 data run through float64 sections as scipy
//! runs them: extended in float32, filtered in float64, the result cast
//! back to float32 as dascore casts it.
//!
//! The recurrence waits on its own last result at every sample, so a lane
//! alone runs no faster than scipy's loop. The engine runs `LANES` lanes
//! side by side instead, their samples interleaved, so each step is one
//! vector operation over the lanes and no lane waits on another.

use ndarray::{ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, ArrayViewMutD, Axis};

use super::lanes::{Sample, in_blocks, laid};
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
    /// Whether the sections are float32, for float32 data only; float64
    /// sections run on either.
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

    /// Whether the sections run on data of `T`: float32 sections on
    /// float32 data only.
    pub fn runs_on<T: Sample>(&self) -> bool {
        !self.single || size_of::<T>() == 4
    }

    /// The lanes of `x` along `axis` filtered, laid out as scipy lays its
    /// result (the other axes in order, the filtered one innermost); None
    /// where a lane is not finite (scipy's to run) or does not fit.
    pub fn filtered<T: Sample>(&self, x: &ArrayViewD<'_, T>, axis: usize) -> Option<ArrayD<T>> {
        let axes: Vec<usize> = (0..x.ndim()).filter(|&a| a != axis).chain([axis]).collect();
        let mut out = laid(x.shape(), &axes);
        let ins: Vec<ArrayView1<'_, T>> = x.lanes(Axis(axis)).into_iter().collect();
        let mut outs: Vec<ArrayViewMut1<'_, T>> = out.lanes_mut(Axis(axis)).into_iter().collect();
        let fine = in_blocks(&mut outs, LANES, x.len(), |at, block| {
            let Some(buffer) = self.run(&ins[at..at + block.len()]) else {
                return false;
            };
            buffer.scatter(self.reach(), block);
            true
        });
        fine.then_some(out)
    }

    /// The lanes of `x` along `axis` filtered in place; false where one is
    /// not finite or does not fit, `x` then part written.
    pub fn filter_in_place<T: Sample>(&self, x: &mut ArrayViewMutD<'_, T>, axis: usize) -> bool {
        let len = x.len();
        let mut lanes: Vec<ArrayViewMut1<'_, T>> = x.lanes_mut(Axis(axis)).into_iter().collect();
        in_blocks(&mut lanes, LANES, len, |_, block| {
            let views: Vec<ArrayView1<'_, T>> = block.iter().map(|l| l.view()).collect();
            let Some(buffer) = self.run(&views) else {
                return false;
            };
            drop(views);
            buffer.scatter(self.reach(), block);
            true
        })
    }

    /// A block of lanes filtered, in float64 where the sections are and
    /// the data float32; None where a lane is not finite or does not fit,
    /// or the sections do not run on the data.
    fn run<T: Sample>(&self, lanes: &[ArrayView1<'_, T>]) -> Option<Buffer<T>> {
        if !self.runs_on::<T>() {
            return None;
        }
        if !self.single && size_of::<T>() == 4 {
            let mut buffer = vec![];
            return self
                .block(lanes, &mut buffer)
                .then_some(Buffer::Double(buffer));
        }
        let mut buffer = vec![];
        self.block(lanes, &mut buffer)
            .then_some(Buffer::Data(buffer))
    }

    /// A block of lanes extended in their float `T` and filtered in `C`
    /// into `buffer`, their samples interleaved (a sample of each lane in
    /// turn); false where a lane is not finite or does not fit.
    fn block<T: Sample, C: Sample>(
        &self,
        lanes: &[ArrayView1<'_, T>],
        buffer: &mut Vec<C>,
    ) -> bool {
        let n = lanes[0].len();
        if !self.fits(n) || !lanes.iter().all(|lane| finite(*lane)) {
            return false;
        }
        let edge = self.reach();
        let len = n + 2 * edge;
        buffer.resize(len * LANES, C::zero());
        let two = T::one() + T::one();
        let up = |v: T| C::narrow(v.wide());
        for (g, x) in lanes.iter().enumerate() {
            let (first, last) = (x[0], x[n - 1]);
            for j in 0..edge {
                buffer[j * LANES + g] = up(two * first - x[edge - j]);
                buffer[(edge + n + j) * LANES + g] = up(two * last - x[n - 2 - j]);
            }
            for (k, &v) in x.iter().enumerate() {
                buffer[(edge + k) * LANES + g] = up(v);
            }
        }
        let sections: Vec<[C; 5]> = (self.coefficients.iter())
            .map(|c| c.map(C::narrow))
            .collect();
        let start: Option<Vec<[C; 2]>> =
            (self.start.as_ref()).map(|s| s.iter().map(|z| z.map(C::narrow)).collect());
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
}

/// A block of lanes filtered, their samples interleaved: in the data's
/// float, or in float64.
enum Buffer<T> {
    Data(Vec<T>),
    Double(Vec<f64>),
}

impl<T: Sample> Buffer<T> {
    /// The lanes' filtered samples, past the `edge` of extension, written
    /// out in their float.
    fn scatter(&self, edge: usize, block: &mut [ArrayViewMut1<'_, T>]) {
        match self {
            Buffer::Data(buffer) => scattered(buffer, edge, block),
            Buffer::Double(buffer) => scattered(buffer, edge, block),
        }
    }
}

fn scattered<T: Sample, C: Sample>(buffer: &[C], edge: usize, block: &mut [ArrayViewMut1<'_, T>]) {
    for (g, lane) in block.iter_mut().enumerate() {
        for (k, o) in lane.iter_mut().enumerate() {
            *o = T::narrow(buffer[(edge + k) * LANES + g].wide());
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
        for row in buffer.as_chunks_mut::<LANES>().0 {
            step(sections, &mut state, row);
        }
        if start.is_some() {
            let last = row(buffer, buffer.len() - LANES);
            let mut state = states(sections.len(), start, last);
            for row in buffer.as_chunks_mut::<LANES>().0.iter_mut().rev() {
                step(sections, &mut state, row);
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
