//! The phase-shift transform of a line of traces (Park, Miller and Xia
//! 1998, doi:10.1190/1.1820161), dascore's `dispersion_phase_shift`: each
//! trace's spectrum, of its phase alone, turned back by the time a wave of
//! some velocity takes to its place, and the size of their mean. Near one
//! where the traces hold a wave of that velocity, whatever its shape.
//!
//! The traces are turned from one frequency to the next by a product, and
//! anew every few, so the turns stay within a few roundings of exact ones;
//! turning them one way or the other takes the same four sums.

use std::f64::consts::TAU;
use std::ops::Range;

use ndarray::{ArrayD, ArrayViewD, IxDyn};
use realfft::RealFftPlanner;

use super::lanes::{Sample, laid, slices_into, staged};
use crate::pool;

/// Traces turned together: few enough for the turns and a frequency of
/// their spectra to stay in a processor's first cache.
const BLOCK: usize = 256;

/// Frequencies after which the turns are made anew.
const ANEW: usize = 64;

/// The size of a frequency that is only the rounding of its transform, at
/// most, over the sum of the samples' sizes: at most 3.8 `EPSILON` measured,
/// of constant traces of many lengths.
const ROUNDING: f64 = 16.0 * f64::EPSILON;

/// Sums taken side by side, as vector code has them.
const SIDE: usize = 8;

/// The way along the places a wave travels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Direction {
    #[default]
    Increasing,
    Decreasing,
    /// The mean of the images of either way.
    Both,
}

/// The transform of the lines of traces of an array: a trace a place along
/// `line`, its samples along `axis`.
#[derive(Clone, Debug, PartialEq)]
pub struct PhaseShift {
    pub axis: usize,
    pub line: usize,
    pub places: Vec<f64>,
    pub velocities: Vec<f64>,
    /// The frequencies, as multiples of the one `apart` they lie, below half
    /// the rate of the samples.
    pub bins: Range<usize>,
    pub apart: f64,
    /// The samples in a period of the frequency `apart`: a longer trace is
    /// folded to them, a shorter one filled with zeros.
    pub length: usize,
    /// Whether each spectrum is divided by its size. A trace that is not
    /// finite then counts as zeros, and so does a frequency a trace does not
    /// hold, but for the rounding of its transform.
    pub phase_only: bool,
    pub direction: Direction,
}

impl PhaseShift {
    /// The shape it makes of data of `shape`: the other axes, the
    /// velocities and the frequencies.
    pub fn shape(&self, shape: &[usize]) -> Vec<usize> {
        let others = self.others(shape).map(|axis| shape[axis]);
        others
            .chain([self.velocities.len(), self.bins.len()])
            .collect()
    }

    /// The numbers it holds at once beside its image, at most: the spectra,
    /// and what makes them or the rows made of them.
    pub fn held(&self, shape: &[usize]) -> usize {
        let of = |lengths: &[usize]| lengths.iter().fold(1, |n: usize, l| n.saturating_mul(*l));
        let others: Vec<usize> = self.others(shape).map(|axis| shape[axis]).collect();
        let (images, bins) = (of(&others), self.bins.len());
        let traces = of(&[images, self.places.len()]);
        let spectra = of(&[2, bins, traces]);
        // a transform's plan, and each thread's buffers for it
        let threads = pool::planned_for(of(shape));
        let transforms = of(&[8, self.length, threads + 1]);
        let making = staged(traces, shape[self.axis], 2 * bins).saturating_add(transforms);
        let velocities = self.velocities.len();
        let threads = pool::planned_for(of(&[velocities, spectra]));
        let stacking = of(&[velocities + 4 * threads.min(velocities), images, bins]);
        spectra.saturating_add(making.max(stacking))
    }

    fn others(&self, shape: &[usize]) -> impl Iterator<Item = usize> {
        let (axis, line) = (self.axis, self.line);
        (0..shape.len()).filter(move |a| *a != axis && *a != line)
    }

    /// The image of each line of traces, in C order.
    pub fn of<T: Sample>(&self, x: &ArrayViewD<'_, T>) -> ArrayD<f64> {
        let shape = self.shape(x.shape());
        if x.is_empty() || shape.contains(&0) {
            return ArrayD::zeros(IxDyn(&shape));
        }
        let order: Vec<usize> = self
            .others(x.shape())
            .chain([self.line, self.axis])
            .collect();
        let spectra = self.spectra(&x.view().permuted_axes(IxDyn(&order)));
        let spectra = (spectra.as_slice_memory_order()).expect("a new array");
        let (bins, velocities) = (self.bins.len(), self.velocities.len());
        let images = spectra.len() / (2 * bins * self.places.len());
        let of = |v: usize| self.stacked(self.velocities[v], spectra, images);
        let rows: Vec<Vec<f64>> = match pool::splits(velocities * spectra.len()) {
            true => pool::each(velocities, of),
            false => (0..velocities).map(of).collect(),
        };
        let mut out = Vec::with_capacity(images * velocities * bins);
        for image in 0..images {
            for row in &rows {
                out.extend_from_slice(&row[image * bins..(image + 1) * bins]);
            }
        }
        ArrayD::from_shape_vec(IxDyn(&shape), out).expect("a row for each velocity")
    }

    /// The spectra of traces along the last axis, the line's beside it: in
    /// memory the real parts of each frequency's traces in turn, then the
    /// imaginary ones.
    fn spectra<T: Sample>(&self, x: &ArrayViewD<'_, T>) -> ArrayD<f64> {
        let (axis, bins) = (x.ndim() - 1, self.bins.len());
        let mut shape = x.shape().to_vec();
        shape[axis] = 2 * bins;
        let order: Vec<usize> = std::iter::once(axis).chain(0..axis).collect();
        let mut out = laid::<f64>(&shape, &order);
        let forward = RealFftPlanner::<f64>::new().plan_fft_forward(self.length);
        let init = || {
            let (input, spectrum) = (forward.make_input_vec(), forward.make_output_vec());
            (input, spectrum, forward.make_scratch_vec())
        };
        let of = |buffers: &mut (Vec<f64>, Vec<_>, Vec<_>), trace: &[T], out: &mut [f64]| {
            let (input, spectrum, scratch) = buffers;
            input.fill(0.0);
            let mut sizes = 0.0;
            for part in trace.chunks(self.length) {
                for (sum, v) in input.iter_mut().zip(part) {
                    *sum += v.wide();
                    sizes += v.wide().abs();
                }
            }
            let least = ROUNDING * sizes;
            (forward.process_with_scratch(input, spectrum, scratch)).expect("the lengths");
            let (re, im) = out.split_at_mut(bins);
            for ((re, im), c) in re.iter_mut().zip(im).zip(&spectrum[self.bins.clone()]) {
                let size = c.re.hypot(c.im);
                (*re, *im) = match self.phase_only {
                    true if size > least && size.is_finite() => (c.re / size, c.im / size),
                    true => (0.0, 0.0),
                    false => (c.re, c.im),
                };
            }
        };
        slices_into(x, &mut out, axis, init, of);
        out
    }

    /// The frequencies of each image at one velocity.
    fn stacked(&self, velocity: f64, spectra: &[f64], images: usize) -> Vec<f64> {
        let mut sums = vec![[0.0; 4]; images * self.bins.len()];
        for first in (0..self.places.len()).step_by(BLOCK) {
            self.add(velocity, spectra, first, &mut sums);
        }
        let n = self.places.len() as f64;
        // the parts of the sum of the spectra times cos + i sin, or cos - i sin
        let size = |[cr, si, sr, ci]: &[f64; 4]| match self.direction {
            Direction::Increasing => (cr - si).hypot(sr + ci) / n,
            Direction::Decreasing => (cr + si).hypot(ci - sr) / n,
            Direction::Both => ((cr - si).hypot(sr + ci) + (cr + si).hypot(ci - sr)) / (2.0 * n),
        };
        sums.iter().map(size).collect()
    }

    /// Add a block of the traces, from `first`, to the sums of each image's
    /// frequencies; in the processor's wider vectors where it has them.
    fn add(&self, velocity: f64, spectra: &[f64], first: usize, sums: &mut [[f64; 4]]) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            /// `run` compiled for AVX2.
            #[target_feature(enable = "avx2")]
            fn wide(op: &PhaseShift, v: f64, x: &[f64], first: usize, sums: &mut [[f64; 4]]) {
                run(op, v, x, first, sums)
            }
            // SAFETY: the processor has AVX2.
            return unsafe { wide(self, velocity, spectra, first, sums) };
        }
        #[inline(always)]
        fn run(op: &PhaseShift, v: f64, spectra: &[f64], first: usize, sums: &mut [[f64; 4]]) {
            let (channels, bins) = (op.places.len(), op.bins.len());
            let block = first..channels.min(first + BLOCK);
            // from the first, as far places have many cycles to round
            let origin = op.places[0];
            let places = &op.places[block.clone()];
            let row = spectra.len() / (2 * bins);
            let (re, im) = spectra.split_at(bins * row);
            let turns = |bin: usize| -> (Vec<f64>, Vec<f64>) {
                let frequency = bin as f64 * op.apart;
                let turned = places.iter().map(|place| {
                    let cycles = frequency * (place - origin) / v;
                    (TAU * (cycles - cycles.round())).sin_cos()
                });
                turned.map(|(sin, cos)| (cos, sin)).unzip()
            };
            let (step_cos, step_sin) = turns(1);
            let (mut cos, mut sin) = (vec![], vec![]);
            for (at, bin) in op.bins.clone().enumerate() {
                if at % ANEW == 0 {
                    (cos, sin) = turns(bin);
                } else {
                    let steps = step_cos.iter().zip(&step_sin);
                    for ((c, s), (dc, ds)) in cos.iter_mut().zip(&mut sin).zip(steps) {
                        (*c, *s) = (*c * dc - *s * ds, *s * dc + *c * ds);
                    }
                }
                for image in 0..row / channels {
                    let from = at * row + image * channels;
                    let traces = from + block.start..from + block.end;
                    let made = products(&cos, &sin, &re[traces.clone()], &im[traces]);
                    let sums = &mut sums[image * bins + at];
                    for (sum, made) in sums.iter_mut().zip(made) {
                        *sum += made;
                    }
                }
            }
        }
        run(self, velocity, spectra, first, sums)
    }
}

/// The sums of cos re, sin im, sin re and cos im over a block of traces.
#[inline(always)]
fn products(cos: &[f64], sin: &[f64], re: &[f64], im: &[f64]) -> [f64; 4] {
    let n = cos.len();
    let (sin, re, im) = (&sin[..n], &re[..n], &im[..n]);
    let mut sums = [[0.0; SIDE]; 4];
    let mut add = |k: usize, at: usize| {
        sums[0][k] += cos[at] * re[at];
        sums[1][k] += sin[at] * im[at];
        sums[2][k] += sin[at] * re[at];
        sums[3][k] += cos[at] * im[at];
    };
    let whole = n - n % SIDE;
    for first in (0..whole).step_by(SIDE) {
        for k in 0..SIDE {
            add(k, first + k);
        }
    }
    for at in whole..n {
        add(at - whole, at);
    }
    sums.map(|side| side.iter().sum())
}

#[cfg(test)]
mod tests {
    use super::*;
    use realfft::num_complex::Complex;

    /// Traces of noise in two images, the samples not last.
    fn noise(shape: [usize; 3]) -> ArrayD<f64> {
        let mut state = 7u64;
        ArrayD::from_shape_simple_fn(IxDyn(&shape), || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / f64::from(1u32 << 31) - 0.5
        })
    }

    fn op(channels: usize, length: usize) -> PhaseShift {
        PhaseShift {
            axis: 0,
            line: 2,
            places: (0..channels)
                .map(|k| (k * k % 97) as f64 * 1.7 - 20.0)
                .collect(),
            velocities: vec![90.0, 200.0, 1234.5],
            bins: 3..length / 2 + 1,
            apart: 0.25,
            length,
            phase_only: false,
            direction: Direction::Increasing,
        }
    }

    /// The images by their definition, one sum at a time.
    fn summed(op: &PhaseShift, x: &ArrayD<f64>) -> ArrayD<f64> {
        let [n, images, channels] = *x.shape() else {
            panic!()
        };
        let mut out = ArrayD::zeros(IxDyn(&op.shape(x.shape())));
        let size = |image: usize, velocity: f64, bin: usize| {
            let mut sum = Complex::new(0.0, 0.0);
            for channel in 0..channels {
                let turned = |cycles: f64| Complex::from_polar(1.0, TAU * cycles.rem_euclid(1.0));
                let mut spectrum = Complex::new(0.0, 0.0);
                for k in 0..n {
                    let cycles = (bin * k % op.length) as f64 / op.length as f64;
                    spectrum += x[[k, image, channel]] * turned(-cycles);
                }
                if op.phase_only {
                    spectrum /= spectrum.norm();
                }
                sum += turned(bin as f64 * op.apart * op.places[channel] / velocity) * spectrum;
            }
            sum.norm() / channels as f64
        };
        for image in 0..images {
            for (v, &velocity) in op.velocities.iter().enumerate() {
                for (at, bin) in op.bins.clone().enumerate() {
                    out[[image, v, at]] = size(image, velocity, bin);
                }
            }
        }
        out
    }

    fn assert_close(got: &ArrayD<f64>, expected: &ArrayD<f64>) {
        assert_eq!(got.shape(), expected.shape());
        let largest = expected.iter().fold(0.0, |a: f64, b| a.max(*b));
        for (got, expected) in got.iter().zip(expected) {
            assert!((got - expected).abs() < 1e-13 * largest, "{got} {expected}");
        }
    }

    #[test]
    fn an_image_is_its_sum() {
        // a trace shorter than the transform, as long, and folded; a block
        // of the traces and more
        for (n, length, channels) in [(300, 400, 1), (31, 31, 13), (300, 140, BLOCK + 9)] {
            let x = noise([n, 2, channels]);
            for phase_only in [false, true] {
                let op = PhaseShift {
                    phase_only,
                    ..op(channels, length)
                };
                assert_close(&op.of(&x.view()), &summed(&op, &x));
            }
        }
    }

    #[test]
    fn either_way_and_both() {
        let (ahead, x) = (op(20, 64), noise([64, 2, 20]));
        let places = ahead.places.iter().map(|place| -place).collect();
        let turned = PhaseShift {
            places,
            ..ahead.clone()
        };
        let of = |direction| {
            let op = PhaseShift {
                direction,
                ..ahead.clone()
            };
            op.of(&x.view())
        };
        let back = turned.of(&x.view());
        assert_close(&of(Direction::Decreasing), &back);
        let mean = (ahead.of(&x.view()) + back) / 2.0;
        assert_close(&of(Direction::Both), &mean);
    }

    #[test]
    fn what_holds_no_phase_counts_as_zeros() {
        let mut x = noise([64, 2, 20]);
        let op = PhaseShift {
            phase_only: true,
            ..op(20, 64)
        };
        x[[5, 0, 3]] = f64::NAN;
        x[[5, 0, 4]] = f64::INFINITY;
        x.slice_mut(ndarray::s![.., 1, ..]).fill(0.0);
        let got = op.of(&x.view());
        assert!(got.iter().all(|v| v.is_finite()));
        assert!(got.slice(ndarray::s![1, .., ..]).iter().all(|v| *v == 0.0));
        let mut kept = x.clone();
        kept.slice_mut(ndarray::s![.., 0, 3..5]).fill(0.0);
        assert_close(&got, &op.of(&kept.view()));
    }

    #[test]
    fn a_frequency_no_trace_holds_counts_as_zero() {
        // lengths of small factors, of a large one, and folded
        for (n, length) in [(400, 400), (722, 722), (1009, 1009), (900, 300)] {
            let op = PhaseShift {
                phase_only: true,
                ..op(20, length)
            };
            let of = |make: fn(f64) -> f64| {
                let at = |ix: IxDyn| make(ix[0] as f64);
                op.of(&ArrayD::from_shape_fn(IxDyn(&[n, 2, 20]), at).view())
            };
            assert!(of(|_| 0.1).iter().all(|v| *v == 0.0), "{length}");
            // a small wave beside a large constant is still there
            let wave = of(|at| 1e6 + 1e-3 * (at * 0.7).sin());
            assert!(wave.iter().any(|v| *v > 0.1), "{length}");
        }
    }

    #[test]
    fn where_the_line_starts_does_not_matter() {
        let near = PhaseShift {
            places: (0..20).map(|k| f64::from(k) * 2.0).collect(),
            ..op(20, 64)
        };
        let far = PhaseShift {
            places: near.places.iter().map(|place| place + 5e5).collect(),
            ..near.clone()
        };
        let x = noise([64, 2, 20]);
        assert_eq!(far.of(&x.view()), near.of(&x.view()));
    }

    #[test]
    fn one_thread_gives_every_bit() {
        let (op, x) = (op(300, 400), noise([400, 2, 300]));
        let here = pool::alone(|| op.of(&x.view()));
        let bits = |image: &ArrayD<f64>| image.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&op.of(&x.view())), bits(&here));
    }

    #[test]
    fn no_traces_no_image() {
        let x = noise([64, 2, 20]);
        let none = op(20, 64);
        let empty = x.slice(ndarray::s![.., 0..0, ..]).into_dyn();
        assert_eq!(none.of(&empty).shape(), [0, 3, 30]);
    }
}
