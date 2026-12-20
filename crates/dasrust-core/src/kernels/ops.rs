//! The operations the engine computes for dascore's processors, each as
//! dascore's numpy kernel computes it: on float32 and float64 data with no
//! NaN (numpy's NaN rules and warnings stay numpy's), in numpy's order of
//! operations where that makes the result exact.

use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::Relaxed;

use ndarray::{ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, Axis, IxDyn};
use realfft::num_complex::Complex;

use super::calculus::{self, Gaps, Spacing};
use super::correlate::{self, Correlation};
use super::dense::Dense;
use super::describe::{Descriptor, Format};
use super::despike::Hampel;
use super::detect::{Kurtosis, Stalta};
use super::energy::Energy;
use super::filter::Sections;
use super::iir::{self, Filtfilt};
use super::interpolate::Linear;
use super::lags::Lags;
use super::lanes::{
    Sample, all_finite, around, dense_of, each_lane, k_order, laid, like, map_lanes, narrowed,
    reduce_lanes, view, view_mut,
};
use super::level;
use super::pointwise::{Arith, Condition, Gains, Map, Other};
use super::rank::Median;
use super::samples::{self, Ramps};
use super::slope::SlopeMask;
use super::spectral::Spectral;
use super::stack::PhaseStack;
use super::stft::{Istft, Stft};
use super::sum::{self, Order};
use super::windows::{self, Tiling, Windows};

/// What `Patch.normalize` divides by.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Norm {
    /// The sum of the magnitudes, or over windows their mean.
    L1,
    /// The root of the sum of the squares, or over windows their root mean.
    #[default]
    L2,
    /// The largest magnitude.
    Max,
    /// Each sample's own magnitude, which leaves its sign.
    Bit,
}

impl Norm {
    /// The name dascore takes.
    pub fn name(self) -> &'static str {
        match self {
            Norm::L1 => "l1",
            Norm::L2 => "l2",
            Norm::Max => "max",
            Norm::Bit => "bit",
        }
    }
}

/// An operation along one axis that keeps the array's shape.
#[derive(Clone, Debug, PartialEq)]
pub enum Along {
    /// The least-squares line taken out (`detrend`, linear).
    Detrend,
    /// The mean taken out (`demean`, and `detrend` of a constant).
    Demean,
    /// The mean taken out and the deviation scaled to one (`standardize`).
    Standardize,
    Normalize(Norm),
    /// numpy's `gradient` of every `step`-th sample (`differentiate`).
    Differentiate {
        spacing: Spacing,
        step: usize,
    },
    /// The running sum of the trapezoids (`integrate`, indefinite).
    Integrate(Spacing),
    /// The ends scaled by ramps (`taper`).
    Taper(Ramps),
    /// The samples rolled along the lane (`roll`).
    Roll(i64),
    /// The lags rolled by half the lane, so zero lag is its middle, and
    /// divided by the step (`correlate_shift`; without the division, a
    /// roll).
    Lagged(f64),
    /// The lane's median taken out (`demedian`).
    Demedian,
}

impl Along {
    /// Whether the op may make a finite lane overflow where numpy's kernel
    /// would warn of it, or where scipy's fit stays finite.
    fn may_overflow(&self) -> bool {
        // a demedian whose median's sign is numpy's to decide makes NaN
        matches!(
            self,
            Along::Detrend
                | Along::Differentiate { .. }
                | Along::Integrate(_)
                | Along::Demedian
                | Along::Lagged(_)
        )
    }

    /// Whether the op takes any samples as numpy does, NaN and infinities
    /// included, without numpy warning of them: one that only moves them.
    fn moves_only(&self) -> bool {
        matches!(self, Along::Roll(_))
    }

    /// Whether the op runs a lane at a time on lanes strided in memory: a
    /// derivative, a taper and a roll run a row at a time there instead
    /// (`rows`), reading memory in order as numpy's whole-array slices do; a
    /// lane at a time they lost to them (1.5-5 times numpy's time at one
    /// thread along distance).
    fn strided(&self) -> bool {
        !matches!(
            self,
            Along::Differentiate { .. } | Along::Taper(_) | Along::Roll(_) | Along::Lagged(_)
        )
    }

    /// Whether the op runs on a lane of `n` samples: numpy's `gradient`
    /// needs three a run; ramps must fit the lane.
    fn fits(&self, n: usize) -> bool {
        match self {
            Along::Differentiate { step, .. } => step.checked_mul(3).is_some_and(|m| n >= m),
            Along::Taper(ramps) => ramps.fits(n),
            _ => n > 0,
        }
    }
}

/// A reduction of an axis (`mean`, `sum`, ...), numpy's nan-skipping one,
/// or a sample taken (`first`, `last`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduction {
    Sum,
    Mean,
    Max,
    Min,
    Std,
    Median,
    First,
    Last,
}

impl Reduction {
    /// Whether it reads NaN and infinities as numpy does in one pass:
    /// extremes skip NaN, a taken sample is what it is.
    fn takes_nan(self) -> bool {
        matches!(
            self,
            Reduction::Max | Reduction::Min | Reduction::First | Reduction::Last
        )
    }
}

/// One operation of a chain.
#[derive(Clone, Debug)]
pub enum Step {
    Along {
        axis: usize,
        op: Along,
    },
    /// Axes reduced in turn, each kept at length 1 where marked.
    Reduce {
        op: Reduction,
        axes: Vec<(usize, bool)>,
    },
    /// An operation along `axis` run in each window along it, and the
    /// windows blended (`Patch.window(...).detrend(...)`).
    Blend {
        axis: usize,
        op: Along,
        tiling: Tiling,
    },
    /// Each window along `axis` reduced, in float64
    /// (`Patch.window(...).mean()`).
    Windows {
        axis: usize,
        windows: Windows,
    },
    /// A recursive filter run along `axis` (`pass_filter`).
    Filter {
        axis: usize,
        sections: Sections,
    },
    /// A transform along `axis` (`dft`, `idft`, `hilbert`, `envelope`).
    Spectral {
        axis: usize,
        op: Spectral,
    },
    /// The trapezoids along `axis` summed, the axis kept at length one
    /// (`integrate`, definite).
    Integral {
        axis: usize,
        spacing: Spacing,
    },
    /// Every `factor`-th sample along `axis` kept, filtered first where
    /// there are sections (`decimate`).
    Decimate {
        axis: usize,
        factor: usize,
        sections: Option<Sections>,
    },
    /// scipy's linear interpolation along an axis (`interpolate`).
    Interpolate(Linear),
    /// A constant around the samples, `widths[a]` before and after along
    /// each axis `a` (`pad`).
    Pad {
        widths: Vec<(usize, usize)>,
        value: f64,
    },
    /// The difference of samples `lag` apart along `axis` over the gauge
    /// length (`velocity_to_strain_rate_edgeless`).
    Staggered {
        axis: usize,
        lag: usize,
        gauge: Spacing,
    },
    /// An operation on each sample alone (`abs`, `fillna`).
    Map(Map),
    /// Products and sums with scalars, each sample alone (`convert_units`,
    /// `simplify_units`, `radians_to_strain`).
    Arith(Arith),
    /// The samples where a condition holds, others elsewhere (`where`).
    Where(Condition),
    /// The samples times gains dascore planned, in turn (`taper_range`,
    /// `line_mute`, `slope_mute`, `pow_coord`).
    Gain(Gains),
    /// Each sample's neighbourhood median (`median_filter`).
    Median(Median),
    /// Correlations along axes in turn (`gaussian_filter`, `sobel_filter`,
    /// `savgol_filter`).
    Correlate(Vec<Correlation>),
    /// Outliers replaced by their neighbourhood's median (`hampel_filter`).
    Hampel(Hampel),
    /// Filters run forward and back along axes in turn, in float64
    /// (`notch_filter`).
    Notch(Vec<Filtfilt>),
    /// Each trace correlated with sources among them, the sources along a
    /// new last axis (`correlate`).
    Lags(Lags),
    /// Two-axis data masked in the 2-D frequency domain, in float64
    /// (`slope_filter`).
    Slope(SlopeMask),
    /// A spectrum's power described along its frequency axis, the axis
    /// reduced (`spectral_centroid` and the other descriptors).
    Describe(Descriptor),
    /// A band's energy in rolling windows, in float64 (`fbe`).
    Energy {
        axis: usize,
        energy: Energy,
    },
    /// A stack weighted by its phases' coherence (`phase_weighted_stack`).
    Stack(PhaseStack),
    /// The short-term rolling mean over the long-term one (`stalta`).
    Stalta {
        axis: usize,
        stalta: Stalta,
    },
    /// The kurtosis along an axis, recursive or of moving windows
    /// (`kurtosis`).
    Kurtosis {
        axis: usize,
        kurtosis: Kurtosis,
    },
    /// Spectra of windows along the last axis, the windows a new last axis
    /// (`stft`).
    Stft(Stft),
    /// Windows' spectra transformed back and blended (`istft`).
    Istft(Istft),
}

/// The float type data hold, which the kernels compute in: real, or the
/// complex samples of the spectra the transforms make and take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Float {
    F32,
    F64,
    C64,
    C128,
}

impl Float {
    /// The bytes of one sample.
    pub fn itemsize(self) -> usize {
        match self {
            Float::F32 => 4,
            Float::F64 | Float::C64 => 8,
            Float::C128 => 16,
        }
    }

    pub fn is_complex(self) -> bool {
        matches!(self, Float::C64 | Float::C128)
    }

    /// The complex type of the same precision.
    pub fn complex(self) -> Float {
        match self {
            Float::F32 | Float::C64 => Float::C64,
            Float::F64 | Float::C128 => Float::C128,
        }
    }

    /// The real type of the same precision.
    pub fn real(self) -> Float {
        match self {
            Float::F32 | Float::C64 => Float::F32,
            Float::F64 | Float::C128 => Float::F64,
        }
    }
}

impl Step {
    /// The step run on `input`, of `float`; None where it is numpy's to
    /// run (NaN present, an empty lane, bytes not of the float).
    pub fn run(&self, input: &Dense, float: Float) -> Option<Dense> {
        if let Step::Spectral { axis, op } = self {
            return op.run(input, *axis, float);
        }
        if let Step::Staggered { axis, lag, gauge } = self {
            return match float {
                Float::F32 => staggered::<f32>(input, *axis, *lag, gauge.dx),
                Float::F64 => staggered::<f64>(input, *axis, *lag, gauge.dx),
                Float::C64 | Float::C128 => None,
            };
        }
        if let Step::Lags(lags) = self {
            return match float {
                Float::F32 => lags.correlated(&view::<f32>(input)?).map(dense_of),
                Float::F64 => lags.correlated(&view::<f64>(input)?).map(dense_of),
                Float::C64 | Float::C128 => None,
            };
        }
        if let Step::Describe(d) = self {
            return match (float, d.format) {
                (Float::C64, Format::Fft) => d
                    .of_coefficients(&view::<Complex<f32>>(input)?)
                    .map(|o| o.dense()),
                (Float::C128, Format::Fft) => d
                    .of_coefficients(&view::<Complex<f64>>(input)?)
                    .map(|o| o.dense()),
                (Float::F32, Format::Amplitude | Format::Power) => {
                    d.of_real(&view::<f32>(input)?).map(|o| o.of_data::<f32>())
                }
                (Float::F64, Format::Amplitude | Format::Power) => {
                    d.of_real(&view::<f64>(input)?).map(|o| o.of_data::<f64>())
                }
                _ => None,
            };
        }
        if let Step::Stack(stack) = self {
            return match float {
                Float::F32 => stack.stacked::<f32>(input, float).map(dense_of),
                Float::F64 => stack.stacked::<f64>(input, float).map(dense_of),
                Float::C64 | Float::C128 => None,
            };
        }
        if let Step::Stft(stft) = self {
            return match float {
                Float::F32 => stft.of(&view::<f32>(input)?),
                Float::F64 => stft.of(&view::<f64>(input)?),
                Float::C64 | Float::C128 => None,
            };
        }
        if let Step::Istft(istft) = self {
            return match float {
                Float::C64 => istft.of(&view::<Complex<f32>>(input)?),
                Float::C128 => istft.of(&view::<Complex<f64>>(input)?),
                Float::F32 | Float::F64 => None,
            };
        }
        if let Step::Slope(slope) = self {
            return match float {
                Float::F32 => slope.filtered(&view::<f32>(input)?).map(narrowed::<f32>),
                Float::F64 => slope.filtered(&view::<f64>(input)?).map(dense_of),
                Float::C64 | Float::C128 => None,
            };
        }
        if let Step::Arith(arith) = self {
            return match float {
                Float::F32 if arith.widens() => arith.mapped::<f32, f64>(&view(input)?),
                Float::F32 => arith.mapped::<f32, f32>(&view(input)?),
                Float::F64 => arith.mapped::<f64, f64>(&view(input)?),
                Float::C64 | Float::C128 => None,
            };
        }
        match float {
            Float::F32 => self.typed::<f32>(input),
            Float::F64 => self.typed::<f64>(input),
            Float::C64 | Float::C128 => None,
        }
    }

    fn typed<T: Sample>(&self, input: &Dense) -> Option<Dense> {
        match self {
            Step::Along { axis, op } => fused::<T>(*axis, &[op], input),
            Step::Reduce { op, axes } => reduced_all::<T>(*op, axes, input),
            Step::Blend { axis, op, tiling } => {
                let x = view::<T>(input).filter(|x| !x.is_empty())?;
                windows::blend(&x, *axis, op, tiling).map(dense_of)
            }
            Step::Windows { axis, windows } => {
                let x = view::<T>(input).filter(|x| !x.is_empty())?;
                windows::reduce(&x, *axis, windows).map(narrowed::<T>)
            }
            Step::Filter { axis, sections } => {
                let x = view::<T>(input)?;
                sections.filtered(&x, *axis).map(dense_of)
            }
            Step::Spectral { .. } => None,
            Step::Integral { axis, spacing } => {
                // across rows numpy's whole-array sum is quicker
                let x = view::<T>(input).filter(|x| contiguous(x, *axis))?;
                let x = Some(x).filter(|x| !x.is_empty() && all_finite(x))?;
                let out = calculus::definite(&x, *axis, Gaps::Even(spacing.dx), false);
                // a sum that overflows is numpy's to warn of
                all_finite(&out.view()).then(|| dense_of(out))
            }
            Step::Decimate {
                axis,
                factor,
                sections,
            } => {
                let x = view::<T>(input)?;
                let taken = match sections {
                    Some(sections) => {
                        let filtered = sections.filtered(&x, *axis)?;
                        samples::taken(&filtered.view(), *axis, *factor)
                    }
                    None => samples::taken(&x, *axis, *factor),
                };
                Some(dense_of(taken))
            }
            Step::Map(map) => {
                let x = view::<T>(input)?;
                // nothing to fill: the input as it lies, as numpy's kernel hands it back
                match map.changes(&x) {
                    true => Some(dense_of(map.mapped(&x))),
                    false => Some(input.clone()),
                }
            }
            Step::Where(condition) => condition.chosen(&view::<T>(input)?),
            Step::Gain(gains) => gains.scaled(&view::<T>(input).filter(|x| !x.is_empty())?),
            Step::Median(median) => median.filtered(&view::<T>(input)?).map(dense_of),
            Step::Correlate(passes) => {
                correlate::correlated(passes, &view::<T>(input)?).map(dense_of)
            }
            Step::Hampel(hampel) => hampel.despiked(&view::<T>(input)?).map(dense_of),
            Step::Notch(filters) => iir::in_turn(filters, &view::<T>(input)?, false),
            Step::Interpolate(linear) => {
                let x = view::<T>(input).filter(|x| !x.is_empty())?;
                linear.interpolated(&x).map(narrowed::<T>)
            }
            Step::Pad { widths, value } => {
                let x = view::<T>(input)?;
                Some(dense_of(samples::padded(&x, widths, *value)))
            }
            Step::Arith(_)
            | Step::Staggered { .. }
            | Step::Lags(_)
            | Step::Slope(_)
            | Step::Describe(_)
            | Step::Stack(_)
            | Step::Stft(_)
            | Step::Istft(_) => None,
            Step::Energy { axis, energy } => {
                energy.of(&view::<T>(input)?, *axis).map(narrowed::<T>)
            }
            Step::Stalta { axis, stalta } => {
                stalta.ratio(&view::<T>(input)?, *axis).map(dense_of::<T>)
            }
            Step::Kurtosis { axis, kurtosis } => {
                kurtosis.of(&view::<T>(input)?, *axis).map(narrowed::<T>)
            }
        }
    }

    /// Whether the engine runs the step on values of `float` already made.
    /// A step that only copies or scales samples (a taper, a roll, a
    /// magnitude, an unfiltered decimation, one product, a gain in the
    /// data's float) runs no quicker than numpy's kernel there (1.0-1.3 of
    /// its time), so the engine runs it only inside a chain, where it saves
    /// running the chain in two. A float64 gain on float32 data is the
    /// engine's (numpy makes a float64 copy and casts it back).
    pub fn eager(&self, float: Float) -> bool {
        let single = matches!(self, Step::Arith(a) if a.single());
        let gain = matches!(self, Step::Gain(g) if !(g.wide && float == Float::F32));
        !single
            && !gain
            && !matches!(
                self,
                Step::Along {
                    op: Along::Taper(_) | Along::Roll(_),
                    ..
                } | Step::Map(Map::Abs)
                    | Step::Decimate { sections: None, .. }
                    | Step::Pad { .. }
            )
    }

    /// Whether the step changes the values of `input`, of `float`: one
    /// that would not hands them back as they are, as numpy's kernel does.
    pub fn changes(&self, input: &Dense, float: Float) -> bool {
        let Step::Map(map) = self else {
            return true;
        };
        match float {
            Float::F32 => view::<f32>(input).is_none_or(|x| map.changes(&x)),
            Float::F64 => view::<f64>(input).is_none_or(|x| map.changes(&x)),
            Float::C64 | Float::C128 => true,
        }
    }

    /// Whether the engine runs the step on data of `shape` and `float`; a
    /// step it does not is dascore's from the start. A filter runs along
    /// lanes it fits, float32 sections on float32 data only; a transform on
    /// the data it takes; any other on real data.
    pub fn accepts(&self, shape: &[usize], float: Float) -> bool {
        let filters = |axis: usize, sections: &Sections| {
            sections.fits(shape[axis]) && (!sections.single || float == Float::F32)
        };
        let real = !float.is_complex();
        match self {
            Step::Filter { axis, sections } => real && filters(*axis, sections),
            Step::Decimate {
                axis,
                sections: Some(sections),
                ..
            } => real && filters(*axis, sections),
            Step::Spectral { axis, op } => op.accepts(*axis, shape, float),
            // numpy lays a median of more axes out by its path, which
            // switches at 600 samples
            Step::Along {
                axis,
                op: Along::Demedian,
            } => real && shape.len() <= 2 && shape[*axis] > 0,
            Step::Reduce {
                op: Reduction::Median,
                ..
            } => real && shape.len() <= 2,
            Step::Along { axis, op } => real && op.fits(shape[*axis]),
            Step::Staggered { axis, lag, .. } => real && *lag > 0 && shape[*axis] > *lag,
            Step::Interpolate(linear) => real && shape[linear.axis] == linear.knots(),
            Step::Pad { widths, .. } => real && widths.len() == shape.len(),
            Step::Gain(gains) => real && gains.fits(shape),
            Step::Median(median) => real && median.fits(shape),
            // scipy refits float32 ends in float32, in its own rounding
            Step::Correlate(passes) => {
                let ends = |p: &Correlation| p.ends.is_none() || float == Float::F64;
                real && passes.iter().all(|p| p.fits(shape) && ends(p))
            }
            Step::Hampel(hampel) => real && hampel.fits(shape),
            Step::Notch(filters) => {
                real && !filters.is_empty() && filters.iter().all(|f| f.fits(shape))
            }
            Step::Lags(lags) => real && lags.fits(shape),
            Step::Slope(slope) => real && slope.fits(shape),
            Step::Describe(d) => {
                d.fits(shape) && (d.format == Format::Fft) == float.is_complex() && d.quicker(float)
            }
            Step::Energy { axis, energy } => real && filters(*axis, &energy.sections),
            Step::Stack(stack) => real && stack.fits(shape),
            Step::Kurtosis { axis, kurtosis } => real && kurtosis.fits(shape, *axis),
            Step::Stft(stft) => real && stft.fits(shape),
            Step::Istft(istft) => !real && istft.fits(shape),

            _ => real,
        }
    }

    /// The float the step makes of data of `float`: a transform's own;
    /// float64 for a descriptor not in the power's float, and where numpy
    /// promotes; the data's for any other, as dascore casts single data's
    /// results back.
    pub fn float_out(&self, float: Float) -> Float {
        match self {
            Step::Spectral { op, .. } => op.float_out(float),
            Step::Stft(_) => float.complex(),
            Step::Istft(_) => float.real(),
            Step::Where(Condition {
                other: Other::Value(_),
                ..
            }) => Float::F64,
            Step::Arith(arith) if arith.widens() => Float::F64,
            Step::Describe(d) if d.in_power() => float.real(),
            Step::Describe(_) => Float::F64,
            _ => float,
        }
    }

    /// Operations along `axis` run in turn on each lane, in one pass; None
    /// where the engine declines the input.
    pub fn fused(axis: usize, ops: &[&Along], input: &Dense, float: Float) -> Option<Dense> {
        match float {
            Float::F32 => fused::<f32>(axis, ops, input),
            Float::F64 => fused::<f64>(axis, ops, input),
            Float::C64 | Float::C128 => None,
        }
    }

    /// A filter run along `axis` of the C-ordered `values` of `shape`, in
    /// place; false where the engine declines it, the values then part
    /// written.
    pub fn filter_in_place(
        axis: usize,
        sections: &Sections,
        values: &mut [u8],
        shape: &[usize],
        float: Float,
    ) -> bool {
        fn typed<T: Sample>(axis: usize, s: &Sections, values: &mut [u8], shape: &[usize]) -> bool {
            view_mut::<T>(values, shape).is_some_and(|mut x| s.filter_in_place(&mut x, axis))
        }
        match float {
            Float::F32 => typed::<f32>(axis, sections, values, shape),
            Float::F64 => typed::<f64>(axis, sections, values, shape),
            Float::C64 | Float::C128 => false,
        }
    }

    /// Terms that do not widen applied to each of the C-ordered `values` of
    /// `shape`, in place; false where they are not of the float or a result
    /// is not finite, the values then written.
    pub fn arith_in_place(arith: Arith, values: &mut [u8], shape: &[usize], float: Float) -> bool {
        fn typed<T: Sample>(arith: Arith, values: &mut [u8], shape: &[usize]) -> bool {
            view_mut::<T>(values, shape).is_some_and(|mut x| arith.in_place(&mut x))
        }
        match float {
            Float::F32 => typed::<f32>(arith, values, shape),
            Float::F64 => typed::<f64>(arith, values, shape),
            Float::C64 | Float::C128 => false,
        }
    }

    /// Gains applied to each of the C-ordered `values` of `shape`, in
    /// place; false where they are not of the float or a result is not
    /// finite, the values then part written.
    pub fn gain_in_place(gains: &Gains, values: &mut [u8], shape: &[usize], float: Float) -> bool {
        fn typed<T: Sample>(gains: &Gains, values: &mut [u8], shape: &[usize]) -> bool {
            view_mut::<T>(values, shape).is_some_and(|mut x| gains.in_place(&mut x))
        }
        match float {
            Float::F32 => typed::<f32>(gains, values, shape),
            Float::F64 => typed::<f64>(gains, values, shape),
            Float::C64 | Float::C128 => false,
        }
    }

    /// An operation on each of the C-ordered `values` of `shape`, in place;
    /// false where they are not of the float.
    pub fn map_in_place(map: Map, values: &mut [u8], shape: &[usize], float: Float) -> bool {
        fn typed<T: Sample>(map: Map, values: &mut [u8], shape: &[usize]) -> bool {
            let Some(mut x) = view_mut::<T>(values, shape) else {
                return false;
            };
            map.in_place(&mut x);
            true
        }
        match float {
            Float::F32 => typed::<f32>(map, values, shape),
            Float::F64 => typed::<f64>(map, values, shape),
            Float::C64 | Float::C128 => false,
        }
    }

    /// Operations along `axis` run in turn on each lane of the C-ordered
    /// `values` of `shape`, in place, in one pass; false where the engine
    /// declines them, the values then part written.
    pub fn fused_in_place(
        axis: usize,
        ops: &[&Along],
        values: &mut [u8],
        shape: &[usize],
        float: Float,
    ) -> bool {
        match float {
            Float::F32 => in_place::<f32>(axis, ops, values, shape),
            Float::F64 => in_place::<f64>(axis, ops, values, shape),
            Float::C64 | Float::C128 => false,
        }
    }

    /// The shape the step makes of an array of `shape`.
    pub fn shape(&self, shape: &[usize]) -> Vec<usize> {
        let mut out = shape.to_vec();
        match self {
            Step::Reduce { axes, .. } => {
                for &(axis, keep) in axes {
                    match keep {
                        true => out[axis] = 1,
                        false => drop(out.remove(axis)),
                    }
                }
            }
            Step::Windows { axis, windows } => out[*axis] = windows.total,
            Step::Spectral { axis, op } => out[*axis] = op.length(out[*axis]),
            Step::Integral { axis, .. } => out[*axis] = 1,
            Step::Decimate { axis, factor, .. } => out[*axis] = out[*axis].div_ceil(*factor),
            Step::Staggered { axis, lag, .. } => out[*axis] -= lag,
            Step::Interpolate(linear) => out[linear.axis] = linear.len(),
            Step::Lags(lags) => return lags.shape(shape),
            Step::Slope(slope) => return slope.shape(),
            Step::Describe(d) => drop(out.remove(d.axis)),
            Step::Stack(stack) => return stack.shape(shape),
            Step::Stft(stft) => return stft.shape(shape),
            Step::Istft(istft) => return istft.shape(shape),
            Step::Energy { axis, energy } => {
                let windows = windows::rolling(out[*axis], energy.window, energy.step);
                out[*axis] = windows.map_or(out[*axis], |w| w.total);
            }
            Step::Pad { widths, .. } => {
                for (n, (before, after)) in out.iter_mut().zip(widths) {
                    *n += before + after;
                }
            }
            _ => {}
        }
        out
    }
}

/// The axes reduced in turn, each kept at length 1 where marked.
fn reduced_all<T: Sample>(op: Reduction, axes: &[(usize, bool)], input: &Dense) -> Option<Dense> {
    let x = view::<T>(input)?;
    // an extreme skips NaN as numpy's does, in its one pass
    let extreme = op.takes_nan();
    if x.is_empty() || (!extreme && !all_finite(&x)) {
        return None;
    }
    let mut held: Option<ArrayD<T>> = None;
    for &(axis, keep) in axes {
        let source = held.as_ref().map_or_else(|| x.view(), |h| h.view());
        // an overflow made NaN, which numpy's next reduction skips
        if held.is_some() && !extreme && !all_finite(&source) {
            return None;
        }
        let mut out = reduced(op, &source, axis)?;
        if keep {
            out.insert_axis_inplace(Axis(axis));
        }
        held = Some(out);
    }
    held.map(dense_of)
}

/// The difference of samples `lag` apart along `axis` over the gauge, into
/// an output laid out as the data are.
fn staggered<T: Sample>(input: &Dense, axis: usize, lag: usize, gauge: f64) -> Option<Dense> {
    let x = view::<T>(input).filter(|x| !x.is_empty())?;
    let mut shape = x.shape().to_vec();
    shape[axis] -= lag;
    let mut out = laid::<T>(&shape, &k_order(x.strides()));
    calculus::staggered(&x, axis, lag, gauge, out.view_mut()).then(|| dense_of(out))
}

/// Whether the lanes along `axis` lie end to end in memory.
fn contiguous<T>(x: &ArrayViewD<'_, T>, axis: usize) -> bool {
    x.shape()[axis] < 2 || x.strides()[axis].unsigned_abs() == 1
}

/// The length from which strided lanes are levelled side by side: of shorter
/// ones there are so many that the views of them add up.
const SIDE_BY_SIDE: usize = 64;

fn fused<T: Sample>(axis: usize, ops: &[&Along], input: &Dense) -> Option<Dense> {
    let x = view::<T>(input)?;
    if x.is_empty() {
        return None;
    }
    if !(contiguous(&x, axis) || ops.iter().all(|op| op.strided())) {
        return by_rows(axis, ops, &x).map(dense_of);
    }
    if let [op @ (Along::Detrend | Along::Demean)] = ops
        && !contiguous(&x, axis)
        && x.shape()[axis] >= SIDE_BY_SIDE
        && !x.lanes(Axis(axis)).into_iter().any(|l| subnormal(op, l))
        && let Some(out) = level::across(&x, axis, matches!(op, Along::Detrend))
    {
        return Some(dense_of(out));
    }
    // each op reads a lane laid out as the input's (`like`), so in its order
    let order = Order::along(&x, axis);
    let declined = AtomicBool::new(false);
    let out = map_lanes(&x, axis, |lane, out| {
        if !along_all(ops, lane, out, order) {
            declined.store(true, Relaxed);
        }
    });
    (!declined.into_inner()).then(|| dense_of(out))
}

fn in_place<T: Sample>(axis: usize, ops: &[&Along], values: &mut [u8], shape: &[usize]) -> bool {
    let Some(mut x) = view_mut::<T>(values, shape) else {
        return false;
    };
    if x.is_empty() {
        return false;
    }
    if !(contiguous(&x.view(), axis) || ops.iter().all(|op| op.strided())) {
        let Some(out) = by_rows(axis, ops, &x.view()) else {
            return false;
        };
        x.assign(&out);
        return true;
    }
    let order = Order::along(&x.view(), axis);
    let declined = AtomicBool::new(false);
    each_lane(&mut x, axis, |lane| {
        if !along_all(ops, lane.to_owned().view(), lane, order) {
            declined.store(true, Relaxed);
        }
    });
    !declined.into_inner()
}

/// `ops` run in turn along an axis strided in memory: a derivative, a taper
/// or a roll a row at a time, any other a lane at a time; None where the
/// engine declines, as `along_all` declines a lane.
fn by_rows<T: Sample>(axis: usize, ops: &[&Along], x: &ArrayViewD<'_, T>) -> Option<ArrayD<T>> {
    let mut held: Option<ArrayD<T>> = None;
    for op in ops {
        let x = held.as_ref().map_or_else(|| x.view(), |h| h.view());
        // the lags' rows check their quotients as they are made
        let checked = matches!(op, Along::Lagged(_));
        if !op.moves_only() && !checked && !all_finite(&x) {
            return None;
        }
        if x.lanes(Axis(axis))
            .into_iter()
            .any(|lane| subnormal(op, lane))
        {
            return None;
        }
        let out = match op.strided() {
            true => {
                let order = Order::along(&x, axis);
                map_lanes(&x, axis, |lane, out| along(op, lane, out, order))
            }
            false => {
                let mut out = like(&x);
                if !super::rows::along(op, &x, axis, out.view_mut()) {
                    return None;
                }
                out
            }
        };
        if op.may_overflow() && !checked && !all_finite(&out.view()) {
            return None;
        }
        held = Some(out);
    }
    held
}

/// Whether every sample of a lane is finite.
pub(super) fn finite<T: Sample>(lane: ArrayView1<'_, T>) -> bool {
    let all = |all: bool, v: &T| all & v.is_finite();
    match lane.as_slice() {
        Some(values) => values.iter().fold(true, all),
        None => lane.iter().fold(true, all),
    }
}

/// `ops` run in turn on a lane, the result written to `out`; false where
/// the engine declines the lane: one not finite before an op is numpy's to
/// run by its NaN rules (an overflow may have made it so), and a linear
/// detrend's closed form that overflows is scipy's, whose fit stays
/// finite. Each check reads the lane while it is in cache.
fn along_all<T: Sample>(
    ops: &[&Along],
    lane: ArrayView1<'_, T>,
    mut out: ArrayViewMut1<'_, T>,
    order: Order,
) -> bool {
    if !ops[0].moves_only() && !finite(lane) || subnormal(ops[0], lane) {
        return false;
    }
    if let [op] = ops {
        along(op, lane, out.view_mut(), order);
    } else {
        let mut held = lane.to_owned();
        let mut next = held.clone();
        for (k, op) in ops.iter().enumerate() {
            if k > 0 && (!op.moves_only() && !finite(held.view()) || subnormal(op, held.view())) {
                return false;
            }
            along(op, held.view(), next.view_mut(), order);
            std::mem::swap(&mut held, &mut next);
        }
        out.assign(&held);
    }
    // a roll after an op that may overflow checks nothing before it moves
    // the samples, so the lane is checked once all have run
    !ops.iter().any(|op| op.may_overflow()) || finite(out.view())
}

/// Whether a linear detrend meets a lane among the subnormal floats (its
/// samples below the smallest normal over the epsilon, not all zero), where
/// rounding is absolute and the float64 fit leaves its bound: scipy's. A
/// lane reaching past that, as most do at their first sample, stops there.
pub(super) fn subnormal<T: Sample>(op: &Along, lane: ArrayView1<'_, T>) -> bool {
    if !matches!(op, Along::Detrend) {
        return false;
    }
    let tiny = T::min_positive_value() / T::epsilon();
    !lane.iter().any(|x| x.abs() >= tiny) && lane.iter().any(|x| *x != T::zero())
}

/// An extreme as numpy's `nanmax`/`nanmin` reduce: `fmax`/`fmin`, which
/// skip NaN.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Extreme {
    Max,
    Min,
}

impl Extreme {
    /// What every sample but NaN replaces.
    fn start<T: Sample>(self) -> T {
        match self {
            Extreme::Max => T::neg_infinity(),
            Extreme::Min => T::infinity(),
        }
    }

    /// The more extreme of `held` and `x`, `held` where they are equal or
    /// `x` is NaN.
    fn pick<T: Sample>(self, held: T, x: T) -> T {
        match self {
            Extreme::Max => picked::<T, true>(held, x),
            Extreme::Min => picked::<T, false>(held, x),
        }
    }

    /// Each of `held` made the more extreme of it and `x`'s sample beside
    /// it, the loop chosen outside so it runs as vector instructions.
    fn into<T: Sample>(self, held: &mut [T], x: &[T]) {
        fn run<T: Sample, const MAX: bool>(held: &mut [T], x: &[T]) {
            for (a, &v) in held.iter_mut().zip(x) {
                *a = picked::<T, MAX>(*a, v);
            }
        }
        match self {
            Extreme::Max => run::<T, true>(held, x),
            Extreme::Min => run::<T, false>(held, x),
        }
    }

    /// `into` of four rows in turn, each of `held`'s samples read and
    /// written once for the four.
    fn into_four<T: Sample>(self, held: &mut [T], rows: [&[T]; 4]) {
        fn run<T: Sample, const MAX: bool>(held: &mut [T], rows: [&[T]; 4]) {
            let n = held.len();
            let [a, b, c, d] = rows.map(|r| &r[..n]);
            for k in 0..n {
                let h = picked::<T, MAX>(held[k], a[k]);
                let h = picked::<T, MAX>(h, b[k]);
                let h = picked::<T, MAX>(h, c[k]);
                held[k] = picked::<T, MAX>(h, d[k]);
            }
        }
        match self {
            Extreme::Max => run::<T, true>(held, rows),
            Extreme::Min => run::<T, false>(held, rows),
        }
    }

    /// `found` as numpy's reduction gives it: NaN for a lane of NaN alone
    /// (numpy's kernel warns of it), and where it is zero the sign of the
    /// first zero, as a reduction keeping the earlier of equal samples
    /// gives it.
    fn settled<T: Sample>(self, found: T, mut lane: impl Iterator<Item = T>) -> T {
        if found == T::zero() {
            return lane.find(|x| *x == T::zero()).expect("a zero");
        }
        match found == self.start() && lane.all(|x| x.is_nan()) {
            true => T::nan(),
            false => found,
        }
    }

    /// The extreme of a lane, its samples read in order.
    fn of<T: Sample>(self, lane: ArrayView1<'_, T>) -> T {
        let found = match lane.as_slice() {
            Some(values) => self.of_values(values),
            None => lane.iter().fold(self.start(), |a, &x| self.pick(a, x)),
        };
        self.settled(found, lane.iter().copied())
    }

    /// The extreme of contiguous values, `RUNNING` held at a time; in the
    /// processor's wider vectors where it has them, as numpy's own loops
    /// choose theirs when they run.
    fn of_values<T: Sample>(self, values: &[T]) -> T {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            /// `run` compiled for AVX2.
            #[target_feature(enable = "avx2")]
            fn wide<T: Sample, const MAX: bool>(start: T, values: &[T]) -> T {
                run::<T, MAX>(start, values)
            }
            // SAFETY: the processor has AVX2.
            return unsafe {
                match self {
                    Extreme::Max => wide::<T, true>(self.start(), values),
                    Extreme::Min => wide::<T, false>(self.start(), values),
                }
            };
        }
        #[inline(always)]
        fn run<T: Sample, const MAX: bool>(start: T, values: &[T]) -> T {
            let mut acc = [start; RUNNING];
            let (blocks, rest) = values.as_chunks::<RUNNING>();
            for block in blocks {
                for k in 0..RUNNING {
                    acc[k] = picked::<T, MAX>(acc[k], block[k]);
                }
            }
            let held = acc.into_iter().fold(start, picked::<T, MAX>);
            rest.iter().fold(held, |a, &x| picked::<T, MAX>(a, x))
        }
        match self {
            Extreme::Max => run::<T, true>(self.start(), values),
            Extreme::Min => run::<T, false>(self.start(), values),
        }
    }
}

/// Extremes a contiguous lane holds at once, enough independent vector
/// comparisons to keep the processor's units busy.
const RUNNING: usize = 32;

/// The more extreme of `held` and `x` (the larger for `MAX`), `held` where
/// they are equal or `x` is NaN: a comparison the compiler makes one
/// vector instruction.
#[inline(always)]
pub(super) fn picked<T: Sample, const MAX: bool>(held: T, x: T) -> T {
    let wins = if MAX { x > held } else { x < held };
    if wins { x } else { held }
}

/// A reduction of `axis`; None where an extreme meets a lane of NaN alone,
/// numpy's to warn of. An extreme across the rows of a C-ordered array
/// runs a row into the next (`across`); anything else is reduced lane by
/// lane.
pub(super) fn reduced<T: Sample>(
    op: Reduction,
    x: &ArrayViewD<'_, T>,
    axis: usize,
) -> Option<ArrayD<T>> {
    let extreme = match op {
        Reduction::Max => Extreme::Max,
        Reduction::Min => Extreme::Min,
        Reduction::Sum => return Some(summed(x, axis, sum::lane)),
        Reduction::Mean => return Some(summed(x, axis, sum::mean)),
        Reduction::Std => return Some(summed(x, axis, sum::std)),
        Reduction::Median => return medians(x, axis),
        Reduction::First | Reduction::Last => {
            let at = if op == Reduction::First {
                0
            } else {
                x.len_of(Axis(axis)) - 1
            };
            let taken = x.index_axis(Axis(axis), at);
            let order: Vec<usize> = (0..taken.ndim()).collect();
            let mut out = laid(taken.shape(), &order);
            out.assign(&taken);
            return Some(out);
        }
    };
    let out = match x.as_slice().is_some() && around(x.shape(), axis).2 > 1 {
        true => across(x, axis, extreme),
        false => reduce_lanes(x, axis, |lane| extreme.of(lane)),
    };
    // only a lane of NaN alone settles as NaN
    (!out.iter().any(|v| v.is_nan())).then_some(out)
}

/// numpy's median of each lane along `axis`; None where one's sign is not
/// the engine's to decide (`rank::lane_median`).
fn medians<T: Sample>(x: &ArrayViewD<'_, T>, axis: usize) -> Option<ArrayD<T>> {
    let declined = AtomicBool::new(false);
    let out = reduce_lanes(x, axis, |lane| {
        let mut held = Vec::with_capacity(lane.len());
        super::rank::lane_median(lane, &mut held).unwrap_or_else(|| {
            declined.store(true, Relaxed);
            T::zero()
        })
    });
    (!declined.into_inner()).then_some(out)
}

/// An extreme across the rows of a C-ordered array: each row read whole,
/// in memory's order, into a running row, as numpy's reduction across rows
/// runs. A large array's rows are cut into runs, a job each on the pool,
/// whose running rows are then taken in order.
fn across<T: Sample>(x: &ArrayViewD<'_, T>, axis: usize, extreme: Extreme) -> ArrayD<T> {
    let (outer, n, inner) = around(x.shape(), axis);
    let values = x.as_slice().expect("a C-ordered array");
    let runs = match crate::pool::splits(x.len()) {
        true => crate::pool::threads().div_ceil(outer).clamp(1, n),
        false => 1,
    };
    let row = |o: usize, i: usize| &values[(o * n + i) * inner..(o * n + i + 1) * inner];
    let parts = crate::pool::each(outer * runs, |job| {
        let (o, r) = (job / runs, job % runs);
        let mut acc = vec![extreme.start(); inner];
        let (first, last) = (r * n / runs, (r + 1) * n / runs);
        let fours = first + (last - first) / 4 * 4;
        for i in (first..fours).step_by(4) {
            extreme.into_four(&mut acc, [i, i + 1, i + 2, i + 3].map(|i| row(o, i)));
        }
        for i in fours..last {
            extreme.into(&mut acc, row(o, i));
        }
        acc
    });
    let mut out = Vec::with_capacity(outer * inner);
    let mut parts = parts.into_iter();
    for o in 0..outer {
        let mut acc = parts.next().expect("a run per row");
        for part in parts.by_ref().take(runs - 1) {
            extreme.into(&mut acc, &part);
        }
        for (k, a) in acc.iter_mut().enumerate() {
            if *a == T::zero() || *a == extreme.start() {
                *a = extreme.settled(*a, (0..n).map(|i| row(o, i)[k]));
            }
        }
        out.extend(acc);
    }
    let mut shape = x.shape().to_vec();
    shape.remove(axis);
    ArrayD::from_shape_vec(IxDyn(&shape), out).expect("the reduced shape")
}

/// Each lane along `axis` summed into `f`'s value, in numpy's order.
fn summed<T: Sample>(
    x: &ArrayViewD<'_, T>,
    axis: usize,
    f: fn(ArrayView1<'_, T>, Order) -> T,
) -> ArrayD<T> {
    let order = Order::along(x, axis);
    reduce_lanes(x, axis, |lane| f(lane, order))
}

/// The largest magnitude in a finite lane, sixteen running at a time.
pub(super) fn largest_magnitude<T: Sample>(lane: ArrayView1<'_, T>) -> T {
    let Some(values) = lane.as_slice() else {
        return lane
            .iter()
            .fold(T::zero(), |a, v| picked::<T, true>(a, v.abs()));
    };
    let mut acc = [T::zero(); 16];
    let (blocks, rest) = values.as_chunks::<16>();
    for block in blocks {
        for (a, v) in acc.iter_mut().zip(block) {
            *a = picked::<T, true>(*a, v.abs());
        }
    }
    let held = acc.into_iter().fold(T::zero(), picked::<T, true>);
    rest.iter().fold(held, |a, v| picked::<T, true>(a, v.abs()))
}

/// `x / divisor`, a zero divisor read as one, as dascore guards it.
pub(super) fn divided<T: Sample>(x: T, divisor: T) -> T {
    x / if divisor == T::zero() {
        T::one()
    } else {
        divisor
    }
}

pub(super) fn along<T: Sample>(
    op: &Along,
    x: ArrayView1<'_, T>,
    mut out: ArrayViewMut1<'_, T>,
    order: Order,
) {
    match op {
        Along::Demean => {
            let m = sum::mean(x, order);
            out.zip_mut_with(&x, |o, &v| *o = v - m);
        }
        Along::Standardize => {
            let (m, s) = (sum::mean(x, order), sum::std(x, order));
            out.zip_mut_with(&x, |o, &v| *o = (v - m) / s);
        }
        Along::Normalize(norm) => {
            let divisor = match norm {
                Norm::L1 => sum::valid_of(x, order, |v| v.abs()),
                Norm::L2 => sum::valid_of(x, order, |v| v.abs() * v.abs()).sqrt(),
                Norm::Max => largest_magnitude(x),
                Norm::Bit => {
                    out.zip_mut_with(&x, |o, &v| *o = divided(v, v.abs()));
                    return;
                }
            };
            out.zip_mut_with(&x, |o, &v| *o = divided(v, divisor));
        }
        Along::Detrend => detrend(x, out),
        Along::Differentiate { spacing, step } => calculus::derivative(x, out, *spacing, *step),
        Along::Integrate(spacing) => calculus::cumulative(x, out, Gaps::Even(spacing.dx), false),
        Along::Taper(ramps) => samples::tapered(x, out, ramps),
        Along::Roll(shift) => samples::rolled(x, out, *shift),
        Along::Lagged(step) => samples::lagged(x, out, *step),
        Along::Demedian => {
            let mut held = Vec::with_capacity(x.len());
            let median = super::rank::lane_median(x, &mut held).unwrap_or_else(T::nan);
            out.zip_mut_with(&x, |o, &v| *o = v - median);
        }
    }
}

/// The lane less its least-squares line, fitted in float64 about the
/// lane's middle sample.
fn detrend<T: Sample>(x: ArrayView1<'_, T>, mut out: ArrayViewMut1<'_, T>) {
    let n = x.len();
    let held: Vec<T>;
    let values = match x.to_slice() {
        Some(values) => values,
        // a lane across memory is read once
        None => {
            held = x.to_vec();
            &held
        }
    };
    let at = |k: usize| [values[k]];
    match out.as_slice_mut() {
        Some(out) => {
            // as long as the samples, so no place is checked
            let out = &mut out[..n];
            level::detrended(n, at, |k, [v]| out[k] = v);
        }
        None => level::detrended(n, at, |k, [v]| out[k] = v),
    }
}

#[cfg(test)]
mod tests {
    use ndarray::{Array1, s};

    use super::*;

    #[test]
    fn contiguous_extremes_are_the_strided_ones() {
        // three blocks of RUNNING and a rest holding the largest; NaN skipped
        let mut values: Vec<f64> = (0..100).map(|k| ((k * 37) % 100) as f64).collect();
        values[0] = f64::NAN;
        values[98] = 200.0;
        let plain = ArrayView1::from(&values);
        let spread: Array1<f64> = values.iter().flat_map(|&v| [v, -1.0]).collect();
        let strided = spread.slice(s![..;2]);
        assert_eq!(Extreme::Max.of(plain), 200.0);
        assert_eq!(Extreme::Min.of(plain), 1.0);
        for extreme in [Extreme::Max, Extreme::Min] {
            assert_eq!(extreme.of(plain), extreme.of(strided), "{extreme:?}");
        }
    }

    #[test]
    fn extremes_and_taken_samples_read_nan_as_numpy_does() {
        // np.nanmax([nan, 1, 3]) is 3 and the first sample NaN; a mean of
        // NaN is numpy's to take
        let x = Dense::from_values(vec![f64::NAN, 1.0, 3.0], vec![3]);
        let value = |op| {
            let out = Step::Reduce {
                op,
                axes: vec![(0, false)],
            }
            .run(&x, Float::F64)?;
            view::<f64>(&out).and_then(|v| v.iter().next().copied())
        };
        assert_eq!(value(Reduction::Max), Some(3.0));
        assert!(value(Reduction::First).is_some_and(f64::is_nan));
        assert_eq!(value(Reduction::Mean), None);
    }

    #[test]
    fn integrals_run_along_contiguous_lanes() {
        // np.trapezoid([0, 1, 2, 3], dx=0.5)
        let spacing = Spacing {
            dx: 0.5,
            wide: false,
        };
        let integral = Step::Integral { axis: 0, spacing };
        let lane = Dense::from_values(vec![0.0, 1.0, 2.0, 3.0], vec![4]);
        let out = integral.run(&lane, Float::F64).expect("the engine's");
        assert!(view::<f64>(&out).unwrap().iter().eq(&[2.25]));
        // across rows numpy's whole-array sum is quicker
        let rows = Dense::from_values(vec![0.0; 8], vec![4, 2]);
        assert!(integral.run(&rows, Float::F64).is_none());
    }
}
