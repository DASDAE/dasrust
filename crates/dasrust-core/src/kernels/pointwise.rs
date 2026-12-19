//! Operations on each sample alone: `Patch.abs`, `Patch.fillna`,
//! `Patch.where`, and the products and sums with scalars that convert
//! units, as numpy computes them, NaN included, bit for bit.

use ndarray::{ArrayD, ArrayViewD, ArrayViewMutD, Zip};

use super::dense::Dense;
use super::lanes::{Plain, Sample, dense_of, laid, like, view};

/// An operation on each sample alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Map {
    /// The magnitude (`Patch.abs`).
    Abs,
    /// NaN, or every sample not finite where `inf`, replaced by `value`
    /// (`Patch.fillna`).
    Fill { value: f64, inf: bool },
}

impl Map {
    fn sample<T: Sample>(self, v: T) -> T {
        match self {
            Map::Abs => v.abs(),
            Map::Fill { value, inf } => match if inf { !v.is_finite() } else { v.is_nan() } {
                true => T::narrow(value),
                false => v,
            },
        }
    }

    /// Whether the operation changes any sample of `x`: `fillna` hands
    /// data with nothing to fill back as they are.
    pub fn changes<T: Sample>(self, x: &ArrayViewD<'_, T>) -> bool {
        match self {
            Map::Abs => true,
            Map::Fill { inf, .. } => match inf {
                true => !super::lanes::all_finite(x),
                false => x.iter().any(|v| v.is_nan()),
            },
        }
    }

    /// The operation on each sample, laid out as numpy lays its result: as
    /// the input for a ufunc, in C order for `fillna`'s copy.
    pub fn mapped<T: Sample>(self, x: &ArrayViewD<'_, T>) -> ArrayD<T> {
        let mut out = match self {
            Map::Abs => like(x),
            Map::Fill { .. } => laid(x.shape(), &(0..x.ndim()).collect::<Vec<_>>()),
        };
        zipped(&mut out, x, |o, &v| *o = self.sample(v));
        out
    }

    /// The operation on each of the C-ordered `values` of `shape`, in
    /// place.
    pub fn in_place<T: Sample>(self, values: &mut ArrayViewMutD<'_, T>) {
        let large = crate::pool::splits(values.len());
        let zip = Zip::from(values);
        #[cfg(not(target_family = "wasm"))]
        if large {
            crate::pool::install(|| zip.par_for_each(|v| *v = self.sample(*v)));
            return;
        }
        let _ = large;
        zip.for_each(|v| *v = self.sample(*v));
    }
}

/// A product or a sum with a scalar, as numpy takes it: a Python number
/// (`wide` false) in the float of what it meets, a float64 scalar in
/// float64, which widens float32 data from there on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Term {
    pub add: bool,
    pub value: f64,
    pub wide: bool,
}

/// Terms applied in turn to every sample: products (`simplify_units`' and
/// `radians_to_strain`'s, at most two) or `convert_units`' `(x * m1 + add) *
/// m2`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Arith {
    terms: [Term; 3],
    len: usize,
}

impl Arith {
    /// Terms of one of the two shapes; None for any other.
    pub fn new(terms: &[Term]) -> Option<Arith> {
        let adds: Vec<bool> = terms.iter().map(|t| t.add).collect();
        if !matches!(adds[..], [false] | [false, false] | [false, true, false]) {
            return None;
        }
        let mut held = [terms[0]; 3];
        held[..terms.len()].copy_from_slice(terms);
        Some(Arith {
            terms: held,
            len: terms.len(),
        })
    }

    /// Whether it is one product, which numpy's one pass makes as quickly.
    pub fn single(&self) -> bool {
        self.len == 1
    }

    /// Whether a term makes float32 data float64.
    pub fn widens(&self) -> bool {
        self.terms[..self.len].iter().any(|t| t.wide)
    }

    /// `pass` run with the map of one sample, the terms in the data's float
    /// `T` until the first float64 one and in float64 from there, chosen
    /// once so each map is straight-line code the compiler vectorizes.
    fn with<T: Sample, U: Sample, P: Pass<T, U>>(&self, pass: P) -> bool {
        let split = (self.terms[..self.len].iter())
            .position(|t| t.wide)
            .unwrap_or(self.len);
        let [a, b, c] = self.terms.map(|t| t.value);
        let (ta, tb, tc) = (T::narrow(a), T::narrow(b), T::narrow(c));
        let w = |v: T| v.wide();
        match (self.len, split) {
            (1, 0) => pass.run(move |v| U::narrow(w(v) * a)),
            (1, _) => pass.run(move |v| U::narrow(w(v * ta))),
            (2, 0) => pass.run(move |v| U::narrow(w(v) * a * b)),
            (2, 1) => pass.run(move |v| U::narrow(w(v * ta) * b)),
            (2, _) => pass.run(move |v| U::narrow(w(v * ta * tb))),
            (_, 0) => pass.run(move |v| U::narrow((w(v) * a + b) * c)),
            (_, 1) => pass.run(move |v| U::narrow((w(v * ta) + b) * c)),
            (_, 2) => pass.run(move |v| U::narrow(w(v * ta + tb) * c)),
            _ => pass.run(move |v| U::narrow(w((v * ta + tb) * tc))),
        }
    }

    /// The terms applied to every sample, laid out as the input (numpy's
    /// ufuncs' order K), in `U` (float64 where a term widens), in an output
    /// the engine lays out; None where a result is not finite, which numpy
    /// warns of or takes by its NaN rules.
    pub fn mapped<T: Sample, U: Sample>(&self, x: &ArrayViewD<'_, T>) -> Option<Dense> {
        let mut out = like_as::<T, U>(x);
        self.into(x, out.view_mut()).then(|| dense_of(out))
    }

    /// The terms applied to every sample of `x`, into `out`, of its shape
    /// and layout; false where a result is not finite.
    pub fn into<T: Sample, U: Sample>(
        &self,
        x: &ArrayViewD<'_, T>,
        out: ArrayViewMutD<'_, U>,
    ) -> bool {
        self.with(Into { x, out })
    }

    /// The terms applied to each of the C-ordered `values`, in place, where
    /// none widens; false where a result is not finite, the values then
    /// written.
    pub fn in_place<T: Sample>(&self, values: &mut ArrayViewMutD<'_, T>) -> bool {
        self.with(InPlace { values })
    }
}

/// A pass over samples, given the map of one.
trait Pass<T, U> {
    fn run(self, f: impl Fn(T) -> U + Sync) -> bool;
}

/// Samples mapped into an output; whether every result is finite.
struct Into<'a, 'b, T, U> {
    x: &'a ArrayViewD<'b, T>,
    out: ArrayViewMutD<'a, U>,
}

impl<T: Sample, U: Sample> Pass<T, U> for Into<'_, '_, T, U> {
    fn run(mut self, f: impl Fn(T) -> U + Sync) -> bool {
        let alike = self.x.strides() == self.out.strides();
        match (
            alike,
            self.x.as_slice_memory_order(),
            self.out.as_slice_memory_order_mut(),
        ) {
            (true, Some(x), Some(out)) => in_chunks(out, |at, o| {
                let x = &x[at..at + o.len()];
                o.iter_mut().zip(x).fold(true, |ok, (o, &v)| {
                    *o = f(v);
                    ok & o.is_finite()
                })
            }),
            _ => {
                Zip::from(&mut self.out)
                    .and(self.x)
                    .for_each(|o, &v| *o = f(v));
                super::lanes::all_finite(&self.out.view())
            }
        }
    }
}

/// Samples mapped where they lie; whether every result is finite.
struct InPlace<'a, 'b, T> {
    values: &'a mut ArrayViewMutD<'b, T>,
}

impl<T: Sample> Pass<T, T> for InPlace<'_, '_, T> {
    fn run(self, f: impl Fn(T) -> T + Sync) -> bool {
        match self.values.as_slice_memory_order_mut() {
            Some(values) => in_chunks(values, |_, o| {
                o.iter_mut().fold(true, |ok, v| {
                    *v = f(*v);
                    ok & v.is_finite()
                })
            }),
            None => {
                self.values.map_inplace(|v| *v = f(*v));
                super::lanes::all_finite(&self.values.view())
            }
        }
    }
}

/// `f(at, chunk)` for chunks of `values` from sample `at`, on the engine's
/// pool once they are many, and whether every call said true.
fn in_chunks<U: Send>(values: &mut [U], f: impl Fn(usize, &mut [U]) -> bool + Sync) -> bool {
    const CHUNK: usize = 1 << 16;
    #[cfg(not(target_family = "wasm"))]
    if crate::pool::splits(values.len()) {
        use rayon::prelude::*;
        return crate::pool::install(|| {
            (values.par_chunks_mut(CHUNK).enumerate())
                .map(|(k, c)| f(k * CHUNK, c))
                .reduce(|| true, |a, b| a & b)
        });
    }
    (values.chunks_mut(CHUNK).enumerate()).fold(true, |ok, (k, c)| ok & f(k * CHUNK, c))
}

/// A new array laid out as `x`, of another float.
fn like_as<T: Plain, U: Plain>(x: &ArrayViewD<'_, T>) -> ArrayD<U> {
    laid(x.shape(), &super::lanes::k_order(x.strides()))
}

/// `f(out, x)` for each sample of `x` and its place in `out`, on the
/// engine's pool once the array is large.
fn zipped<T: Sync, U: Plain + Send>(
    out: &mut ArrayD<U>,
    x: &ArrayViewD<'_, T>,
    f: impl Fn(&mut U, &T) + Sync + Send,
) {
    let large = crate::pool::splits(x.len());
    let zip = Zip::from(out).and(x);
    #[cfg(not(target_family = "wasm"))]
    if large {
        crate::pool::install(|| zip.par_for_each(f));
        return;
    }
    let _ = large;
    zip.for_each(f);
}

/// Gains the samples are multiplied by in turn (`taper_range`, `line_mute`,
/// `slope_mute`, `pow_coord`): each a C-ordered float64 array of the data's
/// axes, of one sample along those it broadcasts along. Each product is
/// numpy's in float64 rounded to the data's float: a float64 gain widens
/// float32 data and dascore casts them back, and a float32 gain's product
/// with float32 data is exact in float64, so rounding it once is float32's.
#[derive(Clone, Debug)]
pub struct Gains {
    pub gains: Vec<Dense>,
    /// Whether a gain is float64, so float32 data are widened and cast
    /// back.
    pub wide: bool,
}

impl Gains {
    /// Whether each gain broadcasts to `shape`; several only where each
    /// is of one axis, so the first lays the result out alone.
    pub fn fits(&self, shape: &[usize]) -> bool {
        let broadcasts = |g: &Dense| {
            g.shape().len() == shape.len()
                && (g.shape().iter().zip(shape)).all(|(&k, &n)| k == 1 || k == n)
        };
        let one_axis = |g: &Dense| g.shape().iter().filter(|&&k| k > 1).count() <= 1;
        let many = self.gains.len() > 1;
        let each = |g: &Dense| broadcasts(g) && (!many || one_axis(g));
        !self.gains.is_empty() && self.gains.iter().all(each)
    }

    /// Whether every gain is of one sample along `axis`.
    pub fn broadcast_along(&self, axis: usize) -> bool {
        self.gains.iter().all(|g| g.shape()[axis] == 1)
    }

    /// The samples times each gain in turn, laid out as numpy's iterator
    /// lays the data and the first gain out (order K over the two); None
    /// where a result is not finite, which numpy warns of or takes by its
    /// NaN rules.
    pub fn scaled<T: Sample>(&self, x: &ArrayViewD<'_, T>) -> Option<Dense> {
        let first = view::<f64>(self.gains.first()?)?;
        let first = first.broadcast(x.shape())?;
        let order = iterated(x.shape(), &[x.strides(), first.strides()]);
        let mut out: ArrayD<T> = laid(x.shape(), &order);
        let axis = *order.last()?;
        let made = scale_lanes(&mut out.view_mut(), Some(x), &first, axis);
        (made && self.rest(&mut out.view_mut(), axis)).then(|| dense_of(out))
    }

    /// The C-ordered `values` times each gain in turn, in place; false
    /// where a result is not finite, the values then part written.
    pub fn in_place<T: Sample>(&self, values: &mut ArrayViewMutD<'_, T>) -> bool {
        let (Some(axis), Some(first)) = (values.ndim().checked_sub(1), self.gains.first()) else {
            return false;
        };
        let first = view::<f64>(first);
        let Some(first) = first.as_ref().and_then(|g| g.broadcast(values.shape())) else {
            return false;
        };
        scale_lanes(values, None, &first, axis) && self.rest(values, axis)
    }

    /// The gains after the first, in place.
    fn rest<T: Sample>(&self, out: &mut ArrayViewMutD<'_, T>, axis: usize) -> bool {
        self.gains[1..].iter().all(|g| {
            let g = view::<f64>(g);
            let g = g.as_ref().and_then(|g| g.broadcast(out.shape()));
            g.is_some_and(|g| scale_lanes(out, None, &g, axis))
        })
    }
}

/// Each lane of `out` along `axis` made `x`'s samples (or its own) times
/// the gain's, on the engine's pool once the array is large; whether every
/// result is finite. A lane the gain is constant along reads one gain.
fn scale_lanes<T: Sample>(
    out: &mut ArrayViewMutD<'_, T>,
    x: Option<&ArrayViewD<'_, T>>,
    gain: &ArrayViewD<'_, f64>,
    axis: usize,
) -> bool {
    use ndarray::{ArrayView1, ArrayViewMut1, Axis};
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    let times = |v: T, g: f64| T::narrow(v.wide() * g);
    let bad = AtomicBool::new(false);
    let finite = |o: &ArrayViewMut1<'_, T>| o.iter().fold(true, |ok, o| ok & o.is_finite());
    let lane =
        |mut o: ArrayViewMut1<'_, T>, v: Option<ArrayView1<'_, T>>, g: ArrayView1<'_, f64>| {
            let constant = (g.len() < 2 || g.strides()[0] == 0).then(|| g[0]);
            let ok = match (constant, v) {
                (Some(g), None) => match o.as_slice_mut() {
                    Some(o) => o.iter_mut().fold(true, |ok, o| {
                        *o = times(*o, g);
                        ok & o.is_finite()
                    }),
                    None => {
                        o.map_inplace(|o| *o = times(*o, g));
                        finite(&o)
                    }
                },
                (Some(g), Some(v)) => match (o.as_slice_mut(), v.as_slice()) {
                    (Some(o), Some(v)) => o.iter_mut().zip(v).fold(true, |ok, (o, &v)| {
                        *o = times(v, g);
                        ok & o.is_finite()
                    }),
                    _ => {
                        o.zip_mut_with(&v, |o, &v| *o = times(v, g));
                        finite(&o)
                    }
                },
                (None, None) => {
                    o.zip_mut_with(&g, |o, &g| *o = times(*o, g));
                    finite(&o)
                }
                (None, Some(v)) => {
                    Zip::from(&mut o)
                        .and(&v)
                        .and(&g)
                        .for_each(|o, &v, &g| *o = times(v, g));
                    finite(&o)
                }
            };
            if !ok {
                bad.store(true, Relaxed);
            }
        };
    let large = crate::pool::splits(out.len());
    let gains = gain.lanes(Axis(axis));
    match x {
        Some(x) => {
            let zip = Zip::from(out.lanes_mut(Axis(axis)))
                .and(x.lanes(Axis(axis)))
                .and(gains);
            let each = |o, v, g| lane(o, Some(v), g);
            #[cfg(not(target_family = "wasm"))]
            if large {
                crate::pool::install(|| zip.par_for_each(each));
                return !bad.into_inner();
            }
            zip.for_each(each);
        }
        None => {
            let zip = Zip::from(out.lanes_mut(Axis(axis))).and(gains);
            let each = |o, g| lane(o, None, g);
            #[cfg(not(target_family = "wasm"))]
            if large {
                crate::pool::install(|| zip.par_for_each(each));
                return !bad.into_inner();
            }
            zip.for_each(each);
        }
    }
    let _ = large;
    !bad.into_inner()
}

/// What fills the samples where the condition is false.
#[derive(Clone, Debug)]
pub enum Other {
    /// A scalar, which numpy reads as a float64 array of no axes, so the
    /// result is float64.
    Value(f64),
    /// Values of the data's shape and float.
    Values(Dense),
}

/// `Patch.where`: a condition of the data's shape, and what fills where it
/// is false.
#[derive(Clone, Debug)]
pub struct Condition {
    pub cond: Dense,
    pub other: Other,
}

impl Condition {
    /// The samples where the condition holds, `other` elsewhere, laid out
    /// as numpy's iterator lays them over the operands (`iterated`); None
    /// where an operand is not of the data's shape or not of its kind.
    pub fn chosen<T: Sample>(&self, x: &ArrayViewD<'_, T>) -> Option<Dense> {
        let cond = view::<u8>(&self.cond).filter(|c| c.shape() == x.shape())?;
        // the values, or the scalar where there are none
        let (other, v) = match &self.other {
            Other::Values(values) => {
                let y = view::<T>(values).filter(|y| y.shape() == x.shape())?;
                (Some(y), 0.0)
            }
            Other::Value(v) => (None, *v),
        };
        let mut strides = vec![x.strides(), cond.strides()];
        strides.extend(other.as_ref().map(|y| y.strides()));
        let order = iterated(x.shape(), &strides);
        let both = Zip::from(x).and(&cond);
        Some(match other {
            Some(y) => {
                let mut out: ArrayD<T> = laid(x.shape(), &order);
                both.and(&y)
                    .and(&mut out)
                    .for_each(|&x, &c, &y, o| *o = if c != 0 { x } else { y });
                dense_of(out)
            }
            None => {
                let mut out: ArrayD<f64> = laid(x.shape(), &order);
                both.and(&mut out)
                    .for_each(|&x, &c, o| *o = if c != 0 { x.wide() } else { v });
                dense_of(out)
            }
        })
    }
}

/// The order, slowest first, numpy's iterator lays a new array out in over
/// operands of `shape` (order K): the axes from the innermost of C order,
/// each inserted (a stable insertion sort) past the axes every operand that
/// steps along both says vary faster, the first such operand deciding and
/// C order winning where a later one disagrees; an axis of one sample, or
/// one an operand broadcasts along, gives that operand no say.
fn iterated(shape: &[usize], strides: &[&[isize]]) -> Vec<usize> {
    let step = |s: &[isize], axis: usize| match shape[axis] {
        1 => 0,
        _ => s[axis].unsigned_abs(),
    };
    let mut perm: Vec<usize> = (0..shape.len()).rev().collect();
    for i0 in 1..perm.len() {
        let j0 = perm[i0];
        let mut at = i0;
        for i1 in (0..i0).rev() {
            let j1 = perm[i1];
            let (mut ambiguous, mut swap) = (true, false);
            for s in strides {
                let (a, b) = (step(s, j0), step(s, j1));
                if a != 0 && b != 0 {
                    swap = b > a && (swap || ambiguous);
                    ambiguous = false;
                }
            }
            match (ambiguous, swap) {
                (true, _) => {}
                (false, true) => at = i1,
                (false, false) => break,
            }
        }
        perm[at..=i0].rotate_right(1);
    }
    perm.reverse();
    perm
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::IxDyn;

    fn shaped<T: Sample>(values: Vec<T>, shape: &[usize]) -> ArrayD<T> {
        ArrayD::from_shape_vec(IxDyn(shape), values).expect("the shape's values")
    }

    #[test]
    fn fills_what_is_not_finite() {
        let x = shaped(vec![1.0f32, f32::NAN, f32::INFINITY, -2.0], &[2, 2]);
        let nan = Map::Fill {
            value: 0.5,
            inf: false,
        };
        let filled = nan.mapped(&x.view());
        assert_eq!(filled.as_slice().unwrap()[..2], [1.0, 0.5]);
        assert!(filled[[1, 0]].is_infinite());
        let all = Map::Fill {
            value: 0.5,
            inf: true,
        };
        assert_eq!(all.mapped(&x.view())[[1, 0]], 0.5);
        assert!(Map::Abs.mapped(&x.view())[[0, 1]].is_nan());
        assert_eq!(Map::Abs.mapped(&x.view())[[1, 1]], 2.0);
    }

    #[test]
    fn terms_run_as_numpy_promotes() {
        let x = shaped(vec![1.5f32, -3.25], &[2]);
        let term = |add, value, wide| Term { add, value, wide };
        // a Python number stays float32: 0.1 rounded to float32 first
        let terms = [
            term(false, 0.1, false),
            term(true, 2.0, false),
            term(false, 3.0, false),
        ];
        let weak = Arith::new(&terms).unwrap();
        let out = weak.mapped::<f32, f32>(&x.view()).unwrap();
        assert_eq!(
            out.values::<f32>().unwrap()[0],
            (1.5f32 * 0.1f32 + 2.0f32) * 3.0
        );
        assert!(!weak.widens());
        // a float64 scalar widens from there on
        let wide = Arith::new(&[term(false, 0.1, false), term(false, 3.0, true)]).unwrap();
        let out = wide.mapped::<f32, f64>(&x.view()).unwrap();
        assert_eq!(
            out.values::<f64>().unwrap()[1],
            f64::from(-3.25f32 * 0.1f32) * 3.0
        );
        assert!(wide.widens());
        let huge = Arith::new(&[term(false, 1e300, true), term(false, 1e300, true)]).unwrap();
        assert!(huge.mapped::<f32, f64>(&x.view()).is_none());
        assert!(Arith::new(&[term(true, 1.0, false)]).is_none());
        assert!(Arith::new(&[term(false, 1.0, false); 3]).is_none());
    }

    #[test]
    fn a_float64_term_widens_from_its_place_on() {
        let x = shaped(vec![1.5f32, -3.25], &[2]);
        let term = |add, value, wide| Term { add, value, wide };
        let second = |terms: &[Term]| {
            let out = Arith::new(terms).unwrap().mapped::<f32, f64>(&x.view());
            out.unwrap().values::<f64>().unwrap()[1]
        };
        let v = -3.25f32;
        assert_eq!(second(&[term(false, 0.1, true)]), f64::from(v) * 0.1);
        let sum = [
            term(false, 0.1, false),
            term(true, 0.2, true),
            term(false, 3.0, false),
        ];
        assert_eq!(second(&sum), (f64::from(v * 0.1f32) + 0.2) * 3.0);
        let last = [
            term(false, 0.1, false),
            term(true, 0.2, false),
            term(false, 3.0, true),
        ];
        assert_eq!(second(&last), f64::from(v * 0.1f32 + 0.2f32) * 3.0);
    }

    #[test]
    fn in_place_passes_are_the_mapped_ones() {
        let x = shaped(vec![1.5f64, -2.0, f64::NAN, -0.0], &[2, 2]);
        let mut held = x.clone();
        Map::Abs.in_place(&mut held.view_mut());
        let bits = |a: &ArrayD<f64>| a.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&held), bits(&Map::Abs.mapped(&x.view())));
        // every other sample, which lie apart in memory
        let mut y = ndarray::Array1::from(vec![1.0f64, 2.0, 3.0, 4.0]);
        let double = Arith::new(&[Term {
            add: false,
            value: 2.0,
            wide: false,
        }])
        .unwrap();
        assert!(double.in_place(&mut y.slice_mut(ndarray::s![..;2]).into_dyn()));
        assert_eq!(y.as_slice().unwrap(), [2.0, 2.0, 6.0, 4.0]);
        let huge = Arith::new(&[Term {
            add: false,
            value: 1e308,
            wide: false,
        }])
        .unwrap();
        assert!(!huge.in_place(&mut y.slice_mut(ndarray::s![..;2]).into_dyn()));
    }

    #[test]
    fn gains_in_place_scale_each_lane() {
        let gains = |values: Vec<f64>, shape: Vec<usize>| Gains {
            gains: vec![Dense::from_values(values, shape)],
            wide: true,
        };
        let mut x = shaped(vec![2.0f32, 4.0, 6.0, 8.0], &[2, 2]);
        let half = gains(vec![1.0, 0.5], vec![1, 2]);
        assert!(half.in_place(&mut x.view_mut()));
        assert_eq!(x.as_slice().unwrap(), [2.0, 2.0, 6.0, 4.0]);
        // one gain along lanes that lie apart in memory
        let mut y = shaped(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]);
        let mut columns = y.view_mut();
        columns.swap_axes(0, 1);
        assert!(gains(vec![3.0], vec![1, 1]).in_place(&mut columns));
        assert_eq!(y.as_slice().unwrap(), [3.0, 6.0, 9.0, 12.0]);
        // no axes, a float32 gain and one of another length are declined
        let mut scalar = shaped(vec![1.0f32], &[]);
        assert!(!half.in_place(&mut scalar.view_mut()));
        let single = Gains {
            gains: vec![Dense::from_values(vec![1.0f32, 0.5], vec![1, 2])],
            wide: false,
        };
        assert!(!single.in_place(&mut x.view_mut()));
        assert!(!gains(vec![1.0; 3], vec![1, 3]).in_place(&mut x.view_mut()));
    }

    #[test]
    fn the_iterator_keeps_what_operands_share() {
        // C order, and a transposed pair, agree
        assert_eq!(iterated(&[2, 3], &[&[3, 1], &[3, 1]]), [0, 1]);
        assert_eq!(iterated(&[2, 3], &[&[1, 2], &[1, 2]]), [1, 0]);
        // a conflict keeps C order
        assert_eq!(iterated(&[2, 3], &[&[3, 1], &[1, 2]]), [0, 1]);
        // the axes two operands agree on keep their order
        let x: &[isize] = &[903, 1, 129];
        let cond: &[isize] = &[129, 1, 387];
        assert_eq!(iterated(&[3, 129, 7], &[x, cond]), [0, 2, 1]);
    }

    #[test]
    fn where_takes_the_other_where_false() {
        let x = shaped(vec![1.0f32, 2.0, 3.0], &[3]);
        let cond = Dense::from_values(vec![1u8, 0, 1], vec![3]);
        let scalar = Condition {
            cond: cond.clone(),
            other: Other::Value(f64::NAN),
        };
        let out = scalar.chosen(&x.view()).unwrap();
        let values = out.values::<f64>().unwrap();
        assert_eq!((values[0], values[2]), (1.0, 3.0));
        assert!(values[1].is_nan());
        let other = Dense::from_values(vec![7f32, 8.0, 9.0], vec![3]);
        let arrays = Condition {
            cond,
            other: Other::Values(other),
        };
        let out = arrays.chosen(&x.view()).unwrap();
        assert_eq!(out.values::<f32>(), Some(&[1.0, 8.0, 3.0][..]));
    }
}
