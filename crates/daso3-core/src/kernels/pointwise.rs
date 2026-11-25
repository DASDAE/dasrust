//! Operations on each sample alone: `Patch.abs`, `Patch.fillna` and
//! `Patch.where`, as numpy computes them, NaN included, bit for bit.

use ndarray::{ArrayD, ArrayViewD, ArrayViewMutD, Zip};

use super::dense::Dense;
use super::lanes::{Plain, Sample, dense_of, k_order, laid, like, view};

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
    /// in the order the operands share (C order where they do not), as
    /// numpy's iterator lays them; None where an operand is not of the
    /// data's shape or not of its kind.
    pub fn chosen<T: Sample>(&self, x: &ArrayViewD<'_, T>) -> Option<Dense> {
        let cond = view::<u8>(&self.cond).filter(|c| c.shape() == x.shape())?;
        let other = match &self.other {
            Other::Values(values) => Some(view::<T>(values).filter(|y| y.shape() == x.shape())?),
            Other::Value(_) => None,
        };
        let mut orders = vec![k_order(x.strides()), k_order(cond.strides())];
        orders.extend(other.as_ref().map(|y| k_order(y.strides())));
        let order = match orders.iter().all(|o| *o == orders[0]) {
            true => orders.swap_remove(0),
            false => (0..x.ndim()).collect(),
        };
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
                let v = match self.other {
                    Other::Value(v) => v,
                    Other::Values(_) => return None,
                };
                let mut out: ArrayD<f64> = laid(x.shape(), &order);
                both.and(&mut out)
                    .for_each(|&x, &c, o| *o = if c != 0 { x.wide() } else { v });
                dense_of(out)
            }
        })
    }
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
