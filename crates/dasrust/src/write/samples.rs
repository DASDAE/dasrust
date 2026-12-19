//! Samples as a format holds them, taken over only where that loses
//! nothing, or where the caller has them rounded.

use std::borrow::Cow;

use dasrust_core::io::kernels::mseed::write::Numbers;
use dasrust_core::io::write::{Result, refused};

use crate::data::Element;

/// A type of sample the formats take.
pub trait Sample: Element {
    /// As miniSEED holds them: integers of 32 bits where they all fit,
    /// floats as they are.
    fn numbers(samples: Cow<'_, [Self]>) -> Result<Numbers<'_>>;

    /// As SAC holds them, in single precision.
    fn singles(samples: Cow<'_, [Self]>, round: bool) -> Result<Cow<'_, [f32]>>;
}

/// Each integer in 32 bits, refused at the first that does not fit.
fn int32<T: Copy + Into<i128>>(samples: &[T]) -> Result<Vec<i32>> {
    let mut out = Vec::with_capacity(samples.len());
    for (at, &x) in samples.iter().enumerate() {
        let x: i128 = x.into();
        let Ok(fitted) = i32::try_from(x) else {
            let way = match x.unsigned_abs() <= 1 << f64::MANTISSA_DIGITS {
                true => "; float64, which it holds too, keeps integers up to 2^53",
                false => ", and past those of float64",
            };
            return refused(format!(
                "its sample {at} is {x}, past the 32-bit integers miniSEED holds{way}"
            ));
        };
        out.push(fitted);
    }
    Ok(out)
}

macro_rules! integers {
    ($($t:ty),*) => {$(
        impl Sample for $t {
            fn numbers(samples: Cow<'_, [$t]>) -> Result<Numbers<'_>> {
                int32(&samples).map(|v| Numbers::Int(v.into()))
            }

            fn singles(samples: Cow<'_, [$t]>, round: bool) -> Result<Cow<'_, [f32]>> {
                whole(&samples, round, |x| (x as f32, i128::from(x)))
            }
        }
    )*};
}

integers!(i8, i16, i64, u8, u16, u32, u64);

impl Sample for i32 {
    fn numbers(samples: Cow<'_, [i32]>) -> Result<Numbers<'_>> {
        Ok(Numbers::Int(samples))
    }

    fn singles(samples: Cow<'_, [i32]>, round: bool) -> Result<Cow<'_, [f32]>> {
        whole(&samples, round, |x| (x as f32, i128::from(x)))
    }
}

/// Each integer in single precision, given with the integer itself;
/// refused at the first it does not hold, unless rounded.
fn whole<T: Copy>(
    samples: &[T],
    round: bool,
    held: impl Fn(T) -> (f32, i128),
) -> Result<Cow<'static, [f32]>> {
    let mut out = Vec::with_capacity(samples.len());
    for (at, &x) in samples.iter().enumerate() {
        let (single, exact) = held(x);
        if !round && single as i128 != exact {
            return refused(format!(
                "its sample {at} is {exact}, which float32, SAC's type, does not hold exactly; \
                 round_samples writes the nearest it does"
            ));
        }
        out.push(single);
    }
    Ok(out.into())
}

impl Sample for f32 {
    fn numbers(samples: Cow<'_, [f32]>) -> Result<Numbers<'_>> {
        Ok(Numbers::Float(samples))
    }

    fn singles(samples: Cow<'_, [f32]>, _: bool) -> Result<Cow<'_, [f32]>> {
        Ok(samples)
    }
}

impl Sample for f64 {
    fn numbers(samples: Cow<'_, [f64]>) -> Result<Numbers<'_>> {
        Ok(Numbers::Double(samples))
    }

    fn singles(samples: Cow<'_, [f64]>, round: bool) -> Result<Cow<'_, [f32]>> {
        if !round {
            return refused(
                "its samples are float64, and SAC holds float32; round_samples rounds them to it",
            );
        }
        let past = |x: f64| x.is_finite() && (x as f32).is_infinite();
        if let Some(at) = samples.iter().position(|&x| past(x)) {
            let x = samples[at];
            return refused(format!(
                "its sample {at} is {x:e}, past the largest float32, which SAC holds"
            ));
        }
        Ok(samples.iter().map(|&x| x as f32).collect())
    }
}
