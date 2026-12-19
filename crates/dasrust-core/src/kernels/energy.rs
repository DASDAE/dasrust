//! dascore's `fbe`, a frequency band's energy, as its numpy kernel computes
//! it: the band's sections run forward and back as `pass_filter` runs them
//! (bit for bit), each sample squared in float64, their uncentred rolling
//! mean (the window reductions' sums, §5 of `docs/design/kernels.md`, so
//! within their bound), its root, in decibels where asked.

use ndarray::{ArrayD, ArrayViewD};

use super::filter::Sections;
use super::lanes::Sample;
use super::windows::{self, rolling};

/// The energy of the band `sections` pass, in rolling windows of `window`
/// samples `step` apart.
#[derive(Clone, Debug)]
pub struct Energy {
    pub sections: Sections,
    pub window: usize,
    pub step: usize,
    pub db: bool,
}

impl Energy {
    /// The energy along `axis`, float64, C-ordered; None where the filter
    /// declines the data, or, in decibels, an energy is zero (numpy takes
    /// its logarithm, and warns).
    pub fn of<T: Sample>(&self, x: &ArrayViewD<'_, T>, axis: usize) -> Option<ArrayD<f64>> {
        let squared = self
            .sections
            .filtered(x, axis)?
            .mapv(|v| v.wide() * v.wide());
        let windows = rolling(x.shape()[axis], self.window, self.step)?;
        let mut out = windows::reduce(&squared.view(), axis, &windows)?;
        let mut zero = false;
        out.mapv_inplace(|mean| {
            let energy = mean.sqrt();
            zero |= self.db && energy == 0.0;
            match self.db {
                true => energy.log10() * 20.0,
                false => energy,
            }
        });
        (!zero).then_some(out)
    }
}
