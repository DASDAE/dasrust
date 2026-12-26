//! `Patch.hilbert` and `Patch.envelope`: the analytic signal of each trace
//! along a dimension, and its magnitude.

use dasrust_core::error::Kind;
use dasrust_core::kernels::spectral::Spectral;

use super::call::Call;
use super::rate::even;
use super::refused;
use super::spectrum::transformed;
use crate::data::dtype_of;
use crate::error::Result;
use crate::patch::Patch;

impl Patch {
    /// The patch with the analytic signal of each trace along a dimension
    /// (`Patch.hilbert`): complex samples, of the data's float, whose real
    /// part is the trace and whose imaginary part is its Hilbert transform.
    /// A sample not finite leaves its trace NaN. The attrs no longer name a
    /// `data_type`.
    pub fn hilbert(&self, dim: &str) -> Result<Patch> {
        self.analytic(dim, "hilbert", Spectral::Hilbert, "")
    }

    /// The patch with the envelope of each trace along a dimension
    /// (`Patch.envelope`), the magnitude of its analytic signal. A sample
    /// not finite leaves its trace NaN.
    ///
    /// ```
    /// # use dasrust::{Attrs, Data, Patch, Ratio, exact_time, manager};
    /// # let time = exact_time(0, Ratio::from_integer(500_000_000), 4)?;
    /// # let coords = manager(&["time"], vec![("time", None, time)])?;
    /// # let data = Data::from_vec(vec![1.0, 0.0, -1.0, 0.0], vec![4])?;
    /// # let patch = Patch::new(data, coords, Attrs::new())?;
    /// let envelope = patch.envelope("time")?;
    /// # assert!(envelope.view::<f64>()?.iter().all(|v| (v - 1.0).abs() < 1e-12));
    /// # Ok::<(), dasrust::Error>(())
    /// ```
    pub fn envelope(&self, dim: &str) -> Result<Patch> {
        self.analytic(dim, "envelope", Spectral::Envelope, "envelope")
    }

    fn analytic(&self, dim: &str, name: &'static str, op: Spectral, kind: &str) -> Result<Patch> {
        even(self.coords(), dim, name)?;
        let axis = self.coords().axis(dim)?;
        let float = self.data().number()?;
        if float.is_complex() {
            let message = format!("{name} takes real samples, and these are complex.");
            return Err(refused(Kind::Value, message));
        }
        let made = dtype_of(op.float_out(float));
        let call = Call::new(name, "1.0").given("dim", dim);
        let attrs = self.attrs().restated("data_type", kind.into());
        self.processed(&attrs, self.coords().clone(), &call, made, move |data| {
            transformed(data.numbers()?, &[(axis, op.clone())])
        })
    }
}
