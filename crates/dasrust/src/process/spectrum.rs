//! `Patch.dft` and `Patch.idft`: the coordinates and attrs of a spectrum,
//! what it keeps to be inverted by, and the transforms of its axes, one
//! after another.

use std::sync::Arc;

use dasrust_core::coords::Coord;
use dasrust_core::coords::build::{Range, Step, range_coord};
use dasrust_core::error::Kind;
use dasrust_core::kernels::dense::Dense;
use dasrust_core::kernels::lanes;
use dasrust_core::kernels::ops::Float;
use dasrust_core::kernels::spectral::Spectral;
use dasrust_core::manager::CoordManager;
use dasrust_core::manager::build::{Input, get_coord_manager};
use dasrust_core::manager::reshape::{disassociate, drop_coords, nested};
use dasrust_core::units::{self, registry::Reads};
use dasrust_core::values::text::{py_repr, py_tuple};
use dasrust_core::values::{FloatTy, Num};
use ndarray::{ArrayD, IxDyn};

use super::call::{Arg, Call};
use super::dims::Dims;
use super::grown::{extended, extra};
use super::rate::{Spaced, even, spaced};
use super::units::pints;
use super::{PLACED, by_float, refused};
use crate::attrs::{Attrs, Value};
use crate::coords::MAX_INDEX_RUNS;
use crate::data::Data;
use crate::error::Result;
use crate::patch::Patch;
use crate::select::{Samples, iselect_indexers};

/// The options of `Patch::dft`, dascore's defaults by `Default`. Its
/// amplitude and density outputs are not offered.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Dft {
    real: Real,
    pad: bool,
}

/// The dimension whose transform is one-sided.
#[derive(Clone, Debug)]
enum Real {
    None,
    Last,
    Along(String),
}

impl Default for Dft {
    fn default() -> Dft {
        Dft {
            real: Real::None,
            pad: true,
        }
    }
}

impl Dft {
    /// Transform the last of the dimensions as real samples, keeping the
    /// frequencies from zero up.
    pub fn real(mut self) -> Dft {
        self.real = Real::Last;
        self
    }

    /// As `real`, along one of the dimensions by name.
    pub fn real_along(mut self, dim: &str) -> Dft {
        self.real = Real::Along(dim.into());
        self
    }

    /// Whether each dimension is padded with zeros to a length its
    /// transform is quick at.
    pub fn pad(mut self, pad: bool) -> Dft {
        self.pad = pad;
        self
    }
}

/// What dascore calls the frequencies of a dimension.
fn forward(dim: &str) -> String {
    match dim.strip_prefix("ift_") {
        Some(held) => held.into(),
        None => format!("ft_{dim}"),
    }
}

/// The dimension dascore gives the frequencies `dim` back to.
fn inverse(dim: &str) -> String {
    match dim.strip_prefix("ft_") {
        Some(held) => held.into(),
        None => format!("ift_{dim}"),
    }
}

/// Where a coordinate riding a dimension waits while it is transformed.
fn parked(dim: &str, name: &str) -> String {
    format!("_{dim}_associated_{name}")
}

/// Where the labels of a dimension wait while it is padded.
fn unpadded(dim: &str) -> String {
    format!("_{dim}_unpadded")
}

impl Patch {
    /// The patch with the discrete Fourier transform along a dimension, or
    /// along several (`Patch.dft`): complex samples of the data's
    /// precision, scaled by the dimensions' steps, at the frequencies
    /// `ft_{dim}`, in order. The old labels and what rides them stay beside
    /// the patch for `idft`; a coordinate of several dimensions is dropped.
    /// The data units are multiplied by the dimensions'. A dimension
    /// already transformed is left so.
    ///
    /// ```
    /// # use dasrust::{Attrs, Data, Patch, Ratio, exact_time, manager};
    /// use dasrust::{Dft, Dims};
    /// # let time = exact_time(0, Ratio::from_integer(500_000_000), 4)?;
    /// # let coords = manager(&["time"], vec![("time", None, time)])?;
    /// # let data = Data::from_vec(vec![1.0, 2.0, 0.0, 4.0], vec![4])?;
    /// # let patch = Patch::new(data, coords, Attrs::new())?;
    ///
    /// let spectrum = patch.dft("time", &Dft::default().real())?;
    /// let back = spectrum.idft(Dims::All)?;
    /// # assert_eq!(spectrum.dims(), ["ft_time"]);
    /// # assert_eq!(back.shape(), [4]);
    /// # Ok::<(), dasrust::Error>(())
    /// ```
    pub fn dft(&self, dims: impl Into<Dims>, options: &Dft) -> Result<Patch> {
        let given = dims.into();
        let (mut dims, held) = (given.names(self.dims()), self.coords());
        known(&dims, &held.names())?;
        let (real, shown) = match &options.real {
            Real::None => (None, Arg::Null),
            Real::Last => (dims.last().cloned(), Arg::Bool(true)),
            Real::Along(dim) => (Some(dim.clone()), dim.as_str().into()),
        };
        let call = Call::new("dft", "1.1")
            .given("dim", given.arg())
            .option("real", shown, Arg::Null)
            .option("pad", Arg::Bool(options.pad), Arg::Bool(true))
            .option("output", "FFT".into(), "FFT".into())
            .option("db", Arg::Bool(false), Arg::Bool(false));
        dims.retain(|dim| held.dims.contains(dim) || !held.dims.contains(&format!("ft_{dim}")));
        let real = real.filter(|real| dims.contains(real));
        if dims.is_empty() {
            return Ok(self.clone());
        }
        once(&dims)?;
        for dim in &dims {
            if held.coord(dim)?.length()? == 0 {
                let message = format!("dft cannot transform {dim}; the dimension is empty.");
                return Err(refused(Kind::Coord, message));
            }
            even(held, dim, "dft")?;
            unheld(held, &forward(dim))?;
        }
        if let Some(real) = &real {
            // the one-sided transform is the first to run, and named last
            dims.retain(|dim| dim != real);
            dims.push(real.clone());
        }
        if options.pad {
            let padded = dims.iter().map(|dim| (dim.as_str(), "fft".into()));
            self.named(&padded.collect::<Vec<_>>())?;
        }
        let (mut dense, mut float) = self.data().numbers()?;
        if real.is_some() && float.is_complex() {
            return Err(refused(Kind::Type, "x must be a real sequence"));
        }
        let pads = match options.pad {
            true => extra(held, &dims)?,
            false => vec![0; dims.len()],
        };
        let padded = extended(held, &dims, &pads)?;
        let steps = steps(&padded, &dims)?;
        let coords = spectral(
            &padded,
            &dims,
            &steps,
            real.as_ref(),
            options.pad.then_some(held),
        )?;
        let attrs = self.spectral_attrs(&dims)?;
        let step: f64 = steps.iter().map(|step| step.as_f64()).product();
        for (dim, pad) in dims.iter().zip(&pads).rev() {
            let op = Spectral::Dft {
                pad: (0, *pad),
                real: real.as_ref() == Some(dim),
                // scaled once transformed along every one
                step: if *dim == dims[0] { step } else { 1.0 },
            };
            (dense, float) = transformed(&dense, float, held.axis(dim)?, &op)?;
        }
        let data = Data::made(dense, float)?;
        self.processed(&attrs, coords, data, &call)
    }

    /// The inverse of `dft` (`Patch.idft`), along the dimensions named, as
    /// `time` or as `ft_time`, or with `Dims::All` along every one
    /// transformed: its labels, what rode them, its data type and units
    /// given back, and its padding taken off. The samples are real where a
    /// transform was one-sided, complex otherwise. The frequencies must be
    /// those `dft` gave.
    pub fn idft(&self, dims: impl Into<Dims>) -> Result<Patch> {
        let (given, held) = (dims.into(), self.coords());
        let call = Call::new("idft", "1.1").option("dim", given.arg(), Arg::Null);
        if let Some(Value::Str(output)) = self.attrs().get("_dft_output")
            && &**output != "FFT"
        {
            let message = format!(
                "Only dft(output='FFT') can be inverted with idft, not {}.",
                py_repr(output)
            );
            return Err(refused(Kind::Value, message));
        }
        let mut dims = match &given {
            Dims::All => (held.dims.iter())
                .filter(|dim| dim.starts_with("ft_"))
                .cloned()
                .collect(),
            named => named.names(&held.dims),
        };
        for dim in &mut dims {
            if !held.dims.contains(dim) {
                *dim = forward(dim);
            }
        }
        known(&dims, &held.dims)?;
        once(&dims)?;
        let mut real = None;
        for dim in &dims {
            unheld(held, &inverse(dim))?;
            even(held, dim, "idft")?;
            if held
                .coord(dim)?
                .min()?
                .is_some_and(|min| min.as_f64() == 0.0)
                && real.replace(dim.clone()).is_some()
            {
                return Err(refused(Kind::Assertion, "only one real axis allowed."));
            }
        }
        if let Some(real) = &real {
            dims.retain(|dim| dim != real);
            dims.push(real.clone());
        }
        let (restored, pads) = restored(self, &dims, real.as_ref())?;
        let news: Vec<String> = dims.iter().map(|dim| inverse(dim)).collect();
        let steps = steps(&restored, &news)?;
        let mut step: f64 = steps.iter().map(|step| step.as_f64()).product();
        let keeps: Vec<(&str, Samples)> = (news.iter().zip(&pads))
            .filter(|(_, pad)| **pad > 0)
            .map(|(dim, pad)| (dim.as_str(), Samples::Range(Some(0), Some(-(*pad as i64)))))
            .collect();
        let coords = match keeps.is_empty() {
            true => restored.clone(),
            false => iselect_indexers(&restored, &keeps)?.0,
        };
        let (mut dense, mut float) = self.data().numbers()?;
        if !float.is_complex() && !dims.is_empty() {
            dense = by_float!(float, T => lanes::complex_dense_of(
                lanes::view::<T>(&dense).expect(PLACED).mapv(|v| v.into())
            ));
            float = float.complex();
        }
        for ((dim, new), pad) in dims.iter().zip(&news).zip(&pads) {
            let size = restored.coord(new)?.length()?;
            let op = Spectral::Idft {
                real: real.as_ref() == Some(dim),
                step: std::mem::replace(&mut step, 1.0),
                size: Some(size),
                keep: Some((0, size - pad)),
            };
            (dense, float) = transformed(&dense, float, held.axis(dim)?, &op)?;
        }
        let mut attrs = self.attrs_along(dims.iter(), false)?;
        if let Some(kind) = attrs.get("_pre_dft_data_type").cloned() {
            attrs = attrs.restated("data_type", kind);
        }
        let attrs = attrs.without(&["_pre_dft_data_type", "_dft_output", "_dft_padded"]);
        let data = Data::made(dense, float)?;
        self.processed(&attrs, coords, data, &call)
    }

    /// The attrs of a spectrum along these dimensions (`_get_dft_attrs`).
    fn spectral_attrs(&self, dims: &[String]) -> Result<Attrs> {
        let mut attrs = self.attrs_along(dims.iter(), false)?;
        if let Some(kind) = attrs.get("data_type").cloned() {
            attrs = attrs.noted("_pre_dft_data_type", kind);
        }
        let attrs = attrs.restated("data_type", "fourier_transform".into());
        Ok(attrs.noted("_dft_output", "FFT".into()))
    }
}

/// `op` run along an axis of samples of `float`, and the float it makes.
pub(super) fn transformed(
    dense: &Dense,
    float: Float,
    axis: usize,
    op: &Spectral,
) -> Result<(Dense, Float)> {
    let made = op.float_out(float);
    if dense.size() == 0 {
        let mut shape = dense.shape().to_vec();
        shape[axis] = op.length(shape[axis]);
        let shape = IxDyn(&shape);
        let none = by_float!(made.real(), T => match made.is_complex() {
            true => lanes::complex_dense_of::<T>(ArrayD::default(shape)),
            false => lanes::dense_of::<T>(ArrayD::default(shape)),
        });
        return Ok((none, made));
    }
    let out = op.run_any(dense, axis, float).ok_or_else(|| {
        let message = format!("No such transform of {} samples.", dense.shape()[axis]);
        refused(Kind::Value, message)
    })?;
    Ok((out, made))
}

/// Refuse to make a dimension the patch has: what `stft` gives has the
/// windows along the dimension, beside their frequencies.
fn unheld(coords: &CoordManager, made: &str) -> Result<()> {
    match coords.dims.iter().any(|held| held == made) {
        true => Err(refused(
            Kind::CoordData,
            format!("The patch already has a dimension {made}."),
        )),
        false => Ok(()),
    }
}

/// Refuse names not among those `held` (`check_patch_coords`).
fn known(names: &[String], held: &[String]) -> Result<()> {
    let mut gone: Vec<&String> = names.iter().filter(|name| !held.contains(name)).collect();
    if gone.is_empty() {
        return Ok(());
    }
    gone.sort();
    gone.dedup();
    let gone = py_tuple(&gone);
    let message = format!("patch is missing required coordinates: {gone}");
    Err(refused(Kind::PatchCoordinate, message))
}

/// Refused where a dimension is named twice, as dascore refuses the
/// coordinates of its result.
fn once(dims: &[String]) -> Result<()> {
    let twice = (dims.iter().enumerate()).find(|(at, dim)| dims[..*at].contains(dim));
    match twice {
        None => Ok(()),
        Some((_, dim)) => {
            let message = format!("{dim} is named twice; a dimension is transformed once.");
            Err(refused(Kind::Parameter, message))
        }
    }
}

/// The steps of evenly sampled dimensions as numbers: Python's, or numpy's
/// seconds along times.
fn steps(coords: &CoordManager, dims: &[String]) -> Result<Vec<Num>> {
    let step = |dim: &String| {
        let step = match spaced(coords, dim)? {
            Spaced::Step(step, true) => Num::Float(step, FloatTy::F64),
            Spaced::Step(step, false) => Num::PyFloat(step),
            Spaced::Labels(_) => {
                let message = format!("Coordinate {dim} is not evenly sampled.");
                return Err(refused(Kind::Coord, message));
            }
        };
        // a coordinate riding a dimension is none
        coords.axis(dim)?;
        Ok(step)
    };
    dims.iter().map(step).collect()
}

/// An input put among others, in the place of one of its name.
fn put(inputs: &mut Vec<Input>, input: Input) {
    match inputs.iter_mut().find(|held| held.name == input.name) {
        Some(held) => *held = input,
        None => inputs.push(input),
    }
}

/// The coordinates of the spectrum along `dims` of data on `padded` ones
/// (`_get_dft_new_coords`), `original` before they were.
fn spectral(
    padded: &CoordManager,
    dims: &[String],
    steps: &[Num],
    real: Option<&String>,
    original: Option<&CoordManager>,
) -> Result<CoordManager> {
    let mut riding: Vec<(&str, &str)> = vec![];
    for entry in &padded.entries {
        if let [dim] = &entry.dims[..]
            && dims.contains(dim)
            && !dims.contains(&entry.name)
        {
            riding.push((&entry.name, dim));
        }
    }
    let mut names = dims.to_vec();
    names.extend(riding.iter().map(|(name, _)| name.to_string()));
    let held = disassociate(&Arc::new(padded.clone()), &names, MAX_INDEX_RUNS)?;
    let mut inputs: Vec<Input> = held.entries.iter().map(Input::of).collect();
    for (name, dim) in riding {
        let to = parked(dim, name);
        if inputs.iter().any(|input| input.name == to) {
            let message = format!(
                "The coordinate {} of dimension {} cannot be kept for the inverse transform: {} \
                 is where it would go, and that is taken. Rename one of them.",
                py_repr(name),
                py_repr(dim),
                py_repr(&to)
            );
            return Err(refused(Kind::Patch, message));
        }
        let at = inputs.iter().position(|input| input.name == name);
        let mut input = inputs.remove(at.expect("a rider set aside"));
        input.name = to;
        inputs.push(input);
    }
    for (dim, step) in dims.iter().zip(steps) {
        let coord = padded.coord(dim)?;
        let made = frequencies(coord, *step, real == Some(dim))?;
        let name = forward(dim);
        put(&mut inputs, nested(&name, vec![name.clone()], made));
        if let Some(original) = original {
            let labels = original.coord(dim)?.clone();
            put(&mut inputs, nested(&unpadded(dim), vec![], labels));
        }
    }
    let renamed = |dim: &String| match dims.contains(dim) {
        true => forward(dim),
        false => dim.clone(),
    };
    let dims = padded.dims.iter().map(renamed).collect();
    Ok(get_coord_manager(
        &inputs,
        Some(dims),
        None,
        &[],
        MAX_INDEX_RUNS,
    )?)
}

/// The frequencies of the transform of samples `step` apart, from zero
/// where it is one-sided.
fn frequencies(coord: &Coord, step: Num, real: bool) -> Result<Coord> {
    let n = coord.length()? as i128;
    let apart = (Num::PyFloat(1.0) / (Num::PyInt(n) * step)?)?;
    let at = |bin: i128| Num::PyInt(bin) * apart;
    let (start, stop) = match real {
        true => (Num::PyInt(0), at(n / 2 + 1)?),
        false => (at(-(n / 2))?, at((n - 1) / 2 + 1)?),
    };
    let units = match coord.units() {
        None => None,
        Some(units) => {
            let made = units::frequency(units, &mut Reads::default());
            Some(Arc::from(made.ok_or_else(|| pints(units))?))
        }
    };
    let range = Range::new(Some(start), Some(stop), Some(Step::Num(apart)), None);
    Ok(range_coord(&range, units, None)?.into())
}

/// The coordinates a spectrum along `dims` came from, padded as it was
/// transformed, and the samples each of the dimensions was padded by
/// (`_get_idft_coords_and_sizes`).
fn restored(
    patch: &Patch,
    dims: &[String],
    real: Option<&String>,
) -> Result<(CoordManager, Vec<usize>)> {
    let held = disassociate(&Arc::new(patch.coords().clone()), dims, MAX_INDEX_RUNS)?;
    if dims.iter().any(|dim| held.entry(&inverse(dim)).is_none()) {
        let message = "Currently, IDFT can only be performed on patches which have been \
            transformed to Fourier domain with dft method.";
        return Err(refused(Kind::NotImplemented, message));
    }
    let mut inputs: Vec<Input> = held.entries.iter().map(Input::of).collect();
    let mut pads = vec![];
    for dim in dims {
        let new = inverse(dim);
        let coord = held.coord(&new)?;
        let length = coord.length()?;
        let bins = match real == Some(dim) {
            true => length / 2 + 1,
            false => length,
        };
        let found = patch.shape()[patch.coords().axis(dim)?];
        if found != bins {
            let message = format!(
                "The transform of {length} samples along {new} has {bins} frequencies, not \
                 {found}: idft takes a spectrum as dft gave it."
            );
            return Err(refused(Kind::CoordData, message));
        }
        put(&mut inputs, nested(&new, vec![new.clone()], coord.clone()));
        let prefix = parked(&new, "");
        let riders: Vec<&str> = (held.entries.iter())
            .filter_map(|entry| entry.name.strip_prefix(&prefix))
            .collect();
        for name in riders {
            let at = parked(&new, name);
            let coord = held.coord(&at)?.clone();
            inputs.retain(|input| input.name != at);
            put(&mut inputs, nested(name, vec![new.clone()], coord));
        }
        let at = unpadded(&new);
        pads.push(match held.entry(&at) {
            None => 0,
            Some(entry) => {
                inputs.retain(|input| input.name != at);
                length.saturating_sub(entry.coord.length()?)
            }
        });
    }
    let renamed = |dim: &String| match dims.contains(dim) {
        true => inverse(dim),
        false => dim.clone(),
    };
    let made = patch.dims().iter().map(renamed).collect();
    let made = get_coord_manager(&inputs, Some(made), None, &[], MAX_INDEX_RUNS)?;
    let (made, _) = drop_coords(&Arc::new(made), dims)?;
    Ok((Arc::unwrap_or_clone(made), pads))
}
