//! `Patch.dft` and `Patch.idft`: the coordinates and attrs of a spectrum,
//! what it keeps to be inverted by, and the transforms of its axes, one
//! after another.

use std::sync::Arc;

use dasrust_core::coords::Coord;
use dasrust_core::coords::build::Step;
use dasrust_core::coords::index::Slice;
use dasrust_core::error::Kind;
use dasrust_core::kernels::dense::Dense;
use dasrust_core::kernels::lanes;
use dasrust_core::kernels::ops::Float;
use dasrust_core::kernels::spectral::Spectral;
use dasrust_core::manager::build::Input;
use dasrust_core::manager::index::{Item, index_coord};
use dasrust_core::manager::reshape::{disassociate, drop_coords, nested};
use dasrust_core::manager::{CoordManager, Entry};
use dasrust_core::units::{self, registry::Reads};
use dasrust_core::values::text::{py_repr, py_tuple};
use dasrust_core::values::{FloatTy, Num};
use ndarray::{ArrayD, IxDyn};

use super::built::{built, put};
use super::call::{Arg, Call};
use super::dims::Dims;
use super::grown::{about_zero, extended, extra};
use super::rate::{Spaced, even, seconds, spaced};
use super::units::pints;
use super::{PLACED, by_float, refused};
use crate::attrs::{Attrs, TRANSFORMS, Value};
use crate::coords::MAX_INDEX_RUNS;
use crate::data::{Data, dtype_of};
use crate::error::Result;
use crate::patch::Patch;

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
pub(super) fn forward(dim: &str) -> String {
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

/// What `dft` notes of the samples until they are back, as dascore does.
const NOTES: [&str; 3] = ["_pre_dft_data_type", "_dft_output", "_dft_padded"];

/// The data type `dft` gives a spectrum.
const SPECTRUM: &str = "fourier_transform";

/// The transforms `dft` ran on the samples that `idft` has not undone, in
/// the order they ran (`TRANSFORMS`): the dimension each made, and whether
/// the samples it was given were complex. None where nothing is noted, as in
/// a spectrum dascore made.
#[derive(Clone, Debug, Default, PartialEq)]
struct Transforms(Vec<(String, bool)>);

impl Transforms {
    /// Those of an attr, a line each, as a patch of Python keeps no attr
    /// of several values. One that does not read is of complex samples.
    fn noted(attrs: &Attrs) -> Option<Transforms> {
        let lines = match attrs.get(TRANSFORMS)? {
            Value::Str(lines) => lines.clone(),
            _ => "".into(),
        };
        let one = |line: &str| match line.split_once(' ') {
            Some(("real", dim)) => (dim.to_string(), false),
            Some(("complex", dim)) => (dim.to_string(), true),
            _ => (line.to_string(), true),
        };
        Some(Transforms(lines.split('\n').map(one).collect()))
    }

    fn note(&self) -> Value {
        let kind = |complex: bool| if complex { "complex" } else { "real" };
        let lines = (self.0.iter()).map(|(dim, complex)| format!("{} {dim}", kind(*complex)));
        lines.collect::<Vec<_>>().join("\n").into()
    }

    /// The place of the last that made `dim`.
    fn at(&self, dim: &str) -> Option<usize> {
        self.0.iter().rposition(|(made, _)| made == dim)
    }

    /// Whether the inverse along `dims` may give real samples back, as that
    /// of a one-sided spectrum does: the first of its transforms was given
    /// real ones, and every one that ran after it is undone too. Of a
    /// dimension not noted, as one renamed, it may unless the samples were
    /// complex from the start.
    fn gives_real(&self, dims: &[String]) -> bool {
        let places: Option<Vec<usize>> = dims.iter().map(|dim| self.at(dim)).collect();
        match places {
            None => self.0.first().is_none_or(|(_, complex)| !complex),
            Some(places) => places.iter().min().is_none_or(|&first| {
                !self.0[first].1 && (first..self.0.len()).all(|k| places.contains(&k))
            }),
        }
    }

    /// Without those that made `dims`. What came after one is now as if it
    /// had been given the samples that one was.
    fn undone(mut self, dims: &[String]) -> Transforms {
        for dim in dims {
            if let Some(at) = self.at(dim) {
                let (_, complex) = self.0.remove(at);
                if let Some(next) = self.0.get_mut(at) {
                    next.1 &= complex;
                }
            }
        }
        self
    }
}

/// The transforms noted of patches merged into one: where they differ,
/// those of the first that notes any, all taken as of complex samples,
/// whose half no inverse takes.
#[cfg(feature = "spool")]
pub(crate) fn merged_transforms(members: &[&Attrs]) -> Option<Value> {
    let mut held = members.iter().filter_map(|attrs| Transforms::noted(attrs));
    let mut first = held.next()?;
    if held.any(|other| other != first) {
        first.0.iter_mut().for_each(|(_, complex)| *complex = true);
    }
    Some(first.note())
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
            .option("pad", options.pad, true)
            .option("output", "FFT", "FFT")
            .option("db", false, false);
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
        let float = self.data().number()?;
        let pads = match options.pad {
            true => extra(held, &dims)?,
            false => vec![0; dims.len()],
        };
        let labels = dims.iter().zip(&pads);
        let labels = labels.map(|(dim, pad)| extended(held, dim, *pad));
        let labels = labels.collect::<Result<Vec<_>>>()?;
        let steps = steps(held, &dims)?;
        if real.is_some() && float.is_complex() {
            return Err(refused(Kind::Type, "x must be a real sequence"));
        }
        let coords = spectral(held, &dims, &labels, &steps, real.as_ref(), options.pad)?;
        let attrs = self.spectral_attrs(&dims)?;
        // the integral over the samples' places, in whatever order they are
        let step: f64 = steps.iter().map(|step| step.as_f64().abs()).product();
        let ops = dims.iter().zip(&pads).rev().map(|(dim, pad)| {
            let op = Spectral::Dft {
                pad: (0, *pad),
                real: real.as_ref() == Some(dim),
                // scaled once transformed along every one
                step: if *dim == dims[0] { step } else { 1.0 },
            };
            Ok((held.axis(dim)?, op))
        });
        let ops = ops.collect::<Result<Vec<_>>>()?;
        let made = dtype_of(float_after(float, &ops));
        self.processed(&attrs, coords, &call, made, move |data| {
            transformed(data.numbers()?, &ops)
        })
    }

    /// The inverse of `dft` (`Patch.idft`), along the dimensions named, as
    /// `time` or as `ft_time`, or with `Dims::All` along every one
    /// transformed: its labels, what rode them and its units given back, its
    /// data type with the last of them, and its padding taken off. The
    /// samples are real where a transform was one-sided, and complex
    /// otherwise, as of a dimension of one sample. The frequencies must be
    /// those `dft` gave. Samples once real are no more so while another
    /// dimension is transformed, so a one-sided transform is the last to be
    /// inverted, or inverted with the others.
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
            if one_sided(held.coord(dim)?)? && real.replace(dim.clone()).is_some() {
                return Err(refused(Kind::Assertion, "only one real axis allowed."));
            }
        }
        if let Some(real) = &real {
            dims.retain(|dim| dim != real);
            dims.push(real.clone());
        }
        let (coords, sizes) = restored(held, &dims, real.as_ref())?;
        if let Some(real) = &real {
            whole(held, real, &dims)?;
        }
        let noted = Transforms::noted(self.attrs());
        if let (Some(real), Some(noted)) = (&real, &noted)
            && !noted.gives_real(&dims)
        {
            let message = format!(
                "{real} holds no frequencies below zero, and the samples along {} are complex, \
                 which need them: idft takes a spectrum as dft gave it.",
                inverse(real)
            );
            return Err(refused(Kind::CoordData, message));
        }
        let news: Vec<String> = dims.iter().map(|dim| inverse(dim)).collect();
        let mut step = 1.0;
        for ((dim, new), size) in dims.iter().zip(&news).zip(&sizes) {
            let own = steps(&coords, std::slice::from_ref(new))?[0].as_f64();
            let own = match spaced(held, dim)? {
                Spaced::Step(apart, _) => scaled_by(coords.coord(new)?, own, apart, *size)?,
                Spaced::Labels(_) => own,
            };
            step *= own.abs();
        }
        let float = self.data().number()?;
        let mut ops = vec![];
        for ((dim, new), size) in dims.iter().zip(&news).zip(&sizes) {
            let op = Spectral::Idft {
                real: real.as_ref() == Some(dim),
                step: std::mem::replace(&mut step, 1.0),
                size: Some(*size),
                keep: Some((0, coords.coord(new)?.length()?)),
            };
            ops.push((held.axis(dim)?, op));
        }
        let mut attrs = self.attrs_along(dims.iter(), false)?;
        let left = noted.unwrap_or_default().undone(&dims);
        if left.0.iter().any(|(made, _)| coords.dims.contains(made)) {
            // a spectrum still
            attrs = attrs.noted(TRANSFORMS, left.note());
        } else {
            if let Some(kind) = attrs.get(NOTES[0]).cloned() {
                attrs = attrs.restated("data_type", kind);
            }
            attrs = attrs.without(&NOTES).without(&[TRANSFORMS]);
        }
        let made = match ops.is_empty() {
            true => float,
            false => float_after(float.complex(), &ops),
        };
        self.processed(&attrs, coords, &call, dtype_of(made), move |data| {
            let samples = match ops.is_empty() {
                true => data.numbers()?,
                false => complexes(data)?,
            };
            transformed(samples, &ops)
        })
    }

    /// The attrs of a spectrum along these dimensions (`_get_dft_attrs`),
    /// transformed from the last to the first: the data type of the samples
    /// is noted, but where it is only what an earlier `dft` made of the one
    /// it noted, and so are the transforms.
    fn spectral_attrs(&self, dims: &[String]) -> Result<Attrs> {
        let mut attrs = self.attrs_along(dims.iter(), false)?;
        let mut noted = Transforms::noted(&attrs).unwrap_or_default();
        let still = noted.0.iter().any(|(made, _)| self.dims().contains(made));
        let kind = attrs.get("data_type").cloned();
        let own = still && attrs.get(NOTES[0]).is_some() && kind == Some(SPECTRUM.into());
        if let Some(kind) = kind.filter(|_| !own) {
            attrs = attrs.noted(NOTES[0], kind);
        }
        let mut complex = self.data().number()?.is_complex();
        for dim in dims.iter().rev() {
            noted.0.push((forward(dim), complex));
            complex = true;
        }
        let attrs = attrs.restated("data_type", SPECTRUM.into());
        let attrs = attrs.noted("_dft_output", "FFT".into());
        Ok(attrs.noted(TRANSFORMS, noted.note()))
    }
}

/// The samples as complex numbers, real ones beside zeros.
pub(super) fn complexes(data: &Data) -> Result<(Dense, Float)> {
    let (dense, float) = data.numbers()?;
    if float.is_complex() {
        return Ok((dense, float));
    }
    let made = by_float!(float, T => {
        let held = lanes::view::<T>(&dense).expect(PLACED);
        lanes::complex_dense_of(held.mapv(|v| v.into()))
    });
    Ok((made, float.complex()))
}

/// The float these transforms make of samples of `float`.
fn float_after(float: Float, ops: &[(usize, Spectral)]) -> Float {
    ops.iter().fold(float, |float, (_, op)| op.float_out(float))
}

/// Transforms, each along an axis, run in turn on samples of a float.
pub(super) fn transformed(
    (mut dense, mut float): (Dense, Float),
    ops: &[(usize, Spectral)],
) -> Result<Data> {
    for (axis, op) in ops {
        (dense, float) = transform(&dense, float, *axis, op)?;
    }
    Data::made(dense, float)
}

/// `op` run along an axis of samples of `float`, and the float it makes.
fn transform(dense: &Dense, float: Float, axis: usize, op: &Spectral) -> Result<(Dense, Float)> {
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
/// windows along the dimension, beside their frequencies, and what
/// `correlate` gives its sources beside the traces.
pub(super) fn unheld(coords: &CoordManager, made: &str) -> Result<()> {
    match coords.dims.iter().any(|held| held == made) {
        true => Err(refused(
            Kind::CoordData,
            format!("The patch already has a dimension {made}."),
        )),
        false => Ok(()),
    }
}

/// Refuse names not among those `held` (`check_patch_coords`).
pub(super) fn known(names: &[String], held: &[String]) -> Result<()> {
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
pub(super) fn steps(coords: &CoordManager, dims: &[String]) -> Result<Vec<Num>> {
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

/// The step a transform of `size` samples along `coord` was scaled by, as
/// its frequencies, `apart` from one another, tell: `step`, the coordinate's
/// own, or the one it shows, cut to whole nanoseconds, which dascore takes.
pub(super) fn scaled_by(coord: &Coord, step: f64, apart: f64, size: usize) -> Result<f64> {
    let told = 1.0 / (apart * size as f64);
    let shown = coord.numeric().and_then(|c| c.step).map(seconds);
    let shown = shown.transpose()?.unwrap_or(step);
    Ok(match (told - shown).abs() < (told - step).abs() {
        true => shown,
        false => step,
    })
}

/// The coordinates of the spectrum along `dims` (`_get_dft_new_coords`),
/// each with the `labels` of its samples, padding included; where they are
/// `padded` the dimensions' own stay too. What rides a dimension is kept as
/// it is, without the blanks dascore puts after it.
pub(super) fn spectral(
    coords: &CoordManager,
    dims: &[String],
    labels: &[Coord],
    steps: &[Num],
    real: Option<&String>,
    padded: bool,
) -> Result<CoordManager> {
    let mut riding: Vec<(&str, &str)> = vec![];
    for entry in &coords.entries {
        if let [dim] = &entry.dims[..]
            && dims.contains(dim)
            && !dims.contains(&entry.name)
        {
            riding.push((&entry.name, dim));
        }
    }
    let mut names = dims.to_vec();
    names.extend(riding.iter().map(|(name, _)| name.to_string()));
    let held = disassociate(&Arc::new(coords.clone()), &names, MAX_INDEX_RUNS)?;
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
    for ((dim, labels), step) in dims.iter().zip(labels).zip(steps) {
        let made = frequencies(labels, *step, real == Some(dim))?;
        let name = forward(dim);
        put(&mut inputs, nested(dim, vec![], labels.clone()));
        put(&mut inputs, nested(&name, vec![name.clone()], made));
        if padded {
            let own = coords.coord(dim)?.clone();
            put(&mut inputs, nested(&unpadded(dim), vec![], own));
        }
    }
    let renamed = |dim: &String| match dims.contains(dim) {
        true => forward(dim),
        false => dim.clone(),
    };
    let dims = coords.dims.iter().map(renamed).collect();
    built(&inputs, dims)
}

/// Whether frequencies are those of a one-sided transform: from zero up,
/// or down of falling labels. One of a single sample is as good as a
/// two-sided one, whose samples may be complex.
fn one_sided(frequencies: &Coord) -> Result<bool> {
    let labels = frequencies.labels()?;
    Ok(labels.len() > 1 && labels.get(0).as_f64() == 0.0)
}

/// The frequencies of the transform of samples `step` apart, from zero
/// where it is one-sided.
pub(super) fn frequencies(coord: &Coord, step: Num, real: bool) -> Result<Coord> {
    let n = coord.length()?;
    let apart = (Num::PyFloat(1.0) / (Num::PyInt(n as i128) * step)?)?;
    let units = match coord.units() {
        None => None,
        Some(units) => {
            let made = units::frequency(units, &mut Reads::default());
            Some(Arc::from(made.ok_or_else(|| pints(units))?))
        }
    };
    let (before, count) = if real { (0, n / 2 + 1) } else { (n / 2, n) };
    about_zero(Num::PyInt(0), Step::Num(apart), before, count, units)
}

/// Refuses the inverse of the one-sided spectrum along `real` by itself while
/// a dimension not in `dims` is transformed: the samples are complex then,
/// and half of what gives them is not there.
pub(super) fn whole(coords: &CoordManager, real: &str, dims: &[String]) -> Result<()> {
    let left = |dim: &&String| dim.starts_with("ft_") && !dims.contains(dim);
    let Some(left) = coords.dims.iter().find(left) else {
        return Ok(());
    };
    let message = format!(
        "{real} holds the frequencies from zero up, half of what its samples have while {left} \
         is transformed. Invert {} before it, or with it.",
        inverse(left)
    );
    Err(refused(Kind::Parameter, message))
}

/// The first `kept` labels of a coordinate.
fn cut(coord: &Coord, kept: usize) -> Result<Coord> {
    if coord.length()? <= kept {
        return Ok(coord.clone());
    }
    let stop = Some(kept as i64);
    let slice = Item::Plain(Slice { stop, ..Slice::ALL });
    Ok(index_coord(coord, &slice, MAX_INDEX_RUNS)?)
}

/// The coordinates a spectrum along `dims` came from, and the samples each
/// of the dimensions was transformed at, padding included
/// (`_get_idft_coords_and_sizes`).
pub(super) fn restored(
    coords: &CoordManager,
    dims: &[String],
    real: Option<&String>,
) -> Result<(CoordManager, Vec<usize>)> {
    let held = disassociate(&Arc::new(coords.clone()), dims, MAX_INDEX_RUNS)?;
    if dims.iter().any(|dim| held.entry(&inverse(dim)).is_none()) {
        let message = "Currently, IDFT can only be performed on patches which have been \
            transformed to Fourier domain with dft method.";
        return Err(refused(Kind::NotImplemented, message));
    }
    let mut entries = held.entries.clone();
    let mut back = |from: &str, name: &str, dim: &str, coord: Coord| {
        entries.retain(|entry| entry.name != from);
        let entry = Entry {
            name: name.into(),
            dims: vec![dim.into()],
            coord,
        };
        match entries.iter_mut().find(|held| held.name == name) {
            Some(held) => *held = entry,
            None => entries.push(entry),
        }
    };
    let mut sizes = vec![];
    for dim in dims {
        let new = inverse(dim);
        let coord = held.coord(&new)?;
        let length = coord.length()?;
        let bins = match real == Some(dim) {
            true => length / 2 + 1,
            false => length,
        };
        let found = coords.coord(dim)?.length()?;
        if found != bins {
            let message = format!(
                "The transform of {length} samples along {new} has {bins} frequencies, not \
                 {found}: idft takes a spectrum as dft gave it."
            );
            return Err(refused(Kind::CoordData, message));
        }
        let at = unpadded(&new);
        let kept = match held.entry(&at) {
            Some(entry) => entry.coord.length()?,
            None => length,
        };
        back(&at, &new, &new, cut(coord, kept)?);
        sizes.push(length);
        let prefix = parked(&new, "");
        let riders: Vec<&str> = (held.entries.iter())
            .filter_map(|entry| entry.name.strip_prefix(&prefix))
            .collect();
        for name in riders {
            let at = parked(&new, name);
            // of a spectrum dascore made, with blanks beside the padding
            back(&at, name, &new, cut(held.coord(&at)?, kept)?);
        }
    }
    let renamed = |dim: &String| match dims.contains(dim) {
        true => inverse(dim),
        false => dim.clone(),
    };
    let made = coords.dims.iter().map(renamed).collect();
    let made = CoordManager::new(made, entries, false)?;
    let (made, _) = drop_coords(&Arc::new(made), dims)?;
    Ok((Arc::unwrap_or_clone(made), sizes))
}
