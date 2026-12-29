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
use dasrust_core::units::{self};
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
use crate::attrs::{Attrs, REAL_AFTER, Value};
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

/// The data type of what a transform gives.
pub(super) const SPECTRUM: &str = "fourier_transform";

/// The data type `dft` found, and the dimensions transformed by then.
const BEFORE: [&str; 2] = ["_pre_dft_data_type", "_pre_dft_dims"];

/// What `dft` made of the samples.
const OUTPUT: [&str; 2] = ["_dft_output", "_dft_padded"];

/// The dimensions that hold the frequencies of a transform.
pub(super) fn transformed_dims(coords: &CoordManager) -> Vec<&str> {
    let dims = coords.dims.iter().map(String::as_str);
    dims.filter(|dim| dim.starts_with("ft_")).collect()
}

/// The attrs of the real samples a transform there and back makes of `patch`,
/// some dimensions of which may be transformed: these are not to be inverted
/// before any other. What `dft` noted goes where the data type is another
/// since, as the transform notes that anew and its inverse takes it off.
pub(super) fn real_again(attrs: Attrs, patch: &Patch) -> Attrs {
    let held = patch.attrs();
    let noted = held.get(BEFORE[0]).is_some() && held.get("data_type") == Some(&SPECTRUM.into());
    let attrs = match noted {
        true => attrs,
        false => attrs.without(&BEFORE).without(&OUTPUT),
    };
    match transformed_dims(patch.coords()).join(",") {
        dims if dims.is_empty() => attrs,
        dims => attrs.noted(REAL_AFTER, dims.as_str().into()),
    }
}

/// The dimensions of `coords` transformed since those an attr names.
fn since<'a>(coords: &'a CoordManager, noted: Option<&Value>) -> Vec<&'a str> {
    let noted = match noted {
        Some(Value::Str(names)) => &**names,
        _ => "",
    };
    let mut dims = transformed_dims(coords);
    dims.retain(|dim| !noted.split(',').any(|name| name == *dim));
    dims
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
        let call = Call::new("dft", "1.3")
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
            unused(held, dim, &forward(dim))?;
        }
        if let Some(real) = &real {
            // the one-sided transform is the first to run, and named last
            dims.retain(|dim| dim != real);
            dims.push(real.clone());
        }
        if options.pad {
            self.named(&dims.iter().map(String::as_str).collect::<Vec<_>>())?;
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
            let message = "A one-sided dft takes real samples, and these are complex. Leave \
                out its option real.";
            return Err(refused(Kind::Type, message));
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
    /// those `dft` gave. A one-sided transform is inverted after those made
    /// before it, or with them, as its samples are real no sooner. A transformed dimension is known
    /// by its name, as `ft_time`: of a patch you make that names it otherwise,
    /// or drops it, `idft` can give wrong samples, with no error.
    pub fn idft(&self, dims: impl Into<Dims>) -> Result<Patch> {
        let (given, held) = (dims.into(), self.coords());
        let call = Call::new("idft", "1.3").option("dim", given.arg(), Arg::Null);
        if let Some(Value::Str(output)) = self.attrs().get("_dft_output")
            && &**output != "FFT"
        {
            let message = format!(
                "idft inverts the complex spectrum that dft gives, not one made as {}.",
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
            unused(held, dim, &inverse(dim))?;
            even(held, dim, "idft")?;
            if let Some(samples) = held.entry(&inverse(dim))
                && samples.coord.reverse_sorted()? != held.coord(dim)?.reverse_sorted()?
            {
                let message = format!(
                    "{dim} runs the other way than the frequencies dft gives. Reverse it before \
                     idft."
                );
                return Err(refused(Kind::CoordData, message));
            }
            if one_sided(held.coord(dim)?)?
                && let Some(other) = real.replace(dim.clone())
            {
                let message = format!(
                    "{other} and {dim} both hold the frequencies from zero up alone. idft takes \
                     one such dimension, as dft gives no more."
                );
                return Err(refused(Kind::Assertion, message));
            }
        }
        if let Some(real) = &real {
            dims.retain(|dim| dim != real);
            dims.push(real.clone());
        }
        if let Some(real) = &real {
            let noted = self.attrs().get(REAL_AFTER);
            if noted == Some(&Value::Null) {
                let message = format!(
                    "{real} holds no frequencies below zero, and the samples along {} are \
                     complex, which need them: idft takes a spectrum as dft gave it.",
                    inverse(real)
                );
                return Err(refused(Kind::Parameter, message));
            }
            if let Some(why) = halved(held, noted, real, &dims) {
                return Err(refused(Kind::Parameter, format!("{why}, or with it.")));
            }
        }
        let (coords, sizes) = restored(held, &dims, real.as_ref())?;
        let news: Vec<String> = dims.iter().map(|dim| inverse(dim)).collect();
        let mut step = 1.0;
        for ((dim, new), size) in dims.iter().zip(&news).zip(&sizes) {
            let own = steps(&coords, std::slice::from_ref(new))?[0].as_f64();
            let own = match spaced(held, dim)? {
                Spaced::Step(apart, _) => {
                    let to = coords.coord(new)?;
                    let apart = apart * inverted(held.coord(dim)?.units(), to.units());
                    scaled_by(to, own, apart, *size)?
                }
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
        if since(&coords, attrs.get(BEFORE[1])).is_empty() {
            // what has set another data type since knows better
            if let Some(kind) = attrs.get(BEFORE[0]).cloned()
                && attrs.get("data_type") == Some(&SPECTRUM.into())
            {
                attrs = attrs.restated("data_type", kind);
            }
            attrs = attrs.without(&BEFORE).without(&OUTPUT);
        }
        if transformed_dims(&coords).is_empty() {
            attrs = attrs.without(&[REAL_AFTER]);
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
    /// which note what the samples were for the inverse: their data type,
    /// and the dimensions transformed when they were real last, null where
    /// they never were.
    fn spectral_attrs(&self, dims: &[String]) -> Result<Attrs> {
        let mut attrs = self.attrs_along(dims.iter(), false)?;
        let before = transformed_dims(self.coords()).join(",");
        let first = before.is_empty();
        let kind = attrs.get("data_type").cloned();
        // a further transform keeps the first one's note; windows have none
        if kind != Some(SPECTRUM.into()) || attrs.get(BEFORE[0]).is_none() {
            attrs = attrs.noted(BEFORE[0], kind.unwrap_or(Value::Null));
            attrs = attrs.noted(BEFORE[1], before.as_str().into());
        }
        attrs = attrs.restated("data_type", SPECTRUM.into());
        attrs = attrs.noted("_dft_output", "FFT".into());
        Ok(match (self.data().number()?.is_complex(), first) {
            (false, _) => attrs.noted(REAL_AFTER, before.as_str().into()),
            (true, true) => attrs.noted(REAL_AFTER, Value::Null),
            (true, false) => attrs,
        })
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
pub(super) fn unheld(coords: &CoordManager, made: &str, kind: Kind) -> Result<()> {
    match coords.dims.iter().any(|held| held == made) {
        true => Err(refused(
            kind,
            format!("The patch already has a dimension {made}."),
        )),
        false => Ok(()),
    }
}

/// Refuse to name a dimension `made` after its transform where a coordinate
/// along any dimension has the name, which would be lost.
pub(super) fn unused(coords: &CoordManager, dim: &str, made: &str) -> Result<()> {
    unheld(coords, made, Kind::Parameter)?;
    match coords.entry(made).is_some_and(|held| !held.dims.is_empty()) {
        true => Err(refused(
            Kind::Parameter,
            format!("{dim} would be named {made}, as a coordinate of the patch is. Rename that."),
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
/// own, or the one it shows, cut to whole nanoseconds, which dascore took up
/// to 1.0.0b1.
pub(super) fn scaled_by(coord: &Coord, step: f64, apart: f64, size: usize) -> Result<f64> {
    let told = 1.0 / (apart * size as f64);
    let shown = coord.numeric().and_then(|c| c.step).map(seconds);
    let shown = shown.transpose()?.unwrap_or(step);
    Ok(match (told - shown).abs() < (told - step).abs() {
        true => shown,
        false => step,
    })
}

/// What frequencies in `units` are multiplied by to be in one over those of
/// their samples: 1 where either has none, or the core leaves them to pint.
pub(super) fn inverted(units: Option<&Arc<str>>, samples: Option<&Arc<str>>) -> f64 {
    let to = samples.and_then(|units| units::frequency(units));
    match units::factors(units.map(|units| &**units), to.as_deref()) {
        Some(Some([first, _, last])) => first.float() * last.float(),
        _ => 1.0,
    }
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
            let made = units::frequency(units);
            Some(Arc::from(made.ok_or_else(|| pints(units))?))
        }
    };
    let (before, count) = if real { (0, n / 2 + 1) } else { (n / 2, n) };
    about_zero(Num::PyInt(0), Step::Num(apart), before, count, units)
}

/// Why the one-sided spectrum along `real` has no inverse, if it has none:
/// a dimension not in `dims` was transformed since the samples were real, as
/// `noted`, so they are complex and half of what gives them is not there.
pub(super) fn halved(
    coords: &CoordManager,
    noted: Option<&Value>,
    real: &str,
    dims: &[String],
) -> Option<String> {
    let mut left = since(coords, noted);
    left.retain(|dim| !dims.iter().any(|named| named == dim));
    if left.is_empty() {
        return None;
    }
    let first: Vec<String> = left.iter().map(|dim| inverse(dim)).collect();
    Some(format!(
        "{real} holds the frequencies from zero up, half of what its samples have while {} is \
         transformed. Invert {} before it",
        left.join(", "),
        first.join(", ")
    ))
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
