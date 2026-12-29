//! `Patch.stft` and `Patch.istft`: where a dimension's windows lie, the
//! coordinates and attrs of their spectra, and what they keep to be
//! inverted by.

use std::sync::Arc;

use dasrust_core::coords::Coord;
use dasrust_core::coords::build::labelled;
use dasrust_core::coords::exact_grid::ExactGrid;
use dasrust_core::coords::numbers::zero;
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::error::Kind;
use dasrust_core::kernels::Complex;
use dasrust_core::kernels::ops::Float;
use dasrust_core::kernels::stft as windows;
use dasrust_core::kernels::{lanes, tapers};
use dasrust_core::manager::CoordManager;
use dasrust_core::manager::build::Input;
use dasrust_core::manager::reshape::{disassociate, nested};
use dasrust_core::units::{joined, num::Num as Number};
use dasrust_core::values::{Column, DType, IntTy, Num};
use ndarray::IxDyn;

use super::along::samples;
use super::amount::Amount;
use super::built::{built, put};
use super::call::Call;
use super::interpolate::numbers;
use super::rate::{even, fractional};
use super::spectrum::{
    SPECTRUM, complexes, forward, halved, inverted, scaled_by, steps, transformed_dims, unheld,
};
use super::units::pints;
use super::window::{held, stride, window};
use super::{PLACED, by_float, fits, refused, roomy};
use crate::attrs::{Attrs, Value};
use crate::coords::MAX_INDEX_RUNS;
use crate::data::{Data, dtype_of};
use crate::error::{Error, Result};
use crate::patch::Patch;

/// The options of `Patch::stft`, dascore's defaults by `Default`. Its
/// `detrend`, whose spectra do not invert, is not offered.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Stft {
    taper: tapers::Window,
    overlap: Option<Amount>,
    samples: bool,
    nfft: Option<Amount>,
}

impl Default for Stft {
    fn default() -> Stft {
        Stft {
            taper: tapers::Window::Hann,
            overlap: Some(half()),
            samples: false,
            nfft: None,
        }
    }
}

/// What the attrs `stft` keeps for its inverse begin with.
const PRIVATE: [&str; 3] = ["_stft", "_pre_stft", "_tile_"];

/// dascore's overlap where none is given.
fn half() -> Amount {
    (50, "percent").into()
}

impl Stft {
    /// What each window is multiplied by before its transform; a Hann
    /// window by default.
    pub fn taper_window(mut self, taper: tapers::Window) -> Stft {
        self.taper = taper;
        self
    }

    /// How far each window reaches into the next, as the window is given or
    /// as a percent of it: half of it by default.
    pub fn overlap(mut self, overlap: impl Into<Amount>) -> Stft {
        self.overlap = Some(overlap.into());
        self
    }

    /// Windows that abut. Under a taper that ends in zeros they do not
    /// invert.
    pub fn no_overlap(mut self) -> Stft {
        self.overlap = None;
        self
    }

    /// Whether a window or an overlap given as a plain number is in
    /// samples, not in the units of the dimension.
    pub fn samples(mut self, samples: bool) -> Stft {
        self.samples = samples;
        self
    }

    /// The length each window is padded to with zeros before its transform,
    /// a whole number of samples or an amount with units.
    pub fn nfft(mut self, nfft: impl Into<Amount>) -> Stft {
        self.nfft = Some(nfft.into());
        self
    }
}

impl Patch {
    /// The patch with the spectrum of each of its windows along a dimension
    /// (`Patch.stft`): the frequencies `ft_{dim}` from zero up where the
    /// dimension was, and the windows last, labelled by their middle
    /// samples, with the cells they cover in `{dim}_start` and
    /// `{dim}_stop`. The samples are complex and scaled by the dimension's
    /// step, as `dft`'s are, each window's phase that at its middle. Every
    /// window that reaches the data is there, zeros past the data's ends.
    ///
    /// ```
    /// # use dasrust::{Attrs, Data, Patch, Ratio, exact_time, manager};
    /// use dasrust::Stft;
    /// # let time = exact_time(0, Ratio::from_integer(500_000_000), 8)?;
    /// # let coords = manager(&["time"], vec![("time", None, time)])?;
    /// # let data = Data::from_vec(vec![1.0; 8], vec![8])?;
    /// # let patch = Patch::new(data, coords, Attrs::new())?;
    ///
    /// let spectra = patch.stft("time", (2.0, "s"), &Stft::default())?;
    /// let back = spectra.istft()?;
    /// # assert_eq!(spectra.dims(), ["ft_time", "time"]);
    /// # assert_eq!(spectra.shape(), [3, 5]);
    /// # assert!(back.view::<f64>()?.iter().all(|v| (v - 1.0).abs() < 1e-12));
    /// # Ok::<(), dasrust::Error>(())
    /// ```
    pub fn stft(&self, dim: &str, size: impl Into<Amount>, options: &Stft) -> Result<Patch> {
        let (given, held) = (size.into(), self.coords());
        let axis = self.one_axis(dim)?;
        even(held, dim, "stft")?;
        let size = window(held, dim, &given, options.samples, false, 2)?;
        let stride = match &options.overlap {
            None => size,
            Some(overlap) => stride(held, dim, size, overlap, options.samples)?,
        };
        let nfft = options.nfft.as_ref();
        let nfft = nfft.map_or(Ok(size), |nfft| padded(held, dim, size, nfft))?;
        let step = steps(held, &[dim.to_string()])?[0];
        let mut op = windows::Stft {
            axis,
            size,
            stride,
            nfft,
            taper: options.taper.samples(size),
            // the integral over the samples' places, in whatever order they are
            step: step.as_f64().abs(),
            cycles: vec![],
        };
        roomy(&op.shape(self.shape()), 2, 0)?;
        let frequencies;
        (frequencies, op.cycles) = windows::frequencies(nfft, step.as_f64());
        let coords = stacked(held, dim, &op, frequencies)?;
        let attrs = self.stacked_attrs(dim, &op)?;
        let made = dtype_of(windowed(self.data())?.complex());
        stackable(self.shape())?;
        let call = Call::new("stft", "2.4")
            .given(dim, given)
            .option("taper_window", options.taper.name(), "hann")
            .option("overlap", options.overlap.as_ref(), Some(&half()))
            .option("samples", options.samples, false)
            .option("detrend", false, false)
            .option("nfft", options.nfft.as_ref(), None);
        self.processed(&attrs, coords, &call, made, move |data| spectra(data, &op))
    }

    /// The inverse of `stft` (`Patch.istft`): each window transformed back
    /// and blended under the dual of its taper, the dimension's labels, what
    /// rode them, the data type and the units given back. Windows may be
    /// missing, or in another order, and then count as zeros; frequencies
    /// left out at the top do too. Another dimension transformed since is
    /// inverted first, and is known by its name, as in `idft`.
    pub fn istft(&self) -> Result<Patch> {
        let (held, attrs) = (self.coords(), self.attrs());
        let source = |dim: &str| format!("_tile_source_{dim}");
        let cut: Vec<&String> = (held.dims.iter())
            .filter(|dim| held.entry(&source(dim)).is_some())
            .collect();
        let (Some(real), false) = (attrs.get("_stft_real"), cut.is_empty()) else {
            let message = "Inverse short time fourier transform requires a patch that has \
                undergone stft but this patch is missing required attrs. ";
            return Err(refused(Kind::Patch, message));
        };
        let dim = cut[0].clone();
        if cut.len() > 1 || *real != Value::from(dim.as_str()) {
            return Err(Error::NeedsDascore {
                why: "the spectra are of complex samples, or of windows over several dimensions"
                    .into(),
            });
        }
        let ft_dim = forward(&dim);
        let (noted, own) = (attrs.get("_stft_real_after"), [ft_dim.clone()]);
        if let Some(why) = halved(held, noted, &ft_dim, &own) {
            return Err(refused(Kind::Patch, format!("{why}.")));
        }
        let taper = held.entry(&format!("_tile_analysis_{dim}"));
        let detrended = attrs.get("_stft_detrended") == Some(&Value::Bool(true));
        let (Some(taper), false) = (taper, detrended) else {
            let message = "Inverse stft not possible for spectra of detrended windows.";
            return Err(refused(Kind::Patch, message));
        };
        let taper = taper.coord.labels()?.f64_values().into_owned();
        let whole = |name: String| match attrs.get(&name) {
            Some(Value::Int(n)) if *n > 0 => Ok(*n as usize),
            _ => Err(uncut("has lost what stft noted of them")),
        };
        let (stride, nfft) = (
            whole(format!("_tile_stride_{dim}"))?,
            whole(format!("_stft_mfft_{dim}"))?,
        );
        if nfft < taper.len() {
            return Err(uncut("has transforms shorter than the windows"));
        }
        fits(Some(nfft), &format!("The {nfft} samples of a transform"))?;
        let labels = held.coord(&source(&dim))?.clone();
        let restored = unstacked(held, &dim, labels.clone())?;
        let freqs = held.coord(&ft_dim)?;
        // in kHz, say, by now
        let factor = inverted(freqs.units(), labels.units());
        let bins = freqs.labels()?.f64_values().into_owned();
        let bins: Vec<f64> = bins.iter().map(|f| f * factor).collect();
        let step = steps(&restored, std::slice::from_ref(&dim))?[0].as_f64();
        let step = match bins.get(1) {
            Some(apart) => scaled_by(restored.coord(&dim)?, step, *apart, nfft)?,
            None => step,
        };
        let op = windows::Istft {
            axis: restored.axis(&dim)?,
            n: labels.length()?,
            size: taper.len(),
            stride,
            nfft,
            weights: windows::dual(&taper, stride).ok_or_else(|| {
                let message = format!(
                    "A {} sample window cannot be inverted at a stride of {stride}: the tiles \
                     leave gaps no tile weights. Overlap more.",
                    taper.len()
                );
                refused(Kind::Parameter, message)
            })?,
            step: step.abs(),
            cycles: windows::frequencies(nfft, step).1,
        };
        // close, as labels rounded to single precision are; even too, as one
        // bin of many left out is as close (`np.allclose`)
        let first = (1..=op.cycles.len()).contains(&bins.len())
            && freqs.numeric().is_some_and(|f| f.evenly_sampled())
            && (bins.iter().zip(&op.cycles))
                .all(|(f, c)| (f * step - c).abs() <= 1e-8 + 1e-5 * (f * step).abs());
        if !first {
            return Err(uncut(
                "has other frequencies than the first of those stft gave, or states another \
                 unit than they are in",
            ));
        }
        let starts = held.coord(&format!("_tile_index_{dim}"))?;
        let starts = starts.labels()?.f64_values().into_owned();
        if starts.len() != held.coord(&dim)?.length()? {
            return Err(uncut("has not one start for each window"));
        }
        let made = dtype_of(self.data().number()?.real());
        stackable(self.shape())?;
        let places = op
            .places(&starts)
            .ok_or_else(|| uncut("has windows stft did not cut, or one of them twice"))?;
        // the windows last, as the engine takes them
        let along = held.axis(&dim)?;
        let mut order: Vec<usize> = (0..self.shape().len()).filter(|a| *a != along).collect();
        order.push(along);
        let shape: Vec<usize> = order.iter().map(|&axis| self.shape()[axis]).collect();
        roomy(&op.shape(&shape), 1, 0)?;
        let mut attrs = self.attrs_along(std::iter::once(&dim), true)?;
        let kind = attrs.get("_pre_stft_data_type").cloned();
        let private: Vec<String> = (attrs.iter().map(|(name, _)| name.to_string()))
            .filter(|name| PRIVATE.iter().any(|prefix| name.starts_with(prefix)))
            .collect();
        let private: Vec<&str> = private.iter().map(String::as_str).collect();
        attrs = attrs.without(&private);
        attrs = attrs.restated("data_type", kind.unwrap_or_else(|| "".into()));
        let call = Call::new("istft", "2.4");
        self.processed(&attrs, restored, &call, made, move |data| {
            blended(data, &op, &places, &order)
        })
    }

    /// The attrs of the spectra of the windows of `op`.
    fn stacked_attrs(&self, dim: &str, op: &windows::Stft) -> Result<Attrs> {
        let kind = self.attrs().get("data_type").cloned();
        let mut attrs = (self.attrs_along(std::iter::once(&dim.to_string()), false)?)
            .noted(&format!("_tile_stride_{dim}"), (op.stride as i64).into())
            .noted("_stft_detrended", false.into())
            .noted("_stft_real", dim.into())
            .noted(
                "_stft_real_after",
                transformed_dims(self.coords()).join(",").as_str().into(),
            );
        if let Some(kind) = kind {
            attrs = attrs.noted("_pre_stft_data_type", kind);
        }
        let attrs = attrs.noted(&format!("_stft_mfft_{dim}"), (op.nfft as i64).into());
        Ok(attrs.restated("data_type", SPECTRUM.into()))
    }
}

/// Why a patch is none `stft` gave.
fn uncut(why: &str) -> Error {
    let message = format!("istft takes windows as stft gave them; this patch {why}.");
    refused(Kind::CoordData, message)
}

/// The length each window is transformed at (`_resolve_nfft`).
fn padded(coords: &CoordManager, dim: &str, size: usize, nfft: &Amount) -> Result<usize> {
    let (number, units) = nfft.parts();
    let count = match (units, number) {
        (None, Number::Int(count)) => count,
        (None, Number::Float(_)) => {
            let message = format!(
                "nfft must be a whole number of samples or a quantity; got {}.",
                nfft.shown()
            );
            return Err(refused(Kind::Parameter, message));
        }
        (Some(_), _) => samples(numeric(coords, dim)?, dim, nfft)?,
    };
    if count < size as i128 {
        let message = format!(
            "nfft must be at least the window length; a {count} point FFT of a {size} sample \
             window would drop data."
        );
        return Err(refused(Kind::Parameter, message));
    }
    held(count)
}

fn numeric<'a>(coords: &'a CoordManager, dim: &str) -> Result<&'a Arc<NumericCoord>> {
    numbers(coords.coord(dim)?, dim)
}

/// The coordinates of the windows' spectra: the windows' middles, cells and
/// first samples, what they were cut from and under (`_stack_coords`), and
/// the frequencies.
fn stacked(
    coords: &CoordManager,
    dim: &str,
    op: &windows::Stft,
    frequencies: Vec<f64>,
) -> Result<CoordManager> {
    let ft_dim = forward(dim);
    unheld(coords, &ft_dim, Kind::Parameter)?;
    let coord = numeric(coords, dim)?;
    let starts = windows::starts(coord.len()?, op.size, op.stride);
    let starts = starts.ok_or_else(|| refused(Kind::Parameter, "No windows to cut."))?;
    let units = match coord.is_time() {
        true => Some(Arc::from("s")),
        false => coord.units.clone(),
    };
    let (low, high) = cells(coord, &starts, op.size)?;
    let middles = labels_at(coord, &starts, (op.size / 2) as i64)?;
    let over = units_over(coord.units.as_deref())?;
    let (start, stop) = (format!("{dim}_start"), format!("{dim}_stop"));
    let (index, source, analysis) = (
        format!("_tile_index_{dim}"),
        format!("_tile_source_{dim}"),
        format!("_tile_analysis_{dim}"),
    );
    let bounds = match coords.entry(&start).is_some() && coords.entry(&stop).is_some() {
        true => vec![],
        false => vec![&start, &stop],
    };
    // dascore lays the windows' samples along the offsets on the way
    let offset = format!("{dim}_offset");
    let mut claimed = (bounds.into_iter()).chain([&index, &offset, &source, &analysis]);
    if let Some(taken) = claimed.find(|name| coords.entry(name).is_some()) {
        let message = format!("The patch already has a coordinate called {taken}.");
        return Err(refused(Kind::Parameter, message));
    }
    let along = |name: &str, values: &Column, units: Option<Arc<str>>| {
        let made = labelled(values, units, MAX_INDEX_RUNS)?;
        Ok::<_, Error>(nested(name, vec![dim.into()], made))
    };
    let mut news = vec![
        along(dim, &middles, units.clone())?,
        along(&start, &low, units.clone())?,
        along(&stop, &high, units)?,
        along(&index, &Column::i64s(starts), None)?,
        nested(&source, vec![], Coord::Numeric(coord.clone())),
        nested(
            &analysis,
            vec![],
            labelled(&Column::f64s(op.taper.clone()), None, MAX_INDEX_RUNS)?,
        ),
    ];
    for entry in &coords.entries {
        if entry.dims == [dim] && entry.name != dim {
            let name = format!("{source}__{}", entry.name);
            news.push(nested(&name, vec![], entry.coord.clone()));
        }
    }
    let frequencies = labelled(&Column::f64s(frequencies), over, MAX_INDEX_RUNS)?;
    news.push(nested(&ft_dim, vec![ft_dim.clone()], frequencies));
    let mut dims: Vec<String> = coords.dims.clone();
    dims[coords.axis(dim)?] = ft_dim;
    dims.push(dim.into());
    let kept = disassociate(
        &Arc::new(coords.clone()),
        &[dim.to_string()],
        MAX_INDEX_RUNS,
    )?;
    let mut inputs: Vec<Input> = kept.entries.iter().map(Input::of).collect();
    news.into_iter().for_each(|new| put(&mut inputs, new));
    built(&inputs, dims)
}

/// The coordinates windows were cut from (`Reassemble`, after `Istft`): the
/// dimension's `labels` and what rode them back where the frequencies were,
/// and nothing that lies along the windows or the frequencies.
fn unstacked(coords: &CoordManager, dim: &str, labels: Coord) -> Result<CoordManager> {
    let ft_dim = forward(dim);
    let source = format!("_tile_source_{dim}");
    let private = [&source, &format!("_tile_analysis_{dim}")];
    let prefix = format!("{source}__");
    let mut inputs: Vec<Input> = vec![];
    let mut back = vec![nested(dim, vec![dim.into()], labels)];
    for entry in &coords.entries {
        if let Some(name) = entry.name.strip_prefix(&prefix) {
            back.push(nested(name, vec![dim.into()], entry.coord.clone()));
        } else if !private.contains(&&entry.name)
            && !entry.dims.iter().any(|held| held == dim || *held == ft_dim)
        {
            inputs.push(Input::of(entry));
        }
    }
    back.into_iter().for_each(|input| put(&mut inputs, input));
    let mut dims = coords.dims.clone();
    dims[coords.axis(&ft_dim)?] = dim.into();
    dims.remove(coords.axis(dim)?);
    built(&inputs, dims)
}

/// One over a dimension's units (`invert_quantity`).
fn units_over(units: Option<&str>) -> Result<Option<Arc<str>>> {
    let over = |units: &str| {
        let made = joined("1", true, &[units]);
        made.map(Arc::from).ok_or_else(|| pints(units))
    };
    units.map(over).transpose()
}

/// The labels an even grid has `shift` samples after each of `starts`, the
/// grid carried on past its ends (`_offset_values`).
fn labels_at(coord: &Arc<NumericCoord>, starts: &[i64], shift: i64) -> Result<Column> {
    let at: Vec<i64> = starts.iter().map(|start| start + shift).collect();
    let dtype = match coord.num_dtype() {
        DType::Int(_) => DType::Int(IntTy::I64),
        dtype => dtype.clone(),
    };
    let grid = coord.grid().expect("an even grid");
    Ok(grid.grid_labels(&at, &dtype)?)
}

/// The edges of the cells the windows cover, half a step past their first
/// and last samples.
fn cells(coord: &Arc<NumericCoord>, starts: &[i64], size: usize) -> Result<(Column, Column)> {
    if let Some(grid) = fractional(coord) {
        // the grid at half samples, so windows that meet share their edge
        let (den, phase) = (2 * grid.den, 2 * grid.phase);
        let halves = ExactGrid::new(grid.origin, grid.num, den, grid.count, 0, phase)?;
        let edges = |shift: i64| {
            let at: Vec<i64> = starts.iter().map(|at| 2 * (at + shift) - 1).collect();
            halves.labels(&at, coord.num_dtype())
        };
        let (first, last) = (edges(0)?, edges(size as i64)?);
        return Ok(if grid.num < 0 {
            (last, first)
        } else {
            (first, last)
        });
    }
    let first = labels_at(coord, starts, 0)?;
    let last = labels_at(coord, starts, size as i64 - 1)?;
    let step = coord.step.expect("the step of an even grid");
    let step = if step.lt(zero(step)) { -step } else { step };
    let half = (step / Num::PyInt(2))?;
    // a duration of one tick halves to none, and the upper edge takes it
    let rest = (step - half)?;
    let (mut low, mut high) = (vec![], vec![]);
    for (a, b) in first.nums().zip(last.nums()) {
        let (a, b) = if b.lt(a) { (b, a) } else { (a, b) };
        low.push((a - half)?);
        high.push((b + rest)?);
    }
    let column = |edges: Vec<Num>| {
        let dtype = edges[0].dtype();
        Column::from_nums(&dtype, edges).expect("edges of one dtype")
    };
    Ok((column(low), column(high)))
}

/// Refuses data of no samples, of which dascore has no window to stack.
fn stackable(shape: &[usize]) -> Result<()> {
    match shape.contains(&0) {
        true => Err(refused(Kind::Value, "The patch has no samples.")),
        false => Ok(()),
    }
}

/// The float samples are cut into windows in: float32 where it holds them,
/// as numpy promotes them with complex64.
fn windowed(data: &Data) -> Result<Float> {
    match data.dtype().dtype {
        DType::Bool | DType::Int(IntTy::I8 | IntTy::I16 | IntTy::U8 | IntTy::U16) => Ok(Float::F32),
        _ => data.float(),
    }
}

/// The spectra of the windows of `op`.
fn spectra(data: &Data, op: &windows::Stft) -> Result<Data> {
    let (mut dense, held) = data.floats()?;
    let float = windowed(data)?;
    if held != float {
        let wide = lanes::view::<f64>(&dense).expect(PLACED).to_owned();
        dense = lanes::narrowed::<f32>(wide);
    }
    let out = by_float!(float, T => {
        let x = lanes::view::<T>(&dense).expect(PLACED);
        op.of_any(&x).expect("windows that tile the dimension")
    });
    Data::made(out, float.complex())
}

/// The windows of `op` at these places transformed back and blended, the
/// data's axes taken in `order`.
fn blended(data: &Data, op: &windows::Istft, places: &[usize], order: &[usize]) -> Result<Data> {
    let (complex, float) = complexes(data)?;
    let real = float.real();
    let out = by_float!(real, T => {
        let x = lanes::view::<Complex<T>>(&complex).expect(PLACED);
        let x = x.permuted_axes(IxDyn(order));
        op.of_any(&x, places).expect("windows stft cut")
    });
    Data::made(out, real)
}
