//! A patch's samples: the recipe of where they come from and, once they
//! are in memory, the array they make, viewed in place.
//!
//! Memory the caller holds (a numpy array, a `Vec`) is read where it lies:
//! its recipe reads it as a memory source, and its array is the same bytes
//! seen through an Arrow buffer that keeps the holder alive. A lazy recipe
//! is filled once, when first viewed or loaded. The samples a step makes of
//! others' on the lazy backend have no recipe: the step waits in their
//! cache, and runs once, when they are first viewed or loaded.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::fmt::Debug;
use std::panic::AssertUnwindSafe;
use std::ptr::NonNull;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use arrow_buffer::{Buffer, MutableBuffer};
use dasrust_core::error::{Error as CoreError, Kind};
use dasrust_core::kernels::Complex;
use dasrust_core::kernels::dense::Dense;
use dasrust_core::kernels::lanes::{self, Sample};
use dasrust_core::kernels::ops::Float;
use dasrust_core::layout::{addressable, c_layout};
use dasrust_core::lazy::fill::{self, Host, NoReaders, Place};
use dasrust_core::lazy::jobs::Task;
#[cfg(feature = "spool")]
use dasrust_core::lazy::join;
use dasrust_core::lazy::output;
use dasrust_core::lazy::recipe::Recipe;
use dasrust_core::lazy::source::{Memory, Region, Source};
use dasrust_core::pool::{self, locked};
use dasrust_core::values::{CoordDType, DType, FloatTy, IntTy, Opaque, Prim};
use ndarray::{ArrayD, ArrayViewD, Axis, IxDyn, ShapeBuilder};

use crate::error::{Error, Result};
use crate::ids;
use crate::select::Indexer;

mod sealed {
    use super::Dense;

    pub trait Sealed: Sized {
        /// The array of `shape` these C-ordered values make, not copied.
        fn dense(values: Vec<Self>, shape: Vec<usize>) -> Dense;
    }
}

/// A number type samples are viewed as, in native byte order.
pub trait Element:
    Copy + Debug + Default + PartialEq + Send + Sync + sealed::Sealed + 'static
{
    fn dtype() -> DType;
}

macro_rules! element {
    ($($t:ty => $dtype:expr),* $(,)?) => {$(
        impl sealed::Sealed for $t {
            fn dense(values: Vec<Self>, shape: Vec<usize>) -> Dense {
                Dense::from_values(values, shape)
            }
        }
        impl Element for $t {
            fn dtype() -> DType {
                $dtype
            }
        }
    )*};
}

element! {
    i8 => DType::Int(IntTy::I8),
    i16 => DType::Int(IntTy::I16),
    i32 => DType::Int(IntTy::I32),
    i64 => DType::Int(IntTy::I64),
    u8 => DType::Int(IntTy::U8),
    u16 => DType::Int(IntTy::U16),
    u32 => DType::Int(IntTy::U32),
    u64 => DType::Int(IntTy::U64),
    f32 => DType::Float(FloatTy::F32),
    f64 => DType::Float(FloatTy::F64),
}

macro_rules! complex {
    ($($part:ty => $name:literal),* $(,)?) => {$(
        impl sealed::Sealed for Complex<$part> {
            fn dense(values: Vec<Self>, shape: Vec<usize>) -> Dense {
                let array = ArrayD::from_shape_vec(IxDyn(&shape), values);
                lanes::complex_dense_of(array.expect("the shape's values"))
            }
        }
        impl Element for Complex<$part> {
            /// numpy's, which the engine stores and has no arithmetic of
            /// labels for.
            fn dtype() -> DType {
                let itemsize = size_of::<Self>();
                let order = if cfg!(target_endian = "big") { '>' } else { '<' };
                DType::Opaque(Opaque {
                    descr: format!("{order}c{itemsize}").into(),
                    name: $name.into(),
                    itemsize,
                    kind: 'c',
                })
            }
        }
    )*};
}

complex! {
    f32 => "complex64",
    f64 => "complex128",
}

/// `$run` with `$t` the number type elements of `$dtype` are, or `$other`
/// where they are no numbers; not part of the stable surface.
#[doc(hidden)]
#[macro_export]
macro_rules! by_number {
    ($dtype:expr, $t:ident => $run:expr, _ => $other:expr $(,)?) => {
        $crate::by_number!(@match $dtype, $t => $run, $other;
            i8, i16, i32, i64, u8, u16, u32, u64, f32, f64)
    };
    (@match $dtype:expr, $t:ident => $run:expr, $other:expr; $($each:ty),*) => {
        match $dtype {
            $(held if *held == <$each as $crate::Element>::dtype() => {
                type $t = $each;
                $run
            })*
            _ => $other,
        }
    };
}

fn native<T: Element>() -> CoordDType {
    CoordDType::native(T::dtype())
}

/// The dtype samples of a float are held in.
pub(crate) fn dtype_of(float: Float) -> CoordDType {
    match float {
        Float::F32 => native::<f32>(),
        Float::F64 => native::<f64>(),
        Float::C64 => native::<Complex<f32>>(),
        Float::C128 => native::<Complex<f64>>(),
    }
}

/// The native readers a read's data fills through: none without readers.
#[cfg(feature = "readers")]
type Readers = Arc<dasrust_core::io::kernels::Natives>;
#[cfg(not(feature = "readers"))]
#[derive(Clone)]
enum Readers {}

/// When the methods of a patch compute (`Patch::set_backend`), as
/// dascore's `set_backend` names it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Backend {
    /// A method computes when it is called, and what it gives is in memory.
    #[default]
    Memory,
    /// A method checks its arguments and states its result (coordinates,
    /// attrs, shape and dtype) when it is called, whatever the dtype, and
    /// computes the samples when they are first viewed or loaded.
    Lazy,
}

/// Where samples come from.
enum Origin {
    /// A recipe, of an array in memory or of stored ones.
    Recipe(Recipe),
    /// A step, which waits in the cache until it has run, and the dtype it
    /// makes.
    Step(CoordDType),
}

/// A step over the samples of others, waiting to be run.
struct Step {
    name: Arc<str>,
    /// What it takes, on the backend of memory: a step computes at once.
    inputs: Vec<Data>,
    work: Work,
}

/// What a step does.
#[derive(Clone)]
enum Work {
    Run(Run),
    /// Copy the samples of its one input that each indexer takes along its
    /// axis: in the order of the axes where `gathered`, as positions are,
    /// else in that they lie in.
    Part {
        indexers: Vec<Indexer>,
        gathered: bool,
    },
}

type Run = Arc<dyn Fn(&[Data]) -> Result<Data> + Send + Sync>;

impl Work {
    fn run(run: impl Fn(&[Data]) -> Result<Data> + Send + Sync + 'static) -> Work {
        Work::Run(Arc::new(run))
    }
}

impl Step {
    /// The array the step makes, which is to be of this shape and dtype.
    fn ran(&self, shape: &[usize], dtype: &CoordDType) -> Result<Dense> {
        let made = || {
            let step = self.nearest();
            let made = match &step.work {
                Work::Run(run) => run(&step.inputs)?,
                Work::Part {
                    indexers,
                    gathered: true,
                } => step.inputs[0].picked(indexers)?,
                Work::Part { indexers, .. } => step.inputs[0].taken(indexers)?,
            };
            compact(stated(made, shape, dtype)?.loaded()?, dtype)
        };
        made().map_err(|why| why.in_step(&self.name))
    }

    /// This step as it is to run now. One that copies a part of a part which
    /// waits itself copies it of what that is a part of, so that no more is
    /// read or held: but not where a step is still to make that, which would
    /// be held for as long as the last part of a part waits.
    fn nearest(&self) -> Step {
        let (mut inputs, mut work) = (self.inputs.clone(), self.work.clone());
        while let Work::Part { indexers, gathered } = &work
            && let Some(of) = inputs[0].waiting()
            && let Work::Part {
                indexers: held,
                gathered: apart,
            } = &of.work
            && (of.inputs[0].waiting()).is_none_or(|next| matches!(next.work, Work::Part { .. }))
        {
            let both = held.iter().zip(indexers).map(|(of, ix)| of.then(ix));
            work = Work::Part {
                indexers: both.collect(),
                gathered: *gathered || *apart,
            };
            inputs = of.inputs.clone();
        }
        Step {
            name: self.name.clone(),
            inputs,
            work,
        }
    }
}

impl Drop for Step {
    /// The steps that only this one held go one after another: each within
    /// the next, a long chain of them would take the thread's stack.
    fn drop(&mut self) {
        let mut inputs = std::mem::take(&mut self.inputs);
        while let Some(data) = inputs.pop() {
            let step = Arc::into_inner(data.loaded).and_then(|cache| locked(&cache.step).take());
            if let Some(mut step) = step.and_then(Arc::into_inner) {
                inputs.append(&mut step.inputs);
            }
        }
    }
}

/// The array to keep: of a window of a larger one a copy, which lets
/// the larger go. Its axes lie in memory in the order they did, which the
/// kernels' sums follow, so that they add up to the same.
fn compact(dense: &Dense, dtype: &CoordDType) -> Result<Dense> {
    if dense.buffer().len() <= dense.size() * dense.itemsize() {
        return Ok(dense.clone());
    }
    let mut order: Vec<usize> = (0..dense.shape().len()).collect();
    order.sort_by_key(|&axis| Reverse(dense.strides()[axis].unsigned_abs()));
    let mut back = order.clone();
    (order.iter().enumerate()).for_each(|(at, &axis)| back[axis] = at);
    let window = Data::of_dense(dense.clone(), dtype.clone())?;
    let copy = Data::lazy(window.transposed(&order)?.recipe()?)?;
    copy.load()?;
    copy.transposed(&back)?.loaded().cloned()
}

/// What a step made, refused where it is not what was stated of it.
fn stated(made: Data, shape: &[usize], dtype: &CoordDType) -> Result<Data> {
    if made.shape() != shape {
        return Err(Error::Shape {
            expected: shape.to_vec(),
            found: made.shape().to_vec(),
        });
    }
    match made.dtype() == dtype {
        true => Ok(made),
        false => Err(Error::DType {
            asked: dtype.name(),
            held: made.dtype().name(),
        }),
    }
}

/// A patch's samples, lazy or in memory.
pub struct Data {
    origin: Origin,
    shape: Vec<usize>,
    /// The array in memory, shared by the data's clones.
    loaded: Arc<Cache>,
    /// The native readers of the files a read's recipe names, shared by
    /// the patches of one read.
    readers: Option<Readers>,
    /// The window of the array a read stored these samples still are, set
    /// by a read, narrowed by a slice, lost by a transpose or a take of
    /// positions.
    stored: Option<Stored>,
    backend: Backend,
}

/// The window of an array a read stored, which dascore's `ArraySource`
/// names: the array's id, the samples kept along each axis counted from
/// its start, and its shape.
#[derive(Clone, Debug)]
struct Stored {
    base: Arc<str>,
    windows: Vec<(usize, usize)>,
    extent: Vec<usize>,
}

impl Stored {
    /// The window a read's recipe reads, where it reads one stored array
    /// in order: as `Recipe::of_source` makes it.
    #[cfg(feature = "readers")]
    fn of(recipe: &Recipe) -> Result<Option<Stored>> {
        let block = recipe.block()?;
        let ndim = block.shape.len() as i64;
        let ([Source::Stored(source)], [_]) = (&*block.sources, &block.source[..]) else {
            return Ok(None);
        };
        if source.origin_id.is_empty() || !block.src_axis.iter().copied().eq(0..ndim) {
            return Ok(None);
        }
        let windows = (block.src_start.iter().zip(&block.shape))
            .map(|(&a, &n)| (a as usize, (a + n) as usize))
            .collect();
        let extent = block.src_extent.iter().map(|&n| n as usize).collect();
        Ok(Some(Stored {
            base: source.origin_id.clone(),
            windows,
            extent,
        }))
    }

    /// `ArraySource.data_id`.
    fn id(&self) -> String {
        ids::window(&self.base, &self.windows, &self.extent)
    }

    /// The window `spans` take of this one (`ArraySource.narrow`).
    fn sliced(&self, spans: &[(usize, usize)]) -> Stored {
        let windows = (self.windows.iter().zip(spans))
            .map(|(&(start, _), &(a, z))| (start + a, start + z))
            .collect();
        Stored {
            windows,
            ..self.clone()
        }
    }
}

impl Clone for Data {
    fn clone(&self) -> Data {
        Data {
            origin: match &self.origin {
                Origin::Recipe(recipe) => Origin::Recipe(recipe.slice(&[])),
                Origin::Step(dtype) => Origin::Step(dtype.clone()),
            },
            shape: self.shape.clone(),
            loaded: self.loaded.clone(),
            readers: self.readers.clone(),
            stored: self.stored.clone(),
            backend: self.backend,
        }
    }
}

impl Debug for Data {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Data")
            .field("shape", &self.shape)
            .field("dtype", &self.dtype().name())
            .field("loaded", &self.is_loaded())
            .finish()
    }
}

/// The array a data's samples make in memory, the caller's, the recipe
/// filled or the step run: shared by the data's clones, so a fill by any is
/// seen by all, and filled once.
#[derive(Default)]
struct Cache {
    dense: OnceLock<Dense>,
    /// Who makes the array, so clones viewing at once make it once.
    maker: Mutex<Option<Maker>>,
    /// Told when a maker is done.
    done: Condvar,
    /// The step that makes the array, let go with its inputs once it has.
    step: Mutex<Option<Arc<Step>>>,
}

/// A thread that makes an array: one of a pool, which makes it alone, or
/// another, whose kernels may wait for a pool's threads.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Maker {
    Worker,
    Other,
}

/// A cache's array to be made by this thread, until dropped.
struct Making<'a>(&'a Cache, Maker);

impl Cache {
    /// This thread as the maker of the array, or None once another has made
    /// it. A thread of a pool does not wait for one that is of none, which
    /// may need it: it makes the array too, and the others of the pool wait
    /// for it.
    fn making(&self) -> Option<Making<'_>> {
        let this = match pool::worker() {
            true => Maker::Worker,
            false => Maker::Other,
        };
        let mut maker = locked(&self.maker);
        while self.dense.get().is_none() {
            if maker.is_none() || (*maker, this) == (Some(Maker::Other), Maker::Worker) {
                *maker = Some(this);
                return Some(Making(self, this));
            }
            let waited = self.done.wait(maker);
            maker = waited.unwrap_or_else(|e| e.into_inner());
        }
        None
    }
}

impl Drop for Making<'_> {
    fn drop(&mut self) {
        let mut maker = locked(&self.0.maker);
        if *maker == Some(self.1) {
            *maker = None;
        }
        self.0.done.notify_all();
    }
}

thread_local! {
    /// The caches this thread is filling.
    static FILLING: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// A cache this thread fills, until dropped.
struct Filling(usize);

impl Filling {
    /// The cache entered, or None where this thread already fills it.
    fn enter(cache: &Cache) -> Option<Filling> {
        let key = std::ptr::from_ref(cache) as usize;
        FILLING.with_borrow_mut(|filling| {
            (!filling.contains(&key)).then(|| {
                filling.push(key);
                Filling(key)
            })
        })
    }
}

impl Drop for Filling {
    fn drop(&mut self) {
        FILLING.with_borrow_mut(|filling| filling.retain(|&key| key != self.0));
    }
}

/// An Arrow buffer's bytes as a memory source reads them.
struct Held(Buffer);

// SAFETY: an Arrow buffer's bytes do not move while it lives, and the value
// holds it; a caller's bytes it lies over are not written during a read
// (`Data::in_place`), and no others are.
unsafe impl Region for Held {
    fn start(&self) -> *const u8 {
        self.0.as_ptr()
    }

    fn size(&self) -> usize {
        self.0.len()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Data {
    /// Samples in a `Vec` of C-ordered values, taken without copying.
    /// Refused where the shape does not hold them, or where its C layout
    /// cannot be addressed (more than `isize::MAX` elements, or strides or
    /// a span past `isize::MAX` bytes), as numpy refuses it.
    pub fn from_vec<T: Element>(values: Vec<T>, shape: Vec<usize>) -> Result<Data> {
        holds(&values, &shape)?;
        Data::of_dense(T::dense(values, shape), native::<T>())
    }

    /// Samples in an array of their own, read where they lie.
    fn of_dense(dense: Dense, dtype: CoordDType) -> Result<Data> {
        let recipe = dense_recipe(&dense, dtype)?;
        let shape = dense.shape().to_vec();
        Ok(Data::of(recipe, shape, Some(dense)))
    }

    /// Samples a kernel made, of `float`.
    pub(crate) fn made(dense: Dense, float: Float) -> Result<Data> {
        Data::of_dense(dense, dtype_of(float))
    }

    /// The float `floats` gives these samples in, read or not; refused as
    /// `floats` refuses them.
    pub(crate) fn float(&self) -> Result<Float> {
        match &self.dtype().dtype {
            DType::Float(FloatTy::F32) => Ok(Float::F32),
            DType::Float(FloatTy::F64) | DType::Int(_) | DType::Bool => Ok(Float::F64),
            _ => {
                let held = self.dtype().name();
                let msg = format!("Data of {held} are not processed.");
                Err(CoreError::text(Kind::Type, msg).into())
            }
        }
    }

    /// The float `numbers` gives these samples in, read or not.
    pub(crate) fn number(&self) -> Result<Float> {
        match self.dtype() {
            dtype if *dtype == native::<Complex<f32>>() => Ok(Float::C64),
            dtype if *dtype == native::<Complex<f64>>() => Ok(Float::C128),
            _ => self.float(),
        }
    }

    /// The samples as the kernels take them: float32 and float64 where they
    /// lie, unless they share bytes (a broadcast), and integers and bools
    /// as float64, as numpy promotes them. Refused for any other.
    pub(crate) fn floats(&self) -> Result<(Dense, Float)> {
        let float = self.float()?;
        let dense = match &self.dtype().dtype {
            DType::Float(FloatTy::F32) => self.distinct::<f32>()?,
            DType::Float(FloatTy::F64) => self.distinct::<f64>()?,
            DType::Bool => {
                let held = lanes::view::<u8>(self.loaded()?);
                // any byte but zero is true
                let out = held.map(|x| lanes::dense_of(x.mapv(|b| (b != 0) as u8 as f64)));
                out.ok_or_else(|| outside("Samples"))?
            }
            held => by_number!(held, T => {
                // the arm for f64, taken above, casts it to itself
                #[allow(clippy::unnecessary_cast)]
                let out = self.view::<T>()?.mapv(|v| v as f64);
                lanes::dense_of(out)
            }, _ => unreachable!("samples `float` takes")),
        };
        Ok((dense, float))
    }

    /// These data in memory, read into a cache of their own where they are
    /// lazy, so a step on the lazy backend lets go of what it read. What a
    /// step makes is kept, for as long as a patch holds it: it is the step's
    /// work, not a read, that would be repeated.
    fn apart(&self) -> Result<Data> {
        if self.is_loaded() || matches!(self.origin, Origin::Step(_)) {
            self.load()?;
            return Ok(self.clone());
        }
        let _entered = self.entered()?;
        let read = self.uncached();
        read.load()?;
        Ok(read)
    }

    /// These data with a cache of their own, nothing read into it yet, and
    /// neither into those of the data a step waiting to be run takes.
    fn uncached(&self) -> Data {
        let mut caches: HashMap<*const Cache, Arc<Cache>> = HashMap::new();
        let mut own = |data: &Data, step: Option<Step>| {
            let key = Arc::as_ptr(&data.loaded);
            let run = step.is_none() && matches!(data.origin, Origin::Step(_));
            if !caches.contains_key(&key) && (run || data.is_loaded()) {
                return data.clone();
            }
            let empty = || {
                Arc::new(Cache {
                    step: Mutex::new(step.map(Arc::new)),
                    ..Cache::default()
                })
            };
            Data {
                loaded: caches.entry(key).or_insert_with(empty).clone(),
                ..data.clone()
            }
        };
        // (held to the end, so no other cache comes to lie where one lay)
        let awaited = self.awaited();
        for (data, step) in &awaited {
            let inputs = step.inputs.iter().map(|input| own(input, None)).collect();
            let (name, work) = (step.name.clone(), step.work.clone());
            own(data, Some(Step { name, inputs, work }));
        }
        own(self, None)
    }

    /// The steps that are to run for these data (`Step::nearest`), with the
    /// data each makes: each once, after those it takes data of.
    fn awaited(&self) -> Vec<(Data, Step)> {
        let (mut ahead, mut found) = (vec![(self.clone(), None)], vec![]);
        let mut met = HashSet::new();
        while let Some((data, taken)) = ahead.pop() {
            if let Some(step) = taken {
                found.push((data, step));
                continue;
            }
            if let Some(step) = data.waiting()
                && met.insert(Arc::as_ptr(&data.loaded))
            {
                let step = step.nearest();
                let inputs = step.inputs.iter().rev();
                let inputs: Vec<_> = inputs.map(|input| (input.clone(), None)).collect();
                ahead.push((data, Some(step)));
                ahead.extend(inputs);
            }
        }
        found
    }

    /// These data apart from the cache they share, where they are not in
    /// memory yet: a read's, a step's, or several arrays still to be laid
    /// into one; None where sharing them keeps no more there.
    #[cfg(feature = "spool")]
    pub(crate) fn unshared(&self) -> Option<Data> {
        (!self.is_loaded()).then(|| self.uncached())
    }

    /// What `run` makes of these samples, of this shape and dtype: at once,
    /// or on the lazy backend when it is first viewed or loaded, when an
    /// error names the step.
    pub(crate) fn then(
        &self,
        name: &str,
        (shape, dtype): (Vec<usize>, CoordDType),
        run: impl Fn(&Data) -> Result<Data> + Send + Sync + 'static,
    ) -> Result<Data> {
        match self.backend {
            Backend::Memory => {
                let made = stated(run(self)?, &shape, &dtype)?.on(Backend::Memory);
                made.load()?;
                Ok(made)
            }
            Backend::Lazy => {
                let work = Work::run(move |data| run(&data[0].apart()?));
                Ok(Data::pending(
                    name,
                    vec![self.clone()],
                    (shape, dtype),
                    work,
                ))
            }
        }
    }

    /// What a step makes of `inputs`, on the lazy backend.
    fn pending(
        name: &str,
        inputs: Vec<Data>,
        (shape, dtype): (Vec<usize>, CoordDType),
        work: Work,
    ) -> Data {
        let inputs = inputs.into_iter();
        let step = Step {
            name: name.into(),
            inputs: inputs.map(|data| data.on(Backend::Memory)).collect(),
            work,
        };
        let loaded = Cache {
            step: Mutex::new(Some(Arc::new(step))),
            ..Cache::default()
        };
        Data {
            origin: Origin::Step(dtype),
            shape,
            loaded: Arc::new(loaded),
            readers: None,
            stored: None,
            backend: Backend::Lazy,
        }
    }

    /// These samples, the methods of a patch of them computing as `backend`
    /// says.
    pub(crate) fn on(self, backend: Backend) -> Data {
        Data { backend, ..self }
    }

    pub(crate) fn backend(&self) -> Backend {
        self.backend
    }

    /// The step that is to run for these samples.
    fn waiting(&self) -> Option<Arc<Step>> {
        locked(&self.loaded.step).clone()
    }

    /// Whether the samples are a step's that has not run: to view them is to
    /// compute them.
    pub fn is_pending(&self) -> bool {
        matches!(self.origin, Origin::Step(_)) && !self.is_loaded()
    }

    /// The names of the steps that are to run for these samples, in their
    /// order (`Patch::pending_steps`).
    pub fn pending_steps(&self) -> Vec<String> {
        let awaited = self.awaited();
        awaited
            .iter()
            .map(|(_, step)| step.name.to_string())
            .collect()
    }

    /// The bytes of samples in memory while these are computed, at the step
    /// that takes and gives the most; their own where none waits.
    pub fn working_bytes(&self) -> usize {
        let of = |shape: usize, data: &Data| shape * data.dtype().dtype.itemsize();
        let bytes = |data: &Data| of(data.shape.iter().product(), data);
        let held = |(data, step): &(Data, Step)| {
            let taken = match &step.work {
                // (what it copies lies in this much of the samples)
                Work::Part { indexers, .. } if !step.inputs[0].is_pending() => {
                    let hull = indexers.iter().map(hull_of);
                    of(hull.map(|(a, z)| z - a).product(), data)
                }
                _ => step.inputs.iter().map(bytes).sum(),
            };
            bytes(data) + taken
        };
        (self.awaited().iter().map(held)).fold(bytes(self), usize::max)
    }

    /// `floats`, and complex samples as they are.
    pub(crate) fn numbers(&self) -> Result<(Dense, Float)> {
        fn held<T: Sample>(data: &Data) -> Result<Dense>
        where
            Complex<T>: Element,
        {
            Ok(match lanes::view::<Complex<T>>(data.loaded()?) {
                Some(_) => data.loaded()?.clone(),
                None => lanes::complex_dense_of(data.view::<Complex<T>>()?.to_owned()),
            })
        }
        match self.dtype() {
            dtype if *dtype == native::<Complex<f32>>() => Ok((held::<f32>(self)?, Float::C64)),
            dtype if *dtype == native::<Complex<f64>>() => Ok((held::<f64>(self)?, Float::C128)),
            _ => self.floats(),
        }
    }

    /// The array in memory, a copy of it where its elements share bytes.
    fn distinct<T: Element + Sample>(&self) -> Result<Dense> {
        let dense = self.loaded()?;
        Ok(match lanes::view::<T>(dense) {
            Some(_) => dense.clone(),
            None => lanes::dense_of(self.view::<T>()?.to_owned()),
        })
    }

    /// Samples in memory the caller holds, read in place: the element at
    /// `offset` bytes into `region` first, then `strides` bytes apart along
    /// each axis, as numpy lays out an array. Refused where an element
    /// falls outside the region.
    ///
    /// # Safety
    ///
    /// Besides `Region`'s contract, no byte of the region is written while
    /// it is read, on any thread: during any call on a `Data`, `Patch` or
    /// `Spool` made from it (this data, its clones, and every selection,
    /// transpose or patch of them), and while a view of one lives, which
    /// borrows the bytes as a slice. The region is let go when the last of
    /// them is dropped.
    ///
    /// Between reads the bytes may change, as those of an array its owner
    /// goes on using do: the next read finds the new samples, and what was
    /// gathered or loaded into memory of its own keeps the old ones. A
    /// caller who cannot keep writers away from a read copies the samples
    /// (`from_vec`); read-only flags do not keep them away, since an alias
    /// taken before the freeze stays writable.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use dasrust::{Data, Region};
    ///
    /// /// Samples a caller owns, as seis would hold a numpy array.
    /// struct Samples(Vec<f32>);
    ///
    /// // SAFETY: the Vec is never resized or written once shared.
    /// unsafe impl Region for Samples {
    ///     fn start(&self) -> *const u8 {
    ///         self.0.as_ptr().cast()
    ///     }
    ///     fn size(&self) -> usize {
    ///         self.0.len() * 4
    ///     }
    ///     fn as_any(&self) -> &dyn std::any::Any {
    ///         self
    ///     }
    /// }
    ///
    /// let samples = Arc::new(Samples(vec![0.5; 6]));
    /// let at = samples.0.as_ptr();
    /// // SAFETY: nothing writes the samples.
    /// let data = unsafe { Data::in_place::<f32>(samples, 0, vec![2, 3], vec![12, 4]) }?;
    /// assert_eq!(data.view::<f32>()?.as_ptr(), at);
    /// # Ok::<(), dasrust::Error>(())
    /// ```
    pub unsafe fn in_place<T: Element>(
        region: Arc<dyn Region>,
        offset: usize,
        shape: Vec<usize>,
        strides: Vec<isize>,
    ) -> Result<Data> {
        let dtype = native::<T>();
        let memory = Memory::new(
            region.clone(),
            offset,
            shape.clone(),
            strides.clone(),
            dtype,
            "".into(),
        )?;
        let item = size_of::<T>();
        let dense = Dense::viewing(buffer_of(region), offset, shape.clone(), strides, item)
            .filter(viewable::<T>);
        Ok(Data::of(memory_recipe(memory), shape, dense))
    }

    /// Samples a recipe describes, read when first viewed or loaded; numbers
    /// stored byte-swapped are filled in native order.
    pub fn lazy(recipe: Recipe) -> Result<Data> {
        let recipe = native_order(recipe)?;
        let shape = recipe.shape().iter().map(|&n| n as usize).collect();
        Ok(Data::of(recipe, shape, None))
    }

    /// Samples of files a read found, read when first viewed or loaded by
    /// the native readers given.
    #[cfg(feature = "readers")]
    pub(crate) fn read_by(recipe: Recipe, readers: Readers) -> Result<Data> {
        let stored = Stored::of(&recipe)?;
        let data = Data::lazy(recipe)?;
        Ok(Data {
            readers: Some(readers),
            stored,
            ..data
        })
    }

    /// These samples in memory, and what they were read from let go: viewed
    /// in the bytes given, where those are the samples in order and lie as a
    /// view needs them, else read.
    #[cfg(any(feature = "readers", feature = "spool"))]
    pub(crate) fn detached(self, viewed: Option<Buffer>) -> Result<Data> {
        let dtype = &self.dtype().dtype;
        let viewed =
            viewed.map(|bytes| Dense::contiguous(bytes, self.shape.clone(), dtype.itemsize()));
        let fits = |dense: &Dense| by_number!(dtype, T => viewable::<T>(dense), _ => false);
        let dense = match viewed.filter(fits) {
            Some(dense) => dense,
            None => self.loaded()?.clone(),
        };
        let held = Data::of_dense(dense, self.dtype().clone())?;
        Ok(Data {
            stored: self.stored,
            ..held
        })
    }

    fn of(recipe: Recipe, shape: Vec<usize>, dense: Option<Dense>) -> Data {
        let loaded = Arc::new(Cache::default());
        if let Some(dense) = dense {
            let _ = loaded.dense.set(dense);
        }
        Data {
            origin: Origin::Recipe(recipe),
            shape,
            loaded,
            readers: None,
            stored: None,
            backend: Backend::default(),
        }
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> &CoordDType {
        match &self.origin {
            Origin::Recipe(recipe) => recipe.dtype(),
            Origin::Step(dtype) => dtype,
        }
    }

    /// Whether the samples are in memory, so viewing them reads nothing.
    pub fn is_loaded(&self) -> bool {
        self.loaded.dense.get().is_some()
    }

    /// Read the samples into memory, once.
    pub fn load(&self) -> Result<()> {
        self.loaded().map(|_| ())
    }

    /// The samples as an array of `T`, read first where they are lazy;
    /// refused where they are held as another type.
    pub fn view<T: Element>(&self) -> Result<ArrayViewD<'_, T>> {
        let asked = native::<T>();
        if *self.dtype() != asked {
            let held = self.dtype().name();
            return Err(Error::DType {
                asked: asked.name(),
                held,
            });
        }
        let dense = self.loaded()?;
        // SAFETY: the array holds the data's dtype, which is `T`'s; it is
        // viewable (`in_place`, and a fill's buffer is aligned and C-ordered),
        // and `in_place`'s caller keeps writers away while the view lives.
        unsafe { view_of(dense) }
    }

    /// The samples within `spans`, one `start..stop` per axis: the recipe
    /// sliced, and the array in memory viewed again, not copied. Of an array
    /// read from a file, a copy, so that a window kept does not hold the
    /// file's samples; of those a step is still to make, the part of them
    /// copied, once it has run.
    pub(crate) fn sliced(&self, spans: &[(usize, usize)]) -> Result<Data> {
        let windows: Vec<(i64, i64)> = spans.iter().map(|&(a, z)| (a as i64, z as i64)).collect();
        let shape: Vec<usize> = spans.iter().map(|(a, z)| z - a).collect();
        if self.is_pending() {
            let spans = spans.iter().map(|&(a, z)| Indexer::Span(a..z));
            return Ok(self.part(spans.collect()));
        }
        let dense = self
            .loaded
            .dense
            .get()
            .map(|d| match (dense_window(d, spans)?, &self.readers) {
                (window, Some(_)) => compact(&window, self.dtype()),
                (window, None) => Ok(window),
            })
            .transpose()?;
        Ok(Data {
            stored: self.stored.as_ref().map(|s| s.sliced(spans)),
            ..self.remade(self.recipe()?.slice(&windows), shape, dense)
        })
    }

    /// These samples, as no window of a stored array: where nothing says
    /// they still are one (`Patch::with_data`).
    pub(crate) fn unstored(self) -> Data {
        Data {
            stored: None,
            ..self
        }
    }

    /// These samples, the stored array they are a window of under the name
    /// `name` makes of its own.
    #[cfg(feature = "index")]
    pub(crate) fn renamed(mut self, name: impl FnOnce(&str) -> String) -> Data {
        if let Some(stored) = &mut self.stored {
            stored.base = name(&stored.base).into();
        }
        self
    }

    /// The id of the window of a stored array these samples are, while they
    /// are one: where a read made them, and only slices have been taken.
    pub(crate) fn stored_id(&self) -> Option<String> {
        self.stored.as_ref().map(Stored::id)
    }

    /// The samples each indexer takes along its axis: viewed again, as
    /// `sliced` views them, where each takes one run in order; else the
    /// part of the samples the positions lie in read, and the positions
    /// gathered from it into an array of their own.
    pub(crate) fn taken(&self, indexers: &[Indexer]) -> Result<Data> {
        let runs: Option<Vec<(usize, usize)>> = (indexers.iter())
            .map(|ix| ix.run().map(|r| (r.start, r.end)))
            .collect();
        if let Some(spans) = runs {
            // positions in a run are a slice of the samples, but no window
            // of the stored array, as dascore's source takes only slices
            let spanned = indexers.iter().all(|ix| matches!(ix, Indexer::Span(_)));
            let sliced = self.sliced(&spans)?;
            return Ok(Data {
                stored: sliced.stored.filter(|_| spanned),
                ..sliced
            });
        }
        match self.backend {
            Backend::Memory => Ok(self.picked(indexers)?.on(Backend::Memory)),
            Backend::Lazy => Ok(self.part(indexers.to_vec())),
        }
    }

    /// The samples each indexer takes along its axis, copied when they are
    /// asked for.
    fn part(&self, indexers: Vec<Indexer>) -> Data {
        let len = |ix: &Indexer| match ix {
            Indexer::Span(span) => span.len(),
            Indexer::Positions(p) => p.len(),
        };
        let made = (indexers.iter().map(len).collect(), self.dtype().clone());
        let gathered = indexers.iter().any(|ix| ix.run().is_none());
        let work = Work::Part { indexers, gathered };
        Data::pending("select", vec![self.clone()], made, work).on(self.backend)
    }

    /// The samples at positions, gathered into an array of their own.
    fn picked(&self, indexers: &[Indexer]) -> Result<Data> {
        let hull: Vec<(usize, usize)> = indexers.iter().map(hull_of).collect();
        let part = self.sliced(&hull)?;
        let picks: Vec<Vec<usize>> = (indexers.iter().zip(&hull))
            .map(|(ix, &(low, _))| match ix {
                Indexer::Span(span) => (span.start - low..span.end - low).collect(),
                Indexer::Positions(p) => p.iter().map(|i| i - low).collect(),
            })
            .collect();
        Data::of_dense(gathered(part.loaded()?, &picks)?, self.dtype().clone())
    }

    /// The samples with their axes in `order` (numpy's `transpose`): the
    /// recipe's axes permuted, and the array in memory viewed again.
    pub(crate) fn transposed(&self, order: &[usize]) -> Result<Data> {
        let axes: Vec<i64> = order.iter().map(|&a| a as i64).collect();
        let shape: Vec<usize> = order.iter().map(|&a| self.shape[a]).collect();
        if self.is_pending() {
            let order = order.to_vec();
            let work = Work::run(move |data| data[0].transposed(&order));
            let made = (shape, self.dtype().clone());
            let of = vec![self.clone()];
            return Ok(Data::pending("transpose", of, made, work).on(self.backend));
        }
        let dense = self.loaded.dense.get().map(|d| {
            let shape = order.iter().map(|&a| d.shape()[a]).collect();
            let strides = order.iter().map(|&a| d.strides()[a]).collect();
            Dense::viewing(d.buffer().clone(), d.offset(), shape, strides, d.itemsize())
                .ok_or_else(|| outside("A transpose"))
        });
        Ok(self.remade(self.recipe()?.transpose(&axes)?, shape, dense.transpose()?))
    }

    /// Samples laid end to end along `axis`, in the dtype numpy promotes
    /// theirs to, reading none (`lazy::join::concat`): each part's recipe, or
    /// the array it holds where a read's samples are already in memory. Read
    /// by the parts' readers, which every read shares. Where a step is still
    /// to make a part, they are joined once every part is made.
    #[cfg(feature = "spool")]
    pub(crate) fn joined(parts: &[&Data], axis: usize) -> Result<Data> {
        let backend = parts[0].backend;
        let first = parts[0].dtype();
        let dtype = match parts.iter().all(|data| data.dtype() == first) {
            true => first.clone(),
            false => {
                let held = parts.iter().map(|data| &data.dtype().dtype);
                let dtype = DType::promote_all(held).ok_or_else(|| {
                    CoreError::text(Kind::Type, "No dtype holds the samples of every part.")
                })?;
                CoordDType {
                    dtype,
                    big_endian: false,
                }
            }
        };
        if parts.iter().any(|data| data.is_pending()) {
            let mut shape = parts[0].shape.clone();
            shape[axis] = parts.iter().map(|data| data.shape[axis]).sum();
            let made = (shape, dtype);
            let parts = parts.iter().map(|&data| data.clone()).collect();
            let work =
                Work::run(move |parts| Data::joined(&parts.iter().collect::<Vec<_>>(), axis));
            return Ok(Data::pending("merge", parts, made, work).on(backend));
        }
        let recipes = (parts.iter())
            .map(|data| match data.loaded.dense.get() {
                // so a join reads no file again
                Some(dense) if data.readers.is_some() => dense_recipe(dense, data.dtype().clone()),
                _ => data.recipe(),
            })
            .collect::<Result<Vec<_>>>()?;
        let recipe = join::concat(
            &recipes.iter().collect::<Vec<_>>(),
            axis as i64,
            Some(dtype),
        )?;
        let shape = recipe.shape().iter().map(|&n| n as usize).collect();
        Ok(Data {
            readers: parts.iter().find_map(|d| d.readers.clone()),
            backend,
            ..Data::of(recipe, shape, None)
        })
    }

    /// The recipe of these samples: that of the array made where they are a
    /// step's.
    pub fn recipe(&self) -> Result<Recipe> {
        match &self.origin {
            Origin::Recipe(recipe) => Ok(recipe.slice(&[])),
            Origin::Step(dtype) => dense_recipe(self.loaded()?, dtype.clone()),
        }
    }

    /// The samples of another recipe over these (a slice, a transpose),
    /// read by the same readers; in memory where `dense` is.
    fn remade(&self, recipe: Recipe, shape: Vec<usize>, dense: Option<Dense>) -> Data {
        Data {
            readers: self.readers.clone(),
            backend: self.backend,
            ..Data::of(recipe, shape, dense)
        }
    }

    /// The cache entered by this thread, to fill it: a fill asking for its
    /// own data would wait on itself for ever (`Region`).
    fn entered(&self) -> Result<Filling> {
        Filling::enter(&self.loaded).ok_or_else(|| {
            let msg = "Samples were asked for by the thread that was making them: a region's \
                       start may not ask for its own, nor a step wait for a thread pool, whose \
                       other work may ask for what the step makes.";
            CoreError::text(Kind::Value, msg).into()
        })
    }

    fn loaded(&self) -> Result<&Dense> {
        if let Some(dense) = self.loaded.dense.get() {
            return Ok(dense);
        }
        // each before the one that takes it, which would else make it within
        // its own run: a long chain would take the thread's stack
        for (data, step) in self.awaited() {
            drop(step); // it lets go what it took
            data.filled()?;
        }
        self.filled()
    }

    /// The array, made here unless it is already: a step's once the arrays
    /// it takes are.
    fn filled(&self) -> Result<&Dense> {
        if let Some(dense) = self.loaded.dense.get() {
            return Ok(dense);
        }
        let _entered = self.entered()?;
        let made = || self.loaded.dense.get().expect("an array made");
        let Some(_making) = self.loaded.making() else {
            return Ok(made());
        };
        let step = locked(&self.loaded.step).clone();
        let fill = || match (&self.origin, &self.readers) {
            // (None where another maker has run the step meanwhile)
            (Origin::Step(dtype), _) => {
                let ran = step.as_ref().map(|step| step.ran(&self.shape, dtype));
                ran.transpose()
            }
            #[cfg(feature = "readers")]
            (Origin::Recipe(recipe), Some(natives)) => {
                Ok(Some(crate::read::fill(recipe, natives)?))
            }
            #[cfg(not(feature = "readers"))]
            (_, Some(none)) => match *none {},
            (Origin::Recipe(recipe), None) => {
                Ok(Some(fill::prepare(recipe)?.dense(&mut Unread, &NoReaders)?))
            }
        };
        // (a thread of a pool that waits for others takes another job of its
        // pool meanwhile, which may ask for these same samples)
        let alone = match self.origin {
            Origin::Step(_) => pool::worker(),
            Origin::Recipe(_) => pool::guest(),
        };
        let dense = match alone {
            true => pool::alone(fill)?,
            false => fill()?,
        };
        let Some(dense) = dense else {
            return Ok(made());
        };
        let dense = self.loaded.dense.get_or_init(|| dense);
        // what the step took is let go
        *locked(&self.loaded.step) = None;
        Ok(dense)
    }
}

/// A region's bytes as an Arrow buffer holding the region.
fn buffer_of(region: Arc<dyn Region>) -> Buffer {
    let size = region.size();
    let Some(start) = NonNull::new(region.start().cast_mut()).filter(|_| size > 0) else {
        return Buffer::from_vec(Vec::<u8>::new());
    };
    // SAFETY: the region keeps its `size` bytes from `start` allocated and
    // in place while it lives, and the buffer holds it; nothing writes them
    // while they are read (`Data::in_place`).
    unsafe { Buffer::from_custom_allocation(start, size, Arc::new(AssertUnwindSafe(region))) }
}

/// Whether an array can be viewed as `T`s: aligned for them, its strides
/// whole elements.
fn viewable<T: Element>(dense: &Dense) -> bool {
    let item = size_of::<T>() as isize;
    let whole = |(&n, &s): (&usize, &isize)| n < 2 || s % item == 0;
    let aligned = dense.ptr().cast::<T>().is_aligned();
    dense.size() == 0 || (aligned && dense.shape().iter().zip(dense.strides()).all(whole))
}

/// An ndarray view of an array of `T`s, refused where ndarray refuses
/// its shape.
///
/// # Safety
///
/// The array holds `T`s, is `viewable` as them, and nothing writes its
/// bytes while the view lives.
unsafe fn view_of<T: Element>(dense: &Dense) -> Result<ArrayViewD<'_, T>> {
    if !addressable(dense.shape(), dense.strides(), size_of::<T>()) {
        return Err(too_many(dense.shape()).into());
    }
    if dense.size() == 0 {
        let view = ArrayViewD::from_shape(IxDyn(dense.shape()), &[]);
        return view.map_err(|_| too_many(dense.shape()).into());
    }
    let item = size_of::<T>();
    let mut first = dense.ptr();
    let (mut strides, mut flipped) = (vec![], vec![]);
    // ndarray takes positive strides from the lowest element: each axis
    // walking down is turned around after
    for (axis, (&n, &s)) in dense.shape().iter().zip(dense.strides()).enumerate() {
        if n > 1 && s < 0 {
            first = first.wrapping_offset((n as isize - 1) * s);
            flipped.push(axis);
        }
        strides.push(if n > 1 { s.unsigned_abs() / item } else { 0 });
    }
    let shape = IxDyn(dense.shape()).strides(IxDyn(&strides));
    // SAFETY: every element lies in the buffer, and the elements span
    // less than `isize::MAX` bytes and number fewer (`Dense`'s checked
    // layout); the buffer lives as long as `dense`; the caller's contract
    // covers the rest.
    let mut view = unsafe { ArrayViewD::from_shape_ptr(shape, first.cast::<T>()) };
    for axis in flipped {
        view.invert_axis(Axis(axis));
    }
    Ok(view)
}

/// Refuse `values` that an array of `shape` in C order does not hold, or a
/// shape whose layout cannot be addressed.
pub(crate) fn holds<T>(values: &[T], shape: &[usize]) -> Result<()> {
    if c_layout(shape, size_of::<T>()).is_none() {
        return Err(too_many(shape).into());
    }
    let count = shape.iter().try_fold(1usize, |n, &x| n.checked_mul(x));
    if count != Some(values.len()) {
        let expected = vec![count.unwrap_or(usize::MAX)];
        let found = vec![values.len()];
        return Err(Error::Shape { expected, found });
    }
    Ok(())
}

/// The refusal of an array with more elements than can be addressed.
fn too_many(shape: &[usize]) -> CoreError {
    let msg = format!("An array of shape {shape:?} has more elements than can be addressed.");
    CoreError::text(Kind::Value, msg)
}

/// The refusal of an array made over a buffer it does not lie in, which
/// the arrays this crate makes never are.
fn outside(what: &str) -> Error {
    let msg = format!("{what} of an array in memory falls outside its buffer.");
    CoreError::text(Kind::Value, msg).into()
}

/// The part of an array within `spans`, over the same buffer.
fn dense_window(dense: &Dense, spans: &[(usize, usize)]) -> Result<Dense> {
    let shape: Vec<usize> = spans.iter().map(|(a, z)| z - a).collect();
    let mut offset = dense.offset() as isize;
    if !shape.contains(&0) {
        for (&(start, _), &stride) in spans.iter().zip(dense.strides()) {
            offset += start as isize * stride;
        }
    }
    let (buffer, strides) = (dense.buffer().clone(), dense.strides().to_vec());
    Dense::viewing(buffer, offset as usize, shape, strides, dense.itemsize())
        .ok_or_else(|| outside("A window"))
}

/// The samples an indexer's positions lie within, as a `start..stop`.
fn hull_of(indexer: &Indexer) -> (usize, usize) {
    match indexer {
        Indexer::Span(span) => (span.start, span.end),
        Indexer::Positions(p) => match (p.iter().min(), p.iter().max()) {
            (Some(&low), Some(&high)) => (low, high + 1),
            _ => (0, 0),
        },
    }
}

/// The elements at `picks` along each axis of an array, in C order, in a
/// buffer of their own.
fn gathered(dense: &Dense, picks: &[Vec<usize>]) -> Result<Dense> {
    let inside = (picks.iter().zip(dense.shape())).all(|(p, &n)| p.iter().all(|&i| i < n));
    if picks.len() != dense.ndim() || !inside {
        return Err(outside("A gather"));
    }
    let item = dense.itemsize();
    let shape: Vec<usize> = picks.iter().map(Vec::len).collect();
    let count = match shape.contains(&0) {
        true => Some(0),
        false => (shape.iter()).try_fold(1usize, |all, &n| all.checked_mul(n)),
    };
    let len = count.and_then(|count| count.checked_mul(item));
    let out = len.and_then(|len| MutableBuffer::try_from_len_zeroed(len).ok());
    let (Some(count), Some(mut out)) = (count, out) else {
        return Err(output::unallocated(len.unwrap_or(usize::MAX)).into());
    };
    if count > 0 {
        let (from, to) = (dense.ptr(), out.as_mut_ptr());
        // each pick as bytes from the first element
        let steps: Vec<Vec<isize>> = (picks.iter().zip(dense.strides()))
            .map(|(p, &stride)| p.iter().map(|&i| i as isize * stride).collect())
            .collect();
        let (outer, inner) = steps.split_at(steps.len() - 1);
        let (mut at, mut written) = (vec![0usize; outer.len()], 0);
        loop {
            let row: isize = (outer.iter().zip(&at)).map(|(s, &k)| s[k]).sum();
            for &step in &inner[0] {
                // SAFETY: each pick is a position along its axis (checked
                // above), so the element lies in the array and the array in
                // its buffer (`Dense`); `out` holds `count` elements, this
                // one of them. Copying through pointers makes no slice of
                // the source, whose other bytes a region's holder may
                // change (`Region`).
                unsafe {
                    let element = from.offset(row + step);
                    std::ptr::copy_nonoverlapping(element, to.add(written * item), item);
                }
                written += 1;
            }
            // the next row, the last outer axis turning fastest
            let Some(axis) = (0..at.len()).rev().find(|&a| at[a] + 1 < shape[a]) else {
                break;
            };
            at[axis] += 1;
            at[axis + 1..].fill(0);
        }
    }
    Ok(Dense::contiguous(out.into(), shape, item))
}

/// The recipe of an array of `dtype` in a buffer of its own, read where it
/// lies.
fn dense_recipe(dense: &Dense, dtype: CoordDType) -> Result<Recipe> {
    let region = Arc::new(Held(dense.buffer().clone()));
    let (shape, strides) = (dense.shape().to_vec(), dense.strides().to_vec());
    let memory = Memory::new(region, dense.offset(), shape, strides, dtype, "".into())?;
    Ok(memory_recipe(memory))
}

/// The recipe of an array in memory: one member reading all of it.
fn memory_recipe(memory: Memory) -> Recipe {
    let shape: Vec<i64> = memory.shape().iter().map(|&n| n as i64).collect();
    let starts = vec![0; shape.len()];
    Recipe::of_source(Source::Memory(memory), shape.clone(), starts, shape)
}

/// A recipe of numbers stored byte-swapped, filled in native order instead.
fn native_order(recipe: Recipe) -> Result<Recipe> {
    let held = recipe.dtype();
    let swapped = held.big_endian && held.dtype.itemsize() > 1 && Prim::of(&held.dtype).is_some();
    if !swapped {
        return Ok(recipe);
    }
    let mut block = recipe.block()?;
    block.dtype = CoordDType::native(held.dtype.clone());
    Ok(Recipe::shown(block, recipe.ndim()))
}

/// The host of a fill without an interpreter, which reads nothing itself.
pub(crate) struct Unread;

impl Host for Unread {
    fn read(&mut self, _: &Task<'_>, _: &mut Place<'_>) -> std::result::Result<(), CoreError> {
        let msg = "Part of this array is read by dascore, which is not here: a stored array no native reader reads, or a conversion this crate does not make.";
        Err(CoreError::text(Kind::NotImplemented, msg))
    }
}

#[cfg(test)]
mod tests {
    use dasrust_core::lazy::block::Block;

    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use dasrust_core::lazy::source::Constant;
    use dasrust_core::values::Num;

    /// A view's elements in logical order.
    fn listed<T: Copy>(view: ArrayViewD<'_, T>) -> Vec<T> {
        view.iter().copied().collect()
    }

    #[test]
    fn a_vec_is_viewed_where_it_lies() {
        let values: Vec<f64> = (0..6).map(f64::from).collect();
        let at = values.as_ptr();
        let data = Data::from_vec(values, vec![2, 3]).unwrap();
        let view = data.view::<f64>().unwrap();
        assert_eq!(view.as_ptr(), at);
        assert_eq!(view[[1, 2]], 5.0);
        assert!(data.is_loaded());
    }

    #[test]
    fn any_byte_but_zero_is_true() {
        let bytes = Buffer::from_vec(vec![0u8, 1, 255]);
        let dense = Dense::viewing(bytes, 0, vec![3], vec![1], 1).unwrap();
        let data = Data::of_dense(dense, CoordDType::native(DType::Bool)).unwrap();
        let (dense, _) = data.floats().unwrap();
        let floats = lanes::view::<f64>(&dense).unwrap();
        assert_eq!(listed(floats), [0.0, 1.0, 1.0]);
    }

    #[test]
    fn a_vec_of_another_length_is_refused() {
        let out = Data::from_vec(vec![0f32; 5], vec![2, 3]);
        assert!(matches!(out, Err(Error::Shape { .. })));
    }

    #[test]
    fn a_view_as_another_type_is_refused() {
        let data = Data::from_vec(vec![0f32; 4], vec![4]).unwrap();
        let out = data.view::<f64>();
        let Err(Error::DType { asked, held }) = out else {
            panic!("a view as f64 of float32 data");
        };
        assert_eq!((asked.as_str(), held.as_str()), ("float64", "float32"));
    }

    #[test]
    fn a_window_views_the_same_memory() {
        let values: Vec<i32> = (0..12).collect();
        let data = Data::from_vec(values, vec![3, 4]).unwrap();
        let window = data.sliced(&[(1, 3), (2, 4)]).unwrap();
        let view = window.view::<i32>().unwrap();
        assert_eq!(view.shape(), [2, 2]);
        assert_eq!(listed(view.view()), [6, 7, 10, 11]);
        let whole = data.view::<i32>().unwrap();
        assert_eq!(view.as_ptr(), &whole[[1, 2]] as *const i32);
    }

    #[cfg(feature = "readers")]
    #[test]
    fn a_window_of_a_file_does_not_hold_the_file() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/data/mseed_small.mseed"
        );
        let data = crate::read(path).unwrap().remove(0).data().clone();
        data.load().unwrap();
        let spans = [(0, data.shape()[0]), (3, 9)];
        let window = data.sliced(&spans).unwrap();
        let held = window.loaded().unwrap();
        assert_eq!(held.buffer().len(), held.size() * held.itemsize());
        assert!(held.buffer().len() < data.loaded().unwrap().buffer().len());
    }

    #[test]
    fn an_empty_window_views_nothing() {
        let data = Data::from_vec(vec![1u8, 2, 3], vec![3]).unwrap();
        let window = data.sliced(&[(3, 3)]).unwrap();
        assert_eq!(window.view::<u8>().unwrap().len(), 0);
    }

    /// Bytes laid out as a test states them.
    struct Bytes(Vec<u8>);

    // SAFETY: the Vec is never written once shared.
    unsafe impl Region for Bytes {
        fn start(&self) -> *const u8 {
            self.0.as_ptr()
        }

        fn size(&self) -> usize {
            self.0.len()
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn memory_walked_backwards_is_viewed_in_place() {
        let values: Vec<u8> = (0u16..4).flat_map(|v| v.to_ne_bytes()).collect();
        let region = Arc::new(Bytes(values));
        // SAFETY: nothing writes the bytes.
        let data = unsafe { Data::in_place::<u16>(region, 6, vec![4], vec![-2]) }.unwrap();
        let view = data.view::<u16>().unwrap();
        assert_eq!(listed(view), [3, 2, 1, 0]);
    }

    #[test]
    fn unaligned_memory_is_copied_to_be_viewed() {
        let mut values = vec![0u8];
        values.extend((1u32..4).flat_map(|v| v.to_ne_bytes()));
        let region = Arc::new(Bytes(values));
        // SAFETY: nothing writes the bytes.
        let data = unsafe { Data::in_place::<u32>(region, 1, vec![3], vec![4]) }.unwrap();
        assert!(!data.is_loaded());
        assert_eq!(listed(data.view::<u32>().unwrap()), [1, 2, 3]);
    }

    #[cfg(feature = "readers")]
    #[test]
    fn samples_are_viewed_in_their_bytes_where_they_lie_aligned() {
        macro_rules! check {
            ($($t:ty),*) => {$(
                let values = [1 as $t, 2 as $t, 3 as $t];
                for at in 0..=size_of::<$t>() {
                    // a message `at` bytes into a longer one
                    let mut bytes = vec![0; at];
                    bytes.extend(values.iter().flat_map(|x| x.to_ne_bytes()));
                    let bytes = Buffer::from_vec(bytes).slice(at);
                    let sent = bytes.as_ptr().cast::<$t>();
                    let data = Data::from_vec(values.to_vec(), vec![3]).unwrap();
                    let data = data.detached(Some(bytes)).unwrap();
                    let view = data.view::<$t>().unwrap();
                    assert_eq!(view.as_ptr() == sent, sent.is_aligned());
                    assert!(view.as_ptr().is_aligned());
                    assert_eq!(listed(view), values);
                }
            )*};
        }
        check!(i8, i16, i32, i64, u8, u16, u32, u64, f32, f64);
    }

    #[test]
    fn memory_outside_its_region_is_refused() {
        let region = Arc::new(Bytes(vec![0; 8]));
        // SAFETY: nothing writes the bytes.
        let out = unsafe { Data::in_place::<f32>(region, 4, vec![2], vec![4]) };
        assert!(matches!(out, Err(Error::Core(_))));
    }

    #[test]
    fn memory_past_what_can_be_addressed_is_refused() {
        let s = isize::MAX - 3;
        let layouts = [
            (vec![usize::MAX, usize::MAX], vec![s, s]),
            (vec![usize::MAX], vec![0]),
            (vec![1 << 32, 1 << 31], vec![0, 0]),
        ];
        for (shape, strides) in layouts {
            let region = Arc::new(Bytes(vec![0; 32]));
            // SAFETY: nothing writes the bytes.
            let out = unsafe { Data::in_place::<u8>(region, 0, shape.clone(), strides) };
            assert!(matches!(out, Err(Error::Core(_))), "{shape:?}");
        }
        let empty = Data::from_vec(Vec::<f32>::new(), vec![0, usize::MAX]);
        assert!(matches!(empty, Err(Error::Core(_))));
        let wide = Data::from_vec(Vec::<u8>::new(), vec![0, isize::MAX as usize, 2]);
        assert!(matches!(wide, Err(Error::Core(_))));
        let fits = Data::from_vec(Vec::<u8>::new(), vec![0, isize::MAX as usize]);
        assert_eq!(fits.unwrap().view::<u8>().unwrap().len(), 0);
    }

    #[test]
    fn numbers_stored_big_endian_load_native() {
        let values: Vec<u8> = [1.5f32, -2.0]
            .iter()
            .flat_map(|v| v.to_be_bytes())
            .collect();
        let dtype = CoordDType {
            dtype: DType::Float(FloatTy::F32),
            big_endian: true,
        };
        let memory = Memory::new(
            Arc::new(Bytes(values)),
            0,
            vec![2],
            vec![4],
            dtype,
            "".into(),
        );
        let data = Data::lazy(memory_recipe(memory.unwrap())).unwrap();
        assert_eq!(data.dtype(), &native::<f32>());
        assert_eq!(listed(data.view::<f32>().unwrap()), [1.5, -2.0]);
    }

    #[test]
    fn positions_are_gathered_on_every_axis() {
        let data = Data::from_vec((0..24).collect::<Vec<i32>>(), vec![2, 3, 4]).unwrap();
        let picks = [
            Indexer::Positions(vec![1, 0]),
            Indexer::Span(1..3),
            Indexer::Positions(vec![3, 0, 3]),
        ];
        let out = data.taken(&picks).unwrap();
        assert_eq!(out.shape(), [2, 2, 3]);
        let mut expected = vec![];
        for a in [1, 0] {
            for b in [1, 2] {
                expected.extend([3, 0, 3].map(|c| a * 12 + b * 4 + c));
            }
        }
        assert_eq!(listed(out.view::<i32>().unwrap()), expected);
    }

    #[test]
    fn memory_walked_backwards_is_gathered() {
        let values: Vec<u8> = (0u16..4).flat_map(|v| v.to_ne_bytes()).collect();
        // SAFETY: nothing writes the bytes.
        let data = unsafe { Data::in_place::<u16>(Arc::new(Bytes(values)), 6, vec![4], vec![-2]) };
        let out = data
            .unwrap()
            .taken(&[Indexer::Positions(vec![3, 0])])
            .unwrap();
        assert_eq!(listed(out.view::<u16>().unwrap()), [0, 3]);
    }

    #[test]
    fn a_take_of_nothing_is_empty() {
        let data = Data::from_vec(vec![1.0f64; 6], vec![2, 3]).unwrap();
        let out = data.taken(&[Indexer::Positions(vec![]), Indexer::Positions(vec![2, 0])]);
        assert_eq!(out.unwrap().shape(), [0, 2]);
    }

    #[test]
    fn a_transpose_views_the_same_memory() {
        let data = Data::from_vec((0..6).collect::<Vec<i64>>(), vec![2, 3]).unwrap();
        let out = data.transposed(&[1, 0]).unwrap();
        let view = out.view::<i64>().unwrap();
        assert_eq!(view.shape(), [3, 2]);
        assert_eq!(listed(view.view()), [0, 3, 1, 4, 2, 5]);
        assert_eq!(view.as_ptr(), data.view::<i64>().unwrap().as_ptr());
    }

    /// Bytes whose every read waits a while, counting the reads.
    struct Slow {
        bytes: Vec<u8>,
        reads: AtomicUsize,
    }

    // SAFETY: the Vec is never written once shared.
    unsafe impl Region for Slow {
        fn start(&self) -> *const u8 {
            self.reads.fetch_add(1, Ordering::Relaxed);
            std::thread::sleep(Duration::from_millis(5));
            self.bytes.as_ptr()
        }

        fn size(&self) -> usize {
            self.bytes.len()
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// Bytes whose start loads the data made from them.
    struct Loops {
        bytes: Vec<u8>,
        data: OnceLock<Data>,
        inner: Mutex<Option<Result<()>>>,
    }

    // SAFETY: the Vec is never written once shared.
    unsafe impl Region for Loops {
        fn start(&self) -> *const u8 {
            if let Some(data) = self.data.get() {
                *self.inner.lock().unwrap() = Some(data.load());
            }
            self.bytes.as_ptr()
        }

        fn size(&self) -> usize {
            self.bytes.len()
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn an_output_past_what_can_be_allocated_is_refused() {
        // 2^60 float64s: their strides and span fit an isize, their bytes not
        let constant = Source::Constant(Constant {
            value: Num::PyFloat(0.5),
            dtype: native::<f64>(),
        });
        let n = 1i64 << 60;
        let data = Data::lazy(Recipe::of_source(constant, vec![n], vec![0], vec![n])).unwrap();
        assert!(matches!(data.load(), Err(Error::Core(_))));
        // numpy holds isize::MAX int8s, which Arrow's rounding to 64 bytes
        // cannot allocate: refused as memory not given, not a panic
        let zeros = Source::Constant(Constant {
            value: Num::PyInt(0),
            dtype: native::<i8>(),
        });
        let n = i64::MAX;
        let data = Data::lazy(Recipe::of_source(zeros, vec![n], vec![0], vec![n])).unwrap();
        let refused = data.load().unwrap_err();
        assert_eq!(refused.kind(), Some(Kind::Memory), "{refused}");
    }

    #[test]
    fn an_empty_shape_past_what_can_be_addressed_is_refused() {
        // no element, but strides of the other axes past an isize
        let dtype = native::<f64>();
        for shape in [vec![0, i64::MAX], vec![0, 1 << 62, 4], vec![i64::MAX, 0, 2]] {
            let block = Block::empty(shape.clone(), dtype.clone(), Arc::from([]), Arc::from([]));
            let data = Data::lazy(Recipe::new(block)).unwrap();
            assert!(matches!(data.load(), Err(Error::Core(_))), "{shape:?}");
        }
        let fits = Block::empty(vec![0, 1 << 40], dtype, Arc::from([]), Arc::from([]));
        let data = Data::lazy(Recipe::new(fits)).unwrap();
        assert_eq!(data.view::<f64>().unwrap().shape(), [0, 1 << 40]);
    }

    #[test]
    fn a_fill_asking_for_its_own_data_is_refused() {
        let region = Arc::new(Loops {
            bytes: [2i32; 4].iter().flat_map(|v| v.to_ne_bytes()).collect(),
            data: OnceLock::new(),
            inner: Mutex::new(None),
        });
        let memory = Memory::new(
            region.clone(),
            0,
            vec![4],
            vec![4],
            native::<i32>(),
            "".into(),
        );
        let data = Data::lazy(memory_recipe(memory.unwrap())).unwrap();
        assert!(region.data.set(data.clone()).is_ok());
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::spawn(move || done.send(data.view::<i32>().map(|v| v.sum())));
        let outer = finished.recv_timeout(Duration::from_secs(30));
        assert_eq!(outer.expect("the fill finishes").unwrap(), 8);
        let inner = region
            .inner
            .lock()
            .unwrap()
            .take()
            .expect("the fill read the region");
        assert!(matches!(inner, Err(Error::Core(e)) if e.kind() == Kind::Value));
    }

    #[test]
    fn clones_viewing_at_once_fill_once() {
        let reads_of = |threads: usize| {
            let region = Arc::new(Slow {
                bytes: [1.5f32; 8].iter().flat_map(|v| v.to_ne_bytes()).collect(),
                reads: 0.into(),
            });
            let memory = Memory::new(
                region.clone(),
                0,
                vec![8],
                vec![4],
                native::<f32>(),
                "".into(),
            );
            let data = Data::lazy(memory_recipe(memory.unwrap())).unwrap();
            let before = region.reads.load(Ordering::Relaxed);
            let barrier = Barrier::new(threads);
            std::thread::scope(|scope| {
                for _ in 0..threads {
                    let (data, barrier) = (data.clone(), &barrier);
                    scope.spawn(move || {
                        barrier.wait();
                        assert_eq!(data.view::<f32>().unwrap().sum(), 12.0);
                    });
                }
            });
            assert!(data.is_loaded());
            region.reads.load(Ordering::Relaxed) - before
        };
        assert_eq!(reads_of(8), reads_of(1));
    }

    #[test]
    fn clones_share_one_fill() {
        let constant = Source::Constant(Constant {
            value: Num::PyFloat(0.5),
            dtype: native::<f64>(),
        });
        let recipe = Recipe::of_source(constant, vec![3], vec![0], vec![3]);
        let data = Data::lazy(recipe).unwrap();
        let clone = data.clone();
        data.load().unwrap();
        assert!(clone.is_loaded());
        let at = data.view::<f64>().unwrap().as_ptr();
        assert_eq!(clone.view::<f64>().unwrap().as_ptr(), at);
    }

    #[test]
    fn a_lazy_recipe_fills_once() {
        let constant = Source::Constant(Constant {
            value: Num::PyFloat(2.5),
            dtype: native::<f64>(),
        });
        let recipe = Recipe::of_source(constant, vec![2, 2], vec![0, 0], vec![2, 2]);
        let data = Data::lazy(recipe).unwrap();
        assert!(!data.is_loaded());
        let first = data.view::<f64>().unwrap().as_ptr();
        assert!(data.is_loaded());
        assert_eq!(data.view::<f64>().unwrap().as_ptr(), first);
        assert_eq!(
            data.sliced(&[(1, 2), (0, 2)])
                .unwrap()
                .view::<f64>()
                .unwrap()
                .sum(),
            5.0
        );
    }
}
