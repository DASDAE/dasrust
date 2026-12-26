//! A patch: data, the coordinates labelling it and its attributes, shared
//! and immutable; every change gives a new patch.

#[cfg(feature = "spool")]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use dasrust_core::coords::Coord;
use dasrust_core::error::Kind;
#[cfg(feature = "index")]
use dasrust_core::index::hive;
use dasrust_core::manager::{CoordManager, reshape};
use dasrust_core::units::{self, num::Num};
use dasrust_core::values::CoordDType;
use dasrust_core::values::text::py_list;
use ndarray::ArrayViewD;

use crate::attrs::{Attrs, Value};
use crate::coords::{Coordinate, coordinate, coordinates};
use crate::data::{Backend, Data, Element};
use crate::error::{Error, Result};
use crate::ids;
use crate::select::{Indexer, Query, Samples, iselect_indexers, select_indexers};

/// Samples with the coordinates that label them and attrs, dascore's
/// `Patch`. It never changes: what selects or computes gives another one. A
/// clone shares the patch and what it has read, and threads may share it.
#[derive(Clone, Debug)]
pub struct Patch(Arc<Inner>);

#[derive(Debug)]
struct Inner {
    coords: CoordManager,
    /// The attrs, made by `stamp` on first read where it is given.
    attrs: OnceLock<Attrs>,
    stamp: Option<Stamp>,
    data: Data,
    /// The patch's own, which its clones share and no other patch has: as
    /// dascore's `_instance_id` tells a spool's members apart.
    #[cfg(feature = "spool")]
    instance: u64,
    /// The key of the patch a read found, kept by every patch made of it,
    /// as dascore keeps a patch's `ArraySource`.
    source_key: Option<Arc<str>>,
}

/// The instances made so far in the process.
#[cfg(feature = "spool")]
static INSTANCES: AtomicU64 = AtomicU64::new(0);

/// What makes a patch's attrs when they are first read: a merged
/// output's, whose data id hashes every label of the grid it moved onto,
/// which nothing that reads its samples asks for.
#[derive(Clone)]
struct Stamp(Arc<dyn Fn() -> Attrs + Send + Sync>);

impl std::fmt::Debug for Stamp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Stamp")
    }
}

impl Inner {
    fn new(coords: CoordManager, attrs: Attrs, data: Data, source_key: Option<Arc<str>>) -> Inner {
        Inner::of(coords, (OnceLock::from(attrs), None), data, source_key)
    }

    fn of(
        coords: CoordManager,
        (attrs, stamp): (OnceLock<Attrs>, Option<Stamp>),
        data: Data,
        source_key: Option<Arc<str>>,
    ) -> Inner {
        Inner {
            coords,
            attrs,
            stamp,
            data,
            #[cfg(feature = "spool")]
            instance: INSTANCES.fetch_add(1, Ordering::Relaxed),
            source_key,
        }
    }
}

impl Patch {
    /// The patch of this data, refused where its shape is not the
    /// coordinates'.
    pub fn new(data: Data, coords: CoordManager, attrs: Attrs) -> Result<Patch> {
        Patch::checked(data, coords, attrs, None)
    }

    /// The patch of a read's samples, found as the patch of this key.
    #[cfg(feature = "readers")]
    pub(crate) fn read(
        data: Data,
        coords: CoordManager,
        attrs: Attrs,
        key: Arc<str>,
    ) -> Result<Patch> {
        Patch::checked(data, coords, attrs, Some(key))
    }

    fn checked(
        data: Data,
        coords: CoordManager,
        attrs: Attrs,
        source_key: Option<Arc<str>>,
    ) -> Result<Patch> {
        shaped(&data, &coords)?;
        Ok(Patch(Arc::new(Inner::new(coords, attrs, data, source_key))))
    }

    /// The patch of this data, its attrs made by `stamp` when first read,
    /// once, its clones sharing them.
    #[cfg(feature = "spool")]
    pub(crate) fn stamped(
        data: Data,
        coords: CoordManager,
        stamp: impl Fn() -> Attrs + Send + Sync + 'static,
    ) -> Result<Patch> {
        shaped(&data, &coords)?;
        let attrs = (OnceLock::new(), Some(Stamp(Arc::new(stamp))));
        Ok(Patch(Arc::new(Inner::of(coords, attrs, data, None))))
    }

    /// This patch with other data of its shape. Nothing says the data are
    /// the ones the attrs' data id names, so it is left out and the attrs
    /// raw, where dascore gives a random one.
    pub fn with_data(&self, data: Data) -> Result<Patch> {
        let mut attrs = self.attrs().clone();
        if attrs.get("data_id").is_some() {
            attrs.insert("data_id", "");
        }
        // nor that they are a window of the array a read stored
        let (coords, source) = (self.0.coords.clone(), self.0.source_key.clone());
        let data = data.unstored().on(self.backend());
        Patch::checked(data, coords, attrs, source)
    }

    /// The patch whose samples `run` makes of this one's, at these
    /// coordinates and with these attrs: for a step of a caller's own, as
    /// the methods of a patch are made. It computes when they do
    /// (`set_backend`): on the lazy backend `run` waits, and what it refuses
    /// is an `Error::Step` naming `step`. Refused where what it makes is not
    /// of the coordinates' shape and of `dtype`.
    ///
    /// `run` may be called several times, on any thread. On a thread of a
    /// rayon pool (`rayon::current_thread_index().is_some()`) it must not
    /// wait for another pool: as the thread waits it takes other work of its
    /// own pool, such as the next patch, and holds that one's samples too,
    /// or asks for those it is making, which is refused.
    ///
    /// ```
    /// # use dasrust::{Attrs, Backend, Patch, manager, range};
    /// use dasrust::Data;
    /// # let x = range(0, 1, 3, None)?;
    /// # let patch = Patch::new(
    /// #     Data::from_vec(vec![1.0, 2.0, 3.0], vec![3])?,
    /// #     manager(&["x"], vec![("x", None, x)])?,
    /// #     Attrs::new(),
    /// # )?;
    ///
    /// let lazy = patch.set_backend(Backend::Lazy);
    /// let (coords, attrs) = (lazy.coords().clone(), lazy.attrs().clone());
    /// let squares = lazy.computed("square", coords, attrs, lazy.dtype().clone(), |data| {
    ///     let squares = data.view::<f64>()?.mapv(|v| v * v);
    ///     Data::from_vec(squares.iter().copied().collect(), data.shape().to_vec())
    /// })?;
    /// assert!(squares.is_pending());
    /// assert_eq!(squares.view::<f64>()?[[2]], 9.0);
    /// # Ok::<(), dasrust::Error>(())
    /// ```
    pub fn computed(
        &self,
        step: &str,
        coords: CoordManager,
        attrs: Attrs,
        dtype: CoordDType,
        run: impl Fn(&Data) -> Result<Data> + Send + Sync + 'static,
    ) -> Result<Patch> {
        let data = self.0.data.then(step, (coords.shape()?, dtype), run)?;
        Ok(self.made(coords, attrs, data))
    }

    /// This patch with its methods computing as `backend` says
    /// (`Patch.set_backend`): at once, as a patch is made, or when the
    /// samples they give are first used. What is made of it (by a method, a
    /// selection, a merge) is on the same backend. Samples waiting already
    /// go on doing so.
    pub fn set_backend(&self, backend: Backend) -> Patch {
        match self.backend() == backend {
            true => self.clone(),
            false => Patch(Arc::new(Inner::of(
                self.0.coords.clone(),
                (self.0.attrs.clone(), self.0.stamp.clone()),
                self.0.data.clone().on(backend),
                self.0.source_key.clone(),
            ))),
        }
    }

    /// This patch on the backend of the spool that hands it out, or as it is
    /// where that has none.
    #[cfg(feature = "spool")]
    pub(crate) fn on(self, backend: Option<Backend>) -> Patch {
        match backend {
            Some(backend) if backend != self.backend() => {
                self.over(self.0.data.clone().on(backend))
            }
            _ => self,
        }
    }

    /// When the methods of this patch compute.
    pub fn backend(&self) -> Backend {
        self.0.data.backend()
    }

    /// Whether the samples are still to be computed, by the first use of
    /// them: after a method on the lazy backend. Those of a file not read
    /// yet are not (`is_loaded`).
    pub fn is_pending(&self) -> bool {
        self.0.data.is_pending()
    }

    /// The names of the steps that are to run for the samples of this patch,
    /// in the order in which they run, none where it is not pending. Those of
    /// the methods are their names; `"select"`, `"transpose"` and `"merge"`
    /// only take samples and lay them out, and change none.
    pub fn pending_steps(&self) -> Vec<String> {
        self.0.data.pending_steps()
    }

    /// The bytes of samples in memory while those of this patch are
    /// computed, at the step that takes and gives the most: what to go by
    /// to compute several at once. A step may need as much again for its
    /// work.
    pub fn working_bytes(&self) -> usize {
        self.0.data.working_bytes()
    }

    /// The same patch over `data`, the same samples held another way.
    #[cfg(feature = "spool")]
    fn over(&self, data: Data) -> Patch {
        Patch(Arc::new(Inner {
            coords: self.0.coords.clone(),
            attrs: self.0.attrs.clone(),
            stamp: self.0.stamp.clone(),
            data,
            instance: self.0.instance,
            source_key: self.0.source_key.clone(),
        }))
    }

    /// Another patch made of this one, its source kept.
    pub(crate) fn made(&self, coords: CoordManager, attrs: Attrs, data: Data) -> Patch {
        let source = self.0.source_key.clone();
        Patch(Arc::new(Inner::new(coords, attrs, data, source)))
    }

    pub fn dims(&self) -> &[String] {
        &self.0.coords.dims
    }

    pub fn shape(&self) -> &[usize] {
        self.0.data.shape()
    }

    pub fn dtype(&self) -> &CoordDType {
        self.0.data.dtype()
    }

    pub fn coords(&self) -> &CoordManager {
        &self.0.coords
    }

    /// The patch's coordinates, in the order its manager holds them.
    pub fn coordinates(&self) -> impl ExactSizeIterator<Item = Coordinate<'_>> {
        coordinates(&self.0.coords)
    }

    /// The patch's coordinate of this name.
    pub fn coordinate(&self, name: &str) -> Result<Coordinate<'_>> {
        coordinate(&self.0.coords, name)
    }

    pub fn attrs(&self) -> &Attrs {
        let stamp = || (self.0.stamp.as_ref().expect("attrs unmade have a stamp").0)();
        self.0.attrs.get_or_init(stamp)
    }

    pub fn data(&self) -> &Data {
        &self.0.data
    }

    /// The data as an array of `T`, read first where it is lazy.
    pub fn view<T: Element>(&self) -> Result<ArrayViewD<'_, T>> {
        self.0.data.view()
    }

    /// This patch, its data read into memory, or computed there, and kept by
    /// it and its clones: not by the spool that gave it, whose next `get`
    /// gives a patch to load again. A patch of the lazy backend is on that of
    /// memory once loaded, as dascore's is.
    pub fn load(&self) -> Result<Patch> {
        self.0.data.load()?;
        Ok(self.set_backend(Backend::Memory))
    }

    pub fn is_loaded(&self) -> bool {
        self.0.data.is_loaded()
    }

    /// The patch's identity, which its clones share and no other patch
    /// has in the process: dascore's spool holds one member an instance,
    /// and names it by it.
    #[cfg(feature = "spool")]
    pub(crate) fn instance(&self) -> u64 {
        self.0.instance
    }

    /// This patch as a spool that holds it hands it out: the same one, but
    /// where its samples are in a file still, or to be computed, what is
    /// made of them is kept by the patch handed out and its clones, not by
    /// the spool's.
    #[cfg(feature = "spool")]
    pub(crate) fn handed_out(&self) -> Patch {
        match self.0.data.unshared() {
            Some(data) => self.over(data),
            None => self.clone(),
        }
    }

    /// The key of the patch a read found these samples as, None for any
    /// other patch's.
    #[cfg(feature = "spool")]
    pub(crate) fn source_key(&self) -> Option<&str> {
        self.0.source_key.as_deref()
    }

    /// The patch these queries select (`Patch.select`): the coordinates
    /// selected, and the data sliced, lazily where it is lazy and viewed
    /// again where it is in memory. Positions that are not one run in
    /// order (unsorted labels, text matched on a dimension) read the part
    /// of the data they lie in and gather them into an array of their own.
    /// A name no coordinate has is refused, as dascore refuses it. Where no
    /// label of a dimension matches, the patch has no samples.
    pub fn select(&self, queries: &[(&str, Query)]) -> Result<Patch> {
        self.known(queries.iter().map(|(name, _)| *name))?;
        let (coords, indexers) = select_indexers(&self.0.coords, queries)?;
        self.narrowed(coords, indexers, || ids::select_operation(queries))
    }

    /// The patch these samples select (`Patch.select(samples=True)`),
    /// viewed as `select` views it.
    pub fn iselect(&self, queries: &[(&str, Samples)]) -> Result<Patch> {
        self.known(queries.iter().map(|(name, _)| *name))?;
        let (coords, indexers) = iselect_indexers(&self.0.coords, queries)?;
        self.narrowed(coords, indexers, || ids::iselect_operation(queries))
    }

    /// The patch with its dimensions in this order (`Patch.transpose`),
    /// `"..."` standing for those not named and none given reversing them;
    /// the data's axes are permuted, not copied.
    pub fn transpose(&self, dims: &[&str]) -> Result<Patch> {
        let mut unknown: Vec<&str> = (dims.iter().copied())
            .filter(|d| *d != "..." && !self.dims().iter().any(|x| x == d))
            .collect();
        if !unknown.is_empty() {
            unknown.sort();
            unknown.dedup();
            let mut held = self.dims().to_vec();
            held.sort();
            let message = format!(
                "Dimension(s) {} not found in Patch dimensions: {}",
                py_list(&unknown),
                py_list(&held)
            );
            return Err(Error::select(Kind::Parameter, message));
        }
        let given: Vec<Option<String>> = (dims.iter())
            .map(|d| (*d != "...").then(|| d.to_string()))
            .collect();
        let before = Arc::new(self.0.coords.clone());
        let after = reshape::transpose(&before, &given)?;
        if Arc::ptr_eq(&before, &after) {
            return Ok(self.clone());
        }
        let order: Vec<usize> = (after.dims.iter())
            .map(|d| {
                self.dims()
                    .iter()
                    .position(|x| x == d)
                    .expect("a dimension")
            })
            .collect();
        let data = self.0.data.transposed(&order)?;
        let operation = ids::transpose_operation(dims);
        let attrs = ids::restamped(self.attrs(), |base| ids::derived(base, &operation));
        Ok(self.made(Arc::unwrap_or_clone(after), attrs, data))
    }

    /// This patch with these attributes set (`Patch.update_attrs`): raw, as
    /// nothing here validates them but the data's units, spelled as dascore
    /// spells them, and where one changed, the data id dascore derives for
    /// the change, unless the change states its own.
    pub fn update_attrs<K: AsRef<str>, V: Into<Value>>(
        &self,
        changes: impl IntoIterator<Item = (K, V)>,
    ) -> Result<Patch> {
        let before = self.attrs();
        let mut attrs = before.clone();
        // as given, as dascore's id holds the units it read before spelling;
        // a name given twice its last value, as a keyword is given once
        let mut params: Vec<(String, Value)> = vec![];
        for (name, value) in changes {
            let (name, value) = (name.as_ref(), value.into());
            let held = match name {
                "data_units" => spelled_units(value.clone()),
                _ => value.clone(),
            };
            attrs.insert(name, held);
            if UNSTAMPED.contains(&name) {
                continue;
            }
            match params.iter_mut().find(|(n, _)| n == name) {
                Some(param) => param.1 = value,
                None => params.push((name.to_string(), value)),
            }
        }
        let changed = (params.iter()).any(|(name, given)| {
            let (was, now) = (before.get(name), attrs.get(name));
            !equal(was, now) || (name == "data_units" && !one_quantity(was, given))
        });
        let given = attrs.get("data_id") != before.get("data_id");
        if changed && !given {
            let operation = ids::update_operation(&params);
            attrs = ids::restamped(&attrs, |base| ids::derived(base, &operation));
        }
        Ok(self.made(self.0.coords.clone(), attrs, self.0.data.clone()))
    }

    /// This patch, just read, as the folders above its file restate it by
    /// `path_attrs`, their pairs as an index holds them: the pairs over its
    /// attrs, and its array named for them, whether or not they change an
    /// attr (`_state_path_attrs`).
    #[cfg(feature = "index")]
    pub(crate) fn hived(&self, path_attrs: &str) -> Result<Patch> {
        let named = |id: &str| hive::data_id(id, Some(path_attrs));
        let mut changes: Vec<(String, Value)> = (hive::stated(path_attrs).into_iter())
            .map(|(name, value)| (name, value.into()))
            .collect();
        if let Some(Value::Str(id)) = self.attrs().get("data_id") {
            changes.push(("data_id".into(), named(id).into()));
        }
        let stated = self.update_attrs(changes)?;
        let data = self.0.data.clone().renamed(named);
        Ok(stated.made(stated.0.coords.clone(), stated.attrs().clone(), data))
    }

    /// Refuse names no coordinate has (`_check_coord_names`).
    fn known<'a>(&self, names: impl Iterator<Item = &'a str>) -> Result<()> {
        let mut unknown: Vec<&str> = names.filter(|n| self.0.coords.entry(n).is_none()).collect();
        if unknown.is_empty() {
            return Ok(());
        }
        unknown.sort();
        unknown.dedup();
        let mut held = self.0.coords.names();
        held.sort();
        let message = format!(
            "Coordinate(s) {} not found in patch coordinates: {}",
            py_list(&unknown),
            py_list(&held)
        );
        Err(Error::select(Kind::Parameter, message))
    }

    /// The patch of a selection's coordinates and the samples its indexers
    /// keep, stamped as dascore stamps one (`narrowed_data_id`): this patch
    /// where the coordinates equal its own (`coords == meta.coords`); where
    /// each axis keeps a span and no coordinate outside the dimensions
    /// moved, the id of the window, counted from the stored array while
    /// the patch still is a window of it, else from this patch; and an id
    /// derived from the operation otherwise.
    fn narrowed(
        &self,
        coords: CoordManager,
        indexers: Vec<Indexer>,
        operation: impl FnOnce() -> String,
    ) -> Result<Patch> {
        if reshape::equals(&self.0.coords, &coords)? {
            return Ok(self.clone());
        }
        let shape = self.shape();
        let loose = loose_moved(&self.0.coords, &coords)?;
        let data = self.0.data.taken(&indexers)?;
        let windows: Option<Vec<(usize, usize)>> = (indexers.iter())
            .map(|ix| match ix {
                Indexer::Span(span) => Some((span.start, span.end)),
                Indexer::Positions(_) => None,
            })
            .collect::<Option<_>>()
            .filter(|_| !loose);
        // a patch that still is the window of a stored array its id names
        // is counted from that array, so slicing twice and once agree
        let before = windows.as_ref().and(self.0.data.stored_id());
        let stored = match before {
            Some(id) if self.attrs().get("data_id") == Some(&Value::from(id.as_str())) => {
                data.stored_id()
            }
            _ => None,
        };
        let attrs = ids::restamped(self.attrs(), |base| match (stored, windows) {
            (Some(after), _) => after,
            (None, Some(windows)) => ids::window(base, &windows, shape),
            (None, None) => ids::derived(base, &operation()),
        });
        Ok(self.made(coords, attrs, data))
    }
}

/// Refuse data whose shape is not the coordinates'.
pub(crate) fn shaped(data: &Data, coords: &CoordManager) -> Result<()> {
    let expected = coords.shape()?;
    if data.shape() != expected {
        let found = data.shape().to_vec();
        return Err(Error::Shape { expected, found });
    }
    Ok(())
}

/// What an attrs change never counts as a change of: which data a patch is,
/// and how it was reached (`_UNSTAMPED`).
const UNSTAMPED: [&str; 3] = ["origin_id", "data_id", "history"];

/// Whether an attribute is the value it was, as dascore's `values_equal`
/// compares them: an attribute not held is no value.
fn equal(a: Option<&Value>, b: Option<&Value>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => values_equal(a, b),
        (a, b) => a.is_none() && b.is_none(),
    }
}

/// `values_equal`: lists item by item, numbers as Python compares them
/// (`1 == 1.0`, `True == 1`), and any null (None, NaN, NaT) equal to any
/// other.
pub(crate) fn values_equal(a: &Value, b: &Value) -> bool {
    use Value::{Bool, Duration, Float, Int, List, Str, Time};
    match (a, b) {
        _ if null(a) || null(b) => null(a) && null(b),
        (List(a), List(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| values_equal(a, b))
        }
        (Str(a), Str(b)) => a == b,
        (Time(a), Time(b)) | (Duration(a), Duration(b)) => a == b,
        (Float(x), Float(y)) => x == y,
        (Int(_) | Bool(_), Int(_) | Bool(_)) => integer(a) == integer(b),
        (Float(x), Int(_) | Bool(_)) | (Int(_) | Bool(_), Float(x)) => {
            let i = integer(if matches!(a, Float(_)) { b } else { a });
            // exactly, as Python compares an int with a float
            x.fract() == 0.0 && *x >= -(2f64.powi(63)) && *x < 2f64.powi(63) && *x as i64 == i
        }
        _ => false,
    }
}

/// An int's or a bool's value, as Python counts `True` as 1.
fn integer(value: &Value) -> i64 {
    match value {
        Value::Int(i) => *i,
        Value::Bool(b) => i64::from(*b),
        _ => unreachable!("an int or a bool"),
    }
}

/// Whether a value is a null as pandas reads one: None, NaN, or NaT, the
/// least time numpy holds.
pub(crate) fn null(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Float(x) => x.is_nan(),
        Value::Time(ns) | Value::Duration(ns) => *ns == i64::MIN,
        _ => false,
    }
}

/// Whether a coordinate riding no dimension changed, which no window of
/// the data says (`_only_the_window_moved`).
fn loose_moved(before: &CoordManager, after: &CoordManager) -> Result<bool> {
    let data_id = |c: &Coord| match c {
        Coord::Numeric(n) => n.data_id(),
        Coord::Text(t) => Ok(t.data_id()),
    };
    for entry in after.entries.iter().filter(|e| e.dims.is_empty()) {
        let held = before.coord(&entry.name)?;
        if !held.same(&entry.coord) && data_id(held)? != data_id(&entry.coord)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Units text as dascore's attrs hold it (`spelled`), empty text none.
fn spelled_units(value: Value) -> Value {
    match &value {
        Value::Str(text) => spelled(text).map_or(Value::Null, Value::Str),
        _ => value,
    }
}

/// Units text as dascore holds it (`get_quantity_str`), through the units
/// core: empty text none, and as given the text the core leaves to pint.
pub(crate) fn spelled(text: &str) -> Option<Arc<str>> {
    match units::spelled(text) {
        Some(spelled) => spelled.map(Arc::from),
        None => Some(text.into()),
    }
}

/// Whether units held and units given read as one quantity, as dascore
/// compares them, where they are spelled alike: `nmile`, a nanomile, is
/// spelled `nmi`, a nautical mile. Units the core leaves to pint compare
/// as text, and so are one.
fn one_quantity(held: Option<&Value>, given: &Value) -> bool {
    let (Some(Value::Str(held)), Value::Str(given)) = (held, given) else {
        return true;
    };
    match units::factors(Some(held), Some(given)) {
        Some(Some([mult, add, scale])) => (mult.add(add))
            .and_then(|one| one.mul(scale))
            .is_some_and(|one| one.same(Num::Int(1))),
        Some(None) | None => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coords::{Labels, exact_time, labels, manager, range};
    use crate::select::{End, Range};
    use dasrust_core::lazy::recipe::Recipe;
    use dasrust_core::lazy::source::{Constant, Source};
    use dasrust_core::values::Num;
    use num_rational::Ratio;

    /// Coordinates of 3 channels and 4 samples 1 s apart from the epoch,
    /// with a station riding the channels.
    fn coords() -> CoordManager {
        manager(
            &["channel", "time"],
            vec![
                ("channel", None, range(0i64, 1, 3, None).unwrap()),
                (
                    "time",
                    None,
                    exact_time(0, Ratio::from(1_000_000_000), 4).unwrap(),
                ),
                (
                    "station",
                    Some("channel"),
                    labels(&["A", "B", "A"]).unwrap(),
                ),
            ],
        )
        .unwrap()
    }

    /// The patch of samples 0 to 11 over `coords`, with these attrs.
    fn counted(attrs: Attrs) -> Patch {
        let values: Vec<f32> = (0..12).map(|v| v as f32).collect();
        let data = Data::from_vec(values, vec![3, 4]).unwrap();
        Patch::new(data, coords(), attrs).unwrap()
    }

    fn identified() -> Patch {
        counted(
            [("data_id", "base"), ("origin_id", "here")]
                .into_iter()
                .collect(),
        )
    }

    fn seconds(start: i64, stop: i64) -> Query {
        Range::times(start * 1_000_000_000, stop * 1_000_000_000).into()
    }

    fn values(patch: &Patch) -> Vec<f32> {
        patch.view::<f32>().unwrap().iter().copied().collect()
    }

    fn data_id(patch: &Patch) -> Option<&Value> {
        patch.attrs().get("data_id")
    }

    fn refused(out: Result<Patch>) -> Kind {
        match out {
            Err(Error::Select { kind, .. }) => kind,
            Err(Error::Core(e)) => e.kind(),
            other => panic!("a refusal, not {other:?}"),
        }
    }

    #[test]
    fn a_patch_is_shared_across_threads() {
        fn shared<T: Send + Sync>() {}
        shared::<Patch>();
    }

    #[test]
    fn data_of_another_shape_is_refused() {
        let data = Data::from_vec(vec![0f32; 12], vec![4, 3]).unwrap();
        let out = Patch::new(data, coords(), Attrs::new());
        let Err(Error::Shape { expected, found }) = out else {
            panic!("a shape refused");
        };
        assert_eq!((expected, found), (vec![3, 4], vec![4, 3]));
    }

    #[test]
    fn a_selection_views_the_patchs_memory() {
        let patch = counted(Attrs::new());
        let channel = Range::new(End::Int(1), End::Open).into();
        let out = patch
            .select(&[("time", seconds(1, 2)), ("channel", channel)])
            .unwrap();
        assert_eq!(out.shape(), [2, 2]);
        assert_eq!(values(&out), [5.0, 6.0, 9.0, 10.0]);
        let whole = patch.view::<f32>().unwrap();
        assert_eq!(
            out.view::<f32>().unwrap().as_ptr(),
            &whole[[1, 1]] as *const f32
        );
        assert_eq!(out.coords().shape().unwrap(), [2, 2]);
    }

    #[test]
    fn a_lazy_patch_selects_without_reading() {
        let constant = Source::Constant(Constant {
            value: Num::PyFloat(1.5),
            dtype: CoordDType::native(f64::dtype()),
        });
        let recipe = Recipe::of_source(constant, vec![3, 4], vec![0, 0], vec![3, 4]);
        let patch = Patch::new(Data::lazy(recipe).unwrap(), coords(), Attrs::new()).unwrap();
        let out = patch.select(&[("time", seconds(2, 9))]).unwrap();
        assert!(!out.is_loaded() && !patch.is_loaded());
        let loaded = out.load().unwrap();
        assert!(loaded.is_loaded() && out.is_loaded());
        assert_eq!(out.view::<f64>().unwrap().sum(), 9.0);
        let taken = patch
            .select(&[("station", Query::Equal("A".into()))])
            .unwrap();
        assert!(!patch.is_loaded());
        assert_eq!(taken.view::<f64>().unwrap().sum(), 12.0);
    }

    #[test]
    fn positions_apart_are_gathered() {
        let patch = counted(Attrs::new());
        let out = patch
            .select(&[("station", Query::Equal("A".into()))])
            .unwrap();
        assert_eq!(out.shape(), [2, 4]);
        assert_eq!(values(&out), [0.0, 1.0, 2.0, 3.0, 8.0, 9.0, 10.0, 11.0]);
        let both = out.select(&[("time", seconds(1, 2))]).unwrap();
        assert_eq!(values(&both), [1.0, 2.0, 9.0, 10.0]);
    }

    #[test]
    fn positions_in_one_run_are_viewed_in_place() {
        let patch = counted(Attrs::new());
        let out = patch
            .select(&[("station", Query::Equal("B".into()))])
            .unwrap();
        let whole = patch.view::<f32>().unwrap();
        assert_eq!(
            out.view::<f32>().unwrap().as_ptr(),
            &whole[[1, 0]] as *const f32
        );
        assert_eq!(values(&out), [4.0, 5.0, 6.0, 7.0]);
    }

    #[test]
    fn samples_select_by_position() {
        let patch = counted(Attrs::new());
        let out = patch
            .iselect(&[
                ("time", Samples::Range(Some(-2), None)),
                ("channel", Samples::At(0)),
            ])
            .unwrap();
        assert_eq!(values(&out), [2.0, 3.0]);
    }

    #[test]
    fn a_name_no_coordinate_has_is_refused() {
        let patch = counted(Attrs::new());
        let out = patch.select(&[("depth", seconds(0, 1))]);
        let Err(Error::Select { kind, message }) = out else {
            panic!("a refusal");
        };
        assert_eq!(kind, Kind::Parameter);
        assert_eq!(
            message,
            "Coordinate(s) ['depth'] not found in patch coordinates: ['channel', 'station', 'time']"
        );
        assert_eq!(
            refused(patch.iselect(&[("x", Samples::At(0))])),
            Kind::Parameter
        );
    }

    #[test]
    fn a_selection_keeping_everything_is_the_patch() {
        let patch = identified();
        let out = patch.select(&[("time", seconds(-5, 50))]).unwrap();
        assert!(Arc::ptr_eq(&out.0, &patch.0));
        let all = patch.select(&[("station", Query::In(vec!["A".into(), "B".into()]))]);
        assert!(Arc::ptr_eq(&all.unwrap().0, &patch.0));
    }

    #[test]
    fn a_window_is_named_from_its_array() {
        let patch = identified();
        let out = patch.select(&[("time", seconds(1, 2))]).unwrap();
        let expected = ids::window("base", &[(0, 3), (1, 3)], &[3, 4]);
        assert_eq!(data_id(&out), Some(&Value::from(expected)));
        assert_eq!(out.attrs().get("origin_id"), Some(&Value::from("here")));
        // a window of memory is counted from the patch it was taken of
        let again = out.iselect(&[("channel", Samples::At(0))]).unwrap();
        let Some(Value::Str(window)) = data_id(&out) else {
            panic!("a data id");
        };
        let expected = ids::window(window, &[(0, 1), (0, 2)], &[3, 2]);
        assert_eq!(data_id(&again), Some(&Value::from(expected)));
    }

    #[test]
    fn positions_derive_an_id_from_the_query() {
        let patch = identified();
        let queries = [("station", Query::Equal("A".into()))];
        let out = patch.select(&queries).unwrap();
        let expected = ids::derived("base", &ids::select_operation(&queries));
        assert_eq!(data_id(&out), Some(&Value::from(expected)));
    }

    #[test]
    fn a_transpose_permutes_the_axes_in_place() {
        let patch = identified();
        let out = patch.transpose(&[]).unwrap();
        assert_eq!(out.dims(), ["time", "channel"]);
        assert_eq!(out.shape(), [4, 3]);
        let view = out.view::<f32>().unwrap();
        assert_eq!(view[[1, 2]], 9.0);
        assert_eq!(view.as_ptr(), patch.view::<f32>().unwrap().as_ptr());
        assert_eq!(out.coords().coord("station").unwrap().shape(), [3]);
        let expected = ids::derived("base", &ids::transpose_operation(&[]));
        assert_eq!(data_id(&out), Some(&Value::from(expected)));
        let last = patch.transpose(&["...", "channel"]).unwrap();
        assert_eq!(last.dims(), ["time", "channel"]);
        let unmoved = patch.transpose(&["channel", "..."]).unwrap();
        assert!(Arc::ptr_eq(&unmoved.0, &patch.0));
    }

    #[test]
    fn a_lazy_transpose_stays_lazy() {
        let constant = Source::Constant(Constant {
            value: Num::PyFloat(1.5),
            dtype: CoordDType::native(f64::dtype()),
        });
        let recipe = Recipe::of_source(constant, vec![3, 4], vec![0, 0], vec![3, 4]);
        let patch = Patch::new(Data::lazy(recipe).unwrap(), coords(), Attrs::new()).unwrap();
        let out = patch.transpose(&["time", "channel"]).unwrap();
        assert!(!out.is_loaded());
        assert_eq!(out.view::<f64>().unwrap().shape(), [4, 3]);
    }

    #[test]
    fn a_transpose_of_unknown_or_missing_dimensions_is_refused() {
        let patch = counted(Attrs::new());
        assert_eq!(
            refused(patch.transpose(&["depth", "time"])),
            Kind::Parameter
        );
        assert_eq!(refused(patch.transpose(&["time"])), Kind::Parameter);
        assert_eq!(refused(patch.transpose(&["time", "time"])), Kind::Parameter);
    }

    #[test]
    fn a_literal_and_a_pattern_derive_their_own_ids() {
        // labels a literal and a pattern each gather, the pattern one more
        let coords = manager(
            &["channel", "time"],
            vec![
                ("channel", None, range(0i64, 1, 4, None).unwrap()),
                ("time", None, exact_time(0, Ratio::from(1), 1).unwrap()),
                (
                    "station",
                    Some("channel"),
                    labels(&["A*", "B", "A*", "AB"]).unwrap(),
                ),
            ],
        );
        let data = Data::from_vec(vec![0f32, 1.0, 2.0, 3.0], vec![4, 1]).unwrap();
        let attrs = [("data_id", "base")].into_iter().collect();
        let patch = Patch::new(data, coords.unwrap(), attrs).unwrap();
        let id = |query: Query| {
            let out = patch.select(&[("station", query)]).unwrap();
            (values(&out), data_id(&out).cloned())
        };
        let (literal, pattern) = (
            id(Query::Equal("A*".into())),
            id(Query::In(vec!["A*".into()])),
        );
        let array = id(Query::Labels(Labels::Text(vec!["A*".into()])));
        assert_eq!(array.0, literal.0);
        assert_ne!(array.1, pattern.1);
        assert_eq!(
            (literal.0, pattern.0),
            (vec![0.0, 2.0], vec![0.0, 2.0, 3.0])
        );
        assert_ne!(literal.1, pattern.1);
    }

    #[test]
    fn the_datas_units_are_held_as_dascore_spells_them() {
        let units = |given: &str| {
            let out = identified().update_attrs([("data_units", given)]).unwrap();
            out.attrs().get("data_units").cloned()
        };
        assert_eq!(units("m/s"), Some(Value::from("m / s")));
        assert_eq!(units(""), Some(Value::Null));
        assert_eq!(units("2 m"), Some(Value::from("2 m")));
        let read = |given: &str| {
            let out = identified().update_attrs([("data_units", given)]).unwrap();
            data_id(&out).cloned()
        };
        assert_eq!(read("m/s"), read("meter / second"));
        assert_ne!(read("m/m"), read("dimensionless"));
        // a change of quantity, spelled alike, is a change
        let then = |held: &str, given: &str| {
            let base = identified().update_attrs([("data_units", held)]).unwrap();
            let out = base.update_attrs([("data_units", given)]).unwrap();
            data_id(&out) != data_id(&base)
        };
        assert!(then("nmi", "nmile"));
        assert!(!then("m/s", "m / s"));
        assert!(!then("degC", "degC"));
        // a name given twice is its last value, as a keyword can be given once
        let base = identified().update_attrs([("data_units", "m")]).unwrap();
        let twice = base.update_attrs([("data_units", "km"), ("data_units", "m")]);
        assert_eq!(data_id(&twice.unwrap()), data_id(&base));
    }

    #[test]
    fn new_attrs_derive_an_id_unless_they_state_one() {
        let patch = identified();
        let out = patch.update_attrs([("tag", "x")]).unwrap();
        assert_eq!(out.attrs().get("tag"), Some(&Value::from("x")));
        assert!(!out.attrs().is_complete());
        let params = [("tag".to_string(), Value::from("x"))];
        let expected = ids::derived("base", &ids::update_operation(&params));
        assert_eq!(data_id(&out), Some(&Value::from(expected)));
        let same = out.update_attrs([("tag", "x")]).unwrap();
        assert_eq!(data_id(&same), data_id(&out));
        let stated = patch
            .update_attrs([("tag", "y"), ("data_id", "mine")])
            .unwrap();
        assert_eq!(data_id(&stated), Some(&Value::from("mine")));
        assert_eq!(values(&out), values(&patch));
    }

    #[test]
    #[cfg(feature = "readers")]
    fn other_data_are_no_window_of_a_read() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/data/mseed_small.mseed"
        );
        let read = &crate::read(path).unwrap()[0];
        assert!(read.data().stored_id().is_some());
        let other = read.with_data(read.data().clone()).unwrap();
        assert_eq!(other.data().stored_id(), None);
    }

    #[test]
    fn a_patch_of_no_data_id_makes_none() {
        // docs/deviations.md: dascore gives such a patch a random one
        let patch = counted(Attrs::default());
        let selected = patch.select(&[("time", seconds(1, 2))]).unwrap();
        let turned = patch.transpose(&[]).unwrap();
        let tagged = patch.update_attrs([("tag", Value::from("x"))]).unwrap();
        for out in [&patch, &selected, &turned, &tagged] {
            assert_eq!(data_id(out), None);
        }
    }

    #[test]
    fn a_name_selected_twice_is_its_last_query() {
        let patch = identified();
        let twice = [("time", seconds(0, 2)), ("time", seconds(1, 3))];
        let (out, last) = (
            patch.select(&twice).unwrap(),
            patch.select(&twice[1..]).unwrap(),
        );
        assert_eq!(
            (values(&out), data_id(&out)),
            (values(&last), data_id(&last))
        );
        let twice = [
            ("station", Query::Equal("A".into())),
            ("station", Query::Equal("B".into())),
        ];
        let (out, last) = (
            patch.select(&twice).unwrap(),
            patch.select(&twice[1..]).unwrap(),
        );
        assert_eq!(
            (values(&out), data_id(&out)),
            (values(&last), data_id(&last))
        );
    }

    #[test]
    fn attrs_restated_as_dascore_compares_them_keep_their_id() {
        let patch = identified()
            .update_attrs([
                ("count", Value::Int(1)),
                ("flag", Value::Bool(true)),
                (
                    "gains",
                    Value::List(vec![Value::Float(f64::NAN), Value::Int(2)]),
                ),
                ("missing", Value::Null),
            ])
            .unwrap();
        let restated = [
            ("count", Value::Float(1.0)),
            ("flag", Value::Int(1)),
            (
                "gains",
                Value::List(vec![Value::Float(f64::NAN), Value::Float(2.0)]),
            ),
            ("missing", Value::Float(f64::NAN)),
        ];
        for (name, value) in restated {
            let out = patch.update_attrs([(name, value)]).unwrap();
            assert_eq!(data_id(&out), data_id(&patch), "{name}");
        }
        let changed = [
            ("count", Value::Float(1.5)),
            ("count", Value::Str("1".into())),
            ("gains", Value::List(vec![Value::Float(f64::NAN)])),
            ("missing", Value::Int(0)),
            ("other", Value::Null),
        ];
        for (name, value) in changed {
            let out = patch.update_attrs([(name, value.clone())]).unwrap();
            assert_ne!(data_id(&out), data_id(&patch), "{name} = {value:?}");
        }
        assert!(!values_equal(
            &Value::Int(1 << 53 | 1),
            &Value::Float((1u64 << 53) as f64)
        ));
    }

    #[test]
    fn new_data_keeps_the_coordinates_and_attrs() {
        let mut attrs = Attrs::new();
        attrs.insert("tag", "a");
        let data = Data::from_vec(vec![0i32; 12], vec![3, 4]).unwrap();
        let patch = Patch::new(data, coords(), attrs).unwrap();
        let other = patch
            .with_data(Data::from_vec(vec![1i32; 12], vec![3, 4]).unwrap())
            .unwrap();
        assert_eq!(other.attrs(), patch.attrs());
        assert_eq!(other.dims(), ["channel", "time"]);
        assert_eq!(other.view::<i32>().unwrap().sum(), 12);
        let wrong = Data::from_vec(vec![1i32; 3], vec![3]).unwrap();
        assert!(patch.with_data(wrong).is_err());
    }
}
