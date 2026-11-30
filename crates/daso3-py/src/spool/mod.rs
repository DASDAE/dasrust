//! `daso3.Spool`: a spool by dascore's interface made here, its verbs the
//! engine's. A verb dascore's class has that daso3 does not define is
//! missing, so one dascore adds later arrives closed rather than running
//! dascore's catalog code.

mod answers;
pub(crate) mod backend;
pub mod chunk;
mod chunk_plan;
mod cut;
mod directory;
mod fiber;
mod fill;
mod frame;
pub(crate) mod host;
mod indexed;
mod indexer;
mod inventory;
mod iterate;
mod load;
pub mod made;
mod memory;
mod pickle;
mod report;
mod residuals;
mod resolution;
mod riders;
mod select;
mod snap;
mod split;
mod union;
mod windows;
pub(crate) mod xarray;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use daso3_core::catalog::order::Order;
use daso3_core::catalog::pred::{AttrTest, Matches, Pred};
use daso3_core::catalog::residual::Residuals;
use daso3_core::catalog::view::{Spec, View};
use daso3_core::index::base::Directory;
use daso3_core::values::text::{py_list, py_repr};
use pyo3::PyTraverseError;
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySlice, PyTuple};

use crate::errors::{Raised, dascore};
use crate::py::{kwarg, none};
use daso3_core::pool::locked;

pub use indexer::DirectoryIndexer;
pub use memory::Live;
pub use pickle::spool_restore;
pub use residuals::selector_flags;
pub use split::Split;

/// What a spool's rows load from.
pub enum Source {
    Directory(Arc<Directory>),
    Live(Held<Live>),
    Union(Held<union::Union>),
    Plan(Held<chunk::Planned>),
}

impl Source {
    /// The same source, by references of its own.
    pub fn clone_ref(&self, py: Python<'_>) -> Source {
        match self {
            Source::Directory(dir) => Source::Directory(dir.clone()),
            Source::Live(live) => Source::Live(live.clone_ref(py)),
            Source::Union(u) => Source::Union(u.clone_ref(py)),
            Source::Plan(p) => Source::Plan(p.clone_ref(py)),
        }
    }

    /// Visit the Python object the source is held by, the state's own
    /// reference to it.
    fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        match self {
            Source::Directory(_) => Ok(()),
            Source::Live(live) => visit.call(&live.0),
            Source::Union(u) => visit.call(&u.0),
            Source::Plan(p) => visit.call(&p.0),
        }
    }
}

/// What the states of a base share, held by a Python object each state
/// references on its own, so the collector counts every state's reference.
pub struct Held<T: pyo3::PyClass>(Py<T>);

impl<T: pyo3::PyClass> Held<T> {
    pub fn new(py: Python<'_>, value: T) -> PyResult<Held<T>>
    where
        T: Into<PyClassInitializer<T>>,
    {
        Ok(Held(Py::new(py, value)?))
    }

    fn clone_ref(&self, py: Python<'_>) -> Held<T> {
        Held(self.0.clone_ref(py))
    }
}

impl<T: pyo3::PyClass<Frozen = pyo3::pyclass::boolean_struct::True> + Sync> std::ops::Deref
    for Held<T>
{
    type Target = T;

    fn deref(&self) -> &T {
        self.0.get()
    }
}

/// One spool's state: its view, what loads its rows, and the selections
/// a load applies to each patch, as the caller gave them.
#[pyclass(frozen, module = "daso3._engine")]
pub struct State {
    pub view: Arc<View>,
    pub source: Source,
    /// The selections a load applies to each patch, as the caller gave
    /// them (dascore's residuals).
    pub residuals: Residuals,
    /// The selections as dascore takes them, made once.
    residuals_py: OnceLock<Py<PyTuple>>,
    frame: OnceLock<Py<PyAny>>,
    /// dascore's reader of the directory's files, made once per base.
    resolver: Arc<OnceLock<Py<PyAny>>>,
    /// The directory's indexer, made once per base, so its views share it.
    indexer: Arc<OnceLock<Py<PyAny>>>,
    /// What each run of the base's file rows does not state, per base.
    pub runs: Arc<made::Runs>,
    /// A selector dascore judges only once the rows are asked for, which
    /// failed; every read of the rows raises it.
    pub failed: Option<Py<PyAny>>,
    /// The attr name sets a collision warning was given for, per base.
    warned: Arc<Mutex<Vec<Vec<String>>>>,
    /// Whether a view was made of the base, after which dascore's catalog
    /// of it builds its frame to read its rows (`_cold_live_values`).
    viewed: Arc<AtomicBool>,
    /// Whether the state is a view of its base, not the base itself.
    is_view: bool,
    /// The base's revision the caches were made at.
    revision: AtomicU64,
    /// Whether a patch was read by its position, after which dascore's
    /// catalog projects every row to read one (`_item_read_revision`).
    item_read: AtomicBool,
    /// For a spool `fill_gaps` made, not its views: what a chunk along the
    /// fill's dimension plans over again (`_PendingFill`).
    pub pending: Option<Held<fill::Pending>>,
    /// A plan's own rows of its outputs, by output, read once for the
    /// stamps each output states as it loads.
    outputs: OnceLock<Outputs>,
}

/// A plan's rows of its outputs, and each output's row among them.
type Outputs = (
    daso3_core::relation::Relation,
    std::collections::HashMap<i64, usize>,
);

#[pymethods]
impl State {
    /// The selections as dascore holds them, which `Spool.io` reads: a
    /// tuple of its own, so nothing done to it reaches the state.
    #[getter(residuals)]
    fn residuals_tuple<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        residuals::as_tuple(py, &self.residuals)
    }

    /// What the state holds by a reference of its own, its source among
    /// them; what it shares with the other states of its base otherwise
    /// (the resolver) the collector would count once for each of them, so
    /// it is left out.
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        residuals::visit(&visit, self.residuals.sole_values())?;
        visit.call(self.residuals_py.get())?;
        visit.call(self.frame.get())?;
        self.source.traverse(&visit)?;
        if let Some(pending) = &self.pending {
            visit.call(&pending.0)?;
        }
        visit.call(&self.failed)
    }
}

/// The revision of a directory base; other bases never change.
fn revision_of(source: &Source) -> u64 {
    match source {
        Source::Directory(dir) => dir.revision(),
        Source::Live(_) | Source::Union(_) | Source::Plan(_) => 0,
    }
}

impl State {
    pub fn new(view: View, source: Source, residuals: Residuals) -> State {
        State {
            revision: AtomicU64::new(revision_of(&source)),
            view: Arc::new(view),
            source,
            residuals,
            residuals_py: OnceLock::new(),
            frame: OnceLock::new(),
            resolver: Arc::new(OnceLock::new()),
            indexer: Arc::new(OnceLock::new()),
            runs: Arc::default(),
            failed: None,
            warned: Arc::new(Mutex::new(vec![])),
            viewed: Arc::new(AtomicBool::new(false)),
            is_view: false,
            item_read: AtomicBool::new(false),
            pending: None,
            outputs: OnceLock::new(),
        }
    }

    /// Whether a selection is by samples or relative, which resolves
    /// against each whole patch.
    pub fn local(&self) -> bool {
        self.residuals.local()
    }

    /// The selections as dascore takes them: `(coords, samples, relative)`
    /// per selection, made once and only given to dascore's reads.
    pub fn residuals_py<'a, 'py>(&'a self, py: Python<'py>) -> PyResult<&'a Bound<'py, PyTuple>> {
        if self.residuals_py.get().is_none() {
            let made = residuals::as_tuple(py, &self.residuals)?.unbind();
            let _ = self.residuals_py.set(made);
        }
        Ok(self.residuals_py.get().expect("the tuple made").bind(py))
    }

    /// The failure a selector left for the rows, raised now.
    pub fn check(&self, py: Python<'_>) -> PyResult<()> {
        match &self.failed {
            Some(e) => Err(PyErr::from_value(e.bind(py).clone())),
            None => Ok(()),
        }
    }

    /// dascore's `FileResolver` of a directory, under the decode its index
    /// was scanned with: the snap the spool was opened with, where it holds
    /// one, else the one its index records.
    pub fn resolver<'py>(&self, py: Python<'py>, dir: &Directory) -> PyResult<Bound<'py, PyAny>> {
        if let Some(r) = self.resolver.get() {
            return Ok(r.bind(py).clone());
        }
        self.hold_resolver(py, dir, &host::snap_of(py, dir)?)
    }

    /// The state's `FileResolver` of a directory, made under `snap` where
    /// it holds none yet.
    pub fn hold_resolver<'py>(
        &self,
        py: Python<'py>,
        dir: &Directory,
        snap: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let kwargs = PyDict::new(py);
        kwargs.set_item("root", &dir.root)?;
        kwargs.set_item("max_shift", dir.decode.1)?;
        kwargs.set_item("snap", snap)?;
        let made =
            python!(py, "dascore.io.index.catalog", "FileResolver")?.call((), Some(&kwargs))?;
        Ok(self.resolver.get_or_init(|| made.unbind()).bind(py).clone())
    }

    /// A state over the same base and source, composing another spec.
    pub fn derive(&self, py: Python<'_>, spec: Spec, residuals: Option<Residuals>) -> State {
        self.viewed.store(true, Ordering::Relaxed);
        State {
            revision: AtomicU64::new(revision_of(&self.source)),
            view: Arc::new(self.view.with(spec)),
            source: self.source.clone_ref(py),
            // the same selections keep the tuple made of them
            residuals_py: match (&residuals, self.residuals_py.get()) {
                (None, Some(t)) => OnceLock::from(t.clone_ref(py)),
                _ => OnceLock::new(),
            },
            residuals: residuals.unwrap_or_else(|| self.residuals.clone()),
            frame: OnceLock::new(),
            resolver: self.resolver.clone(),
            indexer: self.indexer.clone(),
            runs: self.runs.clone(),
            failed: self.failed.as_ref().map(|e| e.clone_ref(py)),
            warned: self.warned.clone(),
            viewed: self.viewed.clone(),
            is_view: true,
            item_read: AtomicBool::new(false),
            pending: None,
            outputs: OnceLock::new(),
        }
    }

    /// A state narrowing this one by a selection: as `derive` gives, its
    /// view starting from this one's rows where they are realized.
    pub fn narrowed(&self, py: Python<'_>, spec: Spec, residuals: Residuals) -> State {
        State {
            view: Arc::new(self.view.narrowed(spec)),
            ..self.derive(py, Spec::default(), Some(residuals))
        }
    }

    /// The state made again over the same spec, its base written since:
    /// its patterns search the texts the base holds now.
    fn refreshed(&self, py: Python<'_>) -> PyResult<State> {
        let mut spec = self.view.spec.clone();
        for pred in &mut spec.preds {
            if let Pred::Attr(p) = pred
                && let AttrTest::Pattern(m) = &p.test
            {
                let regex = m.finder.downcast_ref::<Py<PyAny>>().expect("a regex");
                let texts = select::matched(py, self, &p.name, regex.bind(py))?;
                let finder = m.finder.clone();
                p.test = AttrTest::Pattern(Arc::new(Matches { texts, finder }));
            }
        }
        let mut out = self.derive(py, spec, None);
        out.is_view = self.is_view;
        Ok(out)
    }

    /// Whether the state is a view of its base (`PatchCatalog.is_view`).
    pub fn is_view(&self) -> bool {
        self.is_view
    }

    fn engine<T>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&View) -> daso3_core::error::Result<T> + Send,
    ) -> PyResult<T>
    where
        T: Send,
    {
        self.ensure(py)?;
        self.read_runs(py)?;
        let view = self.view.clone();
        py.detach(move || f(&view)).raised(py)
    }

    /// Give the view, once, the runs a value range clips its rows past
    /// `max_index_runs` to, read from their sources (`_clipped_to_runs`).
    fn read_runs(&self, py: Python<'_>) -> PyResult<()> {
        if self.view.runs_known() {
            return Ok(());
        }
        let view = self.view.clone();
        let found = py.detach(move || {
            let wanted = view.unstored_runs()?;
            let rel = (!wanted.is_empty()).then(|| view.matched()).transpose()?;
            daso3_core::error::Result::Ok((wanted, rel))
        });
        let (wanted, rel) = found.raised(py)?;
        let mut runs = daso3_core::catalog::replay::SourceRuns::new();
        if let Some(rel) = rel {
            for (name, rows) in wanted {
                let load = |i| load::source(py, self, &rel, i, None);
                runs.insert(name.clone(), report::runs_of(py, rows, &name, load)?);
            }
        }
        self.view.give_runs(runs);
        Ok(())
    }

    /// A directory's index brought up to date where its first update
    /// never ran.
    fn ensure(&self, py: Python<'_>) -> PyResult<()> {
        let dir = match &self.source {
            Source::Directory(dir) => dir,
            Source::Live(live) => return live.build(py),
            _ => return Ok(()),
        };
        if directory::ensure(py, dir)? {
            // the caches are made after the first update, at its revision
            self.revision.store(dir.revision(), Ordering::Relaxed);
        }
        Ok(())
    }

    /// Whether the base was written since the caches were made.
    fn outdated(&self) -> bool {
        revision_of(&self.source) != self.revision.load(Ordering::Relaxed)
    }

    /// The distinct texts an attr holds, for a pattern to search.
    fn distinct_texts(&self, py: Python<'_>, name: &str) -> PyResult<Vec<String>> {
        self.ensure(py)?;
        match &self.source {
            Source::Directory(dir) => {
                let dir = dir.clone();
                let name = name.to_string();
                py.detach(move || dir.distinct_texts(&name)).raised(py)
            }
            Source::Live(_) | Source::Union(_) | Source::Plan(_) => {
                let rel = self.engine(py, |v| v.base.candidates(&[], None))?;
                let paths = (name == "source_path").then_some(&rel.rows.source_path);
                let attrs = rel.attrs_named(name).filter_map(|a| match &a.values {
                    daso3_core::relation::AttrValues::Str(v) => Some(v),
                    _ => None,
                });
                // each text once, where it is first seen
                let mut seen = std::collections::HashSet::new();
                let texts = paths
                    .into_iter()
                    .chain(attrs)
                    .flat_map(|a| a.iter().flatten());
                Ok(texts
                    .filter(|x| seen.insert(*x))
                    .map(String::from)
                    .collect())
            }
        }
    }

    /// The live patches whose arrays are not in memory yet, by path.
    pub fn lazy_live(&self, py: Python<'_>) -> PyResult<std::collections::HashSet<String>> {
        let mut out = std::collections::HashSet::new();
        let live = match &self.source {
            Source::Live(live) => live,
            // a union holds its operands' live patches
            Source::Union(u) => {
                for (part, _) in &u.parts {
                    out.extend(part.get().lazy_live(py)?);
                }
                return Ok(out);
            }
            _ => return Ok(out),
        };
        let is_lazy = python!(py, "dascore.core.patch", "_is_lazy")?;
        for (path, patch) in &live.patches {
            if is_lazy
                .call1((patch.bind(py).getattr("_data")?,))?
                .is_truthy()?
            {
                out.insert(path.to_string());
            }
        }
        Ok(out)
    }

    /// The presented frame, built once.
    pub(super) fn frame<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        if let Some(f) = self.frame.get() {
            return Ok(f.bind(py).clone());
        }
        let rel = self.engine(py, |v| v.realized())?;
        let cands = self.engine(py, |v| v.ordered())?;
        let matched = self.engine(py, |v| v.matched())?;
        let rels = frame::Rels {
            rel: &rel,
            cands: &cands,
            matched: &matched,
            replayed: !self.residuals.is_empty(),
        };
        let (frame, clobbered) = frame::frame(py, &rels)?;
        self.warn_collided(py, clobbered)?;
        frame::stamped(py, &frame, &self.presented(py))?;
        Ok(self.frame.get_or_init(|| frame.unbind()).bind(py).clone())
    }

    /// The base's rows of a plan's outputs, and the row of output `output`
    /// among them.
    pub fn output_row(
        &self,
        py: Python<'_>,
        output: usize,
    ) -> PyResult<(&daso3_core::relation::Relation, usize)> {
        if self.outputs.get().is_none() {
            let rel = self.view.base.candidates(&[], None);
            let rel = rel.raised(py)?;
            let at = (0..rel.len())
                .map(|k| (rel.rows.patch_row.value(k), k))
                .collect();
            let _ = self.outputs.set((rel, at));
        }
        let (rel, at) = self.outputs.get().expect("set above");
        Ok((rel, at[&(output as i64 + 1)]))
    }

    /// The attrs a cut stated on the rows, which the frame types as the
    /// cut does: a plan's own and those of the spool it plans over, and a
    /// union's where every part states the same.
    pub fn stamped(&self, py: Python<'_>) -> Vec<String> {
        match &self.source {
            Source::Plan(p) => p.stamped(py),
            Source::Union(u) => {
                let sorted = |mut x: Vec<String>| {
                    x.sort();
                    x
                };
                let parts: Vec<_> = u
                    .parts
                    .iter()
                    .map(|(p, _)| sorted(p.get().stamped(py)))
                    .collect();
                match parts.iter().all(|x| *x == parts[0]) {
                    true => parts.into_iter().next().unwrap_or_default(),
                    false => vec![],
                }
            }
            Source::Directory(_) | Source::Live(_) => vec![],
        }
    }

    /// The attrs a cut stated which the frame types as the cut does: the
    /// stamps, and a union's each part states where every other part states
    /// it too or holds no value of it, which plans over the union do not
    /// stamp.
    pub fn presented(&self, py: Python<'_>) -> Vec<String> {
        let Source::Union(u) = &self.source else {
            return self.stamped(py);
        };
        let parts: Vec<_> = u.parts.iter().map(|(p, _)| p.get().presented(py)).collect();
        let mut out: Vec<String> = vec![];
        for name in parts.iter().flatten() {
            let kept = || {
                let mut each = u.parts.iter().zip(&parts);
                each.all(|((_, rel), own)| own.contains(name) || !rel.frames_attr(name))
            };
            if !out.contains(name) && kept() {
                out.push(name.clone());
            }
        }
        out
    }

    /// The presented rows as dascore's frame holds them: the attrs named
    /// as its columns left out, with the warning building it gives.
    pub fn framed_rows(&self, py: Python<'_>) -> PyResult<Arc<daso3_core::relation::Relation>> {
        let rel = self.engine(py, |v| v.realized())?;
        let cands = self.engine(py, |v| v.ordered())?;
        let collided = frame::collisions(&rel, &cands);
        if collided.is_empty() {
            return Ok(rel);
        }
        let mut framed = (*rel).clone();
        framed
            .attrs
            .retain(|a| !collided.iter().any(|c| **c == *a.name));
        self.warn_collided(py, collided)?;
        Ok(Arc::new(framed))
    }

    /// A root spool of patches no view was made of, whose rows were never
    /// built: its patches' paths as given, which its length, iteration and
    /// reads by position answer from (`_cold_live_values`).
    fn cold(&self) -> Option<(&Live, &[Arc<str>])> {
        let Source::Live(live) = &self.source else {
            return None;
        };
        if self.is_view || self.viewed.load(Ordering::Relaxed) {
            return None;
        }
        Some((live, live.cold()?))
    }

    /// The rows a read of the patches goes through: a root spool of
    /// patches no view was made of reads them without a frame.
    pub fn read_rows(&self, py: Python<'_>) -> PyResult<Arc<daso3_core::relation::Relation>> {
        let cold = matches!(self.source, Source::Live(_))
            && !self.is_view
            && !self.viewed.load(Ordering::Relaxed);
        match cold {
            true => self.engine(py, |v| v.realized()),
            false => self.framed_rows(py),
        }
    }

    /// Warn, once per base and set of names, that attrs named as columns
    /// of the frame are left out of it (`_apply_attr_columns`).
    fn warn_collided(&self, py: Python<'_>, mut names: Vec<String>) -> PyResult<()> {
        if names.is_empty() {
            return Ok(());
        }
        names.sort();
        let first = {
            let mut warned = locked(&self.warned);
            let first = !warned.contains(&names);
            if first {
                warned.push(names.clone());
            }
            first
        };
        // warned with the lock released: a warning runs Python
        if first {
            let msg = format!(
                "Attr(s) {} collide with coordinate envelope columns and are omitted \
                 from the flat contents; query them via the _attrs namespace.",
                names.join(", ")
            );
            let category = py.get_type::<pyo3::exceptions::PyUserWarning>();
            PyErr::warn(py, &category, &std::ffi::CString::new(msg)?, 2)?;
        }
        Ok(())
    }
}

/// The state a spool holds, made again over the same spec where its base
/// was written since, as every spool of a directory sees its update.
fn state<'py>(spool: &Bound<'py, PyAny>) -> PyResult<Bound<'py, State>> {
    let py = spool.py();
    match spool.getattr_opt(pyo3::intern!(py, "_state"))? {
        Some(s) => {
            let s = s.cast_into::<State>()?;
            if !s.get().outdated() {
                return Ok(s);
            }
            let fresh = s.get().refreshed(py)?;
            let fresh = Bound::new(py, fresh)?;
            spool.setattr(pyo3::intern!(py, "_state"), &fresh)?;
            Ok(fresh)
        }
        None => Err(dascore(
            py,
            "InvalidSpoolError",
            format!(
                "{} has no catalog; Spool.__init__ never ran.",
                spool.get_type().name()?
            ),
        )),
    }
}

/// A new spool of the spool's class holding this state, on its backend.
fn spool_of<'py>(like: &Bound<'py, PyAny>, state: State) -> PyResult<Bound<'py, PyAny>> {
    spool_holding(like, Bound::new(like.py(), state)?)
}

/// A new spool of the spool's class holding a state made already, made
/// as dascore makes a view (`_new_from_catalog`, `self.__class__(self)`):
/// the copy keeps the backend it hands patches out on, its inventory's
/// slots, and what a subclass's constructor sets.
fn spool_holding<'py>(
    like: &Bound<'py, PyAny>,
    state: Bound<'py, State>,
) -> PyResult<Bound<'py, PyAny>> {
    let made = like.get_type().call1((like,))?;
    made.setattr(pyo3::intern!(like.py(), "_state"), state)?;
    Ok(made)
}

/// What a spool's pickle keeps beside its state: the backend it hands
/// patches out on, and its inventory's slots.
const KEPT: [&str; 5] = [
    "_backend",
    "_inventory",
    "_enrich_kwargs",
    "_on_unresolved",
    "_warned_unresolved",
];

/// `out`'s state on a copy of `like`, as `spool_holding` makes one.
fn keep<'py>(like: &Bound<'py, PyAny>, out: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let state = out.getattr(pyo3::intern!(like.py(), "_state"))?;
    spool_holding(like, state.cast_into::<State>()?)
}

// A spool's method: the engine function, bound to the spool it is read
// from, as a Python function is. Not a doc comment: the class's docstring
// would hide the `__doc__` getter.
#[pyclass(frozen, module = "daso3._engine")]
pub struct Method {
    func: Py<PyAny>,
}

#[pymethods]
impl Method {
    #[getter]
    fn __doc__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(self.func.bind(py).getattr("__doc__")?.unbind())
    }

    fn __get__(
        slf: &Bound<'_, Self>,
        obj: Option<&Bound<'_, PyAny>>,
        _owner: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        match obj.filter(|x| !x.is_none()) {
            Some(obj) => Ok(python!(py, "types", "MethodType")?
                .call1((slf.get().func.bind(py), obj))?
                .unbind()),
            None => Ok(slf.get().func.clone_ref(py)),
        }
    }
}

/// A function bound as a method to the object it is read from.
pub fn method<'py>(py: Python<'py>, func: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    Ok(Bound::new(
        py,
        Method {
            func: func.unbind(),
        },
    )?
    .into_any())
}

/// The verbs daso3 defines, by name.
fn verbs(py: Python<'_>) -> PyResult<Vec<(&'static str, Bound<'_, PyAny>)>> {
    macro_rules! verbs {
        ($($name:literal: $func:path,)*) => {
            Ok(vec![$(($name, wrap_pyfunction!($func, py)?.into_any()),)*])
        };
    }
    verbs! {
        "__init__": spool_init,
        "__len__": spool_len,
        "__iter__": spool_iter,
        "__getitem__": spool_getitem,
        "get_contents": get_contents,
        "select": select::spool_select,
        "unselect": select::spool_unselect,
        "sort": spool_sort,
        "update": directory::spool_update,
        "split": split::spool_split,
        "iterate": iterate::spool_iterate,
        "load": iterate::spool_load,
        "map": iterate::spool_map,
        "stack": iterate::spool_stack,
        "get_gaps": report::get_gaps,
        "chunk": chunk::spool_chunk,
        "chunk_plan": chunk::spool_chunk_plan,
        "cut": cut::spool_cut,
        "concatenate": chunk::spool_concatenate,
        "__add__": union::spool_add,
        "__eq__": union::spool_eq,
        "__reduce__": pickle::spool_reduce,
        "get_coverage": report::get_coverage,
        "load_coords": riders::spool_load_coords,
        "get_unread_sources": directory::spool_unread_sources,
        "set_backend": backend::spool_set_backend,
        "attach_inventory": inventory::spool_attach_inventory,
        "remove_inventory": inventory::spool_remove_inventory,
        "enrich": inventory::spool_enrich,
        "expand_by": fiber::spool_expand_by,
        "conform_to_inventory": fiber::spool_conform_to_inventory,
        "snap_coords": snap::spool_snap_coords,
        "fill_gaps": fill::spool_fill_gaps,
    }
}

/// dascore's display of a spool, which reads its frame (`_df`), its path
/// and its length, so a daso3 spool prints as dascore's does.
const DISPLAY: &[&str] = &[
    "_rich_style",
    "_repr_node",
    "_summary_blocks",
    "_stated_dims",
    "_measured",
    "_comparable",
    "_value_kinds",
    "_dims_text",
    "_dim_units",
    "_span_text",
    "_tracks_text",
];

/// Make `daso3.Spool`: a spool by dascore's interface, with dascore's
/// namespaces and display and daso3's verbs.
#[pyfunction]
pub fn spool_class(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    let ns = PyDict::new(py);
    ns.set_item("__module__", "daso3.core.spool")?;
    ns.set_item(
        "__doc__",
        "A container of patches, as dascore's `Spool` is, run by daso3's engine.\n\n\
         See <https://dascore.org/api/dascore/core/spool/Spool.html>.",
    )?;
    for (name, func) in verbs(py)? {
        let func = match name {
            "enrich" => inventory::described(py, func)?,
            _ => func,
        };
        ns.set_item(name, method(py, func)?)?;
    }
    // what dascore's repr reads
    let property = python!(py, "builtins", "property")?;
    for (name, getter) in [
        ("spool_path", wrap_pyfunction!(spool_path, py)?),
        ("_df", wrap_pyfunction!(spool_frame, py)?),
        (
            "unresolved_coords",
            wrap_pyfunction!(riders::unresolved_coords, py)?,
        ),
        ("backend", wrap_pyfunction!(backend::spool_backend, py)?),
        ("indexer", wrap_pyfunction!(indexer::spool_indexer, py)?),
    ] {
        ns.set_item(name, property.call1((getter,))?)?;
    }
    ns.set_item("__hash__", py.None())?;
    // a spool's reads are lazy[daso3] until set_backend says otherwise
    let default = python!(py, "dascore.backends", "get_backend")?.call1(("lazy[daso3]",))?;
    ns.set_item("_backend", default)?;
    inventory::defaults(&ns)?;
    let namespaces = wrap_pyfunction!(registered_namespaces, py)?;
    let namespaces = python!(py, "builtins", "classmethod")?.call1((namespaces,))?;
    ns.set_item("get_registered_namespaces", namespaces)?;
    // dascore's function, which reads only the spool's contents
    let names = python!(py, "dascore.utils.patch", "get_patch_names")?;
    ns.set_item("get_patch_names", names)?;
    let theirs = python!(py, "dascore", "Spool")?;
    let group = pyo3::intern!(py, "_namespace_entry_point_group");
    ns.set_item(group, theirs.getattr(group)?)?;
    let members = theirs.getattr("__dict__")?;
    for name in DISPLAY {
        ns.set_item(*name, members.get_item(*name)?)?;
    }
    let interface = python!(py, "dascore", "BaseSpool")?;
    let bases = [
        python!(py, "dascore.utils.display", "NodeRepr")?.clone(),
        python!(py, "dascore.utils.namespace", "NamespaceOwner")?.clone(),
        interface.clone(),
    ];
    interface
        .get_type()
        .call1(("Spool", PyTuple::new(py, bases)?, ns))
}

/// Return registered method namespaces on the class, from dascore's
/// registry.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#get_registered_namespaces>.
#[pyfunction]
fn registered_namespaces<'py>(cls: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let owner = python!(cls.py(), "dascore.utils.namespace", "NamespaceOwner")?;
    let registered = owner.getattr("get_registered_namespaces")?;
    registered.getattr("__func__")?.call1((cls,))
}

/// The state of a memory spool of these patches, its rows built on first
/// use; None where an item is no patch.
fn memory_state<'py>(py: Python<'py>, patches: &Bound<'py, PyAny>) -> PyResult<Option<State>> {
    let Some(live) = memory::registry(py, patches)? else {
        return Ok(None);
    };
    let base = live.deferred.clone().expect("a registry defers its base");
    let view = View::new(base, Spec::default());
    Ok(Some(State::new(
        view,
        Source::Live(Held::new(py, live)?),
        Residuals::default(),
    )))
}

/// Spool(data=None): a spool of a patch, a sequence of patches, or another
/// spool, whose state it shares.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html>.
#[pyfunction]
#[pyo3(signature = (spool, data = None))]
fn spool_init(spool: &Bound<'_, PyAny>, data: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    let py = spool.py();
    let patch_cls = python!(py, "dascore", "Patch")?;
    let spool_cls = python!(py, "daso3.core.spool", "Spool")?;
    let state = match data.filter(|d| !d.is_none()) {
        None => memory_state(py, PyTuple::empty(py).as_any())?,
        Some(d) if d.is_instance(spool_cls)? => {
            state(d)?;
            let dict = d.getattr("__dict__")?;
            spool.getattr("__dict__")?.call_method1("update", (dict,))?;
            return Ok(());
        }
        Some(d) if d.is_instance(patch_cls)? => memory_state(py, PyTuple::new(py, [d])?.as_any())?,
        Some(d) if d.is_instance(python!(py, "collections.abc", "Sequence")?)? => {
            memory_state(py, d)?
        }
        Some(_) => None,
    };
    let Some(state) = state else {
        let given = data.expect("only a given sequence holds no patch");
        let msg = python!(py, "dascore.core.spool", "_spool_input_message")?.call1((given,))?;
        return Err(dascore(py, "InvalidSpoolError", msg.extract::<String>()?));
    };
    // a spool of patches hands each back as it was given: on a file
    // spool's backend where every one is on daso3's, else on none
    let given: Vec<Bound<'_, PyAny>> = match data.filter(|d| !d.is_none()) {
        Some(d) if d.is_instance(patch_cls)? => vec![d.clone()],
        Some(d) => d.try_iter()?.collect::<PyResult<_>>()?,
        None => vec![],
    };
    let daso3 = python!(py, "dascore.backends", "get_backend")?.call1(("daso3",))?;
    let on = pyo3::intern!(py, "_backend");
    let mut all = !given.is_empty();
    for patch in &given {
        all &= patch.getattr(on)?.eq(&daso3)?;
    }
    let backend = match all {
        true => spool.get_type().getattr(on)?,
        false => none(py),
    };
    spool.setattr(on, backend)?;
    spool.setattr(pyo3::intern!(py, "_state"), Bound::new(py, state)?)
}

/// Return len of spool.
#[pyfunction]
fn spool_len(spool: &Bound<'_, PyAny>) -> PyResult<usize> {
    let s = state(spool)?;
    s.get().check(spool.py())?;
    if let Some((_, given)) = s.get().cold() {
        return Ok(given.len());
    }
    s.get().engine(spool.py(), |v| v.len())
}

/// Get a dataframe of the spool contents.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#get_contents>.
#[pyfunction]
fn get_contents<'py>(spool: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let s = state(spool)?;
    s.get().check(spool.py())?;
    let frame = s.get().frame(spool.py())?;
    let kwargs = PyDict::new(spool.py());
    kwargs.set_item("deep", false)?;
    frame.call_method("copy", (), Some(&kwargs))
}

/// The directory or file path this spool derives from, or None.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#spool_path>.
#[pyfunction]
fn spool_path<'py>(spool: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    fn of<'py>(py: Python<'py>, s: &State) -> PyResult<Bound<'py, PyAny>> {
        match &s.source {
            Source::Directory(dir) => match &dir.file {
                Some((file, ..)) => python!(py, "dascore.utils.paths", "coerce_to_upath")?
                    .call1((directory::file_path(py, s, dir, file)?,)),
                // a read-only index has no indexer to name a path
                None if dir.read_only() => Ok(none(py)),
                None => python!(py, "pathlib", "Path")?.call1((&dir.root,)),
            },
            Source::Plan(plan) => of(py, plan.parent.get()),
            Source::Union(u) if u.restated => of(py, u.parts[0].0.get()),
            Source::Live(_) | Source::Union(_) => Ok(none(py)),
        }
    }
    of(spool.py(), state(spool)?.get())
}

/// The presented frame, which dascore's repr summarizes.
#[pyfunction]
fn spool_frame<'py>(spool: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let s = state(spool)?;
    s.get().check(spool.py())?;
    s.get().frame(spool.py())
}

/// Sort the Spool based on a specific attribute.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#sort>.
#[pyfunction]
fn spool_sort<'py>(
    spool: &Bound<'py, PyAny>,
    attribute: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let s = state(spool)?;
    let name: String = attribute.str()?.extract()?;
    let names = select::Names::of(py, s.get())?;
    let order = if names.coords.contains(&name) {
        Order::Coord(name.as_str().into(), true)
    } else if names.attrs.contains(&name) {
        Order::Attr(name.as_str().into(), true)
    } else if let Some(c) = name
        .strip_suffix("_min")
        .filter(|c| names.coords.contains(&c.to_string()))
    {
        Order::Coord(c.into(), true)
    } else {
        let (mut attrs, mut coords) = (names.attrs.clone(), names.coords.clone());
        attrs.sort();
        coords.sort();
        let msg = format!(
            "Cannot sort by {}: it is neither an attribute nor a coordinate of this spool. \
             Attributes: {}; coordinates: {}.",
            py_repr(&name),
            py_list(&attrs),
            py_list(&coords)
        );
        return Err(dascore(py, "ParameterError", msg));
    };
    let mut spec = s.get().view.spec.clone();
    spec.order = Some(order);
    spool_of(spool, s.get().derive(py, spec, None))
}

/// Iterate through the Patches in the spool.
#[pyfunction]
fn spool_iter<'py>(spool: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Patches>> {
    let py = spool.py();
    let s = state(spool)?;
    s.get().check(py)?;
    let cold = s.get().cold().map(|(live, given)| {
        given
            .iter()
            .map(|path| live.patches[path].clone_ref(py))
            .collect()
    });
    let rel = match cold {
        Some(_) => None,
        None => Some(s.get().read_rows(py)?),
    };
    Bound::new(
        py,
        Patches {
            state: s.unbind(),
            backend: backend::of(spool)?.map(Bound::unbind),
            enrichment: inventory::Enrichment::of(spool)?,
            rows: rel,
            cold,
            next: Mutex::new(0),
        },
    )
}

/// The patches of a spool, one at a time; one that cannot be resolved is
/// skipped with a warning (dascore's #583).
#[pyclass(module = "daso3._engine")]
pub struct Patches {
    state: Py<State>,
    /// The backend the spool hands its patches out on.
    backend: Option<Py<PyAny>>,
    /// How the spool enriches them, where it does.
    enrichment: Option<inventory::Enrichment>,
    /// The rows read, or for a cold spool none, its patches as given.
    rows: Option<Arc<daso3_core::relation::Relation>>,
    cold: Option<Vec<Py<PyAny>>>,
    next: Mutex<usize>,
}

#[pymethods]
impl Patches {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// Stop early: no further patch is read.
    fn close(&self) {
        *locked(&self.next) = usize::MAX;
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.state)?;
        visit.call(&self.backend)?;
        if let Some(enrichment) = &self.enrichment {
            enrichment.traverse(&visit)?;
        }
        for p in self.cold.iter().flatten() {
            visit.call(p)?;
        }
        Ok(())
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let backend = self.backend.as_ref().map(|b| b.bind(py));
        let enrichment = self.enrichment.as_ref();
        loop {
            let index = {
                let mut next = locked(&self.next);
                let i = *next;
                *next = next.saturating_add(1);
                i
            };
            let rows = match (&self.rows, &self.cold) {
                (Some(rows), _) => rows,
                (None, cold) => {
                    let Some(found) = cold.as_ref().and_then(|c| c.get(index)) else {
                        return Ok(None);
                    };
                    let found = || Ok(found.bind(py).clone());
                    let patch = backend::handed_out(backend, enrichment, found);
                    return Ok(Some(patch.inspect_err(|_| self.close())?.unbind()));
                }
            };
            if index >= rows.len() {
                return Ok(None);
            }
            match backend::handed_out(backend, enrichment, || {
                load::presented(py, self.state.get(), rows, index)
            }) {
                Ok(p) => return Ok(Some(p.unbind())),
                Err(e) if e.is_instance_of::<PyIndexError>(py) && load::missing(py, &e)? => {
                    let msg = format!(
                        "Skipping patch at index {index} (see #583): {}",
                        e.value(py)
                    );
                    let category = py.get_type::<pyo3::exceptions::PyUserWarning>();
                    PyErr::warn(py, &category, &std::ffi::CString::new(msg)?, 2)?;
                }
                // the iteration ends at the error, as a generator's does
                Err(e) => {
                    self.close();
                    return Err(e);
                }
            }
        }
    }
}

/// Return a patch (int index) or a new spool (anything else).
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html>.
#[pyfunction]
fn spool_getitem<'py>(
    spool: &Bound<'py, PyAny>,
    item: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let s = state(spool)?;
    s.get().check(py)?;
    if let Ok(slice) = item.cast::<PySlice>() {
        let ids = s.get().engine(py, |v| v.ordered_ids())?;
        let at = slice.indices(ids.len() as isize)?;
        let picked: Vec<i64> = (0..at.slicelength)
            .map(|k| ids[(at.start + k as isize * at.step) as usize])
            .collect();
        return spool_of(spool, s.get().derive(py, with_ids(s.get(), picked), None));
    }
    let series = python!(py, "pandas", "Series")?;
    let is_array = python!(py, "dascore.compat", "is_array")?
        .call1((item,))?
        .is_truthy()?;
    if is_array || item.is_instance(series)? || item.cast::<PyList>().is_ok() {
        let array = selector_array(spool, s.get(), item)?;
        let ids = s.get().engine(py, |v| v.ordered_ids())?;
        let ids_array = numpy::PyArray1::from_vec(py, ids);
        let picked = ids_array.as_any().get_item(array)?;
        let mut seen = std::collections::HashSet::new();
        let picked: Vec<i64> = picked
            .call_method0("tolist")?
            .extract::<Vec<i64>>()?
            .into_iter()
            .filter(|x| seen.insert(*x))
            .collect();
        return spool_of(spool, s.get().derive(py, with_ids(s.get(), picked), None));
    }
    let index = crate::py::held_index(&python!(py, "builtins", "int")?.call1((item,))?)?;
    let (on, enrichment) = (backend::of(spool)?, inventory::Enrichment::of(spool)?);
    let read = || at_position(py, s.get(), item, index);
    backend::handed_out(on.as_ref(), enrichment.as_ref(), read)
}

/// The patch at a position of the spool, as its source holds it.
fn at_position<'py>(
    py: Python<'py>,
    s: &State,
    item: &Bound<'py, PyAny>,
    index: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let out_of_bounds =
        || PyIndexError::new_err(format!("index of [{}] is out of bounds for spool.", item));
    if let Some((live, given)) = s.cold() {
        let n = given.len() as i64;
        let at = if index < 0 { index + n } else { index };
        let path = (0..n).contains(&at).then(|| &given[at as usize]);
        return path
            .map(|p| live.patches[p].bind(py).clone())
            .ok_or_else(out_of_bounds);
    }
    if let Some(found) = by_position(py, s, index)? {
        return found.ok_or_else(out_of_bounds);
    }
    let rel = s.read_rows(py)?;
    let n = if s.view.is_realized() {
        rel.len() as i64
    } else {
        s.engine(py, |v| v.len())? as i64
    };
    let at = if index < 0 { index + n } else { index };
    if at < 0 || at >= rel.len() as i64 {
        return Err(out_of_bounds());
    }
    load::presented(py, s, &rel, at as usize)
}

/// A read by position of a directory's rows not read yet: the row's id,
/// sought through the index's time order on a first read, as dascore's
/// catalog reads a one-off (`get_patch`), and from the order the view keeps
/// on later ones, read alone as a view of it; None where the view keeps no
/// order, and `Some(None)` past the last row.
fn by_position<'py>(
    py: Python<'py>,
    s: &State,
    index: i64,
) -> PyResult<Option<Option<Bound<'py, PyAny>>>> {
    if s.view.is_realized() || !matches!(s.source, Source::Directory(_)) {
        return Ok(None);
    }
    // a read after the first projects every row in dascore's catalog,
    // warning of attrs its frame leaves out; it is read so where any could be
    let repeated = s.item_read.swap(true, Ordering::Relaxed);
    if repeated && frame::may_leave_out(&s.engine(py, |v| v.base.meta())?) {
        return Ok(None);
    }
    let sought = if repeated {
        None
    } else {
        s.engine(py, |v| v.sought(index))?
    };
    let id = match sought {
        Some(id) => id,
        None => {
            let Some(kept) = s.engine(py, |v| v.kept_ids())? else {
                return Ok(None);
            };
            let n = kept.len() as i64;
            let at = if index < 0 { index + n } else { index };
            (0..n).contains(&at).then(|| kept[at as usize])
        }
    };
    let Some(id) = id else {
        return Ok(Some(None));
    };
    let one = s.derive(py, with_ids(s, vec![id]), None);
    let rel = one.read_rows(py)?;
    // a row an update elsewhere took away since is read with every row
    if rel.len() != 1 {
        return Ok(None);
    }
    load::presented(py, &one, &rel, 0).map(|p| Some(Some(p)))
}

/// A spec keeping these ids, in this order, over the state's own.
pub(super) fn with_ids(s: &State, ids: Vec<i64>) -> Spec {
    let mut spec = s.view.spec.clone();
    spec.ids = Some(Arc::new(ids));
    spec
}

/// An array-like selector checked against the spool, as dascore checks one.
fn selector_array<'py>(
    spool: &Bound<'py, PyAny>,
    s: &State,
    item: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let np = crate::convert::numpy(py)?;
    let pd = py.import("pandas")?;
    let types = pd.getattr("api")?.getattr("types")?;
    let series = pd.getattr("Series")?;
    let param = |m: String| dascore(py, "ParameterError", m);
    let array = if item.is_instance(&series)?
        && types
            .call_method1("is_integer_dtype", (item,))?
            .is_truthy()?
    {
        let dtype = item.getattr("dtype")?;
        let dtype = dtype.getattr_opt("numpy_dtype")?.unwrap_or(dtype);
        match item.call_method("to_numpy", (), Some(&kwarg(py, "dtype", dtype)?)) {
            Ok(a) => a,
            Err(e) if e.is_instance_of::<PyValueError>(py) => {
                return Err(param(
                    "An integer selector cannot contain missing values.".into(),
                ));
            }
            Err(e) => return Err(e),
        }
    } else if item.is_instance(&series)?
        && types.call_method1("is_bool_dtype", (item,))?.is_truthy()?
    {
        let frame = s.frame(py)?;
        if !item
            .getattr("index")?
            .call_method1("equals", (frame.getattr("index")?,))?
            .is_truthy()?
        {
            return Err(param(
                "The index of a boolean Series selector must match this spool's get_contents; \
                 build the mask from it, or pass a numpy array to select by position."
                    .into(),
            ));
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("dtype", "bool")?;
        kwargs.set_item("na_value", false)?;
        item.call_method("to_numpy", (), Some(&kwargs))?
    } else {
        let a = np.getattr("asarray")?.call1((item,))?;
        if a.getattr("size")?.extract::<usize>()? == 0 {
            a.call_method1("astype", ("int64",))?
        } else {
            a
        }
    };
    let ndim: usize = array.getattr("ndim")?.extract()?;
    if ndim != 1 {
        return Err(param(format!(
            "Spool selectors must be one dimensional, got {ndim}D."
        )));
    }
    let length = spool_len(spool)? as i64;
    let kind: String = array.getattr("dtype")?.getattr("kind")?.extract()?;
    let size: i64 = array.getattr("size")?.extract()?;
    match kind.as_str() {
        "b" => {
            if size != length {
                return Err(param(format!(
                    "Boolean selector has {size} values but the spool has {length} patches; \
                     it must have one per patch."
                )));
            }
        }
        "i" | "u" => {
            if size > 0 {
                let lo: i128 = array.call_method0("min")?.extract()?;
                let hi: i128 = array.call_method0("max")?.extract()?;
                if lo < -(length as i128) || hi >= length as i128 {
                    return Err(PyIndexError::new_err(format!(
                        "Integer selector is out of bounds for {length} patches."
                    )));
                }
            }
        }
        _ => {
            return Err(PyValueError::new_err(
                "Only bool or int dtypes are supported for spool array selection.",
            ));
        }
    }
    Ok(array)
}

/// Whether an object is a path a spool opens.
fn is_path(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = obj.py();
    Ok(obj.is_instance_of::<pyo3::types::PyString>()
        || obj.is_instance(python!(py, "pathlib", "Path")?)?
        || obj.is_instance(python!(py, "dascore.compat", "UPath")?)?)
}

/// The refusal of an option a constructor takes no keyword for, as
/// Python's call refuses it.
fn unexpected(owner: &str, name: &Bound<'_, PyAny>) -> PyErr {
    PyTypeError::new_err(format!(
        "{owner}() got an unexpected keyword argument '{name}'"
    ))
}

/// The spool of one path: a directory indexed, where `options` say (`snap`,
/// the deprecated `index_path`), a file scanned, as the format and version
/// the options name (`_spool_from_str`).
fn path_spool<'py>(
    cls: &Bound<'py, PyAny>,
    obj: &Bound<'py, PyAny>,
    options: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = cls.py();
    let given = python!(py, "dascore.utils.downloader", "resolve_example_uri")?.call1((obj,))?;
    let paths = py.import("dascore.utils.paths")?;
    let upath = paths.getattr("coerce_to_upath")?.call1((&given,))?;
    let remote = !paths
        .getattr("is_local_path")?
        .call1((&upath,))?
        .is_truthy()?;
    // a `file://` URI read as the path it names, and shown as given
    let shown = upath.str()?;
    let given = match remote {
        true => upath,
        false => paths.getattr("coerce_to_local_path")?.call1((given,))?,
    };
    let rest = options.copy()?;
    let snap = match rest.get_item("snap")? {
        Some(snap) => {
            rest.del_item("snap")?;
            snap
        }
        None => none(py),
    };
    if !remote && given.call_method0("is_dir")?.is_truthy()? {
        let index = rest.get_item("index_path")?.filter(|x| !x.is_none());
        if let Some(name) = rest
            .keys()
            .iter()
            .find(|k| !k.eq("index_path").unwrap_or(false))
        {
            return Err(unexpected("Spool._from_directory", &name));
        }
        let path = python!(py, "os.path", "abspath")?
            .call1((&given,))?
            .extract()?;
        return directory::directory_spool(cls, path, index.as_ref(), &snap);
    }
    if given.call_method0("exists")?.is_truthy()? {
        let found = python!(py, "daso3._engine", "get_format")?.call((&given,), Some(&rest));
        let found = match found {
            Err(e)
                if remote
                    && unreadable_store(py, &e)?
                    && given.call_method0("is_dir")?.is_truthy()? =>
            {
                let msg = format!(
                    "{} is not a single store DASCore reads (e.g. zarr); spools of a \
                     directory of files need local filesystem paths.",
                    given.str()?
                );
                let refused = dascore(py, "InvalidSpoolError", msg);
                refused.set_cause(py, Some(e));
                return Err(refused);
            }
            found => found?,
        };
        return directory::file_spool(cls, &given, found.extract()?, &snap);
    }
    Err(dascore(
        py,
        "InvalidSpoolError",
        format!("could not get spool from argument: {shown}. If it is a path, it may not exist."),
    ))
}

/// Whether a format lookup failed as no reader claiming the path, or no
/// remote cache allowed to look.
fn unreadable_store(py: Python<'_>, error: &PyErr) -> PyResult<bool> {
    let errors = py.import("dascore.exceptions")?;
    Ok(
        error.is_instance(py, &errors.getattr("UnknownFiberFormatError")?)
            || error.is_instance(py, &errors.getattr("RemoteCacheError")?),
    )
}

/// A spool of an index (`_spool_from_index`): a local directory is indexed
/// where the index says; with no directory the index opens read-only.
fn index_spool<'py>(
    cls: &Bound<'py, PyAny>,
    root: Option<&Bound<'py, PyAny>>,
    index: &Bound<'py, PyAny>,
    options: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = cls.py();
    let mut snap = none(py);
    for (name, value) in options.iter() {
        match name.eq("snap")? {
            true => snap = value,
            false => return Err(unexpected("_spool_from_index", &name)),
        }
    }
    let Some(root) = root else {
        return directory::read_only(cls, index, None, &snap);
    };
    let paths = py.import("dascore.utils.paths")?;
    let given = python!(py, "dascore.utils.downloader", "resolve_example_uri")?.call1((root,))?;
    let root = paths.getattr("coerce_to_upath")?.call1((given,))?;
    let local = paths.getattr("is_local_path")?;
    if !local.call1((&root,))?.is_truthy()? || !local.call1((index,))?.is_truthy()? {
        return directory::read_only(cls, index, Some(&root), &snap);
    }
    if !root.call_method0("is_dir")?.is_truthy()? {
        let msg = format!(
            "{} is not a directory, so it cannot be an index's data root.",
            root.str()?
        );
        return Err(dascore(py, "InvalidSpoolError", msg));
    }
    let index = paths.getattr("coerce_to_local_path")?.call1((index,))?;
    let path = python!(py, "os.path", "abspath")?
        .call1((&root,))?
        .extract()?;
    directory::directory_spool(cls, path, Some(&index), &snap)
}

/// Create a spool from a data source, an index, or both.
///
/// See <https://dascore.org/api/dascore/core/spool/spool.html>.
#[pyfunction]
#[pyo3(signature = (obj = None, *, index = None, **kwargs))]
pub fn spool<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    index: Option<&Bound<'py, PyAny>>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let cls = python!(py, "daso3.core.spool", "Spool")?;
    let options = PyDict::new(py);
    if let Some(given) = kwargs {
        options.update(given.as_mapping())?;
    }
    let index = index.filter(|x| !x.is_none());
    if options.contains("index_path")? {
        if index.is_some() {
            let msg = "Pass index or the deprecated index_path, not both.";
            return Err(dascore(py, "ParameterError", msg));
        }
        let category = py.get_type::<pyo3::exceptions::PyDeprecationWarning>();
        PyErr::warn(py, &category, c"index_path is deprecated; use index.", 1)?;
    }
    let obj = obj.filter(|o| !o.is_none());
    if let Some(index) = index {
        if let Some(o) = obj
            && !is_path(o)?
        {
            let msg = format!(
                "index applies only to a data root path, not {}.",
                o.get_type().name()?
            );
            return Err(dascore(py, "ParameterError", msg));
        }
        return index_spool(cls, obj, index, &options);
    }
    let Some(obj) = obj else {
        return Err(dascore(
            py,
            "ParameterError",
            "spool needs a data source, an index, or both.",
        ));
    };
    let base_spool = python!(py, "dascore", "Spool")?;
    if obj.is_instance(cls)? {
        return Ok(obj.clone());
    }
    if obj.is_instance(base_spool)? {
        return Err(PyTypeError::new_err(
            "daso3.spool does not convert dascore spools.",
        ));
    }
    // another package's spool, as dascore's dispatch returns it
    if obj.is_instance(python!(py, "dascore", "BaseSpool")?)? {
        return Ok(obj.clone());
    }
    if is_path(obj)? {
        return path_spool(cls, obj, &options);
    }
    // paths alone open one by one and combine in one union
    if (obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>())
        && obj.len()? > 0
        && is_path(&obj.get_item(0)?)?
    {
        let items: Vec<Bound<'py, PyAny>> = obj.try_iter()?.collect::<PyResult<_>>()?;
        let mut paths = true;
        for x in &items {
            paths = paths && is_path(x)?;
        }
        if paths {
            let spools = items
                .iter()
                .map(|x| path_spool(cls, x, &options))
                .collect::<PyResult<Vec<_>>>()?;
            return union::union_of(cls, &spools);
        }
    }
    // a patch takes no options (`_spool_from_patch`)
    if obj.is_instance(python!(py, "dascore", "Patch")?)?
        && let Some((name, _)) = options.iter().next()
    {
        return Err(unexpected("_spool_from_patch", &name));
    }
    // the types dascore's `_spool_from_obj` dispatches on; metadata alone
    // is refused by the spool itself
    let sequence = obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>();
    if !sequence && !obj.is_instance(python!(py, "dascore", "PatchMeta")?)? {
        let msg = format!("Could not get spool from: {}", obj.str()?);
        return Err(PyValueError::new_err(msg));
    }
    cls.call1((obj,))
}
