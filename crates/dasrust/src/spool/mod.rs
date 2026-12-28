//! Spools: patches gathered, selected and loaded as dascore's spool does.
//!
//! A spool is a view of the catalog over a base of rows, a row a patch,
//! and the selections made of it since. A selection narrows the view: its
//! attrs and coordinate ranges become the view's predicates, which keep
//! the rows that could hold a match, and its coordinate ranges and samples
//! enter the view's log, which trims each row's envelopes as the patch
//! will be trimmed. A member is its row's patch with each selection of the
//! log applied in turn by `Patch::select`, as dascore applies its residual
//! selections to a loaded patch.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use dasrust_core::assemble::{Trim, over};
use dasrust_core::catalog::live::SCHEME;
use dasrust_core::catalog::replay::loaded::{dimensions, dims_of};
use dasrust_core::catalog::replay::{Selection, SourceRuns};
use dasrust_core::catalog::residual::trimmed_by;
use dasrust_core::catalog::view::{Memory, Meta, Spec, View, meta_of};
use dasrust_core::coords::Coord;
use dasrust_core::error::{Error as CoreError, Kind};
use dasrust_core::plan::derived::identity;
use dasrust_core::pool;
use dasrust_core::relation::{CoordCol, Def, Family, Relation};

use crate::coords::MAX_INDEX_RUNS;
use crate::data::Backend;
use crate::error::{Error, Result};
use crate::merge::{Concatenate, Merge};
use crate::patch::Patch;
use crate::select::{Patterns, Query, Samples};

#[cfg(feature = "index")]
mod directory;
#[cfg(feature = "readers")]
mod files;
pub(crate) mod memory;
mod planning;
mod query;
mod texts;

#[cfg(feature = "readers")]
pub use files::Skipped;
pub(crate) use planning::Planning;
pub(crate) use texts::{Held, Texts};

use query::{Narrowing, Step};

/// Selections, as a view replays them and as its members take them.
type Taken = (Vec<Selection>, Vec<Step>);

/// The refusal of `update` on a spool made from another.
const DERIVED: &str = "update() is only allowed on a root spool, and this one was made from \
                       another, as by a selection or a merge. Update that one, and make this one \
                       of it again.";

/// Patches, selected by their attrs and coordinates as dascore's spool
/// selects them. Cheap to clone; a selection gives a new spool and leaves
/// this one as it was. Members are made when asked for, by `get`, `iter`
/// or `load_all`, each from its patch with the selections applied. A
/// spool holds patches (`Spool::new`), or those of files (`Spool::read`),
/// or, with the `index` feature, which is not a default, opens a directory's
/// index (`Spool::open`). One set lazy (`set_backend`) hands out patches whose
/// methods compute when their samples are first used.
#[derive(Clone)]
pub struct Spool(Arc<Inner>, Option<Backend>);

struct Inner {
    source: Arc<dyn Source>,
    view: View,
    /// The selections members are made with, in the order made.
    steps: Vec<Step>,
}

/// Whether a patch holds no sample along a dimension of a text asked.
fn emptied(patch: &Patch, asked: &[(Arc<str>, Query)]) -> bool {
    let along = |dim: &String| patch.dims().iter().position(|d| d == dim);
    (asked.iter())
        .filter_map(|(name, _)| patch.coords().entry(name))
        .flat_map(|entry| entry.dims.iter().filter_map(along))
        .any(|axis| patch.shape()[axis] == 0)
}

/// dascore's message for a member whose read its hints cut to nothing
/// (`_select_patch_from_spool`), which a read of every member skips.
const EMPTIED: &str = "No patch remained after applying load filters. The requested range may \
                       have trimmed it to nothing.";

/// Whether an error is a member's read cut to nothing by its hints, as a
/// file of times of no step is where a selection falls in its gap, which
/// planning counts emptied. A file that no longer holds its patch is not
/// one.
pub(crate) fn read_empty(e: &Error) -> bool {
    matches!(e, Error::Core(e) if e.kind() == Kind::MissingPatch && e.message() == EMPTIED)
}

/// What a spool's rows stand for: the patch of each, by the row as the
/// spool's rows state it (`rows` at `i`), so a member is found as the spool
/// was made though its base changed since.
pub(crate) trait Source: Send + Sync {
    /// The patch of a row, untrimmed.
    fn patch(&self, rows: &Relation, i: usize) -> Result<Patch>;

    /// The member of a row: its patch, on the spool's `backend` where it
    /// has one, each of the spool's selections, `view`'s log as `steps`
    /// apply it, applied in turn; `cut`, a collapsed plan's trims of it, a
    /// read of a file takes as its hints.
    fn member(
        &self,
        rows: &Relation,
        i: usize,
        (_view, steps): (&View, &[Step]),
        backend: Option<Backend>,
        _cut: Option<&[Trim]>,
    ) -> Result<Patch> {
        let mut patch = self.patch(rows, i)?.on(backend);
        for step in steps {
            patch = step.apply(&patch)?;
        }
        Ok(patch)
    }

    /// The files it holds no patch of, or not all of, and why: none of
    /// patches given.
    #[cfg(feature = "readers")]
    fn skipped(&self) -> Result<Vec<Skipped>> {
        Ok(vec![])
    }

    /// How many files the update that built or updated it scanned.
    #[cfg(feature = "index")]
    fn scanned(&self) -> usize {
        0
    }

    /// The merge whose outputs the rows are, where they are one's.
    fn merged(&self) -> Option<&crate::merge::Merged> {
        None
    }

    /// The spool whose rows these restate, whose riders a cut left of
    /// unknown range though no selection is left to apply, as dascore's
    /// plan rows are.
    fn restates(&self) -> Option<&Spool> {
        None
    }

    /// Whether making a member reads a file.
    fn reads(&self) -> bool {
        false
    }

    /// Whether the rows are a root spool's, which `update` may bring up to
    /// date: patches given, or a directory's; not a merge's or a
    /// restatement's.
    fn root(&self) -> bool {
        false
    }

    /// A root spool over it brought up to date (`Spool::update`): a
    /// directory's index updated; None where it is current as it stands.
    #[cfg(feature = "index")]
    fn updated(&self) -> Option<Result<Spool>> {
        None
    }
}

/// A memory spool's patches, its row `k` the patch at `k - 1`.
struct Patches(Vec<Patch>);

impl Source for Patches {
    fn patch(&self, rows: &Relation, i: usize) -> Result<Patch> {
        let row = rows.rows.patch_row.value(i);
        let k = row.checked_sub(1).and_then(|k| usize::try_from(k).ok());
        let found = k.and_then(|k| self.0.get(k));
        found
            .map(Patch::handed_out)
            .ok_or_else(|| Error::select(Kind::Index, format!("No patch is row {row}.")))
    }

    fn root(&self) -> bool {
        true
    }
}

/// The members of another spool's rows, a row each in their order: the
/// rows of a restatement, its row `k` that spool's at `k - 1`.
struct Restated {
    spool: Spool,
}

impl Source for Restated {
    fn patch(&self, rows: &Relation, i: usize) -> Result<Patch> {
        let row = rows.rows.patch_row.value(i);
        let realized = self.spool.realized()?;
        let k = row.checked_sub(1).and_then(|k| usize::try_from(k).ok());
        match k.filter(|k| *k < realized.len()) {
            Some(k) => self.spool.member(&realized, k),
            None => Err(Error::select(
                Kind::Index,
                format!("No patch is row {row}."),
            )),
        }
    }

    fn restates(&self) -> Option<&Spool> {
        Some(&self.spool)
    }
}

/// How many of a row's labels a text matches, fewest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Fit {
    None,
    Some,
    All,
}

impl Fit {
    fn of(matched: &[bool]) -> Fit {
        match (matched.iter().any(|&m| m), matched.iter().all(|&m| m)) {
            (false, _) => Fit::None,
            (true, true) => Fit::All,
            (true, false) => Fit::Some,
        }
    }
}

/// A name for a restatement's or a plan's rows that no other in the
/// process has.
pub(crate) fn token() -> String {
    static RESTATED: AtomicU64 = AtomicU64::new(0);
    format!("{:016x}", RESTATED.fetch_add(1, Ordering::Relaxed))
}

impl Spool {
    /// A spool of these patches, in this order, each once: a patch given
    /// again, or a clone of one given, is the member it already is, as
    /// dascore's spool holds an instance once. Each row's path names its
    /// patch's instance, the same in every spool.
    pub fn new(patches: impl IntoIterator<Item = Patch>) -> Result<Spool> {
        Spool::holding(patches, |patches| Arc::new(patches))
    }

    /// `new`'s spool, its patches held by the source `of` makes of them.
    fn holding(
        patches: impl IntoIterator<Item = Patch>,
        of: impl FnOnce(Patches) -> Arc<dyn Source>,
    ) -> Result<Spool> {
        let mut seen = HashSet::new();
        let patches: Vec<Patch> = (patches.into_iter())
            .filter(|p| seen.insert(p.instance()))
            .collect();
        let paths: Vec<String> = (patches.iter())
            .map(|p| format!("{SCHEME}{}", p.instance()))
            .collect();
        let paths: Vec<&str> = paths.iter().map(String::as_str).collect();
        let rows = memory::rows(&patches, &paths)?;
        Ok(Spool::based(of(Patches(patches)), rows))
    }

    /// The spool with its contents brought up to date, as dascore's
    /// `Spool.update` gives it: a directory spool's index updated, the files
    /// new or changed since it was last updated scanned and those gone
    /// dropped (an unchanged directory is walked and no file read), and a
    /// spool of patches as it is. Its files are read under the decode it was
    /// opened under, so an index another update has scanned again under
    /// another since is refused (`Error::Decode`); open the directory again
    /// to read it as it is now. Where the index cannot be written, as in a
    /// directory that cannot, the update's refusal is given. Only a root
    /// spool updates: one made from another, by a selection, a merge or
    /// `update_attrs`, is refused as dascore refuses it
    /// (`Kind::InvalidSpool`); update the spool it was made from and make
    /// it again.
    pub fn update(&self) -> Result<Spool> {
        let spec = &self.0.view.spec;
        let composed = !spec.preds.is_empty()
            || !spec.log.is_empty()
            || spec.order.is_some()
            || spec.ids.is_some();
        if composed || !self.0.steps.is_empty() || !self.0.source.root() {
            return Err(CoreError::text(Kind::InvalidSpool, DERIVED).into());
        }
        #[cfg(feature = "index")]
        if let Some(updated) = self.0.source.updated() {
            return Ok(updated?.on(self.1));
        }
        Ok(self.clone())
    }

    /// A spool of these rows, each standing for `source`'s patch of it.
    fn based(source: Arc<dyn Source>, rows: Relation) -> Spool {
        let inner = Inner {
            source,
            view: View::new(Arc::new(Memory::of(rows)), Spec::default()),
            steps: vec![],
        };
        Spool(Arc::new(inner), None)
    }

    /// This spool handing out its patches on `backend` (`Spool.set_backend`),
    /// where one just made gives each on its own. What is made of it, by a
    /// selection, a merge or an update, is on the same backend. On
    /// `Backend::Lazy` a patch's methods wait until its samples are first
    /// used, so a step over every member of a spool computes none, and each
    /// is computed, and let go, as a loop reaches it.
    ///
    /// ```
    /// # use dasrust::{Attrs, Data, Patch, manager, range};
    /// use dasrust::{Backend, Spool};
    /// # let coords = manager(&["x"], vec![("x", None, range(0, 1, 3, None)?)])?;
    /// # let data = Data::from_vec(vec![1.0, 2.0, 3.0], vec![3])?;
    /// # let patches = [Patch::new(data, coords, Attrs::new())?];
    ///
    /// let spool = Spool::new(patches)?.set_backend(Backend::Lazy);
    /// let demeaned = spool.get(0)?.demean("x")?;
    /// assert!(demeaned.is_pending());
    /// assert_eq!(demeaned.view::<f64>()?[[0]], -1.0);
    /// # Ok::<(), dasrust::Error>(())
    /// ```
    pub fn set_backend(&self, backend: Backend) -> Spool {
        self.clone().on(Some(backend))
    }

    /// This spool handing out its patches as another does.
    fn on(self, backend: Option<Backend>) -> Spool {
        Spool(self.0, backend)
    }

    /// The backend the spool hands out its patches on, None where it hands
    /// each out on its own.
    pub fn backend(&self) -> Option<Backend> {
        self.1
    }

    /// How many members the spool holds.
    pub fn len(&self) -> Result<usize> {
        self.runs()?;
        Ok(self.0.view.len()?)
    }

    pub fn is_empty(&self) -> Result<bool> {
        Ok(self.len()? == 0)
    }

    /// The member at `index`, its data still lazy where its patch's is;
    /// `Kind::MissingPatch` where none is: with dascore's message where a
    /// selection left it no sample its row could not tell of (a file of
    /// times of no step whose gap the selection falls in), as dascore's
    /// `spool[i]` raises, and naming the file and the patch where its file,
    /// rewritten in its format since its index was updated, no longer holds
    /// it. What else a directory's changed files give is with `Spool::open`.
    ///
    /// A spool keeps nothing that a member reads, joins or computes: the
    /// patch does, and the next `get` gives one that does it again. Keep the
    /// patch to use it twice, or make a spool of `load_all`'s patches to keep
    /// them all. A member in memory when the spool was made shares its
    /// samples.
    pub fn get(&self, index: usize) -> Result<Patch> {
        let rows = self.realized()?;
        if index >= rows.len() {
            let message = format!("index of [{index}] is out of bounds for spool.");
            return Err(Error::select(Kind::Index, message));
        }
        self.member(&rows, index)
    }

    /// The members in order, each made as it is reached. The spool keeps
    /// nothing that they read, join or compute, as with `get`: a second loop
    /// does it again, unless it is over a spool of `load_all`'s patches. A
    /// member that a selection leaves no sample of is skipped, as dascore's
    /// iteration skips it, but with no warning, where dascore warns "Skipping
    /// patch at index k (see #583)": the members given may be fewer than
    /// `len`. A file that no longer holds its patch is an error.
    pub fn iter(&self) -> impl Iterator<Item = Result<Patch>> + '_ {
        let (rows, failed) = match self.realized() {
            Ok(rows) => (Some(rows), None),
            Err(e) => (None, Some(e)),
        };
        let count = rows.as_ref().map_or(0, |r| r.len());
        let members = (0..count)
            .map(move |i| self.member(rows.as_ref().expect("realized"), i))
            .filter(|made| !matches!(made, Err(e) if read_empty(e)));
        failed.map(Err).into_iter().chain(members)
    }

    /// Every member, its data read, in order, skipping those `iter` skips:
    /// on the engine's threads where there are some, a member a task.
    /// Members enough to keep every thread busy each fill on their own
    /// thread alone, so the pool holds a member's samples a thread rather
    /// than starting others' while one waits on its parts.
    pub fn load_all(&self) -> Result<Vec<Patch>> {
        let rows = self.realized()?;
        let alone = rows.len() >= pool::threads();
        let loaded = pool::each(rows.len(), |k| {
            let member = || self.member(&rows, k);
            match alone {
                true => pool::alone(|| member()?.load()),
                false => match member()? {
                    waiting if waiting.is_pending() => Ok(waiting),
                    member => member.load(),
                },
            }
        });
        (loaded.into_iter())
            .filter(|made| !matches!(made, Err(e) if read_empty(e)))
            // few that wait for a step: one after another, each on all threads
            .map(|made| made?.load())
            .collect()
    }

    /// The spool of the members merged along `dim` under dascore's defaults:
    /// `merge_with(dim, &Merge::default())`.
    ///
    /// Where patches overlap, the samples of the one that starts later are
    /// left out, also where they lie between the first one's labels.
    pub fn merge(&self, dim: &str) -> Result<Spool> {
        self.merge_with(dim, &Merge::default())
    }

    /// The spool of the members merged along `dim` by these options
    /// (`Spool.chunk(dim=None, ...)`): an output each stretch of members that
    /// touch or overlap along it, of one kind and with equal other
    /// coordinates, in the order of their first labels; with a
    /// `Merge::length`, one each window of a stretch, its last and shorter
    /// one with `keep_partial` alone, the next stretch's windows from its
    /// first sample. Members of one kind merge as they do alone, whatever
    /// others the spool holds. It plans over the rows the view
    /// presents under its selections, as dascore's spool plans over its
    /// frame, those a selection emptied left out, and refuses here what
    /// dascore refuses when planning.
    ///
    /// Along `time`, patches whose steps differ by less than 5 % are joined
    /// on their mean step, and labels can move by many samples.
    /// `Merge::max_drift` limits that.
    ///
    /// Where patches overlap, the samples of the one that starts first are
    /// kept and the later one's are left out, also where they lie between
    /// the first one's labels.
    ///
    /// Each output is assembled when a read of the merged spool reaches it, and refused there where its members
    /// cannot merge, as dascore assembles one; its samples are read only
    /// when viewed or loaded. What needs units converted or dtypes promoted
    /// is declined as `Error::Unmerged`, and an option set to what only
    /// dascore merges by as `Error::NeedsDascore` (`docs/design/rust-api.md`,
    /// §2.7).
    pub fn merge_with(&self, dim: &str, options: &Merge) -> Result<Spool> {
        let (merged, rows) = crate::merge::merged(self, dim, options)?;
        Ok(Spool::based(Arc::new(merged), rows).on(self.1))
    }

    /// The spool of the members joined end to end along `dim`
    /// (`Spool.concatenate`), an output each kind of them with equal other
    /// dimensions, or as many as `Concatenate::count` allows: stations over
    /// the same times, along `seed_id`, in one patch. They join in the order
    /// of the dimension's labels, or, of text, in the spool's, whatever lies
    /// between them. Members of several dtypes are promoted as numpy
    /// promotes them. A dimension that no member has, and data or labels in
    /// several units, are declined (`Error::NeedsDascore`,
    /// `Error::Unmerged`). As a merge's, each output is assembled when a read
    /// reaches it, and its samples are read when viewed or loaded.
    ///
    /// A station with no member over some times is missing from their patch,
    /// so the place of a trace along `seed_id` does not say whose it is: read
    /// its label. Windows of stations with gaps lie over the same times if
    /// they were cut with `Merge::align`.
    pub fn concatenate(&self, dim: &str, options: &Concatenate) -> Result<Spool> {
        let (joined, rows) = crate::merge::concatenated(self, dim, options)?;
        Ok(Spool::based(Arc::new(joined), rows).on(self.1))
    }

    /// The spool of the members these queries select (`Spool.select`): a
    /// name an attr of some patch selects its values, else a coordinate's
    /// selects its range, as dascore resolves bare names. Attrs take text
    /// (equal, one of, a glob), a value of any kind, or a range of numbers
    /// or times; coordinates take a range, which trims each member to it,
    /// and text coordinates text, which keeps the members holding a label
    /// it matches, each trimmed to those labels (dascore#1833). Where nothing
    /// matches, the spool is empty. A name that no patch holds is refused,
    /// but an empty spool gives an empty spool, whatever is asked.
    pub fn select(&self, queries: &[(&str, Query)]) -> Result<Spool> {
        self.unless_empty(self.by_labels(queries))
    }

    /// The spool of the samples these select of each member
    /// (`Spool.select(samples=True)`), counted in each member as
    /// `Patch::iselect` counts them; a coordinate's names only. Refused as
    /// `select` refuses, and of an empty spool an empty spool.
    pub fn iselect(&self, queries: &[(&str, Samples)]) -> Result<Spool> {
        self.unless_empty(self.by_samples(queries))
    }

    /// What was selected of this spool, or where that was refused of an
    /// empty one, which holds no names to judge a query by, the spool as it
    /// is.
    fn unless_empty(&self, selected: Result<Spool>) -> Result<Spool> {
        match selected {
            Err(_) if self.is_empty().unwrap_or(false) => Ok(self.clone()),
            selected => selected,
        }
    }

    fn by_labels(&self, queries: &[(&str, Query)]) -> Result<Spool> {
        let meta = self.0.view.base.meta()?;
        let spool = self.resolving(&query::bounded(&meta, queries, query::bounds))?;
        let meta = spool.0.view.base.meta()?;
        let held = spool.held()?;
        let mut narrowing = query::values(&meta, held.as_ref().unwrap_or(&meta), queries)?;
        let labels = std::mem::take(&mut narrowing.labels);
        let spool = spool.narrowed(narrowing);
        match labels.is_empty() {
            true => Ok(spool),
            false => spool.labelled(&labels),
        }
    }

    /// This spool's members holding a label each text asked of a text
    /// coordinate matches, in order: where every label a row holds
    /// matches, its row kept; where some do, every member made and trimmed
    /// to them, a spool of the members as they are. A row whose labels its
    /// envelope states as one (one label, or several alike) is judged by
    /// it, another by its member's labels, so the length is exact.
    fn labelled(&self, asked: &[(Arc<str>, Query)]) -> Result<Spool> {
        let rows = self.realized()?;
        let ids = rows.rows.patch_row.values();
        // each text's labels, and the text columns of its coordinate
        let tests: Vec<(&str, Patterns, Vec<&CoordCol>)> = (asked.iter())
            .map(|(name, query)| {
                let labels = Patterns::of(query).expect("text was asked");
                let cols = rows.coords_named(name).filter(|c| c.family == Family::Str);
                (&**name, labels, cols.collect())
            })
            .collect();
        let (mut kept, mut members, mut trimmed) = (vec![], vec![], false);
        let mut texts = Texts::of(self, &rows, &[]);
        for i in 0..rows.len() {
            let mut fit = Fit::All;
            for (name, labels, cols) in &tests {
                fit = fit.min(match texts.get((name, cols), i)? {
                    Held::None | Held::Numbers => Fit::None,
                    Held::One(label) => Fit::of(&[labels.matches(label)]),
                    Held::Text(text) => Fit::of(&labels.mask(&text.coord)),
                });
            }
            if fit != Fit::None {
                trimmed |= fit == Fit::Some;
                kept.push((i, fit));
                members.push(texts.taken(i));
            }
        }
        if !trimmed {
            // the rows fixed anew, which `narrowed` would not refilter
            let mut spec = self.0.view.spec.clone();
            spec.ids = Some(Arc::new(kept.iter().map(|&(i, _)| ids[i]).collect()));
            return Ok(self.over(self.0.view.with(spec), self.0.steps.clone()));
        }
        let queries: Vec<(&str, Query)> = (asked.iter())
            .map(|(name, query)| (&**name, query.clone()))
            .collect();
        let (mut patches, mut paths) = (vec![], vec![]);
        for ((i, fit), member) in kept.into_iter().zip(members) {
            let member = match member {
                Some(made) => made,
                None => self.member(&rows, i)?,
            };
            let patch = member.select(&queries)?;
            // texts each matching some labels of one dimension, none alike,
            // keep none, as they do one select after another
            if fit == Fit::Some && emptied(&patch, asked) {
                continue;
            }
            patches.push(patch);
            paths.push(rows.rows.source_path.value(i));
        }
        let rows = memory::rows(&patches, &paths)?;
        Ok(Spool::based(Arc::new(Patches(patches)), rows).on(self.1))
    }

    /// This spool over another view of its patches, their members taking
    /// `steps`.
    fn over(&self, view: View, steps: Vec<Step>) -> Spool {
        let source = self.0.source.clone();
        Spool(
            Arc::new(Inner {
                source,
                view,
                steps,
            }),
            self.1,
        )
    }

    /// The coordinate variants the rows a selection kept hold, where one
    /// has narrowed the base: the rows its replay keeps, as members.
    fn held(&self) -> Result<Option<Meta>> {
        let spec = &self.0.view.spec;
        if spec.preds.is_empty() && spec.log.is_empty() && spec.ids.is_none() {
            return Ok(None);
        }
        Ok(Some(meta_of(&*self.realized()?)))
    }

    fn by_samples(&self, queries: &[(&str, Samples)]) -> Result<Spool> {
        let meta = self.0.view.base.meta()?;
        let bounded = query::bounded(&meta, queries, |s| *s != Samples::Range(None, None));
        let spool = self.resolving(&bounded)?;
        let meta = spool.0.view.base.meta()?;
        Ok(spool.narrowed(query::samples(&meta, queries)?))
    }

    /// This spool, or where a selection bounds a rider some row states of
    /// unknown range, as a cut leaves one its replay cannot place on the
    /// rider's labels, its rows restated, each such rider's labels read
    /// from the members (`_resolving`, `load_coords`): a spool of the
    /// members as they are, with no selection left to apply.
    fn resolving(&self, bounded: &[&str]) -> Result<Spool> {
        let cut = !self.0.steps.is_empty() || self.0.source.restates().is_some();
        if !cut || bounded.is_empty() {
            return Ok(self.clone());
        }
        // which names ride is the base's to say, before any row is read
        let riders = self.0.view.base.associated()?;
        let bounded: Vec<&str> = (bounded.iter().copied())
            .filter(|n| riders.iter().any(|r| &**r == *n))
            .collect();
        if bounded.is_empty() {
            return Ok(self.clone());
        }
        let rows = self.realized()?;
        let mut members: HashMap<usize, Patch> = HashMap::new();
        let mut snapped: HashMap<(usize, Arc<str>), Def> = HashMap::new();
        for name in &bounded {
            let unknown = rows.unknown(name);
            for i in (0..rows.len()).filter(|&i| unknown[i]) {
                let member = match members.entry(i) {
                    Entry::Occupied(made) => made.into_mut(),
                    Entry::Vacant(new) => new.insert(self.member(&rows, i)?),
                };
                let def = match member.coords().entry(name).map(|e| &e.coord) {
                    Some(Coord::Numeric(c)) => Def::of_numeric(c, MAX_INDEX_RUNS)?,
                    Some(Coord::Text(t)) => Def::of_text(t),
                    None => continue,
                };
                snapped.insert((i, Arc::from(*name)), def);
            }
        }
        if snapped.is_empty() {
            return Ok(self.clone());
        }
        if let Some((first, (log, steps))) = self.beside(&rows, &bounded) {
            let out = first.resolving(&bounded)?;
            let mut spec = out.0.view.spec.clone();
            spec.log.extend(log);
            let steps = [&out.0.steps[..], &steps[..]].concat();
            return Ok(out.over(out.0.view.narrowed(spec), steps));
        }
        let view = &self.0.view;
        let trimmed = trimmed_by(&view.spec.log, &rows);
        let cands = view.ordered()?;
        let restated = identity(
            &rows,
            &cands,
            &trimmed,
            &token(),
            &snapped,
            &Default::default(),
        );
        let source = Restated {
            spool: self.clone(),
        };
        Ok(Spool::based(Arc::new(source), restated).on(self.1))
    }

    /// This spool without the selections beside what stating `names` reads,
    /// and those (`_selections_beside`): the rows restated state no gap a
    /// selection leaves, so one on another dimension is made on them instead.
    /// None where there is none.
    fn beside(&self, rows: &Relation, names: &[&str]) -> Option<(Spool, Taken)> {
        let spec = &self.0.view.spec;
        let names: Vec<Arc<str>> = names.iter().map(|n| Arc::from(*n)).collect();
        let read = dimensions(rows, &names, &spec.log);
        let (mut first, mut later): (Taken, Taken) = Default::default();
        for (selection, step) in spec.log.iter().zip(&self.0.steps) {
            let waits = |k: &usize| dims_of(rows, &selection.coords[*k].0).is_disjoint(&read);
            let (after, before): (Vec<usize>, Vec<usize>) =
                (0..selection.coords.len()).partition(waits);
            for (at, to) in [(before, &mut first), (after, &mut later)] {
                if !at.is_empty() {
                    to.0.push(selection.only(&at));
                    to.1.push(step.only(&at));
                }
            }
        }
        if later.0.is_empty() {
            return None;
        }
        let spec = Spec {
            preds: spec.preds.clone(),
            log: first.0,
            order: None,
            ids: Some(Arc::new(rows.rows.patch_row.values().to_vec())),
        };
        Some((self.over(self.0.view.with(spec), first.1), later))
    }

    fn narrowed(&self, narrowing: Narrowing) -> Spool {
        let mut spec = self.0.view.spec.clone();
        spec.preds.extend(narrowing.preds);
        let mut steps = self.0.steps.clone();
        if let Some((selection, step)) = narrowing.logged {
            spec.log.push(selection);
            steps.push(step);
        }
        self.over(self.0.view.narrowed(spec), steps)
    }

    /// The rows the view presents, the runs its ranges clip to given first.
    fn realized(&self) -> Result<Arc<Relation>> {
        self.runs()?;
        Ok(self.0.view.realized()?)
    }

    /// This spool's rows, their members taking `then`'s selections after
    /// this spool's own, as a collapsed merge's members take the view's.
    pub(crate) fn taking(&self, then: &Spool) -> Spool {
        let steps = [&self.0.steps[..], &then.0.steps[..]].concat();
        self.over(self.0.view.narrowed(self.0.view.spec.clone()), steps)
    }

    /// The member of a row, `rows`' at `i`: its patch, each selection
    /// applied in turn, and what its row states over it.
    pub(crate) fn member(&self, rows: &Relation, i: usize) -> Result<Patch> {
        let inner = &self.0;
        (inner.source).member(rows, i, (&inner.view, &inner.steps), self.1, None)
    }

    /// Whether a member's read may be told a range along `dim`.
    pub(crate) fn told(&self, dim: &str) -> Result<bool> {
        let view = &self.0.view;
        Ok(over::enveloped(view, &view.spec.log, dim)?)
    }

    /// `member`, a collapsed plan's member cut to its trims as the plan
    /// reads it.
    pub(crate) fn member_cut(&self, rows: &Relation, i: usize, cut: &[Trim]) -> Result<Patch> {
        let inner = &self.0;
        (inner.source).member(rows, i, (&inner.view, &inner.steps), self.1, Some(cut))
    }

    /// Give the view, once, the runs a range clips rows to whose
    /// coordinates hold more runs than the index stores, read from their
    /// patches (`_clipped_to_runs`).
    fn runs(&self) -> Result<()> {
        let view = &self.0.view;
        if view.runs_known() {
            return Ok(());
        }
        let wanted = view.unstored_runs()?;
        let mut runs = SourceRuns::new();
        if !wanted.is_empty() {
            let matched = view.matched()?;
            for (name, at) in wanted {
                let mut found = HashMap::new();
                for i in at {
                    let patch = self.0.source.patch(&matched, i)?;
                    if let Some(Coord::Numeric(c)) = patch.coords().entry(&name).map(|e| &e.coord) {
                        found.insert(i, Def::of_numeric(c, usize::MAX)?.runs);
                    }
                }
                runs.insert(name, found);
            }
        }
        view.give_runs(runs);
        Ok(())
    }
}

impl std::fmt::Debug for Spool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Spool").finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Attrs, Data, manager, range};

    fn patch(start: i64) -> Patch {
        let coords = manager(&["x"], vec![("x", None, range(start, 1, 3, None).unwrap())]);
        let data = Data::from_vec(vec![0f32; 3], vec![3]).unwrap();
        Patch::new(data, coords.unwrap(), Attrs::new()).unwrap()
    }

    fn paths(spool: &Spool) -> Vec<String> {
        let rows = spool.realized().unwrap();
        (rows.rows.source_path.iter())
            .map(|p| p.unwrap().to_string())
            .collect()
    }

    #[test]
    fn a_row_is_named_by_its_patch_in_every_spool() {
        let (a, b) = (patch(0), patch(0));
        let first = paths(&Spool::new([a.clone(), b.clone()]).unwrap());
        let second = paths(&Spool::new([b.clone(), patch(5)]).unwrap());
        assert_eq!(first[1], second[0]);
        assert_ne!(first[0], first[1]);
        assert_ne!(second[1], first[0]);
        assert!(first.iter().all(|p| p.starts_with(SCHEME)));
    }
}
