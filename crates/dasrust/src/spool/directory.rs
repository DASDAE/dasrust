//! Directory spools: the patches of a directory's files, on the index
//! dasrust's Python keeps of it (`crate::index`), read as it stands and
//! brought up to date by `update`. Its rows are the catalog's base, so a
//! directory spool selects as a memory spool does; a member is its row's
//! file read again.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use dasrust_core::assemble::Trim;
use dasrust_core::catalog::replay::hints::{self, Hint, Hints};
use dasrust_core::catalog::view::{Spec, View};
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::error::{Error as CoreError, Kind};
use dasrust_core::relation::Relation;
use dasrust_core::relation::defs::Bound;
use dasrust_core::values::num::Num;

use super::query::Step;
use super::{Inner, Source, Spool};
use crate::data::Backend;
use crate::error::Result;
use crate::index::{Held, Indexed, Open, Skipped, default_map_dir};
use crate::patch::Patch;
use crate::select::{End, Query, Range, Samples};

impl Source for Indexed {
    fn patch(&self, rows: &Relation, i: usize) -> Result<Patch> {
        Indexed::patch(self, &Held::of(rows, i), Some((rows, i)))
    }

    /// A directory row's member as dasrust's Python makes it
    /// (`PatchCatalog.resolve_row`): its file read, the hive pairs its path
    /// states over its attrs, cut to the spool's read hints (but a patch
    /// found by its position, read whole), then each selection applied in
    /// turn, a sample range the hints restated as the labels it picks. The
    /// pairs name its data, and a cut is a window of the data so named.
    fn member(
        &self,
        rows: &Relation,
        i: usize,
        (view, steps): (&View, &[Step]),
        backend: Option<Backend>,
        cut: Option<&[Trim]>,
    ) -> Result<Patch> {
        let held = Held::of(rows, i);
        let whole = view.matched()?;
        let row = untrimmed(&whole, rows, i, &self.last).map(|i| (&*whole, i));
        let read = Indexed::stated(self, &held, Indexed::patch(self, &held, row)?)?.on(backend);
        let found = match cut {
            Some(_) => Hints::default(),
            None => hints::hints(&view.spec.log, rows, i, view.tells_envelopes()?),
        };
        let hinted: Vec<(&str, Range)> = match cut {
            Some(cut) => (cut.iter()).map(|t| (t.dim.as_str(), trimmed(t))).collect(),
            None => (found.trim.iter())
                .filter_map(|(name, hint)| {
                    let range = match *hint {
                        Hint::Given(s) => given(&steps[s], name)?,
                        Hint::Restated(s) => picked(&found.restated[s], name)?,
                    };
                    Some((&**name, range))
                })
                .collect(),
        };
        let trim: Vec<(&str, Query)> = match held.positional() {
            true => vec![],
            false => (hinted.into_iter())
                .filter(|(name, _)| read.coords().entry(name).is_some())
                .map(|(name, range)| (name, Query::Range(range)))
                .collect(),
        };
        let cut = match trim.is_empty() {
            true => read,
            false => read.select(&trim)?,
        };
        // a read its hints cut to nothing is missing, as the bindings' is
        if !trim.is_empty() && cut.shape().contains(&0) {
            return Err(CoreError::text(Kind::MissingPatch, super::EMPTIED).into());
        }
        let mut patch = cut;
        for (s, step) in steps.iter().enumerate() {
            let restated = found.restated.get(s).filter(|r| !r.is_empty());
            let (Some(restated), Step::Samples(samples)) = (restated, step) else {
                patch = step.apply(&patch)?;
                continue;
            };
            let values: Vec<(Arc<str>, Range)> = (restated.iter())
                .filter_map(|(name, _)| Some((name.clone(), picked(restated, name)?)))
                .collect();
            patch = Step::Values(values).apply(&patch)?;
            let rest: Vec<(Arc<str>, Samples)> = (samples.iter())
                .filter(|(name, _)| !restated.iter().any(|(r, _)| r == name))
                .cloned()
                .collect();
            if !rest.is_empty() {
                patch = Step::Samples(rest).apply(&patch)?;
            }
        }
        Ok(patch)
    }

    fn skipped(&self) -> Result<Vec<Skipped>> {
        Indexed::skipped(self)
    }

    fn scanned(&self) -> usize {
        Indexed::scanned(self)
    }

    fn root(&self) -> bool {
        true
    }

    fn updated(&self) -> Option<Result<Spool>> {
        Some(Indexed::update(self).and_then(Spool::indexed))
    }
}

/// The row of `whole`, a view's rows before its selections, that `rows`'
/// row `i` was made of. A view keeps the order of the rows it keeps, so it
/// is first looked for from there on, or from the `last` one found.
fn untrimmed(whole: &Relation, rows: &Relation, i: usize, last: &AtomicUsize) -> Option<usize> {
    let (row, ids) = (rows.rows.patch_row.value(i), whole.rows.patch_row.values());
    let from = i.max(last.load(Relaxed)).min(ids.len());
    let at = match ids[from..].iter().position(|&id| id == row) {
        Some(at) => from + at,
        None => ids.iter().position(|&id| id == row)?,
    };
    last.store(at, Relaxed);
    Some(at)
}

/// A trim's range: a time or a duration for ticks, a float for a number.
fn trimmed(trim: &Trim) -> Range {
    let end = |bound: &Option<Bound>| match bound {
        None => End::Open,
        Some(Bound::Num(x)) => End::Float(*x),
        Some(Bound::Ticks(t)) if trim.time == Some(true) => End::Time(*t),
        Some(Bound::Ticks(t)) => End::Duration(*t),
        Some(Bound::Str(_)) => End::Open,
    };
    Range::new(end(&trim.lo), end(&trim.hi))
}

/// The range a selection gave a coordinate.
fn given(step: &Step, name: &str) -> Option<Range> {
    match step {
        Step::Values(ranges) => (ranges.iter())
            .find(|(n, _)| &**n == name)
            .map(|(_, range)| *range),
        Step::Samples(_) => None,
    }
}

/// The values from the first label a restated sample range picks of a
/// coordinate to its last.
fn picked(restated: &[(Arc<str>, Arc<NumericCoord>)], name: &str) -> Option<Range> {
    let (_, coord) = restated.iter().find(|(n, _)| &**n == name)?;
    let end = |x: Num| match x {
        Num::Time(_, ty) if ty.delta => x.ns_ticks().map(End::Duration),
        Num::Time(..) => x.ns_ticks().map(End::Time),
        Num::Float(..) | Num::PyFloat(_) => Some(End::Float(x.as_f64())),
        other => other.ns_ticks().map(End::Int),
    };
    Some(Range::new(end(coord.min().ok()?)?, end(coord.max().ok()?)?))
}

impl Spool {
    /// A spool of the patches of every file under `dir` a native kernel
    /// reads, as `dascore.spool(dir)` gives them: the directory's index,
    /// which dascore keeps in `dir` or under its index map, as it stands, no
    /// file read and the directory not walked. One of an older version is
    /// built again first, or where `dir` cannot be written is as none. Where no
    /// update has finished building the index, as where there is none yet,
    /// it is built first, every file scanned, in the map where `dir` cannot
    /// be written, as dasrust's Python builds it when a spool's rows are
    /// first read.
    /// `update` brings it up to date.
    ///
    /// The index's rows are read once, here, and held: the spool and all
    /// that is made of it, as its selections, give the patches it was opened
    /// with, whatever an update by another spool or another process writes to
    /// the index meanwhile.
    ///
    /// A member is made from its index row, its file opened when its samples
    /// are used. The index does not keep text labels, nor numbers on no grid,
    /// only what tells them apart, and the first file of a kind (a format,
    /// its attrs and its coordinates) says what its rows leave out. So of
    /// files of several patches, as many are opened as there are distinct
    /// sets of labels; of files of one patch each, one more for each kind.
    /// That holds too for a directory moved, or mounted elsewhere, since it
    /// was indexed.
    ///
    /// A file changed since it was indexed is refused where its samples are
    /// used, or its member is asked for, with an error that names `update()`.
    /// The members of DASDAE, TDMS, GDR, SEG-Y and simple HDF5 files, and of
    /// those in hive folders, are read from their files when asked for, as the files are
    /// then: the error is the read's (`Error::Unsupported`,
    /// `Error::Undecided` or `Error::Declined` where no kernel reads it),
    /// `Error::Declined` too where the file is of another format now or holds
    /// several patches for the member's one, or `Kind::MissingPatch` where it
    /// no longer holds the member's patch. One that is gone is `Error::Io`.
    ///
    /// `skipped` lists the files that give no member. Its files are read
    /// under the decode the index records, or dascore's defaults where there
    /// is none, and the index map is dascore's default:
    /// `open_with(dir, &Open::default())`. Needs the `index` feature, which
    /// is not a default (`features = ["index"]`).
    pub fn open(dir: impl AsRef<Path>) -> Result<Spool> {
        Spool::open_with(dir, &Open::default())
    }

    /// `open`, as `how` says: the decode its files are read under, which an
    /// index made under another refuses (`Error::Decode`); the folder of
    /// dascore's index map (its `directory_index_map_dir`), which dasrust's
    /// Python shares where its config names the same folder; and the index's
    /// own file, as for a shared archive that cannot be written:
    ///
    /// ```no_run
    /// use dasrust::{Open, Spool};
    ///
    /// let how = Open::default().index_path("archive.sqlite3");
    /// let spool = Spool::open_with("/data/archive", &how)?;
    /// # Ok::<(), dasrust::Error>(())
    /// ```
    pub fn open_with(dir: impl AsRef<Path>, how: &Open) -> Result<Spool> {
        let mut how = how.clone();
        how.map_dir = how.map_dir.or_else(default_map_dir);
        Spool::indexed(Indexed::open(dir.as_ref(), &how)?)
    }

    /// The root spool of an index's rows as they stand.
    fn indexed(mut indexed: Indexed) -> Result<Spool> {
        let view = View::new(Arc::new(indexed.rows()?), Spec::default());
        let inner = Inner {
            source: Arc::new(indexed),
            view,
            steps: vec![],
        };
        Ok(Spool(Arc::new(inner), None))
    }

    /// The files under a directory spool's directory that give it no
    /// member, and why: the folders the walk of the update that built or
    /// updated it could not list, where one ran, then, by path, the files no
    /// native kernel read and those dascore indexed as a format none reads;
    /// and those that update read and left a part of out (`partly`), as a
    /// miniSEED file's records at 0 Hz or in an encoding that is not read.
    /// They are those of the index as it is when first asked, not as it was
    /// opened. A memory spool has none.
    pub fn skipped(&self) -> Result<Vec<Skipped>> {
        self.0.source.skipped()
    }

    /// How many files the update that built or updated a directory spool's
    /// index scanned: none where it was opened as it stood.
    #[doc(hidden)]
    pub fn scanned(&self) -> usize {
        self.0.source.scanned()
    }
}
