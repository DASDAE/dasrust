//! A view over a base: predicates, the selection log, an order and a fixed
//! membership, realized on demand and cached.
//!
//! Realization: candidates (SQL for a directory, else the whole base) the
//! predicates keep on the stored envelopes, then order, then membership,
//! then the patterns' matches, then the log replayed onto each row. The
//! presented frame's dtypes are decided on the candidates before the
//! patterns, as dascore pivots its frame before applying a regex.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use arrow_array::Array;

use crate::catalog::names::sanitize;
use crate::catalog::order::{Order, Variants, sorted};
use crate::catalog::pred::{Pred, mask, patterns};
use crate::catalog::replay::{Choices, Sel, Selection, SourceRuns, continued, replay};
use crate::error::Result;
use crate::pool::locked;
use crate::relation::defs::Bound;
use crate::relation::unread_runs;
use crate::relation::{Family, Relation};

/// One `attr_meta` row.
#[derive(Clone, Debug, PartialEq)]
pub struct AttrMeta {
    pub name: Arc<str>,
    pub kind: Arc<str>,
    pub column: Arc<str>,
    pub units: Option<Arc<str>>,
}

/// One distinct coordinate variant: name, kind, units and relativity.
#[derive(Clone, Debug, PartialEq)]
pub struct CoordMeta {
    pub name: Arc<str>,
    pub kind: Arc<str>,
    pub units: Option<Arc<str>>,
    pub relative: Option<bool>,
    pub dtype: Option<Arc<str>>,
}

/// What a base holds: each attr's kinds and units, each coordinate's
/// variants, as the index's `attr_meta` and `coord_variants` state them.
#[derive(Clone, Debug, Default)]
pub struct Meta {
    pub attrs: Vec<AttrMeta>,
    pub coords: Vec<CoordMeta>,
}

/// Where a view's rows come from.
pub trait Base: Send + Sync {
    /// The attrs and coordinate variants the base holds.
    fn meta(&self) -> Result<Meta>;
    /// The rows every predicate keeps, untrimmed, among `ids` where given.
    fn candidates(&self, preds: &[Pred], ids: Option<&[i64]>) -> Result<Relation>;
    /// How many rows `candidates` would give.
    fn count(&self, preds: &[Pred], ids: Option<&[i64]>) -> Result<usize> {
        Ok(self.candidates(preds, ids)?.len())
    }
    /// What a sort needs to know of the base's coordinates.
    fn variants(&self) -> Result<Variants>;
    /// The order rows present in when no sort is given.
    fn default_order(&self) -> Option<Order>;
    /// Whether some definition holds several runs.
    fn holds_runs(&self) -> Result<bool>;
    /// The candidates' ids in time order (absolute times by their start,
    /// then the rest; ties by the source's ordinal, then the row's id),
    /// read without their rows; None where the base cannot read them so.
    fn by_time(&self, _preds: &[Pred]) -> Result<Option<Vec<i64>>> {
        Ok(None)
    }
    /// The row at position `at` of every row in that order, read without
    /// the others; `Some(None)` past the last, None where the base cannot
    /// read it so.
    fn by_time_at(&self, _at: usize) -> Result<Option<Option<i64>>> {
        Ok(None)
    }
    /// The largest step a coordinate states in each of its units, a number
    /// and in ticks (`widest_steps`).
    fn widest_steps(&self, name: &str) -> Result<Vec<Widest>> {
        Ok(widest_of(&self.candidates(&[], None)?, name))
    }
    /// The coordinates some row holds on a dimension not their own
    /// (`associated_coord_names`).
    fn associated(&self) -> Result<Vec<Arc<str>>> {
        Ok(associated_of(&self.candidates(&[], None)?))
    }
    /// Whether the candidates are the rows of one relation the predicates
    /// keep, in an order the rows set alone: so more predicates keep the
    /// rows of fewer's that the added ones keep, in the same order.
    fn filters(&self) -> bool {
        false
    }
}

/// A coordinate's largest step in one of its units: as a number, and in
/// ticks.
pub type Widest = (Option<Arc<str>>, Option<f64>, Option<i64>);

/// `Base::widest_steps` over a relation's rows.
fn widest_of(rel: &Relation, name: &str) -> Vec<Widest> {
    let mut out: Vec<Widest> = vec![];
    for col in rel.coords_named(name) {
        for i in (0..rel.len()).filter(|&i| col.held(i)) {
            let units = col.units.is_valid(i).then(|| Arc::from(col.units.value(i)));
            let at = match out.iter().position(|w| w.0 == units) {
                Some(at) => at,
                None => {
                    out.push((units, None, None));
                    out.len() - 1
                }
            };
            match col.step.get(i) {
                Some(Bound::Num(x)) if !x.is_nan() => {
                    out[at].1 = Some(out[at].1.map_or(x.abs(), |w| w.max(x.abs())));
                }
                Some(Bound::Ticks(t)) => {
                    let t = t.saturating_abs();
                    out[at].2 = Some(out[at].2.map_or(t, |w| w.max(t)));
                }
                _ => {}
            }
        }
    }
    out
}

/// `Base::associated` over a relation's rows.
fn associated_of(rel: &Relation) -> Vec<Arc<str>> {
    let mut out: Vec<Arc<str>> = vec![];
    for col in &rel.coords {
        let rides = (0..rel.len()).any(|i| col.held(i) && col.dims.value(i) != &*col.name);
        if rides && !out.contains(&col.name) {
            out.push(col.name.clone());
        }
    }
    out
}

/// What a view composes.
#[derive(Clone, Default)]
pub struct Spec {
    pub preds: Vec<Pred>,
    pub log: Vec<Selection>,
    pub order: Option<Order>,
    /// A fixed membership, in presentation order.
    pub ids: Option<Arc<Vec<i64>>>,
}

impl Spec {
    /// Whether a selection keeps bounds relative to each row.
    pub fn has_relative(&self) -> bool {
        self.log.iter().any(|s| s.relative && !s.samples)
    }

    /// Whether counting needs the log replayed: patch-relative bounds, an
    /// absolute range after a sample or relative one.
    fn count_needs_rows(&self) -> bool {
        let mut local = false;
        for s in &self.log {
            if s.relative && !s.samples {
                return true;
            }
            if s.samples || s.relative {
                local = true;
            } else if local {
                return true;
            }
        }
        false
    }

    /// Whether some predicate is a pattern, whose candidates are a
    /// superset of its matches.
    fn has_patterns(&self) -> bool {
        use crate::catalog::pred::AttrTest;
        self.preds
            .iter()
            .any(|p| matches!(p, Pred::Attr(a) if matches!(a.test, AttrTest::Pattern(_))))
    }

    /// Whether a value range may land in a hole between runs.
    fn ranges(&self) -> bool {
        self.log.iter().any(|s| {
            !(s.samples || s.relative) && s.coords.iter().any(|(_, x)| matches!(x, Sel::Range(_)))
        })
    }
}

/// A view and its caches.
pub struct View {
    pub base: Arc<dyn Base>,
    pub spec: Spec,
    ordered: OnceLock<Arc<Relation>>,
    matched: OnceLock<Arc<Relation>>,
    realized: OnceLock<Arc<Relation>>,
    envelopes: OnceLock<bool>,
    kept: OnceLock<Option<Arc<Vec<i64>>>>,
    runs: OnceLock<SourceRuns>,
    chose: OnceLock<Option<Choices>>,
    /// The realized view it narrows, until its own rows are realized.
    parent: Mutex<Option<Parent>>,
}

/// What a narrowing view starts from (`View::narrowed`): how many of its
/// predicates and selections the view it narrows composes, that view's
/// candidates and rows, and what its replay decided.
struct Parent {
    preds: usize,
    log: usize,
    ordered: Arc<Relation>,
    realized: Arc<Relation>,
    chose: Choices,
}

impl View {
    pub fn new(base: Arc<dyn Base>, spec: Spec) -> View {
        View {
            base,
            spec,
            ordered: OnceLock::new(),
            matched: OnceLock::new(),
            realized: OnceLock::new(),
            envelopes: OnceLock::new(),
            kept: OnceLock::new(),
            runs: OnceLock::new(),
            chose: OnceLock::new(),
            parent: Mutex::new(None),
        }
    }

    /// Whether the runs a value range clips to are known: the index's, or
    /// those read from sources the index stores none of.
    pub fn runs_known(&self) -> bool {
        self.runs.get().is_some()
    }

    /// The matched rows a value range clips to runs the index stores
    /// none of, by name (`_clipped_to_runs`); a view of none gives none.
    pub fn unstored_runs(&self) -> Result<Vec<(Arc<str>, Vec<usize>)>> {
        let mut names: Vec<&Arc<str>> = vec![];
        for s in self.spec.log.iter().filter(|s| !(s.samples || s.relative)) {
            for (name, sel) in &s.coords {
                if matches!(sel, Sel::Range(_)) && !names.contains(&name) {
                    names.push(name);
                }
            }
        }
        if names.is_empty() {
            return Ok(vec![]);
        }
        let rel = self.matched()?;
        let found = names
            .into_iter()
            .map(|n| (n.clone(), unread_runs(&rel, n, false)));
        Ok(found.filter(|(_, rows)| !rows.is_empty()).collect())
    }

    /// Give the view the runs read from sources, before it is realized.
    pub fn give_runs(&self, runs: SourceRuns) {
        let _ = self.runs.set(runs);
    }

    /// A view of the same base composing another spec.
    pub fn with(&self, spec: Spec) -> View {
        View::new(self.base.clone(), spec)
    }

    /// A view of the same base narrowing this one: `spec` is this view's
    /// with predicates and selections added. Where the base filters and
    /// this view's rows are realized, it starts from them: its candidates
    /// are this view's the added predicates keep, and its rows this view's
    /// with the added selections replayed, where its replay would decide
    /// this view's names alike.
    pub fn narrowed(&self, spec: Spec) -> View {
        let out = self.with(spec);
        let (true, Some(ordered), Some(realized)) =
            (self.base.filters(), self.ordered.get(), self.realized.get())
        else {
            return out;
        };
        if let Ok(Some(chose)) = self.chose() {
            *locked(&out.parent) = Some(Parent {
                preds: self.spec.preds.len(),
                log: self.spec.log.len(),
                ordered: ordered.clone(),
                realized: realized.clone(),
                chose: chose.clone(),
            });
        }
        out
    }

    /// What a replay of the log over the matches decides; None where it
    /// carries more than each row (`Choices::of`).
    fn chose(&self) -> Result<Option<&Choices>> {
        if let Some(chose) = self.chose.get() {
            return Ok(chose.as_ref());
        }
        let (matched, ordered) = (self.matched()?, self.ordered()?);
        let runs = self.runs.get_or_init(SourceRuns::new);
        let found = Choices::of(&matched, &ordered, &self.spec.log, runs);
        Ok(self.chose.get_or_init(|| found).as_ref())
    }

    /// The candidates, in presentation order, untrimmed.
    pub fn ordered(&self) -> Result<Arc<Relation>> {
        if let Some(out) = self.ordered.get() {
            return Ok(out.clone());
        }
        let parent = locked(&self.parent)
            .as_ref()
            .map(|p| (p.ordered.clone(), p.preds));
        if let Some((ordered, preds)) = parent {
            let keep = mask(&ordered, &self.spec.preds[preds..]);
            let rel = match keep.iter().all(|k| *k) {
                true => ordered,
                false => Arc::new(ordered.filter(&keep)),
            };
            return Ok(self.ordered.get_or_init(|| rel).clone());
        }
        let ids = self.spec.ids.as_deref().map(Vec::as_slice);
        let rel = self.base.candidates(&self.spec.preds, ids)?;
        let positions = match (&self.spec.ids, &self.spec.order) {
            (Some(ids), None) => {
                let at: HashMap<i64, usize> =
                    ids.iter().enumerate().map(|(i, &r)| (r, i)).collect();
                let mut out: Vec<usize> = (0..rel.len()).collect();
                let rows = rel.rows.patch_row.values();
                out.sort_by_key(|&i| at.get(&rows[i]).copied().unwrap_or(usize::MAX));
                out
            }
            (_, order) => {
                let order = order.clone().or_else(|| self.base.default_order());
                sorted(&rel, order.as_ref(), &self.base.variants()?)
            }
        };
        // rows already in order are kept as they came, not copied
        let rel = match positions.iter().enumerate().all(|(i, &p)| i == p) {
            true => Arc::new(rel),
            false => Arc::new(rel.take(&positions)),
        };
        Ok(self.ordered.get_or_init(|| rel).clone())
    }

    /// The candidates the patterns' matches keep, in presentation order.
    pub fn matched(&self) -> Result<Arc<Relation>> {
        if let Some(out) = self.matched.get() {
            return Ok(out.clone());
        }
        let ordered = self.ordered()?;
        let rel = match patterns(&ordered, &self.spec.preds) {
            Some(keep) => Arc::new(ordered.filter(&keep)),
            None => ordered,
        };
        Ok(self.matched.get_or_init(|| rel).clone())
    }

    /// Whether the view's rows, moved as a table, lose what it presents
    /// (a union part's `lossy`): its selections or sort, or a default order
    /// its sources' order differs from.
    pub fn lossy(&self) -> Result<bool> {
        if !self.spec.log.is_empty() || self.spec.order.is_some() {
            return Ok(true);
        }
        if self.base.default_order().is_none() {
            return Ok(false);
        }
        let rel = self.matched()?;
        let ids = &rel.rows.patch_row;
        let sources = rel.in_source_order().into_iter().map(|i| ids.value(i));
        Ok(sources.ne(ids.values().iter().copied()))
    }

    /// The rows the view presents: the matches with the log replayed.
    pub fn realized(&self) -> Result<Arc<Relation>> {
        if let Some(out) = self.realized.get() {
            return Ok(out.clone());
        }
        let matched = self.matched()?;
        let parent = locked(&self.parent).take();
        let rel = if self.spec.log.is_empty() {
            matched
        } else {
            let candidates = self.ordered()?;
            let runs = self.runs.get_or_init(SourceRuns::new);
            let log = &self.spec.log;
            // a parent of no selections saves no replay
            let from = match &parent {
                Some(p) if p.log > 0 && !matched.is_empty() => {
                    self.chose()?.filter(|c| c.agree(&p.chose))
                }
                _ => None,
            };
            Arc::new(match (parent, from) {
                (Some(p), Some(c)) => continued(
                    &p.realized,
                    (*matched).clone(),
                    &candidates,
                    (log, p.log),
                    c,
                ),
                _ => replay((*matched).clone(), &candidates, log, runs)?,
            })
        };
        Ok(self.realized.get_or_init(|| rel).clone())
    }

    /// Whether a read is told its row's untrimmed envelopes, by which it
    /// trims and restates what it trimmed: not where some candidate lies
    /// off a selected coordinate's dimensions, as a rider does, which an
    /// envelope cannot follow sample by sample (`_source_envelopes`).
    pub fn tells_envelopes(&self) -> Result<bool> {
        if let Some(x) = self.envelopes.get() {
            return Ok(*x);
        }
        let names: Vec<&str> = self
            .spec
            .log
            .iter()
            .flat_map(|s| s.coords.iter().map(|(n, _)| &**n))
            .collect();
        let rel = self.matched()?;
        let mut seen = std::collections::HashSet::new();
        let off = rel
            .rows
            .dims
            .iter()
            .flatten()
            .any(|d| seen.insert(d) && names.iter().any(|n| !d.split(',').any(|x| x == *n)));
        Ok(*self.envelopes.get_or_init(|| !off))
    }

    /// The ids in presentation order, read without realizing the view
    /// where it can: its rows' where they are read already, the ids it
    /// fixes in their given order where every one is there, else the base's
    /// time order of its candidates, where it presents by time with no
    /// selections or patterns. None where it cannot.
    pub fn kept_ids(&self) -> Result<Option<Arc<Vec<i64>>>> {
        if let Some(kept) = self.kept.get() {
            return Ok(kept.clone());
        }
        let found = self.find_kept()?;
        Ok(self.kept.get_or_init(|| found).clone())
    }

    fn find_kept(&self) -> Result<Option<Arc<Vec<i64>>>> {
        if !self.spec.log.is_empty() || self.spec.has_patterns() {
            return Ok(None);
        }
        if let Some(rel) = self.matched.get() {
            return Ok(Some(Arc::new(rel.rows.patch_row.values().to_vec())));
        }
        if let Some(ids) = &self.spec.ids {
            if self.spec.order.is_some() {
                return Ok(None);
            }
            let all = self.base.count(&self.spec.preds, Some(ids))? == ids.len();
            return Ok(all.then(|| ids.clone()));
        }
        if !self.in_base_time_order()? {
            return Ok(None);
        }
        Ok(self.base.by_time(&self.spec.preds)?.map(Arc::new))
    }

    /// Whether the view presents its base's candidates as they are, in the
    /// base's time order: no selections, patterns or fixed ids.
    fn in_base_time_order(&self) -> Result<bool> {
        if !self.spec.log.is_empty() || self.spec.has_patterns() || self.spec.ids.is_some() {
            return Ok(false);
        }
        let order = self
            .spec
            .order
            .clone()
            .or_else(|| self.base.default_order());
        let by_time = matches!(&order, Some(Order::Coord(name, true)) if &**name == "time");
        Ok(by_time && !self.base.variants()?.time_elsewhere)
    }

    /// The id at a position in presentation order, sought through the base's
    /// time order without reading the other rows, as a first read by
    /// position reads it; `Some(None)` past either end, None where the view
    /// holds its rows or order already, keeps only some rows or presents in
    /// another order.
    pub fn sought(&self, index: i64) -> Result<Option<Option<i64>>> {
        let whole = self.spec.preds.is_empty() && self.in_base_time_order()?;
        if self.kept.get().is_some() || self.matched.get().is_some() || !whole {
            return Ok(None);
        }
        let at = if index < 0 {
            index + self.len()? as i64
        } else {
            index
        };
        if at < 0 {
            return Ok(Some(None));
        }
        self.base.by_time_at(at as usize)
    }

    /// Whether the presented rows are realized already.
    pub fn is_realized(&self) -> bool {
        self.realized.get().is_some()
    }

    /// Whether value ranges may leave a row the candidates keep holding no
    /// sample, which counting them cannot see (`_ranges_may_empty`). A
    /// range narrower than a step may fall between two samples, so the
    /// widest step the base states for the coordinate in each unit settles
    /// it; ranges on one coordinate bound it together, and one open on a
    /// side reaches the row's last label. Ranges on coordinates sharing a
    /// dimension trim each other, which candidacy can't see. A range it
    /// cannot judge may empty one.
    fn ranges_may_empty(&self) -> Result<bool> {
        let mut ranges: Vec<(&str, Vec<&Sel>)> = vec![];
        for s in self.spec.log.iter().filter(|s| !(s.samples || s.relative)) {
            for (name, sel) in &s.coords {
                match ranges.iter_mut().find(|(n, _)| *n == &**name) {
                    Some((_, sels)) => sels.push(sel),
                    None => ranges.push((name, vec![sel])),
                }
            }
        }
        if ranges.len() > 1 {
            let associated = self.base.associated()?;
            if ranges
                .iter()
                .any(|(n, _)| associated.iter().any(|a| &**a == *n))
            {
                return Ok(true);
            }
        }
        let meta = self.base.meta()?;
        for (name, sels) in &ranges {
            let mut kinds: Vec<Family> = vec![];
            for c in meta.coords.iter().filter(|c| &*c.name == *name) {
                let family = match (&*c.kind, c.relative) {
                    ("num", _) => Family::Num,
                    ("str", _) => Family::Str,
                    (_, Some(true)) => Family::Dur,
                    _ => Family::Time,
                };
                if !kinds.contains(&family) {
                    kinds.push(family);
                }
            }
            if kinds.iter().all(|k| *k == Family::Str) {
                continue; // labels have no lattice
            }
            let [kind] = kinds[..] else {
                return Ok(true);
            };
            for (units, number, ticks) in self.base.widest_steps(name)? {
                let step = match kind {
                    Family::Num => number.map(Step::Num),
                    _ => ticks.map(Step::Ticks),
                };
                let Some(step) = step else { continue };
                let (mut lows, mut highs) = (vec![], vec![]);
                for sel in sels {
                    let Sel::Range(range) = sel else {
                        return Ok(true);
                    };
                    if range.family != kind {
                        return Ok(true);
                    }
                    let Some(span) = range.span(units.as_deref()) else {
                        return Ok(true);
                    };
                    lows.extend(span.lo.clone());
                    highs.extend(span.hi.clone());
                }
                if lows.is_empty() || highs.is_empty() {
                    break;
                }
                if step.wider_than(&lows, &highs) {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// The row ids in presentation order: the candidates', unless a
    /// relative selection or a range emptying rows can drop some.
    pub fn ordered_ids(&self) -> Result<Vec<i64>> {
        if let Some(kept) = self.kept_ids()? {
            return Ok(kept.to_vec());
        }
        let rel = if self.spec.has_relative() || self.ranges_may_empty()? {
            self.realized()?
        } else {
            self.matched()?
        };
        Ok(rel.rows.patch_row.values().to_vec())
    }

    /// How many patches the view holds: its realized rows when it has
    /// them or needs them, else the candidates the predicates keep.
    pub fn len(&self) -> Result<usize> {
        if let Some(rel) = self.realized.get() {
            return Ok(rel.len());
        }
        // a range landing in a hole, or holding no sample, drops a row
        // candidacy kept
        if self.spec.count_needs_rows()
            || (self.spec.ranges() && self.base.holds_runs()?)
            || self.ranges_may_empty()?
        {
            return Ok(self.realized()?.len());
        }
        if self.spec.has_patterns() {
            return Ok(self.matched()?.len());
        }
        if let Some(rel) = self.ordered.get() {
            return Ok(rel.len());
        }
        let ids = self.spec.ids.as_deref().map(Vec::as_slice);
        self.base.count(&self.spec.preds, ids)
    }

    pub fn is_empty(&self) -> Result<bool> {
        Ok(self.len()? == 0)
    }
}

/// A base held whole in memory: a spool of patches, or of a file's.
pub struct Memory {
    pub relation: Relation,
    pub variants: Variants,
    pub meta: Meta,
}

impl Memory {
    /// A base of these rows, its metadata as an index of them would list it.
    pub fn of(relation: Relation) -> Memory {
        Memory {
            variants: variants_of(&relation),
            meta: meta_of(&relation),
            relation,
        }
    }
}

impl Base for Memory {
    fn meta(&self) -> Result<Meta> {
        Ok(self.meta.clone())
    }

    fn candidates(&self, preds: &[Pred], ids: Option<&[i64]>) -> Result<Relation> {
        let mut keep = mask(&self.relation, preds);
        if let Some(ids) = ids {
            let wanted: std::collections::HashSet<i64> = ids.iter().copied().collect();
            let rows = self.relation.rows.patch_row.values();
            for (k, r) in keep.iter_mut().zip(rows.iter()) {
                *k &= wanted.contains(r);
            }
        }
        Ok(self.relation.filter(&keep))
    }

    fn variants(&self) -> Result<Variants> {
        Ok(Variants {
            kinds: self.variants.kinds.clone(),
            time_elsewhere: self.variants.time_elsewhere,
        })
    }

    fn default_order(&self) -> Option<Order> {
        None
    }

    fn holds_runs(&self) -> Result<bool> {
        Ok(self.relation.defs.holds_runs())
    }

    fn filters(&self) -> bool {
        true
    }
}

/// A memory base its holder builds on first use, as dascore's catalog of
/// patches builds its frame: what holds it fills it before a view reads it.
#[derive(Default)]
pub struct Deferred {
    built: OnceLock<Memory>,
}

impl Deferred {
    /// The base built, kept from the first `make` to finish: callers at
    /// once may each run it, and the later ones' bases are dropped. It runs
    /// outside the cell's initializer, since the memory spool's `make`
    /// calls Python, whose lock a blocking initializer would wait under.
    pub fn get_or_build<E>(
        &self,
        make: impl FnOnce() -> std::result::Result<Memory, E>,
    ) -> std::result::Result<&Memory, E> {
        if let Some(built) = self.built.get() {
            return Ok(built);
        }
        let made = make()?;
        Ok(self.built.get_or_init(|| made))
    }

    pub fn is_built(&self) -> bool {
        self.built.get().is_some()
    }

    fn built(&self) -> &Memory {
        self.built
            .get()
            .expect("a deferred base is built before it is read")
    }
}

impl Base for Deferred {
    fn meta(&self) -> Result<Meta> {
        self.built().meta()
    }

    fn candidates(&self, preds: &[Pred], ids: Option<&[i64]>) -> Result<Relation> {
        self.built().candidates(preds, ids)
    }

    fn variants(&self) -> Result<Variants> {
        self.built().variants()
    }

    fn default_order(&self) -> Option<Order> {
        None
    }

    fn holds_runs(&self) -> Result<bool> {
        self.built().holds_runs()
    }

    fn filters(&self) -> bool {
        true
    }
}

/// What a sort needs to know of a relation's coordinates.
fn variants_of(rel: &Relation) -> Variants {
    let mut kinds: Vec<(Arc<str>, Vec<&'static str>)> = vec![];
    let mut time_elsewhere = false;
    for c in &rel.coords {
        let kind: &'static str = match c.family {
            Family::Num => "num",
            Family::Str => "str",
            Family::Time | Family::Dur => "time",
        };
        if &*c.name == "time" && c.family != Family::Time {
            time_elsewhere = true;
        }
        match kinds.iter_mut().find(|(n, _)| *n == c.name) {
            Some((_, k)) => {
                if !k.contains(&kind) {
                    k.push(kind);
                    k.sort();
                }
            }
            None => kinds.push((c.name.clone(), vec![kind])),
        }
    }
    Variants {
        kinds,
        time_elsewhere,
    }
}

/// The attrs and coordinate variants a relation holds, as an index of it
/// would list them.
pub fn meta_of(rel: &Relation) -> Meta {
    let attrs = rel
        .attrs
        .iter()
        .map(|a| AttrMeta {
            name: a.name.clone(),
            kind: Arc::from(a.kind.name()),
            column: Arc::from(format!("{}__{}", sanitize(&a.name), a.kind.name())),
            units: a.units.clone(),
        })
        .collect();
    let mut coords: Vec<CoordMeta> = vec![];
    for c in &rel.coords {
        let relative = match c.family {
            Family::Time => Some(false),
            Family::Dur => Some(true),
            _ => None,
        };
        // each distinct variant once, its text made once
        let mut seen: Vec<(Option<&str>, Option<&str>)> = vec![];
        for i in (0..rel.len()).filter(|&i| c.held(i)) {
            let units = c.units.is_valid(i).then(|| c.units.value(i));
            let dtype = c.dtype.is_valid(i).then(|| c.dtype.value(i));
            if seen.contains(&(units, dtype)) {
                continue;
            }
            seen.push((units, dtype));
            let one = CoordMeta {
                name: c.name.clone(),
                kind: Arc::from(c.family.kind()),
                units: units.map(Arc::from),
                relative,
                dtype: dtype.map(Arc::from),
            };
            if !coords.contains(&one) {
                coords.push(one);
            }
        }
    }
    coords.sort_by(|a, b| {
        (&a.name, &a.kind, &a.units, a.relative).cmp(&(&b.name, &b.kind, &b.units, b.relative))
    });
    Meta { attrs, coords }
}

/// A coordinate's widest step, in its family's numbers.
enum Step {
    Num(f64),
    Ticks(i64),
}

impl Step {
    /// Whether the ranges, together, are narrower than the step: the least
    /// upper bound less the greatest lower one.
    fn wider_than(&self, lows: &[Bound], highs: &[Bound]) -> bool {
        match self {
            Step::Num(step) => {
                let num = |b: &Bound| match b {
                    Bound::Num(x) => *x,
                    _ => f64::NAN,
                };
                let lo = lows.iter().map(num).fold(f64::NEG_INFINITY, f64::max);
                let hi = highs.iter().map(num).fold(f64::INFINITY, f64::min);
                hi - lo < *step
            }
            Step::Ticks(step) => {
                let tick = |b: &Bound| match b {
                    Bound::Ticks(t) => Some(*t as i128),
                    _ => None,
                };
                let (Some(lo), Some(hi)) = (
                    lows.iter().map(tick).collect::<Option<Vec<_>>>(),
                    highs.iter().map(tick).collect::<Option<Vec<_>>>(),
                ) else {
                    return true;
                };
                let (lo, hi) = (lo.into_iter().max(), hi.into_iter().min());
                matches!((lo, hi), (Some(lo), Some(hi)) if hi - lo < *step as i128)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::pred::{AttrPred, AttrTest, CoordPred, CoordRange, CoordTest, Span};
    use crate::catalog::replay::{Amount, Offset, Rel};
    use crate::relation::codec::tests::numeric;
    use arrow_array::StringArray;

    /// A memory base whose rows present by `x`, as an index's by time.
    struct Sorted(Memory);

    impl Base for Sorted {
        fn meta(&self) -> Result<Meta> {
            self.0.meta()
        }

        fn candidates(&self, preds: &[Pred], ids: Option<&[i64]>) -> Result<Relation> {
            self.0.candidates(preds, ids)
        }

        fn variants(&self) -> Result<Variants> {
            self.0.variants()
        }

        fn default_order(&self) -> Option<Order> {
            Some(Order::Coord("x".into(), true))
        }

        fn holds_runs(&self) -> Result<bool> {
            self.0.holds_runs()
        }
    }

    /// Three rows along `x`, their sources in the order given.
    fn rows(ordinals: [i64; 3]) -> Relation {
        numeric(&[
            (1, ordinals[0], &[("x", 0.0, 1.0, 1.0, 2)]),
            (2, ordinals[1], &[("x", 2.0, 3.0, 1.0, 2)]),
            (3, ordinals[2], &[("x", 4.0, 5.0, 1.0, 2)]),
        ])
    }

    #[test]
    fn a_table_loses_a_sort_or_a_presentation_its_sources_do_not_follow() {
        let view = |base: Arc<dyn Base>, spec| View::new(base, spec).lossy().unwrap();
        let memory = || Arc::new(Memory::of(rows([0, 1, 2])));
        assert!(!view(memory(), Spec::default()));
        let sort = Spec {
            order: Some(Order::Coord("x".into(), false)),
            ..Spec::default()
        };
        assert!(view(memory(), sort));
        // any selection: the sources do not say what it kept
        let selected = Spec {
            log: vec![Selection {
                coords: vec![],
                samples: false,
                relative: false,
                bare: vec![],
            }],
            ..Spec::default()
        };
        assert!(view(memory(), selected));
        // rows with no order of their own keep their sources' order
        let unordered = Arc::new(Memory::of(rows([2, 0, 1])));
        assert!(!view(unordered, Spec::default()));
        let sorted = |o| Arc::new(Sorted(Memory::of(rows(o))));
        assert!(!view(sorted([0, 1, 2]), Spec::default()));
        assert!(view(sorted([2, 0, 1]), Spec::default()));
        // ties on the ordinal follow the ids
        assert!(!view(sorted([0, 0, 1]), Spec::default()));
    }

    #[test]
    fn a_view_keeping_nothing_is_empty() {
        let memory = Arc::new(Memory::of(rows([0, 1, 2])));
        assert!(
            !View::new(memory.clone(), Spec::default())
                .is_empty()
                .unwrap()
        );
        let none = Pred::Attr(AttrPred {
            name: "tag".into(),
            test: AttrTest::Nothing,
        });
        let spec = Spec {
            preds: vec![none],
            ..Spec::default()
        };
        assert!(View::new(memory.clone(), spec).is_empty().unwrap());
        // a base without a time order to seek in says so
        assert_eq!(memory.by_time_at(0).unwrap(), None);
    }

    /// One selection of one coordinate, bare.
    fn select(name: &str, sel: Sel, samples: bool, relative: bool) -> Selection {
        Selection {
            coords: vec![(Arc::from(name), sel)],
            samples,
            relative,
            bare: vec![true],
        }
    }

    /// A value range of numbers, both ends given.
    fn range(lo: f64, hi: f64) -> Sel {
        Sel::Range(CoordRange {
            family: Family::Num,
            native: Span {
                lo: Some(Bound::Num(lo)),
                hi: Some(Bound::Num(hi)),
            },
            by_unit: None,
            times: None,
        })
    }

    fn view(rel: Relation, log: Vec<Selection>) -> View {
        let spec = Spec {
            log,
            ..Spec::default()
        };
        View::new(Arc::new(Memory::of(rel)), spec)
    }

    #[test]
    fn a_sort_presents_the_candidates_in_its_order() {
        let rel = numeric(&[
            (1, 0, &[("x", 2.0, 3.0, 1.0, 2)]),
            (2, 0, &[("x", 4.0, 5.0, 1.0, 2)]),
            (3, 0, &[("x", 0.0, 1.0, 1.0, 2)]),
        ]);
        let spec = Spec {
            order: Some(Order::Coord("x".into(), true)),
            ..Spec::default()
        };
        let ordered = View::new(Arc::new(Memory::of(rel)), spec)
            .ordered()
            .unwrap();
        assert_eq!(ordered.rows.patch_row.values(), &[3, 1, 2]);
    }

    #[test]
    fn counting_replays_a_relative_range_or_a_range_after_a_local_one() {
        let needs = |log| {
            Spec {
                log,
                ..Spec::default()
            }
            .count_needs_rows()
        };
        let absolute = || select("x", range(0.0, 2.0), false, false);
        let samples = || select("x", Sel::Samples(Some(1), None), true, false);
        let relative = select("x", Sel::Relative(Rel::Open, Rel::Open), false, true);
        assert!(!needs(vec![]));
        assert!(!needs(vec![absolute(), samples()]));
        assert!(needs(vec![relative]));
        assert!(needs(vec![samples(), absolute()]));
    }

    #[test]
    fn a_count_realizes_only_what_candidacy_cannot_see() {
        let mut rel = numeric(&[
            (1, 0, &[("x", 0.0, 9.0, 1.0, 10)]),
            (2, 0, &[("x", 0.0, 1.0, 1.0, 2)]),
        ]);
        rel.rows.data_size = arrow_array::Int64Array::from(vec![10, 2]);
        // five past each row's start: the shorter row holds none of it
        let five = Rel::Offset(Offset {
            from_start: true,
            finite: true,
            amount: Amount::Number {
                num: 5.0,
                ticks: None,
            },
        });
        let relative = select("x", Sel::Relative(five, Rel::Open), false, true);
        assert_eq!(view(rel.clone(), vec![relative]).len().unwrap(), 1);
        // a range wider than a step, on rows of one run, is counted
        let plain = view(rel, vec![select("x", range(0.5, 8.5), false, false)]);
        assert_eq!(plain.len().unwrap(), 2);
        assert!(!plain.is_realized());
        // one between two samples empties the row its candidacy kept
        let Sel::Range(between) = range(0.2, 0.8) else {
            unreachable!()
        };
        let spec = Spec {
            preds: vec![Pred::Coord(CoordPred {
                name: "x".into(),
                test: CoordTest::Overlap(between.clone()),
            })],
            log: vec![select("x", Sel::Range(between), false, false)],
            ..Spec::default()
        };
        let narrow = View::new(Arc::new(Memory::of(rows([0, 1, 2]))), spec);
        assert_eq!(narrow.len().unwrap(), 0);
    }

    #[test]
    fn ranges_narrower_than_a_step_may_empty_a_row() {
        let may = |rel, log| view(rel, log).ranges_may_empty().unwrap();
        let x = |lo, hi| vec![select("x", range(lo, hi), false, false)];
        assert!(may(rows([0, 1, 2]), x(0.2, 0.8)));
        assert!(!may(rows([0, 1, 2]), x(0.5, 4.5)));
        // a sample range is no value range
        let samples = select("x", Sel::Samples(Some(1), Some(2)), true, false);
        assert!(!may(rows([0, 1, 2]), vec![samples]));
        // ranges on a dimension and a coordinate riding it trim each other
        let mut rel = numeric(&[(1, 0, &[("x", 0.0, 4.0, 1.0, 5), ("y", 0.0, 4.0, 1.0, 5)])]);
        rel.coords[1].dims = StringArray::from(vec![Some("x")]);
        rel.rows.dims = StringArray::from(vec![Some("x")]);
        let wide = |name| select(name, range(0.5, 3.5), false, false);
        assert!(may(rel.clone(), vec![wide("x"), wide("y")]));
        assert!(!may(rel, vec![wide("y")]));
    }

    #[test]
    fn variants_list_each_names_kinds_and_whether_time_is_held_elsewhere() {
        use crate::catalog::order::tests::holding;
        let of = |name, lows: &[Option<Bound>]| {
            let found = variants_of(&holding(name, lows));
            (found.kinds, found.time_elsewhere)
        };
        let (num, tick) = (Some(Bound::Num(1.0)), Some(Bound::Ticks(1)));
        let x: Arc<str> = Arc::from("x");
        let time: Arc<str> = Arc::from("time");
        assert_eq!(
            of("x", &[num.clone(), tick.clone()]),
            (vec![(x, vec!["num", "time"])], false)
        );
        assert_eq!(
            of("time", &[tick]),
            (vec![(time.clone(), vec!["time"])], false)
        );
        assert_eq!(of("time", &[num]), (vec![(time, vec!["num"])], true));
    }

    #[test]
    fn meta_lists_each_held_variant_once() {
        let x: &[(&str, f64, f64, f64, i64)] = &[("x", 0.0, 1.0, 1.0, 2)];
        let rel = numeric(&[(1, 0, x), (2, 0, &[]), (3, 0, x)]);
        let meta = Memory::of(rel).meta().unwrap();
        let held = CoordMeta {
            name: Arc::from("x"),
            kind: Arc::from("num"),
            units: None,
            relative: None,
            dtype: Some(Arc::from("float64")),
        };
        assert_eq!(meta.coords, [held]);
    }
}
