//! A view over a base: predicates, the selection log, an order and a fixed
//! membership, realized on demand and cached.
//!
//! Realization: candidates (SQL for a directory, else the whole base) the
//! predicates keep on the stored envelopes, then order, then membership,
//! then the patterns' matches, then the log replayed onto each row. The
//! presented frame's dtypes are decided on the candidates before the
//! patterns, as dascore pivots its frame before applying a regex.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use arrow_array::Array;

use crate::catalog::order::{Order, Variants, sorted};
use crate::catalog::pred::{Pred, mask, patterns};
use crate::catalog::replay::{Sel, Selection, replay};
use crate::error::Result;
use crate::index::meta::{AttrMeta, CoordMeta};
use crate::index::names::sanitize;
use crate::relation::{Family, Relation};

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
        }
    }

    /// A view of the same base composing another spec.
    pub fn with(&self, spec: Spec) -> View {
        View::new(self.base.clone(), spec)
    }

    /// The candidates, in presentation order, untrimmed.
    pub fn ordered(&self) -> Result<Arc<Relation>> {
        if let Some(out) = self.ordered.get() {
            return Ok(out.clone());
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

    /// The rows the view presents: the matches with the log replayed.
    pub fn realized(&self) -> Result<Arc<Relation>> {
        if let Some(out) = self.realized.get() {
            return Ok(out.clone());
        }
        let matched = self.matched()?;
        let rel = if self.spec.log.is_empty() {
            matched
        } else {
            let candidates = self.ordered()?;
            Arc::new(replay((*matched).clone(), &candidates, &self.spec.log)?)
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

    /// The row ids in presentation order: the candidates', unless a
    /// relative selection can drop some.
    pub fn ordered_ids(&self) -> Result<Vec<i64>> {
        if let Some(kept) = self.kept_ids()? {
            return Ok(kept.to_vec());
        }
        let rel = if self.spec.has_relative() {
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
        if self.spec.count_needs_rows() || (self.spec.ranges() && self.base.holds_runs()?) {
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
}

/// A memory base its holder builds on first use, as dascore's catalog of
/// patches builds its frame: what holds it fills it before a view reads it.
#[derive(Default)]
pub struct Deferred {
    built: OnceLock<Memory>,
}

impl Deferred {
    /// The base built, `make` run only the first time.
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

    fn built(&self) -> Result<&Memory> {
        self.built.get().ok_or_else(|| {
            crate::error::Error::new(
                crate::error::Kind::Assertion,
                "a deferred base is built before it is read",
                vec![],
            )
        })
    }
}

impl Base for Deferred {
    fn meta(&self) -> Result<Meta> {
        self.built()?.meta()
    }

    fn candidates(&self, preds: &[Pred], ids: Option<&[i64]>) -> Result<Relation> {
        self.built()?.candidates(preds, ids)
    }

    fn variants(&self) -> Result<Variants> {
        self.built()?.variants()
    }

    fn default_order(&self) -> Option<Order> {
        None
    }

    fn holds_runs(&self) -> Result<bool> {
        self.built()?.holds_runs()
    }
}

/// What a sort needs to know of a relation's coordinates.
pub fn variants_of(rel: &Relation) -> Variants {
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
        for i in 0..rel.len() {
            if !c.held(i) {
                continue;
            }
            let units = c.units.is_valid(i).then(|| Arc::from(c.units.value(i)));
            let dtype = c.dtype.is_valid(i).then(|| Arc::from(c.dtype.value(i)));
            let one = CoordMeta {
                name: c.name.clone(),
                kind: Arc::from(c.family.kind()),
                units,
                relative,
                dtype,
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
