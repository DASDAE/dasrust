//! The samples each row keeps along a dimension, followed by position as
//! the selections are replayed (dascore's `_SampleTracker`).
//!
//! `Patch.select` cuts every coordinate on a dimension by the same
//! samples, which an envelope cannot carry from one coordinate to
//! another. So where a selected coordinate rebuilds from its row, the
//! positions it keeps are followed, and each coordinate on the dimension
//! takes its ends from them. Where a selection cannot be followed the
//! dimension is lost for the row and its envelopes stay a superset. Only
//! a coordinate sharing its dimension, lying across several, or stating
//! an exact grid is followed; most are on a dimension of their own.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::Array;

use super::ends::{Ends, Snapshot};
use super::rebuild::{extremes, held_coord, relative_end};
use super::relative::Uncertain;
use super::{Sel, Selection, State};
use crate::coords::index::{Slice, Span, sliced};
use crate::coords::numeric::NumericCoord;
use crate::coords::run::Run;
use crate::coords::select::{self, Bound as End, Chosen, Indexer};
use crate::plan::lattice::{exact_grid, grid_scale, outward, precision, sharp};
use crate::relation::defs::{Bound, Terms};
use crate::relation::{CoordCol, Family, Relation};
use crate::values::tolerance::READ_PAD;
use crate::values::{Num, NumTy};

/// A followed row's new ends, and the exact grid of the samples it keeps.
pub type Followed = ((Bound, Bound), Option<Terms>);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Status {
    Untouched,
    Followed,
    Lost,
}

/// Which samples each row holds on one dimension, by position into the
/// coordinate first selected on it: `lo`..`hi` at the widest a float
/// bound's rounding allows, `in_lo`..`in_hi` at the narrowest.
struct Kept {
    status: Vec<Status>,
    size: Vec<i64>,
    lo: Vec<i64>,
    hi: Vec<i64>,
    in_lo: Vec<i64>,
    in_hi: Vec<i64>,
    /// A selection moved the row since the envelopes were last trimmed.
    moved: Vec<bool>,
    /// A selection cut the row where it could not follow it since then.
    blind: Vec<bool>,
}

impl Kept {
    fn new(n: usize) -> Kept {
        Kept {
            status: vec![Status::Untouched; n],
            size: vec![0; n],
            lo: vec![0; n],
            hi: vec![0; n],
            in_lo: vec![0; n],
            in_hi: vec![0; n],
            moved: vec![false; n],
            blind: vec![false; n],
        }
    }

    /// Stop following row `r`, which a selection cut where it can't say.
    fn lose(&mut self, r: usize) {
        self.status[r] = Status::Lost;
        self.blind[r] = true;
    }

    fn narrow(&mut self, r: usize, (lo, hi, in_lo, in_hi): (i64, i64, i64, i64)) {
        self.lo[r] = self.lo[r].max(lo);
        self.hi[r] = self.hi[r].min(hi);
        self.in_lo[r] = self.in_lo[r].max(in_lo);
        self.in_hi[r] = self.in_hi[r].min(in_hi);
        if self.lo[r] > self.hi[r] {
            // a row that may hold nothing is left to the selected coordinate
            self.lose(r);
        } else {
            self.moved[r] = true;
        }
    }
}

/// The coordinate a source row holds of a name, rebuilt once per
/// definition.
struct Held {
    coords: Vec<Option<Arc<NumericCoord>>>,
}

impl Held {
    fn size(&self, r: usize) -> i64 {
        self.coords[r]
            .as_ref()
            .and_then(|c| c.len().ok())
            .map_or(-1, |n| n as i64)
    }
}

/// Whether some coordinate rides another's dimension, lies across several
/// or states an exact grid, so a replay follows samples: a coordinate on
/// its own dimension alone shares it with none.
pub fn follows(rel: &Relation) -> bool {
    let riders = rel.coords.iter().any(|c| {
        (0..rel.len()).any(|r| c.held(r) && c.dims.is_valid(r) && c.dims.value(r) != &*c.name)
    });
    riders || rel.defs.items.iter().any(|d| d.grid().is_some())
}

pub struct Tracker {
    /// The rows before any selection.
    source: Relation,
    /// Whether any coordinate rides another's dimension, lies across
    /// several or states an exact grid: else nothing is followed.
    active: bool,
    /// Per name, each source row's dims, where it holds the name; made
    /// once something is followed.
    dims: HashMap<Arc<str>, Vec<Option<Arc<str>>>>,
    /// Per name, whether each source row is followed.
    followable: HashMap<Arc<str>, Vec<bool>>,
    held: HashMap<Arc<str>, Held>,
    kept: Vec<(Arc<str>, Kept)>,
}

impl Tracker {
    pub fn new(state: &State) -> Tracker {
        let source = state.rel.clone();
        let n = source.len();
        let active = follows(&source);
        let mut dims: HashMap<Arc<str>, Vec<Option<Arc<str>>>> = HashMap::new();
        if active {
            let mut seen: HashMap<&str, Arc<str>> = HashMap::new();
            for col in &source.coords {
                let entry = dims
                    .entry(col.name.clone())
                    .or_insert_with(|| vec![None; n]);
                for (r, d) in entry.iter_mut().enumerate() {
                    if col.held(r) && col.dims.is_valid(r) {
                        let text = col.dims.value(r);
                        *d = Some(seen.entry(text).or_insert_with(|| Arc::from(text)).clone());
                    }
                }
            }
        }
        Tracker {
            active,
            source,
            dims,
            followable: HashMap::new(),
            held: HashMap::new(),
            kept: vec![],
        }
    }

    /// Whether a selection names a coordinate whose samples are followed.
    pub fn watches(&mut self, state: &State, selection: &Selection) -> bool {
        selection.coords.iter().any(|(n, _)| self.watched(state, n))
    }

    /// The presented column of a name holding source row `r`.
    fn column(&self, state: &State, name: &str, r: usize) -> Option<usize> {
        (0..self.source.coords.len()).find(|&c| {
            let col = &self.source.coords[c];
            &*col.name == name && state.shows(col) && col.held(r)
        })
    }

    /// Whether selecting a name moves anything but its own envelope, for
    /// some row. A row is followed where, among the rows holding the name
    /// in its kind, another coordinate shares its dimension, it lies
    /// across several, or it states an exact grid: as a spool of that
    /// kind alone would follow it.
    fn watched(&mut self, state: &State, name: &str) -> bool {
        if !self.active {
            return false;
        }
        if let Some(rows) = self.followable.get(name) {
            return rows.iter().any(|x| *x);
        }
        let Some(mine) = self.dims.get(name) else {
            return false;
        };
        let n = self.source.len();
        let kinds: Vec<Option<Family>> = (0..n)
            .map(|r| {
                self.column(state, name, r)
                    .map(|c| self.source.coords[c].family)
            })
            .collect();
        let mut watched: Vec<Family> = vec![];
        for r in 0..n {
            let Some(kind) = kinds[r] else { continue };
            if watched.contains(&kind) {
                continue;
            }
            let cell = &mine[r];
            let shared = self
                .dims
                .iter()
                .any(|(other, theirs)| &**other != name && cell.is_some() && theirs[r] == *cell);
            let several = cell.as_deref().is_some_and(|d| d.contains(','));
            let c = self.column(state, name, r).expect("a kind is a column's");
            let col = &self.source.coords[c];
            let exact = self.source.defs.get(col.def.value(r)).grid().is_some();
            if shared || several || exact {
                watched.push(kind);
            }
        }
        let rows: Vec<bool> = kinds
            .iter()
            .map(|k| k.is_some_and(|k| watched.contains(&k)))
            .collect();
        let out = rows.iter().any(|x| *x);
        self.followable.insert(Arc::from(name), rows);
        out
    }

    fn held(&mut self, state: &State, name: &str) -> &Held {
        if !self.held.contains_key(name) {
            let mut by_def: HashMap<(usize, u32), Option<Arc<NumericCoord>>> = HashMap::new();
            let coords = (0..self.source.len())
                .map(|r| {
                    let c = self.column(state, name, r)?;
                    let col = &self.source.coords[c];
                    let code = col.def.value(r);
                    by_def
                        .entry((c, code))
                        .or_insert_with(|| held_coord(col, r, self.source.defs.get(code)))
                        .clone()
                })
                .collect();
            self.held.insert(Arc::from(name), Held { coords });
        }
        &self.held[name]
    }

    fn kept(&mut self, key: &str) -> &mut Kept {
        let n = self.source.len();
        if let Some(p) = self.kept.iter().position(|(k, _)| &**k == key) {
            return &mut self.kept[p].1;
        }
        self.kept.push((Arc::from(key), Kept::new(n)));
        &mut self.kept.last_mut().expect("pushed").1
    }

    /// The followed rows among these source positions, by dims cell of a
    /// name.
    fn parts(&self, name: &str, rows: &[usize]) -> Vec<(Arc<str>, Vec<usize>)> {
        let mut out: Vec<(Arc<str>, Vec<usize>)> = vec![];
        let (Some(dims), Some(followable)) = (self.dims.get(name), self.followable.get(name))
        else {
            return out;
        };
        for &r in rows.iter().filter(|&&r| followable[r]) {
            let Some(cell) = &dims[r] else { continue };
            match out.iter_mut().find(|(c, _)| c == cell) {
                Some((_, part)) => part.push(r),
                None => out.push((cell.clone(), vec![r])),
            }
        }
        out
    }

    /// Record a selection of a name the current rows cannot be followed
    /// through.
    pub fn lose(&mut self, state: &State, name: &str) {
        let rows = state.at.clone();
        self.lose_rows(state, name, &rows);
    }

    fn lose_rows(&mut self, state: &State, name: &str, rows: &[usize]) {
        if !self.watched(state, name) {
            return;
        }
        for (cell, part) in self.parts(name, rows) {
            for key in cell.split(',') {
                let kept = self.kept(key);
                for &r in &part {
                    kept.lose(r);
                }
            }
        }
    }

    /// Whether an earlier selection on its dimension left each current
    /// row unfollowed.
    pub fn lost(&self, state: &State, name: &str) -> Vec<bool> {
        let dims = self.dims.get(name);
        state
            .at
            .iter()
            .map(|&r| {
                let cell = dims.and_then(|d| d[r].as_deref());
                self.kept
                    .iter()
                    .any(|(key, kept)| cell == Some(&**key) && kept.status[r] == Status::Lost)
            })
            .collect()
    }

    /// The rows a name can move on each of its dimensions, following each
    /// from its first selection; the rest are lost. `sure` also loses rows
    /// with no sample certain, which a count from an end cannot start from.
    fn followed(
        &mut self,
        state: &State,
        name: &str,
        rows: &[usize],
        sure: bool,
    ) -> Vec<(Arc<str>, Vec<usize>)> {
        if !self.watched(state, name) {
            return vec![];
        }
        let sizes: Vec<i64> = {
            let held = self.held(state, name);
            (0..held.coords.len()).map(|r| held.size(r)).collect()
        };
        let mut out = vec![];
        for (cell, part) in self.parts(name, rows) {
            if cell.contains(',') {
                // a coordinate on several dimensions trims each
                self.lose_rows(state, name, &part);
                continue;
            }
            let kept = self.kept(&cell);
            let mut told = vec![];
            for &r in &part {
                if kept.status[r] == Status::Untouched {
                    kept.status[r] = Status::Followed;
                    kept.size[r] = sizes[r];
                    (kept.lo[r], kept.in_lo[r]) = (0, 0);
                    (kept.hi[r], kept.in_hi[r]) = (sizes[r] - 1, sizes[r] - 1);
                }
                let ok = kept.status[r] == Status::Followed
                    && sizes[r] > 0
                    && sizes[r] == kept.size[r]
                    && (!sure || kept.in_lo[r] <= kept.in_hi[r]);
                if ok {
                    told.push(r);
                } else {
                    kept.lose(r);
                }
            }
            if !told.is_empty() {
                out.push((cell, told));
            }
        }
        out
    }

    /// Replay a selection by sample positions.
    pub fn by_samples(
        &mut self,
        state: &State,
        name: &str,
        (start, stop): (Option<i64>, Option<i64>),
    ) {
        let rows = state.at.clone();
        for (cell, part) in self.followed(state, name, &rows, true) {
            let kept = self.kept(&cell);
            for r in part {
                let mut firsts = vec![];
                let mut lasts = vec![];
                for lo in [kept.lo[r], kept.in_lo[r]] {
                    for hi in [kept.hi[r], kept.in_hi[r]] {
                        let (f, l) = sliced_positions(lo, hi, start, stop);
                        firsts.push(f);
                        lasts.push(l);
                    }
                }
                if firsts.iter().zip(&lasts).any(|(f, l)| l < f) {
                    kept.lose(r);
                    continue;
                }
                kept.lo[r] = *firsts.iter().min().expect("four");
                kept.in_lo[r] = *firsts.iter().max().expect("four");
                kept.hi[r] = *lasts.iter().max().expect("four");
                kept.in_hi[r] = *lasts.iter().min().expect("four");
                kept.moved[r] = true;
            }
        }
    }

    /// Replay a selection by value from the envelopes it left: a row is
    /// selected where its envelope moved.
    pub fn follow(
        &mut self,
        state: &State,
        before: &Snapshot,
        selection: &Selection,
        uncertain: &Uncertain,
    ) {
        for (name, sel) in &selection.coords {
            if !self.watched(state, name) {
                continue;
            }
            let blind: Vec<usize> = uncertain
                .iter()
                .filter(|(n, _)| n == name)
                .flat_map(|(_, rows)| rows.iter().copied())
                .collect();
            self.lose_rows(state, name, &blind);
            let blind: std::collections::HashSet<usize> = blind.into_iter().collect();
            let columns = state.columns(name);
            let mut cut: Vec<(usize, Option<Bound>, Option<Bound>)> = vec![];
            for i in 0..state.len() {
                let r = state.at[i];
                if blind.contains(&r) {
                    continue;
                }
                let Some(c) = state.holding(&columns, i) else {
                    continue;
                };
                let col = &state.rel.coords[c];
                let (lo, hi) = (col.lo.get(i), col.hi.get(i));
                let Some((old_lo, old_hi)) = before.get(c, r) else {
                    continue;
                };
                let (moved_lo, moved_hi) = (*old_lo != lo, *old_hi != hi);
                if (moved_lo || moved_hi) && lo.is_some() && hi.is_some() {
                    // an end left where an earlier cut put it, inside the
                    // samples followed, still bounds them
                    let held = self.held(state, name).coords[r].clone();
                    let ends = held
                        .and_then(|c| extremes(&c))
                        .filter(|_| !selection.relative);
                    let inner = |end: &Option<Bound>, edge: Option<&Bound>| {
                        end.is_some() && edge.is_some_and(|e| end.as_ref() != Some(e))
                    };
                    let keep_lo = moved_lo || inner(&lo, ends.as_ref().map(|e| &e.0));
                    let keep_hi = moved_hi || inner(&hi, ends.as_ref().map(|e| &e.1));
                    cut.push((r, lo.filter(|_| keep_lo), hi.filter(|_| keep_hi)));
                }
            }
            if cut.is_empty() {
                continue;
            }
            if selection.relative {
                self.by_relative(state, name, sel, &cut);
            } else {
                self.by_bounds(state, name, &cut);
            }
        }
    }

    fn by_bounds(
        &mut self,
        state: &State,
        name: &str,
        cut: &[(usize, Option<Bound>, Option<Bound>)],
    ) {
        let rows: Vec<usize> = cut.iter().map(|x| x.0).collect();
        for (cell, part) in self.followed(state, name, &rows, false) {
            for r in part {
                let (_, lo, hi) = cut.iter().find(|x| x.0 == r).expect("cut");
                let Some(coord) = self.held(state, name).coords[r].clone() else {
                    continue;
                };
                let pad = self.pad(state, name, r, &coord);
                let span = span(&coord, lo.clone(), hi.clone(), pad);
                self.kept(&cell).narrow(r, span);
            }
        }
    }

    fn by_relative(
        &mut self,
        state: &State,
        name: &str,
        sel: &Sel,
        cut: &[(usize, Option<Bound>, Option<Bound>)],
    ) {
        let rows: Vec<usize> = cut.iter().map(|x| x.0).collect();
        for (cell, part) in self.followed(state, name, &rows, true) {
            for r in part {
                let Some(coord) = self.held(state, name).coords[r].clone() else {
                    continue;
                };
                let pad = self.pad(state, name, r, &coord);
                let units = self.units(state, name, r);
                let kept = self.kept(&cell);
                let (lows, highs) = ([kept.lo[r], kept.in_lo[r]], [kept.hi[r], kept.in_hi[r]]);
                let span = relative_span(&coord, sel, (lows, highs), pad, units.as_deref());
                self.kept(&cell).narrow(r, span);
            }
        }
    }

    /// The units a source row states a name in.
    fn units(&self, state: &State, name: &str, r: usize) -> Option<String> {
        let c = self.column(state, name, r)?;
        let col = &self.source.coords[c];
        col.units
            .is_valid(r)
            .then(|| col.units.value(r).to_string())
    }

    /// How far a float bound may sit from a label and still keep it: three
    /// float allowances, as the selected coordinate's own ends take it
    /// (`_float_samples`), at float32 where the row stores its labels so,
    /// and never past a read's pad.
    fn pad(&self, state: &State, name: &str, r: usize, coord: &NumericCoord) -> f64 {
        if !coord.num_dtype().is_float() {
            return 0.0;
        }
        let step = coord
            .step
            .map_or(f64::NAN, |s| s.cast(NumTy::F64).as_f64().abs());
        let Some((Bound::Num(lo), Bound::Num(hi))) = extremes(coord) else {
            return 0.0;
        };
        let narrow = self.stored(state, name, r).as_deref() == Some("float32");
        let allowance = precision(step, narrow, lo, hi);
        (3.0 * allowance).min(READ_PAD * step)
    }

    /// The dtype a source row stores a name's labels in.
    fn stored(&self, state: &State, name: &str, r: usize) -> Option<String> {
        let c = self.column(state, name, r)?;
        let col = &self.source.coords[c];
        col.dtype
            .is_valid(r)
            .then(|| col.dtype.value(r).to_string())
    }

    fn step(&self, state: &State, name: &str, r: usize) -> Option<f64> {
        let c = self.column(state, name, r)?;
        match self.source.coords[c].step.get(r)? {
            Bound::Num(x) => Some(x),
            _ => None,
        }
    }

    /// The ends of what source rows keep of a name: each one's least and
    /// greatest label kept, a float label moved outward for rounding,
    /// except at an end of what its row first held, which its envelope
    /// states.
    fn ends(
        &mut self,
        state: &State,
        name: &str,
        key: &str,
        rows: &[usize],
    ) -> Vec<Option<(Bound, Bound)>> {
        rows.iter()
            .map(|&r| {
                let coord = self.held(state, name).coords[r].clone()?;
                let kept = self.kept(key);
                let (lo, hi, size) = (kept.lo[r], kept.hi[r], kept.size[r]);
                let part = sliced(&coord, Slice::new(Some(lo), Some(hi + 1))).ok()?;
                match extremes(&part)? {
                    (Bound::Num(min), Bound::Num(max)) if part.num_dtype().is_float() => self
                        .outward(
                            state,
                            name,
                            r,
                            &coord,
                            (min, max),
                            (lo == 0, hi == size - 1),
                        ),
                    other => Some(other),
                }
            })
            .collect()
    }

    /// A row's float ends moved outward for the rounding of a rebuilt label
    /// (`_outward`), except on a grid needing none (`_exact_grids`), whose
    /// terms a grid cut from a longer one shares, and on the grid the index
    /// records for the file short of its precision (`_sharp`).
    fn outward(
        &self,
        state: &State,
        name: &str,
        r: usize,
        coord: &NumericCoord,
        (min, max): (f64, f64),
        (first, last): (bool, bool),
    ) -> Option<(Bound, Bound)> {
        let c = self.column(state, name, r)?;
        let col: &CoordCol = &self.source.coords[c];
        let step = self.step(state, name, r).unwrap_or(f64::NAN);
        let (Some(Bound::Num(smin)), Some(Bound::Num(smax))) = (col.lo.get(r), col.hi.get(r))
        else {
            return None;
        };
        let stored = self.stored(state, name, r);
        let narrow = matches!(stored.as_deref(), Some("float16" | "float32"));
        let exact = match coord.grid() {
            Some(Run::Float(g)) => {
                let terms = [g.origin, g.step].map(|x| x.cast(NumTy::F64).as_f64());
                exact_grid(
                    terms[0],
                    terms[1],
                    g.parent.unwrap_or(g.count) as f64,
                    narrow,
                )
            }
            _ => false,
        };
        let down = step < 0.0;
        let low = smin.min(min);
        let high = smax.max(max);
        let scale = low.abs().max(high.abs());
        let f32 = stored.as_deref() == Some("float32");
        // labels on the grid the index records for the file are its own
        let recorded = match (
            coord.grid(),
            self.source.defs.get(col.def.value(r)).float_grid(),
        ) {
            (Some(Run::Float(g)), Some(h)) => {
                g.same(&h) && sharp(step, f32, (low, high), grid_scale(&h))
            }
            _ => false,
        };
        let moved = |x: f64, sign: f64| match exact || recorded {
            true => x,
            false => outward(x, scale, step, f32, sign),
        };
        let at_min = if down { last } else { first };
        let at_max = if down { first } else { last };
        let out_min = if at_min { low } else { moved(min, -1.0) };
        let out_max = if at_max { high } else { moved(max, 1.0) };
        Some((Bound::Num(out_min), Bound::Num(out_max)))
    }

    /// The ends of what the current rows keep of a name after a sample
    /// selection moved them, by source position, with the exact grid of
    /// the samples kept where neither end is in doubt.
    pub fn sample_ends(&mut self, state: &State, name: &str) -> HashMap<usize, Followed> {
        let mut out = HashMap::new();
        if !self.watched(state, name) {
            return out;
        }
        let rows = state.at.clone();
        for (cell, part) in self.parts(name, &rows) {
            let Some(p) = self.kept.iter().position(|(k, _)| *k == cell) else {
                continue;
            };
            let kept = &self.kept[p].1;
            let part: Vec<usize> = part
                .into_iter()
                .filter(|&r| kept.status[r] == Status::Followed && kept.moved[r])
                .collect();
            let ends = self.ends(state, name, &cell, &part);
            for (r, e) in part.into_iter().zip(ends) {
                if let Some(e) = e {
                    out.insert(r, (e, self.kept_grid(state, name, &cell, r)));
                }
            }
        }
        out
    }

    /// The exact grid of the samples source row `r` keeps of a name, where
    /// neither end is in doubt.
    fn kept_grid(&mut self, state: &State, name: &str, key: &str, r: usize) -> Option<Terms> {
        let kept = self.kept(key);
        let (lo, hi) = (kept.lo[r], kept.hi[r]);
        if lo != kept.in_lo[r] || hi != kept.in_hi[r] {
            return None;
        }
        let coord = self.held(state, name).coords[r].clone()?;
        let samples = sliced(&coord, Slice::new(Some(lo), Some(hi + 1))).ok()?;
        match samples.grid() {
            Some(Run::Exact(g)) => Some(Terms::of(g, g.count)),
            _ => None,
        }
    }

    /// Give each coordinate on a dimension a selection moved its new ends.
    /// A coordinate the selection named keeps the envelope its own
    /// selection drew, unless another on its dimension was named beside
    /// it: then each is cut to the samples both keep. A rider is unknown
    /// where the selection cut it but its labels can't be placed, or the
    /// selection couldn't be followed at all.
    pub fn trim(&mut self, state: &mut State, selection: &Selection, riders: bool) {
        if self.kept.is_empty() {
            return;
        }
        let keys: Vec<Arc<str>> = self.kept.iter().map(|(k, _)| k.clone()).collect();
        let place: HashMap<usize, usize> =
            state.at.iter().enumerate().map(|(i, &r)| (r, i)).collect();
        for key in keys {
            let (rows, blind, whole) = {
                let kept = self.kept(&key);
                let rows: Vec<usize> = (0..kept.moved.len())
                    .filter(|&r| kept.moved[r] && kept.status[r] == Status::Followed)
                    .collect();
                let blind: Vec<usize> = (0..kept.blind.len()).filter(|&r| kept.blind[r]).collect();
                // the rows keeping each of their samples
                let whole: Vec<bool> = rows
                    .iter()
                    .map(|&r| kept.in_lo[r] == 0 && kept.in_hi[r] == kept.size[r] - 1)
                    .collect();
                kept.moved.iter_mut().for_each(|m| *m = false);
                kept.blind.iter_mut().for_each(|m| *m = false);
                (rows, blind, whole)
            };
            if rows.is_empty() && blind.is_empty() {
                continue;
            }
            let mut on: Vec<Arc<str>> = self
                .dims
                .iter()
                .filter(|(_, d)| {
                    rows.iter()
                        .chain(&blind)
                        .any(|&r| d[r].as_deref() == Some(&*key))
                })
                .map(|(n, _)| n.clone())
                .collect();
            on.sort();
            let named: Vec<&Arc<str>> = on.iter().filter(|n| selection.names(n)).collect();
            let lone = named.len() < 2;
            for name in &on {
                let is_named = selection.names(name);
                if (is_named && lone) || !(riders || is_named) {
                    continue;
                }
                if !is_named && **name != *key {
                    let mut lost = vec![];
                    for (&r, &whole) in rows.iter().zip(&whole) {
                        if self.dims[name][r].as_deref() == Some(&*key)
                            && !whole
                            && self.held(state, name).size(r) != self.kept(&key).size[r]
                        {
                            lost.push(r);
                        }
                    }
                    lost.extend(
                        blind
                            .iter()
                            .filter(|&&r| self.dims[name][r].as_deref() == Some(&*key)),
                    );
                    let lost: Vec<usize> =
                        lost.iter().filter_map(|r| place.get(r).copied()).collect();
                    state.rel.forget(name, &lost);
                }
                let size = |t: &mut Tracker, r: usize| t.held(state, name).size(r);
                let mut part = vec![];
                for &r in &rows {
                    let Some(&i) = place.get(&r) else { continue };
                    if self.dims[name][r].as_deref() != Some(&*key)
                        || size(self, r) != self.kept(&key).size[r]
                    {
                        continue;
                    }
                    part.push((r, i));
                }
                let positions: Vec<usize> = part.iter().map(|x| x.0).collect();
                let ends = self.ends(state, name, &key, &positions);
                let columns = state.columns(name);
                let mut updates: Vec<(usize, usize, Bound, Bound)> = vec![];
                // a rider's exact grid is restated for the samples it keeps
                let mut grids: Vec<(usize, usize, Terms)> = vec![];
                for ((r, i), e) in part.into_iter().zip(ends) {
                    let Some((mut lo, mut hi)) = e else { continue };
                    let Some(c) = state.holding(&columns, i) else {
                        continue;
                    };
                    if is_named {
                        let col = &state.rel.coords[c];
                        if let (Some(a), Some(b)) = (col.lo.get(i), col.hi.get(i)) {
                            lo = lo.max(a);
                            hi = hi.min(b);
                        }
                        if lo > hi {
                            continue;
                        }
                    } else if state.rel.coords[c].num.is_valid(i)
                        && let Some(g) = self.kept_grid(state, name, &key, r)
                    {
                        grids.push((i, c, g));
                    }
                    updates.push((i, c, lo, hi));
                }
                for c in columns {
                    let mine = updates.iter().filter(|u| u.1 == c);
                    if mine.clone().next().is_none() {
                        continue;
                    }
                    let col = &state.rel.coords[c];
                    let (mut los, mut his) = (Ends::of(&col.lo), Ends::of(&col.hi));
                    for (i, _, lo, hi) in mine {
                        los.set(*i, lo);
                        his.set(*i, hi);
                    }
                    state.rel.coords[c].lo = los.finish();
                    state.rel.coords[c].hi = his.finish();
                    let restated: Vec<(usize, Terms)> = grids
                        .iter()
                        .filter(|g| g.1 == c)
                        .map(|g| (g.0, g.2))
                        .collect();
                    state.rel.coords[c].restate_grids(&restated);
                }
            }
        }
    }
}

/// The first and last positions a Python slice keeps of `lo..=hi`.
fn sliced_positions(lo: i64, hi: i64, start: Option<i64>, stop: Option<i64>) -> (i64, i64) {
    let size = hi - lo + 1;
    let end = |index: Option<i64>, default: i64| match index {
        None => default,
        Some(i) if i >= 0 => i.min(size),
        Some(i) => (size + i).max(0),
    };
    (lo + end(start, 0), lo + end(stop, size) - 1)
}

/// A bound as the coordinate core takes it for a coordinate.
fn core_end(b: Option<Bound>, coord: &NumericCoord, pad: f64) -> End {
    match b {
        None => End::Open,
        Some(Bound::Ticks(t)) => End::Value(Num::ns(t, coord.num_dtype().kind() == 'm')),
        Some(Bound::Num(x)) => End::Value(Num::PyFloat(x + pad)),
        Some(Bound::Str(_)) => End::Open,
    }
}

/// The positions a value selection keeps.
fn positions(coord: &Arc<NumericCoord>, lo: End, hi: End) -> (i64, i64) {
    let n = coord.len().unwrap_or(0);
    let slice = match select::select_range(coord, (lo, hi), false, None) {
        Ok((Chosen::Same, _)) => Slice::ALL,
        Ok((Chosen::Index, Indexer::Slice(s))) => s,
        _ => return (1, 0),
    };
    match Span::of_slice(n, slice.start, slice.stop, slice.step) {
        Ok(s) if s.stop > s.start => (s.start, s.stop - 1),
        _ => (1, 0),
    }
}

/// The first and last positions with labels in a value range: at the
/// widest a float label's rounding allows, then the narrowest.
fn span(
    coord: &Arc<NumericCoord>,
    lo: Option<Bound>,
    hi: Option<Bound>,
    pad: f64,
) -> (i64, i64, i64, i64) {
    let one = |p: f64| {
        let crossed =
            matches!((&lo, &hi), (Some(Bound::Num(a)), Some(Bound::Num(b))) if a - p > b + p);
        if crossed {
            return (1, 0);
        }
        positions(
            coord,
            core_end(lo.clone(), coord, -p),
            core_end(hi.clone(), coord, p),
        )
    };
    let (a, b) = one(pad);
    if pad == 0.0 {
        return (a, b, a, b);
    }
    let (c, d) = one(-pad);
    (a, b, c, d)
}

/// `span` of a relative range on a coordinate kept from `coord`, each
/// pairing of the ends the row may have kept tried.
fn relative_span(
    coord: &Arc<NumericCoord>,
    sel: &Sel,
    (lows, highs): ([i64; 2], [i64; 2]),
    pad: f64,
    units: Option<&str>,
) -> (i64, i64, i64, i64) {
    let mut found = vec![];
    let mut lows = lows.to_vec();
    lows.sort();
    lows.dedup();
    let mut highs = highs.to_vec();
    highs.sort();
    highs.dedup();
    for &lo in &lows {
        for &hi in &highs {
            let Ok(kept) = sliced(coord, Slice::new(Some(lo), Some(hi + 1))) else {
                return (1, 0, 1, 0);
            };
            let Some((low, high)) = resolved(&kept, sel, units) else {
                return (1, 0, 1, 0);
            };
            if let (Some(a), Some(b)) = (&low, &high)
                && b < a
            {
                return (1, 0, 1, 0);
            }
            let s = span(coord, low, high, pad);
            found.push((s.0.max(lo), s.1.min(hi), s.2.max(lo), s.3.min(hi)));
        }
    }
    if found.iter().any(|x| x.0 > x.1) {
        return (1, 0, 1, 0);
    }
    (
        found.iter().map(|x| x.0).min().unwrap_or(1),
        found.iter().map(|x| x.1).max().unwrap_or(0),
        found.iter().map(|x| x.2).max().unwrap_or(1),
        found.iter().map(|x| x.3).min().unwrap_or(0),
    )
}

/// A relative selection's bounds resolved against a coordinate
/// (`_get_slice_tuple`).
fn resolved(
    coord: &Arc<NumericCoord>,
    sel: &Sel,
    units: Option<&str>,
) -> Option<(Option<Bound>, Option<Bound>)> {
    let Sel::Relative(lo, hi) = sel else {
        return None;
    };
    let time = coord.is_time();
    let end = |r| -> Option<Option<Bound>> {
        let value = select::compatible(coord, relative_end(r, time, units)?, true).ok()?;
        Some(value.and_then(|v| match v {
            Num::Time(..) => v.ns_ticks().map(Bound::Ticks),
            _ if v.is_null() => None,
            _ => Some(Bound::Num(v.as_f64())),
        }))
    };
    Some((end(lo)?, end(hi)?))
}

#[cfg(test)]
mod tests {
    use super::sliced_positions;

    #[test]
    fn slices_as_python_does() {
        let python = |lo: i64, hi: i64, start: Option<i64>, stop: Option<i64>| {
            let items: Vec<i64> = (lo..=hi).collect();
            let n = items.len() as i64;
            let at = |i: Option<i64>, d: i64| match i {
                None => d,
                Some(i) if i < 0 => (n + i).max(0),
                Some(i) => i.min(n),
            };
            let (a, b) = (at(start, 0), at(stop, n));
            let kept = if a < b {
                &items[a as usize..b as usize]
            } else {
                &[][..]
            };
            kept.first().map(|f| (*f, *kept.last().expect("one")))
        };
        let ends = [None, Some(-7), Some(-2), Some(0), Some(1), Some(3), Some(9)];
        for (lo, hi) in [(0, 4), (2, 6), (3, 3)] {
            for start in ends {
                for stop in ends {
                    let (first, last) = sliced_positions(lo, hi, start, stop);
                    let expected = python(lo, hi, start, stop);
                    match expected {
                        Some(e) => assert_eq!((first, last), e, "{lo}..{hi} [{start:?}:{stop:?}]"),
                        None => assert!(last < first, "{lo}..{hi} [{start:?}:{stop:?}]"),
                    }
                }
            }
        }
    }
}
