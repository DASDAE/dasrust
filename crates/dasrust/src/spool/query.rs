//! A spool selection's queries as the catalog's predicates and log: names
//! resolved as dascore resolves bare names, attrs first; values typed as
//! the index types the attrs they meet; refusals dascore's.

use std::sync::Arc;

use dasrust_core::catalog::frame;
use dasrust_core::catalog::pred::{
    self, AttrPred, AttrTest, CoordPred, CoordRange, CoordTest, Pred, Span, Typed,
};
use dasrust_core::catalog::replay::{Sel, Selection};
use dasrust_core::catalog::view::{CoordMeta, Meta};
use dasrust_core::error::{Arg, Kind};
use dasrust_core::relation::defs::Bound;
use dasrust_core::relation::{Family, Kind as Of};
use dasrust_core::units::{self};
use dasrust_core::values::glob::Glob;
use dasrust_core::values::num::{NAT, Num};
use dasrust_core::values::text::{py_float, py_list, py_repr};
use dasrust_core::values::{CoordDType, DType};

use crate::attrs::Value;
use crate::coords::Labels;
use crate::error::{Error, Result};
use crate::patch::Patch;
use crate::select::{End, Patterns, Query, Range, Samples};

/// What one selection adds to a spool: predicates, the selection its
/// log keeps with the step its members are made by, and text asked of its
/// text coordinates.
pub(super) struct Narrowing {
    pub preds: Vec<Pred>,
    pub logged: Option<(Selection, Step)>,
    pub labels: Vec<(Arc<str>, Query)>,
}

/// One selection of a spool's coordinates, as its members apply it.
#[derive(Clone, Debug)]
pub(crate) enum Step {
    Values(Vec<(Arc<str>, Range)>),
    Samples(Vec<(Arc<str>, Samples)>),
}

impl Step {
    /// Its coordinates at the positions `at`, as `Selection::only`.
    pub fn only(&self, at: &[usize]) -> Step {
        match self {
            Step::Values(ranges) => Step::Values(at.iter().map(|&k| ranges[k].clone()).collect()),
            Step::Samples(samples) => {
                Step::Samples(at.iter().map(|&k| samples[k].clone()).collect())
            }
        }
    }

    /// The patch this selection makes of a member, by the coordinates it
    /// names that the patch holds (`apply_exact_residuals`).
    pub fn apply(&self, patch: &Patch) -> Result<Patch> {
        let held = |name: &str| patch.coords().entry(name).is_some();
        match self {
            Step::Values(ranges) => {
                let usable: Vec<(&str, Query)> = (ranges.iter())
                    .filter(|(name, _)| held(name))
                    .map(|(name, range)| (&**name, Query::Range(*range)))
                    .collect();
                match usable.is_empty() {
                    true => Ok(patch.clone()),
                    false => patch.select(&usable),
                }
            }
            Step::Samples(samples) => {
                let usable: Vec<(&str, Samples)> = (samples.iter())
                    .filter(|(name, _)| held(name))
                    .map(|(name, s)| (&**name, s.clone()))
                    .collect();
                match usable.is_empty() {
                    true => Ok(patch.clone()),
                    false => patch.iselect(&usable),
                }
            }
        }
    }
}

/// The selection of these queries (`Spool.select`).
pub(super) fn values(meta: &Meta, held: &Meta, queries: &[(&str, Query)]) -> Result<Narrowing> {
    let names = Names {
        held,
        ..Names::of(meta)
    };
    let resolved = names.resolved(queries)?;
    // coordinate selectors are shaped before any value is judged; text
    // selects a text coordinate's labels (dascore#1833)
    let (mut ranges, mut labels): (Vec<(&str, Range)>, _) = (vec![], vec![]);
    for (name, query, side) in &resolved {
        if *side != Side::Coord {
            continue;
        }
        if names.text(name) && Patterns::of(query).is_some() {
            labels.push((Arc::from(*name), (*query).clone()));
        } else if let Some(range) = shaped(name, query)? {
            ranges.push((name, range));
        }
    }
    let mut preds = vec![];
    for (name, query, side) in &resolved {
        if *side == Side::Attr
            && let Some(test) = names.attr_test(name, query)?
        {
            let name = Arc::from(*name);
            preds.push(Pred::Attr(AttrPred { name, test }));
        }
    }
    if ranges.is_empty() {
        return Ok(Narrowing {
            preds,
            logged: None,
            labels,
        });
    }
    let (mut sel, mut step) = (vec![], vec![]);
    for (name, range) in ranges {
        let candidacy = names.coord_range(name, &range)?;
        let name: Arc<str> = Arc::from(name);
        sel.push((name.clone(), Sel::Range(candidacy.clone())));
        preds.push(Pred::Coord(CoordPred {
            name: name.clone(),
            test: CoordTest::Overlap(candidacy),
        }));
        step.push((name, range));
    }
    let selection = Selection {
        bare: vec![true; sel.len()],
        coords: sel,
        samples: false,
        relative: false,
    };
    Ok(Narrowing {
        preds,
        logged: Some((selection, Step::Values(step))),
        labels,
    })
}

/// The selection of these samples (`Spool.select(samples=True)`).
pub(super) fn samples(meta: &Meta, queries: &[(&str, Samples)]) -> Result<Narrowing> {
    let names = Names::of(meta);
    let resolved = names.resolved(queries)?;
    let mut kept: Vec<(Arc<str>, Samples)> = vec![];
    for (name, samples, side) in &resolved {
        match (side, samples) {
            (Side::Attr, _) | (_, Samples::Range(None, None)) => {}
            (Side::Coord, Samples::Range(..)) => {
                kept.push((Arc::from(*name), Samples::clone(samples)));
            }
            (Side::Coord, Samples::At(i)) => return Err(not_a_range(name, &i.to_string())),
            (Side::Coord, Samples::Positions(_)) => return Err(not_a_range(name, AN_ARRAY)),
        }
    }
    let mut attrs: Vec<String> = (resolved.iter())
        .filter(|(_, _, side)| *side == Side::Attr)
        .map(|(name, ..)| py_repr(name))
        .collect();
    if !attrs.is_empty() {
        attrs.sort();
        let message = format!(
            "Samples are selected along coordinates alone; got attrs [{}].",
            attrs.join(", ")
        );
        return Err(refused(message));
    }
    let sel = (kept.iter())
        .map(|(name, samples)| match samples {
            Samples::Range(start, stop) => (name.clone(), Sel::Samples(*start, *stop)),
            Samples::At(_) | Samples::Positions(_) => unreachable!("they are refused"),
        })
        .collect::<Vec<_>>();
    let selection = Selection {
        bare: vec![true; sel.len()],
        coords: sel,
        samples: true,
        relative: false,
    };
    Ok(Narrowing {
        preds: vec![],
        logged: Some((selection, Step::Samples(kept))),
        labels: vec![],
    })
}

/// The names of these queries that are no attr's and bound their samples
/// (`_resolving`): a rider some row states unknown is read before they
/// select.
pub(super) fn bounded<'q, T>(
    meta: &Meta,
    queries: &'q [(&'q str, T)],
    bounds: impl Fn(&T) -> bool,
) -> Vec<&'q str> {
    let names = Names::of(meta);
    (queries.iter())
        .filter(|(name, query)| names.attrs.binary_search(name).is_err() && bounds(query))
        .map(|(name, _)| *name)
        .collect()
}

/// Whether a query bounds a coordinate's labels: not a no-op.
pub(super) fn bounds(query: &Query) -> bool {
    match query {
        Query::Range(r) => !matches!((r.start, r.stop), (End::Open, End::Open)),
        Query::Value(v) => *v != Value::Null,
        _ => true,
    }
}

/// Which of a spool's names a selector's is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Attr,
    Coord,
}

/// The names a spool's selectors resolve against, each sorted: its attrs
/// and the path of its sources, and its coordinates of dtypes an envelope
/// states.
struct Names<'a> {
    meta: &'a Meta,
    /// The coordinate variants the rows still kept hold.
    held: &'a Meta,
    attrs: Vec<&'a str>,
    coords: Vec<&'a str>,
}

impl<'a> Names<'a> {
    fn of(meta: &'a Meta) -> Names<'a> {
        let mut attrs: Vec<&str> = meta.attrs.iter().map(|a| &*a.name).collect();
        attrs.push("source_path");
        let mut coords: Vec<&str> = (meta.coords.iter())
            .filter(|c| c.dtype.as_deref().is_some_and(frame::stateable))
            .map(|c| &*c.name)
            .collect();
        for names in [&mut attrs, &mut coords] {
            names.sort_unstable();
            names.dedup();
        }
        Names {
            meta,
            held: meta,
            attrs,
            coords,
        }
    }

    /// Each query's name resolved, a name given again taking its last
    /// query in its first place, as a dict of keyword arguments holds it.
    fn resolved<'q, T>(&self, queries: &'q [(&'q str, T)]) -> Result<Vec<(&'q str, &'q T, Side)>> {
        let mut out: Vec<(&str, &T, Side)> = vec![];
        for (name, query) in queries {
            match out.iter_mut().find(|(n, ..)| n == name) {
                Some(seen) => seen.1 = query,
                None => out.push((name, query, self.side(name)?)),
            }
        }
        Ok(out)
    }

    /// An attr's name before a coordinate's, as dascore resolves a bare
    /// name; one of neither refused.
    fn side(&self, name: &str) -> Result<Side> {
        if self.attrs.binary_search(&name).is_ok() {
            return Ok(Side::Attr);
        }
        if self.coords.binary_search(&name).is_ok() {
            return Ok(Side::Coord);
        }
        if self.meta.coords.iter().any(|c| &*c.name == name) {
            return Err(refused(pred::flags_refused(&py_list(&[name]))));
        }
        let mut message = format!(
            "{} is neither an attribute nor a coordinate of this spool. Attributes: {}; \
             coordinates: {}.",
            py_repr(name),
            py_list(&self.attrs),
            py_list(&self.coords)
        );
        // dascore's hint for the attrs its 0.1 releases held
        if matches!(name, "network" | "station" | "instrument_id") {
            message += &format!(
                " {} moved into acquisition_key (network.fiber_array.location.acquisition); \
                 select on that, e.g. acquisition_key='NET.*'.",
                py_repr(name)
            );
        }
        Err(refused(message))
    }

    /// Whether some row holds a coordinate of this name as text.
    fn text(&self, name: &str) -> bool {
        (self.meta.coords.iter()).any(|c| &*c.name == name && &*c.kind == Family::Str.kind())
    }

    /// The kinds an attr's values are held as; text alone for the path.
    fn attr_kinds(&self, name: &str) -> Vec<Of> {
        if name == "source_path" {
            return vec![Of::Str];
        }
        let mut kinds = vec![];
        let held = self.meta.attrs.iter().filter(|a| &*a.name == name);
        for kind in held.filter_map(|a| Of::parse(&a.kind)) {
            if !kinds.contains(&kind) {
                kinds.push(kind);
            }
        }
        kinds
    }

    /// One attr query as a test of the attr's values (`build_attr_clause`):
    /// a value of a kind the attr holds none of matches nothing; None for
    /// a null, which selects every patch.
    fn attr_test(&self, name: &str, query: &Query) -> Result<Option<AttrTest>> {
        let kinds = self.attr_kinds(name);
        let (mut alts, listed) = match query {
            Query::Value(Value::Null) => return Ok(None),
            Query::Range(range) => {
                let ends = Ends::of(range)?;
                return Ok(Some(match kinds.contains(&ends.kind) {
                    true => ends.checked(range)?.test(),
                    false => AttrTest::Nothing,
                }));
            }
            _ => alternatives(query),
        };
        if name.ends_with("_units") {
            alts = units_read(alts);
        }
        any_of(alts, listed, &kinds).map(Some)
    }

    /// A coordinate range's bounds as its rows' envelopes compare them.
    /// A number does not select times here, as `Patch::select` refuses it.
    fn coord_range(&self, name: &str, range: &Range) -> Result<CoordRange> {
        let held: Vec<&CoordMeta> = (self.meta.coords.iter())
            .filter(|c| &*c.name == name)
            .collect();
        if !held.is_empty() && held.iter().all(|c| &*c.kind == Family::Str.kind()) {
            return Err(refused(format!(
                "String coordinate {} does not support range selection. Pass a label, a pattern \
                 such as 'HH*', or an array of labels; samples select by position.",
                py_repr(name)
            )));
        }
        let ends = Ends::of(range)?;
        let timed = (self.held.coords.iter()).find(|c| &*c.name == name && &*c.kind == "time");
        if let (Of::Num, Some(timed)) = (ends.kind, timed) {
            return Err(numbers_on_times(range, timed));
        }
        if let (Of::Dur, Some(first)) = (ends.kind, held.first()) {
            let other = |c: &&CoordMeta| c.kind == first.kind && c.relative != Some(true);
            if held.iter().all(other) {
                let labels = match &*first.kind {
                    "time" => "dates",
                    _ => "numbers",
                };
                let message = format!("{name} holds {labels}, which no duration selects.");
                return Err(Error::select(Kind::Parameter, message));
            }
        }
        // the kinds a bound compares in: an envelope's
        let mut kinds: Vec<Of> = held.iter().filter_map(|c| Of::parse(&c.kind)).collect();
        if kinds.contains(&Of::Time) {
            kinds.push(Of::Num);
        }
        let ends = match kinds.contains(&ends.kind) {
            true => ends.checked(range)?,
            false => ends,
        };
        let family = match ends.kind {
            Of::Time => Family::Time,
            Of::Dur => Family::Dur,
            _ => Family::Num,
        };
        let bound = |v: Option<pred::Value>| match v? {
            pred::Value::Num(x) => Some(Bound::Num(x)),
            pred::Value::Ticks(t) => Some(Bound::Ticks(t)),
            _ => unreachable!("a range's ends are numbers or times"),
        };
        Ok(CoordRange {
            family,
            native: Span {
                lo: bound(ends.lo),
                hi: bound(ends.hi),
                whole: [range.start, range.stop].map(|end| matches!(end, End::Int(_))),
            },
            by_unit: None,
            times: None,
        }
        .ordered())
    }
}

/// A coordinate selector as the range it selects, None where it selects
/// every sample; any other shape refused, as dascore refuses it.
fn shaped(name: &str, query: &Query) -> Result<Option<Range>> {
    match query {
        Query::Range(r) if matches!((r.start, r.stop), (End::Open, End::Open)) => Ok(None),
        Query::Range(r) => Ok(Some(*r)),
        Query::Value(Value::Null) => Ok(None),
        Query::Equal(label) | Query::Glob(label) => Err(not_a_range(name, &py_repr(label))),
        Query::In(labels) => Err(not_a_range(name, &py_list(labels))),
        Query::Value(value) => Err(not_a_range(name, &shown(value))),
        Query::Labels(_) => Err(not_a_range(name, AN_ARRAY)),
    }
}

/// An array in a message.
const AN_ARRAY: &str = "an array";

/// A range's one kind, and its ends typed (None open).
struct Ends {
    kind: Of,
    lo: Option<pred::Value>,
    hi: Option<pred::Value>,
}

impl Ends {
    /// The ends of a range, refused where it has none, where they are of
    /// two kinds, or where one is no value.
    fn of(range: &Range) -> Result<Ends> {
        let mut sides: Vec<(bool, Typed)> = vec![];
        for (is_lo, end) in [(true, range.start), (false, range.stop)] {
            let Some(typed) = end_typed(end)? else {
                continue;
            };
            if let Some((_, first)) = sides.first()
                && first.kind != typed.kind
            {
                let (a, b) = (first.kind.name(), typed.kind.name());
                let shown = shown_range(range);
                let message = format!("Range bounds {shown} have mixed kinds ({a}, {b}).");
                return Err(refused(message));
            }
            sides.push((is_lo, typed));
        }
        let Some(kind) = sides.first().map(|(_, t)| t.kind) else {
            let message = format!("Range {} has no usable bounds.", shown_range(range));
            return Err(refused(message));
        };
        let (mut lo, mut hi) = (None, None);
        for (is_lo, typed) in sides {
            *(if is_lo { &mut lo } else { &mut hi }) = Some(typed.value);
        }
        Ok(Ends { kind, lo, hi })
    }

    /// The ends, refused where they are in reverse order.
    fn checked(self, range: &Range) -> Result<Ends> {
        let reversed = match (&self.lo, &self.hi) {
            (Some(pred::Value::Num(a)), Some(pred::Value::Num(b))) => a > b,
            (Some(pred::Value::Ticks(a)), Some(pred::Value::Ticks(b))) => a > b,
            _ => false,
        };
        if reversed {
            let message = format!("Range {} has lo > hi after coercion.", shown_range(range));
            return Err(refused(message));
        }
        Ok(self)
    }

    fn test(self) -> AttrTest {
        AttrTest::Range {
            kind: self.kind,
            lo: self.lo,
            hi: self.hi,
        }
    }
}

/// A range end as the index types a value, None where it is open.
fn end_typed(end: End) -> Result<Option<Typed>> {
    let value = match end {
        End::Open => return Ok(None),
        End::Int(i) => Value::Int(i),
        End::Float(x) => Value::Float(x),
        End::Time(ns) => Value::Time(ns),
        End::Duration(ns) => Value::Duration(ns),
    };
    typed(&value, &[]).map(Some)
}

/// What a text query, or a value or list of values, matches an attr by,
/// each alternative matching (dascore#1833): a value it equals, and text
/// as a pattern where it holds `*`, `?` or `[`, its own text otherwise.
/// An item of a list or an array that is a pattern is its text besides, and
/// `Equal` its text whatever it holds. With whether they came as a list. A
/// range is no alternative.
fn alternatives(query: &Query) -> (Vec<Alt>, bool) {
    let own = |t: &str| Alt::Value(Value::Str(t.into()));
    let text = |t: &str| match t.contains(['*', '?', '[']) {
        true => Alt::Pattern(t.to_string()),
        false => own(t),
    };
    let items = |t: &str| match text(t) {
        Alt::Value(_) => vec![own(t)],
        pattern => vec![own(t), pattern],
    };
    let listed = |v: &Value| match v {
        Value::Str(t) => items(t),
        other => vec![Alt::Value(other.clone())],
    };
    match query {
        Query::Equal(t) => (vec![own(t)], false),
        Query::Glob(t) => (vec![text(t)], false),
        Query::In(texts) => (texts.iter().flat_map(|t| items(t)).collect(), true),
        Query::Value(Value::List(values)) => (values.iter().flat_map(listed).collect(), true),
        Query::Value(Value::Str(t)) => (vec![text(t)], false),
        Query::Value(value) => (vec![Alt::Value(value.clone())], false),
        Query::Labels(labels) => {
            let alts = match labels {
                Labels::Text(texts) => texts.iter().flat_map(|t| items(t)).collect(),
                Labels::Bool(items) => each(items, Value::Bool),
                Labels::Int(items) => each(items, Value::Int),
                Labels::Float(items) => each(items, Value::Float),
                Labels::Time(items) => each(items, Value::Time),
                Labels::Duration(items) => each(items, Value::Duration),
            };
            (alts, true)
        }
        Query::Range(_) => unreachable!("a range is tested as one"),
    }
}

fn each<T: Copy>(items: &[T], value: fn(T) -> Value) -> Vec<Alt> {
    items.iter().map(|&v| Alt::Value(value(v))).collect()
}

/// One alternative an attr's value may match.
enum Alt {
    Value(Value),
    Pattern(String),
}

/// An attr matching any of these: its values as one test, as `equal`
/// tests one not listed and `one_of` a list's, then each pattern; nothing
/// where none can match the kinds the attr holds.
fn any_of(alts: Vec<Alt>, listed: bool, kinds: &[Of]) -> Result<AttrTest> {
    let (mut values, mut tests) = (vec![], vec![]);
    for alt in alts {
        match alt {
            Alt::Value(value) => values.push(value),
            Alt::Pattern(p) if kinds.contains(&Of::Str) => {
                let glob = Glob::parse(&p);
                tests.push(AttrTest::Glob(p.into(), glob));
            }
            Alt::Pattern(_) => {}
        }
    }
    let valued = match (listed, values.as_slice()) {
        (false, [value]) => equal(value, kinds)?,
        _ => one_of(values.into_iter(), kinds)?,
    };
    if !matches!(valued, AttrTest::Nothing) {
        tests.insert(0, valued);
    }
    Ok(match tests.len() {
        0 => AttrTest::Nothing,
        1 => tests.pop().expect("one test"),
        _ => AttrTest::Any(tests),
    })
}

/// A `*_units` attr's alternatives read as units, as dascore reads them
/// (`_read_unit_selector`): text the units core reads as units matches
/// its own text and the spelling attrs store, each exactly, not as a
/// pattern. Other text, and text the core leaves to pint, is kept.
fn units_read(alts: Vec<Alt>) -> Vec<Alt> {
    let spelled = |alt: &Alt| match alt {
        Alt::Value(Value::Str(t)) => spellings(t),
        Alt::Pattern(t) => spellings(t),
        Alt::Value(_) => None,
    };
    let read = alts.into_iter().map(|alt| match spelled(&alt) {
        Some(both) => both
            .into_iter()
            .map(|s| Alt::Value(Value::Str(s.into())))
            .collect(),
        None => vec![alt],
    });
    read.flatten().collect()
}

/// A unit string's spellings as given and as attrs store it
/// (`_unit_spellings`); None for text with `?` or `[`, which no unit uses,
/// empty text, text that is no unit, and text the core leaves to pint.
fn spellings(text: &str) -> Option<Vec<String>> {
    if text.contains(['?', '[']) {
        return None;
    }
    let stored = units::spelled(text)??;
    Some(match stored == text {
        true => vec![stored],
        false => vec![text.to_string(), stored],
    })
}

/// A query value as the index types it (`coerce_scalar`): empty text is
/// text only where the attr holds text; a value it cannot type refused.
fn typed(value: &Value, kinds: &[Of]) -> Result<Typed> {
    let (kind, typed) = match value {
        Value::Str(s) if !s.is_empty() || kinds.contains(&Of::Str) => {
            (Of::Str, pred::Value::Str(s.clone()))
        }
        Value::Bool(b) => (Of::Bool, pred::Value::Bool(*b)),
        Value::Int(i) => (Of::Num, pred::Value::Num(*i as f64)),
        Value::Float(x) if !x.is_nan() => (Of::Num, pred::Value::Num(*x)),
        Value::Time(ns) if *ns != NAT => (Of::Time, pred::Value::Ticks(*ns)),
        Value::Duration(ns) if *ns != NAT => (Of::Dur, pred::Value::Ticks(*ns)),
        other => {
            let message = format!("Cannot use {} as a spool query value.", shown(other));
            return Err(refused(message));
        }
    };
    Ok(Typed { kind, value: typed })
}

/// An attr equal to a value: nothing where it is of no kind the attr holds.
fn equal(value: &Value, kinds: &[Of]) -> Result<AttrTest> {
    let typed = typed(value, kinds)?;
    Ok(match kinds.contains(&typed.kind) {
        true => AttrTest::Eq(typed),
        false => AttrTest::Nothing,
    })
}

/// An attr equal to one of these values, those of kinds it holds.
fn one_of(values: impl Iterator<Item = Value>, kinds: &[Of]) -> Result<AttrTest> {
    let mut items = vec![];
    for value in values {
        let typed = typed(&value, kinds)?;
        if kinds.contains(&typed.kind) {
            items.push(typed);
        }
    }
    Ok(match items.is_empty() {
        true => AttrTest::Nothing,
        false => AttrTest::In(items),
    })
}

fn refused(message: String) -> Error {
    Error::select(Kind::InvalidSpoolQuery, message)
}

/// The refusal of a coordinate selector that is no range.
fn not_a_range(name: &str, got: &str) -> Error {
    refused(format!(
        "A spool does not select along {} by {got}. Numbers, times and samples are selected by a \
         range, text by its labels.",
        py_repr(name)
    ))
}

/// `Patch::select`'s refusal of a number as the end of a range of times.
fn numbers_on_times(range: &Range, timed: &CoordMeta) -> Error {
    let end = match range.start {
        End::Open => range.stop,
        start => start,
    };
    let descr = timed.dtype.as_deref().unwrap_or_default();
    let held = match DType::parse(descr) {
        Some((dtype, _)) => CoordDType::native(dtype).name(),
        None => descr.to_string(),
    };
    let message = format!(
        "A range end of {} does not select labels of {held}.",
        shown_end(end)
    );
    Error::select(Kind::Type, message)
}

/// A value as a message shows it.
fn shown(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Int(i) => i.to_string(),
        Value::Float(x) => py_float(*x),
        Value::Str(s) => py_repr(s),
        Value::Time(ns) => Arg::Num(Num::ns(*ns, false)).text(false),
        Value::Duration(ns) => Arg::Num(Num::ns(*ns, true)).text(false),
        Value::List(items) => {
            let items: Vec<String> = items.iter().map(shown).collect();
            format!("[{}]", items.join(", "))
        }
    }
}

fn shown_end(end: End) -> String {
    match end {
        End::Open => "None".into(),
        End::Int(i) => shown(&Value::Int(i)),
        End::Float(x) => shown(&Value::Float(x)),
        End::Time(ns) => shown(&Value::Time(ns)),
        End::Duration(ns) => shown(&Value::Duration(ns)),
    }
}

/// A range as Python shows the tuple a caller would pass.
fn shown_range(range: &Range) -> String {
    format!("({}, {})", shown_end(range.start), shown_end(range.stop))
}
