//! Predicates, and their evaluation over a relation: the one evaluator
//! that decides for every base. SQL only narrows a directory's candidates.

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::Array;

use crate::coords::build::allowance;
use crate::relation::defs::Bound;
use crate::relation::{AttrValues, Bounds, CoordCol, Family, Kind, Relation, text_at};
use crate::values::glob::Glob;
use crate::values::{Erased, FloatTy};

/// A query value, typed as the index types the attr it is compared with.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Num(f64),
    Str(Arc<str>),
    Bool(bool),
    /// Nanoseconds: a time or a duration, as its kind says.
    Ticks(i64),
}

/// A value with its kind.
#[derive(Clone, Debug, PartialEq)]
pub struct Typed {
    pub kind: Kind,
    pub value: Value,
}

/// What an attr selection asks of an attr's values.
#[derive(Clone, Debug)]
pub enum AttrTest {
    /// Equal, within the value's kind.
    Eq(Typed),
    /// Equal to one of these, each within its kind.
    In(Vec<Typed>),
    /// A string a glob matches: the pattern, and it compiled.
    Glob(Arc<str>, Glob),
    /// Any of these.
    Any(Vec<AttrTest>),
    /// Within inclusive bounds of one kind.
    Range {
        kind: Kind,
        lo: Option<Value>,
        hi: Option<Value>,
    },
    /// A string a pattern matches, these being its matches the edge found.
    /// Any string is a candidate; the matches are kept once the candidates
    /// are presented (`patterns`), as dascore applies a regex to its frame.
    Pattern(Arc<Matches>),
    /// Nothing matches.
    Nothing,
}

/// A pattern's matches among the texts its base held, and what found
/// them, which the edge asks again of a base written since: opaque here.
pub struct Matches {
    pub texts: HashSet<Arc<str>>,
    pub finder: Erased,
}

impl std::fmt::Debug for Matches {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Matches")
            .field("texts", &self.texts)
            .finish_non_exhaustive()
    }
}

/// One attr predicate; `source_path` names the presented path.
#[derive(Clone, Debug)]
pub struct AttrPred {
    pub name: Arc<str>,
    pub test: AttrTest,
}

/// Inclusive bounds in a row's own units.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Span {
    pub lo: Option<Bound>,
    pub hi: Option<Bound>,
    /// Which of the two are whole numbers, that a coordinate of floats does
    /// not round to its labels.
    pub whole: [bool; 2],
}

/// A coordinate range's bounds for each stored unit of the coordinate.
#[derive(Clone, Debug)]
pub struct CoordRange {
    pub family: Family,
    /// The bounds of a row whose units this list does not name, and of
    /// every row when the range carries no units.
    pub native: Span,
    /// Bounds converted to each compatible stored unit. Some only for a
    /// unit-bearing range, whose rows of other units are not candidates.
    pub by_unit: Option<Vec<(Arc<str>, Span)>>,
    /// A bare range of numbers' bounds on rows holding the coordinate as
    /// times, in nanoseconds: `Patch.select` reads a number on a datetime
    /// as seconds since 1970 and on a duration as seconds, the same count
    /// (`_numbers_on_times`). None where no time is inside the range.
    pub times: Option<Span>,
}

impl Span {
    /// The bounds with the lesser first, where both are given.
    pub fn ordered(self) -> Span {
        match self {
            Span {
                lo: Some(a),
                hi: Some(b),
                whole: [first, second],
            } if a > b => Span {
                lo: Some(b),
                hi: Some(a),
                whole: [second, first],
            },
            other => other,
        }
    }
}

impl CoordRange {
    /// The range as a load orders its bounds: durations, and those in units.
    pub fn ordered(mut self) -> CoordRange {
        if self.family == Family::Dur || self.by_unit.is_some() {
            self.native = self.native.ordered();
        }
        for (_, span) in self.by_unit.iter_mut().flatten() {
            *span = std::mem::take(span).ordered();
        }
        self
    }

    /// The bounds that apply to a row holding the coordinate in `family`
    /// and these units, None where the row cannot match.
    pub fn span_for(&self, family: Family, units: Option<&str>) -> Option<&Span> {
        if family == self.family {
            return self.span(units);
        }
        let timed = self.family == Family::Num && matches!(family, Family::Time | Family::Dur);
        self.times.as_ref().filter(|_| timed)
    }

    /// The bounds that apply to a row of these units, None where the row
    /// cannot match.
    pub fn span(&self, units: Option<&str>) -> Option<&Span> {
        let Some(by_unit) = &self.by_unit else {
            return Some(&self.native);
        };
        match units {
            None | Some("") => Some(&self.native),
            Some(u) => by_unit.iter().find(|(x, _)| &**x == u).map(|(_, s)| s),
        }
    }
}

/// The refusal to select a spool by coordinates whose labels are booleans.
pub fn flags_refused(names: &str) -> String {
    format!(
        "A spool cannot select by {names}: the labels are booleans. Select on each patch, as by \
         spool.map(lambda p: p.select(...)), or store the labels as 0 and 1 and select a range \
         of them, such as (1, 1)."
    )
}

/// The labels a text coordinate is selected by.
#[derive(Clone, Debug)]
pub enum Labels {
    /// Any of these texts, and those one of the globs matches: the text
    /// before its first wildcard, which they all begin with, and it compiled.
    Any {
        texts: Vec<Arc<str>>,
        globs: Vec<(Arc<str>, Glob)>,
    },
    /// Those a pattern matches, its matches being asked of the rows of one
    /// label.
    Pattern(Arc<Matches>),
}

impl Labels {
    /// A label, or a glob.
    pub fn of(text: &str) -> Labels {
        let globs: Vec<_> = globs([text]).collect();
        let texts = match globs.is_empty() {
            true => vec![text.into()],
            false => vec![],
        };
        Labels::Any { texts, globs }
    }

    /// Those that equal one of these texts, or that one matches as a glob.
    pub fn among(texts: &[String]) -> Labels {
        Labels::Any {
            texts: texts.iter().map(|x| x.as_str().into()).collect(),
            globs: globs(texts.iter().map(String::as_str)).collect(),
        }
    }

    /// Whether a coordinate of these ends may hold one: any may where the
    /// ends are not known, and where they are one label it is exact.
    pub fn may_lie(&self, lo: Option<&str>, hi: Option<&str>) -> bool {
        let (Some(lo), Some(hi)) = (lo, hi) else {
            return true;
        };
        match self {
            Labels::Any { texts, globs } => {
                let near = |(start, glob): &(Arc<str>, Glob)| {
                    if lo == hi {
                        return glob.matches(lo);
                    }
                    let size = start.chars().count();
                    let begins = |x: &str| x.chars().take(size).cmp(start.chars());
                    begins(lo).is_le() && begins(hi).is_ge()
                };
                texts.iter().any(|x| (lo..=hi).contains(&&**x)) || globs.iter().any(near)
            }
            Labels::Pattern(found) => lo != hi || found.texts.contains(lo),
        }
    }
}

/// Those of these texts that are globs, each with the text before its first
/// wildcard.
fn globs<'a>(texts: impl IntoIterator<Item = &'a str>) -> impl Iterator<Item = (Arc<str>, Glob)> {
    texts.into_iter().filter_map(|text| {
        let at = text.find(['*', '?', '['])?;
        Some((text[..at].into(), Glob::parse(text)))
    })
}

/// A coordinate candidacy predicate.
#[derive(Clone, Debug)]
pub enum CoordTest {
    /// The envelope overlaps the range.
    Overlap(CoordRange),
    /// Text, whose ends leave room for one of the labels.
    Labels(Labels),
    /// The coordinate is held, in a family other than text where asked,
    /// with units among these (null units always qualify) where given.
    Exists {
        not_str: bool,
        units: Option<Vec<Arc<str>>>,
    },
}

#[derive(Clone, Debug)]
pub struct CoordPred {
    pub name: Arc<str>,
    pub test: CoordTest,
}

/// Any predicate a view composes.
#[derive(Clone, Debug)]
pub enum Pred {
    Attr(AttrPred),
    Coord(CoordPred),
}

/// A float compared as SQLite compares REAL values.
fn num_cmp(a: f64, b: f64) -> std::cmp::Ordering {
    a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal)
}

fn value_in(values: &AttrValues, i: usize, v: &Value) -> bool {
    if !values.is_valid(i) {
        return false;
    }
    match (values, v) {
        (AttrValues::Num(a), Value::Num(x)) => a.value(i) == *x,
        (AttrValues::Str(a), Value::Str(x)) => a.value(i) == &**x,
        (AttrValues::Bool(a), Value::Bool(x)) => a.value(i) == *x,
        (AttrValues::Ticks(a), Value::Ticks(x)) => a.value(i) == *x,
        _ => false,
    }
}

fn within(values: &AttrValues, i: usize, lo: &Option<Value>, hi: &Option<Value>) -> bool {
    use std::cmp::Ordering::{Greater, Less};
    if !values.is_valid(i) {
        return false;
    }
    let cmp = |v: &Value| -> Option<std::cmp::Ordering> {
        Some(match (values, v) {
            (AttrValues::Num(a), Value::Num(x)) => num_cmp(a.value(i), *x),
            (AttrValues::Str(a), Value::Str(x)) => a.value(i).cmp(&**x),
            (AttrValues::Bool(a), Value::Bool(x)) => a.value(i).cmp(x),
            (AttrValues::Ticks(a), Value::Ticks(x)) => a.value(i).cmp(x),
            _ => return None,
        })
    };
    let low = lo
        .as_ref()
        .is_none_or(|v| cmp(v).is_some_and(|o| o != Less));
    let high = hi
        .as_ref()
        .is_none_or(|v| cmp(v).is_some_and(|o| o != Greater));
    low && high
}

/// Which rows an attr predicate keeps, against the attr's columns.
fn attr_mask(rel: &Relation, pred: &AttrPred) -> Vec<bool> {
    let n = rel.len();
    if &*pred.name == "source_path" {
        let paths = &rel.rows.source_path;
        let values = AttrValues::Str(paths.clone());
        return (0..n)
            .map(|i| test_one(&values, Kind::Str, i, &pred.test))
            .collect();
    }
    let mut out = vec![false; n];
    for col in rel.attrs_named(&pred.name) {
        for (i, keep) in out.iter_mut().enumerate() {
            *keep = *keep || test_one(&col.values, col.kind, i, &pred.test);
        }
    }
    out
}

fn test_one(values: &AttrValues, kind: Kind, i: usize, test: &AttrTest) -> bool {
    match test {
        AttrTest::Eq(t) => t.kind == kind && value_in(values, i, &t.value),
        AttrTest::In(items) => items
            .iter()
            .any(|t| t.kind == kind && value_in(values, i, &t.value)),
        AttrTest::Glob(_, glob) => match values {
            AttrValues::Str(a) if a.is_valid(i) => glob.matches(a.value(i)),
            _ => false,
        },
        AttrTest::Any(tests) => tests.iter().any(|t| test_one(values, kind, i, t)),
        AttrTest::Range { kind: k, lo, hi } => *k == kind && within(values, i, lo, hi),
        AttrTest::Pattern(_) => matches!(values, AttrValues::Str(a) if a.is_valid(i)),
        AttrTest::Nothing => false,
    }
}

/// Whether row `i` of a coordinate column holds a bound's family value at
/// or past it.
fn bound_cmp(col: &Bounds, i: usize, b: &Bound) -> Option<std::cmp::Ordering> {
    if col.is_null(i) {
        return None;
    }
    Some(match (col, b) {
        (Bounds::Num(a), Bound::Num(x)) => num_cmp(a.value(i), *x),
        (Bounds::Ticks(a), Bound::Ticks(x)) => a.value(i).cmp(x),
        (Bounds::Str(a), Bound::Str(x)) => a.value(i).cmp(&**x),
        _ => return None,
    })
}

/// The least and greatest label of an evenly spaced coordinate of floats,
/// its step and its dtype, by which a bound may be one of the two.
pub struct Even<'a> {
    pub low: f64,
    pub high: f64,
    pub step: f64,
    pub dtype: &'a str,
}

impl Even<'_> {
    /// Whether a coordinate's selection takes a bound for its label `end`,
    /// the least or the greatest: one within rounding of a label is that
    /// label (`select::onto_grid`), and any other is placed to a ten
    /// billionth of a step.
    pub fn reaches(&self, end: f64, bound: f64, whole: bool) -> bool {
        let width = match self.dtype {
            "float32" => FloatTy::F32,
            "float64" => FloatTy::F64,
            _ => return false,
        };
        let step = self.step.abs();
        let slack = 2.0 * allowance(self.low.abs().max(self.high.abs()), step, width);
        let rounds = !whole && 2.0 * slack < step;
        (end - bound).abs() <= if rounds { slack } else { 5e-11 * step }
    }
}

/// Whether row `i`'s envelope overlaps a span, ends included, and an end
/// that a bound misses by rounding alone.
pub fn overlaps(col: &CoordCol, i: usize, span: &Span) -> bool {
    use std::cmp::Ordering::{self, Greater, Less};
    let meets = |ends: &Bounds, bound: &Option<Bound>, whole: bool, past: Ordering| {
        let Some(bound) = bound else { return true };
        let reached = || match (
            ends.get(i),
            bound,
            col.lo.get(i),
            col.hi.get(i),
            col.step.get(i),
        ) {
            (
                Some(Bound::Num(end)),
                Bound::Num(bound),
                Some(Bound::Num(low)),
                Some(Bound::Num(high)),
                Some(Bound::Num(step)),
            ) => {
                let dtype = text_at(&col.dtype, i);
                let even = Even {
                    low,
                    high,
                    step,
                    dtype,
                };
                even.reaches(end, *bound, whole)
            }
            _ => false,
        };
        bound_cmp(ends, i, bound).is_some_and(|o| o != past || reached())
    };
    let [lo, hi] = span.whole;
    meets(&col.hi, &span.lo, lo, Less) && meets(&col.lo, &span.hi, hi, Greater)
}

/// Which rows a coordinate candidacy predicate keeps.
fn coord_mask(rel: &Relation, pred: &CoordPred) -> Vec<bool> {
    let n = rel.len();
    let mut out = vec![false; n];
    for col in rel.coords_named(&pred.name) {
        for (i, keep) in out.iter_mut().enumerate() {
            if *keep || !col.held(i) {
                continue;
            }
            let units = col.units.is_valid(i).then(|| col.units.value(i));
            *keep = match &pred.test {
                CoordTest::Overlap(range) => {
                    let span = range.span_for(col.family, units);
                    span.is_some_and(|span| overlaps(col, i, span))
                }
                CoordTest::Labels(labels) => {
                    col.family == Family::Str && labels.may_lie(col.lo.text(i), col.hi.text(i))
                }
                CoordTest::Exists { not_str, units: ok } => {
                    !(*not_str && col.family == Family::Str)
                        && match (ok, units) {
                            (None, _) | (Some(_), None) => true,
                            (Some(ok), Some(u)) => ok.iter().any(|x| &**x == u),
                        }
                }
            };
        }
    }
    out
}

/// Which candidates every pattern's matches keep; None without patterns.
pub fn patterns(rel: &Relation, preds: &[Pred]) -> Option<Vec<bool>> {
    let mut out: Option<Vec<bool>> = None;
    for pred in preds {
        let Pred::Attr(p) = pred else { continue };
        let AttrTest::Pattern(set) = &p.test else {
            continue;
        };
        let matched = |values: &AttrValues, i: usize| match values {
            AttrValues::Str(a) => a.is_valid(i) && set.texts.contains(a.value(i)),
            _ => false,
        };
        let keep = out.get_or_insert_with(|| vec![true; rel.len()]);
        let paths = AttrValues::Str(rel.rows.source_path.clone());
        let cols: Vec<&AttrValues> = if &*p.name == "source_path" {
            vec![&paths]
        } else {
            rel.attrs_named(&p.name).map(|a| &a.values).collect()
        };
        for (i, k) in keep.iter_mut().enumerate() {
            *k &= cols.iter().any(|v| matched(v, i));
        }
    }
    out
}

/// Which rows every predicate keeps.
pub fn mask(rel: &Relation, preds: &[Pred]) -> Vec<bool> {
    let mut out = vec![true; rel.len()];
    for pred in preds {
        let one = match pred {
            Pred::Attr(p) => attr_mask(rel, p),
            Pred::Coord(p) => coord_mask(rel, p),
        };
        for (keep, this) in out.iter_mut().zip(one) {
            *keep &= this;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_patterns_matches_show_without_their_finder() {
        let matches = Matches {
            texts: HashSet::from([Arc::from("abc")]),
            finder: Arc::new(()),
        };
        assert_eq!(format!("{matches:?}"), r#"Matches { texts: {"abc"}, .. }"#);
    }

    #[test]
    fn ranges_of_durations_or_in_units_order_their_bounds() {
        let span = |lo, hi| Span {
            lo: Some(Bound::Num(lo)),
            hi: Some(Bound::Num(hi)),
            ..Span::default()
        };
        let ordered = |family, by_unit| {
            let native = span(3.0, 1.0);
            let times = None;
            CoordRange {
                family,
                native,
                by_unit,
                times,
            }
            .ordered()
        };
        assert_eq!(ordered(Family::Num, None).native, span(3.0, 1.0));
        assert_eq!(ordered(Family::Dur, None).native, span(1.0, 3.0));
        let both = ordered(Family::Num, Some(vec![("km".into(), span(30.0, 10.0))]));
        assert_eq!(both.native, span(1.0, 3.0));
        assert_eq!(both.by_unit, Some(vec![("km".into(), span(10.0, 30.0))]));
    }

    /// An attr predicate on `name`, as the sample's rows hold it.
    fn on(name: &str, test: AttrTest) -> Pred {
        Pred::Attr(AttrPred {
            name: name.into(),
            test,
        })
    }

    #[test]
    fn source_path_tests_the_rows_paths_and_other_names_their_attrs() {
        let rel = crate::relation::codec::tests::sample();
        let eq = |text: &str| {
            AttrTest::Eq(Typed {
                kind: Kind::Str,
                value: Value::Str(text.into()),
            })
        };
        assert_eq!(mask(&rel, &[on("source_path", eq("a.h5"))]), [true, false]);
        assert_eq!(mask(&rel, &[on("tag", eq("a"))]), [true, false]);
    }

    #[test]
    fn patterns_keep_only_their_matches() {
        let rel = crate::relation::codec::tests::sample();
        let pattern = |text: &str| {
            AttrTest::Pattern(Arc::new(Matches {
                texts: HashSet::from([Arc::from(text)]),
                finder: Arc::new(()),
            }))
        };
        let path = on("source_path", pattern("memorypatch://x"));
        assert_eq!(patterns(&rel, &[path]), Some(vec![false, true]));
        assert_eq!(
            patterns(&rel, &[on("tag", pattern("a"))]),
            Some(vec![true, false])
        );
        assert_eq!(patterns(&rel, &[on("tag", AttrTest::Nothing)]), None);
    }

    #[test]
    fn labels_lie_where_the_ends_of_a_coordinate_leave_room() {
        let some = |labels: &[&str]| {
            let labels: Vec<String> = labels.iter().map(|&x| x.into()).collect();
            Labels::among(&labels)
        };
        let pattern = Labels::Pattern(Arc::new(Matches {
            texts: HashSet::from([Arc::from("HHZ")]),
            finder: Arc::new(()),
        }));
        let lie = |labels: &Labels, lo, hi| labels.may_lie(Some(lo), Some(hi));
        for (labels, alone, between, beside) in [
            (Labels::of("HHZ"), "HHZ", ("HHE", "HHZ"), ("A", "HHN")),
            (some(&["B", "HHZ"]), "HHZ", ("HH", "HI"), ("C", "HHN")),
            (Labels::of("HH*"), "HHZ", ("A", "HHA"), ("HI", "Z")),
            (Labels::of("*Z"), "HHZ", ("A", "B"), ("a", "a")),
            (some(&["B", "HH*"]), "HHZ", ("A", "HHA"), ("HI", "Z")),
            (pattern, "HHZ", ("A", "B"), ("HHN", "HHN")),
        ] {
            assert!(lie(&labels, alone, alone), "{labels:?}");
            assert!(!lie(&labels, "BHN", "BHN"), "{labels:?}");
            assert!(lie(&labels, between.0, between.1), "{labels:?}");
            assert!(!lie(&labels, beside.0, beside.1), "{labels:?}");
            assert!(labels.may_lie(None, None), "{labels:?}");
        }
        assert!(!some(&[]).may_lie(Some("A"), Some("Z")));
        // a listed glob is a label too, though it matches no such text
        assert!(lie(&some(&["[A]"]), "[A]", "[A]") && !lie(&Labels::of("[A]"), "[A]", "[A]"));
    }
}
