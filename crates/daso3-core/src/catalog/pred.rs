//! Predicates, and their evaluation over a relation: the one evaluator
//! that decides for every base. SQL only narrows a directory's candidates.

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::Array;

use crate::relation::defs::Bound;
use crate::relation::{AttrValues, CoordCol, Family, Kind, Relation};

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
    /// A string matching SQLite's GLOB.
    Glob(Arc<str>),
    /// Within inclusive bounds of one kind.
    Range {
        kind: Kind,
        lo: Option<Value>,
        hi: Option<Value>,
    },
    /// A string a pattern matches, these being its matches the edge found.
    /// Any string is a candidate; the matches are kept once the candidates
    /// are presented (`patterns`), as dascore applies a regex to its frame.
    Pattern(Arc<HashSet<Arc<str>>>),
    /// Nothing matches.
    Nothing,
}

/// One attr predicate; `source_path` names the presented path.
#[derive(Clone, Debug)]
pub struct AttrPred {
    pub name: Arc<str>,
    pub test: AttrTest,
}

/// Inclusive bounds in a row's own units.
#[derive(Clone, Debug, PartialEq)]
pub struct Span {
    pub lo: Option<Bound>,
    pub hi: Option<Bound>,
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
}

impl CoordRange {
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

/// A coordinate candidacy predicate.
#[derive(Clone, Debug)]
pub enum CoordTest {
    /// The envelope overlaps the range.
    Overlap(CoordRange),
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

/// SQLite's GLOB: `*`, `?` and `[...]` classes, case sensitive, whole string.
pub fn glob(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    glob_at(&p, &t)
}

fn glob_at(p: &[char], t: &[char]) -> bool {
    let (mut pi, mut ti) = (0, 0);
    let mut star: Option<(usize, usize)> = None;
    while ti < t.len() {
        if pi < p.len() {
            match p[pi] {
                '*' => {
                    star = Some((pi, ti));
                    pi += 1;
                    continue;
                }
                '?' => {
                    pi += 1;
                    ti += 1;
                    continue;
                }
                '[' => {
                    // a class that never closes matches nothing, as in SQLite
                    let Some((matched, next)) = class(p, pi, t[ti]) else {
                        return false;
                    };
                    if matched {
                        pi = next;
                        ti += 1;
                        continue;
                    }
                }
                c if c == t[ti] => {
                    pi += 1;
                    ti += 1;
                    continue;
                }
                _ => {}
            }
        }
        match star {
            Some((sp, st)) => {
                pi = sp + 1;
                ti = st + 1;
                star = Some((sp, st + 1));
            }
            None => return false,
        }
    }
    p[pi..].iter().all(|&c| c == '*')
}

/// Whether `c` is in the class opening at `p[at]`, and where the class
/// ends; None where the class never closes. Read as SQLite reads one: a
/// leading `]` is a member, and `-` ranges from the member before it.
fn class(p: &[char], at: usize, c: char) -> Option<(bool, usize)> {
    let mut i = at + 1;
    let negate = p.get(i) == Some(&'^');
    if negate {
        i += 1;
    }
    let mut matched = false;
    if p.get(i) == Some(&']') {
        matched = c == ']';
        i += 1;
    }
    let mut prior: Option<char> = None;
    loop {
        let x = *p.get(i)?;
        if x == ']' {
            return Some((matched != negate, i + 1));
        }
        let next = p.get(i + 1).copied();
        if x == '-' && prior.is_some() && next.is_some_and(|n| n != ']') {
            let high = next.expect("checked above");
            matched |= prior.is_some_and(|low| low <= c && c <= high);
            prior = None;
            i += 2;
        } else {
            matched |= x == c;
            prior = Some(x);
            i += 1;
        }
    }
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
pub fn attr_mask(rel: &Relation, pred: &AttrPred) -> Vec<bool> {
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
        AttrTest::Glob(p) => match values {
            AttrValues::Str(a) if a.is_valid(i) => glob(p, a.value(i)),
            _ => false,
        },
        AttrTest::Range { kind: k, lo, hi } => *k == kind && within(values, i, lo, hi),
        AttrTest::Pattern(_) => matches!(values, AttrValues::Str(a) if a.is_valid(i)),
        AttrTest::Nothing => false,
    }
}

/// Whether row `i` of a coordinate column holds a bound's family value at
/// or past it.
fn bound_cmp(col: &crate::relation::Bounds, i: usize, b: &Bound) -> Option<std::cmp::Ordering> {
    use crate::relation::Bounds;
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

/// Whether row `i`'s envelope overlaps a span, ends included.
pub fn overlaps(col: &CoordCol, i: usize, span: &Span) -> bool {
    use std::cmp::Ordering::{Greater, Less};
    let low = span
        .lo
        .as_ref()
        .is_none_or(|lo| bound_cmp(&col.hi, i, lo).is_some_and(|o| o != Less));
    let high = span
        .hi
        .as_ref()
        .is_none_or(|hi| bound_cmp(&col.lo, i, hi).is_some_and(|o| o != Greater));
    low && high
}

/// Which rows a coordinate candidacy predicate keeps.
pub fn coord_mask(rel: &Relation, pred: &CoordPred) -> Vec<bool> {
    let n = rel.len();
    let mut out = vec![false; n];
    for col in rel.coords_named(&pred.name) {
        for (i, keep) in out.iter_mut().enumerate() {
            if *keep || !col.held(i) {
                continue;
            }
            let units = col.units.is_valid(i).then(|| col.units.value(i));
            *keep = match &pred.test {
                // a unit-bearing range leaves rows without units to the
                // replay, as SQL does
                CoordTest::Overlap(range) => {
                    range.family == col.family
                        && ((range.by_unit.is_some() && units.is_none_or(str::is_empty))
                            || range.span(units).is_some_and(|s| overlaps(col, i, s)))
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
            AttrValues::Str(a) => a.is_valid(i) && set.contains(a.value(i)),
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
    use super::glob;

    #[test]
    fn glob_matches_sqlite() {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        let patterns = [
            "some*", "a?c", "[a-c]x", "[^a-c]x", "*", "?", "a*b*c", "[]]", "[", "[a-", "*[0-9]",
            "x[*]y", "ab", "",
        ];
        let texts = [
            "some_tag", "Some_tag", "abc", "bx", "dx", "", "aXbYc", "]", "[", "x*y", "a5", "ab",
            "é",
        ];
        for p in patterns {
            for t in texts {
                let sql: bool = conn
                    .query_row("SELECT ? GLOB ?", [t, p], |r| r.get(0))
                    .unwrap();
                assert_eq!(glob(p, t), sql, "{t:?} GLOB {p:?}");
            }
        }
    }
}
