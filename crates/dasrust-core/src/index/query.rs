//! Candidate SQL: the predicates a view composes, lowered to a WHERE clause
//! over the index that keeps the rows the evaluator keeps on the stored
//! envelopes; a pattern's is a superset, which the view narrows itself.

use rusqlite::types::Value as Param;

use crate::catalog::pred::{AttrPred, AttrTest, CoordPred, CoordTest, Pred, Span, Value};
use crate::catalog::view::AttrMeta;
use crate::index::schema::quote;
use crate::relation::defs::Bound;
use crate::relation::{Family, Kind};
use crate::values::glob::sqlite;
use crate::values::ids::Json;

/// The joins every candidate query reads through.
pub const FROM: &str = "FROM patches p JOIN sources s ON s.source_row = p.source_row \
                        LEFT JOIN attrs a ON a.patch_row = p.patch_row ";

/// Time order over the patches table's copy of the time envelope: absolute
/// times by their start, then the rest; ties by the source's ordinal, then
/// the row. `NULLS LAST` rather than an `IS NULL` key, so SQLite reads it
/// from `idx_patches_time`.
pub const TIME_ORDER: &str = "ORDER BY p.time_min NULLS LAST, s.ordinal, p.patch_row";

/// The source path as a relation presents it, base URI joined on.
pub const SOURCE_PATH: &str = "(CASE WHEN COALESCE(s.base_uri, '') = '' THEN s.source_path \
                               ELSE RTRIM(s.base_uri, '/') || '/' || s.source_path END)";

/// A WHERE clause and its parameters.
#[derive(Debug, Default)]
pub struct Where {
    pub clauses: Vec<String>,
    pub params: Vec<Param>,
}

impl Where {
    pub fn sql(&self) -> String {
        if self.clauses.is_empty() {
            "TRUE".into()
        } else {
            self.clauses.join(" AND ")
        }
    }

    /// Keep the patches of these rows.
    pub fn among(&mut self, rows: &[i64]) {
        let clause = "p.patch_row IN (SELECT value FROM json_each(?))";
        self.add(clause.into(), [listed(rows)]);
    }

    /// Keep the patches holding `name` by one of these definitions.
    pub fn defined(&mut self, name: &str, defs: &[i64]) {
        let clause = "p.patch_row IN (SELECT patch_row FROM patch_coords WHERE coord_name = ? \
                      AND coord_row IN (SELECT value FROM json_each(?)))";
        self.add(clause.into(), [Param::Text(name.into()), listed(defs)]);
    }

    fn add(&mut self, clause: String, params: impl IntoIterator<Item = Param>) {
        self.clauses.push(clause);
        self.params.extend(params);
    }
}

/// Ids as `json_each` reads them.
fn listed(ids: &[i64]) -> Param {
    let ids: Vec<String> = ids.iter().map(i64::to_string).collect();
    Param::Text(format!("[{}]", ids.join(",")))
}

fn param(value: &Value) -> Param {
    match value {
        Value::Num(x) => Param::Real(*x),
        Value::Str(s) => Param::Text(s.to_string()),
        Value::Bool(b) => Param::Integer(*b as i64),
        Value::Ticks(t) => Param::Integer(*t),
    }
}

fn bound_param(bound: &Bound) -> Param {
    match bound {
        Bound::Num(x) => Param::Real(*x),
        Bound::Ticks(t) => Param::Integer(*t),
        Bound::Str(s) => Param::Text(s.to_string()),
    }
}

/// Lower every predicate; `attrs` is the index's `attr_meta`, `span` its
/// `max_time_span`, which bounds where an absolute-time overlap can start. A
/// test of labels is left to the caller, as SQL has no words for it.
pub fn lower(preds: &[Pred], attrs: &[AttrMeta], span: Option<i64>) -> Where {
    let mut out = Where::default();
    for pred in preds {
        match pred {
            Pred::Attr(p) => lower_attr(&mut out, p, attrs),
            Pred::Coord(p) => lower_coord(&mut out, p, span),
        }
    }
    out
}

/// The SQL of an attr's column, as its loaded patch states it (`_attr_expr`):
/// the table holds a data id as the file states it, and folders that state
/// attrs give the patch another.
pub fn attr_expr(attr: &AttrMeta) -> String {
    let stored = format!("a.{}", quote(&attr.column));
    match (&*attr.name, &*attr.kind) {
        ("data_id", "str") => format!(
            "(CASE WHEN s.path_attrs IS NULL THEN {stored} \
             ELSE hive_data_id({stored}, s.path_attrs) END)"
        ),
        _ => stored,
    }
}

/// The attrs columns of a name, by kind.
fn columns(name: &str, attrs: &[AttrMeta]) -> Vec<(Kind, String)> {
    if name == "source_path" {
        return vec![(Kind::Str, SOURCE_PATH.to_string())];
    }
    attrs
        .iter()
        .filter(|m| &*m.name == name)
        .filter_map(|m| Some((Kind::parse(&m.kind)?, attr_expr(m))))
        .collect()
}

fn lower_attr(out: &mut Where, pred: &AttrPred, attrs: &[AttrMeta]) {
    let cols = columns(&pred.name, attrs);
    let col = |kind: Kind| {
        cols.iter()
            .find(|(k, _)| *k == kind)
            .map(|(_, c)| c.clone())
    };
    match &pred.test {
        AttrTest::Eq(t) => match col(t.kind) {
            Some(c) => out.add(format!("{c} = ?"), [param(&t.value)]),
            None => out.add("FALSE".into(), []),
        },
        AttrTest::In(items) => {
            let mut branches = vec![];
            let mut params = vec![];
            for (kind, c) in &cols {
                let vals: Vec<Param> = items
                    .iter()
                    .filter(|t| t.kind == *kind)
                    .map(|t| param(&t.value))
                    .collect();
                if vals.is_empty() {
                    continue;
                }
                let marks = vec!["?"; vals.len()].join(", ");
                branches.push(format!("{c} IN ({marks})"));
                params.extend(vals);
            }
            if branches.is_empty() {
                out.add("FALSE".into(), []);
            } else {
                out.add(format!("({})", branches.join(" OR ")), params);
            }
        }
        AttrTest::Glob(p, _) => match col(Kind::Str) {
            Some(c) => out.add(format!("{c} GLOB ?"), [Param::Text(sqlite(p).into())]),
            None => out.add("FALSE".into(), []),
        },
        AttrTest::Any(tests) => {
            let mut branches = vec![];
            let globs: Vec<Json> = (tests.iter())
                .filter_map(|test| match test {
                    AttrTest::Glob(p, _) => Some(Json::str(&*sqlite(p))),
                    _ => None,
                })
                .collect();
            if let (false, Some(c)) = (globs.is_empty(), col(Kind::Str)) {
                // one branch, since SQLite bounds how deep an OR may go
                branches.push(format!(
                    "EXISTS (SELECT 1 FROM json_each(?) g WHERE {c} GLOB g.value)"
                ));
                let globs = Json::List(globs).compact();
                out.params.push(Param::Text(globs));
            }
            for test in tests {
                if let AttrTest::Glob(..) = test {
                    continue;
                }
                let mut one = Where::default();
                let pred = AttrPred {
                    name: pred.name.clone(),
                    test: test.clone(),
                };
                lower_attr(&mut one, &pred, attrs);
                branches.push(format!("({})", one.sql()));
                out.params.extend(one.params);
            }
            match branches.is_empty() {
                true => out.add("FALSE".into(), []),
                false => out.clauses.push(format!("({})", branches.join(" OR "))),
            }
        }
        AttrTest::Range { kind, lo, hi } => match col(*kind) {
            Some(c) => {
                for (bound, op) in [(lo, ">="), (hi, "<=")] {
                    if let Some(v) = bound {
                        out.add(format!("{c} {op} ?"), [param(v)]);
                    }
                }
            }
            None => out.add("FALSE".into(), []),
        },
        AttrTest::Pattern(_) => match col(Kind::Str) {
            Some(c) => out.add(format!("{c} IS NOT NULL"), []),
            None => out.add("FALSE".into(), []),
        },
        AttrTest::Nothing => out.add("FALSE".into(), []),
    }
}

/// The earliest start a patch ending at or after `lo` can have, `span` the
/// longest any patch spans: saying so keeps every row and lets SQLite seek
/// `idx_patches_time`. A saturated span states no bound, nor does a start
/// before what int64 holds.
fn earliest_start(lo: &Option<Bound>, span: Option<i64>) -> Option<i64> {
    let (Some(Bound::Ticks(lo)), Some(span)) = (lo, span) else {
        return None;
    };
    if span == i64::MAX {
        return None;
    }
    lo.checked_sub(span).filter(|start| *start > i64::MIN)
}

fn envelope_columns(family: Family) -> (&'static str, &'static str) {
    match family {
        Family::Num => ("min_float", "max_float"),
        Family::Time | Family::Dur => ("min_int", "max_int"),
        Family::Str => ("min_str", "max_str"),
    }
}

fn span_clauses(span: &Span, family: Family) -> (Vec<String>, Vec<Param>) {
    let (min, max) = envelope_columns(family);
    let mut clauses = vec![];
    let mut params = vec![];
    let [lo, hi] = span.whole;
    for (column, op, bound, whole) in [(max, ">=", &span.lo, lo), (min, "<=", &span.hi, hi)] {
        let Some(bound) = bound else { continue };
        let met = format!("cd.{column} {op} ?");
        if family != Family::Num {
            clauses.push(met);
            params.push(bound_param(bound));
            continue;
        }
        // what `Even::reaches` adds lies within half a step
        clauses.push(format!(
            "({met} OR (cd.is_exact AND abs(cd.{column} - ?) < abs(cd.step_float) / 2 AND \
             reaches_end(cd.{column}, ?, ?, cd.min_float, cd.max_float, cd.step_float, pc.dtype)))"
        ));
        params.extend(std::iter::repeat_n(bound_param(bound), 3));
        params.push(Param::Integer(whole.into()));
    }
    (clauses, params)
}

fn lower_coord(out: &mut Where, pred: &CoordPred, span: Option<i64>) {
    let mut conditions = vec!["pc.coord_name = ?".to_string()];
    let mut params = vec![Param::Text(pred.name.to_string())];
    match &pred.test {
        CoordTest::Overlap(range) => {
            if &*pred.name == "time" && range.family == Family::Time && range.by_unit.is_none() {
                // the patches table copies the absolute time envelope
                for (bound, col, op) in [
                    (&range.native.lo, "time_max", ">="),
                    (&range.native.hi, "time_min", "<="),
                ] {
                    if let Some(b) = bound {
                        out.add(format!("p.{col} {op} ?"), [bound_param(b)]);
                    }
                }
                if let Some(start) = earliest_start(&range.native.lo, span) {
                    out.add("p.time_min >= ?".into(), [Param::Integer(start)]);
                }
                return;
            }
            conditions.push("cd.value_kind = ?".into());
            params.push(Param::Text(range.family.kind().into()));
            if matches!(range.family, Family::Time | Family::Dur) {
                conditions.push("cd.is_relative = ?".into());
                params.push(Param::Integer((range.family == Family::Dur) as i64));
            }
            match &range.by_unit {
                None => {
                    let (c, p) = span_clauses(&range.native, range.family);
                    conditions.extend(c);
                    params.extend(p);
                    if let Some(times) = &range.times {
                        // numbers meet definitions held as times, in seconds
                        // (`_numbers_on_times`)
                        let numbers = conditions.split_off(1).join(" AND ");
                        let (mut c, p) = span_clauses(times, Family::Time);
                        c.insert(0, "cd.value_kind = 'time'".into());
                        conditions.push(format!("(({numbers}) OR ({}))", c.join(" AND ")));
                        params.extend(p);
                    }
                }
                Some(units) => {
                    let mut branches = vec![];
                    // rows without units compare with the bounds' SI values
                    let unitless = [("cd.units IS NULL", None, &range.native)];
                    let stated = units
                        .iter()
                        .map(|(u, span)| ("cd.units = ?", Some(u), span));
                    for (is, unit, span) in unitless.into_iter().chain(stated) {
                        let (c, p) = span_clauses(span, range.family);
                        let all = [vec![is.to_string()], c].concat();
                        branches.push(format!("({})", all.join(" AND ")));
                        params.extend(unit.map(|u| Param::Text(u.to_string())));
                        params.extend(p);
                    }
                    conditions.push(format!("({})", branches.join(" OR ")));
                }
            }
        }
        CoordTest::Labels(_) => return,
        CoordTest::Exists { without, units } => {
            for family in without {
                conditions.push(format!("cd.value_kind != '{}'", family.kind()));
            }
            if let Some(units) = units {
                if units.is_empty() {
                    conditions.push("cd.units IS NULL".into());
                } else {
                    let marks = vec!["?"; units.len()].join(", ");
                    conditions.push(format!("(cd.units IS NULL OR cd.units IN ({marks}))"));
                    params.extend(units.iter().map(|u| Param::Text(u.to_string())));
                }
            }
        }
    }
    out.add(
        format!(
            "p.patch_row IN (SELECT pc.patch_row FROM patch_coords pc JOIN coord_defs cd \
             ON cd.coord_row = pc.coord_row WHERE {})",
            conditions.join(" AND ")
        ),
        params,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::pred::CoordRange;
    use crate::index::schema::create_statements;

    fn narrow(lo: i64, hi: i64) -> Vec<Pred> {
        let native = Span {
            lo: Some(Bound::Ticks(lo)),
            hi: Some(Bound::Ticks(hi)),
            ..Span::default()
        };
        let range = CoordRange {
            family: Family::Time,
            native,
            by_unit: None,
            times: None,
        };
        vec![Pred::Coord(CoordPred {
            name: "time".into(),
            test: CoordTest::Overlap(range),
        })]
    }

    #[test]
    fn the_span_bounds_a_start_within_int64() {
        let at = |lo: i64, span: i64| earliest_start(&Some(Bound::Ticks(lo)), Some(span));
        assert_eq!(at(100, 30), Some(70));
        assert_eq!(at(100, i64::MAX), None);
        assert_eq!(at(i64::MIN + 5, 5), None);
        assert_eq!(at(i64::MIN + 5, 4), Some(i64::MIN + 1));
        assert_eq!(earliest_start(&None, Some(5)), None);
    }

    #[test]
    fn a_narrow_time_selection_seeks_the_time_index() {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        for sql in create_statements() {
            conn.execute_batch(&sql).unwrap();
        }
        let plan = |span| {
            let cond = lower(&narrow(1000, 2000), &[], span);
            let sql = format!(
                "EXPLAIN QUERY PLAN SELECT p.patch_row {FROM}WHERE {} {TIME_ORDER}",
                cond.sql()
            );
            let mut stmt = conn.prepare(&sql).unwrap();
            let rows = stmt
                .query_map(rusqlite::params_from_iter(cond.params.iter()), |r| {
                    r.get::<_, String>(3)
                })
                .unwrap();
            rows.collect::<rusqlite::Result<Vec<_>>>()
                .unwrap()
                .join("; ")
        };
        let bounded = plan(Some(60));
        assert!(
            bounded.contains("USING INDEX idx_patches_time (time_min>? AND time_min<?)"),
            "{bounded}"
        );
        // a saturated span reads everything before the end
        let unbounded = plan(Some(i64::MAX));
        assert!(
            unbounded.contains("idx_patches_time (time_min<?)"),
            "{unbounded}"
        );
    }

    #[test]
    fn a_time_held_as_numbers_is_found_through_its_definition() {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        crate::index::conn::add_functions(&conn).unwrap();
        for sql in create_statements() {
            conn.execute_batch(&sql).unwrap();
        }
        // seconds from 0 to 10, which the patches table does not copy
        conn.execute_batch(
            "INSERT INTO sources (source_row, base_uri, source_path) VALUES (1, '', 'a.h5'); \
             INSERT INTO patches (patch_row, source_row, dims) VALUES (1, 1, 'time'); \
             INSERT INTO coord_defs (coord_row, def_key, value_kind, is_exact, min_float, \
             max_float) VALUES (1, 'k', 'num', 0, 0.0, 10.0); \
             INSERT INTO patch_coords (patch_row, coord_name, coord_dims, coord_row) \
             VALUES (1, 'time', 'time', 1)",
        )
        .unwrap();
        let span = |lo, hi| Span {
            lo: Some(Bound::Num(lo)),
            hi: Some(Bound::Num(hi)),
            ..Span::default()
        };
        let kept = |native, by_unit| -> Vec<i64> {
            let range = CoordRange {
                family: Family::Num,
                native,
                by_unit,
                times: None,
            };
            let pred = Pred::Coord(CoordPred {
                name: "time".into(),
                test: CoordTest::Overlap(range),
            });
            let cond = lower(&[pred], &[], Some(0));
            let sql = format!("SELECT p.patch_row {FROM}WHERE {}", cond.sql());
            let mut stmt = conn.prepare(&sql).unwrap();
            stmt.query_map(rusqlite::params_from_iter(cond.params.iter()), |r| r.get(0))
                .unwrap()
                .collect::<rusqlite::Result<_>>()
                .unwrap()
        };
        assert_eq!(kept(span(5.0, 20.0), None), [1]);
        // of a range in units, a row without any is held to the bare numbers
        let in_units = || Some(vec![("ms".into(), span(0.0, 1.0))]);
        assert_eq!(kept(span(5.0, 20.0), in_units()), [1]);
        assert!(kept(span(11.0, 20.0), in_units()).is_empty());
    }

    #[test]
    fn a_test_of_a_kind_the_index_lacks_keeps_nothing() {
        use crate::catalog::pred::{Matches, Typed};
        use crate::values::glob::Glob;
        use std::sync::Arc;
        let held = |kind: &str| {
            [AttrMeta {
                name: "mark".into(),
                kind: kind.into(),
                column: format!("mark__{kind}").into(),
                units: None,
            }]
        };
        let num = |x| Typed {
            kind: Kind::Num,
            value: Value::Num(x),
        };
        let text = Typed {
            kind: Kind::Str,
            value: Value::Str("t1".into()),
        };
        let lowered = |test, attrs: &[AttrMeta]| {
            let pred = Pred::Attr(AttrPred {
                name: "mark".into(),
                test,
            });
            let cond = lower(&[pred], attrs, None);
            (cond.sql(), cond.params.len())
        };
        let pattern = Arc::new(Matches {
            texts: Default::default(),
            finder: Arc::new(()),
        });
        let range = AttrTest::Range {
            kind: Kind::Num,
            lo: Some(Value::Num(0.0)),
            hi: None,
        };
        let nothing = [
            (AttrTest::Eq(num(1.0)), held("str")),
            (AttrTest::In(vec![num(1.0)]), held("str")),
            (range, held("str")),
            (AttrTest::Glob("t*".into(), Glob::parse("t*")), held("bool")),
            (AttrTest::Pattern(pattern), held("bool")),
        ];
        for (test, attrs) in nothing {
            assert_eq!(lowered(test, &attrs), ("FALSE".to_string(), 0));
        }
        // a list across kinds asks each column held for its own kind's items
        let among = AttrTest::In(vec![num(1.0), text.clone()]);
        let want = "(a.\"mark__str\" IN (?))".to_string();
        assert_eq!(lowered(among, &held("str")), (want, 1));
        // any of several tests is each, its parameters in its place, and the
        // globs among them one
        let glob = AttrTest::Glob("t*".into(), Glob::parse("t*"));
        let any = AttrTest::Any(vec![AttrTest::In(vec![text]), glob, AttrTest::Eq(num(1.0))]);
        let want = "(EXISTS (SELECT 1 FROM json_each(?) g WHERE a.\"mark__str\" GLOB g.value) \
                    OR ((a.\"mark__str\" IN (?))) OR (FALSE))";
        assert_eq!(lowered(any, &held("str")), (want.to_string(), 2));
        assert_eq!(lowered(AttrTest::Any(vec![]), &held("str")).0, "FALSE");
    }
}
