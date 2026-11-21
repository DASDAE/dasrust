//! Candidate SQL: the predicates a view composes, lowered to a WHERE clause
//! over the index, each marked exact (SQL keeps the rows the evaluator
//! keeps on the stored envelopes) or a superset.

use rusqlite::types::Value as Param;

use crate::catalog::pred::{AttrPred, AttrTest, CoordPred, CoordTest, Pred, Span, Value};
use crate::index::meta::AttrMeta;
use crate::index::schema::quote;
use crate::relation::defs::Bound;
use crate::relation::{Family, Kind};

/// The joins every candidate query reads through.
pub const FROM: &str = "FROM patches p JOIN sources s ON s.source_row = p.source_row \
                        LEFT JOIN attrs a ON a.patch_row = p.patch_row ";

/// The source path as a relation presents it, base URI joined on.
pub const SOURCE_PATH: &str = "(CASE WHEN COALESCE(s.base_uri, '') = '' THEN s.source_path \
                               ELSE RTRIM(s.base_uri, '/') || '/' || s.source_path END)";

/// A WHERE clause and its parameters.
#[derive(Debug, Default)]
pub struct Where {
    pub clauses: Vec<String>,
    pub params: Vec<Param>,
    /// Every predicate lowered keeps exactly the rows the evaluator does.
    pub exact: bool,
}

impl Where {
    pub fn sql(&self) -> String {
        if self.clauses.is_empty() {
            "TRUE".into()
        } else {
            self.clauses.join(" AND ")
        }
    }

    fn add(&mut self, clause: String, params: impl IntoIterator<Item = Param>) {
        self.clauses.push(clause);
        self.params.extend(params);
    }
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

/// Lower every predicate; `attrs` is the index's `attr_meta`.
pub fn lower(preds: &[Pred], attrs: &[AttrMeta]) -> Where {
    let mut out = Where {
        exact: true,
        ..Where::default()
    };
    for pred in preds {
        match pred {
            Pred::Attr(p) => lower_attr(&mut out, p, attrs),
            Pred::Coord(p) => lower_coord(&mut out, p),
        }
    }
    out
}

/// The attrs columns of a name, by kind.
fn columns(name: &str, attrs: &[AttrMeta]) -> Vec<(Kind, String)> {
    if name == "source_path" {
        return vec![(Kind::Str, SOURCE_PATH.to_string())];
    }
    attrs
        .iter()
        .filter(|m| &*m.name == name)
        .filter_map(|m| Some((Kind::parse(&m.kind)?, format!("a.{}", quote(&m.column)))))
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
        AttrTest::Glob(p) => match col(Kind::Str) {
            Some(c) => out.add(format!("{c} GLOB ?"), [Param::Text(p.to_string())]),
            None => out.add("FALSE".into(), []),
        },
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
        AttrTest::OneOf(set) => match col(Kind::Str) {
            Some(c) => {
                let items: Vec<String> = set.iter().map(|s| json_string(s)).collect();
                let json = format!("[{}]", items.join(","));
                out.add(
                    format!("{c} IN (SELECT value FROM json_each(?))"),
                    [Param::Text(json)],
                );
            }
            None => out.add("FALSE".into(), []),
        },
        AttrTest::Nothing => out.add("FALSE".into(), []),
    }
}

/// A string as a JSON literal.
fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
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
    if let Some(lo) = &span.lo {
        clauses.push(format!("cd.{max} >= ?"));
        params.push(bound_param(lo));
    }
    if let Some(hi) = &span.hi {
        clauses.push(format!("cd.{min} <= ?"));
        params.push(bound_param(hi));
    }
    (clauses, params)
}

fn lower_coord(out: &mut Where, pred: &CoordPred) {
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
                }
                Some(units) => {
                    let mut branches = vec!["cd.units IS NULL".to_string()];
                    for (unit, span) in units {
                        let (c, p) = span_clauses(span, range.family);
                        let mut all = vec!["cd.units = ?".to_string()];
                        all.extend(c);
                        branches.push(format!("({})", all.join(" AND ")));
                        params.push(Param::Text(unit.to_string()));
                        params.extend(p);
                    }
                    conditions.push(format!("({})", branches.join(" OR ")));
                }
            }
        }
        CoordTest::Exists { not_str, units } => {
            if *not_str {
                conditions.push("cd.value_kind != 'str'".into());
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
