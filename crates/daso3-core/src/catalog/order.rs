//! Presentation order: sort keys over a relation, compared as SQLite
//! orders values (null, then numbers, integers and reals compared exactly,
//! then text), with ties broken by the source's ordinal and the row's id.

use std::cmp::Ordering;
use std::sync::Arc;

use arrow_array::Array;

use crate::relation::{AttrValues, Bounds, Family, Relation};

/// A user's sort, or a base's default.
#[derive(Clone, Debug, PartialEq)]
pub enum Order {
    /// A coordinate, by its minimum.
    Coord(Arc<str>, bool),
    /// An attr, by its first kind's value.
    Attr(Arc<str>, bool),
}

/// One sort key's value for a row.
#[derive(Clone, Debug, PartialEq)]
enum Key {
    Null,
    Int(i64),
    Real(f64),
    Text(Arc<str>),
}

fn rank(k: &Key) -> u8 {
    match k {
        Key::Null => 0,
        Key::Int(_) | Key::Real(_) => 1,
        Key::Text(_) => 2,
    }
}

fn cmp_key(a: &Key, b: &Key) -> Ordering {
    match (a, b) {
        (Key::Int(x), Key::Int(y)) => x.cmp(y),
        (Key::Real(x), Key::Real(y)) => x.partial_cmp(y).unwrap_or(Ordering::Equal),
        (Key::Int(x), Key::Real(y)) => cmp_int_real(*x, *y),
        (Key::Real(x), Key::Int(y)) => cmp_int_real(*y, *x).reverse(),
        (Key::Text(x), Key::Text(y)) => x.as_bytes().cmp(y.as_bytes()),
        _ => rank(a).cmp(&rank(b)),
    }
}

/// An integer against a real, exactly, as SQLite compares them.
fn cmp_int_real(i: i64, r: f64) -> Ordering {
    if r.is_nan() {
        return Ordering::Greater;
    }
    if r >= 9.223_372_036_854_776e18 {
        return Ordering::Less;
    }
    if r < -9.223_372_036_854_776e18 {
        return Ordering::Greater;
    }
    let t = r.trunc() as i64;
    match i.cmp(&t) {
        Ordering::Equal => (0.0f64)
            .partial_cmp(&(r - r.trunc()))
            .unwrap_or(Ordering::Equal),
        other => other,
    }
}

/// What a base knows of its coordinates, for the keys a sort needs.
#[derive(Clone, Debug, Default)]
pub struct Variants {
    /// Each coordinate name's kinds, in the index's order (num, str, time),
    /// and whether `time` is held as anything but absolute times.
    pub kinds: Vec<(Arc<str>, Vec<&'static str>)>,
    pub time_elsewhere: bool,
}

/// A coordinate's lower bound in one family's column, as SQLite holds it.
fn lo_key(rel: &Relation, name: &str, family: Option<Family>, i: usize) -> Key {
    for col in rel.coords_named(name) {
        if !col.held(i) || family.is_some_and(|f| f != col.family) {
            continue;
        }
        if col.lo.is_null(i) {
            return Key::Null;
        }
        return match &col.lo {
            Bounds::Num(a) => Key::Real(a.value(i)),
            Bounds::Ticks(a) => Key::Int(a.value(i)),
            Bounds::Str(a) => Key::Text(Arc::from(a.value(i))),
        };
    }
    Key::Null
}

/// The keys of one row under an order, each paired with its direction.
fn keys(rel: &Relation, order: &Order, variants: &Variants, i: usize) -> Vec<(Key, bool)> {
    match order {
        Order::Coord(name, asc) if &**name == "time" => {
            let hot = lo_key(rel, "time", Some(Family::Time), i);
            if !variants.time_elsewhere {
                return vec![(hot, *asc)];
            }
            // absolute times first, then every other kind on one key
            let missing = Key::Int((hot == Key::Null) as i64);
            let key = if hot == Key::Null {
                lo_key(rel, "time", None, i)
            } else {
                hot
            };
            vec![(missing, true), (key, *asc)]
        }
        Order::Coord(name, asc) if &**name == "distance" => {
            vec![(lo_key(rel, "distance", Some(Family::Num), i), *asc)]
        }
        Order::Coord(name, asc) => {
            let kinds = variants
                .kinds
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, k)| k.as_slice())
                .unwrap_or_default();
            kinds
                .iter()
                .map(|kind| {
                    let families: &[Family] = match *kind {
                        "num" => &[Family::Num],
                        "str" => &[Family::Str],
                        _ => &[Family::Time, Family::Dur],
                    };
                    let key = families
                        .iter()
                        .map(|f| lo_key(rel, name, Some(*f), i))
                        .find(|k| *k != Key::Null)
                        .unwrap_or(Key::Null);
                    (key, *asc)
                })
                .collect()
        }
        Order::Attr(name, asc) => {
            let key = match rel.attrs_named(name).next() {
                None => Key::Null,
                Some(col) if !col.values.is_valid(i) => Key::Null,
                Some(col) => match &col.values {
                    AttrValues::Num(a) => Key::Real(a.value(i)),
                    AttrValues::Str(a) => Key::Text(Arc::from(a.value(i))),
                    AttrValues::Bool(a) => Key::Int(a.value(i) as i64),
                    AttrValues::Ticks(a) => Key::Int(a.value(i)),
                },
            };
            vec![(key, *asc)]
        }
    }
}

/// The positions of the rows in an order; nulls last whatever the
/// direction, ties by ordinal and row id.
pub fn sorted(rel: &Relation, order: Option<&Order>, variants: &Variants) -> Vec<usize> {
    let n = rel.len();
    let keys: Vec<Vec<(Key, bool)>> = match order {
        Some(o) => (0..n).map(|i| keys(rel, o, variants, i)).collect(),
        None => vec![vec![]; n],
    };
    let ordinal = &rel.rows.ordinal;
    let ids = rel.rows.patch_row.values();
    let mut out: Vec<usize> = (0..n).collect();
    out.sort_by(|&a, &b| {
        for ((x, asc), (y, _)) in keys[a].iter().zip(&keys[b]) {
            let null = (*x == Key::Null).cmp(&(*y == Key::Null));
            if null != Ordering::Equal {
                return null;
            }
            let o = cmp_key(x, y);
            let o = if *asc { o } else { o.reverse() };
            if o != Ordering::Equal {
                return o;
            }
        }
        let oa = ordinal.is_valid(a).then(|| ordinal.value(a));
        let ob = ordinal.is_valid(b).then(|| ordinal.value(b));
        oa.cmp(&ob).then(ids[a].cmp(&ids[b]))
    });
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::relation::CoordCol;
    use crate::relation::codec::tests::{Held, numeric};
    use crate::relation::defs::{Bound, Def, Defs};

    /// Rows holding `name` from the low end given, in its bound's family
    /// (ticks as absolute times), or not holding it; ids from 1, one
    /// source.
    pub(crate) fn holding(name: &str, lows: &[Option<Bound>]) -> Relation {
        let empty: &[Held<'_>] = &[];
        let ids: Vec<(i64, i64, &[Held<'_>])> =
            (1..=lows.len() as i64).map(|k| (k, 0, empty)).collect();
        let mut rel = numeric(&ids);
        let mut defs = Defs::default();
        for family in [Family::Num, Family::Time] {
            let codes: Vec<Option<u32>> = lows
                .iter()
                .enumerate()
                .map(|(k, lo)| {
                    let lo = lo.clone().filter(|b| {
                        matches!(
                            (b, family),
                            (Bound::Num(_), Family::Num) | (Bound::Ticks(_), Family::Time)
                        )
                    })?;
                    Some(defs.code(Def {
                        key: Arc::from(format!("sum:{name}{k}").as_str()),
                        family,
                        dtype: None,
                        len: Some(1),
                        units: None,
                        exact: false,
                        min: Some(lo.clone()),
                        max: Some(lo),
                        step: None,
                        terms: None,
                        float: None,
                        run_count: Some(1),
                        direction: None,
                        runs: vec![],
                    }))
                })
                .collect();
            if codes.iter().any(Option::is_some) {
                let on = codes.iter().map(|c| c.map(|_| Arc::from(name))).collect();
                let dtypes = codes.iter().map(|_| None).collect();
                let col = CoordCol::of_defs(Arc::from(name), family, codes, on, dtypes, &defs);
                rel.coords.push(col);
            }
        }
        rel.defs = Arc::new(defs);
        rel
    }

    fn kinds(name: &str, kinds: &[&'static str], time_elsewhere: bool) -> Variants {
        Variants {
            kinds: vec![(Arc::from(name), kinds.to_vec())],
            time_elsewhere,
        }
    }

    #[test]
    fn rows_sort_by_their_key_with_nulls_last_either_way() {
        let x = |lo| Some(Bound::Num(lo));
        let rel = holding("x", &[x(4.0), None, x(0.0), x(2.0)]);
        let variants = kinds("x", &["num"], false);
        let by = |asc| sorted(&rel, Some(&Order::Coord("x".into(), asc)), &variants);
        assert_eq!(by(true), [2, 3, 0, 1]);
        assert_eq!(by(false), [0, 3, 2, 1]);
    }

    #[test]
    fn time_sorts_absolute_times_before_its_other_kinds() {
        let (num, tick) = (|x| Some(Bound::Num(x)), |t| Some(Bound::Ticks(t)));
        let rel = holding("time", &[num(5.0), tick(100), num(3.0), None]);
        let variants = kinds("time", &["num", "time"], true);
        let by = |asc| sorted(&rel, Some(&Order::Coord("time".into(), asc)), &variants);
        assert_eq!(by(true), [1, 2, 0, 3]);
        // descending keeps the absolute times first
        assert_eq!(by(false), [1, 0, 2, 3]);
    }

    #[test]
    fn distance_sorts_by_its_numbers_alone() {
        let tick = |t| Some(Bound::Ticks(t));
        let rel = holding("distance", &[tick(20), tick(10), Some(Bound::Num(5.0))]);
        let variants = kinds("distance", &["num", "time"], false);
        let order = Order::Coord("distance".into(), true);
        // rows holding it as times have no number: last, by their ids
        assert_eq!(sorted(&rel, Some(&order), &variants), [2, 0, 1]);
    }

    #[test]
    fn integers_and_reals_compare_exactly() {
        assert_eq!(cmp_int_real(1, 1.5), Ordering::Less);
        assert_eq!(cmp_int_real(2, 1.5), Ordering::Greater);
        assert_eq!(cmp_int_real(1, 1.0), Ordering::Equal);
        assert_eq!(cmp_int_real(-1, -1.5), Ordering::Greater);
        assert_eq!(cmp_int_real(i64::MAX, 9.3e18), Ordering::Less);
        assert_eq!(cmp_int_real(i64::MIN, -9.3e18), Ordering::Greater);
        // -2**63 is an integer and a real alike
        assert_eq!(
            cmp_int_real(i64::MIN, -9.223_372_036_854_776e18),
            Ordering::Equal
        );
        // SQLite holds a NaN as NULL, which sorts before every integer
        assert_eq!(cmp_int_real(i64::MIN, f64::NAN), Ordering::Greater);
        assert_eq!(
            cmp_key(&Key::Int(5), &Key::Text("a".into())),
            Ordering::Less
        );
    }
}
