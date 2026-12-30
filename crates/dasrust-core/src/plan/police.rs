//! Conflicts among the attrs a partition carries (`_carried_columns`).

use std::collections::HashMap;

use arrow_array::Array;

use super::cells::{self, Key, factorized};
use super::output::Conflict;
use crate::err;
use crate::error::Result;
use crate::relation::{CoordCol, Relation};

/// The refusal of a conflict, by the dimension and the column in conflict.
pub const CONFLICT: &str = "Cannot merge on dim {} because {} holds conflicting values. \
    Consider using the `conflict` argument to loosen this restriction.";

/// Those of a frame's columns that `conflict` polices: the public ones but
/// the lineage ids and the chunked dimension's own envelope.
pub fn policed(columns: &[String], name: &str) -> Vec<String> {
    let skip = ["origin_id", "data_id", "patch_id", "processing_id"];
    (columns.iter())
        .filter(|c| !skip.contains(&c.as_str()))
        .filter(|c| {
            !["_min", "_max", "_step", "_units"]
                .iter()
                .any(|s| c.strip_suffix(s) == Some(name))
        })
        .cloned()
        .collect()
}

/// A frame column's values as group keys, as policing along `dim` reads
/// them: an envelope's, an attr's, a base column's.
pub fn column_values(rel: &Relation, column: &str, dim: &str, framed: bool) -> Vec<Key> {
    cells::envelope_values(rel, column, Some(dim), framed)
        .unwrap_or_else(|| cells::values(rel, column, framed))
}

/// A policed column's values along `dim` as dense codes, of the rows at
/// `positions`, each in the partition `row_part` gives it. A rider a row
/// holds unknown states what the first of its partition to state it does, as
/// loading compares the labels, and where none does only that it is held
/// (`_state_unknown_riders`). One value off the row's dimensions states no
/// step: it has one only if it was cut from several (`_with_single_steps`). A
/// dimension the row identifies is alike throughout its partition, whatever
/// ends the row states.
pub fn partition_codes(
    rel: &Relation,
    column: &str,
    dim: &str,
    (positions, row_part): (&[usize], &[usize]),
) -> Vec<i64> {
    let values = column_values(rel, column, dim, false);
    let stepped = column.strip_suffix("_step");
    let known = |i| coordinate_of(column).is_some_and(|name| identified(rel, name, i));
    let skip = |i| known(i) || stepped.is_some_and(|name| lone(rel, name, dim, i));
    let read = |&i: &usize| match skip(i) {
        true => &Key::Missing,
        false => &values[i],
    };
    let mut keys: Vec<&Key> = positions.iter().map(read).collect();
    let name = coordinate_of(column).filter(|n| rel.coords_named(n).next().is_some());
    let Some(name) = name else {
        return factorized(keys);
    };
    let blank = (0..keys.len()).filter(|&k| *keys[k] == Key::Missing);
    let unknown = blank.filter(|&k| rel.unknown_at(name, positions[k]));
    // its dimensions tell a rider that is held from one that is not
    let dims = |k: usize| {
        let mut held = rel.coords_named(name).filter(|c| c.held(positions[k]));
        Key::text(held.next().map(|c| c.dims.value(positions[k])))
    };
    let unknown: Vec<(usize, Key)> = unknown.map(|k| (k, dims(k))).collect();
    if unknown.is_empty() || unknown.len() == keys.len() {
        return factorized(keys);
    }
    let mut stated: HashMap<usize, &Key> = HashMap::new();
    for (k, key) in keys.iter().enumerate() {
        if **key != Key::Missing {
            stated.entry(row_part[k]).or_insert(key);
        }
    }
    for (k, held) in &unknown {
        keys[*k] = match stated.get(&row_part[*k]) {
            Some(key) => key,
            None if column.ends_with("_min") => held,
            None => &Key::Missing,
        };
    }
    factorized(keys)
}

/// Whether row `i` holds one value of the coordinate `name`, neither one of
/// its dimensions nor riding `dim`.
fn lone(rel: &Relation, name: &str, dim: &str, i: usize) -> bool {
    let one =
        |c: &CoordCol| !c.lies_on(i, dim) && c.lo.get(i).is_some_and(|x| c.hi.get(i) == Some(x));
    !rel.has_dim(i, name) && rel.coords_named(name).any(|c| c.held(i) && one(c))
}

/// Whether `name` is a dimension of row `i` that states its labels' identity.
pub fn identified(rel: &Relation, name: &str, i: usize) -> bool {
    let told = |(c, col): (usize, &CoordCol)| *col.name == *name && rel.identity(c, i).is_some();
    rel.has_dim(i, name) && rel.coords.iter().enumerate().any(told)
}

/// The coordinate an envelope column belongs to.
pub fn coordinate_of(column: &str) -> Option<&str> {
    ["_min", "_max", "_step"]
        .iter()
        .find_map(|e| column.strip_suffix(e))
}

/// Whether a row's dims own each policed column (`_coord_owner`).
fn owned(rel: &Relation, policed: &[String], i: usize, name: &str) -> Vec<bool> {
    let r = &rel.rows;
    let dims = if r.dims.is_valid(i) {
        r.dims.value(i)
    } else {
        ""
    };
    let mut names: Vec<&str> = dims.split(',').collect();
    names.push(name);
    policed
        .iter()
        .map(|c| {
            ["_min", "_max", "_step", "_units"]
                .iter()
                .any(|s| c.strip_suffix(s).is_some_and(|b| names.contains(&b)))
        })
        .collect()
}

/// Which policed columns each partition carries, `conflict` settling those
/// whose values differ within one: `codes(c)` gives column `c`'s values,
/// factorized per row of `row_part`; `firsts` are each partition's first
/// relation row. A conflict on a column the partition's dims own, or on
/// any public one under `Raise`, is refused, the first in output order.
pub fn carried(
    rel: &Relation,
    (name, policed): (&str, &[String]),
    (row_part, active): (&[usize], &[bool]),
    firsts: &[usize],
    codes: impl FnMut(usize) -> Vec<i64>,
    conflict: Conflict,
) -> Result<Vec<Vec<bool>>> {
    let owned: Vec<Vec<bool>> = firsts
        .iter()
        .map(|&i| owned(rel, policed, i, name))
        .collect();
    let (raising, keeps) = police(
        row_part,
        firsts.len(),
        active,
        (policed.len(), codes),
        &owned,
        |c| conflict == Conflict::Raise && !policed[c].starts_with('_'),
        conflict == Conflict::KeepFirst,
    );
    if let Some((_, c)) = raising {
        return Err(err!(CoordMerge, CONFLICT, name, policed[c].as_str()));
    }
    Ok(keeps)
}

/// Police each column's values within each active partition: `codes(c)`
/// gives column `c`'s values factorized per row (a missing value one code
/// like any other), asked for one column at a time, `owned[p][c]` whether
/// partition `p`'s dims own column `c`, `raises(c)` whether a conflict on
/// any other column `c` is refused. Returns the first conflict that raises,
/// as `(partition, column)` in output order, and whether each column (outer)
/// is carried by each partition (inner).
fn police(
    row_part: &[usize],
    n_parts: usize,
    active: &[bool],
    (columns, mut codes): (usize, impl FnMut(usize) -> Vec<i64>),
    owned: &[Vec<bool>],
    raises: impl Fn(usize) -> bool,
    keep_first: bool,
) -> (Option<(usize, usize)>, Vec<Vec<bool>>) {
    let mut keeps = vec![vec![true; n_parts]; columns];
    let mut raising: Option<(usize, usize)> = None;
    for c in 0..columns {
        let column = codes(c);
        let mut first: Vec<Option<i64>> = vec![None; n_parts];
        let mut differs = vec![false; n_parts];
        for (i, &code) in column.iter().enumerate() {
            let p = row_part[i];
            if !active[p] {
                continue;
            }
            match first[p] {
                None => first[p] = Some(code),
                Some(x) if x != code => differs[p] = true,
                _ => {}
            }
        }
        for p in 0..n_parts {
            let conflicted = differs[p] && active[p];
            if conflicted && (owned[p][c] || raises(c)) {
                let candidate = (p, c);
                if raising.is_none_or(|r| candidate < r) {
                    raising = Some(candidate);
                }
            }
            keeps[c][p] = !differs[p] || (conflicted && keep_first);
        }
    }
    (raising, keeps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relation::codec::tests::numeric;
    use crate::relation::strings;

    #[test]
    fn an_unknown_rider_is_held_and_matches_what_the_others_state() {
        let x: &[_] = &[("x", 0.0, 9.0, 1.0, 10), ("r", 5.0, 6.0, 1.0, 2)];
        // rows of two partitions: r unknown beside a stated one; unknown
        // beside a row without it
        let mut rel = numeric(&[(1, 0, x), (2, 1, x), (3, 2, x), (4, 3, &x[..1])]);
        rel.coords[1].dims = strings([Some("y"), Some("y"), Some("y"), None]);
        rel.forget(1, &[0, 2]);
        let parts = (&[0, 1, 2, 3][..], &[0, 0, 1, 1][..]);
        let codes = |column: &str| partition_codes(&rel, column, "x", parts);
        assert_eq!(codes("r_min"), [0, 0, 1, 2]);
        assert_eq!(codes("r_max"), [0, 0, 1, 1]);
    }

    #[test]
    fn ends_of_an_identified_dimension_do_not_conflict() {
        let row = |lo: f64| [("x", 0.0, 9.0, 1.0, 10), ("r", lo, 7.0, 1.0, 3)];
        let mut rel = numeric(&[(1, 0, &row(4.0)), (2, 1, &row(5.0))]);
        rel.rows.dims = strings([Some("x,r"); 2]);
        rel.coords[1].dims = strings([Some("r"); 2]);
        let codes = |rel: &Relation| partition_codes(rel, "r_min", "x", (&[0, 1], &[0, 0]));
        let key = |rel: &mut Relation, scheme: &str| {
            for def in &mut std::sync::Arc::make_mut(&mut rel.defs).items {
                def.key = std::sync::Arc::from(format!("{scheme}r"));
            }
        };
        key(&mut rel, "sum:");
        assert_eq!(codes(&rel), [0, 1]);
        key(&mut rel, "fp:");
        assert_eq!(codes(&rel), [0, 0]);
    }

    #[test]
    fn one_value_beside_the_dimensions_states_no_step() {
        let row = |lo: f64, hi: f64, step: f64| [("x", 0.0, 9.0, 1.0, 10), ("r", lo, hi, step, 1)];
        let rows = [row(5.0, 5.0, 2.0), row(5.0, 5.0, 1.0), row(5.0, 7.0, 1.0)];
        let mut rel = numeric(&[(1, 0, &rows[0]), (2, 1, &rows[1]), (3, 2, &rows[2])]);
        rel.rows.dims = strings([Some("x"); 3]);
        let on = |rel: &Relation| {
            let parts = (&[0, 1, 2][..], &[0, 0, 0][..]);
            partition_codes(rel, "r_step", "x", parts)
        };
        rel.coords[1].dims = strings([Some("y"); 3]);
        assert_eq!(on(&rel), [0, 0, 1]);
        // a dimension of one label keeps the step it states
        rel.rows.dims = strings([Some("x,r"); 3]);
        rel.coords[1].dims = strings([Some("r"); 3]);
        assert_eq!(on(&rel), [0, 1, 1]);
    }
}
