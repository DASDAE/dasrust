//! Conflicts among the attrs a partition carries (`_carried_columns`).

use std::collections::HashMap;

use arrow_array::Array;

use super::cells::{self, Key};
use super::output::Conflict;
use crate::err;
use crate::error::Result;
use crate::relation::Relation;

/// The refusal of a conflict, by the dimension and the column in conflict.
pub const CONFLICT: &str = "Cannot merge on dim {} because {} holds conflicting values. \
    Consider using the `conflict` argument to loosen this restriction.";

/// The frame columns `conflict` polices: the public ones but the lineage
/// ids and the chunked dimension's own envelope.
pub fn policed(rel: &Relation, cands: &Relation, name: &str) -> Vec<String> {
    let skip = ["origin_id", "data_id", "patch_id", "processing_id"];
    cells::frame_columns(rel, cands)
        .into_iter()
        .filter(|c| !skip.contains(&c.as_str()))
        .filter(|c| {
            !["_min", "_max", "_step", "_units"]
                .iter()
                .any(|s| c.strip_suffix(s) == Some(name))
        })
        .collect()
}

/// A frame column's values as group keys, as policing along `dim` reads
/// them: an envelope's, an attr's, a base column's.
pub fn column_values(rel: &Relation, column: &str, dim: &str, framed: bool) -> Vec<Key> {
    cells::envelope_values(rel, column, Some(dim), framed)
        .unwrap_or_else(|| cells::values(rel, column, framed))
}

/// A policed column's values along `dim`, of the rows at `positions`, each in
/// the partition `row_part` gives it. A rider a row holds unknown states what
/// the first of its partition to state it does, as loading compares the
/// labels, and where none does only that it is held
/// (`_state_unknown_riders`).
pub fn partition_values(
    rel: &Relation,
    column: &str,
    dim: &str,
    (positions, row_part): (&[usize], &[usize]),
) -> Vec<Key> {
    let values = column_values(rel, column, dim, false);
    let mut out: Vec<Key> = positions.iter().map(|&i| values[i].clone()).collect();
    let name = coordinate_of(column).unwrap_or_default();
    let blank = (0..out.len()).filter(|&k| out[k] == Key::Missing);
    let unknown: Vec<usize> = blank
        .filter(|&k| rel.unknown_at(name, positions[k]))
        .collect();
    if unknown.is_empty() || unknown.len() == out.len() {
        return out;
    }
    let mut stated: HashMap<usize, Key> = HashMap::new();
    for (k, key) in out.iter().enumerate() {
        if *key != Key::Missing {
            stated.entry(row_part[k]).or_insert_with(|| key.clone());
        }
    }
    // its dimensions tell a rider that is held from one that is not
    let dims = |i: usize| {
        let mut held = rel.coords_named(name).filter(|c| c.held(i));
        Key::text(held.next().map(|c| c.dims.value(i)))
    };
    for k in unknown {
        out[k] = match stated.get(&row_part[k]) {
            Some(key) => key.clone(),
            None if column.ends_with("_min") => dims(positions[k]),
            None => Key::Missing,
        };
    }
    out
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
/// any under `Raise`, is refused, the first in output order.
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
        conflict == Conflict::Raise,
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
/// partition `p`'s dims own column `c`. Returns the first conflict that
/// raises, as `(partition, column)` in output order, and whether each
/// column (outer) is carried by each partition (inner).
fn police(
    row_part: &[usize],
    n_parts: usize,
    active: &[bool],
    (columns, mut codes): (usize, impl FnMut(usize) -> Vec<i64>),
    owned: &[Vec<bool>],
    raise_all: bool,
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
            if conflicted && (owned[p][c] || raise_all) {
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
        let values = |column: &str| partition_values(&rel, column, "x", parts);
        let least = values("r_min");
        assert_eq!(least[..2], [Key::num(5.0), Key::num(5.0)]);
        assert_eq!(least[2..], [Key::text(Some("y")), Key::Missing]);
        assert_eq!(values("r_max")[2..], [Key::Missing, Key::Missing]);
    }
}
