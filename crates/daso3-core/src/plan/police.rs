//! Conflicts among the attrs a partition carries (`_carried_columns`).

/// Police each column's values within each active partition: `codes(c)`
/// gives column `c`'s values factorized per row (a missing value one code
/// like any other), asked for one column at a time, `owned[p][c]` whether
/// partition `p`'s dims own column `c`. Returns the first conflict that
/// raises, as `(partition, column)` in output order, and whether each
/// column (outer) is carried by each partition (inner).
pub fn police(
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
