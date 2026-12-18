//! Cells: the rows which could combine if only their envelopes lined up
//! (`chunk_plan._cell_labels`, `_sampling_group`).

use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::Array;

use super::along::Read;
use crate::coords::lattice::Label;
use crate::relation::{AttrValues, Relation, Resolver, Texts};

/// `np.searchsorted(array, key, side="right")` with numpy's own binary
/// search, which a block of a non-monotonic array answers as numpy does.
fn search_right(array: &[f64], key: f64) -> usize {
    // numpy orders NaN last: key < x  <=>  key < x or (x is NaN and key is not)
    let less = |a: f64, b: f64| a < b || (b.is_nan() && !a.is_nan());
    let (mut lo, mut hi) = (0usize, array.len());
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        if less(key, array[mid]) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// Label rows whose steps are within a relative tolerance
/// (`chunk_plan._sampling_group`): orientation first, then magnitude
/// against each group's smallest; unknown steps share one group.
fn sampling_group(step: &[f64], tolerance: f64) -> Vec<i64> {
    let n = step.len();
    let sign: Vec<f64> = step
        .iter()
        .map(|&x| {
            if x.is_nan() {
                f64::NAN
            } else if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        })
        .collect();
    let mag: Vec<f64> = step.iter().map(|x| x.abs()).collect();
    let cmp = |a: f64, b: f64| match a.partial_cmp(&b) {
        Some(x) => x,
        None => a.is_nan().cmp(&b.is_nan()),
    };
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| cmp(sign[a], sign[b]).then_with(|| cmp(mag[a], mag[b])));
    let sorted_sign: Vec<f64> = order.iter().map(|&i| sign[i]).collect();
    let sorted_mag: Vec<f64> = order.iter().map(|&i| mag[i]).collect();
    let mut labels = vec![0i64; n];
    let (mut label, mut i) = (0i64, 0usize);
    while i < n {
        let j = if sorted_mag[i].is_nan() {
            n
        } else {
            let block_end = search_right(&sorted_sign, sorted_sign[i]);
            let bound = sorted_mag[i] * (1.0 + tolerance);
            search_right(&sorted_mag[..block_end], bound).max(i + 1)
        };
        for &row in &order[i..j] {
            labels[row] = label;
        }
        label += 1;
        i = j;
    }
    labels
}

/// Dense codes in order of first appearance (`pd.factorize`).
fn factorize(values: &[i64]) -> Vec<i64> {
    let mut seen = HashMap::new();
    values
        .iter()
        .map(|v| {
            let next = seen.len() as i64;
            *seen.entry(*v).or_insert(next)
        })
        .collect()
}

/// Each row's cell, as dense codes in order of first appearance: rows
/// alike in `base` (kind and structure codes) and sampling group. A lone
/// sample stating no step joins its cell's one sampling, unless it starts
/// within a stated row of the cell.
pub fn cell_codes_of<T: Label>(
    base: &[i64],
    step: &[f64],
    start: &[T],
    stop: &[T],
    tolerance: f64,
    direction: &[Option<i64>],
    patch_rows: &[i64],
) -> Vec<i64> {
    let n = base.len();
    let mut samp = sampling_group(step, tolerance);
    let mut lone: Vec<bool> = (0..n)
        .map(|i| step[i].is_nan() && start[i] == stop[i])
        .collect();
    if lone.iter().any(|&x| x) {
        // each base group's stated sampling groups: distinct count and first
        let groups = base.iter().map(|&b| b + 1).max().unwrap_or(0) as usize;
        let mut first_stated: Vec<Option<i64>> = vec![None; groups];
        let mut distinct: Vec<Vec<i64>> = vec![vec![]; groups];
        for i in 0..n {
            if !step[i].is_nan() {
                let g = base[i] as usize;
                first_stated[g].get_or_insert(samp[i]);
                if !distinct[g].contains(&samp[i]) {
                    distinct[g].push(samp[i]);
                }
            }
        }
        for i in 0..n {
            lone[i] &= distinct[base[i] as usize].len() == 1;
        }
        // a lone sample starting within a stated row of its cell stays apart
        let mut scanned = vec![false; groups];
        for i in 0..n {
            if lone[i] {
                scanned[base[i] as usize] = true;
            }
        }
        let mut members: Vec<Vec<usize>> = vec![vec![]; groups];
        for i in 0..n {
            if scanned[base[i] as usize] {
                members[base[i] as usize].push(i);
            }
        }
        for rows in members.iter().filter(|x| !x.is_empty()) {
            let mut stated: Vec<usize> = rows
                .iter()
                .copied()
                .filter(|&i| !step[i].is_nan())
                .collect();
            stated.sort_by(|&a, &b| start[a].order(start[b]));
            let lows: Vec<T> = stated.iter().map(|&i| start[i]).collect();
            let mut reach: Vec<T> = Vec::with_capacity(stated.len());
            for &i in &stated {
                let high = stop[i];
                let next = match reach.last() {
                    Some(&r) if r >= high => r,
                    _ => high,
                };
                reach.push(next);
            }
            for &i in rows.iter().filter(|&&i| step[i].is_nan()) {
                // searchsorted(lows, value, "right") - 1
                let pos = lows.partition_point(|x| x.order(start[i]) != Ordering::Greater);
                let inside = pos > 0 && reach[pos - 1] >= start[i];
                if inside {
                    lone[i] = false;
                }
            }
        }
        for i in 0..n {
            if lone[i] {
                samp[i] = first_stated[base[i] as usize].unwrap_or(samp[i]);
            }
        }
    }
    let eligible: Vec<bool> = (0..n).map(|i| step[i].is_nan() && !lone[i]).collect();
    split_directions(
        &mut samp,
        base,
        (start, stop),
        &eligible,
        direction,
        patch_rows,
    );
    let width = samp.iter().copied().max().map_or(1, |x| x + 1);
    let keys: Vec<i64> = (0..n).map(|i| base[i] * width + samp[i]).collect();
    factorize(&keys)
}

/// Split descending labels from ascending ones, attaching unknown directions
/// to the closest directed row of the same structural group.
fn split_directions<T: Label>(
    sampling: &mut [i64],
    base: &[i64],
    (start, stop): (&[T], &[T]),
    eligible: &[bool],
    direction: &[Option<i64>],
    patch_rows: &[i64],
) {
    let ways: Vec<i64> = (0..base.len())
        .map(|i| {
            if eligible[i] && start[i] != stop[i] {
                direction[i].unwrap_or(0)
            } else {
                0
            }
        })
        .collect();
    if !ways.iter().any(|&way| way < 0) {
        return;
    }
    let descending = sampling.iter().copied().max().unwrap_or(0) + 1;
    let mut order: Vec<usize> = (0..base.len()).filter(|&i| eligible[i]).collect();
    order.sort_by(|&a, &b| {
        base[a]
            .cmp(&base[b])
            .then_with(|| start[a].order(start[b]))
            .then_with(|| stop[a].order(stop[b]))
            .then_with(|| patch_rows[a].cmp(&patch_rows[b]))
    });
    let mut after = vec![None; order.len()];
    let mut next = None;
    for (at, &row) in order.iter().enumerate().rev() {
        if next.is_some_and(|other| base[other] != base[row]) {
            next = None;
        }
        if ways[row] != 0 {
            next = Some(row);
        }
        after[at] = next;
    }
    let mut before = None;
    for (at, &row) in order.iter().enumerate() {
        if before.is_some_and(|other| base[other] != base[row]) {
            before = None;
        }
        let way = if ways[row] != 0 {
            ways[row]
        } else {
            let chosen = match (before, after[at]) {
                (Some(left), Some(right)) => {
                    let right_nearer = if T::TICKS {
                        start[right].as_i128() - stop[row].as_i128()
                            < start[row].as_i128() - stop[left].as_i128()
                    } else {
                        start[right].f() - stop[row].f() < start[row].f() - stop[left].f()
                    };
                    if right_nearer { right } else { left }
                }
                (Some(one), None) | (None, Some(one)) => one,
                (None, None) => continue,
            };
            ways[chosen]
        };
        if way < 0 {
            sampling[row] = descending;
        }
        if ways[row] != 0 && before.is_none_or(|other| stop[row] >= stop[other]) {
            before = Some(row);
        }
    }
}

// --- the cell columns of a relation along one dimension

/// A value as a group key: a missing value (null or "") is one value
/// like any other (`known_only`), and numbers compare as pandas hashes
/// them, -0.0 with 0.0 and a bool with its number (`True == 1.0`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Key {
    Missing,
    Num(u64),
    Str(Arc<str>),
    Ticks(i64, bool),
}

impl Key {
    /// A number's key: NaN is missing, and -0 is 0.
    pub fn num(x: f64) -> Key {
        if x.is_nan() {
            Key::Missing
        } else if x == 0.0 {
            Key::Num(0f64.to_bits())
        } else {
            Key::Num(x.to_bits())
        }
    }

    /// A text's key: none, or empty, is missing.
    pub fn text(s: Option<&str>) -> Key {
        match s {
            None | Some("") => Key::Missing,
            Some(s) => Key::Str(Arc::from(s)),
        }
    }
}

/// A text's key, its text shared with the others of its value.
fn text_key(texts: &mut Texts, s: Option<&str>) -> Key {
    match s {
        None | Some("") => Key::Missing,
        Some(s) => Key::Str(texts.shared(s)),
    }
}

/// The names of the frame's columns a group may name: `dims` (dascore
/// plans over its frame without the source columns), each shown
/// coordinate's envelope columns, and the attrs it frames.
pub fn frame_columns(rel: &Relation, cands: &Relation) -> Vec<String> {
    let mut out = vec!["dims".to_string()];
    for name in ["time", "distance"] {
        for end in ["_min", "_max", "_step"] {
            out.push(format!("{name}{end}"));
        }
    }
    for col in &cands.coords {
        if (0..cands.len()).any(|i| col.held(i)) {
            for end in ["_min", "_max", "_step"] {
                let column = format!("{}{end}", col.name);
                if !out.contains(&column) {
                    out.push(column);
                }
            }
        }
    }
    for a in &rel.attrs {
        if !out.iter().any(|x| **x == *a.name) && rel.frames_attr(&a.name) {
            out.push(a.name.to_string());
        }
    }
    out
}

/// A coordinate envelope column's values as group keys, each row's in its
/// own family, or `framed` in the families the frame shows; None for a
/// column of no coordinate. A coordinate riding `riding` is joined along it
/// member by member, so there its keys only say it is held and on which
/// dimensions (`_mark_riders`), as are its unknown ones beside a member
/// stating it.
pub fn envelope_values(
    rel: &Relation,
    column: &str,
    riding: Option<&str>,
    framed: bool,
) -> Option<Vec<Key>> {
    let (name, end) = ["_min", "_max", "_step"]
        .iter()
        .find_map(|e| column.strip_suffix(e).map(|n| (n, *e)))?;
    rel.coords_named(name).next()?;
    let n = rel.len();
    let mut out = vec![Key::Missing; n];
    let shown = framed.then(|| rel.shown(name));
    let columns = rel
        .coords_named(name)
        .filter(|c| shown.as_ref().is_none_or(|s| s.contains(&c.family)));
    let rides = |dims: &str| riding.is_some_and(|d| name != d && dims.split(',').any(|x| x == d));
    let marked = |dims: &str| Key::Str(Arc::from(format!("<rides the merged dimension> {dims}")));
    let unknown = riding.map(|_| rel.unknown(name));
    let (mut stated, mut blank) = (false, vec![]);
    for col in columns {
        let b = match end {
            "_min" => &col.lo,
            "_max" => &col.hi,
            _ => &col.step,
        };
        for (i, slot) in out.iter_mut().enumerate() {
            if !col.held(i) {
                continue;
            }
            let dims = if col.dims.is_valid(i) {
                col.dims.value(i)
            } else {
                name
            };
            if b.is_null(i) {
                if unknown.as_ref().is_some_and(|u| u[i]) && rides(dims) {
                    blank.push((i, marked(dims)));
                }
                continue;
            }
            if rides(dims) {
                stated = true;
                *slot = marked(dims);
                continue;
            }
            *slot = match b {
                crate::relation::Bounds::Num(a) => Key::num(a.value(i)),
                crate::relation::Bounds::Ticks(a) => Key::Ticks(a.value(i), true),
                crate::relation::Bounds::Str(a) => Key::text(Some(a.value(i))),
            };
        }
    }
    if stated {
        for (i, key) in blank {
            out[i] = key;
        }
    }
    Some(out)
}

/// Each relation row's value of a frame column, as a group key; envelopes
/// `framed` as `envelope_values` reads them.
pub fn values(rel: &Relation, name: &str, framed: bool) -> Vec<Key> {
    let n = rel.len();
    let r = &rel.rows;
    let mut texts = Texts::default();
    let mut text = |a: &arrow_array::StringArray| -> Vec<Key> {
        (0..n)
            .map(|i| text_key(&mut texts, a.is_valid(i).then(|| a.value(i))))
            .collect()
    };
    if name == "dims" {
        return text(&r.dims);
    }
    if rel.attrs_named(name).next().is_none()
        && let Some(out) = envelope_values(rel, name, None, framed)
    {
        return out;
    }
    let mut out = vec![Key::Missing; n];
    for a in rel.attrs_named(name) {
        for (i, slot) in out.iter_mut().enumerate() {
            if !a.values.is_valid(i) {
                continue;
            }
            *slot = match &a.values {
                AttrValues::Num(v) => Key::num(v.value(i)),
                AttrValues::Str(v) => text_key(&mut texts, Some(v.value(i))),
                AttrValues::Bool(v) => Key::num(f64::from(u8::from(v.value(i)))),
                AttrValues::Ticks(v) => {
                    Key::Ticks(v.value(i), a.kind == crate::relation::Kind::Time)
                }
            };
        }
    }
    out
}

/// Dense codes of rows' keys, in order of first appearance: `ngroup` of
/// one key a row.
pub fn factorized<'a>(keys: impl IntoIterator<Item = &'a Key>) -> Vec<i64> {
    let mut seen: HashMap<&Key, i64> = HashMap::new();
    keys.into_iter()
        .map(|k| {
            let next = seen.len() as i64;
            *seen.entry(k).or_insert(next)
        })
        .collect()
}

/// Dense codes of rows' key tuples, in order of first appearance
/// (`groupby(..., sort=False).ngroup()`).
pub fn ngroup(keys: &[Vec<Key>]) -> Vec<i64> {
    let mut seen: HashMap<&[Key], i64> = HashMap::new();
    keys.iter()
        .map(|k| {
            let next = seen.len() as i64;
            *seen.entry(k.as_slice()).or_insert(next)
        })
        .collect()
}

/// The columns deciding a cell, beside the kind: the dims, the definition
/// of every other dimension, and the dimension's units (`_cell_columns`).
pub fn structure(rel: &Relation, read: &Read, positions: &[usize]) -> Vec<Vec<Key>> {
    let r = &rel.rows;
    let mut others: Vec<String> = vec![];
    for i in 0..rel.len() {
        if r.dims.is_valid(i) {
            for d in r.dims.value(i).split(',') {
                if d != &*read.name && !others.iter().any(|x| x == d) {
                    others.push(d.to_string());
                }
            }
        }
    }
    others.sort();
    positions
        .iter()
        .map(|&i| {
            let mut key = vec![Key::text(r.dims.is_valid(i).then(|| r.dims.value(i)))];
            // a plan's output states a definition only by a value identity
            let output = r.resolver.value(i) == Resolver::Plan as u8;
            for d in &others {
                let def = rel
                    .coords_named(d)
                    .find(|c| c.held(i))
                    .map(|c| rel.defs.get(c.def.value(i)).key.clone())
                    .filter(|k| !output || k.starts_with("fp:"));
                key.push(match def {
                    Some(k) => Key::Str(k),
                    None => Key::Missing,
                });
            }
            key.push(match &read.units[i] {
                Some(u) => Key::Str(u.clone()),
                None => Key::Missing,
            });
            key
        })
        .collect()
}

/// What a concatenation partitions by beside the kind: the dims, and each
/// other dimension's identity where it is a dimension of the row, its
/// envelope where it states none.
pub fn structure_of(rel: &Relation, name: &str, positions: &[usize]) -> Vec<Vec<Key>> {
    let r = &rel.rows;
    let mut others: Vec<String> = vec![];
    for i in 0..rel.len() {
        if r.dims.is_valid(i) {
            for d in r.dims.value(i).split(',') {
                if d != name && !others.iter().any(|x| x == d) {
                    others.push(d.to_string());
                }
            }
        }
    }
    others.sort();
    positions
        .iter()
        .map(|&i| {
            let dims = r.dims.is_valid(i).then(|| r.dims.value(i));
            let mut key = vec![Key::text(dims)];
            for d in &others {
                let is_dim = dims.is_some_and(|x| x.split(',').any(|y| y == d));
                if !is_dim {
                    key.push(Key::Str(Arc::from("")));
                    continue;
                }
                let col = rel.coords_named(d).find(|c| c.held(i));
                key.push(match col {
                    Some(c) => Key::Str(rel.defs.get(c.def.value(i)).key.clone()),
                    None => Key::Missing,
                });
            }
            key
        })
        .collect()
}

/// The first of each set of the `n` rows alike in these key columns, and
/// each row's code into them; only the distinct tuples are kept.
pub fn distinct(keys: &[Vec<Key>], n: usize) -> (Vec<usize>, Vec<usize>) {
    let mut seen: HashMap<Vec<Key>, usize> = HashMap::new();
    let (mut firsts, mut codes) = (vec![], vec![]);
    for i in 0..n {
        let key = keys.iter().map(|k| k[i].clone()).collect();
        let code = *seen.entry(key).or_insert_with(|| {
            firsts.push(i);
            firsts.len() - 1
        });
        codes.push(code);
    }
    (firsts, codes)
}

/// The rows placed alike along the fiber, and each row's code into the
/// first of them: by their contexts' `codes`, their dimensions, and the
/// envelope, step and units of every coordinate a distance map is read on
/// (`axes`).
pub fn placed_alike(rel: &Relation, codes: &[usize], axes: &[&str]) -> (Vec<usize>, Vec<usize>) {
    let mut keys = vec![
        codes.iter().map(|&c| Key::Ticks(c as i64, false)).collect(),
        values(rel, "dims", true),
    ];
    for name in axes {
        for end in ["_min", "_max", "_step"] {
            keys.push(values(rel, &format!("{name}{end}"), true));
        }
        let units = (0..rel.len()).map(|i| {
            let c = rel
                .coords_named(name)
                .find(|c| c.held(i) && c.units.is_valid(i));
            c.map_or(Key::Missing, |c| Key::Str(c.units.value(i).into()))
        });
        keys.push(units.collect());
    }
    distinct(&keys, rel.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_direction_uses_nearest_in_its_group_and_prefers_before_on_ties() {
        let group = [0, 0, 0, 1];
        let steps = [f64::NAN; 4];
        let ways = [Some(1), None, Some(-1), None];
        let ids = [1, 2, 3, 4];
        for (middle, neighbor) in [(6, 0), (7, 2)] {
            let start = [0i64, middle, 10, middle];
            let stop = [2i64, middle, 12, middle];
            let labels = cell_codes_of(&group, &steps, &start, &stop, 0.01, &ways, &ids);
            assert_ne!(labels[0], labels[2]);
            assert_eq!(labels[1], labels[neighbor]);
            assert_ne!(labels[3], labels[neighbor]);
        }
    }

    #[test]
    fn nearest_direction_compares_tick_distances_beyond_i64() {
        for center in [0, 1000] {
            let start = [i64::MIN + 100, center - 5, i64::MAX - 103];
            let stop = [i64::MIN + 102, center + 5, i64::MAX - 101];
            let labels = cell_codes_of(
                &[0; 3],
                &[f64::NAN; 3],
                &start,
                &stop,
                0.01,
                &[Some(1), Some(0), Some(-1)],
                &[1, 2, 3],
            );
            assert_eq!(labels[1], labels[2]);
            assert_ne!(labels[0], labels[2]);
        }
    }

    #[test]
    fn overlapping_predecessor_with_greatest_reach_decides_direction() {
        let labels = cell_codes_of(
            &[0; 4],
            &[f64::NAN; 4],
            &[0i64, 2, 8, 20],
            &[10i64, 4, 8, 24],
            0.01,
            &[Some(-1), Some(1), None, Some(1)],
            &[1, 2, 3, 4],
        );
        assert_eq!(labels[2], labels[0]);
        assert_ne!(labels[2], labels[1]);
    }

    #[test]
    fn rows_are_placed_alike_by_context_dimensions_and_fiber_envelopes() {
        use crate::relation::codec::tests::numeric;
        use crate::relation::defs::Bound;
        use crate::relation::{Bounds, Family, strings};
        let d = |lo: f64, hi: f64| [("distance", lo, hi, 1.0, 10)];
        let (a, b) = (d(0.0, 9.0), d(0.0, 19.0));
        let rel = || numeric(&[(1, 0, &a), (2, 1, &a), (3, 2, &a)]);
        let alike = |rel: &Relation, codes: &[usize]| placed_alike(rel, codes, &["distance"]);
        assert_eq!(alike(&rel(), &[0, 0, 0]), (vec![0], vec![0, 0, 0]));
        // each of these alone sets the last row apart
        assert_eq!(alike(&rel(), &[0, 0, 1]).1, [0, 0, 1]);
        let envelope = numeric(&[(1, 0, &a), (2, 1, &a), (3, 2, &b)]);
        assert_eq!(alike(&envelope, &[0, 0, 0]).1, [0, 0, 1]);
        let mut dims = rel();
        dims.rows.dims = strings([Some("distance"), Some("distance"), Some("distance,time")]);
        assert_eq!(alike(&dims, &[0, 0, 0]).1, [0, 0, 1]);
        let mut step = rel();
        let ends = [
            Some(Bound::Num(1.0)),
            Some(Bound::Num(1.0)),
            Some(Bound::Num(0.5)),
        ];
        step.coords[0].step = Bounds::of(Family::Num, ends);
        assert_eq!(alike(&step, &[0, 0, 0]).1, [0, 0, 1]);
        let mut units = rel();
        units.coords[0].units = strings([Some("m"), Some("m"), Some("ft")]);
        assert_eq!(alike(&units, &[0, 0, 0]).1, [0, 0, 1]);
        // a coordinate no distance map is read on does not set them apart
        assert_eq!(placed_alike(&envelope, &[0, 0, 0], &["channel"]).0, [0]);
        // groups come in the order their first rows do
        assert_eq!(alike(&rel(), &[1, 0, 1]), (vec![0, 1], vec![0, 1, 0]));
    }

    #[test]
    fn envelopes_mark_only_coordinates_riding_another_merged_dimension() {
        use crate::relation::codec::tests::numeric;
        use crate::relation::strings;
        let mut rel = numeric(&[(
            1,
            0,
            &[("x", 0.0, 2.0, 1.0, 3), ("rider", 10.0, 14.0, 2.0, 3)],
        )]);
        rel.rows.dims = strings([Some("x")]);
        rel.coords[1].dims = strings([Some("x")]);
        assert_eq!(
            envelope_values(&rel, "x_min", Some("x"), false),
            Some(vec![Key::num(0.0)])
        );
        assert_eq!(
            envelope_values(&rel, "rider_min", Some("x"), false),
            Some(vec![Key::Str(Arc::from("<rides the merged dimension> x"))])
        );
        for (suffix, value) in [("min", 10.0), ("max", 14.0), ("step", 2.0)] {
            assert_eq!(
                envelope_values(&rel, &format!("rider_{suffix}"), Some("z"), false),
                Some(vec![Key::num(value)])
            );
        }
    }

    #[test]
    fn absent_units_do_not_split_blank_placements() {
        use crate::relation::codec::tests::numeric;
        use crate::relation::strings;
        let mut rel = numeric(&[
            (1, 0, &[("distance", f64::NAN, f64::NAN, f64::NAN, 1)]),
            (2, 1, &[]),
        ]);
        rel.rows.dims = strings([Some(""), Some("")]);
        rel.coords[0].dims = strings([Some(""), None]);
        assert_eq!(
            placed_alike(&rel, &[0, 0], &["distance"]),
            (vec![0], vec![0, 0])
        );
    }

    #[test]
    fn distinct_codes_rows_by_their_keys_in_first_order() {
        let first = vec![Key::num(2.0), Key::num(1.0), Key::num(2.0)];
        let keys = vec![first.clone(), vec![Key::Missing; 3]];
        // first appearance, not sorted order
        assert_eq!(distinct(&keys, 3), (vec![0, 1], vec![0, 1, 0]));
        // a second column alone splits a group
        let split = vec![
            Key::Str("a".into()),
            Key::Str("a".into()),
            Key::Str("b".into()),
        ];
        assert_eq!(distinct(&[first, split], 3), (vec![0, 1, 2], vec![0, 1, 2]));
    }

    #[test]
    fn factorized_codes_are_ngroups_of_one_key() {
        let keys = [
            Key::Str("a".into()),
            Key::Missing,
            Key::num(0.0),
            Key::Str("a".into()),
            Key::num(-0.0),
            Key::Missing,
        ];
        let tuples: Vec<Vec<Key>> = keys.iter().map(|k| vec![k.clone()]).collect();
        assert_eq!(factorized(&keys), ngroup(&tuples));
        assert_eq!(factorized(&keys), [0, 1, 2, 0, 2, 1]);
    }

    #[test]
    fn texts_share_one_allocation_a_value() {
        let mut texts = Texts::default();
        let (a, b) = (texts.shared("m"), texts.shared("m"));
        assert!(Arc::ptr_eq(&a, &b));
        assert!(!Arc::ptr_eq(&a, &texts.shared("s")));
        assert_eq!(text_key(&mut texts, Some("")), Key::Missing);
    }
}
