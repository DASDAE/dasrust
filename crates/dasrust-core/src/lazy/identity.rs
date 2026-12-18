//! The id of a recipe, which no way of cutting it into members changes:
//! dascore's `Recipe.data_id`, byte for byte.
//!
//! Members are grouped by what they read: the source's name, how its axes
//! lie on the output, how far the output is from the source on each and the
//! source's extent. Each group's region is reduced to a form unique to it,
//! the signed corners of its boxes summed where they meet, with axes the
//! group spans as one interval pulled out, and the digest is taken over
//! the groups.

use std::collections::HashMap;

use super::block::{Block, NEW_AXIS};
use super::source::{Memory, Source};
use crate::error::{Error, Result};
use crate::values::ids::{Json, h, hash_array, raw_digest};
use crate::values::{CoordDType, DType, Num};

/// The version of the byte layout the digest is taken over.
const DIGEST_LAYOUT: i64 = 3;

/// The most axes one array may be cut on; each one doubles the corners.
const MAX_CUT_AXES: usize = 16;

const DIGEST_TAG: &[u8] = b"dascore-lazy-blocks\0";

/// The id of the array a block describes, whose first `shown` axes are the
/// output's and the rest squeezed axes of length 1.
pub fn data_id(block: &Block, shown: usize) -> Result<String> {
    let id = block_id(block)?;
    if shown == block.ndim() {
        return Ok(id);
    }
    Ok(h(
        "squeeze",
        Json::List(vec![Json::Str(id), Json::Int(shown as i128)]),
    ))
}

fn block_id(block: &Block) -> Result<String> {
    let signature = signature(block)?;
    if let Some(id) = whole_source_id(block, &signature) {
        return Ok(id);
    }
    let payload = Json::List(vec![
        shape_json(&block.shape),
        Json::Str(dtype_text(&block.dtype)),
        Json::Str(digest(block, &signature)),
    ]);
    Ok(h("blocks", payload))
}

/// `dtype.str`, which every id names a dtype by.
fn dtype_text(dtype: &CoordDType) -> String {
    match &dtype.dtype {
        DType::Opaque(o) => o.descr.to_string(),
        other => other.descr(dtype.big_endian),
    }
}

fn shape_json(shape: &[i64]) -> Json {
    Json::List(shape.iter().map(|&n| Json::Int(n as i128)).collect())
}

/// A constant's Python value, as dascore's `encode` spells it.
fn value_json(value: Num) -> Json {
    let tagged = |tag: &str, inner: Json| Json::Dict(vec![(tag.into(), inner)]);
    match value {
        Num::Bool(b) => tagged("$bool", Json::Bool(b)),
        Num::PyInt(v) | Num::Int(v, _) => Json::Int(v),
        Num::PyFloat(x) | Num::Float(x, _) if x.is_finite() => Json::Float(x),
        Num::PyFloat(x) | Num::Float(x, _) => {
            let text = if x.is_nan() {
                "nan"
            } else if x > 0.0 {
                "inf"
            } else {
                "-inf"
            };
            tagged("$float", Json::str(text))
        }
        Num::Time(..) => Json::Null,
    }
}

/// What an array is, whatever the cuts which made it: one row per group.
struct Signature {
    /// The kind (1 for a constant) and id of each distinct source, sorted.
    names: Vec<(i64, String)>,
    name_code: Vec<usize>,
    /// A member of each group.
    rows: Vec<usize>,
    /// Each group's kind, then `src_axis`, offset and extent per axis.
    fields: Vec<i64>,
    /// The start and stop of each axis a group spans whole, else -1 twice.
    starts: Vec<i64>,
    stops: Vec<i64>,
    /// The corners each group kept.
    counts: Vec<i64>,
    /// Every corner's coordinates on the axes its group does not span.
    corners: Vec<i64>,
    signs: Vec<i64>,
}

fn source_name(block: &Block, m: usize) -> (i64, String) {
    let source = block.source_of(m);
    let name = match source {
        Source::Constant(c) => {
            let content = vec![
                ("value".to_string(), value_json(c.value)),
                ("dtype".to_string(), Json::Str(dtype_text(&c.dtype))),
            ];
            h("constant", Json::Dict(content))
        }
        Source::Stored(s) if s.origin_id.is_empty() => {
            let field = |k: &str, v: &str| (k.to_string(), Json::str(v));
            let location = vec![
                field("path", &s.path),
                field("format", &s.format),
                field("version", &s.version),
                field("key", &s.key),
            ];
            h("location", Json::Dict(location))
        }
        Source::Stored(s) => s.origin_id.to_string(),
        Source::Memory(memory) if memory.origin_id.is_empty() => contents_id(memory),
        Source::Memory(memory) => memory.origin_id.to_string(),
    };
    let name = match block.cast_of(m) {
        Some(via) => h(
            "cast",
            Json::List(vec![Json::Str(name), Json::Str(dtype_text(via))]),
        ),
        None => name,
    };
    (source.is_constant() as i64, name)
}

/// `hash_array` of an array in memory: its C-order bytes.
fn contents_id(memory: &Memory) -> String {
    let item = memory.dtype().dtype.itemsize();
    let count: usize = memory.shape().iter().product();
    let mut bytes = vec![0u8; count * item];
    let mut index = vec![0i64; memory.shape().len()];
    for k in 0..count {
        let to = bytes[k * item..].as_mut_ptr();
        // SAFETY: every index is inside the array, which lies in its region.
        unsafe { std::ptr::copy_nonoverlapping(memory.at(&index), to, item) };
        for axis in (0..index.len()).rev() {
            index[axis] += 1;
            if index[axis] < memory.shape()[axis] as i64 {
                break;
            }
            index[axis] = 0;
        }
    }
    let descr = Json::Str(dtype_text(memory.dtype()));
    hash_array(descr, memory.shape(), &bytes)
}

/// The id of each distinct source, sorted, and which each member reads.
fn group_names(block: &Block) -> (Vec<(i64, String)>, Vec<usize>) {
    let mut cache: HashMap<(u32, Option<u32>), (i64, String)> = HashMap::new();
    let named: Vec<(i64, String)> = (0..block.len())
        .map(|m| {
            cache
                .entry((block.source[m], block.cast[m]))
                .or_insert_with(|| source_name(block, m))
                .clone()
        })
        .collect();
    let mut names = named.clone();
    names.sort();
    names.dedup();
    let code = named
        .iter()
        .map(|n| names.binary_search(n).expect("every name is listed"))
        .collect();
    (names, code)
}

/// The axis map, offset and extent each member is laid by, as one row of
/// `3 * ndim` per member; a constant and an inserted axis read nothing.
fn placement(block: &Block) -> Vec<Vec<i64>> {
    let ndim = block.ndim();
    (0..block.len())
        .map(|m| {
            let constant = block.is_constant(m);
            let (axes, start) = (block.src_axis(m), block.out_start(m));
            let (window, extent) = (block.src_start(m), block.src_extent(m));
            let reads = |a: usize| axes[a] >= 0 && !constant;
            let mut row = Vec::with_capacity(3 * ndim);
            row.extend((0..ndim).map(|a| if reads(a) { axes[a] } else { NEW_AXIS }));
            row.extend((0..ndim).map(|a| if reads(a) { start[a] - window[a] } else { 0 }));
            row.extend((0..ndim).map(|a| if reads(a) { extent[a] } else { 0 }));
            row
        })
        .collect()
}

fn signature(block: &Block) -> Result<Signature> {
    let (count, ndim) = (block.len(), block.ndim());
    if count == 0 {
        return Ok(Signature {
            names: vec![],
            name_code: vec![],
            rows: vec![],
            fields: vec![],
            starts: vec![],
            stops: vec![],
            counts: vec![],
            corners: vec![],
            signs: vec![],
        });
    }
    let (names, code) = group_names(block);
    let placed = placement(block);
    let key = |m: usize| (code[m], &placed[m]);
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by(|a, b| key(*a).cmp(&key(*b)));
    let heads: Vec<usize> = (0..count)
        .filter(|&i| i == 0 || key(order[i]) != key(order[i - 1]))
        .collect();
    let regions = regions(block, &order, &heads)?;
    let rows: Vec<usize> = heads.iter().map(|&i| order[i]).collect();
    let name_code: Vec<usize> = rows.iter().map(|&m| code[m]).collect();
    let mut fields = Vec::with_capacity(rows.len() * (3 * ndim + 1));
    for (&m, &c) in rows.iter().zip(&name_code) {
        fields.push(names[c].0);
        fields.extend_from_slice(&placed[m]);
    }
    Ok(Signature {
        names,
        name_code,
        rows,
        fields,
        starts: regions.first,
        stops: regions.last,
        counts: regions.counts,
        corners: regions.corners,
        signs: regions.signs,
    })
}

struct Regions {
    first: Vec<i64>,
    last: Vec<i64>,
    counts: Vec<i64>,
    corners: Vec<i64>,
    signs: Vec<i64>,
}

/// One corner of a box over the cut axes, with its sign and group.
#[derive(Clone)]
struct Corner {
    group: usize,
    point: Vec<i64>,
    sign: i64,
}

/// What each group covers, in a form unique to the region.
///
/// A box gives each of its corners the sign `(-1) ** upper bounds`, the
/// signs of corners which fall together are summed, and a corner which
/// sums to zero drops out. Only the axes some group was cut on are
/// expanded; an axis whose corners hold two coordinates is then pulled back
/// out as a plain interval.
fn regions(block: &Block, order: &[usize], heads: &[usize]) -> Result<Regions> {
    let ndim = block.ndim();
    let groups = heads.len();
    let low = |i: usize| block.out_start(order[i]);
    let high = |i: usize| block.out_stop(order[i]);
    let mut owner = vec![0usize; order.len()];
    for (g, &head) in heads.iter().enumerate() {
        let end = heads.get(g + 1).copied().unwrap_or(order.len());
        owner[head..end].iter_mut().for_each(|o| *o = g);
    }
    let cut: Vec<usize> = (0..ndim)
        .filter(|&a| {
            (1..order.len()).any(|i| {
                owner[i] == owner[i - 1]
                    && (low(i)[a] != low(i - 1)[a] || high(i)[a] != high(i - 1)[a])
            })
        })
        .collect();
    if cut.len() > MAX_CUT_AXES {
        return Err(Error::parameter(format!(
            "An array of {ndim} dimensions is cut on {} axes, and at most {MAX_CUT_AXES} may be, \
             since every one of them doubles the corners its id is taken over.",
            cut.len()
        )));
    }
    let plain = |a: usize| !cut.contains(&a);
    let mut first = vec![-1i64; groups * ndim];
    let mut last = vec![-1i64; groups * ndim];
    for (g, &head) in heads.iter().enumerate() {
        for a in (0..ndim).filter(|&a| plain(a)) {
            first[g * ndim + a] = low(head)[a];
            last[g * ndim + a] = high(head)[a];
        }
    }
    let mut corners = if cut.is_empty() {
        (0..groups)
            .map(|g| {
                let end = heads.get(g + 1).copied().unwrap_or(order.len());
                Corner {
                    group: g,
                    point: vec![],
                    sign: (end - heads[g]) as i64,
                }
            })
            .collect()
    } else {
        signed_corners(&cut, &owner, |i| (low(i), high(i)))
    };
    let dead: Vec<bool> = (0..groups)
        .map(|g| (0..ndim).any(|a| plain(a) && first[g * ndim + a] == last[g * ndim + a]))
        .collect();
    corners.retain(|c| !dead[c.group]);
    for (column, &axis) in cut.iter().enumerate() {
        let (found, low_of, high_of) = factors(&corners, column, groups);
        if !found.iter().any(|&f| f) {
            continue;
        }
        for g in (0..groups).filter(|&g| found[g]) {
            first[g * ndim + axis] = low_of[g];
            last[g * ndim + axis] = high_of[g];
        }
        corners.retain(|c| !(found[c.group] && c.point[column] == high_of[c.group]));
    }
    let mut counts = vec![0i64; groups];
    corners.iter().for_each(|c| counts[c.group] += 1);
    for g in (0..groups).filter(|&g| counts[g] == 0) {
        first[g * ndim..(g + 1) * ndim].fill(-1);
        last[g * ndim..(g + 1) * ndim].fill(-1);
    }
    let mut kept = vec![];
    for c in &corners {
        for (column, &axis) in cut.iter().enumerate() {
            if first[c.group * ndim + axis] == last[c.group * ndim + axis] {
                kept.push(c.point[column]);
            }
        }
    }
    let signs = corners.iter().map(|c| c.sign).collect();
    Ok(Regions {
        first,
        last,
        counts,
        corners: kept,
        signs,
    })
}

/// Every corner of every box over the cut axes, signed, summed where two
/// of one group meet, the zeros dropped; in group then point order.
fn signed_corners<'a>(
    cut: &[usize],
    owner: &[usize],
    bounds: impl Fn(usize) -> (&'a [i64], &'a [i64]),
) -> Vec<Corner> {
    let width = cut.len();
    let mut all = Vec::with_capacity(owner.len() << width);
    // Each choice of a lower or upper bound, the last axis changing fastest.
    for pattern in 0..1usize << width {
        for (i, &group) in owner.iter().enumerate() {
            let (low, high) = bounds(i);
            let upper = |j: usize| pattern >> (width - 1 - j) & 1 == 1;
            let point = (0..width)
                .map(|j| if upper(j) { high[cut[j]] } else { low[cut[j]] })
                .collect();
            let sign = 1 - 2 * (pattern.count_ones() as i64 & 1);
            all.push(Corner { group, point, sign });
        }
    }
    all.sort_by(|a, b| (a.group, &a.point).cmp(&(b.group, &b.point)));
    let mut out: Vec<Corner> = Vec::new();
    for corner in all {
        match out.last_mut() {
            Some(prev) if prev.group == corner.group && prev.point == corner.point => {
                prev.sign += corner.sign;
            }
            _ => out.push(corner),
        }
    }
    out.retain(|c| c.sign != 0);
    out
}

/// The groups whose corners hold two coordinates of an axis (every corner
/// at one or the other), with those two.
fn factors(corners: &[Corner], column: usize, groups: usize) -> (Vec<bool>, Vec<i64>, Vec<i64>) {
    let mut low = vec![0i64; groups];
    let mut high = vec![0i64; groups];
    let mut seen = vec![false; groups];
    for c in corners {
        let (g, x) = (c.group, c.point[column]);
        if !seen[g] {
            (low[g], high[g], seen[g]) = (x, x, true);
        }
        low[g] = low[g].min(x);
        high[g] = high[g].max(x);
    }
    let mut whole = seen.clone();
    for c in corners {
        let x = c.point[column];
        if x != low[c.group] && x != high[c.group] {
            whole[c.group] = false;
        }
    }
    let found = (0..groups).map(|g| low[g] < high[g] && whole[g]).collect();
    (found, low, high)
}

/// The id of the one source an array is, if that is all it is.
fn whole_source_id(block: &Block, signature: &Signature) -> Option<String> {
    let ndim = block.ndim();
    if signature.counts != [1] || signature.signs.first() != Some(&1) {
        return None;
    }
    if signature.stops[..ndim] != block.shape[..]
        || signature.starts[..ndim].iter().any(|&x| x != 0)
    {
        return None;
    }
    let row = signature.rows[0];
    let source = block.source_of(row);
    if *source.dtype() != block.dtype {
        return None;
    }
    let (kind, name) = &signature.names[signature.name_code[0]];
    if *kind == 1 {
        let Source::Constant(constant) = source else {
            unreachable!("a constant's name is of kind 1")
        };
        if block.cast[row].is_some() {
            return None;
        }
        let content = vec![
            ("value".to_string(), value_json(constant.value)),
            ("dtype".to_string(), Json::Str(dtype_text(&block.dtype))),
            ("shape".to_string(), shape_json(&block.shape)),
        ];
        return Some(h("constant", Json::Dict(content)));
    }
    let fields = &signature.fields[1..1 + 3 * ndim];
    let (axes, offset, extent) = (
        &fields[..ndim],
        &fields[ndim..2 * ndim],
        &fields[2 * ndim..],
    );
    if !axes.iter().copied().eq(0..ndim as i64) {
        return None;
    }
    let windows: Vec<(i64, i64)> = (0..ndim)
        .map(|a| (-offset[a], -offset[a] + block.shape[a]))
        .collect();
    if windows.iter().zip(extent).all(|(w, &e)| *w == (0, e)) {
        return Some(name.clone());
    }
    let windows = windows
        .iter()
        .map(|&(a, z)| Json::List(vec![Json::Int(a as i128), Json::Int(z as i128)]))
        .collect();
    Some(h(
        "window",
        Json::List(vec![Json::str(name.as_str()), Json::List(windows)]),
    ))
}

/// The digest of what an array is, over the layout dascore's `_digest`
/// documents.
fn digest(block: &Block, signature: &Signature) -> String {
    let groups = signature.counts.len() as i64;
    let corners = signature.signs.len() as i64;
    let mut bytes: Vec<u8> = DIGEST_TAG.to_vec();
    for x in [DIGEST_LAYOUT, block.ndim() as i64, groups, corners] {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    let folded: Vec<[u8; 16]> = signature
        .names
        .iter()
        .map(|(_, name)| raw_digest(&[name.as_bytes()]))
        .collect();
    for &c in &signature.name_code {
        bytes.extend_from_slice(&folded[c]);
    }
    for table in [
        &signature.fields,
        &signature.starts,
        &signature.stops,
        &signature.counts,
        &signature.corners,
        &signature.signs,
    ] {
        table
            .iter()
            .for_each(|x| bytes.extend_from_slice(&x.to_le_bytes()));
    }
    crate::values::ids::digest(&[&bytes])
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::lazy::block::Member;
    use crate::lazy::cases::dt;
    use crate::lazy::source::Constant;

    fn full(value: f64) -> Source {
        Source::Constant(Constant {
            value: Num::PyFloat(value),
            dtype: dt("<f8"),
        })
    }

    /// `rows` by 2 float64s, each `(source, start, stop)` a member filling
    /// those rows.
    fn laid(rows: i64, sources: Vec<Source>, members: &[(u32, i64, i64)]) -> Block {
        let mut block = Block::empty(
            vec![rows, 2],
            dt("<f8"),
            Arc::from(sources),
            Arc::from(vec![]),
        );
        for &(source, start, stop) in members {
            block.push(Member {
                source,
                cast: None,
                out_start: vec![start, 0],
                out_stop: vec![stop, 2],
                src_axis: vec![0, 1],
                src_start: vec![0, 0],
                src_extent: vec![stop - start, 2],
            });
        }
        block
    }

    #[test]
    fn ids_are_dascores_however_the_array_is_cut() {
        // Recipe.from_source(ArraySource.full((8, 2), 1.0)).data_id, which
        // concat([array[0:4], array[4:8]]) keeps
        let whole = "0e04ebe9224b912e5e8b17d05df8847e";
        let one = laid(8, vec![full(1.0)], &[(0, 0, 8)]);
        assert_eq!(data_id(&one, 2).unwrap(), whole);
        let halves = laid(8, vec![full(1.0)], &[(0, 0, 4), (0, 4, 8)]);
        assert_eq!(data_id(&halves, 2).unwrap(), whole);
        // concat of ArraySource.full((2, 2), 1.0) and full((3, 2), 2.0)
        let two = laid(5, vec![full(1.0), full(2.0)], &[(0, 0, 2), (1, 2, 5)]);
        assert_eq!(
            data_id(&two, 2).unwrap(),
            "5f243b3824e996efcac273bfc4f6353e"
        );
    }
}
