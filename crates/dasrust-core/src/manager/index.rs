//! Positional indexing across a manager: the keys a dimension is indexed
//! by, coordinates indexed as numpy indexes their labels, and the riders
//! of indexed dimensions (`CoordManager._apply_indexers`).

use std::sync::Arc;

use crate::coords::Coord;
use crate::coords::build::{self, Range, Snap};
use crate::coords::index::{self, Slice, Span, stored_shaped};
use crate::coords::numeric::{NumericCoord, opaque};
use crate::coords::string::StringCoord;
use crate::error::{Error, Given, Kind, Result};
use crate::manager::{CoordManager, Entry};
use crate::values::{CoordDType, DType, Opaque, Store};

/// A positional key on one axis, as `positional_indexer` leaves it.
#[derive(Clone, Debug, PartialEq)]
pub enum Key {
    Slice(Slice),
    /// One position, which removes the axis.
    Int(i64),
    Positions(Vec<i64>),
}

impl Key {
    pub const ALL: Key = Key::Slice(Slice::ALL);
}

/// How `coord[item]` is asked: a plain slice, or a tuple of keys, which
/// numpy answers from the labels.
#[derive(Clone, Debug)]
pub enum Item {
    Plain(Slice),
    Tuple(Vec<Key>),
}

/// The positions a key takes on an axis of `length`, and whether the axis
/// stays (an int removes it).
fn axis_positions(key: &Key, length: usize, axis: usize) -> Result<(Vec<usize>, bool)> {
    let n = length as i64;
    let wrap = |i: i64| -> Result<usize> {
        let at = if i < 0 { i + n } else { i };
        if at < 0 || at >= n {
            let template = "index {} is out of bounds for axis {} with size {}";
            return Err(Error::new(
                Kind::Index,
                template,
                vec![i.into(), axis.into(), length.into()],
            ));
        }
        Ok(at as usize)
    };
    match key {
        Key::Slice(s) => {
            let span = Span::of_slice(length, s.start, s.stop, s.step)?;
            Ok((
                (0..span.len()).map(|i| span.get(i) as usize).collect(),
                true,
            ))
        }
        Key::Int(i) => Ok((vec![wrap(*i)?], false)),
        Key::Positions(p) => Ok((p.iter().map(|i| wrap(*i)).collect::<Result<_>>()?, true)),
    }
}

/// The C-order positions an orthogonal indexing of `shape` takes (each
/// array on its own axis, as `_apply_union_indexers` does), and the shape
/// it gives; a key for each axis at most.
fn flat_positions(shape: &[usize], keys: &[Key]) -> Result<(Vec<usize>, Vec<usize>)> {
    let mut flat = vec![0usize];
    let mut out = vec![];
    for (axis, length) in shape.iter().enumerate() {
        let stride: usize = shape[axis + 1..].iter().product();
        let key = keys.get(axis).unwrap_or(&Key::ALL);
        let (positions, kept) = axis_positions(key, *length, axis)?;
        if kept {
            out.push(positions.len());
        }
        flat = flat
            .iter()
            .flat_map(|base| positions.iter().map(move |p| base + p * stride))
            .collect();
    }
    Ok((flat, out))
}

/// A store's items at these positions, in its own dtype and byte order;
/// one item alone is the numpy scalar numpy gives: native, and text only
/// as wide as itself.
fn store_taken(store: &Store, flat: &[usize], shape: Vec<usize>) -> Store {
    let width = store.dtype.itemsize();
    let bytes = store.bytes();
    let mut out = Vec::with_capacity(flat.len() * width);
    for at in flat {
        out.extend_from_slice(&bytes[at * width..(at + 1) * width]);
    }
    if !shape.is_empty() {
        return Store::new(store.dtype.clone(), store.big_endian, shape, out);
    }
    if store.big_endian && width > 1 {
        // text swaps by characters, a complex number by its two parts
        let unit = match &store.dtype {
            DType::Str(_) => 4,
            DType::Opaque(o) if o.kind == 'c' => width / 2,
            _ => width,
        };
        out.chunks_exact_mut(unit).for_each(<[u8]>::reverse);
    }
    if let DType::Str(_) = store.dtype {
        let used = out
            .as_chunks::<4>()
            .0
            .iter()
            .rposition(|c| *c != [0; 4])
            .map_or(1, |i| i + 1);
        out.truncate(4 * used);
        out.resize(4 * used, 0);
        return Store::new(DType::Str(used), false, shape, out);
    }
    // an opaque dtype states its byte order in its own descr
    let dtype = match &store.dtype {
        DType::Opaque(o) if store.big_endian => DType::Opaque(Opaque {
            descr: o.descr.replacen('>', "<", 1).into(),
            ..o.clone()
        }),
        other => other.clone(),
    };
    Store::new(dtype, false, shape, out)
}

/// The labels of a numeric coordinate at these keys, as numpy indexes its
/// `values`.
fn numeric_taken(c: &NumericCoord, keys: &[Key]) -> Result<Store> {
    let (flat, shape) = flat_positions(&c.shape, keys)?;
    if let Some(w) = c.lone_window() {
        // the window's samples, each of the store's rows of `inner` items:
        // the positions themselves where it starts the store and steps by one
        let inner: usize = c.shape.iter().skip(1).product();
        let row = |p: usize| (w.offset + (p / inner) as i64 * w.stride) as usize;
        let at: std::borrow::Cow<'_, [usize]> = if (w.offset, w.stride) == (0, 1) {
            flat.as_slice().into()
        } else {
            flat.iter().map(|&p| row(p) * inner + p % inner).collect()
        };
        if w.store.dtype.kind() == 'O' {
            let taken = w.store.buffer().taken(&at, &shape);
            return match taken {
                Some(taken) => taken.map_err(|e| Error::host(Given(e))),
                None => Err(opaque(&w.store.dtype)),
            };
        }
        if w.store.dtype == c.dtype.dtype && w.store.big_endian == c.dtype.big_endian {
            return Ok(store_taken(&w.store, &at, shape));
        }
    }
    let native = CoordDType::native(c.dtype.dtype.clone());
    let dtype = if shape.is_empty() { &native } else { &c.dtype };
    Ok(stored_shaped(&c.labels()?.take(&flat), dtype, shape))
}

/// The shape a blank takes indexed by `item`.
fn blank_shape(c: &NumericCoord, item: &Item) -> Result<Vec<usize>> {
    let keys = match item {
        Item::Plain(s) => vec![Key::Slice(*s)],
        Item::Tuple(keys) => keys.clone(),
    };
    let mut out = vec![];
    for (axis, length) in c.shape.iter().enumerate() {
        match keys.get(axis).unwrap_or(&Key::ALL) {
            // a slice's length, counted without listing its positions
            Key::Slice(s) => out.push(Span::of_slice(*length, s.start, s.stop, s.step)?.len()),
            key => {
                let (positions, kept) = axis_positions(key, *length, axis)?;
                if kept {
                    out.push(positions.len());
                }
            }
        }
    }
    Ok(out)
}

/// `coord[item]`, for an item that gives a coordinate: a 1-D slice keeps
/// the runs, anything else is numpy's indexing of the labels, read again.
pub fn index_coord(coord: &Coord, item: &Item, limit: usize) -> Result<Coord> {
    let keys = match item {
        Item::Plain(s) => vec![Key::Slice(*s)],
        Item::Tuple(keys) => keys.clone(),
    };
    let c = match coord {
        Coord::Text(t) => return text_taken(t, &keys),
        Coord::Numeric(c) => c,
    };
    if c.is_blank() {
        let slice = match item {
            Item::Plain(s) => Some(*s),
            Item::Tuple(_) => None,
        };
        return index::blank_index(c, blank_shape(c, item)?, slice).map(Coord::Numeric);
    }
    if let (Item::Plain(s), 1) = (item, c.ndim()) {
        return Ok(Coord::Numeric(index::sliced(c, *s)?));
    }
    let store = Arc::new(numeric_taken(c, &keys)?);
    if matches!(store.dtype, DType::Str(_)) {
        return Ok(Coord::Text(Arc::new(StringCoord::new(store)?)));
    }
    let out = build::from_data(store, None, Snap::Exact, c.units.clone(), None, limit)?;
    Ok(Coord::Numeric(out))
}

/// A string coordinate of the labels at these keys.
fn text_taken(t: &Arc<StringCoord>, keys: &[Key]) -> Result<Coord> {
    let (flat, shape) = flat_positions(t.shape(), keys)?;
    let store = store_taken(t.store(), &flat, shape);
    Ok(Coord::Text(Arc::new(StringCoord::new(Arc::new(store))?)))
}

/// `get_coord(data=labels, units=...)` of labels taken from a coordinate.
fn read_again(coord: &Coord, store: Store, limit: usize) -> Result<Coord> {
    let store = Arc::new(store);
    // text, and a lone object taken that numpy reads as text
    let c = match coord {
        Coord::Numeric(c) if !matches!(store.dtype, DType::Str(_)) => c,
        _ => return Ok(Coord::Text(Arc::new(StringCoord::new(store)?))),
    };
    let out = build::from_data(
        store.clone(),
        None,
        Snap::Exact,
        c.units.clone(),
        None,
        limit,
    )?;
    // collapsing labels to a grid only re-labels them where it is exact
    let original = Arc::new(NumericCoord::from_labels(store, c.units.clone())?);
    if out.is_blank() || moved(&original, &out)? {
        return Ok(Coord::Numeric(original));
    }
    Ok(Coord::Numeric(out))
}

/// `_canonicalization_moved_values`.
fn moved(original: &NumericCoord, out: &NumericCoord) -> Result<bool> {
    if !out.evenly_sampled() {
        return Ok(false);
    }
    Ok(!original.labels()?.array_equal(out.labels()?, false))
}

/// A 1-D coordinate taken in order, by a slice or some positions; None
/// for a key that takes none in order.
fn ordered(c: &Arc<NumericCoord>, key: &Key, limit: usize) -> Result<Option<Arc<NumericCoord>>> {
    Ok(match key {
        Key::Slice(s) => Some(index::sliced(c, *s)?),
        Key::Positions(p) if !p.is_empty() => Some(
            index::take(c, p, limit)?
                .ok_or_else(|| Error::new(Kind::Index, "positions in range", vec![]))?,
        ),
        _ => None,
    })
}

/// A rider of indexed dimensions, indexed as `_apply_indexers` indexes it;
/// None where it is dropped.
fn rider(
    entry: &Entry,
    keys: &[Key],
    kept: &[String],
    drop: bool,
    limit: usize,
) -> Result<Option<Coord>> {
    let coord = &entry.coord;
    if (drop || coord.partial()) && !entry.dims.is_empty() && kept.is_empty() {
        return Ok(None);
    }
    let first = &keys[0];
    if let Coord::Numeric(c) = coord
        && c.ndim() == 1
        && !c.is_blank()
        && let Some(out) = ordered(c, first, limit)?
    {
        if out.size() > 0 {
            return Ok(Some(Coord::Numeric(out)));
        }
        let store = Store::new(
            c.dtype.dtype.clone(),
            c.dtype.big_endian,
            out.shape.clone(),
            vec![],
        );
        let empty = NumericCoord::from_labels(Arc::new(store), c.units.clone())?;
        return Ok(Some(Coord::Numeric(Arc::new(empty))));
    }
    if let (Coord::Numeric(c), true) = (coord, coord.partial()) {
        let shape = blank_shape(c, &Item::Tuple(keys.to_vec()))?;
        let range = Range::new(None, None, None, None);
        let out = build::from_shape(shape, range, c.units.clone(), Some(c.dtype.clone()))?;
        return Ok(Some(Coord::Numeric(Arc::new(out))));
    }
    let store = match coord {
        Coord::Numeric(c) if c.evenly_sampled() => {
            let (positions, shape) = match first {
                Key::Int(i) => (vec![*i], vec![]),
                Key::Positions(p) => (p.clone(), vec![p.len()]),
                Key::Slice(_) => unreachable!("a slice of a grid keeps its runs"),
            };
            // a grid's labels come in its own dtype, byte order kept
            stored_shaped(&c.index_values(&positions)?, &c.dtype, shape)
        }
        Coord::Numeric(c) => numeric_taken(c, keys)?,
        Coord::Text(t) => {
            let (flat, shape) = flat_positions(t.shape(), keys)?;
            store_taken(t.store(), &flat, shape)
        }
    };
    read_again(coord, store, limit).map(Some)
}

/// `_apply_indexers`: each dimension's key applied to every coordinate
/// riding it, `selected` coordinates put in as they are; an int key
/// removes its dimension.
pub fn apply_indexers(
    cm: &CoordManager,
    keys: &[(String, Key)],
    selected: &[(String, Coord)],
    drop: bool,
    limit: usize,
) -> Result<CoordManager> {
    let key_of = |dim: &str| keys.iter().rev().find(|(d, _)| d == dim).map(|(_, k)| k);
    let reduced: Vec<&String> = keys
        .iter()
        .filter(|(_, k)| matches!(k, Key::Int(_)))
        .map(|(d, _)| d)
        .collect();
    let mut entries = vec![];
    for entry in &cm.entries {
        let kept: Vec<String> = entry
            .dims
            .iter()
            .filter(|d| !reduced.contains(d))
            .cloned()
            .collect();
        let chosen = selected.iter().find(|(n, _)| *n == entry.name);
        let touched = entry.dims.iter().any(|d| key_of(d).is_some());
        if chosen.is_some() || !touched {
            let coord = chosen.map_or(&entry.coord, |(_, c)| c).clone();
            entries.push(Entry {
                coord,
                ..entry.clone()
            });
            continue;
        }
        let own: Vec<Key> = entry
            .dims
            .iter()
            .map(|d| key_of(d).cloned().unwrap_or(Key::ALL))
            .collect();
        if let Some(coord) = rider(entry, &own, &kept, drop, limit)? {
            entries.push(Entry {
                name: entry.name.clone(),
                dims: kept,
                coord,
            });
        }
    }
    let dims: Vec<String> = cm
        .dims
        .iter()
        .filter(|d| !reduced.contains(d))
        .cloned()
        .collect();
    let scalar = cm.scalar || (!reduced.is_empty() && dims.is_empty());
    CoordManager::new(dims, entries, scalar)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orthogonal_positions_follow_c_order() {
        let keys = [
            Key::Positions(vec![1, 0]),
            Key::Slice(Slice::new(Some(1), None)),
        ];
        let (flat, shape) = flat_positions(&[2, 3], &keys).unwrap();
        assert_eq!(flat, vec![4, 5, 1, 2]);
        assert_eq!(shape, vec![2, 2]);
        let (flat, shape) = flat_positions(&[2, 3], &[Key::Int(-1)]).unwrap();
        assert_eq!(flat, vec![3, 4, 5]);
        assert_eq!(shape, vec![3]);
        assert!(flat_positions(&[2], &[Key::Int(2)]).is_err());
    }
}
