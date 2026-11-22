//! String coordinates: labels that are text, ordered by code point, selected
//! by value, glob or position.

use std::sync::Arc;

use crate::coords::identity::STRING_CLASS;
use crate::error::{Error, Result};
use crate::ids::{Json, h};
use crate::values::glob::Glob;
use crate::values::{DType, Store};

/// A coordinate of unicode labels (numpy `<U{n}`), immutable. Each label
/// is its code points, as Python holds the string: a lone surrogate is one
/// of them, not text to drop.
pub struct StringCoord {
    pub store: Arc<Store>,
    values: Vec<Box<[u32]>>,
}

impl StringCoord {
    /// A string coordinate of a `<U{n}` store.
    pub fn new(store: Arc<Store>) -> Result<StringCoord> {
        let DType::Str(chars) = store.dtype else {
            return Err(Error::coord("CoordString requires string-like data."));
        };
        let width = 4 * chars;
        let values = if width == 0 {
            vec![Box::default(); store.size()]
        } else {
            store
                .bytes()
                .chunks_exact(width)
                .map(|c| {
                    let mut points: Vec<u32> = c
                        .chunks_exact(4)
                        .map(|p| {
                            let b: [u8; 4] = p.try_into().expect("4 bytes");
                            if store.big_endian {
                                u32::from_be_bytes(b)
                            } else {
                                u32::from_le_bytes(b)
                            }
                        })
                        .collect();
                    // numpy strips trailing NULs from a fixed-width string
                    while points.last() == Some(&0) {
                        points.pop();
                    }
                    points.into_boxed_slice()
                })
                .collect()
        };
        Ok(StringCoord { store, values })
    }

    pub fn values(&self) -> &[Box<[u32]>] {
        &self.values
    }

    /// A label as text, a code point no char can hold replaced.
    pub fn text(&self, i: usize) -> String {
        let point = |&p: &u32| char::from_u32(p).unwrap_or(char::REPLACEMENT_CHARACTER);
        self.values[i].iter().map(point).collect()
    }

    pub fn shape(&self) -> &[usize] {
        &self.store.shape
    }

    /// A 0-d or empty shape.
    pub fn degenerate(&self) -> bool {
        self.store.shape.is_empty() || self.store.size() == 0
    }

    /// `data_id`: the class path, no units, and the labels' hash.
    pub fn data_id(&self) -> String {
        let array = Json::List(vec![Json::str("array"), Json::str(&**self.store.id())]);
        h(
            "coord",
            Json::List(vec![Json::str(STRING_CLASS), Json::Null, array]),
        )
    }

    /// Labels nondecreasing by code point; one or none counts as sorted.
    pub fn sorted(&self) -> bool {
        self.values.len() <= 1 || self.values.windows(2).all(|w| w[0] <= w[1])
    }

    /// Labels nonincreasing by code point; one or none does not count.
    pub fn reverse_sorted(&self) -> bool {
        self.values.len() > 1 && self.values.windows(2).all(|w| w[0] >= w[1])
    }

    /// Where the least label lies, in C order, None if there are none.
    pub fn min(&self) -> Option<usize> {
        (0..self.values.len()).min_by_key(|&i| &self.values[i])
    }

    /// Where the greatest label lies.
    pub fn max(&self) -> Option<usize> {
        (0..self.values.len()).max_by_key(|&i| &self.values[i])
    }

    /// Which labels equal one of these (`np.isin`).
    pub fn isin(&self, probes: &[Vec<u32>]) -> Vec<bool> {
        let wanted: std::collections::HashSet<&[u32]> = probes.iter().map(Vec::as_slice).collect();
        self.values.iter().map(|v| wanted.contains(&**v)).collect()
    }

    /// Which labels a glob matches, as SQLite's GLOB matches.
    pub fn glob(&self, glob: &Glob) -> Vec<bool> {
        let matches = |v: &[u32]| glob.matches_points(v.iter().copied());
        self.values.iter().map(|v| matches(v)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A coordinate of these labels, each its code points.
    fn coord(labels: &[&[u32]]) -> StringCoord {
        let width = labels.iter().map(|l| l.len()).max().unwrap_or(0);
        let mut bytes = vec![];
        for label in labels {
            for k in 0..width {
                bytes.extend(label.get(k).copied().unwrap_or(0).to_le_bytes());
            }
        }
        let store = Store::new(DType::Str(width), false, vec![labels.len()], bytes);
        StringCoord::new(Arc::new(store)).unwrap()
    }

    #[test]
    fn lone_surrogates_are_labels() {
        let (a, lone) = (u32::from('a'), 0xD800);
        let c = coord(&[&[lone], &[a], &[u32::from('b'), lone]]);
        assert_eq!(c.values()[0][..], [lone]);
        assert_eq!((c.min(), c.max()), (Some(1), Some(0)));
        assert!(!c.sorted());
        assert_eq!(c.isin(&[vec![lone]]), [true, false, false]);
        assert_eq!(c.glob(&Glob::parse("b*")), [false, false, true]);
        assert_eq!(c.text(0), "\u{FFFD}");
    }
}
