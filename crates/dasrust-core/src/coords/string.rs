//! String coordinates: labels that are text, ordered by code point, selected
//! by value, glob or position.

use std::sync::{Arc, OnceLock};

use crate::coords::identity::STRING_CLASS;
use crate::error::{Error, Result};
use crate::values::glob::Glob;
use crate::values::ids::{Json, h};
use crate::values::{DType, Store};

/// A coordinate of unicode labels (numpy `<U{n}`), immutable. Each label
/// is its code points as Python holds them, a lone surrogate among them,
/// written as UTF-8 writes any code point: valid text is its UTF-8, and
/// byte order is code point order.
///
/// Its store is read, not replaced, so the data id hashed of it stays its:
///
/// ```compile_fail
/// use std::sync::Arc;
/// use dasrust_core::coords::string::StringCoord;
/// use dasrust_core::values::{DType, Store};
///
/// let mut coord = StringCoord::of_labels(&["A"]).unwrap();
/// let _ = coord.data_id();
/// coord.store = Arc::new(Store::new(DType::Str(2), false, vec![1], vec![65, 0, 0, 0, 0, 0, 0, 0]));
/// ```
#[derive(Debug)]
pub struct StringCoord {
    /// Private, so the labels and id made of it cannot outlive it.
    store: Arc<Store>,
    values: Vec<Box<[u8]>>,
    /// The data id, hashed once: the labels never change.
    data_id: OnceLock<String>,
}

/// Code points as UTF-8 writes each, beyond the scalar values too: a lone
/// surrogate as its three bytes, a point past U+10FFFF in the longer forms.
pub fn encoded(points: impl IntoIterator<Item = u32>) -> Vec<u8> {
    let mut out = vec![];
    for c in points {
        if c < 0x80 {
            out.push(c as u8);
            continue;
        }
        // the bytes a point takes: each holds six of its bits, less the lead's
        let n = [0x800, 0x1_0000, 0x20_0000, 0x400_0000, 0x8000_0000]
            .iter()
            .position(|&limit| c < limit)
            .map_or(7, |k| k + 2);
        let lead = (0xFF00u16 >> n) as u8 | (u64::from(c) >> (6 * (n - 1))) as u8;
        out.push(lead);
        out.extend(
            (0..n - 1)
                .rev()
                .map(|k| 0x80 | ((c >> (6 * k)) & 0x3F) as u8),
        );
    }
    out
}

/// The code points `encoded` wrote.
fn points(bytes: &[u8]) -> impl Iterator<Item = u32> + Clone + '_ {
    let mut at = 0;
    std::iter::from_fn(move || {
        let lead = *bytes.get(at)?;
        // a lead byte's ones count its bytes, the rest are its value's
        let n = lead.leading_ones().max(1) as usize;
        let mut c = u32::from(lead & if n == 1 { 0x7F } else { 0x7F >> n });
        for &b in &bytes[at + 1..at + n] {
            c = c << 6 | u32::from(b & 0x3F);
        }
        at += n;
        Some(c)
    })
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
                    let points = c.as_chunks::<4>().0.iter().map(|&b| {
                        if store.big_endian {
                            u32::from_be_bytes(b)
                        } else {
                            u32::from_le_bytes(b)
                        }
                    });
                    let mut label = encoded(points);
                    // numpy strips trailing NULs from a fixed-width string
                    while label.last() == Some(&0) {
                        label.pop();
                    }
                    label.into_boxed_slice()
                })
                .collect()
        };
        Ok(StringCoord {
            store,
            values,
            data_id: OnceLock::new(),
        })
    }

    /// Text labels as numpy holds a tuple of them: `<U{n}`, as wide as the
    /// longest label and at least one character.
    pub fn of_labels<S: AsRef<str>>(labels: &[S]) -> Result<StringCoord> {
        let width = labels
            .iter()
            .map(|l| l.as_ref().chars().count())
            .max()
            .unwrap_or(0)
            .max(1);
        let mut bytes = Vec::with_capacity(labels.len() * width * 4);
        for label in labels {
            let mut count = 0;
            for c in label.as_ref().chars() {
                bytes.extend_from_slice(&u32::from(c).to_le_bytes());
                count += 1;
            }
            bytes.extend(std::iter::repeat_n(0u8, (width - count) * 4));
        }
        let store = Store::new(DType::Str(width), false, vec![labels.len()], bytes);
        StringCoord::new(Arc::new(store))
    }

    pub fn values(&self) -> &[Box<[u8]>] {
        &self.values
    }

    /// A label as text, a code point no char can hold replaced.
    pub fn text(&self, i: usize) -> String {
        let point = |p: u32| char::from_u32(p).unwrap_or(char::REPLACEMENT_CHARACTER);
        points(&self.values[i]).map(point).collect()
    }

    pub fn shape(&self) -> &[usize] {
        &self.store.shape
    }

    /// The store the labels are read from.
    pub fn store(&self) -> &Arc<Store> {
        &self.store
    }

    /// A 0-d or empty shape.
    pub fn degenerate(&self) -> bool {
        self.store.shape.is_empty() || self.store.size() == 0
    }

    /// `data_id`: the class path, no units, and the labels' hash.
    pub fn data_id(&self) -> String {
        self.id().to_string()
    }

    /// `data_id`, borrowed.
    pub fn id(&self) -> &str {
        self.data_id.get_or_init(|| {
            let array = Json::List(vec![Json::str("array"), Json::str(&**self.store.id())]);
            h(
                "coord",
                Json::List(vec![Json::str(STRING_CLASS), Json::Null, array]),
            )
        })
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

    /// Which labels equal one of these (`np.isin`), each as `encoded`
    /// writes it.
    pub fn isin(&self, probes: &[Vec<u8>]) -> Vec<bool> {
        let wanted: std::collections::HashSet<&[u8]> = probes.iter().map(Vec::as_slice).collect();
        self.values.iter().map(|v| wanted.contains(&**v)).collect()
    }

    /// Which labels a glob matches, as SQLite's GLOB matches.
    pub fn glob(&self, glob: &Glob) -> Vec<bool> {
        let matched = |v: &[u8]| match std::str::from_utf8(v) {
            Ok(text) => glob.matches(text),
            Err(_) => glob.matches_points(points(v)),
        };
        crate::pool::map(self.values.len(), |i| matched(&self.values[i]))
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
        assert_eq!(c.values()[0][..], [0xED, 0xA0, 0x80]);
        assert_eq!((c.min(), c.max()), (Some(1), Some(0)));
        assert!(!c.sorted());
        assert_eq!(c.isin(&[encoded([lone])]), [true, false, false]);
        assert_eq!(c.text(0), "\u{FFFD}");
        let ab = coord(&[&[a], &[u32::from('b')]]);
        assert_eq!((ab.min(), ab.max()), (Some(0), Some(1)));
    }

    #[test]
    fn globs_read_a_lone_surrogate_as_text() {
        let lone = 0xD800;
        let c = coord(&[&[lone], &[u32::from('a')], &[u32::from('b'), lone]]);
        assert_eq!(c.glob(&Glob::parse("b*")), [false, false, true]);
    }

    #[test]
    fn every_code_point_round_trips_in_order() {
        let mut points: Vec<u32> = (0..0x2_0000).step_by(7).collect();
        points.extend([0xD800, 0xDFFF, 0x10_FFFF, 0x11_0000, 0x7FFF_FFFF, u32::MAX]);
        // each length's first point and the one before it
        for first in [0x800, 0x1_0000, 0x20_0000, 0x400_0000, 0x8000_0000] {
            points.extend([first - 1, first]);
        }
        points.sort_unstable();
        points.dedup();
        let labels: Vec<Vec<u8>> = points.iter().map(|&p| encoded([p])).collect();
        assert!(
            labels.windows(2).all(|w| w[0] < w[1]),
            "byte order is point order"
        );
        for (label, &p) in labels.iter().zip(&points) {
            assert_eq!(points_of(label), [p]);
        }
        assert_eq!(encoded("aé€😀".chars().map(u32::from)), "aé€😀".as_bytes());
        let edges = "\u{7FF}\u{800}\u{FFFF}\u{10000}";
        assert_eq!(encoded(edges.chars().map(u32::from)), edges.as_bytes());
    }

    fn points_of(bytes: &[u8]) -> Vec<u32> {
        points(bytes).collect()
    }
}
