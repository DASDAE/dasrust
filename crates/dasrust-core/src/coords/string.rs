//! String coordinates: labels that are text, ordered by code point, selected
//! by value, glob or position.

use std::sync::{Arc, OnceLock};

use crate::coords::identity::STRING_CLASS;
use crate::error::{Error, Result};
use crate::values::glob::Glob;
use crate::values::ids::{Json, h};
use crate::values::{DType, Store};

/// A coordinate of unicode labels (numpy `<U{n}`, as wide as the longest),
/// immutable. Each label is its code points as Python holds them, a lone
/// surrogate among them, written as UTF-8 writes any code point: valid text
/// is its UTF-8, and byte order is code point order.
///
/// Its store is read, not replaced, so the data id hashed of it stays its:
///
/// ```compile_fail
/// use std::sync::Arc;
/// use dasrust_core::coords::string::StringCoord;
/// use dasrust_core::values::{DType, Store};
///
/// let mut coord = StringCoord::of_labels(&["A"]);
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
    /// A string coordinate of a `<U{n}` store, which it keeps where that is
    /// native and as wide as its longest label.
    pub fn new(store: Arc<Store>) -> Result<StringCoord> {
        let DType::Str(chars) = store.dtype else {
            return Err(Error::coord("CoordString requires string-like data."));
        };
        let point = |b: &[u8; 4]| match store.big_endian {
            true => u32::from_be_bytes(*b),
            false => u32::from_le_bytes(*b),
        };
        let mut longest = 0;
        let mut values = vec![Box::default(); store.size()];
        if chars > 0 {
            let held = store.bytes().chunks_exact(4 * chars);
            for (value, label) in values.iter_mut().zip(held) {
                let label = label.as_chunks::<4>().0;
                // numpy strips trailing NULs from a fixed-width string
                let used = label
                    .iter()
                    .rposition(|b| *b != [0; 4])
                    .map_or(0, |i| i + 1);
                longest = longest.max(used);
                *value = encoded(label[..used].iter().map(point)).into();
            }
        }
        if chars != longest.max(1) || store.big_endian {
            return Ok(StringCoord::of_encoded(values, store.shape.clone()));
        }
        Ok(StringCoord {
            store,
            values,
            data_id: OnceLock::new(),
        })
    }

    /// The labels at `order` among those of `parts` laid end to end, in an
    /// array of `shape`.
    pub fn taken(parts: &[&StringCoord], order: &[usize], shape: Vec<usize>) -> StringCoord {
        let labels: Vec<&Box<[u8]>> = parts.iter().flat_map(|t| &t.values).collect();
        StringCoord::of_encoded(order.iter().map(|&k| labels[k].clone()).collect(), shape)
    }

    /// Labels, each as `encoded` writes it, in an array of `shape` as wide
    /// as the longest and at least one character, so equal labels have one
    /// id however they were stored.
    fn of_encoded(values: Vec<Box<[u8]>>, shape: Vec<usize>) -> StringCoord {
        let longest = values.iter().map(|v| points(v).count()).max();
        let width = longest.unwrap_or(0).max(1);
        let mut bytes = Vec::with_capacity(values.len() * width * 4);
        for (i, value) in values.iter().enumerate() {
            bytes.extend(points(value).flat_map(u32::to_le_bytes));
            bytes.resize((i + 1) * width * 4, 0);
        }
        StringCoord {
            store: Arc::new(Store::new(DType::Str(width), false, shape, bytes)),
            values,
            data_id: OnceLock::new(),
        }
    }

    /// Text labels as numpy holds a tuple of them.
    pub fn of_labels<S: AsRef<str>>(labels: &[S]) -> StringCoord {
        let held = |l: &S| l.as_ref().trim_end_matches('\0').as_bytes().into();
        StringCoord::of_encoded(labels.iter().map(held).collect(), vec![labels.len()])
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

    /// Which labels equal one of these texts, each as `encoded` writes it, or
    /// are matched by one of these globs.
    pub fn among(&self, probes: &[Vec<u8>], globs: &[Glob]) -> Vec<bool> {
        let mut mask = self.isin(probes);
        for glob in globs {
            let matched = self.glob(glob);
            mask.iter_mut().zip(matched).for_each(|(m, x)| *m |= x);
        }
        mask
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
    fn labels_are_one_coordinate_however_stored() {
        let (a, b) = (u32::from('a'), u32::from('b'));
        let natural = coord(&[&[a], &[b, a], &[]]);
        assert_eq!(natural.store().dtype, DType::Str(2));
        let stored = |width: usize, big: bool| {
            let mut bytes = vec![];
            for label in [&[a][..], &[b, a], &[]] {
                for k in 0..width {
                    let point = label.get(k).copied().unwrap_or(0);
                    bytes.extend(match big {
                        true => point.to_be_bytes(),
                        false => point.to_le_bytes(),
                    });
                }
            }
            Arc::new(Store::new(DType::Str(width), big, vec![3], bytes))
        };
        for (width, big) in [(2, false), (5, false), (2, true), (5, true)] {
            let store = stored(width, big);
            let held = StringCoord::new(store.clone()).unwrap();
            assert_eq!(held.values(), natural.values());
            assert_eq!(held.data_id(), natural.data_id());
            // one stored so already is held as it is
            assert_eq!(
                Arc::ptr_eq(held.store(), &store),
                (width, big) == (2, false)
            );
        }
        assert_eq!(
            StringCoord::of_labels(&["a", "ba\0", ""]).id(),
            natural.id()
        );
        // no label is longer than none
        for width in [0, 4] {
            let none = Arc::new(Store::new(DType::Str(width), false, vec![0], vec![]));
            assert_eq!(StringCoord::new(none).unwrap().store().dtype, DType::Str(1));
        }
    }

    #[test]
    fn globs_read_a_lone_surrogate_as_text() {
        let lone = 0xD800;
        let c = coord(&[&[lone], &[u32::from('a')], &[u32::from('b'), lone]]);
        assert_eq!(c.glob(&Glob::parse("b*")), [false, false, true]);
        let globs = [Glob::parse("b*"), Glob::parse("c*")];
        assert_eq!(c.among(&[b"a".to_vec()], &globs), [false, true, true]);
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
