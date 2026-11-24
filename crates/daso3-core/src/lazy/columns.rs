//! Columns of one value per member, held as compactly as their values
//! repeat: integers as runs of arithmetic sequences, values as dictionary
//! codes, and texts in one buffer under the root they share.

use std::collections::HashMap;
use std::sync::Arc;

/// Integers, one per member.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ints {
    /// `start + m * step` for member `m`: one value throughout at a step of 0.
    Affine { start: i64, step: i64 },
    /// Runs of arithmetic sequences, each from the member it starts at.
    Runs(Vec<Run>),
    /// Each member's own.
    Each(Vec<i64>),
}

/// Members `first..` of a run hold `start + k * step`, `k` counted from
/// `first`, up to the next run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub first: usize,
    pub start: i64,
    pub step: i64,
}

impl Ints {
    /// One value for every member.
    pub fn same(value: i64) -> Ints {
        Ints::Affine {
            start: value,
            step: 0,
        }
    }

    /// The values, held as runs where three words a run beat one a value.
    pub fn of(values: &[i64]) -> Ints {
        let runs = runs(values);
        match runs.len() {
            0 => Ints::same(0),
            1 => Ints::Affine {
                start: runs[0].start,
                step: runs[0].step,
            },
            n if 3 * n <= values.len() => Ints::Runs(runs),
            _ => Ints::Each(values.to_vec()),
        }
    }

    pub fn get(&self, m: usize) -> i64 {
        // the value fits, though a product on the way may not: wrapping
        // gives it exactly
        let at =
            |start: i64, k: usize, step: i64| start.wrapping_add((k as i64).wrapping_mul(step));
        match self {
            Ints::Affine { start, step } => at(*start, m, *step),
            Ints::Runs(runs) => {
                let r = runs.partition_point(|r| r.first <= m) - 1;
                let run = runs[r];
                at(run.start, m - run.first, run.step)
            }
            Ints::Each(values) => values[m],
        }
    }

    /// Whether member `m + 1` holds one more than member `m`, for every
    /// member: each its own, in order.
    pub fn counts_up(&self) -> bool {
        matches!(self, Ints::Affine { step: 1, .. })
    }

    /// The bytes held beside the value itself.
    pub fn heap_bytes(&self) -> usize {
        match self {
            Ints::Affine { .. } => 0,
            Ints::Runs(runs) => runs.capacity() * size_of::<Run>(),
            Ints::Each(values) => values.capacity() * size_of::<i64>(),
        }
    }
}

/// The values as maximal runs, each run as long as its step holds.
fn runs(values: &[i64]) -> Vec<Run> {
    let mut out = vec![];
    let mut first = 0;
    while first < values.len() {
        let step = match values.get(first + 1) {
            Some(next) => next.checked_sub(values[first]),
            None => Some(0),
        };
        let Some(step) = step else {
            // a step past i64 runs one value at a time
            out.push(Run {
                first,
                start: values[first],
                step: 0,
            });
            first += 1;
            continue;
        };
        let mut last = first + 1;
        while last < values.len() && values[last].checked_sub(values[last - 1]) == Some(step) {
            last += 1;
        }
        out.push(Run {
            first,
            start: values[first],
            step,
        });
        first = last;
    }
    out
}

/// Values of any kind, one per member, as codes into the distinct ones.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Coded<T> {
    pub values: Vec<T>,
    pub codes: Ints,
}

impl<T: Clone + PartialEq> Coded<T> {
    /// One value for every member.
    pub fn same(value: T) -> Coded<T> {
        Coded {
            values: vec![value],
            codes: Ints::same(0),
        }
    }

    /// The values, each distinct one held once; a few distinct values are
    /// expected, found by comparing.
    pub fn of(items: impl IntoIterator<Item = T>) -> Coded<T> {
        let mut values: Vec<T> = vec![];
        let codes: Vec<i64> = items
            .into_iter()
            .map(|item| match values.iter().position(|v| *v == item) {
                Some(code) => code as i64,
                None => {
                    values.push(item);
                    values.len() as i64 - 1
                }
            })
            .collect();
        Coded {
            values,
            codes: Ints::of(&codes),
        }
    }

    pub fn get(&self, m: usize) -> &T {
        &self.values[self.codes.get(m) as usize]
    }

    pub fn heap_bytes(&self) -> usize {
        self.values.capacity() * size_of::<T>() + self.codes.heap_bytes()
    }
}

/// Above this many distinct texts, a column holds each member's text.
const DICTIONARY_TEXTS: usize = 64;

/// Texts, one per member.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Texts {
    /// Dictionary codes into the distinct texts.
    Coded(Coded<Arc<str>>),
    /// Hex digests of 32 lowercase characters, as their 16 bytes.
    Hex(Vec<[u8; 16]>),
    /// Each member's text after the root they share: bytes
    /// `ends[m - 1]..ends[m]` of `bytes`.
    Rooted {
        root: Arc<str>,
        bytes: Vec<u8>,
        ends: Ints,
    },
}

impl Texts {
    /// One text for every member.
    pub fn same(text: &str) -> Texts {
        Texts::Coded(Coded::same(Arc::from(text)))
    }

    /// The texts, held as codes where few are distinct, as digests where
    /// each is one, else in one buffer under their shared root.
    pub fn of<'a>(items: impl ExactSizeIterator<Item = &'a str>) -> Texts {
        let count = items.len();
        let mut bytes: Vec<u8> = vec![];
        let mut ends: Vec<i64> = Vec::with_capacity(count);
        let mut distinct: HashMap<&'a str, i64> = HashMap::new();
        let mut codes: Vec<i64> = vec![];
        let mut hex = true;
        for item in items {
            bytes.extend_from_slice(item.as_bytes());
            ends.push(bytes.len() as i64);
            hex &= is_digest(item);
            if distinct.len() <= DICTIONARY_TEXTS {
                let next = distinct.len() as i64;
                codes.push(*distinct.entry(item).or_insert(next));
            }
        }
        if distinct.len() <= DICTIONARY_TEXTS {
            let mut values = vec![Arc::from(""); distinct.len()];
            for (text, code) in distinct {
                values[code as usize] = Arc::from(text);
            }
            return Texts::Coded(Coded {
                values,
                codes: Ints::of(&codes),
            });
        }
        if hex {
            return Texts::Hex(
                bytes
                    .chunks_exact(32)
                    .map(|digest| {
                        let mut out = [0u8; 16];
                        for (o, pair) in out.iter_mut().zip(digest.chunks_exact(2)) {
                            *o = nibble(pair[0]) << 4 | nibble(pair[1]);
                        }
                        out
                    })
                    .collect(),
            );
        }
        let root = shared_root(&bytes, &ends);
        let text = std::str::from_utf8(&bytes[..root]).expect("a root ends between characters");
        let root_text: Arc<str> = Arc::from(text);
        if root > 0 {
            let (mut start, mut kept) = (0usize, 0usize);
            for end in ends.iter_mut() {
                let stop = *end as usize;
                bytes.copy_within(start + root..stop, kept);
                kept += stop - start - root;
                start = stop;
                *end = kept as i64;
            }
            bytes.truncate(kept);
        }
        bytes.shrink_to_fit();
        Texts::Rooted {
            root: root_text,
            bytes,
            ends: Ints::of(&ends),
        }
    }

    /// Member `m`'s text, made.
    pub fn get(&self, m: usize) -> Arc<str> {
        let made = |write: &dyn Fn(&mut String)| {
            MADE.with_borrow_mut(|out| {
                out.clear();
                write(out);
                Arc::from(out.as_str())
            })
        };
        match self {
            Texts::Coded(coded) => coded.get(m).clone(),
            Texts::Hex(digests) => made(&|out| {
                for b in digests[m] {
                    out.push(HEX[(b >> 4) as usize] as char);
                    out.push(HEX[(b & 15) as usize] as char);
                }
            }),
            Texts::Rooted { root, bytes, ends } => {
                let start = if m == 0 { 0 } else { ends.get(m - 1) as usize };
                let rest = &bytes[start..ends.get(m) as usize];
                let rest = std::str::from_utf8(rest).expect("texts split between characters");
                made(&|out| {
                    out.push_str(root);
                    out.push_str(rest);
                })
            }
        }
    }

    pub fn heap_bytes(&self) -> usize {
        match self {
            Texts::Coded(coded) => {
                coded.heap_bytes() + coded.values.iter().map(|v| v.len()).sum::<usize>()
            }
            Texts::Hex(digests) => digests.capacity() * 16,
            Texts::Rooted { root, bytes, ends } => {
                root.len() + bytes.capacity() + ends.heap_bytes()
            }
        }
    }
}

const HEX: &[u8; 16] = b"0123456789abcdef";

thread_local! {
    /// Where a text is made before it is shared, so each costs one allocation.
    static MADE: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

fn is_digest(text: &str) -> bool {
    text.len() == 32 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn nibble(c: u8) -> u8 {
    match c {
        b'0'..=b'9' => c - b'0',
        _ => c - b'a' + 10,
    }
}

/// The length of the longest prefix every text shares, ending between
/// characters.
fn shared_root(bytes: &[u8], ends: &[i64]) -> usize {
    let Some(&first_end) = ends.first() else {
        return 0;
    };
    let first = &bytes[..first_end as usize];
    let mut root = first.len();
    let mut start = first_end as usize;
    for &end in &ends[1..] {
        let text = &bytes[start..end as usize];
        root = root.min(text.len());
        root = first[..root]
            .iter()
            .zip(text)
            .position(|(a, b)| a != b)
            .unwrap_or(root);
        start = end as usize;
        if root == 0 {
            return 0;
        }
    }
    // back off to a character boundary of the first text
    while root > 0 && root < first.len() && (first[root] & 0xc0) == 0x80 {
        root -= 1;
    }
    root
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lazy::cases::Rng;

    #[test]
    fn ints_give_back_their_values() {
        let mut rng = Rng(7);
        for seed in 0..400 {
            let n = rng.below(60);
            let mut values = vec![];
            let mut at = rng.range(-5, 5);
            for _ in 0..n {
                // mostly runs of one step, now and then a jump or an extreme
                match rng.below(12) {
                    0 => at = rng.range(-1000, 1000),
                    1 => at = i64::MAX - rng.range(0, 3),
                    2 => at = i64::MIN + rng.range(0, 3),
                    _ => at = at.wrapping_add(3),
                }
                values.push(at);
            }
            let ints = Ints::of(&values);
            let back: Vec<i64> = (0..n).map(|m| ints.get(m)).collect();
            assert_eq!(back, values, "seed {seed}: {ints:?}");
        }
    }

    #[test]
    fn runs_past_the_range_of_their_products() {
        let values = [i64::MIN, -1, i64::MAX - 1];
        let ints = Ints::of(&values);
        assert!(matches!(ints, Ints::Affine { .. }));
        assert_eq!((0..3).map(|m| ints.get(m)).collect::<Vec<_>>(), values);
    }

    #[test]
    fn steady_ints_hold_no_values() {
        let laid: Vec<i64> = (0..1000).map(|m| 100 * m).collect();
        assert_eq!(
            Ints::of(&laid),
            Ints::Affine {
                start: 0,
                step: 100
            }
        );
        let mut gapped = laid.clone();
        gapped[500..].iter_mut().for_each(|x| *x += 7);
        assert!(matches!(Ints::of(&gapped), Ints::Runs(ref r) if r.len() == 2));
        let jumpy: Vec<i64> = (0..100).map(|m| m * m).collect();
        assert!(matches!(Ints::of(&jumpy), Ints::Each(_)));
    }

    #[test]
    fn texts_give_back_their_texts() {
        let paths: Vec<String> = (0..200).map(|i| format!("/data/é/f_{i:04}.h5")).collect();
        let digests: Vec<String> = (0..200u128).map(|i| format!("{:032x}", i * 7919)).collect();
        let few: Vec<String> = (0..200).map(|i| format!("key{}", i % 3)).collect();
        let shared: Vec<String> = (0..200)
            .map(|i| format!("é{}", ["a", "b"][i % 2]))
            .collect();
        for texts in [&paths, &digests, &few, &shared] {
            let column = Texts::of(texts.iter().map(String::as_str));
            for (m, text) in texts.iter().enumerate() {
                assert_eq!(&*column.get(m), text.as_str());
            }
        }
        let rooted = Texts::of(paths.iter().map(String::as_str));
        assert!(matches!(rooted, Texts::Rooted { ref root, .. } if &**root == "/data/é/f_0"));
        assert!(matches!(
            Texts::of(digests.iter().map(String::as_str)),
            Texts::Hex(_)
        ));
        assert!(matches!(
            Texts::of(few.iter().map(String::as_str)),
            Texts::Coded(_)
        ));
    }

    #[test]
    fn a_shared_root_ends_between_characters() {
        // the texts part inside the two bytes of one character
        let texts = ["aé", "aè"];
        let column = Texts::of(texts.iter().copied());
        assert_eq!(&*column.get(0), "aé");
        assert_eq!(&*column.get(1), "aè");
        let many: Vec<String> = (0..100)
            .map(|i| format!("é{i}"))
            .chain(["è".into()])
            .collect();
        let column = Texts::of(many.iter().map(String::as_str));
        assert!(matches!(column, Texts::Rooted { ref root, .. } if root.is_empty()));
        assert_eq!(&*column.get(100), "è");
    }
}
