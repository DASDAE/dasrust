//! What reads of one chunked dataset share while its file is held: the
//! chunk index, walked once, and the chunks a read cut through, decoded
//! once and kept until reads have taken every sample of them that lies in
//! the dataset, so bands that cut a compressed chunk inflate it once.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};

use super::layout::Chunk;
use super::{Decline, Result};
use crate::pool::locked;

/// The bytes of cut chunks a dataset keeps decoded at most; past it the
/// oldest is let go, and decoded again where read again.
const KEPT_BYTES: usize = 128 << 20;

type Slot = Arc<OnceLock<std::result::Result<Arc<Vec<u8>>, Decline>>>;

/// A cut chunk, decoded or being decoded, and how many of its samples
/// reads have taken.
struct Held {
    slot: Slot,
    taken: u64,
}

#[derive(Default)]
struct Kept {
    chunks: HashMap<Vec<u64>, Held>,
    order: VecDeque<Vec<u64>>,
    bytes: usize,
}

/// A chunked dataset's index and the cut chunks it keeps.
#[derive(Default)]
pub struct Chunks {
    index: OnceLock<Option<Arc<Vec<Chunk>>>>,
    kept: Mutex<Kept>,
}

impl std::fmt::Debug for Chunks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Chunks")
    }
}

impl Chunks {
    /// The chunk index, walked by `walk` the first time.
    pub fn index(&self, walk: impl FnOnce() -> Option<Vec<Chunk>>) -> Option<Arc<Vec<Chunk>>> {
        self.index.get_or_init(|| walk().map(Arc::new)).clone()
    }

    /// A chunk a read cut through, `decode`d once however many reads
    /// ask for it at once; `size` is its decoded bytes.
    pub fn cut(
        &self,
        offsets: &[u64],
        size: usize,
        decode: impl FnOnce() -> Result<Vec<u8>>,
    ) -> Result<Arc<Vec<u8>>> {
        let slot = {
            let mut kept = locked(&self.kept);
            match kept.chunks.get(offsets) {
                Some(held) => held.slot.clone(),
                None => {
                    while kept.bytes + size > KEPT_BYTES {
                        let Some(oldest) = kept.order.pop_front() else {
                            break;
                        };
                        if kept.chunks.remove(&oldest).is_some() {
                            kept.bytes -= size;
                        }
                    }
                    let slot = Slot::default();
                    let held = Held {
                        slot: slot.clone(),
                        taken: 0,
                    };
                    kept.chunks.insert(offsets.to_vec(), held);
                    kept.order.push_back(offsets.to_vec());
                    kept.bytes += size;
                    slot
                }
            }
        };
        slot.get_or_init(|| decode().map(Arc::new)).clone()
    }

    /// Note that a read took `count` of a cut chunk's `inside` samples
    /// (those within the dataset); one fully taken is let go.
    pub fn taken(&self, offsets: &[u64], count: u64, inside: u64, size: usize) {
        let mut kept = locked(&self.kept);
        let done = match kept.chunks.get_mut(offsets) {
            Some(held) => {
                held.taken += count;
                held.taken >= inside
            }
            None => false,
        };
        if done {
            kept.chunks.remove(offsets);
            kept.order.retain(|o| o != offsets);
            kept.bytes -= size;
        }
    }

    #[cfg(test)]
    fn kept(&self) -> usize {
        locked(&self.kept).chunks.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn a_cut_chunk_decodes_once_and_goes_when_taken() {
        let chunks = Chunks::default();
        let decoded = AtomicUsize::new(0);
        let decode = || {
            decoded.fetch_add(1, Ordering::Relaxed);
            Ok(vec![7u8; 8])
        };
        for _ in 0..3 {
            let got = chunks.cut(&[0, 4], 8, decode).unwrap();
            assert_eq!(*got, vec![7u8; 8]);
            chunks.taken(&[0, 4], 2, 6, 8);
        }
        assert_eq!(decoded.load(Ordering::Relaxed), 1);
        assert_eq!(chunks.kept(), 0, "six of six samples taken");
        chunks.cut(&[0, 4], 8, decode).unwrap();
        assert_eq!(decoded.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn the_oldest_goes_past_the_bound() {
        for capacity in [2, 3, 4] {
            let chunks = Chunks::default();
            let size = KEPT_BYTES / capacity;
            for k in 0..capacity * 3 {
                chunks.cut(&[k as u64], size, || Ok(vec![])).unwrap();
                assert_eq!(chunks.kept(), (k + 1).min(capacity));
            }
        }
    }

    #[test]
    fn taking_a_chunk_frees_its_budget_and_keeps_other_evictions_ordered() {
        let chunks = Chunks::default();
        let size = KEPT_BYTES / 4;
        let decoded: [_; 8] = std::array::from_fn(|_| std::cell::Cell::new(0));
        let read = |index: usize| {
            chunks
                .cut(&[index as u64], size, || {
                    decoded[index].set(decoded[index].get() + 1);
                    Ok(vec![])
                })
                .unwrap();
        };
        for index in 0..4 {
            read(index);
        }
        chunks.taken(&[0], 1, 1, size);
        assert_eq!(chunks.kept(), 3);
        for index in 4..8 {
            read(index);
            assert_eq!(chunks.kept(), 4);
        }
        read(4);
        assert_eq!(decoded[4].get(), 1, "a newer chunk is still cached");
        read(1);
        assert_eq!(
            decoded[1].get(),
            2,
            "the oldest remaining chunk was evicted"
        );
    }

    #[test]
    fn the_index_is_walked_once() {
        let chunks = Chunks::default();
        let walks = AtomicUsize::new(0);
        for _ in 0..3 {
            chunks.index(|| {
                walks.fetch_add(1, Ordering::Relaxed);
                Some(vec![])
            });
        }
        assert_eq!(walks.load(Ordering::Relaxed), 1);
    }
}
