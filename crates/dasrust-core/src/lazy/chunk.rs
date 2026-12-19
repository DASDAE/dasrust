//! Members as columns, shared by every array cut from them: where each is
//! placed, which source it reads and through which cast, and the stored
//! sources themselves as columns.

use std::sync::{Arc, OnceLock};

use super::block::{Block, Member};
use super::columns::{Coded, Ints, Texts};
use super::rows::Rows;
use super::source::{Layout, OnChange, Plain, Source, Stat, Stored};
use crate::error::Result;
use crate::values::CoordDType;

/// A block of at most this many sources keeps them whole.
const WHOLE_SOURCES: usize = 16;

/// The placement fields of a member, each per axis, in `Member`'s order.
pub const FIELDS: usize = 5;
pub const OUT_START: usize = 0;
pub const OUT_STOP: usize = 1;
pub const SRC_AXIS: usize = 2;
pub const SRC_START: usize = 3;
pub const SRC_EXTENT: usize = 4;

/// Each stored row's byte offsets, none for a row without a layout.
#[derive(Debug)]
pub struct Layouts {
    offsets: Vec<i64>,
    /// Where each row's offsets end in `offsets`.
    ends: Ints,
    chunk_rows: Ints,
}

impl Layouts {
    /// The layouts of rows; None where no row has one.
    pub fn of<'a>(rows: impl ExactSizeIterator<Item = Option<&'a Layout>>) -> Option<Layouts> {
        let (mut offsets, mut ends, mut chunk_rows) = (vec![], vec![], vec![]);
        for layout in rows {
            if let Some(layout) = layout {
                debug_assert!(!layout.offsets.is_empty(), "a layout locates some rows");
                offsets.extend_from_slice(&layout.offsets);
            }
            ends.push(offsets.len() as i64);
            chunk_rows.push(layout.map_or(0, |l| l.chunk_rows));
        }
        (!offsets.is_empty()).then(|| Layouts {
            offsets,
            ends: Ints::of(&ends),
            chunk_rows: Ints::of(&chunk_rows),
        })
    }

    fn get(&self, r: usize) -> Option<Layout> {
        let start = if r == 0 { 0 } else { self.ends.get(r - 1) };
        let stop = self.ends.get(r);
        (stop > start).then(|| Layout {
            offsets: self.offsets[start as usize..stop as usize].to_vec(),
            chunk_rows: self.chunk_rows.get(r),
        })
    }

    fn heap_bytes(&self) -> usize {
        self.offsets.capacity() * 8 + self.ends.heap_bytes() + self.chunk_rows.heap_bytes()
    }
}

/// Each stored row's stat, where rows state one.
#[derive(Debug)]
pub struct Stats {
    mtime_ns: Ints,
    size: Ints,
    /// 1 for a row that states one, where not all do.
    stated: Option<Ints>,
}

impl Stats {
    /// The stats of rows; None where no row states one.
    pub fn of(rows: impl ExactSizeIterator<Item = Option<Stat>>) -> Option<Stats> {
        let (mut mtime_ns, mut size, mut stated) = (vec![], vec![], vec![]);
        for stat in rows {
            stated.push(stat.is_some() as i64);
            mtime_ns.push(stat.map_or(0, |s| s.mtime_ns));
            size.push(stat.map_or(0, |s| s.size as i64));
        }
        let every = stated.iter().all(|&s| s == 1);
        stated.contains(&1).then(|| Stats {
            mtime_ns: Ints::of(&mtime_ns),
            size: Ints::of(&size),
            stated: (!every).then(|| Ints::of(&stated)),
        })
    }

    fn get(&self, r: usize) -> Option<Stat> {
        let stated = self.stated.as_ref().is_none_or(|s| s.get(r) == 1);
        stated.then(|| Stat {
            mtime_ns: self.mtime_ns.get(r),
            size: self.size.get(r) as u64,
        })
    }
}

/// Stored arrays as columns, a row each: what `Stored` holds.
#[derive(Debug)]
pub struct Stores {
    pub len: usize,
    pub path: Texts,
    pub format: Texts,
    pub version: Texts,
    pub key: Texts,
    pub origin_id: Texts,
    pub dtype: Coded<CoordDType>,
    pub layouts: Option<Layouts>,
    pub stats: Option<Stats>,
    pub on_change: Coded<OnChange>,
    /// The rows the engine found plain, by row, in order.
    pub plain: Vec<(usize, Plain)>,
}

impl Stores {
    /// The stored arrays as columns.
    pub fn of(rows: &[&Stored]) -> Stores {
        let texts = |field: fn(&Stored) -> &str| Texts::of(rows.iter().map(|s| field(s)));
        Stores {
            len: rows.len(),
            path: texts(|s| &s.path),
            format: texts(|s| &s.format),
            version: texts(|s| &s.version),
            key: texts(|s| &s.key),
            origin_id: texts(|s| &s.origin_id),
            dtype: Coded::of(rows.iter().map(|s| s.dtype.clone())),
            layouts: Layouts::of(rows.iter().map(|s| s.layout.as_ref())),
            stats: Stats::of(rows.iter().map(|s| s.stat)),
            on_change: Coded::of(rows.iter().map(|s| s.on_change)),
            plain: rows
                .iter()
                .enumerate()
                .filter_map(|(r, s)| Some((r, s.plain.clone()?)))
                .collect(),
        }
    }

    /// Row `r`, made; with no origin id unless `ids`.
    pub fn get(&self, r: usize, ids: bool) -> Stored {
        let plain = self
            .plain
            .binary_search_by_key(&r, |(at, _)| *at)
            .ok()
            .map(|i| self.plain[i].1.clone());
        Stored {
            path: self.path.get(r),
            format: self.format.get(r),
            version: self.version.get(r),
            key: self.key.get(r),
            origin_id: match ids {
                true => self.origin_id.get(r),
                false => Arc::from(""),
            },
            dtype: self.dtype.get(r).clone(),
            layout: self.layouts.as_ref().and_then(|l| l.get(r)),
            stat: self.stats.as_ref().and_then(|s| s.get(r)),
            on_change: *self.on_change.get(r),
            plain,
        }
    }

    fn heap_bytes(&self) -> usize {
        [
            &self.path,
            &self.format,
            &self.version,
            &self.key,
            &self.origin_id,
        ]
        .iter()
        .map(|t| t.heap_bytes())
        .sum::<usize>()
            + self.dtype.heap_bytes()
            + self.layouts.as_ref().map_or(0, Layouts::heap_bytes)
            + self.stats.as_ref().map_or(0, |s| {
                s.mtime_ns.heap_bytes()
                    + s.size.heap_bytes()
                    + s.stated.as_ref().map_or(0, Ints::heap_bytes)
            })
            + self.on_change.heap_bytes()
            + self.plain.capacity() * size_of::<(usize, Plain)>()
    }
}

/// The stored arrays a chunk's members read: as columns, or as rows of an
/// index read when a fill needs them.
#[derive(Debug)]
pub enum Kept {
    Columns(Box<Stores>),
    Index(Rows),
}

impl Kept {
    fn len(&self) -> usize {
        match self {
            Kept::Columns(stores) => stores.len,
            Kept::Index(rows) => rows.len,
        }
    }

    fn heap_bytes(&self) -> usize {
        match self {
            Kept::Columns(stores) => stores.heap_bytes(),
            Kept::Index(rows) => rows.heap_bytes(),
        }
    }
}

/// Members as columns.
#[derive(Debug)]
pub struct Chunk {
    len: usize,
    ndim: usize,
    /// Each placement field on each axis: `place[field * ndim + axis]`.
    place: Vec<Ints>,
    /// The source each member reads: a stored array `kept` holds below its
    /// count, else one of `whole`, after them.
    source: Ints,
    cast: Coded<Option<CoordDType>>,
    kept: Option<Kept>,
    whole: Arc<[Source]>,
    /// Every source made, kept once a fill has made them all (`made`).
    made: OnceLock<Arc<[Source]>>,
}

/// A fill of some of a chunk's members makes and keeps all its sources
/// where it has at most this many; a fill of all of them always does.
const KEPT_SOURCES: usize = 1 << 16;

impl Chunk {
    /// Members as columns: `place` each placement field on each axis, `source`
    /// each member's source among the stored arrays `kept` holds and then
    /// `whole`.
    pub fn new(
        len: usize,
        place: Vec<Ints>,
        source: Ints,
        cast: Coded<Option<CoordDType>>,
        kept: Option<Kept>,
        whole: Arc<[Source]>,
    ) -> Chunk {
        assert_eq!(place.len() % FIELDS, 0, "every field on every axis");
        Chunk {
            len,
            ndim: place.len() / FIELDS,
            place,
            source,
            cast,
            kept,
            whole,
            made: OnceLock::new(),
        }
    }

    /// A block's members as columns; a large block's stored sources become
    /// columns too, a small one's are kept whole.
    pub fn of_block(block: &Block) -> Chunk {
        Chunk::of_block_as(block, block.sources.len() > WHOLE_SOURCES)
    }

    /// A block's members as columns, its sources kept whole, as a join
    /// copies small arrays' members: made already, they are not packed.
    pub fn of_block_whole(block: &Block) -> Chunk {
        Chunk::of_block_as(block, false)
    }

    fn of_block_as(block: &Block, packed: bool) -> Chunk {
        let (len, ndim) = (block.len(), block.ndim());
        let mut place = Vec::with_capacity(FIELDS * ndim);
        let columns = [
            &block.out_start,
            &block.out_stop,
            &block.src_axis,
            &block.src_start,
            &block.src_extent,
        ];
        let mut values = Vec::with_capacity(len);
        for column in columns {
            for a in 0..ndim {
                values.clear();
                values.extend((0..len).map(|m| column[m * ndim + a]));
                place.push(Ints::of(&values));
            }
        }
        // stored sources first, as columns, where packed; else the block's
        // own, shared
        let mut code: Vec<usize> = (0..block.sources.len()).collect();
        let (mut stored, mut whole) = (vec![], vec![]);
        if packed {
            for (s, source) in block.sources.iter().enumerate() {
                if let Source::Stored(row) = source {
                    code[s] = stored.len();
                    stored.push(row);
                }
            }
            for (s, source) in block.sources.iter().enumerate() {
                if !matches!(source, Source::Stored(_)) {
                    code[s] = stored.len() + whole.len();
                    whole.push(source.clone());
                }
            }
        }
        let whole: Arc<[Source]> = match packed {
            true => Arc::from(whole),
            false => block.sources.clone(),
        };
        let sources: Vec<i64> = block
            .source
            .iter()
            .map(|&s| code[s as usize] as i64)
            .collect();
        let cast = Coded::of(
            block
                .cast
                .iter()
                .map(|c| c.map(|c| block.casts[c as usize].clone())),
        );
        let kept = (!stored.is_empty()).then(|| Kept::Columns(Box::new(Stores::of(&stored))));
        Chunk::new(len, place, Ints::of(&sources), cast, kept, whole)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Member `m`'s placement field `field` on `axis`.
    pub fn field(&self, field: usize, axis: usize, m: usize) -> i64 {
        self.place[field * self.ndim + axis].get(m)
    }

    /// The first value and step of placement field `field` on `axis`,
    /// where every member's follows from the one before by that step.
    pub fn steady(&self, field: usize, axis: usize) -> Option<(i64, i64)> {
        match self.place[field * self.ndim + axis] {
            Ints::Affine { start, step } => Some((start, step)),
            _ => None,
        }
    }

    /// Write member `m`'s placement into `out`; its source and cast are
    /// the caller's.
    pub fn place(&self, m: usize, out: &mut Member) {
        let fields = [
            &mut out.out_start,
            &mut out.out_stop,
            &mut out.src_axis,
            &mut out.src_start,
            &mut out.src_extent,
        ];
        for (f, column) in fields.into_iter().enumerate() {
            column.clear();
            column.extend((0..self.ndim).map(|a| self.field(f, a, m)));
        }
    }

    /// The code of the source member `m` reads.
    pub fn source_code(&self, m: usize) -> usize {
        self.source.get(m) as usize
    }

    /// Whether each member reads a source of its own, codes counting up.
    pub fn sources_count_up(&self) -> bool {
        self.len <= 1 || self.source.counts_up()
    }

    /// Every source, made once and kept, for a fill of `touched` of the
    /// members: None where the chunk keeps none, its sources being rows of
    /// an index (which a fill reads again each time), or many and only some
    /// touched.
    pub fn made(&self, touched: usize) -> Result<Option<&Arc<[Source]>>> {
        if let Some(made) = self.made.get() {
            return Ok(Some(made));
        }
        if self.kept.is_none() {
            return Ok(Some(&self.whole));
        }
        let count = self.kept.as_ref().map_or(0, Kept::len) + self.whole.len();
        if self.reads_index() || (touched < self.len && count > KEPT_SOURCES) {
            return Ok(None);
        }
        let mut all = Vec::with_capacity(count);
        self.sources(&(0..count).collect::<Vec<_>>(), &mut all, true)?;
        Ok(Some(self.made.get_or_init(|| Arc::from(all))))
    }

    /// Whether the members read rows of an index.
    fn reads_index(&self) -> bool {
        matches!(self.kept, Some(Kept::Index(_)))
    }

    /// The sources of these codes, made, onto the end of `out`; their
    /// origin ids too where `ids`.
    pub fn sources(&self, codes: &[usize], out: &mut Vec<Source>, ids: bool) -> Result<()> {
        if let Some(made) = self.made.get() {
            out.extend(codes.iter().map(|&c| made[c].clone()));
            return Ok(());
        }
        if let Some(Kept::Index(rows)) = &self.kept {
            // an index's members each read a row of their own
            let samples: Vec<i64> = (codes.iter())
                .map(|&m| {
                    (0..self.ndim)
                        .map(|a| self.field(SRC_EXTENT, a, m))
                        .product()
                })
                .collect();
            out.extend(
                rows.stored(codes, (self.ndim, &samples), ids)?
                    .into_iter()
                    .map(Source::Stored),
            );
            return Ok(());
        }
        let stored = self.kept.as_ref().map_or(0, Kept::len);
        out.extend(codes.iter().map(|&c| match &self.kept {
            Some(Kept::Columns(stores)) if c < stored => Source::Stored(stores.get(c, ids)),
            _ => self.whole[c - stored].clone(),
        }));
        Ok(())
    }

    /// The dtype member `m` passes through on its way to the array's.
    pub fn cast(&self, m: usize) -> Option<&CoordDType> {
        self.cast.get(m).as_ref()
    }

    /// The bytes the columns hold beside the chunk itself.
    pub fn heap_bytes(&self) -> usize {
        self.place.iter().map(Ints::heap_bytes).sum::<usize>()
            + self.place.capacity() * size_of::<Ints>()
            + self.source.heap_bytes()
            + self.cast.heap_bytes()
            + self.kept.as_ref().map_or(0, Kept::heap_bytes)
            + self.whole.len() * size_of::<Source>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lazy::cases::stored;
    use crate::lazy::source::Identity;

    #[test]
    fn stored_rows_give_back_what_they_hold() {
        let rows: Vec<Stored> = (0..40)
            .map(|i| {
                let mut row = stored(&format!("/data/f{i:02}.h5"));
                row.key = ["", "a"][i % 2].into();
                row.layout = (i % 3 == 0).then(|| Layout {
                    offsets: (0..i as i64 % 4 + 1).collect(),
                    chunk_rows: i as i64,
                });
                row.stat = match i % 4 {
                    0 => None,
                    1 => Some(Stat {
                        mtime_ns: i64::MIN,
                        size: 0,
                    }),
                    _ => Some(Stat {
                        mtime_ns: i as i64,
                        size: 10 * i as u64,
                    }),
                };
                row.on_change = [OnChange::Refuse, OnChange::Reread][i % 2];
                row.plain = (i == 7).then(|| Plain {
                    layout: Layout {
                        offsets: vec![64],
                        chunk_rows: 0,
                    },
                    stat: Stat {
                        mtime_ns: 1,
                        size: 2,
                    },
                    identity: Identity {
                        ino: 3,
                        ctime_ns: 4,
                    },
                });
                row
            })
            .collect();
        let stores = Stores::of(&rows.iter().collect::<Vec<_>>());
        for (r, row) in rows.iter().enumerate() {
            let back = stores.get(r, true);
            let same = (
                &back.path,
                &back.key,
                &back.layout,
                back.stat,
                back.on_change,
            ) == (&row.path, &row.key, &row.layout, row.stat, row.on_change);
            assert!(same && back.plain == row.plain, "row {r}: {back:?}");
        }
        // the bytes held count at least every row's offsets and plain entry
        let layouts = rows.iter().filter_map(|r| r.layout.as_ref());
        let offsets: usize = layouts.map(|l| 8 * l.offsets.len()).sum();
        assert!(stores.heap_bytes() >= offsets + size_of::<(usize, Plain)>());
    }

    #[test]
    fn sources_count_up_where_each_member_reads_the_next() {
        let chunk = |codes: &[i64]| {
            let cast = Coded::of(codes.iter().map(|_| None));
            Chunk::new(
                codes.len(),
                vec![],
                Ints::of(codes),
                cast,
                None,
                Arc::from(vec![]),
            )
        };
        assert!(chunk(&[0, 1, 2]).sources_count_up() && chunk(&[5]).sources_count_up());
        assert!(!chunk(&[0, 0, 1]).sources_count_up());
    }
}
