//! Where a dataset's bytes lie: its layout and filters as stored, each
//! allocated chunk's address, and the plain layout dascore's
//! `stored_byte_layout` gives, from which rows are read with plain reads.

use hdf5_reader::messages::HdfMessage;
use hdf5_reader::messages::filter_pipeline::FilterDescription;
use hdf5_reader::messages::layout::{ChunkIndexing, DataLayout};
use hdf5_reader::{Dataset, btree_v1, chunk_index, extensible_array, fixed_array};

use super::File;
use super::open::MAX_LAYOUT_CHUNKS;
use super::tree::DsInfo;
use super::values::Elem;
use crate::lazy::source::Layout;

/// A dataset's layout and filters, as its header states them.
#[derive(Clone, Debug)]
pub struct Stored {
    pub layout: DataLayout,
    pub filters: Vec<FilterDescription>,
    /// Its raw data lie in external files.
    pub external: bool,
}

/// The layout a dataset's header states; None where it states none.
pub fn stored(file: &File, address: u64) -> Option<Stored> {
    let header = file.hdf5().ok()?.get_or_parse_header(address).ok()?;
    let (mut layout, mut filters, mut external) = (None, vec![], false);
    for message in &header.messages {
        match message {
            HdfMessage::DataLayout(x) => layout = Some(x.layout.clone()),
            HdfMessage::FilterPipeline(x) => filters = x.filters.clone(),
            HdfMessage::ExternalFiles(_) => external = true,
            _ => {}
        }
    }
    Some(Stored {
        layout: layout?,
        filters,
        external,
    })
}

/// The terms of a chunked layout: where its index lies, the chunk's dims,
/// and how the index is kept.
#[derive(Clone, Copy, Debug)]
pub struct Chunking<'a> {
    pub address: u64,
    pub dims: &'a [u32],
    pub indexing: &'a Option<ChunkIndexing>,
}

impl Stored {
    /// The terms of a chunked layout; None for any other.
    pub fn chunking(&self) -> Option<Chunking<'_>> {
        match &self.layout {
            DataLayout::Chunked {
                address,
                dims,
                chunk_indexing,
                ..
            } => Some(Chunking {
                address: *address,
                dims,
                indexing: chunk_indexing,
            }),
            _ => None,
        }
    }
}

/// One allocated chunk: its offset in the dataset, where it lies and how
/// many bytes it takes there, and the filters it skips.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub offsets: Vec<u64>,
    pub address: u64,
    pub size: u64,
    pub mask: u32,
}

/// Each allocated chunk of a chunked dataset inside its extent, by offset;
/// None where the index cannot be read.
pub fn chunks(file: &File, ds: &Dataset, chunking: Chunking<'_>) -> Option<Vec<Chunk>> {
    let Chunking {
        address,
        dims,
        indexing,
    } = chunking;
    if address == file.undefined() {
        return Some(vec![]);
    }
    let h5 = file.hdf5().ok()?;
    let storage = h5.storage();
    let sb = h5.superblock();
    let (os, ls) = (sb.offset_size, sb.length_size);
    let shape = ds.shape();
    let ndim = shape.len();
    let entries: Vec<chunk_index::ChunkEntry> = match indexing {
        None => {
            let leaves = btree_v1::collect_btree_v1_leaves_storage(
                storage,
                address,
                os,
                ls,
                Some(ndim as u32),
                dims,
                None,
            )
            .ok()?;
            let mut out = Vec::with_capacity(leaves.len());
            for (key, at) in leaves {
                match key {
                    btree_v1::BTreeV1Key::RawData {
                        chunk_size,
                        filter_mask,
                        offsets,
                    } if offsets.len() >= ndim => out.push(chunk_index::ChunkEntry {
                        address: at,
                        size: chunk_size as u64,
                        filter_mask,
                        offsets: offsets[..ndim].to_vec(),
                    }),
                    _ => return None,
                }
            }
            out
        }
        Some(ChunkIndexing::SingleChunk {
            filtered_size,
            filters,
        }) => vec![chunk_index::single_chunk_entry(
            address,
            *filtered_size,
            *filters,
            ndim,
        )],
        Some(ChunkIndexing::BTreeV2) => chunk_index::collect_v2_chunk_entries_storage(
            storage,
            address,
            os,
            ls,
            ndim as u32,
            dims,
            None,
        )
        .ok()?,
        Some(ChunkIndexing::Implicit) => {
            let elem = ds.raw_element_size().ok()?;
            chunk_index::collect_implicit_chunk_entries(
                address,
                shape,
                dims,
                elem,
                None,
                storage.len(),
            )
            .ok()?
        }
        Some(ChunkIndexing::FixedArray { .. }) => {
            fixed_array::collect_fixed_array_chunk_entries_storage(
                storage, address, os, ls, shape, dims, None,
            )
            .ok()?
        }
        Some(ChunkIndexing::ExtensibleArray { .. }) => {
            extensible_array::collect_extensible_array_chunk_entries_storage(
                storage,
                address,
                os,
                ls,
                shape,
                ds.max_dims(),
                dims,
                None,
            )
            .ok()?
        }
    };
    // Unfiltered modern indexes omit stored sizes; the chunk's dimensions
    // and element width give that size without reading its samples.
    let implied_size = dims
        .iter()
        .take(ndim)
        .try_fold(ds.raw_element_size().ok()? as u64, |size, &dim| {
            size.checked_mul(u64::from(dim))
        })?;
    let mut out: Vec<Chunk> = entries
        .into_iter()
        .filter(|e| e.offsets.iter().zip(shape).all(|(o, n)| o < n))
        .map(|e| Chunk {
            offsets: e.offsets,
            address: e.address,
            size: if e.size == 0 { implied_size } else { e.size },
            mask: e.filter_mask,
        })
        .collect();
    out.sort_by(|a, b| a.offsets.cmp(&b.offsets));
    Some(out)
}

/// Where plain reads find a dataset's rows, as `stored_byte_layout` gives
/// it: each chunk's offset along the first axis in row order, or the whole
/// array's when contiguous, and the rows each holds. None unless the
/// dataset holds numbers, unfiltered, wholly written, in at most
/// `MAX_LAYOUT_CHUNKS` chunks of whole rows.
pub fn plain(file: &File, ds: &Dataset, info: &DsInfo) -> Option<Layout> {
    let shape = &info.shape;
    let stored = info.stored.as_ref()?;
    if shape.is_empty() || !matches!(info.elem, Elem::Num(..)) {
        return None;
    }
    if !stored.filters.is_empty() || stored.external {
        return None;
    }
    match &stored.layout {
        DataLayout::Contiguous { address, .. } if *address != file.undefined() => Some(Layout {
            offsets: vec![i64::try_from(*address).ok()?],
            chunk_rows: i64::try_from(shape[0]).ok()?,
        }),
        // chunks; any other layout has no rows plain reads find
        _ => {
            let chunking = stored.chunking()?;
            let chunks = info.chunks.as_ref()?;
            if chunks.len() != shape.len() || chunks[0] == 0 || chunks[1..] != shape[1..] {
                return None;
            }
            let count = shape[0].div_ceil(chunks[0]);
            if count > MAX_LAYOUT_CHUNKS {
                return None;
            }
            let found = info.chunked.index(|| self::chunks(file, ds, chunking))?;
            if found.len() as u64 != count {
                return None;
            }
            Some(Layout {
                offsets: found
                    .iter()
                    .map(|c| i64::try_from(c.address).ok())
                    .collect::<Option<_>>()?,
                chunk_rows: i64::try_from(chunks[0]).ok()?,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocated_layouts_and_chunk_indexes_match_storage() {
        let file = super::super::layout_fixture();
        assert_eq!(file.undefined(), u32::MAX as u64);
        for (name, rows, offsets) in [("contiguous", 4, 1), ("rows", 2, 2)] {
            let obj = file.obj(name).unwrap().unwrap();
            let layout = obj.info().unwrap().layout.as_ref().unwrap();
            assert_eq!(layout.chunk_rows, rows);
            assert_eq!(layout.offsets.len(), offsets);
        }
        let obj = file.obj("rows").unwrap().unwrap();
        let (ds, info) = obj.dataset().unwrap();
        let chunking = info.stored.as_ref().unwrap().chunking().unwrap();
        let found = chunks(&file, ds, chunking).unwrap();
        assert_eq!(
            found
                .iter()
                .map(|c| c.offsets.as_slice())
                .collect::<Vec<_>>(),
            [&[0, 0][..], &[2, 0][..]]
        );
        assert!(found.iter().all(|c| c.size == 20 && c.mask == 0));
        for name in [
            "filtered",
            "partial",
            "cases/scalar",
            "cases/labels",
            "cases/unwritten",
        ] {
            let obj = file.obj(name).unwrap().unwrap();
            assert!(obj.info().unwrap().layout.is_none(), "{name}");
        }
    }

    #[test]
    fn unwritten_storage_still_describes_its_layout() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/data/fuzz/unwritten.h5"
        );
        let file = File::open(std::path::Path::new(path)).unwrap().unwrap();
        let contiguous = file.obj("/contiguous").unwrap().unwrap();
        let stored = contiguous.info().unwrap().stored.as_ref().unwrap();
        assert!(matches!(stored.layout, DataLayout::Contiguous { .. }));
        assert!(stored.chunking().is_none());

        let chunked = file.obj("/chunked").unwrap().unwrap();
        let (ds, info) = chunked.dataset().unwrap();
        let chunking = info.stored.as_ref().unwrap().chunking().unwrap();
        assert_eq!(chunking.dims[..2], [1024, 1024]);
        assert_eq!(chunking.address, file.undefined());
        assert!(chunks(&file, ds, chunking).unwrap().is_empty());
    }

    #[test]
    fn filtered_or_external_storage_has_no_plain_layout() {
        let file = super::super::layout_fixture();
        let obj = file.obj("contiguous").unwrap().unwrap();
        let (ds, info) = obj.dataset().unwrap();
        assert!(plain(&file, ds, info).is_some());

        for (filtered, external) in [(true, false), (false, true), (true, true)] {
            let mut info = info.clone();
            let stored = info.stored.as_mut().unwrap();
            if filtered {
                stored.filters.push(FilterDescription {
                    id: 1,
                    name: None,
                    client_data: vec![6],
                });
            }
            stored.external = external;
            assert!(
                plain(&file, ds, &info).is_none(),
                "filtered={filtered}, external={external}"
            );
        }
    }

    #[test]
    fn malformed_chunk_dimensions_decline_before_layout_arithmetic() {
        let file = super::super::layout_fixture();
        let obj = file.obj("rows").unwrap().unwrap();
        let (ds, info) = obj.dataset().unwrap();
        for dims in [vec![], vec![0, 5], vec![2], vec![2, 5, 1]] {
            let mut info = info.clone();
            info.chunks = Some(dims.clone());
            assert!(plain(&file, ds, &info).is_none(), "{dims:?}");
        }
    }
}
