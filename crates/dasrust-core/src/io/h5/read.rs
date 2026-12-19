//! Reads of a dataset's numbers: a window (half-open per axis) into a
//! C-ordered buffer in native byte order. Rows a plain layout locates are
//! read with plain reads; each chunk of a chunked dataset is read with one
//! plain read and its filters (deflate, shuffle, Fletcher-32) undone here;
//! anything else is read whole by the crate.

use super::File;
use super::layout::{self, Chunk, Chunking, Stored};
use super::tree::DsInfo;
use super::values::Elem;
use super::{Decline, Result, bytes_of};
use crate::io::plain::{by_offsets, copy_region, counts};
use hdf5_reader::Dataset;

/// The item size and byte order of a dataset this reads.
fn numbers(info: &DsInfo) -> Result<(usize, bool)> {
    match info.elem {
        Elem::Num(num, big) => Ok((num.size(), big)),
        _ => Err(Decline::new("a dataset of a type not read natively")),
    }
}

/// Swap each sample of `item` bytes in place.
pub fn swap(buf: &mut [u8], item: usize) {
    if item > 1 {
        buf.chunks_exact_mut(item).for_each(<[u8]>::reverse);
    }
}

/// Read a window of a dataset of numbers into `out`, C-ordered and native
/// endian; `out` holds exactly the window.
pub fn window(
    file: &File,
    ds: &Dataset,
    info: &DsInfo,
    windows: &[(u64, u64)],
    out: &mut [u8],
) -> Result<()> {
    read_window(file, ds, info, windows, out, true)
}

/// Read a window of a dataset of numbers into `out` as stored: C-ordered,
/// in the stored byte order.
pub fn stored_window(
    file: &File,
    ds: &Dataset,
    info: &DsInfo,
    windows: &[(u64, u64)],
    out: &mut [u8],
) -> Result<()> {
    read_window(file, ds, info, windows, out, false)
}

/// Whether any requested point of a one-dimensional dataset needs the whole
/// dataset, including fill values for unwritten chunks.
pub fn points_need_whole(
    file: &File,
    ds: &Dataset,
    info: &DsInfo,
    positions: &[usize],
) -> Result<bool> {
    if info.layout.is_some() {
        return Ok(false);
    }
    let Some(chunking) = info.stored.as_ref().and_then(Stored::chunking) else {
        return Ok(true);
    };
    let width = chunking.dims.first().copied().unwrap_or(0) as u64;
    if info.shape.len() != 1 || width == 0 {
        return Err(Decline::new("invalid point-read chunks"));
    }
    let chunks = info
        .chunked
        .index(|| layout::chunks(file, ds, chunking))
        .ok_or_else(|| Decline::new("a chunk index"))?;
    Ok(positions.iter().any(|&at| {
        chunks
            .iter()
            .filter(|c| {
                c.offsets
                    .first()
                    .is_some_and(|&start| start <= at as u64 && at as u64 - start < width)
            })
            .count()
            != 1
    }))
}

fn read_window(
    file: &File,
    ds: &Dataset,
    info: &DsInfo,
    windows: &[(u64, u64)],
    out: &mut [u8],
    native: bool,
) -> Result<()> {
    let (item, big) = numbers(info)?;
    let count = counts(&info.shape, windows, item, out)?;
    if out.is_empty() {
        return Ok(());
    }
    let read = if let Some(layout) = &info.layout {
        let read_at = |buf: &mut [u8], at: u64| file.read_at(buf, at);
        by_offsets(read_at, layout, &info.shape, windows, item, out)
    } else {
        match info.stored.as_ref().and_then(|s| Some((s, s.chunking()?))) {
            Some((stored, chunking)) => {
                chunked(file, ds, info, stored, chunking, windows, &count, item, out)
            }
            None => whole(ds, info, windows, &count, item, out),
        }
    };
    read?;
    if big && native {
        swap(out, item);
    }
    Ok(())
}

/// Each chunk the window touches, read and decoded, then its part placed.
#[expect(clippy::too_many_arguments)]
fn chunked(
    file: &File,
    ds: &Dataset,
    info: &DsInfo,
    stored: &Stored,
    chunking: Chunking<'_>,
    windows: &[(u64, u64)],
    count: &[u64],
    item: usize,
    out: &mut [u8],
) -> Result<()> {
    let rank = info.shape.len();
    let dims: Vec<u64> = chunking.dims.iter().take(rank).map(|x| *x as u64).collect();
    // a chunk of no extent along an axis, or of too few axes, chunks nothing
    if dims.len() != rank || dims.contains(&0) {
        return Err(Decline::new("chunks of no extent"));
    }
    let touched = |c: &Chunk| {
        c.offsets
            .iter()
            .zip(&dims)
            .zip(windows)
            .all(|((o, d), (a, z))| *o < *z && o + d > *a)
    };
    let all = info
        .chunked
        .index(|| layout::chunks(file, ds, chunking))
        .ok_or_else(|| Decline::new("a chunk index"))?;
    let found: Vec<&Chunk> = all.iter().filter(|c| touched(c)).collect();
    let needed: u64 = windows
        .iter()
        .zip(&dims)
        .map(|((a, z), d)| (z - 1) / d - a / d + 1)
        .product();
    if found.len() as u64 != needed {
        // unwritten chunks hold the fill value, which the crate supplies
        return whole(ds, info, windows, count, item, out);
    }
    let chunk_bytes = bytes_of(&dims, item)?;
    for chunk in found {
        let decode = || -> Result<Vec<u8>> {
            // a chunk's stated size is bounded by the file before it is allocated
            let end = chunk.address.checked_add(chunk.size);
            if end.is_none_or(|end| end > file.stat.size) {
                return Err(Decline::new("a chunk past the end of the file"));
            }
            let mut raw = vec![0u8; bytes_of(&[chunk.size], 1)?];
            file.read_at(&mut raw, chunk.address)
                .map_err(|e| Decline::new(e.to_string()))?;
            // Bounded one past the chunk's size, as the crate bounds its own
            // reads: an unbounded inflate reserves and zeroes a thousand
            // times the stored bytes, and an over-long chunk still fails.
            let decoded = if stored.filters.is_empty() {
                raw
            } else {
                hdf5_reader::filters::apply_pipeline_with_limit(
                    &raw,
                    &stored.filters,
                    chunk.mask,
                    item,
                    None,
                    Some(chunk_bytes + 1),
                )?
            };
            if decoded.len() != chunk_bytes {
                return Err(Decline::new("a chunk of another size"));
            }
            Ok(decoded)
        };
        // the samples of the chunk inside the dataset, and those this read takes
        let inside: u64 = chunk
            .offsets
            .iter()
            .zip(&dims)
            .zip(&info.shape)
            .map(|((o, d), n)| (o + d).min(*n) - o)
            .product();
        let taking: u64 = chunk
            .offsets
            .iter()
            .zip(&dims)
            .zip(windows)
            .map(|((o, d), w)| (o + d).min(w.1) - (*o).max(w.0))
            .product();
        // a compressed chunk a read cuts through is kept for the reads that
        // take the rest of it
        let shared = !stored.filters.is_empty() && taking < inside;
        let (kept, own);
        let decoded: &[u8] = if shared {
            kept = info.chunked.cut(&chunk.offsets, chunk_bytes, decode)?;
            info.chunked
                .taken(&chunk.offsets, taking, inside, chunk_bytes);
            &kept
        } else {
            own = decode()?;
            &own
        };
        let lo: Vec<u64> = chunk
            .offsets
            .iter()
            .zip(windows)
            .map(|(o, w)| (*o).max(w.0))
            .collect();
        let hi: Vec<u64> = chunk
            .offsets
            .iter()
            .zip(&dims)
            .zip(windows)
            .map(|((o, d), w)| (o + d).min(w.1))
            .collect();
        let from: Vec<u64> = lo.iter().zip(&chunk.offsets).map(|(l, o)| l - o).collect();
        let to: Vec<u64> = lo.iter().zip(windows).map(|(l, w)| l - w.0).collect();
        let part: Vec<u64> = hi.iter().zip(&lo).map(|(h, l)| h - l).collect();
        copy_region(decoded, &dims, &from, out, count, &to, &part, item);
    }
    Ok(())
}

/// The whole dataset read by the crate (fill values and external data
/// included), then the window's box of it.
fn whole(
    ds: &Dataset,
    info: &DsInfo,
    windows: &[(u64, u64)],
    count: &[u64],
    item: usize,
    out: &mut [u8],
) -> Result<()> {
    let size = bytes_of(&info.shape, item)?;
    let all = ds.read_raw_bytes()?;
    if all.len() != size {
        return Err(Decline::new("a dataset of another size"));
    }
    let from: Vec<u64> = windows.iter().map(|w| w.0).collect();
    let to = vec![0u64; count.len()];
    copy_region(&all, &info.shape, &from, out, count, &to, count, item);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lazy::source::Layout;

    #[test]
    fn unfiltered_chunks_with_implicit_sizes_read_allocated_windows() {
        let file = super::super::layout_fixture();
        let expected: Vec<u8> = [0i16, 1, 2, 5, 6, 7]
            .into_iter()
            .flat_map(i16::to_ne_bytes)
            .collect();
        for name in ["partial", "cases/extensible"] {
            let obj = file.obj(name).unwrap().unwrap();
            let (ds, info) = obj.dataset().unwrap();
            let mut out = [0u8; 12];
            window(&file, ds, info, &[(0, 2), (0, 3)], &mut out).unwrap();
            assert_eq!(out.as_slice(), expected, "{name}");
        }
    }

    #[test]
    fn allocated_sparse_windows_do_not_read_the_whole_dataset() {
        let file = super::super::layout_fixture();
        let obj = file.obj("sparse").unwrap().unwrap();
        let (ds, info) = obj.dataset().unwrap();
        assert!(bytes_of(&info.shape, 2).unwrap() as u64 > file.stat.size * super::super::INFLATE);
        let mut out = [0u8; 12];
        window(&file, ds, info, &[(4, 6), (0, 3)], &mut out).unwrap();
        let expected: Vec<u8> = [20i16, 21, 22, 25, 26, 27]
            .into_iter()
            .flat_map(i16::to_ne_bytes)
            .collect();
        assert_eq!(out.as_slice(), expected);
    }

    #[test]
    fn malformed_chunk_extents_decline_before_indexing() {
        let file = super::super::layout_fixture();
        let obj = file.obj("filtered").unwrap().unwrap();
        let (ds, info) = obj.dataset().unwrap();
        let stored = info.stored.as_ref().unwrap();
        let valid = stored.chunking().unwrap();
        for dims in [&[][..], &[0, 3][..], &[2][..]] {
            let mut out = [0xbb; 2];
            let err = chunked(
                &file,
                ds,
                info,
                stored,
                Chunking { dims, ..valid },
                &[(0, 1), (0, 1)],
                &[1, 1],
                2,
                &mut out,
            )
            .unwrap_err();
            assert_eq!(err.0, "chunks of no extent");
            assert_eq!(out, [0xbb; 2]);
        }
    }

    #[test]
    fn numeric_windows_preserve_values_and_requested_byte_order() {
        let file = super::super::layout_fixture();
        let values = [6i16, 7, 8, 11, 12, 13];
        let native: Vec<u8> = values.into_iter().flat_map(i16::to_ne_bytes).collect();
        for (name, big) in [
            ("/contiguous", true),
            ("/rows", false),
            ("/filtered", false),
        ] {
            let obj = file.obj(name).unwrap().unwrap();
            let (ds, info) = obj.dataset().unwrap();
            let windows = [(1, 3), (1, 4)];
            let mut out = vec![0xbb; native.len()];
            window(&file, ds, info, &windows, &mut out).unwrap();
            assert_eq!(out, native, "{name}");

            out.fill(0xbb);
            stored_window(&file, ds, info, &windows, &mut out).unwrap();
            let stored: Vec<u8> = values
                .into_iter()
                .flat_map(|x| {
                    if big {
                        x.to_be_bytes()
                    } else {
                        x.to_le_bytes()
                    }
                })
                .collect();
            assert_eq!(out, stored, "{name}");
        }
    }

    #[test]
    fn unwritten_datasets_past_the_file_decline() {
        // two 256 MiB datasets in a 2 KB file, neither written: a window of
        // either is declined, not taken from the whole made in memory
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/data/fuzz/unwritten.h5"
        );
        let file = File::open(std::path::Path::new(path)).unwrap().unwrap();
        for name in ["/contiguous", "/chunked"] {
            let obj = file.obj(name).unwrap().unwrap();
            let (ds, info) = obj.dataset().unwrap();
            let mut out = vec![0u8; 8];
            let read = window(&file, ds, info, &[(0, 1), (0, 2)], &mut out);
            assert!(read.is_err(), "{name}");
        }
    }

    #[test]
    fn reads_of_text_or_past_a_failed_stretch_decline() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/data/fuzz/wide_text.h5"
        );
        let file = File::open(std::path::Path::new(path)).unwrap().unwrap();
        let obj = file.obj("/labels").unwrap().unwrap();
        let (ds, info) = obj.dataset().unwrap();
        assert!(window(&file, ds, info, &[(0, 1)], &mut [0u8; 1]).is_err());
        // four rows, ten bytes of each read alone: the second read fails, and
        // no stretch is read after it
        let layout = Layout {
            offsets: vec![0],
            chunk_rows: 4,
        };
        let calls = std::cell::Cell::new(0);
        let read_at = |buf: &mut [u8], _: u64| {
            calls.set(calls.get() + 1);
            buf.fill(1);
            match calls.get() {
                2 => Err(std::io::Error::other("gone")),
                _ => Ok(()),
            }
        };
        let mut out = vec![0u8; 40];
        let windows = [(0, 4), (0, 10)];
        assert!(by_offsets(read_at, &layout, &[4, 8192], &windows, 1, &mut out).is_err());
        assert_eq!(calls.get(), 2);
    }

    #[test]
    fn swaps_reverse_each_sample() {
        let mut buf = vec![1, 2, 3, 4];
        swap(&mut buf, 2);
        assert_eq!(buf, [2, 1, 4, 3]);
    }
}
