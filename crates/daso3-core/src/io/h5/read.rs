//! Reads of a dataset's numbers: a window (half-open per axis) into a
//! C-ordered buffer in native byte order. Rows a plain layout locates are
//! read with plain reads; each chunk of a chunked dataset is read with one
//! plain read and its filters (deflate, shuffle, Fletcher-32) undone here;
//! anything else is read whole by the crate.

use hdf5_reader::messages::layout::DataLayout;

use super::layout::{self, Chunk};
use super::open::File;
use super::tree::DsInfo;
use super::values::Elem;
use super::{Decline, Result, bytes_of};
use hdf5_reader::Dataset;

/// The item size and byte order of a dataset this reads.
fn numbers(info: &DsInfo) -> Result<(usize, bool)> {
    match info.elem {
        Elem::Num(num, big) => Ok((num.size(), big)),
        _ => Err(Decline::new("a dataset of a type not read natively")),
    }
}

/// Copy the box `count` at `from` of a C-ordered array of `src_shape` to
/// `to` of a C-ordered array of `dst_shape`, `item` bytes a sample.
#[expect(clippy::too_many_arguments)]
pub fn copy_region(
    src: &[u8],
    src_shape: &[u64],
    from: &[u64],
    dst: &mut [u8],
    dst_shape: &[u64],
    to: &[u64],
    count: &[u64],
    item: usize,
) {
    let n = count.len();
    if count.contains(&0) {
        return;
    }
    let strides = |shape: &[u64]| {
        let mut out = vec![item; n];
        for a in (0..n.saturating_sub(1)).rev() {
            out[a] = out[a + 1] * shape[a + 1] as usize;
        }
        out
    };
    let (ss, ds) = (strides(src_shape), strides(dst_shape));
    let run = if n == 0 {
        item
    } else {
        count[n - 1] as usize * item
    };
    let outer = n.saturating_sub(1);
    let mut index = vec![0u64; outer];
    loop {
        let mut s = if n == 0 {
            0
        } else {
            from[n - 1] as usize * item
        };
        let mut d = if n == 0 { 0 } else { to[n - 1] as usize * item };
        for (a, k) in index.iter().enumerate() {
            s += (from[a] + k) as usize * ss[a];
            d += (to[a] + k) as usize * ds[a];
        }
        dst[d..d + run].copy_from_slice(&src[s..s + run]);
        let mut a = outer;
        loop {
            if a == 0 {
                return;
            }
            a -= 1;
            index[a] += 1;
            if index[a] < count[a] {
                break;
            }
            index[a] = 0;
        }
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

fn read_window(
    file: &File,
    ds: &Dataset,
    info: &DsInfo,
    windows: &[(u64, u64)],
    out: &mut [u8],
    native: bool,
) -> Result<()> {
    let (item, big) = numbers(info)?;
    let shape = &info.shape;
    let inside = windows.len() == shape.len()
        && windows
            .iter()
            .zip(shape)
            .all(|((a, z), n)| a <= z && z <= n);
    if !inside {
        return Err(Decline::new("a window past the stored extent"));
    }
    let count: Vec<u64> = windows.iter().map(|(a, z)| z - a).collect();
    if out.len() != bytes_of(&count, item)? {
        return Err(Decline::new("a buffer of another size"));
    }
    if out.is_empty() {
        return Ok(());
    }
    let read = if info.layout.is_some() {
        plain_rows(file, info, windows, &count, item, out)
    } else {
        match info.stored.as_ref().map(|s| &s.layout) {
            Some(DataLayout::Chunked { .. }) => chunked(file, ds, info, windows, &count, item, out),
            _ => whole(ds, info, windows, &count, item, out),
        }
    };
    read?;
    if big && native {
        swap(out, item);
    }
    Ok(())
}

/// The window's rows at full width by plain reads, then its box of them.
fn plain_rows(
    file: &File,
    info: &DsInfo,
    windows: &[(u64, u64)],
    count: &[u64],
    item: usize,
    out: &mut [u8],
) -> Result<()> {
    let layout = info.layout.as_ref().expect("a plain layout");
    let shape = &info.shape;
    let row = bytes_of(&shape[1..], item)?;
    let (r0, r1) = windows[0];
    let per = layout.chunk_rows as u64;
    let trailing_whole = windows[1..]
        .iter()
        .zip(&shape[1..])
        .all(|((a, z), n)| *a == 0 && z == n);
    let mut scratch = if trailing_whole {
        vec![]
    } else {
        vec![0u8; bytes_of(&[r1 - r0], row)?]
    };
    let rows: &mut [u8] = if trailing_whole { out } else { &mut scratch };
    let (mut done, mut r) = (0usize, r0);
    while r < r1 {
        let chunk = r / per;
        let end = ((chunk + 1) * per).min(r1);
        let base = *usize::try_from(chunk)
            .ok()
            .and_then(|c| layout.offsets.get(c))
            .ok_or_else(|| Decline::new("a row past the layout"))?;
        let len = (end - r) as usize * row;
        let at = base as u64 + (r - chunk * per) * row as u64;
        file.read_at(&mut rows[done..done + len], at)
            .map_err(|e| Decline::new(e.to_string()))?;
        done += len;
        r = end;
    }
    if !trailing_whole {
        let rows = &scratch;
        let mut src_shape = shape.clone();
        src_shape[0] = r1 - r0;
        let mut from: Vec<u64> = windows.iter().map(|w| w.0).collect();
        from[0] = 0;
        let to = vec![0u64; shape.len()];
        copy_region(rows, &src_shape, &from, out, count, &to, count, item);
    }
    Ok(())
}

/// Each chunk the window touches, read and decoded, then its part placed.
fn chunked(
    file: &File,
    ds: &Dataset,
    info: &DsInfo,
    windows: &[(u64, u64)],
    count: &[u64],
    item: usize,
    out: &mut [u8],
) -> Result<()> {
    let stored = info.stored.as_ref().expect("a stored layout");
    let DataLayout::Chunked { dims, .. } = &stored.layout else {
        unreachable!("a chunked layout")
    };
    let rank = info.shape.len();
    let dims: Vec<u64> = dims.iter().take(rank).map(|x| *x as u64).collect();
    let touched = |c: &Chunk| {
        c.offsets
            .iter()
            .zip(&dims)
            .zip(windows)
            .all(|((o, d), (a, z))| *o < *z && o + d > *a)
    };
    let all = layout::chunks(file, ds, stored).ok_or_else(|| Decline::new("a chunk index"))?;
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
        // a chunk's stated size is bounded by the file before it is allocated
        let end = chunk.address.checked_add(chunk.size);
        if end.is_none_or(|end| end > file.stat.size) {
            return Err(Decline::new("a chunk past the end of the file"));
        }
        let mut raw = vec![0u8; bytes_of(&[chunk.size], 1)?];
        file.read_at(&mut raw, chunk.address)
            .map_err(|e| Decline::new(e.to_string()))?;
        // Bounded one past the chunk's size, as the crate bounds its own
        // reads: an unbounded inflate reserves and zeroes a thousand times
        // the stored bytes, and an over-long chunk still fails the check.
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
        copy_region(&decoded, &dims, &from, out, count, &to, &part, item);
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

    #[test]
    fn regions() {
        // a 3x4 array of bytes 0..12; its [1:3, 1:3] box
        let src: Vec<u8> = (0..12).collect();
        let mut dst = vec![0u8; 4];
        copy_region(
            &src,
            &[3, 4],
            &[1, 1],
            &mut dst,
            &[2, 2],
            &[0, 0],
            &[2, 2],
            1,
        );
        assert_eq!(dst, [5, 6, 9, 10]);
        // placed at [1, 0] of a 3x2 output
        let mut dst = vec![0u8; 6];
        copy_region(
            &src,
            &[3, 4],
            &[0, 2],
            &mut dst,
            &[3, 2],
            &[1, 0],
            &[2, 2],
            1,
        );
        assert_eq!(dst, [0, 0, 2, 3, 6, 7]);
        let mut buf = vec![1, 2, 3, 4];
        swap(&mut buf, 2);
        assert_eq!(buf, [2, 1, 4, 3]);
    }
}
