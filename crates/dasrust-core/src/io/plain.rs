//! Plain reads: a window of a C-ordered array whose rows a layout locates
//! by byte offsets (`lazy::source::Layout`), read by offset with no parse
//! of the file around it, and the box copies the readers place samples
//! with.

use crate::io::decline::{Decline, Result, bytes_of};
use crate::lazy::jobs::for_rows;
use crate::lazy::source::Layout;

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
    let strides = |shape: &[u64]| {
        let mut out = vec![item; n];
        for a in (0..n.saturating_sub(1)).rev() {
            out[a] = out[a + 1] * shape[a + 1] as usize;
        }
        out
    };
    let (ss, ds) = (strides(src_shape), strides(dst_shape));
    let run = count.last().map_or(1, |&c| c as usize) * item;
    // each row of the box, the last axis's samples one run of bytes
    let lengths: Vec<i64> = count.iter().map(|&c| c as i64).collect();
    for_rows(&vec![0; n], &lengths, |index| {
        let (mut s, mut d) = (0, 0);
        for (a, &k) in index.iter().enumerate() {
            s += (from[a] + k as u64) as usize * ss[a];
            d += (to[a] + k as u64) as usize * ds[a];
        }
        dst[d..d + run].copy_from_slice(&src[s..s + run]);
    });
}

/// The lengths of a window inside an array of `shape`, of which `out` holds
/// exactly the window.
pub fn counts(shape: &[u64], windows: &[(u64, u64)], item: usize, out: &[u8]) -> Result<Vec<u64>> {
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
    Ok(count)
}

/// A stretch of a row is read alone where reading it with its whole rows
/// would read at least this many bytes more for it.
const SKIP_BYTES: u64 = 4096;

/// Read a window of a C-ordered array of `shape` whose rows a layout
/// locates, as stored, by plain reads through `read_at`: runs of its rows,
/// or, where it takes part of each row and the rest is worth skipping,
/// each stretch of a row straight into `out`; else its rows at full width,
/// then its box of them. `out` holds exactly the window.
pub fn by_offsets(
    read_at: impl Fn(&mut [u8], u64) -> std::io::Result<()>,
    layout: &Layout,
    shape: &[u64],
    windows: &[(u64, u64)],
    item: usize,
    out: &mut [u8],
) -> Result<()> {
    let count = counts(shape, windows, item, out)?;
    let per = u64::try_from(layout.chunk_rows).unwrap_or(0);
    if out.is_empty() {
        return Ok(());
    }
    if shape.is_empty() || per == 0 {
        return Err(Decline::new("a layout of no rows"));
    }
    let mut strides = vec![item as u64; shape.len()];
    for a in (0..shape.len() - 1).rev() {
        strides[a] = strides[a + 1]
            .checked_mul(shape[a + 1])
            .ok_or_else(|| Decline::new("a size past the address space"))?;
    }
    // where row r starts, and `inner` bytes into it
    let row_at = |r: u64, inner: u64| -> Result<u64> {
        let chunk = r / per;
        let into = (r - chunk * per).checked_mul(strides[0]);
        usize::try_from(chunk)
            .ok()
            .and_then(|c| layout.offsets.get(c))
            .and_then(|&base| u64::try_from(base).ok())
            .and_then(|base| base.checked_add(into?)?.checked_add(inner))
            .ok_or_else(|| Decline::new("a row past the layout"))
    };
    let read = |buf: &mut [u8], at: u64| read_at(buf, at).map_err(|e| Decline::new(e.to_string()));
    // the last axis the window takes part of: a stretch spans its part
    let last = (1..shape.len())
        .rev()
        .find(|&a| windows[a] != (0, shape[a]))
        .unwrap_or(0);
    if last > 0 && (shape[last] - count[last]) * strides[last] >= SKIP_BYTES {
        let stretch = (count[last] * strides[last]) as usize;
        let starts: Vec<i64> = windows[..=last].iter().map(|w| w.0 as i64).collect();
        let stops: Vec<i64> = windows[..=last].iter().map(|w| w.1 as i64).collect();
        let (mut done, mut found) = (0, Ok(()));
        for_rows(&starts, &stops, |index| {
            let inner: u64 = index[1..]
                .iter()
                .zip(&strides[1..])
                .map(|(&i, s)| i as u64 * s)
                .sum();
            if found.is_ok() {
                found = row_at(index[0] as u64, inner)
                    .and_then(|at| read(&mut out[done..done + stretch], at));
                done += stretch;
            }
        });
        return found;
    }
    let row =
        usize::try_from(strides[0]).map_err(|_| Decline::new("a row past the address space"))?;
    let (r0, r1) = windows[0];
    let mut scratch = match last {
        0 => vec![],
        _ => vec![0u8; bytes_of(&[r1 - r0], row)?],
    };
    let rows: &mut [u8] = if last == 0 { out } else { &mut scratch };
    let (mut done, mut r) = (0usize, r0);
    while r < r1 {
        let end = ((r / per + 1) * per).min(r1);
        let len = (end - r) as usize * row;
        read(&mut rows[done..done + len], row_at(r, 0)?)?;
        done += len;
        r = end;
    }
    if last > 0 {
        let mut src_shape = shape.to_vec();
        src_shape[0] = r1 - r0;
        let mut from: Vec<u64> = windows.iter().map(|w| w.0).collect();
        from[0] = 0;
        let to = vec![0u64; shape.len()];
        copy_region(&scratch, &src_shape, &from, out, &count, &to, &count, item);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_extents_are_rejected_before_io() {
        let layout = Layout {
            offsets: vec![0],
            chunk_rows: 4,
        };
        for (windows, size) in [(vec![(0, 3)], 12), (vec![(0, 2), (0, 1)], 8)] {
            let mut out = vec![0xbb; size];
            let read_at = |_: &mut [u8], _: u64| panic!("invalid window reached IO");
            assert!(by_offsets(read_at, &layout, &[2], &windows, 4, &mut out).is_err());
            assert_eq!(out, vec![0xbb; size]);
        }
    }

    #[test]
    fn narrow_multibyte_windows_keep_reads_bounded() {
        let layout = Layout {
            offsets: vec![0],
            chunk_rows: 4,
        };
        let read_at = |buf: &mut [u8], _: u64| {
            if buf.len() > 4096 {
                return Err(std::io::Error::other("read past the window's byte budget"));
            }
            buf.fill(0x3c);
            Ok(())
        };
        let mut out = [0u8; 160];
        by_offsets(
            read_at,
            &layout,
            &[4, 2048],
            &[(0, 4), (0, 10)],
            4,
            &mut out,
        )
        .unwrap();
        assert_eq!(out, [0x3c; 160]);
    }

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
    }

    #[test]
    fn plain_reads_give_every_window() {
        // Arrays of u32 samples numbering their place, stored in chunks of
        // rows laid out in reverse with a gap before each, read through
        // windows of whole rows, short and long stretches of rows, and none.
        let mut seed = 7u64;
        let mut below = |n: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) % n
        };
        for case in 0..400 {
            let shape: Vec<u64> = match case % 3 {
                0 => vec![1 + below(9), 1 + below(3000)],
                1 => vec![1 + below(6), 1 + below(5), 1 + below(700)],
                _ => vec![1 + below(40)],
            };
            let size: u64 = shape.iter().product();
            let row = size / shape[0] * 4;
            let per = 1 + below(shape[0]);
            let chunks = shape[0].div_ceil(per);
            let mut file = vec![0xeeu8; 16];
            let mut offsets = vec![0i64; chunks as usize];
            for c in (0..chunks).rev() {
                file.extend([0xee; 5]);
                offsets[c as usize] = file.len() as i64;
                let rows = c * per..((c + 1) * per).min(shape[0]);
                for k in rows.start * row / 4..rows.end * row / 4 {
                    file.extend((k as u32).to_le_bytes());
                }
            }
            let layout = Layout {
                offsets,
                chunk_rows: per as i64,
            };
            let windows: Vec<(u64, u64)> = shape
                .iter()
                .map(|&n| match below(3) {
                    0 => (0, n),
                    _ => {
                        let a = below(n + 1);
                        (a, a + below(n - a + 1))
                    }
                })
                .collect();
            let count: Vec<u64> = windows.iter().map(|(a, z)| z - a).collect();
            let mut want = vec![];
            let starts: Vec<i64> = windows.iter().map(|w| w.0 as i64).collect();
            let stops: Vec<i64> = windows.iter().map(|w| w.1 as i64).collect();
            for_rows(&starts, &stops, |index| {
                let mut at = 0;
                for (i, n) in index.iter().zip(&shape) {
                    at = at * n + *i as u64;
                }
                for k in 0..*count.last().unwrap() {
                    want.extend(((at + k) as u32).to_le_bytes());
                }
            });
            let mut out = vec![0u8; want.len()];
            let read_at = |buf: &mut [u8], at: u64| {
                assert!(!buf.is_empty(), "each read must advance the output");
                let at = at as usize;
                buf.copy_from_slice(&file[at..at + buf.len()]);
                Ok(())
            };
            by_offsets(read_at, &layout, &shape, &windows, 4, &mut out).unwrap();
            assert_eq!(out, want, "{shape:?} {windows:?} by {per}");
        }
        // a window or buffer that does not fit, and a layout of no rows
        let layout = Layout {
            offsets: vec![0],
            chunk_rows: 2,
        };
        let read_at = |_: &mut [u8], _: u64| Ok(());
        let mut out = vec![0u8; 8];
        assert!(by_offsets(read_at, &layout, &[2], &[(0, 3)], 4, &mut out).is_err());
        assert!(by_offsets(read_at, &layout, &[3], &[(0, 3)], 4, &mut out).is_err());
        let none = Layout {
            offsets: vec![0],
            chunk_rows: 0,
        };
        assert!(by_offsets(read_at, &none, &[2], &[(0, 2)], 4, &mut out).is_err());
        let past = Layout {
            offsets: vec![0],
            chunk_rows: 1,
        };
        assert!(by_offsets(read_at, &past, &[2], &[(0, 2)], 4, &mut out).is_err());
    }
}
