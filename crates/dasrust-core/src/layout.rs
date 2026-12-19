//! Where an array's elements lie in memory: the byte strides of C order,
//! the bytes its elements span, and the layouts ndarray can address. The
//! data model checks them with no kernel built, a memory source's layout
//! and a lazy array's output among them.

/// The byte strides of a C-ordered array of `shape`, where it is
/// `addressable`; None otherwise, a stride past an `isize` included.
pub fn c_layout(shape: &[usize], itemsize: usize) -> Option<Vec<isize>> {
    let mut strides = vec![isize::try_from(itemsize).ok()?; shape.len()];
    for a in (0..shape.len().saturating_sub(1)).rev() {
        let n = isize::try_from(shape[a + 1]).ok()?;
        strides[a] = strides[a + 1].checked_mul(n)?;
    }
    addressable(shape, &strides, itemsize).then_some(strides)
}

/// The byte strides of a C-ordered array of `shape`, which the caller
/// knows is addressable (`c_layout`).
pub fn c_strides(shape: &[usize], itemsize: usize) -> Vec<isize> {
    let mut strides = vec![itemsize as isize; shape.len()];
    for a in (0..shape.len().saturating_sub(1)).rev() {
        strides[a] = strides[a + 1] * shape[a + 1] as isize;
    }
    strides
}

/// The byte range an array's elements span from its first: the lowest
/// start and the highest end; None where it does not fit an `isize`.
pub fn reach(item: usize, shape: &[usize], strides: &[isize]) -> Option<(isize, isize)> {
    if shape.contains(&0) {
        return Some((0, 0));
    }
    let (mut low, mut high) = (0isize, isize::try_from(item).ok()?);
    for (&n, &s) in shape.iter().zip(strides) {
        let span = isize::try_from(n - 1).ok()?.checked_mul(s)?;
        low = low.checked_add(span.min(0))?;
        high = high.checked_add(span.max(0))?;
    }
    Some((low, high))
}

/// Whether ndarray can address an array of this layout, empty or not, as
/// its pointer constructors ask: its non-zero lengths multiply to no more
/// than `isize::MAX` elements, and the bytes moved along every axis,
/// `(len - 1) * |stride|` summed (an empty axis moving none), to no more
/// than `isize::MAX`. A broadcast's zero strides move nothing, so it may
/// have more elements than bytes.
pub fn addressable(shape: &[usize], strides: &[isize], itemsize: usize) -> bool {
    let elements = (shape.iter().filter(|&&n| n > 0))
        .try_fold(1usize, |all, &n| all.checked_mul(n))
        .is_some_and(|all| all <= isize::MAX as usize);
    let moved = (shape.iter().zip(strides))
        .try_fold(0usize, |all, (&n, &s)| {
            all.checked_add(n.saturating_sub(1).checked_mul(s.unsigned_abs())?)
        })
        .is_some_and(|bytes| bytes <= isize::MAX as usize);
    shape.len() == strides.len() && itemsize <= isize::MAX as usize && elements && moved
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_layout_past_what_can_be_addressed_is_refused() {
        let s = isize::MAX - 3;
        assert_eq!(reach(4, &[usize::MAX, usize::MAX], &[s, s]), None);
        assert!(c_layout(&[0, isize::MAX as usize], 1).is_some());
        assert!(c_layout(&[0, isize::MAX as usize, 2], 1).is_none());
    }

    #[test]
    fn an_empty_array_moves_no_further_than_ndarray_can_address() {
        // empty, but moving 3 * (isize::MAX / 2) bytes along its second axis
        assert!(!addressable(&[0, 4], &[1, isize::MAX / 2], 1));
        assert!(addressable(&[0, 3], &[1, isize::MAX / 2], 1));
        // a broadcast of more f64 than bytes can be addressed: no stride
        // moves it, and its count fits
        let many = 1usize << 61;
        assert!(addressable(&[many], &[0], 8));
        assert!(!addressable(&[many, 8], &[0, 0], 8));
    }
}
