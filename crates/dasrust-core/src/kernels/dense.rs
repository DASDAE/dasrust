//! A dense array: its bytes in one Arrow buffer, laid out by a shape and
//! byte strides from a first element, as numpy lays out an array.

use arrow_buffer::Buffer;

/// The bytes of an array, the place of its first element in them, and how
/// its elements lie from there. Its layout is private and checked by each
/// constructor, so every element lies inside the buffer: `bytes` and the
/// unsafe readers of `ptr` rely on it. No layout is stated around them:
///
/// ```compile_fail
/// let dense = dasrust_core::kernels::dense::Dense {
///     buffer: arrow_buffer::Buffer::from_vec(vec![0u8]),
///     offset: 0,
///     shape: vec![8],
///     strides: vec![1],
///     itemsize: 1,
/// };
/// ```
#[derive(Clone, Debug)]
pub struct Dense {
    buffer: Buffer,
    /// Bytes from the buffer's start to the first element.
    offset: usize,
    shape: Vec<usize>,
    /// Bytes from one element to the next along each axis.
    strides: Vec<isize>,
    itemsize: usize,
}

impl Dense {
    /// The array of `shape` whose C-ordered elements fill `buffer`.
    pub fn contiguous(buffer: Buffer, shape: Vec<usize>, itemsize: usize) -> Dense {
        let strides = c_layout(&shape, itemsize).expect("an array of addressable size");
        assert_eq!(
            Some(buffer.len()),
            count(&shape).checked_mul(itemsize),
            "a buffer of the array's bytes"
        );
        Dense {
            buffer,
            offset: 0,
            shape,
            strides,
            itemsize,
        }
    }

    /// The array viewing `buffer` from `offset`, refused where an element
    /// would lie outside it, or where ndarray could not address its layout
    /// (`addressable`). An empty array has no element to place, so its
    /// offset is taken as 0: its first element's address is the buffer's,
    /// never a pointer outside it. An axis of length 0 or 1 moves to no
    /// other element, so its stride is taken as 0, whatever it was given
    /// (numpy's are arbitrary there), and no consumer turns it around.
    pub fn viewing(
        buffer: Buffer,
        offset: usize,
        shape: Vec<usize>,
        strides: Vec<isize>,
        itemsize: usize,
    ) -> Option<Dense> {
        if shape.len() != strides.len() || !addressable(&shape, &strides, itemsize) {
            return None;
        }
        let empty = shape.contains(&0);
        let offset = if empty { 0 } else { offset };
        let strides: Vec<isize> = (shape.iter().zip(strides))
            .map(|(&n, s)| if n > 1 { s } else { 0 })
            .collect();
        let (low, high) = reach(itemsize, &shape, &strides)?;
        let inside = empty
            || (isize::try_from(offset).ok())
                .and_then(|at| Some((at.checked_add(low)?, at.checked_add(high)?)))
                .is_some_and(|(first, end)| first >= 0 && end as usize <= buffer.len());
        inside.then_some(Dense {
            buffer,
            offset,
            shape,
            strides,
            itemsize,
        })
    }

    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Bytes from the buffer's start to the first element.
    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Bytes from one element to the next along each axis.
    pub fn strides(&self) -> &[isize] {
        &self.strides
    }

    pub fn itemsize(&self) -> usize {
        self.itemsize
    }

    /// The array with its axes past the first `ndim` dropped; refused
    /// where that shows an element, as dropping an axis of length 0 can,
    /// since an empty array's elements have no place.
    pub fn truncated(self, ndim: usize) -> Option<Dense> {
        let (mut shape, mut strides) = (self.shape, self.strides);
        let (kept, dropped) = shape.split_at(ndim.min(shape.len()));
        if dropped.contains(&0) && !kept.contains(&0) {
            return None;
        }
        shape.truncate(ndim);
        strides.truncate(ndim);
        Dense::viewing(self.buffer, self.offset, shape, strides, self.itemsize)
    }

    /// The buffer, giving the array up.
    pub fn into_buffer(self) -> Buffer {
        self.buffer
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn size(&self) -> usize {
        count(&self.shape)
    }

    /// The first element's address.
    pub fn ptr(&self) -> *const u8 {
        self.buffer.as_ptr().wrapping_add(self.offset)
    }

    /// Whether the elements lie end to end in C order.
    pub fn is_c_contiguous(&self) -> bool {
        self.size() == 0 || contiguous_strides(self.axes().rev(), self.itemsize)
    }

    /// Each axis's length and stride, outermost first.
    fn axes(&self) -> impl DoubleEndedIterator<Item = (usize, isize)> + '_ {
        self.shape.iter().copied().zip(self.strides.iter().copied())
    }

    /// Whether every element has bytes of its own: no axis longer than one
    /// steps by nothing (a broadcast) or overlaps another (a sliding
    /// window), so the array is a permutation of a dense one, maybe cut.
    pub fn is_distinct(&self) -> bool {
        let mut axes: Vec<(usize, usize)> = (self.shape.iter().zip(&self.strides))
            .filter(|(n, _)| **n > 1)
            .map(|(&n, &s)| (n, s.unsigned_abs()))
            .collect();
        axes.sort_by_key(|&(_, s)| s);
        let mut extent = self.itemsize;
        axes.into_iter().all(|(n, s)| {
            let fits = s >= extent;
            extent = s * n;
            fits
        })
    }

    /// Whether the elements lie end to end in Fortran order.
    pub fn is_f_contiguous(&self) -> bool {
        self.size() == 0 || contiguous_strides(self.axes(), self.itemsize)
    }

    /// The bytes of a C-contiguous array, in order; None for any other.
    pub fn bytes(&self) -> Option<&[u8]> {
        // a broadcast's count of bytes may pass a usize; a contiguous
        // array's lie in its buffer
        if !self.is_c_contiguous() {
            return None;
        }
        let len = self.size().checked_mul(self.itemsize)?;
        if len == 0 {
            return Some(&[]);
        }
        // SAFETY: a contiguous array's elements are its `len` bytes from
        // the first, inside the buffer (`viewing`), so the pointer is in it.
        Some(unsafe { std::slice::from_raw_parts(self.ptr(), len) })
    }

    /// The elements of a C-contiguous array of `T`, aligned for it.
    pub fn values<T: arrow_buffer::ArrowNativeType>(&self) -> Option<&[T]> {
        let bytes = self.bytes()?;
        // SAFETY: every bit pattern is a value of a native number type.
        let (head, values, tail) = unsafe { bytes.align_to::<T>() };
        (head.is_empty() && tail.is_empty() && size_of::<T>() == self.itemsize).then_some(values)
    }

    /// The C-contiguous array of these values and shape.
    pub fn from_values<T: arrow_buffer::ArrowNativeType>(
        values: Vec<T>,
        shape: Vec<usize>,
    ) -> Dense {
        Dense::contiguous(Buffer::from_vec(values), shape, size_of::<T>())
    }
}

/// The fewest bytes a buffer asks to be backed by huge pages for.
const HUGE: usize = 1 << 22;

/// Ask that a large buffer's memory be backed by huge pages, as numpy asks
/// for its arrays' (`MADV_HUGEPAGE`), so filling it first faults far less
/// often; the whole pages inside it, where the system allows.
///
/// # Safety
/// The `len` bytes from `ptr` lie in one allocation the caller holds.
pub unsafe fn advise_huge(ptr: *const u8, len: usize) {
    // Miri takes no advice but the plain kinds
    #[cfg(all(target_os = "linux", not(miri)))]
    if len >= HUGE {
        let page = 4096;
        let skip = (page - ptr as usize % page) % page;
        // SAFETY: advice on pages inside the caller's allocation; it changes
        // no byte, and a refusal is only advice not taken.
        unsafe {
            libc::madvise(
                ptr.add(skip) as *mut libc::c_void,
                (len - skip) / page * page,
                libc::MADV_HUGEPAGE,
            )
        };
    }
    #[cfg(not(all(target_os = "linux", not(miri))))]
    let _ = (ptr, len, HUGE);
}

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

/// Whether axes' lengths and strides, innermost first, lay them end to
/// end; axes of length 1 may have any stride, as numpy's flags read them.
fn contiguous_strides(axes: impl Iterator<Item = (usize, isize)>, itemsize: usize) -> bool {
    let mut expected = itemsize as isize;
    for (n, s) in axes {
        if n != 1 && s != expected {
            return false;
        }
        expected *= n as isize;
    }
    true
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

/// The number of elements of an array of `shape`.
fn count(shape: &[usize]) -> usize {
    match shape.contains(&0) {
        true => 0,
        false => shape.iter().product(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguity_follows_numpy() {
        let c = |shape: [usize; 2], strides: [isize; 2]| {
            contiguous_strides(shape.into_iter().zip(strides).rev(), 8)
        };
        assert!(c([2, 3], [24, 8]));
        assert!(!c([2, 3], [8, 16]));
        // a length-1 axis may have any stride
        assert!(c([1, 3], [999, 8]));
    }

    #[test]
    fn a_view_must_lie_inside_its_buffer() {
        let buffer = Buffer::from_vec(vec![0f64; 6]);
        assert!(Dense::viewing(buffer.clone(), 0, vec![2, 3], vec![24, 8], 8).is_some());
        assert!(Dense::viewing(buffer.clone(), 8, vec![2, 3], vec![24, 8], 8).is_none());
        // reversed, from the last element
        assert!(Dense::viewing(buffer, 40, vec![6], vec![-8], 8).is_some());
    }

    #[test]
    fn a_layout_past_what_can_be_addressed_is_refused() {
        let buffer = Buffer::from_vec(vec![0u8; 32]);
        let s = isize::MAX - 3;
        let wide = Dense::viewing(buffer.clone(), 0, vec![usize::MAX; 2], vec![s, s], 4);
        assert!(wide.is_none());
        assert_eq!(reach(4, &[usize::MAX, usize::MAX], &[s, s]), None);
        let broadcast = Dense::viewing(buffer.clone(), 0, vec![usize::MAX], vec![0], 4);
        assert!(broadcast.is_none());
        let big = Dense::viewing(buffer.clone(), 0, vec![1 << 32, 1 << 31], vec![0, 0], 1);
        assert!(big.is_none());
        let empty = Dense::viewing(buffer.clone(), 0, vec![0, usize::MAX], vec![0, 0], 4);
        assert!(empty.is_none());
        assert!(Dense::viewing(buffer, usize::MAX, vec![1], vec![4], 4).is_none());
        assert!(c_layout(&[0, isize::MAX as usize], 1).is_some());
        assert!(c_layout(&[0, isize::MAX as usize, 2], 1).is_none());
    }

    #[test]
    fn an_empty_array_moves_no_further_than_ndarray_can_address() {
        // empty, but moving 3 * (isize::MAX / 2) bytes along its second axis
        let buffer = Buffer::from_vec(vec![0u8]);
        let wide = Dense::viewing(buffer, 0, vec![0, 4], vec![1, isize::MAX / 2], 1);
        assert!(wide.is_none());
        assert!(!addressable(&[0, 4], &[1, isize::MAX / 2], 1));
        assert!(addressable(&[0, 3], &[1, isize::MAX / 2], 1));
        // a broadcast of more f64 than bytes can be addressed: no stride
        // moves it, and its count fits
        let many = 1usize << 61;
        assert!(addressable(&[many], &[0], 8));
        let one = Buffer::from_vec(vec![0f64]);
        let broadcast = Dense::viewing(one, 0, vec![many], vec![0], 8).unwrap();
        assert_eq!(broadcast.size(), many);
        assert!(!addressable(&[many, 8], &[0, 0], 8));
        // its bytes, 2^64 of them, are not laid end to end
        assert!(broadcast.bytes().is_none());
        assert!(broadcast.values::<f64>().is_none());
    }

    #[test]
    fn an_axis_of_one_element_moves_nowhere() {
        let buffer = Buffer::from_vec(vec![7u8, 8, 9]);
        let one = Dense::viewing(buffer.clone(), 0, vec![1], vec![isize::MIN], 1).unwrap();
        assert_eq!(one.strides(), [0]);
        let rows = Dense::viewing(
            buffer,
            2,
            vec![1, 3, 0],
            vec![isize::MIN, -1, isize::MAX],
            1,
        );
        assert_eq!(rows.unwrap().strides(), [0, -1, 0]);
        let view = crate::kernels::lanes::view::<u8>(&one).unwrap();
        assert_eq!(view.iter().copied().collect::<Vec<_>>(), [7]);
    }

    #[test]
    fn an_empty_array_points_into_its_buffer() {
        // an offset that would place the first element at address 0
        let buffer = Buffer::from_vec(vec![0u8]);
        let offset = 0usize.wrapping_sub(buffer.as_ptr() as usize);
        let empty = Dense::viewing(buffer.clone(), offset, vec![0], vec![1], 1).unwrap();
        assert_eq!(empty.ptr(), buffer.as_ptr());
        assert_eq!(empty.bytes(), Some(&[][..]));
        let none = Dense::from_values(Vec::<f64>::new(), vec![0, 3]);
        assert_eq!(none.values::<f64>(), Some(&[][..]));
    }

    #[test]
    fn dropping_an_empty_axis_shows_no_element_outside() {
        let buffer = Buffer::from_vec(vec![0u8; 4]);
        let empty = Dense::viewing(buffer, 0, vec![3, 0], vec![1000, 1], 1).unwrap();
        assert!(empty.truncated(1).is_none());
        let kept = Dense::from_values(vec![0u8; 3], vec![3, 1]);
        assert_eq!(kept.truncated(1).unwrap().shape(), [3]);
    }

    #[test]
    fn values_of_a_contiguous_array() {
        let dense = Dense::from_values(vec![1f32, 2.0, 3.0, 4.0], vec![2, 2]);
        assert_eq!(dense.values::<f32>(), Some(&[1f32, 2.0, 3.0, 4.0][..]));
        assert_eq!(dense.values::<f64>(), None);
        let transposed = Dense::viewing(dense.buffer.clone(), 0, vec![2, 2], vec![4, 8], 4);
        assert_eq!(transposed.unwrap().values::<f32>(), None);
    }
}
