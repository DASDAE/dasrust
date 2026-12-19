//! Why the engine does not read part of a file as dascore's reader does.
//! Declining is a normal answer: the file goes to dascore's reader whole.

/// A decline, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decline(pub String);

impl Decline {
    pub fn new(why: impl Into<String>) -> Decline {
        Decline(why.into())
    }
}

impl From<crate::error::Error> for Decline {
    /// The engine's refusal as its class and its message, filled.
    fn from(error: crate::error::Error) -> Decline {
        Decline(format!("{:?}: {}", error.kind, error.message()))
    }
}

pub type Result<T> = std::result::Result<T, Decline>;

/// A decline, as a result.
pub fn declined<T>(why: impl Into<String>) -> Result<T> {
    Err(Decline::new(why))
}

/// A shape a file states, in memory's sizes; declined where one cannot be.
pub fn sizes(shape: &[u64]) -> Result<Vec<usize>> {
    shape.iter().map(|&n| size(n)).collect()
}

/// The bytes `shape`'s samples of `item` bytes take; declined where they
/// overflow the address space, as a corrupt file's may.
pub fn bytes_of(shape: &[u64], item: usize) -> Result<usize> {
    shape
        .iter()
        .try_fold(item, |n, &k| size(k)?.checked_mul(n).ok_or_else(too_large))
}

/// A size a file states, in memory's; declined where one cannot be.
pub fn size(n: u64) -> Result<usize> {
    usize::try_from(n).map_err(|_| too_large())
}

fn too_large() -> Decline {
    Decline::new("a size past the address space")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_engines_refusal_declines_with_its_message_filled() {
        let error = crate::err!(Coord, "A grid of {} samples in {!r}.", 5usize, "time");
        assert_eq!(
            Decline::from(error).0,
            "Coord: A grid of 5 samples in 'time'."
        );
    }

    #[test]
    fn sizes_past_the_address_space_decline() {
        assert_eq!(bytes_of(&[3, 4], 8), Ok(96));
        assert_eq!(bytes_of(&[], 8), Ok(8));
        assert!(bytes_of(&[u64::MAX, 2], 1).is_err());
        assert!(bytes_of(&[1 << 62], 8).is_err());
        assert_eq!(sizes(&[2, 5]), Ok(vec![2, 5]));
    }
}
