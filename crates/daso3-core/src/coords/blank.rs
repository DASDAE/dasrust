//! Blanks: samples whose labels are unknown, keeping their shape and the
//! first and last label where those were stated.

use crate::values::Num;

#[derive(Clone, Debug)]
pub struct Blank {
    pub shape: Vec<usize>,
    pub start: Option<Num>,
    pub stop: Option<Num>,
}

impl Blank {
    /// A blank; a null start or stop states nothing.
    pub fn new(shape: Vec<usize>, start: Option<Num>, stop: Option<Num>) -> Blank {
        let known = |x: Option<Num>| x.filter(|v| !v.is_null());
        Blank {
            shape,
            start: known(start),
            stop: known(stop),
        }
    }

    /// How many samples the first axis holds; a 0-d blank holds one.
    pub fn len(&self) -> usize {
        self.shape.first().copied().unwrap_or(1)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_0d_blank_holds_one_sample() {
        assert!(!Blank::new(vec![], None, None).is_empty());
        assert!(Blank::new(vec![0, 3], None, None).is_empty());
    }
}
