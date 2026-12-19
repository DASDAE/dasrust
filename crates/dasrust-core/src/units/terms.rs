//! pint's `UnitsContainer`: terms in the order they were added, each with
//! a Python exponent, a term dropped when a product or quotient sums its
//! exponent to zero.

use super::num::Num;

/// Keys with exponents, in pint's order.
#[derive(Clone, Debug)]
pub struct Terms<K>(pub Vec<(K, Num)>);

impl<K> Default for Terms<K> {
    fn default() -> Self {
        Terms(vec![])
    }
}

impl<K: Copy + PartialEq> Terms<K> {
    /// One key to the first power.
    pub fn one(key: K) -> Self {
        Terms(vec![(key, Num::Int(1))])
    }

    /// `self * other`: each of other's terms added in its order.
    pub fn mul(&self, other: &Self) -> Option<Self> {
        self.combine(other, Num::add)
    }

    /// `self / other`: each of other's terms taken away in its order.
    pub fn div(&self, other: &Self) -> Option<Self> {
        self.combine(other, Num::sub)
    }

    fn combine(&self, other: &Self, op: fn(Num, Num) -> Option<Num>) -> Option<Self> {
        let mut out = self.clone();
        for &(key, exp) in &other.0 {
            let at = out.0.iter().position(|(k, _)| *k == key);
            let sum = op(at.map_or(Num::Int(0), |i| out.0[i].1), exp)?;
            match (at, sum.is_zero()) {
                (Some(i), true) => {
                    out.0.remove(i);
                }
                (Some(i), false) => out.0[i].1 = sum,
                (None, true) => {}
                (None, false) => out.0.push((key, sum)),
            }
        }
        Some(out)
    }

    /// `self ** exp`: each exponent multiplied in place, none dropped.
    pub fn pow(&self, exp: Num) -> Option<Self> {
        let terms = self.0.iter().map(|&(k, e)| Some((k, e.mul(exp)?)));
        terms.collect::<Option<_>>().map(Terms)
    }

    /// Add to a key's exponent, as a `defaultdict` accumulates: a new key
    /// goes last, and a zero stays.
    pub fn bump(&mut self, key: K, exp: Num) -> Option<()> {
        match self.0.iter_mut().find(|(k, _)| *k == key) {
            Some((_, e)) => *e = e.add(exp)?,
            None => self.0.push((key, Num::Int(0).add(exp)?)),
        }
        Some(())
    }

    /// The same keys in the same order, each exponent of the same type
    /// and value.
    pub fn identical(&self, other: &Self) -> bool {
        self.0.len() == other.0.len()
            && (self.0.iter().zip(&other.0)).all(|((k, e), (x, f))| k == x && e.identical(*f))
    }

    /// Dict equality: the same keys, each with an equal exponent.
    pub fn same(&self, other: &Self) -> bool {
        self.0.len() == other.0.len()
            && self
                .0
                .iter()
                .all(|(k, e)| other.0.iter().any(|(x, f)| x == k && e.same(*f)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Num::{Float, Int};

    #[test]
    fn products_keep_pints_order() {
        let a = Terms(vec![("m", Int(1)), ("s", Int(-1))]);
        let b = Terms(vec![("s", Int(1)), ("Hz", Int(-1))]);
        let text = |t: &Terms<&str>| format!("{:?}", t.0);
        assert_eq!(
            text(&a.mul(&b).unwrap()),
            r#"[("m", Int(1)), ("Hz", Int(-1))]"#
        );
        let gone = a.div(&a).unwrap();
        assert!(gone.0.is_empty());
        let back = gone.mul(&Terms::one("s")).unwrap();
        assert_eq!(text(&back), r#"[("s", Int(1))]"#);
        let root = a.pow(Float(0.5)).unwrap();
        assert!(root.same(&Terms(vec![("s", Float(-0.5)), ("m", Float(0.5))])));
        assert!(Terms(vec![("m", Int(2))]).same(&Terms(vec![("m", Float(2.0))])));
    }
}
