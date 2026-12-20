//! dascore's identity hashes: `H`, `hash_array` and the scalar token.

use std::collections::HashSet;

use blake2::Blake2bVar;
use blake2::digest::{Update, VariableOutput};

use super::json::Json;
use crate::values::num::Num;

/// The identity scheme version `H` hashes into every id.
const SCHEME: i128 = 1;

/// The BLAKE2b-128 digest of some byte slices.
pub fn raw_digest(parts: &[&[u8]]) -> [u8; 16] {
    let mut hasher = Blake2bVar::new(16).expect("16 is a valid BLAKE2b size");
    for part in parts {
        hasher.update(part);
    }
    let mut buf = [0u8; 16];
    hasher
        .finalize_variable(&mut buf)
        .expect("the buffer is the digest size");
    buf
}

/// The 32 character hex BLAKE2b-128 digest of some byte slices.
pub fn digest(parts: &[&[u8]]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(32);
    for b in raw_digest(parts) {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 15)] as char);
    }
    out
}

/// `H(domain, payload, encoded=True)`.
pub fn h(domain: &str, payload: Json) -> String {
    let doc = Json::List(vec![Json::Int(SCHEME), Json::str(domain), payload]);
    digest(&[doc.compact().as_bytes()])
}

/// `fold_origin_ids`: the distinct origins in the order first met, one
/// kept as it is, several hashed together, none empty.
pub fn folded<'a>(origins: impl Iterator<Item = &'a str>) -> String {
    let mut seen = HashSet::new();
    let distinct: Vec<&str> = origins
        .filter(|o| !o.is_empty() && seen.insert(*o))
        .collect();
    match distinct[..] {
        [] => String::new(),
        [one] => one.to_string(),
        _ => h(
            "origin-fold",
            Json::List(distinct.into_iter().map(Json::str).collect()),
        ),
    }
}

/// `hash_array(a)` for an array whose dtype is described by `descr` (its
/// `dtype.str`, or the JSON list of a record's fields) and whose C-order
/// bytes are `bytes`, in the byte order `descr` states.
pub fn hash_array(descr: Json, shape: &[usize], bytes: &[u8]) -> String {
    let dims = shape.iter().map(|x| Json::Int(*x as i128)).collect();
    let header = Json::List(vec![descr, Json::List(dims)]).spaced();
    let size = (header.len() as u64).to_le_bytes();
    digest(&[&size, header.as_bytes(), bytes])
}

/// `hash_array(np.asarray([x]))`, or None where that array would hold
/// objects (an int past uint64), which `hash_array` refuses.
pub fn hash_scalar(value: Num) -> Option<String> {
    let (descr, bytes) = value.array_bytes()?;
    Some(hash_array(Json::Str(descr), &[1], &bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digest_is_blake2b_128() {
        // hashlib.blake2b(b"", digest_size=16).hexdigest()
        assert_eq!(digest(&[]), "cae66941d9efbd404e4d88758ea67670");
    }

    #[test]
    fn origins_fold_as_they_are_first_met() {
        let fold = |origins: &[&'static str]| folded(origins.iter().copied());
        assert_eq!(fold(&["", ""]), "");
        assert_eq!(fold(&["b", "", "b"]), "b");
        // dascore.utils.identity.fold_origin_ids(["b", "a"])
        let both = "906ae639cf1f52d6dfc425fc80b0185c";
        assert_eq!(fold(&["b", "a", "b", "", "a"]), both);
        assert_ne!(fold(&["a", "b"]), both);
    }

    #[test]
    fn header_uses_default_separators() {
        let a = hash_array(Json::str("<f8"), &[0], &[]);
        let header = r#"["<f8", [0]]"#;
        let b = digest(&[&(header.len() as u64).to_le_bytes(), header.as_bytes()]);
        assert_eq!(a, b);
    }
}
