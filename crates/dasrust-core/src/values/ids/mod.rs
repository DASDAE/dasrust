//! Identity: the JSON text payloads hash as, and the hashes themselves.

pub mod blake;
pub mod json;
pub mod read;

pub use blake::{digest, folded, h, hash_array, hash_scalar, raw_digest};
pub use json::Json;
