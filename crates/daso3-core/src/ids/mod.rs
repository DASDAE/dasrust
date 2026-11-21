//! Identity: the JSON text payloads hash as, and the hashes themselves.

pub mod blake;
pub mod json;

pub use blake::{digest, h, hash_array, hash_scalar};
pub use json::Json;
