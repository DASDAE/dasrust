//! What an attr name is to the index: skipped, reserved by a structural
//! column, or an ordinary column named by sanitizing it.

use crate::relation::Kind;

/// Names the index never holds: lineage carried apart, and structure.
pub const SKIPPED: &[&str] = &["history", "segy_text_header", "dims", "coords"];

/// The ids an index row states of its patch, under their names now and the
/// ones they had before.
pub const IDS: &[&str] = &["origin_id", "data_id", "patch_id", "processing_id"];

/// Names a structural index column owns.
pub const RESERVED: &[&str] = &[
    "source_row",
    "patch_row",
    "source_patch_key",
    "source_path",
    "source_format",
    "format_version",
    "mtime_ns",
    "size_bytes",
    "path_attrs",
    "dims",
    "dtype",
    "data_size",
    "attrs_complete",
    "attr_dtypes",
    "attr_defaults",
    "data_offsets",
    "data_chunk_rows",
    "n_dims",
    "shape",
    "sample_count_total",
    "coord_row",
    "def_key",
    "time_min",
    "time_max",
    "time_step",
    "distance_min",
    "distance_max",
    "distance_step",
    "source_version",
    "path",
    "file_format",
    "file_version",
    "current_index",
    "source_index",
    "output_id",
    "patch",
];

/// An attr name's standing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ok,
    Skip,
    Reserved,
}

/// The standing of an attr name.
pub fn status(name: &str) -> Status {
    if SKIPPED.contains(&name) || name.starts_with('_') {
        Status::Skip
    } else if RESERVED.contains(&sanitize(name).as_str()) {
        Status::Reserved
    } else {
        Status::Ok
    }
}

/// An attr name as an index column stem: lowercase `[a-z0-9_]`.
pub fn sanitize(name: &str) -> String {
    let lower = name.to_lowercase();
    let mut out = String::new();
    let mut run = false;
    for c in lower.chars() {
        if c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' {
            out.push(c);
            run = false;
        } else if !run {
            out.push('_');
            run = true;
        }
    }
    let out = out.trim_matches('_').to_string();
    if out.is_empty() || out.starts_with(|c: char| c.is_ascii_digit()) {
        format!("a_{out}")
    } else {
        out
    }
}

/// The `attrs` column an attr of a kind is first given.
pub fn column(name: &str, kind: Kind) -> String {
    format!("{}__{}", sanitize(name), kind.name())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert_eq!(sanitize("Shot Number"), "shot_number");
        assert_eq!(sanitize("9lives"), "a_9lives");
        assert_eq!(sanitize("--"), "a_");
        assert_eq!(status("_x"), Status::Skip);
        assert_eq!(status("history"), Status::Skip);
        assert_eq!(status("Time Min"), Status::Reserved);
        assert_eq!(status("station"), Status::Ok);
        assert_eq!(column("Gain", Kind::Num), "gain__num");
    }
}
