//! The native kernel of DASCore's Arrow patch format (`dascore.io.arrow`):
//! one patch in one Arrow IPC stream or file, its values the one column
//! (`ipc`), and everything else a document in the schema's metadata
//! (`document`).

mod document;
mod ipc;
mod json;

use std::sync::{Arc, OnceLock};

use arrow_buffer::Buffer;

use super::Kernel;
use super::found::{Ctx, Found, Named, Patch};
use crate::io::decline::{Decline, Result, declined};
use crate::io::file::File;
use crate::io::plain;
use crate::lazy::source::Layout;
use crate::pool;
use crate::values::{CoordDType, DType};
use document::Document;
use ipc::{Batch, Column};

/// The kernel.
pub struct Dasarrow;
pub const DASARROW: Dasarrow = Dasarrow;

/// What a file holds: its document, its column, and the record batches of the
/// column's values, found when they are first read, as a scan needs none.
pub struct Parsed {
    document: Document,
    column: Column,
    batches: OnceLock<Result<Vec<Batch>>>,
}

impl Parsed {
    /// The patch an Arrow stream or file holds, parsed once while the file is
    /// held; None in a file that is no Arrow or holds none of DASCore's.
    pub fn of(file: &File) -> Result<Arc<Option<Parsed>>> {
        file.parsed(|file| {
            let Some((column, text)) = ipc::column(file, document::KEY)? else {
                return Ok(None);
            };
            Ok(Some(Parsed {
                document: Document::read(&text, &column.dtype)?,
                column,
                batches: OnceLock::new(),
            }))
        })
    }

    /// `str(dtype)` of the data: half floats have a name here, though the
    /// engine computes with none.
    fn dtype(&self) -> String {
        match DType::parse(&self.column.dtype) {
            Some((dtype, big_endian)) => CoordDType { dtype, big_endian }.name(),
            None => "float16".into(),
        }
    }

    fn batches(&self, file: &File) -> Result<&[Batch]> {
        let found = self.batches.get_or_init(|| {
            let mut lengths = self.document.shape.iter();
            let total = lengths.try_fold(1u64, |n, &k| n.checked_mul(k));
            let total = total.ok_or_else(|| Decline::new("a size past the address space"))?;
            self.column.batches(file, total)
        });
        found.as_deref().map_err(Clone::clone)
    }
}

/// Why a file with no patch of the format is declined.
const NONE: &str = "a file with no patch in DASCore's Arrow format";

impl Kernel for Dasarrow {
    fn name(&self) -> &'static str {
        "arrow"
    }

    fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
        &[("DASARROW", "1")]
    }

    fn found(&self, file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
        let parsed = Parsed::of(file)?;
        let Some(parsed) = &*parsed else {
            return declined(NONE);
        };
        let patch = Patch {
            coords: parsed.document.coords(ctx)?,
            dtype: parsed.dtype(),
            attrs: parsed.document.attrs()?,
            source: Named::Key(String::new()),
        };
        Ok(Found {
            patches: vec![patch],
            ..Found::default()
        })
    }

    fn viewed(&self, file: &File, _key: &str) -> Option<Buffer> {
        let parsed = Parsed::of(file).ok()?;
        let parsed = parsed.as_ref().as_ref()?;
        match parsed.batches(file).ok()? {
            [batch] => parsed.column.viewed(file, batch),
            _ => None,
        }
    }

    fn read(
        &self,
        file: &File,
        _key: &str,
        windows: &[(u64, u64)],
        dtype: &CoordDType,
        out: &mut [u8],
    ) -> Result<()> {
        let parsed = Parsed::of(file)?;
        let Some(parsed) = &*parsed else {
            return declined(NONE);
        };
        if dtype.name() != parsed.dtype() {
            return declined("data of another dtype");
        }
        let (shape, item) = (&parsed.document.shape, dtype.dtype.itemsize());
        plain::counts(shape, windows, item, out)?;
        let batches = parsed.batches(file)?;
        if out.is_empty() {
            return Ok(());
        }
        // the batches that hold the window's rows, each decoded once where
        // its values are not in the file as they are
        let row: u64 = shape[1..].iter().product();
        let from = batches.partition_point(|b| b.end() <= windows[0].0 * row);
        let to = batches.partition_point(|b| b.first < windows[0].1 * row);
        let reached = &batches[from..to];
        let column = &parsed.column;
        let decoded = pool::map(reached.len(), |n| match column.is_plain(&reached[n]) {
            true => Ok(vec![]),
            false => column.values(file, &reached[n]),
        });
        let decoded = decoded.into_iter().collect::<Result<Vec<_>>>()?;
        let read_at = |mut out: &mut [u8], mut at: u64| {
            while !out.is_empty() {
                let n = reached.partition_point(|b| b.end() * item as u64 <= at);
                let batch = &reached[n];
                let into = at - batch.first * item as u64;
                let left = batch.count * item as u64 - into;
                let len = out.len().min(usize::try_from(left).unwrap_or(usize::MAX));
                let (part, rest) = out.split_at_mut(len);
                match column.is_plain(batch) {
                    true => file.read_at(part, batch.at + into)?,
                    false => part.copy_from_slice(&decoded[n][into as usize..][..len]),
                }
                (out, at) = (rest, at + len as u64);
            }
            Ok(())
        };
        let layout = Layout {
            offsets: vec![0],
            chunk_rows: i64::MAX,
        };
        plain::by_offsets(read_at, &layout, shape, windows, item, out)
    }
}
