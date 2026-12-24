//! An Arrow IPC stream or file of one column of numbers: its schema, where
//! the values of each record batch lie, and a batch's values, decoded where
//! they are compressed or packed as bits. Everything is read by offset, so a
//! file costs its metadata until its values are asked for.

use std::io::Read;

use arrow_buffer::{Buffer, MutableBuffer};
use arrow_ipc::reader::read_footer_length;
use arrow_ipc::{
    CompressionType, Endianness, Field, Message, Precision, Schema, TimeUnit, Type, root_as_footer,
    root_as_message,
};

use crate::io::bytes;
use crate::io::decline::{Decline, Result, declined, size};
use crate::io::file::File;

/// What an Arrow file starts and ends with.
const MAGIC: &[u8] = b"ARROW1";
/// What each message of a stream starts with.
const MESSAGE: [u8; 4] = [0xff; 4];
/// The largest schema message of a stream that is read; it holds the patch's
/// document.
const MAX_SCHEMA: u64 = 256 << 20;

/// The one column of an Arrow stream or file.
pub struct Column {
    /// numpy's `dtype.str` of its values.
    pub dtype: String,
    batches: Batches,
}

/// Where the messages of the record batches start: those of a stream one
/// after another from here on, those of a file where its footer says.
enum Batches {
    From(u64),
    At(Vec<u64>),
}

/// A record batch's values: how many there are before them and among them,
/// and the bytes of the file that hold them, compressed or not.
pub struct Batch {
    pub first: u64,
    pub count: u64,
    pub at: u64,
    len: u64,
    codec: Option<CompressionType>,
}

/// The column of an Arrow stream or file whose schema has text under `key`,
/// with that text; None for a file that is no Arrow or has no such text.
pub fn column(file: &File, key: &str) -> Result<Option<(Column, String)>> {
    let size = file.stat.size;
    let Ok(head) = bytes::read(file, 0, 8) else {
        return Ok(None);
    };
    if head.starts_with(MAGIC) {
        // the footer's length and the magic again end the file
        let end = size.saturating_sub(10);
        let tail = bytes::read(file, end, 10)?;
        let len = read_footer_length(tail.try_into().expect("ten bytes")).map_err(bad)? as u64;
        let at = end.checked_sub(len);
        let footer = metadata(file, at.ok_or_else(|| bad("a footer cut short"))?, len)?;
        let footer = root_as_footer(&footer).map_err(bad)?;
        let blocks = footer.recordBatches().into_iter().flatten();
        let at = blocks.map(|block| natural(block.offset()));
        let batches = Batches::At(at.collect::<Result<_>>()?);
        return column_of(footer.schema(), key, batches);
    }
    let len = i32::from_le_bytes([head[4], head[5], head[6], head[7]]);
    if head[..4] != MESSAGE || !(1..=MAX_SCHEMA).contains(&u64::try_from(len).unwrap_or(0)) {
        return Ok(None);
    }
    let Some((metadata, end)) = message(file, 0)? else {
        return Ok(None);
    };
    let message = root_as_message(&metadata).map_err(bad)?;
    let (_, end) = body(file, &message, end)?;
    column_of(message.header_as_schema(), key, Batches::From(end))
}

/// What Arrow metadata that is not read is declined with.
fn bad(why: impl std::fmt::Display) -> Decline {
    Decline::new(format!("Arrow metadata that does not read: {why}"))
}

/// A place or size Arrow states, signed there.
fn natural(x: i64) -> Result<u64> {
    u64::try_from(x).map_err(|_| bad("a size below zero"))
}

/// The one column of a schema that has text under `key`, which is `data` and
/// holds no nulls.
fn column_of(
    schema: Option<Schema<'_>>,
    key: &str,
    batches: Batches,
) -> Result<Option<(Column, String)>> {
    let schema = schema.ok_or_else(|| bad("no schema"))?;
    let mut stated = schema.custom_metadata().into_iter().flatten();
    let Some(text) = stated.find(|pair| pair.key() == Some(key)) else {
        return Ok(None);
    };
    let fields = schema.fields().filter(|f| f.len() == 1).map(|f| f.get(0));
    let field = fields.filter(|f| {
        let bare = f.custom_metadata().is_none_or(|m| m.is_empty()) && f.dictionary().is_none();
        f.name() == Some("data") && !f.nullable() && bare
    });
    let Some(field) = field else {
        return declined("an Arrow schema of other than one non-nullable field, data");
    };
    let dtype = dtype_of(&field).filter(|_| schema.endianness() == Endianness::Little);
    let dtype = dtype.ok_or_else(|| Decline::new("an Arrow column of a type no patch has"))?;
    let text = text.value().unwrap_or_default().to_string();
    Ok(Some((Column { dtype, batches }, text)))
}

/// numpy's `dtype.str` of a field's values, None where the format holds none
/// such.
fn dtype_of(field: &Field<'_>) -> Option<String> {
    let unit = |unit| match unit {
        TimeUnit::SECOND => Some("s"),
        TimeUnit::MILLISECOND => Some("ms"),
        TimeUnit::MICROSECOND => Some("us"),
        TimeUnit::NANOSECOND => Some("ns"),
        _ => None,
    };
    Some(match field.type_type() {
        Type::Bool => "|b1".into(),
        Type::Int => {
            let int = field.type_as_int()?;
            let kind = if int.is_signed() { 'i' } else { 'u' };
            match int.bitWidth() {
                8 => format!("|{kind}1"),
                bits @ (16 | 32 | 64) => format!("<{kind}{}", bits / 8),
                _ => return None,
            }
        }
        Type::FloatingPoint => match field.type_as_floating_point()?.precision() {
            Precision::HALF => "<f2".into(),
            Precision::SINGLE => "<f4".into(),
            Precision::DOUBLE => "<f8".into(),
            _ => return None,
        },
        Type::Timestamp => {
            let time = field.type_as_timestamp()?;
            let zoned = time.timezone().is_some_and(|zone| !zone.is_empty());
            format!("<M8[{}]", unit(time.unit()).filter(|_| !zoned)?)
        }
        Type::Duration => format!("<m8[{}]", unit(field.type_as_duration()?.unit())?),
        _ => return None,
    })
}

/// `len` bytes of the file at `at`, aligned as flatbuffers reads them.
fn metadata(file: &File, at: u64, len: u64) -> Result<MutableBuffer> {
    if at.checked_add(len).is_none_or(|end| end > file.stat.size) {
        return declined("an Arrow message cut short");
    }
    let mut out = MutableBuffer::from_len_zeroed(size(len)?);
    bytes::read_into(file, at, &mut out)?;
    Ok(out)
}

/// The metadata of the message at `at` and where it ends, where the
/// message's body starts; None at the end of a stream.
fn message(file: &File, at: u64) -> Result<Option<(MutableBuffer, u64)>> {
    if at == file.stat.size {
        return Ok(None);
    }
    let head = metadata(file, at, 8)?;
    let len = i32::from_le_bytes([head[4], head[5], head[6], head[7]]);
    let len = u64::try_from(len).ok().filter(|_| head[..4] == MESSAGE);
    let len = len.ok_or_else(|| bad("a message of no length"))?;
    if len == 0 {
        return Ok(None);
    }
    Ok(Some((metadata(file, at + 8, len)?, at + 8 + len)))
}

/// Where a message's body starts and ends, inside the file.
fn body(file: &File, message: &Message<'_>, at: u64) -> Result<(u64, u64)> {
    let end = u64::try_from(message.bodyLength()).ok();
    match end.and_then(|len| at.checked_add(len)) {
        Some(end) if end <= file.stat.size => Ok((at, end)),
        _ => declined("an Arrow message cut short"),
    }
}

impl Batch {
    /// How many values there are up to the last of these.
    pub fn end(&self) -> u64 {
        self.first + self.count
    }
}

impl Column {
    /// The bytes that hold `count` values as a batch stores them, `None` for
    /// more than can be counted.
    fn stored(&self, count: u64) -> Option<u64> {
        match self.is_packed() {
            true => Some(count.div_ceil(8)),
            false => count.checked_mul(self.itemsize()),
        }
    }

    /// Whether values are packed as bits, as Arrow stores booleans.
    fn is_packed(&self) -> bool {
        self.dtype == "|b1"
    }

    /// The bytes of a value as numpy holds it, which the first digits after
    /// its kind say.
    fn itemsize(&self) -> u64 {
        u64::from(self.dtype.as_bytes()[2] - b'0')
    }

    /// Each record batch that holds values, `total` of them in all.
    pub fn batches(&self, file: &File, total: u64) -> Result<Vec<Batch>> {
        if self.stored(total).is_none() {
            return declined("a size past the address space");
        }
        let (mut out, mut seen, mut end) = (vec![], 0, None);
        for n in 0.. {
            let at = match &self.batches {
                Batches::From(start) => Some(end.unwrap_or(*start)),
                Batches::At(places) => places.get(n).copied(),
            };
            let found = at.map(|at| self.batch(file, at, seen, total)).transpose()?;
            let Some((batch, next)) = found.flatten() else {
                break;
            };
            end = Some(next);
            seen = batch.end();
            if batch.count > 0 {
                out.push(batch);
            }
        }
        match seen == total {
            true => Ok(out),
            false => declined(format!("{seen} values where the shape holds {total}")),
        }
    }

    /// The record batch whose message is at `at`, after `first` values of the
    /// `total`, and where the message ends; None at the end of a stream.
    fn batch(&self, file: &File, at: u64, first: u64, total: u64) -> Result<Option<(Batch, u64)>> {
        let Some((metadata, end)) = message(file, at)? else {
            return Ok(None);
        };
        let message = root_as_message(&metadata).map_err(bad)?;
        let (start, end) = body(file, &message, end)?;
        let Some(batch) = message.header_as_record_batch() else {
            return declined("an Arrow message that is no record batch");
        };
        let node = batch.nodes().filter(|n| n.len() == 1).map(|n| *n.get(0));
        // the first buffer tells which values are null
        let values = batch.buffers().filter(|b| b.len() == 2).map(|b| *b.get(1));
        let (Some(node), Some(values)) = (node, values) else {
            return declined("a record batch of other than one column");
        };
        if node.null_count() != 0 || node.length() != batch.length() {
            return declined("a column with nulls");
        }
        let (into, mut len) = (natural(values.offset())?, natural(values.length())?);
        let inside = into.checked_add(len).is_some_and(|z| z <= end - start);
        let mut at = start.saturating_add(into);
        let mut codec = batch.compression().map(|c| c.codec());
        let mut held = len;
        let count = natural(node.length())?;
        if count > total - first {
            return declined("more values than the shape holds");
        }
        // a compressed buffer states first how many bytes it decodes to, or -1
        // where it is stored as it is
        if codec.is_some() && inside && count > 0 {
            let stated = bytes::read(file, at, 8)?;
            (at, len) = (at + 8, len.saturating_sub(8));
            match i64::from_le_bytes(stated.try_into().expect("eight bytes")) {
                -1 => (codec, held) = (None, len),
                stated => held = natural(stated)?,
            }
        }
        if !inside || self.stored(count).is_none_or(|n| n > held) {
            return declined("a record batch cut short");
        }
        let batch = Batch {
            first,
            count,
            at,
            len,
            codec,
        };
        Ok(Some((batch, end)))
    }

    /// Whether a batch's values lie in the file as numpy holds them, from
    /// `Batch::at` on.
    pub fn is_plain(&self, batch: &Batch) -> bool {
        batch.codec.is_none() && !self.is_packed()
    }

    /// The values of a batch of a file in memory where they lie there as
    /// this machine holds numbers, else None.
    pub fn viewed(&self, file: &File, batch: &Batch) -> Option<Buffer> {
        let native = self.is_plain(batch) && cfg!(target_endian = "little");
        file.viewed(batch.at, self.stored(batch.count).filter(|_| native)?)
    }

    /// A batch's values as numpy holds them.
    pub fn values(&self, file: &File, batch: &Batch) -> Result<Vec<u8>> {
        let len = self.stored(batch.count).expect("counted by `batches`");
        let raw = |len| bytes::read(file, batch.at, size(len)?);
        let bytes = match batch.codec {
            None => raw(len)?,
            Some(codec) => decompressed(&raw(batch.len)?, codec, len)?,
        };
        Ok(match self.is_packed() {
            true => (0..size(batch.count)?)
                .map(|i| bytes[i / 8] >> (i % 8) & 1)
                .collect(),
            false => bytes,
        })
    }
}

/// The first `len` bytes a compressed frame holds, taken as they are
/// decoded, so that a frame costs what it holds and not what it states.
fn decompressed(frame: &[u8], codec: CompressionType, len: u64) -> Result<Vec<u8>> {
    let bad = |why: String| Decline::new(format!("a compressed record batch: {why}"));
    let mut out = vec![];
    let read = match codec {
        CompressionType::LZ4_FRAME => {
            let frame = lz4_flex::frame::FrameDecoder::new(frame);
            frame.take(len).read_to_end(&mut out)
        }
        CompressionType::ZSTD => {
            let frame = ruzstd::decoding::StreamingDecoder::new(frame);
            let frame = frame.map_err(|why| bad(why.to_string()))?;
            frame.take(len).read_to_end(&mut out)
        }
        other => return Err(bad(format!("compression {other:?}"))),
    };
    match read {
        Ok(read) if read as u64 == len => Ok(out),
        Ok(read) => Err(bad(format!("{read} bytes where {len} are stored"))),
        Err(why) => Err(bad(why.to_string())),
    }
}
