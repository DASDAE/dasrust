//! The native MiniSEED kernel (`dascore.io.mseed`): a file's records, read
//! by EarthScope's port of libmseed, as dascore maps them to
//! `("channel", "time")` patches, each source a row with its identity as
//! text coordinates along channel; and windows of a patch's rows, decoding
//! only the records a window reaches.

mod records;
mod traces;
pub mod write;

use std::collections::HashMap;
use std::sync::Arc;

use super::found::{Ctx, Field, Fields, Found, Make, Named, Patch, Payload};
use super::{Kernel, manager, text_coord};
use crate::coords::Coord;
use crate::coords::build::{self, Step};
use crate::coords::run::Run;
use crate::coords::stored::{self, Ask, Decode};
use crate::io::decline::{Decline, Result, declined};
use crate::io::file::File;
use crate::manager::CoordManager;
use crate::values::{Column, CoordDType, DType, Frac, Num};
use libmseed::Samples;
use records::{Header, Kind, Unrated, joined};
pub use records::{codes, source_id};
use traces::{Group, Segment};

/// A file's segments of records with samples, and the segments' groups,
/// in group order, with the place of each key's group; and whose samples
/// are left out.
struct Parsed {
    segments: Vec<Segment>,
    unrated: Unrated,
    groups: Vec<Group>,
    keyed: HashMap<String, usize>,
}

impl Parsed {
    /// The file's records parsed once while it is held, for its scan and
    /// every read of it.
    fn of(file: &File) -> Result<Arc<Parsed>> {
        file.parsed(|file| {
            let (headers, unrated) = records::scan(file)?;
            Ok(Parsed {
                unrated,
                ..Parsed::from(traces::segments(headers)?)?
            })
        })
    }

    /// What a file of these segments is read as.
    fn from(segments: Vec<Segment>) -> Result<Parsed> {
        let groups = traces::groups(&segments);
        let keys = groups.iter().map(|g| g.key(&segments));
        let keyed: HashMap<_, _> = keys.zip(0..).collect();
        if keyed.len() != groups.len() {
            // dascore keeps the last of those that share one for both
            return declined("groups of one key");
        }
        Ok(Parsed {
            segments,
            unrated: Unrated::new(),
            groups,
            keyed,
        })
    }

    /// The headers standing for a group's rows, in order.
    fn rows(&self, group: &Group) -> Vec<&Header> {
        let segment = |&s: &usize| &self.segments[s].first;
        group.rows.iter().map(segment).collect()
    }

    /// The group's samples per row.
    fn count(&self, group: &Group) -> u64 {
        self.segments[group.rows[0]].count
    }
}

/// `np.result_type` of a group's rows; declined for text with numbers.
fn kind_of(rows: &[&Header]) -> Result<Kind> {
    let mut kinds = rows.iter().map(|h| h.kind);
    let first = kinds
        .next()
        .ok_or_else(|| Decline::new("a group of no rows"))?;
    kinds
        .try_fold(first, Kind::promoted)
        .ok_or_else(|| Decline::new("text with numbers"))
}

/// The patch of a group (`_metadata_from_segments`), with its first
/// channel, which orders the file's patches.
fn patch(
    parsed: &Parsed,
    group: &Group,
    key: String,
    channels: &HashMap<&str, i64>,
    ctx: &mut Ctx<'_>,
) -> Result<(i64, Patch)> {
    let rows = parsed.rows(group);
    let first = rows[0];
    let values: Vec<i64> = rows
        .iter()
        .map(|h| channels[h.source_id.as_str()])
        .collect();
    let ask = Ask {
        snap: ctx.snap.names("channel"),
        decode: Decode::Same,
        stated: None,
        count: None,
        units: None,
        max_shift: ctx.max_shift,
        max_shift_text: ctx.max_shift_text.clone(),
        limit: ctx.limit,
    };
    let channel = stored::stored_coord(&Column::i64s(values.clone()), &ask)
        .ok_or_else(|| Decline::new("a channel not made natively"))?;
    if let Some(kept) = channel.kept {
        ctx.kept.push(("channel".into(), kept));
    }
    let segment = &parsed.segments[group.rows[0]];
    let count = segment.count;
    let step = Step::Frac(group.step);
    let time = build::sampled(Num::ns(first.start_ns, false), step, count as usize, None)?;
    let along = |name, label: fn(&Header) -> String| -> Result<_> {
        let labels: Vec<String> = rows.iter().map(|h| label(h)).collect();
        Ok((name, Some("channel"), text_coord(&labels)?))
    };
    let coords = manager(
        vec![
            ("channel", None, channel.coord),
            ("time", None, time),
            along("source_id", |h| h.source_id.clone())?,
            along("network", |h| h.network.clone())?,
            along("station", |h| h.station.clone())?,
            along("location", |h| h.location.clone())?,
            along("seed_channel", |h| joined(&h.seed_channel))?,
        ],
        &["channel", "time"],
        ctx.limit,
    )?;
    let channel = joined(&first.seed_channel);
    let tag = [&first.network, &first.location, &channel].map(String::as_str);
    let text = |text: String| Some(Field::Text(text));
    let fields = [
        ("data_type", text(String::new())),
        ("tag", text(tag.join("."))),
        ("sample_rate", Some(Field::Float(first.rate))),
        ("sample_type", text(first.kind.code().into())),
        // none where it changes within the recording
        (
            "mseed_encoding",
            segment.encoding.and_then(|e| text(e.to_string())),
        ),
        (
            "mseed_publication_version",
            Some(Field::Int(first.publication.into())),
        ),
        (
            "mseed_record_length",
            Some(Field::Int(segment.length as i128)),
        ),
    ];
    let fields = fields.into_iter().filter_map(|(n, v)| Some((n.into(), v?)));
    let made = Patch {
        coords,
        dtype: kind_of(&rows)?.dtype().into(),
        attrs: Payload {
            class: "PatchAttrs",
            make: Make::Dict,
            fields: Fields(fields.collect()),
            known: false,
        },
        source: Named::Key(key),
    };
    Ok((values[0], made))
}

/// `_metadata_from_summaries`: each group's patch, in order of their first
/// channels. Records at 0 Hz, as a log's, are left out; dascore raises on
/// them.
fn found(file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
    let parsed = Parsed::of(file)?;
    if !parsed.unrated.is_empty() {
        let names: Vec<_> = parsed
            .unrated
            .iter()
            .map(|id| codes(id).join("."))
            .collect();
        let msg = format!(
            "records at 0 Hz, whose samples have no times, are left out: {}",
            names.join(", "),
        );
        ctx.warned.push((msg, None));
    }
    let channels = traces::channels(&parsed.segments);
    let mut patches = vec![];
    for group in &parsed.groups {
        let key = group.key(&parsed.segments);
        patches.push(patch(&parsed, group, key, &channels, ctx)?);
    }
    patches.sort_by_key(|(channel, _)| *channel);
    Ok(Found {
        patches: patches.into_iter().map(|(_, p)| p).collect(),
        ..Found::default()
    })
}

/// Whether a read asks for samples as a kind decodes them, native.
fn asks_for(dtype: &CoordDType, kind: Kind) -> bool {
    match kind {
        Kind::Text => matches!(&dtype.dtype, DType::Opaque(o) if &*o.descr == "|S1"),
        _ => DType::named(kind.dtype()).is_some_and(|d| *dtype == CoordDType::native(d)),
    }
}

/// Samples made bytes, laid into `out` in turn.
fn put<const N: usize>(out: &mut [u8], samples: impl Iterator<Item = [u8; N]>) {
    for (slot, bytes) in out.as_chunks_mut::<N>().0.iter_mut().zip(samples) {
        *slot = bytes;
    }
}

/// Samples `from..to` of a record into `out`, native, as `kind`
/// (`target[:] = data[selection]`, which casts to the group's dtype).
fn place(samples: &Samples, (from, to): (usize, usize), kind: Kind, out: &mut [u8]) -> Result<()> {
    match (samples, kind) {
        (Samples::Int32(v), Kind::Int) => put(out, v[from..to].iter().map(|x| x.to_ne_bytes())),
        (Samples::Float32(v), Kind::Float) => put(out, v[from..to].iter().map(|x| x.to_ne_bytes())),
        (Samples::Float64(v), Kind::Double) => {
            put(out, v[from..to].iter().map(|x| x.to_ne_bytes()));
        }
        (Samples::Int32(v), Kind::Double) => {
            put(out, v[from..to].iter().map(|&x| f64::from(x).to_ne_bytes()));
        }
        (Samples::Float32(v), Kind::Double) => {
            put(out, v[from..to].iter().map(|&x| f64::from(x).to_ne_bytes()));
        }
        (Samples::Text(v), Kind::Text) => out.copy_from_slice(&v[from..to]),
        _ => return declined("samples of another kind than the group's"),
    }
    Ok(())
}

/// `resolve_keyed_source` of the groups by key: the one keyed, or the only
/// one for no key.
fn keyed<'a>(parsed: &'a Parsed, key: &str) -> Result<&'a Group> {
    let at = match key {
        "" if parsed.groups.len() == 1 => Some(0),
        "" => None,
        _ => parsed.keyed.get(key).copied(),
    };
    at.map(|i| &parsed.groups[i])
        .ok_or_else(|| Decline::new("no group of the key"))
}

/// `_read_arrays`: a window of a group's rows, each row's records copied
/// in where the window reaches them.
fn read(
    file: &File,
    key: &str,
    windows: &[(u64, u64)],
    dtype: &CoordDType,
    out: &mut [u8],
) -> Result<()> {
    let parsed = Parsed::of(file)?;
    let group = keyed(&parsed, key)?;
    let kind = kind_of(&parsed.rows(group))?;
    if !asks_for(dtype, kind) {
        return declined("data of another dtype");
    }
    let &[(c0, c1), (t0, t1)] = windows else {
        return declined("windows of another rank");
    };
    if c0 > c1 || c1 > group.rows.len() as u64 || t0 > t1 || t1 > parsed.count(group) {
        return declined("a window past the group");
    }
    let row = (t1 - t0) as usize * kind.size();
    if out.len() != (c1 - c0) as usize * row {
        return declined("a buffer of another size");
    }
    if row == 0 {
        return Ok(());
    }
    let chosen = &group.rows[c0 as usize..c1 as usize];
    for (&s, out) in chosen.iter().zip(out.chunks_exact_mut(row)) {
        let segment = &parsed.segments[s];
        let reached = segment.records.partition_point(|p| p.at + p.count <= t0);
        let pieces = segment.records[reached..].iter();
        for piece in pieces.take_while(|p| p.at < t1) {
            let (from, to) = (t0.max(piece.at), t1.min(piece.at + piece.count));
            let samples = records::samples(file, piece, segment.first.kind)?;
            let size = kind.size();
            let into = &mut out[(from - t0) as usize * size..(to - t0) as usize * size];
            let of = ((from - piece.at) as usize, (to - piece.at) as usize);
            place(&samples, of, kind, into)?;
        }
    }
    Ok(())
}

/// The MiniSEED kernel.
pub struct Mseed;

pub static MSEED: Mseed = Mseed;

impl Kernel for Mseed {
    fn name(&self) -> &'static str {
        "mseed"
    }

    fn stands_for(&self) -> &'static [(&'static str, &'static str)] {
        &[("MSEED", "2"), ("MSEED", "3")]
    }

    fn own_keys(&self) -> bool {
        true
    }

    fn key_of(
        &self,
        version: &str,
        coords: &CoordManager,
        number: &dyn Fn(&str) -> Option<f64>,
    ) -> Option<String> {
        let (Coord::Text(ids), Coord::Numeric(time)) = (
            &coords.entry("source_id")?.coord,
            &coords.entry("time")?.coord,
        ) else {
            return None;
        };
        let [Run::Exact(grid)] = time.runs() else {
            return None;
        };
        let [network, _, location, channel] = records::spelled(&ids.text(0));
        Some(traces::key(
            version,
            [&network, &location, &channel],
            time.min().ok()?.ns_ticks()?,
            number("sample_rate")?,
            grid.count as u64,
            Frac::new(grid.num, grid.den),
        ))
    }

    fn found(&self, file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
        found(file, ctx)
    }

    fn read(
        &self,
        file: &File,
        key: &str,
        windows: &[(u64, u64)],
        dtype: &CoordDType,
        out: &mut [u8],
    ) -> Result<()> {
        read(file, key, windows, dtype, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::values::IntTy;
    use libmseed::{Encoding, FormatVersion, NsTime, PackOptions, Record};

    /// Version 2 Steim-2 records of 512 bytes of `samples`, as one source.
    fn packed(sid: &str, samples: &[i32]) -> Vec<u8> {
        let mut record = Record::new(sid, NsTime::from_nanos(1_700_000_000_000_000_000));
        record.sample_rate = 100.0;
        record.pub_version = 1;
        record.samples = Some(Samples::Int32(samples.to_vec()));
        let options = PackOptions {
            format: Some(FormatVersion::V2),
            record_length: Some(512),
            encoding: Some(Encoding::STEIM2),
            flush: true,
            ..Default::default()
        };
        record.pack(&options).unwrap().concat()
    }

    /// Samples of a walk with jumps, so few fit a record.
    fn walk(seed: i32, count: usize) -> Vec<i32> {
        let mut at = seed;
        (0..count as i32)
            .map(|i| {
                at += (i * 7919 + seed) % 2001 - 1000;
                at
            })
            .collect()
    }

    /// The samples of two sources' rows read through `windows`.
    fn read_ints(file: &File, windows: &[(u64, u64)], out: usize) -> Result<Vec<i32>> {
        let dtype = CoordDType::native(DType::Int(IntTy::I32));
        let mut bytes = vec![0u8; out * 4];
        MSEED.read(file, "", windows, &dtype, &mut bytes)?;
        let words = bytes.as_chunks::<4>().0;
        Ok(words.iter().map(|w| i32::from_ne_bytes(*w)).collect())
    }

    /// A file of two sources' records, one group, each source's records in
    /// turn; with the file, each source's samples.
    fn two_sources(dir: &crate::tempdir::Dir, edit: impl Fn(&mut [u8])) -> (File, [Vec<i32>; 2]) {
        let samples = [walk(3, 1500), walk(11, 1500)];
        let mut raw = packed("FDSN:XX_A_00_H_S_F", &samples[0]);
        edit(&mut raw);
        raw.extend(packed("FDSN:XX_B_00_H_S_F", &samples[1]));
        let path = dir.path().join("two.mseed");
        std::fs::write(&path, raw).unwrap();
        (File::open(&path).unwrap().unwrap(), samples)
    }

    #[test]
    fn windows_past_the_group_decline() {
        let dir = crate::tempdir::Dir::new("mseed-bounds");
        let (file, samples) = two_sources(&dir, |_| ());
        let both = read_ints(&file, &[(0, 2), (0, 1500)], 3000).unwrap();
        assert_eq!(both, samples.concat());
        let cut = read_ints(&file, &[(1, 2), (1499, 1500)], 1).unwrap();
        assert_eq!(cut, [samples[1][1499]]);
        assert!(
            read_ints(&file, &[(0, 2), (700, 700)], 0)
                .unwrap()
                .is_empty()
        );
        let past: [[(u64, u64); 2]; 4] = [
            [(0, 3), (0, 10)],
            [(0, 1), (0, 1501)],
            [(1, 0), (0, 10)],
            [(0, 1), (10, 9)],
        ];
        for windows in past {
            let size: u64 = windows.iter().map(|(a, b)| b.saturating_sub(*a)).product();
            assert!(read_ints(&file, &windows, size as usize).is_err());
        }
        // a buffer, dtype, rank or key other than the group's
        assert!(read_ints(&file, &[(0, 1), (0, 10)], 11).is_err());
        assert!(read_ints(&file, &[(0, 10)], 10).is_err());
        let double = CoordDType::native(DType::Float(crate::values::FloatTy::F64));
        let mut out = vec![0u8; 80];
        assert!(
            MSEED
                .read(&file, "", &[(0, 1), (0, 10)], &double, &mut out)
                .is_err()
        );
        let dtype = CoordDType::native(DType::Int(IntTy::I32));
        let mut out = vec![0u8; 40];
        assert!(
            MSEED
                .read(
                    &file,
                    "v2:XX.00.HSF:0:100:1500",
                    &[(0, 1), (0, 10)],
                    &dtype,
                    &mut out
                )
                .is_err()
        );
    }

    #[test]
    fn windows_decode_only_the_records_they_reach() {
        let dir = crate::tempdir::Dir::new("mseed-skips");
        // source A's second record's first frame made undecodable: its
        // nibbles all "10", its first difference word "00" (dnib 0)
        let broken = |raw: &mut [u8]| {
            raw[512 + 64..512 + 68].copy_from_slice(&[0xAA; 4]);
            raw[512 + 76..512 + 80].fill(0);
        };
        let (file, samples) = two_sources(&dir, broken);
        let (headers, _) = records::scan(&file).unwrap();
        let first = headers[0].count;
        let second = first + headers[1].count;
        assert!(second < 1500);
        let start = read_ints(&file, &[(0, 1), (0, first)], first as usize).unwrap();
        assert_eq!(start, samples[0][..first as usize]);
        let end = read_ints(&file, &[(0, 1), (second, 1500)], (1500 - second) as usize);
        assert_eq!(end.unwrap(), samples[0][second as usize..]);
        let other = read_ints(&file, &[(1, 2), (0, 1500)], 1500).unwrap();
        assert_eq!(other, samples[1]);
        let reached = read_ints(&file, &[(0, 1), (first - 1, first + 1)], 2);
        assert!(reached.is_err());
    }
}
