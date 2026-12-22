//! A directory's index for the Rust API: the index dasrust's Python keeps,
//! in the same file and places, read as it stands, and built or brought up
//! to date by the core's update with a Rust host. That host reads with the
//! native kernels alone, so the
//! sources whose attrs it leaves raw, or that it reads no patch of, wait
//! provisional for dasrust's Python to read again, which sees them as not
//! yet indexed. Rows are read back as patches by reading their files again,
//! so their attrs and coordinates are a read's; the rows of formats no
//! native kernel reads, and those dascore's reader made, are not shown, and
//! are listed as skipped.

mod host;
mod key;
mod made;
mod records;

use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, OnceLock};

use dasrust_core::catalog::made::Row;
use dasrust_core::catalog::view::Memory;
use dasrust_core::error::{Error as CoreError, Kind};
use dasrust_core::index::base::{Directory, Shown};
use dasrust_core::index::conn::{Fresh, Metadata, outdated};
use dasrust_core::index::map;
use dasrust_core::index::schema::INDEX_NAME;
use dasrust_core::index::sync;
use dasrust_core::index::update::{self, Update, update};
use dasrust_core::pool::locked;
use dasrust_core::relation::{Relation, text_at};

use crate::error::{Error, Result};
use crate::patch::Patch;
use crate::read::{self, Read, Shift};
use dasrust_core::values::tolerance::MAX_SHIFT;
use host::Native;

/// How a directory spool opens its directory's index (`Spool::open_with`):
/// the decode its files are read under, and where the index is kept.
/// With the `index` feature, as are `Decode` and `Skipped`.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Open {
    /// The decode its files are read under: None to read them under the
    /// one the index records, or dascore's defaults where none does. One
    /// given that the index does not record is refused (`Error::Decode`).
    pub decode: Option<Decode>,
    /// dascore's `directory_index_map_dir`, which maps a directory to an
    /// index kept elsewhere and holds the index of one that cannot be
    /// written: None for dascore's default (`default_map_dir`).
    pub map_dir: Option<PathBuf>,
    /// The index's own file, made where there is none: None for the one in
    /// the directory, or else the map's. One given is noted in the map, as
    /// dasrust's Python notes it, so a later open of a directory that holds
    /// no index of its own finds it there.
    pub index_path: Option<PathBuf>,
}

impl Open {
    /// Read the files under `decode`.
    pub fn decode(mut self, decode: Decode) -> Open {
        self.decode = Some(decode);
        self
    }

    /// Take dascore's index map from `dir`.
    pub fn map_dir(mut self, dir: impl Into<PathBuf>) -> Open {
        self.map_dir = Some(dir.into());
        self
    }

    /// Keep the index at `path`, as for a directory that cannot be written.
    pub fn index_path(mut self, path: impl Into<PathBuf>) -> Open {
        self.index_path = Some(path.into());
        self
    }
}

/// What a directory's files are read under, as dascore's
/// `spool(directory)` reads them: each format's default snap, the only one
/// the native kernels read under, and the `max_shift` labels snap within.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Decode {
    /// dascore's `max_shift` setting.
    pub max_shift: f64,
}

impl Default for Decode {
    fn default() -> Decode {
        Decode {
            max_shift: MAX_SHIFT.0,
        }
    }
}

impl Decode {
    /// Snap labels within `max_shift`.
    pub fn max_shift(mut self, max_shift: f64) -> Decode {
        self.max_shift = max_shift;
        self
    }
}

/// A file a directory's index holds no patch of, and why: the error a read
/// of it gives, what kept the walk from reading it, the format dasrust's
/// Python indexed it as, which no native kernel reads, or that dascore's
/// reader read it; or a file it holds the patches of, and what of the file is
/// in none.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Skipped {
    pub path: PathBuf,
    pub why: String,
    /// Whether the file gave patches all the same, `why` saying what was
    /// left out of it.
    pub partly: bool,
}

/// How often an open builds an index that others start again meanwhile.
const REBUILDS: usize = 5;

/// A directory's index, as it stood when opened or updated.
pub(crate) struct Indexed {
    pub dir: Arc<Directory>,
    /// The host of the update that built or updated it, if one ran, with
    /// what it scanned and skipped.
    host: Native,
    /// How it was opened, which an update opens again, under the decode
    /// adopted then (`dir.decode`): the directory and the paths made
    /// absolute, so a change of the working directory since moves none.
    opened: (PathBuf, Open),
    /// The `max_shift` its files are read under; None where the index
    /// records a snap other than the formats' defaults, which no kernel
    /// reads under.
    shift: Option<Shift>,
    /// What its rows' patches are made with, where no file is opened.
    rows: made::Rows,
    /// The place of the row last asked for, where the next is looked for.
    pub last: AtomicUsize,
    /// What `skipped` found, once asked.
    skipped: OnceLock<Vec<Skipped>>,
}

impl Indexed {
    /// The index of `root` as it stands, as dascore's `spool(root)` reads
    /// it: no file is read, nor the directory walked. Where no update has
    /// finished building it, as for an index not yet made, it is built
    /// first, as dasrust's Python builds it when a spool's rows are first
    /// read. Its file is dasrust's Python's: the one `how` names, else in
    /// `root`, else where the map of `how` (dascore's
    /// `directory_index_map_dir`) has it, else, for a directory that cannot
    /// be written, its fallback there. Its files are read under the decode
    /// of `how`, else the one the index records, so a decode dasrust's
    /// Python gave is kept, not rescanned; one the index does not record is
    /// refused.
    pub fn open(root: &Path, how: &Open) -> Result<Indexed> {
        // a spool of no snap given, as dasrust's Python opens one
        let decode = (how.decode.as_ref()).map(|d| ("null".to_string(), d.max_shift));
        let mut indexed = Indexed::unread(root, how, decode)?;
        indexed.note()?;
        // one that exists is read as it stands, nothing written to it
        if !indexed.dir.standing().exists() {
            indexed.update_in_place()?;
        }
        Ok(indexed)
    }

    /// The index opened again and brought up to date, as dascore's
    /// `spool(root).update()` brings it: files new or changed since it was
    /// last updated are scanned, and those gone are dropped; files
    /// unchanged are not read. They are read under the decode adopted when
    /// this one was opened: an index that records another since, as another
    /// update scanned it again, is refused (`Error::Decode`).
    pub fn update(&self) -> Result<Indexed> {
        let (root, how) = &self.opened;
        let decode = Some(self.dir.decode.clone());
        let mut indexed = Indexed::unread(root, how, decode)?;
        indexed.update_in_place()?;
        Ok(indexed)
    }

    /// Its rows as they stand now, held in memory: the spool made of them
    /// gives the same patches whatever an update by another spool or
    /// process writes to the index later. One whose first update has not
    /// finished, as where another process builds it again since it was
    /// opened, is as none and brought up to date first; one scanned again
    /// under another decode since is refused, as an update refuses it.
    pub fn rows(&mut self) -> Result<Memory> {
        self.rows_within(REBUILDS)
    }

    /// `rows`, bringing the index up to date `updates` times at most.
    fn rows_within(&mut self, updates: usize) -> Result<Memory> {
        let of =
            |meta: &Metadata, dir: &Directory| update::standing_of(meta, &dir.decode, (true, true));
        for left in (0..=updates).rev() {
            let dir = &self.dir;
            let whole = |meta: &Metadata| matches!(of(meta, dir), (at, true) if at.exists());
            if let Some(rows) = dir.held(whole)? {
                return Ok(rows);
            }
            if left == 0 {
                break;
            }
            dir.set_standing(of(&dir.metadata()?, dir).0);
            let updated = self.update_in_place();
            // (an update that reads no new file leaves such an index as it is)
            if !matches!(updated, Err(Error::Decode { .. })) && !self.dir.writable()? {
                let msg = format!(
                    "The first update of the index {} never finished, and it cannot be \
                     written: finish it where it can be, or keep an index elsewhere.",
                    self.dir.path().display(),
                );
                return Err(CoreError::text(Kind::InvalidIndex, msg).into());
            }
            updated?;
        }
        let msg = format!(
            "The index {} was started again by another process each time it was built.",
            self.dir.path().display(),
        );
        Err(CoreError::text(Kind::InvalidIndex, msg).into())
    }

    /// Note in the map where the index given is kept, as dasrust's Python
    /// does once it has opened one.
    fn note(&self) -> Result<()> {
        let (root, how) = &self.opened;
        if let (Some(map_dir), Some(path)) = (&how.map_dir, &how.index_path) {
            let [root, path] = [root, path].map(|p| p.as_os_str().as_encoded_bytes());
            map::location(&map_dir.join(MAPS), root, Some(path))?;
        }
        Ok(())
    }

    /// An update of the index as it was opened, refused (`Error::Decode`)
    /// where another scans it again under another decode meanwhile.
    fn update_in_place(&mut self) -> Result<()> {
        let _syncing = locked(&self.dir.syncing);
        self.host.units = units(&self.dir)?;
        let updated = update(&self.dir, &Update::default(), &mut self.host);
        match updated {
            Err(e) if e.kind == Kind::InvalidIndex && self.decode_moved()? => Err(Error::Decode {
                index: self.dir.path(),
                why: e.message(),
            }),
            other => Ok(other?),
        }
    }

    /// Whether the index records a decode other than the one it was opened
    /// under.
    fn decode_moved(&self) -> Result<bool> {
        let meta = self.dir.metadata()?;
        let (snap, shift) = &self.dir.decode;
        Ok(meta.snap.as_deref() != Some(snap.as_str()) || meta.max_shift != Some(*shift))
    }

    /// The index of `root` opened, its decode (snap as JSON, max_shift)
    /// adopted and where it stands noted from one read of its metadata, no
    /// update run and nothing written but the schema of a file that holds
    /// none.
    fn unread(root: &Path, how: &Open, decode: Option<(String, f64)>) -> Result<Indexed> {
        let root = absolute(root)?;
        let mut how = how.clone();
        how.map_dir = how.map_dir.as_deref().map(absolute).transpose()?;
        // as Python's `Path.absolute` makes it
        how.index_path = how.index_path.map(std::path::absolute).transpose()?;
        if !root.is_dir() {
            let (kind, why) = match root.exists() {
                true => (std::io::ErrorKind::NotADirectory, "is not a directory"),
                false => (std::io::ErrorKind::NotFound, "does not exist"),
            };
            let why = format!("{} {why}", root.display());
            return Err(Error::Io(std::io::Error::new(kind, why)));
        }
        let (snap, max_shift) = decode.clone().unwrap_or_else(defaults);
        let fresh = Fresh {
            snap: &snap,
            max_shift,
        };
        let path = match &how.index_path {
            Some(given) => given.clone(),
            None => index_path(&root, how.map_dir.as_deref())?,
        };
        let mut dir = Directory::open(&root, &path, false, &fresh)?;
        let meta = dir.metadata()?;
        dir.decode = adopted(&dir, &meta, decode)?;
        dir.set_standing(update::standing_of(&meta, &dir.decode, (true, true)).0);
        dir.shown = Shown::Formats(read::readable());
        let host = Native::new(how.map_dir.clone(), &dir.decode);
        let shift = host.shift.clone();
        Ok(Indexed {
            dir: Arc::new(dir),
            host,
            opened: (root, how),
            shift,
            rows: made::Rows::default(),
            last: AtomicUsize::default(),
            skipped: OnceLock::new(),
        })
    }

    /// How many files the update that built or updated it scanned.
    pub fn scanned(&self) -> usize {
        self.host.scanned
    }

    /// The files the index holds no patch of, by path, and why: those the
    /// walk of the update that built or updated it, if one ran, could not
    /// read, then, in path order, those no native kernel
    /// read, and those dasrust's Python read with dascore's reader or as a
    /// format none reads. A file the update did not scan is asked again why
    /// it gave no patch, once: a spool's answer is the one it first gave. Of
    /// those the update did scan, also each that gave patches, with what they
    /// do not hold (`partly`).
    pub fn skipped(&self) -> Result<Vec<Skipped>> {
        if let Some(found) = self.skipped.get() {
            return Ok(found.clone());
        }
        let found = self.find_skipped()?;
        Ok(self.skipped.get_or_init(|| found).clone())
    }

    fn find_skipped(&self) -> Result<Vec<Skipped>> {
        let (partly, unread): (Vec<_>, Vec<_>) = self.host.unread.iter().partition(|s| s.partly);
        let mut found: Vec<Skipped> = partly.into_iter().cloned().collect();
        let known: HashMap<&Path, &str> = (unread.iter())
            .map(|s| (s.path.as_path(), s.why.as_str()))
            .collect();
        let shift = self.shift.clone().unwrap_or_default();
        for stored in self.dir.unread_sources()? {
            let path = self.dir.file_path(&stored);
            let why = match known.get(path.as_path()) {
                Some(why) => why.to_string(),
                None if path.is_dir() => "dascore's reader read it as one source, which held no \
                                          patch"
                    .into(),
                None => match read::file(&path, false, &shift) {
                    Ok(read) if read.found.is_empty() => host::no_patch(read),
                    Ok(_) if self.shift.is_none() => host::under_snap(&self.dir.decode.0),
                    Ok(_) => "it held no patch when it was indexed".into(),
                    Err(e) => e.to_string(),
                },
            };
            found.push(Skipped {
                path,
                why,
                partly: false,
            });
        }
        let readable = read::readable();
        for (stored, format, version) in self.dir.hidden_sources()? {
            let path = self.dir.file_path(&stored);
            // a format a kernel reads is hidden where dascore's reader read it
            let why = match readable.contains(&(format.clone(), version.clone())) {
                true => "it was read by dascore's reader".to_string(),
                false if read::unbuilt_hdf5(&format, &version) => format!(
                    "it is {format} {version}, an HDF5 format, which dasrust built without its \
                     hdf5 feature does not read"
                ),
                false => format!("it is {format} {version}, which needs dascore's reader"),
            };
            found.push(Skipped {
                path,
                why,
                partly: false,
            });
        }
        found.sort_by(|a, b| a.path.cmp(&b.path));
        let mut out = self.host.unwalked.clone();
        out.append(&mut found);
        Ok(out)
    }

    /// The patch of a row: made from the row, its file opened when its
    /// samples are used, or read from its file. `row` is the row of `held`
    /// before any selection: the first of each kind is read from its file,
    /// as are those whose rows do not state all of it (the core's
    /// `catalog::made`). A file whose patches are made from their rows is
    /// refused where it changed since it was indexed.
    pub fn patch(&self, held: &Held, row: Option<(&Relation, usize)>) -> Result<Patch> {
        let (Some((rows, i)), Some(shift)) = (row, &self.shift) else {
            return self.read(held)?.1;
        };
        let Some(row) = Row::of(rows, i) else {
            return self.read(held)?.1;
        };
        if let Some(patch) = self.rows.patch(&self.dir, &row, shift)? {
            return Ok(patch);
        }
        made::unchanged(&self.dir.file_path(held.path), row.stat)?;
        if let Some(patch) = self.rows.again(&row) {
            return Ok(patch);
        }
        let (read, patch) = self.read(held)?;
        self.rows.learn(&self.dir, (rows, i), &read, shift)?;
        let patch = patch?;
        self.rows.keep(&row, &patch);
        Ok(patch)
    }

    /// The patch of a row, read from its file as it is now: the patch it
    /// holds under the row's key. Its file is held, so its data and the
    /// file's other members, while it is unchanged, load from the parse this
    /// read made. A row of an index that records no reader of its
    /// source, as one of version 3 before an update, whose file no kernel
    /// reads, is dascore's reader's, and missing here (`Kind::MissingPatch`),
    /// as an update that records the reader leaves it out. A file of another
    /// format now is declined, as dascore's reader of the recorded format,
    /// which it hands the file to, refuses it, and so is one that holds
    /// several patches where the row records one, which dascore's resolver
    /// refuses. One that states another version of its format is read as the
    /// version recorded, as there.
    fn read(&self, held: &Held) -> Result<(Read, Result<Patch>)> {
        let path = self.dir.file_path(held.path);
        let shift = self.shift.clone().unwrap_or_default();
        let recorded = (held.format, held.version);
        let read = match read::member(&path, &shift, recorded) {
            Err(e @ (Error::Declined { .. } | Error::Unsupported { .. }))
                if self.dir.read(|c| sync::reader_unknown(c, held.path))? =>
            {
                let msg = format!(
                    "{e} Its index, made before an index recorded which reader read a \
                     file, holds the rows dascore's reader made of it; update the spool to \
                     leave them out."
                );
                return Err(CoreError::text(Kind::MissingPatch, msg).into());
            }
            read => read?,
        };
        if read.format != held.format {
            let why = format!(
                "it is {} {} now, where its index recorded {} {}; update the spool to index \
                 it again",
                read.format, read.version, held.format, held.version,
            );
            return Err(Error::Declined { path, why });
        }
        let patch = match records::keyed(&read.found, held.key)[..] {
            [k] => Ok(read.found[k].patch.clone()),
            [] => {
                let msg = format!(
                    "{} no longer holds the {} {} patch {:?} its index recorded; update the \
                     spool to index it again.",
                    path.display(),
                    held.format,
                    held.version,
                    held.key,
                );
                Err(CoreError::text(Kind::MissingPatch, msg).into())
            }
            ref several => {
                let why = format!(
                    "it holds {} patches now, where its index recorded one; update the spool to \
                     index it again",
                    several.len()
                );
                Err(Error::Declined { path, why })
            }
        };
        Ok((read, patch))
    }

    /// A row's patch, before anything is cut from it: the hive pairs its
    /// path states over its attrs, its data named for them as its row names
    /// them.
    pub fn stated(&self, held: &Held, read: Patch) -> Result<Patch> {
        match held.path_attrs.as_deref().filter(|a| !a.is_empty()) {
            Some(path_attrs) => read.hived(path_attrs),
            None => Ok(read),
        }
    }
}

/// Where a row's patch is read from, as the spool's rows state it: its
/// source's stored path, format and version, its key there, and the hive
/// pairs its path states. A member is found by these, not by its row's id,
/// so a spool kept open reads its members after another update replaced
/// their rows, as long as their files hold them.
pub struct Held<'r> {
    path: &'r str,
    key: &'r str,
    format: &'r str,
    version: &'r str,
    path_attrs: Option<Arc<str>>,
}

impl<'r> Held<'r> {
    /// Whether it names its file's patch by its position, which dascore's
    /// resolver reads the whole file for.
    pub fn positional(&self) -> bool {
        !self.key.is_empty() && self.key.chars().all(|c| c.is_ascii_digit())
    }

    pub fn of(rows: &'r Relation, i: usize) -> Held<'r> {
        let row = rows.rows.patch_row.value(i);
        Held {
            path: text_at(&rows.rows.source_path, i),
            key: text_at(&rows.rows.source_patch_key, i),
            format: text_at(&rows.rows.source_format, i),
            version: text_at(&rows.rows.source_version, i),
            path_attrs: rows.side.get(row).path_attrs,
        }
    }
}

/// The directories dasrust's Python indexed as one unit each, which an
/// update keeps whole, and the stats stored for them: those of formats no
/// kernel reads, and those that gave no patch.
fn units(dir: &Directory) -> Result<HashMap<PathBuf, (i64, i64)>> {
    let mut whole: HashSet<String> = match dir.hiding()?.is_some() {
        true => (dir.hidden_sources()?.into_iter())
            .map(|(path, ..)| path)
            .collect(),
        false => HashSet::new(),
    };
    let unread = dir.unread_sources()?.into_iter();
    whole.extend(unread.filter(|path| dir.file_path(path).is_dir()));
    if whole.is_empty() {
        return Ok(HashMap::new());
    }
    Ok((dir.read(sync::stored)?.into_iter())
        .filter(|s| whole.contains(&s.path))
        .filter_map(|s| Some((dir.file_path(&s.path), s.stats?)))
        .collect())
}

/// dascore's default decode: no snap given, and its `max_shift`.
fn defaults() -> (String, f64) {
    ("null".into(), MAX_SHIFT.0)
}

/// The decode an index's files are read under, by its metadata `meta`:
/// `given`, else the one it records where it holds what an update made,
/// either host's, else dascore's defaults. A `given` it does not record,
/// where it holds rows or an update of it finished, is refused: reading
/// under it would clear the index and scan every file again.
fn adopted(
    dir: &Directory,
    meta: &Metadata,
    given: Option<(String, f64)>,
) -> Result<(String, f64)> {
    let held =
        meta.last_indexed_ns > 0 || meta.native_indexed_ns > 0 || dir.read(sync::holds_sources)?;
    let stored = (
        meta.snap.clone().unwrap_or_else(|| "null".into()),
        meta.max_shift.unwrap_or(MAX_SHIFT.0),
    );
    let Some(asked) = given else {
        return Ok(match held {
            true => stored,
            false => defaults(),
        });
    };
    if held && stored != asked {
        let shown = |(snap, shift): &(String, f64)| {
            format!(
                "snap={snap} and max_shift={}",
                dasrust_core::values::text::py_float(*shift)
            )
        };
        let why = format!(
            "The index {} was scanned with {}, but was opened with {}; open it with the \
             decode it records, or with none given to read it under that one.",
            dir.path().display(),
            shown(&stored),
            shown(&asked),
        );
        return Err(Error::Decode {
            index: dir.path(),
            why,
        });
    }
    Ok(asked)
}

/// `path` absolute and normalized as Python's `os.path.abspath` makes it,
/// so it names the directory as dasrust's Python names it in the index map.
fn absolute(path: &Path) -> Result<PathBuf> {
    let mut out = PathBuf::new();
    for part in std::path::absolute(path)?.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    Ok(out)
}

/// The folder of dasrust's own map, and fallback files, in dascore's.
const MAPS: &str = ".dasrust";

/// The index file of a directory, where dasrust's Python finds it: one of
/// an earlier version, or with the miniSEED rows of dascore's reader, is
/// passed over where it cannot be built again.
fn index_path(root: &Path, map_dir: Option<&Path>) -> Result<PathBuf> {
    let expected = root.join(INDEX_NAME);
    let Some(map_dir) = map_dir.map(|m| m.join(MAPS)) else {
        return Ok(expected);
    };
    if expected.exists() && !(outdated(&expected, true) && !writable(root)) {
        return Ok(expected);
    }
    let key = root.as_os_str().as_encoded_bytes();
    if let Some(mapped) = map::location(&map_dir, key, None)? {
        return Ok(decoded(mapped));
    }
    if !writable(root) {
        std::fs::create_dir_all(&map_dir)?;
        return Ok(map::fallback(&map_dir, key));
    }
    Ok(expected)
}

/// A path the index map stores, as Python's `os.fsdecode` reads it.
fn decoded(bytes: Vec<u8>) -> PathBuf {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStringExt;
        PathBuf::from(std::ffi::OsString::from_vec(bytes))
    }
    #[cfg(not(unix))]
    {
        PathBuf::from(String::from_utf8_lossy(&bytes).into_owned())
    }
}

/// Whether a file can be made in `dir`, as dasrust's Python probes it.
fn writable(dir: &Path) -> bool {
    let nanos = (std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH))
        .map_or(0, |d| d.as_nanos());
    let probe = dir.join(format!(
        "._dasrust_write_test_{}_{nanos}",
        std::process::id()
    ));
    let made = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe);
    let ok = made.is_ok();
    if ok {
        let _ = std::fs::remove_file(&probe);
    }
    ok
}

/// dascore's default `directory_index_map_dir`: its cache folder, where
/// pooch puts it (platformdirs' user cache), then `indexes/path_map`.
pub fn default_map_dir() -> Option<PathBuf> {
    let env =
        |name: &str| std::env::var_os(name).filter(|v| !v.to_string_lossy().trim().is_empty());
    let home = env("HOME").map(PathBuf::from);
    let cache = if cfg!(windows) {
        env("LOCALAPPDATA").map(|d| {
            PathBuf::from(d)
                .join("dascore")
                .join("dascore")
                .join("Cache")
        })
    } else if cfg!(target_os = "macos") {
        home.map(|h| h.join("Library").join("Caches").join("dascore"))
    } else {
        let xdg = env("XDG_CACHE_HOME").map(PathBuf::from);
        xdg.or_else(|| home.map(|h| h.join(".cache")))
            .map(|c| c.join("dascore"))
    };
    cache.map(|c| c.join("indexes").join("path_map"))
}

#[cfg(test)]
mod tests {
    use std::fs;

    use dasrust_core::relation::AttrValues;

    use crate::attrs::Value;

    use super::*;

    const MSEED: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/data/mseed_small.mseed"
    );

    /// A directory of a test's own, removed when dropped.
    struct Folder(PathBuf);

    impl std::ops::Deref for Folder {
        type Target = Path;

        fn deref(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn folder(name: &str) -> Folder {
        let dir = std::env::temp_dir().join(format!("dasrust-index-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Folder(dir)
    }

    /// Built without HDF5, a row dasrust's Python made of an HDF5 format a
    /// kernel reads is skipped for that.
    #[cfg(not(feature = "hdf5"))]
    #[test]
    fn a_build_without_hdf5_skips_an_hdf5_row_for_that() {
        let dir = folder("no-hdf5");
        let indexed = Indexed::open(&dir, &Open::default()).unwrap();
        let rows = "INSERT INTO sources (base_uri, source_path, source_format, format_version, \
                    native) VALUES ('', 'a.h5', 'DASHDF5', '1.0', 1), ('', 'b.h5', 'DASDAE', '1', 0)";
        indexed.dir.write(|c| Ok(c.execute_batch(rows)?)).unwrap();
        let why: Vec<String> = indexed
            .skipped()
            .unwrap()
            .into_iter()
            .map(|s| s.why)
            .collect();
        assert_eq!(
            why,
            [
                "it is DASHDF5 1.0, an HDF5 format, which dasrust built without its hdf5 \
                 feature does not read",
                "it is DASDAE 1, which needs dascore's reader",
            ]
        );
    }

    /// An index that exists is opened as it stands, whatever the decode
    /// asked: one the Rust API built of no file, under a `max_shift` of its
    /// own, is read under it, its file unwritten, and another asked of it
    /// is refused.
    #[test]
    fn an_open_of_an_index_that_exists_writes_nothing() {
        let dir = folder("exists");
        let wide = Decode::default().max_shift(0.3);
        drop(Indexed::open(&dir, &Open::default().decode(wide.clone())).unwrap());
        let index = dir.join(INDEX_NAME);
        let before = fs::read(&index).unwrap();
        let again = Indexed::open(&dir, &Open::default()).unwrap();
        assert_eq!(again.dir.decode, ("null".to_string(), 0.3));
        assert_eq!(again.scanned(), 0);
        drop(again);
        let asked = Decode::default().max_shift(0.2);
        let refused = Indexed::open(&dir, &Open::default().decode(asked.clone()));
        assert!(matches!(refused, Err(Error::Decode { .. })));
        assert_eq!(fs::read(&index).unwrap(), before);
    }

    /// As another process does that finds an index of an earlier version.
    #[test]
    fn rows_wait_for_an_index_made_again_since_it_was_opened() {
        let dir = folder("made-again");
        fs::copy(MSEED, dir.join("small.mseed")).unwrap();
        let mut indexed = Indexed::open(&dir, &Open::default()).unwrap();
        let held = indexed.rows().unwrap().relation.len();
        assert!(held > 0);
        let emptied = "DELETE FROM sources; \
                       UPDATE meta_data SET last_indexed_ns = 0, native_indexed_ns = 0";
        let other = Indexed::open(&dir, &Open::default()).unwrap();
        other.dir.write(|c| Ok(c.execute_batch(emptied)?)).unwrap();
        assert_eq!(indexed.rows().unwrap().relation.len(), held);
    }

    /// The index's first update as one interrupted before its end leaves it.
    fn unfinish(dir: &Path, forget: &str) {
        let made = Indexed::open(dir, &Open::default()).unwrap();
        let unmark = "UPDATE meta_data SET last_indexed_ns = 0, native_indexed_ns = 0;";
        let sql = format!("{unmark}{forget}");
        made.dir.write(|c| Ok(c.execute_batch(&sql)?)).unwrap();
    }

    #[test]
    fn rows_the_last_update_finished_are_given() {
        let dir = folder("last-update");
        fs::copy(MSEED, dir.join("small.mseed")).unwrap();
        let mut indexed = Indexed::open(&dir, &Open::default()).unwrap();
        unfinish(&dir, "DELETE FROM sources");
        assert!(!indexed.rows_within(1).unwrap().relation.is_empty());
        unfinish(&dir, "");
        let refused = indexed.rows_within(0).map(|_| ()).unwrap_err();
        assert!(refused.to_string().contains("started again"), "{refused}");
    }

    /// As in an archive mounted read-only after its first indexing was
    /// interrupted: half of it is not given as the whole.
    #[cfg(unix)]
    #[test]
    fn an_unfinished_index_that_cannot_be_written_is_refused() {
        use std::os::unix::fs::PermissionsExt;
        let dir = folder("unfinished-read-only");
        fs::copy(MSEED, dir.join("a.mseed")).unwrap();
        fs::copy(MSEED, dir.join("b.mseed")).unwrap();
        for forget in ["", "DELETE FROM sources WHERE source_path = 'b.mseed'"] {
            unfinish(&dir, forget);
            let index = dir.join(INDEX_NAME);
            let set = |path: &Path, mode| {
                fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
            };
            set(&index, 0o444);
            set(&dir, 0o555);
            // (some users write whatever the permissions are)
            let refused = (!writable(&dir)).then(|| {
                let mut indexed = Indexed::unread(&dir, &Open::default(), None).unwrap();
                indexed.rows().map(|_| ()).unwrap_err().to_string()
            });
            set(&dir, 0o755);
            set(&index, 0o644);
            if let Some(why) = refused {
                assert!(why.contains("never finished"), "{why}");
                assert!(why.contains("cannot be written"), "{why}");
            }
        }
    }

    /// An update of an index another update scanned again under another
    /// decode since it was opened is refused, the other's rows kept.
    #[test]
    fn an_update_after_another_changed_the_decode_is_refused() {
        let dir = folder("moved");
        fs::copy(MSEED, dir.join("a.mseed")).unwrap();
        let mut indexed = Indexed::open(&dir, &Open::default()).unwrap();
        let other = "UPDATE meta_data SET max_shift = 0.3, last_indexed_ns = 7";
        indexed.dir.write(|c| Ok(c.execute_batch(other)?)).unwrap();
        let refused = indexed.update_in_place();
        let Err(Error::Decode { index, why }) = refused else {
            panic!("an update under the decode another changed: {refused:?}");
        };
        assert_eq!(index, dir.join(INDEX_NAME));
        assert!(why.contains("snap=null and max_shift=0.3"), "{why}");
        let sources = indexed.dir.read(sync::stored).unwrap();
        assert_eq!(sources.len(), 1);
        assert_eq!(indexed.dir.metadata().unwrap().max_shift, Some(0.3));
    }

    /// The decode an update keeps is the snap and the `max_shift` the index
    /// recorded at the open, a snap no kernel reads under too.
    #[test]
    fn an_update_keeps_the_snap_adopted_at_the_open() {
        let record = |indexed: &Indexed, snap: &str| {
            let sql = "UPDATE meta_data SET snap = ?";
            let set = indexed.dir.write(|c| Ok(c.execute(sql, [snap])?));
            assert_eq!(set.unwrap(), 1);
        };
        let dir = folder("snap");
        fs::copy(MSEED, dir.join("a.mseed")).unwrap();
        drop(Indexed::open(&dir, &Open::default()).unwrap());
        for (held, then) in [("null", "[\"time\"]"), ("[\"time\"]", "null")] {
            let indexed = Indexed::open(&dir, &Open::default()).unwrap();
            assert_eq!(indexed.dir.decode.0, held);
            assert_eq!(indexed.update().unwrap().dir.decode.0, held);
            record(&indexed, then);
            let refused = indexed.update().map(|i| i.dir.decode.clone());
            let Err(Error::Decode { why, .. }) = refused else {
                panic!("an update of an index of another snap: {refused:?}");
            };
            assert!(
                why.contains(&format!("scanned with snap={then} and")),
                "{why}"
            );
        }
    }

    /// A spool opened by a relative path updates the directory it opened,
    /// wherever the working directory is then: it holds the path absolute.
    /// Windows may keep the two on drives of their own, with no path between.
    #[cfg(unix)]
    #[test]
    fn a_relative_root_is_held_absolute() {
        let dir = folder("relative");
        let here = std::env::current_dir().unwrap();
        let up = here.components().count() - 1;
        let relative: PathBuf = std::iter::repeat_n(Component::ParentDir, up)
            .map(|c| c.as_os_str().to_owned())
            .chain(dir.components().skip(1).map(|c| c.as_os_str().to_owned()))
            .collect();
        assert!(relative.is_relative());
        let map = dir.join("map");
        let map_relative = relative.join("map");
        let indexed = Indexed::open(&relative, &Open::default().map_dir(&map_relative)).unwrap();
        assert_eq!(indexed.opened.0, dir.to_path_buf());
        assert_eq!(indexed.opened.1.map_dir.as_deref(), Some(map.as_path()));
    }

    /// The read of a member whose file is gone names the file.
    #[test]
    fn a_member_whose_file_is_gone_names_it() {
        let dir = folder("gone");
        fs::copy(MSEED, dir.join("a.mseed")).unwrap();
        let indexed = Indexed::open(&dir, &Open::default()).unwrap();
        let rows = rows(&indexed);
        fs::remove_file(dir.join("a.mseed")).unwrap();
        let Err(Error::Io(e)) = indexed.patch(&Held::of(&rows, 0), Some((&rows, 0))) else {
            panic!("a member whose file is gone");
        };
        assert_eq!(e.kind(), std::io::ErrorKind::NotFound);
        assert!(
            e.to_string()
                .starts_with(&format!("{}: ", dir.join("a.mseed").display()))
        );
    }

    #[test]
    fn an_unchanged_directory_is_not_scanned_again() {
        let dir = folder("unchanged");
        fs::copy(MSEED, dir.join("a.mseed")).unwrap();
        fs::write(dir.join("notes.txt"), "not data").unwrap();
        let first = Indexed::open(&dir, &Open::default()).unwrap();
        assert_eq!(first.scanned(), 2);
        let skipped = first.skipped().unwrap();
        drop(first);
        let again = Indexed::open(&dir, &Open::default()).unwrap();
        assert_eq!(again.scanned(), 0);
        // the notes' reason is asked again, as this update did not scan them
        assert_eq!(again.skipped().unwrap(), skipped);
        assert_eq!(skipped[0].path, dir.join("notes.txt"));
    }

    /// The rows an index presents.
    fn rows(indexed: &Indexed) -> Arc<Relation> {
        use dasrust_core::catalog::view::{Spec, View};
        View::new(indexed.dir.clone(), Spec::default())
            .realized()
            .unwrap()
    }

    #[test]
    fn a_file_changed_since_its_row_was_made_is_refused() {
        let dir = folder("changed");
        fs::copy(MSEED, dir.join("a.mseed")).unwrap();
        let indexed = Indexed::open(&dir, &Open::default()).unwrap();
        let rows = rows(&indexed);
        let first = indexed
            .patch(&Held::of(&rows, 0), Some((&rows, 0)))
            .unwrap();
        assert_eq!(
            first.attrs(),
            crate::read(dir.join("a.mseed")).unwrap()[0].attrs()
        );
        fs::write(dir.join("a.mseed"), "not data").unwrap();
        let refused = indexed
            .patch(&Held::of(&rows, 0), Some((&rows, 0)))
            .unwrap_err();
        assert!(refused.to_string().contains("`update()`"), "{refused:?}");
        // a row of none that can say is read from its file as it is now
        let refused = indexed.patch(&Held::of(&rows, 0), None);
        assert!(
            matches!(refused, Err(Error::Undecided { .. })),
            "{refused:?}"
        );
    }

    #[test]
    fn a_hive_folder_states_attrs_over_a_members() {
        let dir = folder("hive");
        fs::create_dir_all(dir.join("network=YY/kind=raw")).unwrap();
        fs::copy(MSEED, dir.join("network=YY/kind=raw/a.mseed")).unwrap();
        let indexed = Indexed::open(&dir, &Open::default()).unwrap();
        let (rows, at) = (rows(&indexed), 0);
        let read = indexed
            .patch(&Held::of(&rows, at), Some((&rows, at)))
            .unwrap();
        let patch = indexed.stated(&Held::of(&rows, at), read).unwrap();
        let read = &crate::read(dir.join("network=YY/kind=raw/a.mseed")).unwrap()[0];
        let pairs = [("kind", "raw"), ("network", "YY")];
        assert_eq!(patch.attrs(), read.update_attrs(pairs).unwrap().attrs());
        // its row names its data the same, and so does the window of a cut
        let id = |patch: &Patch| patch.attrs().get("data_id").cloned();
        let stored = (rows.attrs_named("data_id")).find_map(|a| match &a.values {
            AttrValues::Str(ids) => Some(Value::from(ids.value(at))),
            _ => None,
        });
        assert_eq!(id(&patch), stored);
        assert_eq!(patch.data().stored_id().map(Value::from), stored);
    }

    #[test]
    fn a_file_is_not_a_directory() {
        let dir = folder("file");
        fs::copy(MSEED, dir.join("a.mseed")).unwrap();
        let Err(Error::Io(e)) = Indexed::open(&dir.join("a.mseed"), &Open::default()) else {
            panic!("a file opens no index");
        };
        assert_eq!(e.kind(), std::io::ErrorKind::NotADirectory);
        assert!(!dir.join("a.mseed").join(INDEX_NAME).exists());
    }
}
