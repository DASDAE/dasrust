//! A file row's patch made from what its index row states, as its file's
//! read makes it, opening nothing: what every host shares of it. The row
//! states the values: attrs, coordinates, ids, the data's dtype and layout.
//! What it does not state (the coordinates' order and steps' types, and
//! whatever else a host's read holds) the reader's code path sets, so it is
//! taken from the first row of a run read from its file: a run is the rows
//! of a base alike in all that picks a path. The run's second row read from
//! its file is made from its row too, and the two compared; a run whose rows
//! differ, or whose first read tells the host it cannot, reads every row
//! from its file.
//!
//! A row states a coordinate's definition, not labels it cannot rebuild:
//! text, or numbers on no grid. Those are the labels an earlier read gave of
//! the same identity (`Def::data_id`), so each distinct set of them is read
//! from one file of its run.
//!
//! A row's ids prove that its file's read would give the patch made of it:
//! they hash the file's path, size and mtime and the patch's key, and are
//! made again from those. A directory moved or mounted elsewhere since it was
//! indexed has files of other paths and so of other ids; once a read shows
//! that, the ids of the paths now are the patches', as a read gives them, of
//! rows whose key is certain.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use arrow_array::{Array, StringArray};

use super::names;
use super::replay::row_coord;
use crate::coords::Coord;
use crate::coords::numeric::NumericCoord;
use crate::coords::run::Run;
use crate::coords::string::StringCoord;
use crate::lazy::source::{Stat, grows};
use crate::manager::{CoordManager, Entry};
use crate::pool::locked;
use crate::relation::defs::{Bound, Def};
use crate::relation::side::SideRow;
use crate::relation::{AttrValues, CoordCol, Family, Relation, text_at};
use crate::values::ids::read::Ids;
use crate::values::{Num, NumTy};

/// The formats whose reads say what their rows cannot: DASDAE's class,
/// history, ids and key are its file's, as are whatever attrs and ids a
/// simple HDF5 file states; TDMS, GDR and SEG-Y warn of a file's header
/// disagreeing with itself on every read.
const FROM_FILES: [&str; 5] = ["DASDAE", "H5Simple", "TDMS", "GDR_DAS", "segy"];

/// How many labels are held for later rows before the ones held are let go.
const HELD: usize = 1 << 19;

/// The runs of a base, by key, each with what a host makes its rows with.
pub struct Runs<T> {
    runs: Mutex<HashMap<String, Made<T>>>,
    held: Mutex<Labels>,
    /// Whether a read gave other ids than its row's.
    moved: AtomicBool,
    files: Mutex<Option<Files>>,
}

/// The rows of each file, by its path, and the column of paths they are of.
type Files = (StringArray, HashMap<String, Vec<usize>>);

impl<T> Default for Runs<T> {
    fn default() -> Runs<T> {
        Runs {
            runs: Mutex::default(),
            held: Mutex::default(),
            moved: AtomicBool::default(),
            files: Mutex::default(),
        }
    }
}

/// What a run's rows are made with.
enum Made<T> {
    /// A template from the first row's read (that row's id), which another
    /// row's read checks.
    Learned(Arc<T>, i64),
    /// A template the second row's read confirmed: its rows are made.
    Kept(Arc<T>),
    /// Its rows read their files.
    File,
}

/// The coordinates no row rebuilds, by identity, and how many labels they
/// hold.
#[derive(Default)]
struct Labels {
    coords: HashMap<Arc<str>, Coord>,
    size: usize,
}

/// The last time row `i` lists of a file records are added to (`grows`),
/// where its patch ends
/// until an update, before any selection; None for another file's.
pub fn last_time(rel: &Relation, i: usize) -> Option<i64> {
    let rows = &rel.rows;
    if !grows(
        text_at(&rows.source_format, i),
        text_at(&rows.source_patch_key, i),
    ) {
        return None;
    }
    let time = (rel.coords.iter()).find(|c| *c.name == *"time" && c.held(i))?;
    match rel.defs.get(time.def.value(i)).max {
        Some(Bound::Ticks(last)) => Some(last),
        _ => None,
    }
}

/// What an index row states of its file's patch, for a run.
pub struct Row<'a> {
    pub rel: &'a Relation,
    pub i: usize,
    /// The format and version its file is read as.
    pub reader: (&'a str, &'a str),
    pub key: &'a str,
    /// Its file's stat as it was indexed.
    pub stat: Stat,
    pub side: SideRow,
    /// The attr columns the row states, by position.
    pub attrs: Vec<usize>,
    run: String,
}

impl<'a> Row<'a> {
    /// Row `i` of a base's relation, before any selection; None where a read
    /// of it is never made from its row: `FROM_FILES`', hive folders' (their
    /// attrs stand over the file's), or attrs the row leaves out.
    pub fn of(rel: &'a Relation, i: usize) -> Option<Row<'a>> {
        let r = &rel.rows;
        let side = rel.side.get(r.patch_row.value(i));
        let reader = (text_at(&r.source_format, i), text_at(&r.source_version, i));
        let key = text_at(&r.source_patch_key, i);
        let complete = !r.attrs_complete.is_valid(i) || r.attrs_complete.value(i);
        let stated = r.mtime_ns.is_valid(i) && r.size_bytes.is_valid(i);
        let hive = side.path_attrs.as_deref().is_some_and(|a| !a.is_empty());
        let file_only = FROM_FILES.iter().any(|f| reader.0.eq_ignore_ascii_case(f));
        let unknown = reader.0.is_empty() || reader.1.is_empty();
        if file_only || unknown || !complete || !stated || hive {
            return None;
        }
        let stat = Stat {
            mtime_ns: r.mtime_ns.value(i),
            size: r.size_bytes.value(i) as u64,
        };
        let attrs: Vec<usize> = attr_columns(rel)
            .into_iter()
            .filter(|&k| rel.attrs[k].values.is_valid(i))
            .collect();
        let mut run = String::new();
        let _ = write!(
            run,
            "{}\0{}\0{}\0{}\0{:?}\0{:?}\0{}\0{}",
            reader.0,
            reader.1,
            text_at(&r.dims, i),
            text_at(&r.dtype, i),
            side.attr_dtypes,
            side.attr_defaults,
            match key {
                "" => 0,
                key => 1 + positional(key) as u8,
            },
            side.data_offsets.is_some(),
        );
        for c in rel.coords.iter().filter(|c| c.held(i)) {
            let exact = c.exact.is_valid(i) && c.exact.value(i);
            let (dims, units) = (text_at(&c.dims, i), text_at(&c.units, i));
            let _ = write!(run, "\0{}|{dims}|{:?}|{units}|{exact}", c.name, c.family);
            let step = &rel.defs.get(c.def.value(i)).step;
            let _ = match c.family {
                // its dtype is as wide as its longest label
                Family::Str => Ok(()),
                // a clock that drifts states another step in every file
                Family::Time => write!(run, "|{}|{}", text_at(&c.dtype, i), step.is_some()),
                // a step can pick a reader's path (a sparse channel map)
                _ => write!(run, "|{}|{step:?}", text_at(&c.dtype, i)),
            };
        }
        for &k in &attrs {
            let _ = write!(run, "\0{}|{:?}", rel.attrs[k].name, rel.attrs[k].kind);
        }
        Some(Row {
            rel,
            i,
            reader,
            key,
            stat,
            side,
            attrs,
            run,
        })
    }

    /// The row's id in its base.
    pub fn id(&self) -> i64 {
        self.rel.rows.patch_row.value(self.i)
    }

    /// Whether its file names its patch by its position.
    pub fn positional(&self) -> bool {
        positional(self.key)
    }

    /// The key and the ordinal a read's ids of its patch hash, where a
    /// file's one patch, recorded under none, has the key `own`.
    pub fn hashed<'k>(&'k self, own: &'k str) -> (&'k str, usize) {
        match self.key {
            "" => (own, 0),
            key if positional(key) => ("", key.parse().unwrap_or(0)),
            key => (key, 0),
        }
    }

    /// Whether these are the ids the row states.
    pub fn states(&self, origin_id: &str, data_id: &str) -> bool {
        (self.text("origin_id"), self.text("data_id")) == (Some(origin_id), Some(data_id))
    }

    /// The row's text attr `name`, where it states one.
    fn text(&self, name: &str) -> Option<&'a str> {
        let (rel, i): (&'a Relation, usize) = (self.rel, self.i);
        let named = rel.attrs.iter().filter(|a| &*a.name == name);
        named.into_iter().find_map(|a| match &a.values {
            AttrValues::Str(v) if v.is_valid(i) && !v.value(i).is_empty() => Some(v.value(i)),
            _ => None,
        })
    }
}

/// Whether a key names a patch by its position in its file.
fn positional(key: &str) -> bool {
    !key.is_empty() && key.chars().all(|c| c.is_ascii_digit())
}

/// The attr columns a row's patch holds: not envelopes, sources, ids or
/// structure (`_attrs_from_row`).
pub fn attr_columns(rel: &Relation) -> Vec<usize> {
    let envelope = |name: &str| {
        ["_min", "_max", "_step", "_units"].iter().any(|end| {
            name.strip_suffix(end)
                .is_some_and(|c| rel.coords.iter().any(|x| &*x.name == c))
        })
    };
    (0..rel.attrs.len())
        .filter(|&k| {
            let name = &*rel.attrs[k].name;
            !name.starts_with('_')
                && !envelope(name)
                && !names::RESERVED.contains(&name)
                && !names::IDS.contains(&name)
        })
        .collect()
}

/// What a run's rows do not state of their coordinates: each in the read's
/// order, the dimension it lies on, and its step's type as the read holds
/// it.
pub struct Laid(Vec<(String, String, Option<NumTy>)>);

impl Laid {
    /// A read's; None where a coordinate does not lie on one dimension.
    pub fn of(read: &CoordManager) -> Option<Laid> {
        let laid = read.entries.iter().map(|e| {
            let [dim] = &e.dims[..] else {
                return None;
            };
            let step = match &e.coord {
                Coord::Numeric(c) => c.step.map(Num::ty),
                Coord::Text(_) => None,
            };
            Some((e.name.clone(), dim.clone(), step))
        });
        laid.collect::<Option<_>>().map(Laid)
    }
}

impl<T> Runs<T> {
    /// What a row's run is made with, where it is kept.
    pub fn kept(&self, row: &Row<'_>) -> Option<Arc<T>> {
        match locked(&self.runs).get(&row.run) {
            Some(Made::Kept(t)) => Some(t.clone()),
            _ => None,
        }
    }

    /// Whether a row's run reads its files, which tell it nothing more.
    pub fn read(&self, row: &Row<'_>) -> bool {
        matches!(locked(&self.runs).get(&row.run), Some(Made::File))
    }

    /// Whether a row's run is decided: its rows made, or read from their
    /// files.
    pub fn decided(&self, row: &Row<'_>) -> bool {
        let runs = locked(&self.runs);
        matches!(runs.get(&row.run), Some(Made::Kept(_) | Made::File))
    }

    /// Note the ids a row's read gave, its file as it was indexed.
    pub fn read_as(&self, row: &Row<'_>, origin_id: &str, data_id: &str) {
        if !row.states(origin_id, data_id) {
            self.moved.store(true, Ordering::Relaxed);
        }
    }

    /// Whether ids made again, of the file's path now, are those of the row's
    /// patch: the row's own, or others of a key that is `certain` where the
    /// directory was moved.
    pub fn named(&self, row: &Row<'_>, ids: &Ids, certain: bool) -> bool {
        row.states(&ids.origin_id, &ids.data_id) || (certain && self.moved.load(Ordering::Relaxed))
    }

    /// What a row's read from its file tells its run: the first gives
    /// `template`, the second keeps it where the row made with it is the
    /// `same` as the read.
    pub fn learn<E>(
        &self,
        row: &Row<'_>,
        template: impl FnOnce() -> Result<Option<T>, E>,
        same: impl FnOnce(&T) -> Result<bool, E>,
    ) -> Result<(), E> {
        let first = match locked(&self.runs).get(&row.run) {
            None => None,
            Some(Made::Learned(t, first)) if *first != row.id() => Some(t.clone()),
            Some(_) => return Ok(()),
        };
        let next = match &first {
            None => match template()? {
                Some(t) => Made::Learned(Arc::new(t), row.id()),
                None => Made::File,
            },
            Some(t) => match same(t)? {
                true => Made::Kept(t.clone()),
                false => Made::File,
            },
        };
        // another thread may have told the run more since: one that reads its
        // files goes on doing so, and a template is kept where it still is
        // the run's
        let mut runs = locked(&self.runs);
        let now = runs.get(&row.run);
        let tells = match &next {
            Made::File => true,
            Made::Learned(..) => now.is_none(),
            Made::Kept(t) => matches!(now, Some(Made::Learned(x, _)) if Arc::ptr_eq(x, t)),
        };
        if tells {
            runs.insert(row.run.clone(), next);
        }
        Ok(())
    }

    /// The row's coordinates in its read's order, opening nothing; None
    /// where one neither rebuilds from its definition nor is held. `counted`
    /// gives a coordinate, its definition's in nanoseconds, in the unit its
    /// column's dtype names.
    pub fn coords<E>(
        &self,
        row: &Row<'_>,
        laid: &Laid,
        counted: impl Fn(&CoordCol, Arc<NumericCoord>) -> Result<Option<Arc<NumericCoord>>, E>,
    ) -> Result<Option<CoordManager>, E> {
        let (rel, i) = (row.rel, row.i);
        if rel.coords.iter().filter(|c| c.held(i)).count() != laid.0.len() {
            return Ok(None);
        }
        let mut entries = vec![];
        for (name, dim, step) in &laid.0 {
            let Some(col) = rel.coords_named(name).find(|c| c.held(i)) else {
                return Ok(None);
            };
            if text_at(&col.dims, i) != dim {
                return Ok(None);
            }
            let def = rel.defs.get(col.def.value(i));
            let coord = match rebuilt(col, i, def, &counted)? {
                Some(coord) => Some(coord),
                None => def.data_id().and_then(|id| self.held(id)),
            };
            let Some(coord) = coord.and_then(|c| stepped(c, *step)) else {
                return Ok(None);
            };
            entries.push(Entry {
                name: name.clone(),
                dims: vec![dim.clone()],
                coord,
            });
        }
        let r = &rel.rows;
        if !r.dims.is_valid(i) {
            return Ok(None);
        }
        let dims: Vec<String> = r.dims.value(i).split(',').map(String::from).collect();
        Ok(CoordManager::new(dims, entries, false).ok())
    }

    /// The other rows of the file of `rel`'s row `i`: those of every file
    /// are found once.
    pub fn beside(&self, rel: &Relation, i: usize) -> Vec<usize> {
        let paths = &rel.rows.source_path;
        let mut files = locked(&self.files);
        let held = (files.take()).filter(|(of, _)| of.to_data().ptr_eq(&paths.to_data()));
        let (_, places) = files.insert(held.unwrap_or_else(|| {
            let mut places: HashMap<String, Vec<usize>> = HashMap::new();
            for j in 0..paths.len() {
                places.entry(text_at(paths, j).into()).or_default().push(j);
            }
            (paths.clone(), places)
        }));
        let of_file = places[text_at(paths, i)].iter();
        of_file.copied().filter(|&j| j != i).collect()
    }

    fn held(&self, id: &str) -> Option<Coord> {
        locked(&self.held).coords.get(id).cloned()
    }

    /// Hold the coordinates of a row's read that its definitions do not
    /// rebuild, for the rows that state the same; not times, which no two
    /// files share.
    pub fn hold(&self, row: &Row<'_>, read: &CoordManager) {
        let (rel, i) = (row.rel, row.i);
        for entry in &read.entries {
            let Some(col) = rel.coords_named(&entry.name).find(|c| c.held(i)) else {
                continue;
            };
            let Some(id) = rel.defs.get(col.def.value(i)).data_id() else {
                continue;
            };
            let (is, size) = match &entry.coord {
                Coord::Text(t) => (t.id() == id, t.shape().iter().product()),
                Coord::Numeric(_) if col.family == Family::Time => continue,
                Coord::Numeric(c) => (c.id().is_ok_and(|x| x == id), c.size()),
            };
            let mut held = locked(&self.held);
            if !is || size > HELD || held.coords.contains_key(id) {
                continue;
            }
            if held.size + size > HELD {
                *held = Labels::default();
            }
            held.size += size;
            held.coords.insert(Arc::from(id), entry.coord.clone());
        }
    }
}

/// A coordinate its definition rebuilds, which has the identity it states: a
/// grid's, or text of one label.
fn rebuilt<E>(
    col: &CoordCol,
    i: usize,
    def: &Def,
    counted: impl Fn(&CoordCol, Arc<NumericCoord>) -> Result<Option<Arc<NumericCoord>>, E>,
) -> Result<Option<Coord>, E> {
    if col.family == Family::Str {
        return Ok(repeated(def).map(|c| Coord::Text(Arc::new(c))));
    }
    let Some(coord) = row_coord(col, i, def) else {
        return Ok(None);
    };
    let Some(coord) = counted(col, coord)? else {
        return Ok(None);
    };
    // a float's labels rebuild only from its grid's own terms
    let float = coord.num_dtype().is_float();
    let own = matches!((def.float_grid(), coord.runs()), (Some(g), [Run::Float(r)]) if g.same(r));
    // (a row's bounds are floats, which hold integers up to 2^53)
    let same = (!float || own) && coord.id().is_ok_and(|id| def.data_id() == Some(id));
    Ok(same.then_some(Coord::Numeric(coord)))
}

/// Text all of one label, where its definition's identity is its.
fn repeated(def: &Def) -> Option<StringCoord> {
    let (Some(Bound::Str(lo)), Some(Bound::Str(hi)), Some(len)) = (&def.min, &def.max, def.len)
    else {
        return None;
    };
    if lo != hi {
        return None;
    }
    let coord = StringCoord::of_labels(&vec![&**lo; usize::try_from(len).ok()?]).ok()?;
    (def.data_id() == Some(coord.id())).then_some(coord)
}

/// The coordinate with its step of the type a read holds, which its row does
/// not say.
fn stepped(coord: Coord, like: Option<NumTy>) -> Option<Coord> {
    let Coord::Numeric(c) = &coord else {
        return like.is_none().then_some(coord);
    };
    match (like, c.step.map(Num::ty)) {
        (None, None) => Some(coord),
        (Some(like), Some(own)) if like == own => Some(coord),
        (Some(like), Some(_)) => c.stepped_as(like).map(Coord::from),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::live::{Member, relation};
    use crate::catalog::pred::{Typed, Value};
    use crate::coords::build::{Snap, Step, from_data, sampled};
    use crate::error::Error;
    use crate::manager::build::of_coords;
    use crate::relation::{Kind, ints, strings};
    use crate::values::{DType, Store};

    /// Two samples a second from `start` seconds of the channels of these
    /// stations, numbered `numbers`.
    fn read(start: i64, stations: &[&str], numbers: &[i64]) -> CoordManager {
        let time = sampled(
            Num::ns(start * 1_000_000_000, false),
            Step::Num(Num::ns(1_000_000_000, true)),
            2,
            None,
        );
        let bytes = numbers.iter().flat_map(|x| x.to_le_bytes()).collect();
        let store = Store::new(DType::I64, false, vec![numbers.len()], bytes);
        let number = from_data(Arc::new(store), None, Snap::Exact, None, None, 256).unwrap();
        let station = StringCoord::of_labels(stations).unwrap();
        let entries = vec![
            ("time", None, time.unwrap()),
            ("channel", None, Coord::Numeric(number)),
            ("station", Some("channel"), Coord::Text(Arc::new(station))),
        ];
        of_coords(entries, &["channel", "time"], 256).unwrap()
    }

    /// The index rows of these reads, each of a file of its own, as `format`.
    fn rows(reads: &[CoordManager], format: &str) -> Relation {
        rows_with(reads, format, &[])
    }

    /// `rows`, each of these attrs.
    fn rows_with(reads: &[CoordManager], format: &str, attrs: &[(Arc<str>, Typed)]) -> Relation {
        let members: Vec<Member<'_>> = (reads.iter())
            .map(|coords| Member {
                path: "a",
                key: "",
                coords,
                dtype: "<i4",
                attrs,
            })
            .collect();
        let mut rel = relation(&members, 256).unwrap();
        let n = reads.len();
        rel.rows.source_format = strings(vec![Some(format); n]);
        rel.rows.source_version = strings(vec![Some("1"); n]);
        rel.rows.mtime_ns = ints(vec![Some(1); n]);
        rel.rows.size_bytes = ints(vec![Some(2); n]);
        rel
    }

    /// A row's coordinates as made, its run's reads laid as `like`.
    fn made(runs: &Runs<()>, row: &Row<'_>, like: &CoordManager) -> Option<CoordManager> {
        let counted = |_: &CoordCol, c| Ok::<_, Error>(Some(c));
        let laid = Laid::of(like).unwrap();
        runs.coords(row, &laid, counted).unwrap()
    }

    fn assert_same(made: Option<CoordManager>, read: &CoordManager) {
        let made = made.expect("the row states its coordinates");
        assert_eq!(made.dims, read.dims);
        for (made, read) in made.entries.iter().zip(&read.entries) {
            assert_eq!((&made.name, &made.dims), (&read.name, &read.dims));
            match (&made.coord, &read.coord) {
                (Coord::Numeric(a), Coord::Numeric(b)) => {
                    assert_eq!(a.id().unwrap(), b.id().unwrap());
                    assert_eq!(a.step.map(Num::ty), b.step.map(Num::ty));
                }
                (Coord::Text(a), Coord::Text(b)) => assert_eq!(a.id(), b.id()),
                _ => panic!("{} of another kind", made.name),
            }
        }
    }

    /// Text of one label is its row's; text of several, and numbers on no
    /// grid, are those of an earlier read of the same.
    #[test]
    fn a_rows_coordinates_are_its_reads() {
        let (near, far) = ([0, 1, 2], [0, 7, 5]);
        let reads = [
            read(0, &["A", "A", "A"], &near),
            read(9, &["A", "B", "C"], &near),
            read(5, &["A", "B", "C"], &near),
            read(7, &["A", "A", "A"], &far),
            read(8, &["A", "A", "A"], &far),
        ];
        let rel = rows(&reads, "X");
        let runs = Runs::default();
        let row = |i| Row::of(&rel, i).unwrap();
        let given = |i: usize| made(&runs, &row(i), &reads[i]);
        assert_same(given(0), &reads[0]);
        for first in [1, 3] {
            assert!(given(first).is_none());
            runs.hold(&row(first), &reads[first]);
            assert_same(given(first), &reads[first]);
            assert_same(given(first + 1), &reads[first + 1]);
        }
        // another's labels are not held as a row's own
        let runs = Runs::<()>::default();
        runs.hold(&row(1), &read(9, &["A", "B", "D"], &near));
        assert!(made(&runs, &row(1), &reads[0]).is_none());
    }

    /// Integers past 2^53, which a row's bounds round, are those of a read;
    /// more labels than are held at all are not held.
    #[test]
    fn a_grid_its_bounds_round_is_not_made() {
        let past = (1 << 53) - 1;
        let reads = [read(0, &["A"; 3], &[past, past + 1, past + 2])];
        let rel = rows(&reads, "X");
        let (runs, row) = (Runs::default(), Row::of(&rel, 0).unwrap());
        assert!(made(&runs, &row, &reads[0]).is_none());
        runs.hold(&row, &reads[0]);
        assert_same(made(&runs, &row, &reads[0]), &reads[0]);
        let squares: Vec<i64> = (0..=HELD as i64).map(|k| k * k).collect();
        let reads = [read(0, &vec!["A"; squares.len()], &squares)];
        let rel = rows(&reads, "X");
        let row = Row::of(&rel, 0).unwrap();
        runs.hold(&row, &reads[0]);
        assert!(made(&runs, &row, &reads[0]).is_none());
    }

    /// What other threads told a run while a read was looked at stands.
    #[test]
    fn a_run_told_at_once_keeps_what_it_was_told_first() {
        let reads = [0, 1, 2].map(|k| read(k, &["A"], &[0]));
        let rel = rows(&reads, "X");
        let row = |i| Row::of(&rel, i).unwrap();
        let none = || -> Result<Option<i32>, ()> { unreachable!("it has a template") };
        let runs = Runs::<i32>::default();
        let first = || {
            runs.learn(&row(1), || Ok(Some(1)), |_| Ok(true))?;
            Ok::<_, ()>(Some(2))
        };
        runs.learn(&row(0), first, |_| Ok(true)).unwrap();
        let differs = |t: &i32| {
            assert_eq!(*t, 1);
            runs.learn(&row(0), none, |_| Ok(false))?;
            Ok(true)
        };
        runs.learn(&row(2), none, differs).unwrap();
        assert!(runs.read(&row(2)));
    }

    /// A run is made from its rows once a second row's read is as the first
    /// told, and read from its files where one is not, or cannot tell.
    #[test]
    fn two_reads_decide_a_run() {
        let reads = [0, 1, 2].map(|k| read(k, &["A"], &[0]));
        let rel = rows(&reads, "X");
        let row = |i| Row::of(&rel, i).unwrap();
        for (tells, same) in [(Some(7), true), (Some(7), false), (None, true)] {
            let runs = Runs::<i32>::default();
            let learn = |i| {
                runs.learn::<()>(&row(i), || Ok(tells), |t| Ok(*t == 7 && same))
                    .unwrap()
            };
            let state = || (runs.kept(&row(2)).is_some(), runs.read(&row(2)));
            learn(0);
            learn(0);
            assert_eq!(state(), (false, tells.is_none()));
            assert_eq!(runs.decided(&row(2)), tells.is_none());
            learn(1);
            assert_eq!(state(), (tells.is_some() && same, tells.is_none() || !same));
            assert!(runs.decided(&row(2)));
        }
    }

    /// Ids are the row's own, or, once a read gave others, those of the
    /// file's path now.
    #[test]
    fn a_moved_directory_has_other_ids() {
        let ids = |id: &str| Ids {
            origin_id: id.into(),
            data_id: id.into(),
        };
        let reads = [read(0, &["A"], &[0])];
        let text = |s: &str| Typed {
            kind: Kind::Str,
            value: Value::Str(Arc::from(s)),
        };
        let attrs = ["origin_id", "data_id"].map(|name| (Arc::from(name), text("there")));
        let rel = rows_with(&reads, "X", &attrs);
        let (runs, row) = (Runs::<()>::default(), Row::of(&rel, 0).unwrap());
        let named = |id| [true, false].map(|certain| runs.named(&row, &ids(id), certain));
        runs.read_as(&row, "there", "there");
        assert_eq!((named("there"), named("here")), ([true; 2], [false; 2]));
        runs.read_as(&row, "here", "here");
        assert_eq!((named("there"), named("here")), ([true; 2], [true, false]));
    }

    /// Rows that do not say what a read of their files holds have no run.
    #[test]
    fn some_rows_are_read_from_their_files() {
        let reads = [read(0, &["A"], &[0])];
        for format in ["DASDAE", "H5Simple", "TDMS", "GDR_DAS", "SEGY", ""] {
            assert!(Row::of(&rows(&reads, format), 0).is_none(), "{format}");
        }
        let mut incomplete = rows(&reads, "X");
        incomplete.rows.attrs_complete = vec![false].into();
        assert!(Row::of(&incomplete, 0).is_none());
        let mut unstated = rows(&reads, "X");
        unstated.rows.mtime_ns = ints(vec![None]);
        assert!(Row::of(&unstated, 0).is_none());
    }
}
