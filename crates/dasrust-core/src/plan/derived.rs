//! A plan's outputs as a relation (`planned._output_records` through an
//! index): each output row's coordinates restated from its envelopes, a
//! definition's identity kept only where it still describes the values,
//! and the rows sourced as `plan://<token>/<output>`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::types::UInt8Type;
use arrow_array::{Array, BooleanArray, Int64Array, PrimitiveArray, StringArray, UInt32Array};

use crate::catalog::replay::known;
use crate::catalog::replay::loaded::Cut;
use crate::coords::float_grid::FloatTerms;
use crate::coords::request::{Summary, summary_coord};
use crate::coords::run::Run;
use crate::plan::along::counted_on;
use crate::plan::output::{Conflict, Member, Mode, Output, Plan, Stretch};
use crate::relation::defs::{Bound, Def, Defs, Terms};
use crate::relation::side::Side;
use crate::relation::{CoordCol, Family, Relation, Resolver, Rows, strings};
use crate::values::DType;
use crate::values::ids::digest;

/// The scheme of a plan's output rows' source paths.
pub const SCHEME: &str = "plan://";

/// An output coordinate as a plan states it.
#[derive(Clone, Debug)]
pub struct Stated {
    pub family: Family,
    /// The dtype the members store it in, where they state a numeric one.
    pub dtype: Option<Arc<str>>,
    pub units: Option<Arc<str>>,
    pub lo: Option<Bound>,
    pub hi: Option<Bound>,
    pub step: Option<Bound>,
    /// A kept identity: the members' `fp:` definition key.
    pub key: Option<Arc<str>>,
    /// An exact grid's `(num, den, phase, len)`, kept with the identity,
    /// or the plan's own on its dimension, which states no key.
    pub grid: Option<Terms>,
    /// A float grid's terms and length, of which it states the part from
    /// `lo` to `hi`, whatever its identity.
    pub float: Option<(FloatTerms, i64)>,
}

/// The dtype a derived row records: its numeric stored dtype, else
/// float64; times in nanoseconds (`_numeric_dtype_str`).
fn recorded_dtype(s: &Stated) -> Arc<str> {
    match s.family {
        Family::Time => Arc::from("datetime64[ns]"),
        Family::Dur => Arc::from("timedelta64[ns]"),
        Family::Str => Arc::from("str"),
        Family::Num => match s.dtype.as_deref().and_then(DType::named) {
            Some(d) if d.is_int() || d.is_float() => s.dtype.clone().expect("named"),
            _ => Arc::from("float64"),
        },
    }
}

impl Stated {
    /// The definition the output's index row would hold for it.
    pub fn def(&self) -> Def {
        self.def_of(true)
    }

    /// `def`, a range stating its identity where `identified`, which a
    /// window of a lone member's rider does not: its step restates the
    /// grid, not the values the member's identity describes.
    pub fn def_of(&self, identified: bool) -> Def {
        let dtype = recorded_dtype(self);
        let named = DType::named(&dtype);
        // a zero step between different ends is not a range; between
        // equal ones it is the one sample they name
        let one = self.lo == self.hi;
        let step = self.step.clone().filter(|b| match b {
            Bound::Num(x) => !x.is_nan() && (*x != 0.0 || one),
            Bound::Ticks(x) => *x != 0 || one,
            Bound::Str(_) => false,
        });
        // a range rebuilds every value
        let len = match (&self.lo, &self.hi, &step) {
            (Some(Bound::Num(a)), Some(Bound::Num(b)), Some(Bound::Num(s))) => {
                let span = if *s == 0.0 { 0.0 } else { (b - a) / s };
                Some(span.abs().round_ties_even() as i64 + 1)
            }
            (Some(Bound::Ticks(a)), Some(Bound::Ticks(b)), Some(Bound::Ticks(s))) => {
                let span = if *s == 0 {
                    0.0
                } else {
                    ((b - a) as f64) / (*s as f64)
                };
                Some(span.abs().round_ties_even() as i64 + 1)
            }
            _ => None,
        };
        let data_id = self
            .key
            .as_deref()
            .and_then(|k| k.strip_prefix("fp:"))
            .map(String::from);
        // the grid is the source's, gone with its identity, but for the
        // samples left of it and the plan's own on its dimension, stated
        // without one (`_coord_record_from_row`)
        let held = data_id.is_some() || self.key.is_none();
        let grid = self.grid.filter(|_| held);
        let float = match (&self.float, &self.lo, &self.hi, &named) {
            (Some((terms, count)), Some(Bound::Num(lo)), Some(Bound::Num(hi)), Some(dtype)) => {
                match data_id.is_some() && dtype.is_float() {
                    true => self.float, // its identity is of the whole of it
                    false => terms.between(*count, (*lo, *hi), dtype),
                }
            }
            _ => None,
        };
        let len = grid.map(|g| g.count).or(float.map(|f| f.1)).or(len);
        let range_like = step.is_some();
        let data_id = data_id.or_else(|| {
            if !(range_like && identified) {
                return None;
            }
            let summary = Summary {
                range_like,
                min: self
                    .lo
                    .as_ref()?
                    .number(self.family, named.as_ref(), false)?,
                max: self
                    .hi
                    .as_ref()?
                    .number(self.family, named.as_ref(), false)?,
                // an integer coordinate's step stays a float
                step: step.as_ref().and_then(|s| {
                    let named = named.as_ref().filter(|d| !matches!(d, DType::Int(_)));
                    s.number(self.family, named, true)
                }),
                dtype: named.clone(),
                len: len.map(|x| x as usize),
                terms: grid.map(|g| (g.num.into(), Some(g.den.into()), Some(g.phase.into()))),
                float: float.map(|f| f.0),
                units: self.units.clone(),
            };
            summary_coord(&summary).ok()?.data_id().ok()
        });
        // an integer coordinate's envelope is its dtype's, cut toward zero
        // (`CoordSummary`)
        let integral = |b: &Option<Bound>| match b {
            Some(Bound::Num(x)) if named.as_ref().is_some_and(DType::is_int) => {
                Some(Bound::Num(x.trunc()))
            }
            other => other.clone(),
        };
        let (lo, hi) = (integral(&self.lo), integral(&self.hi));
        let key = match &data_id {
            Some(id) => format!("fp:{id}"),
            None => {
                let mut text = format!(
                    "{:?}",
                    (&dtype, &self.units, &lo, &hi, &step, len, self.family)
                );
                text.extend(float.map(|f| format!("{f:?}")));
                format!("sum:{}", digest(&[text.as_bytes()]))
            }
        };
        Def {
            key: Arc::from(key),
            family: self.family,
            dtype: Some(dtype),
            len,
            units: self.units.clone(),
            exact: range_like,
            min: lo,
            max: hi,
            step,
            terms: grid.map(|g| (g.num, g.den, g.phase)),
            float: float.map(|f| f.0),
            direction: None,
            run_count: None,
            runs: vec![],
        }
    }
}

/// Where a plan's rows find the runs their coordinates hold
/// (`_with_parent_runs`): the relation holding them and, per planned row,
/// its row there; a re-plan's members find them in the outputs they were
/// members of.
pub struct Parents<'a> {
    pub rel: &'a Relation,
    pub rows: Vec<Option<usize>>,
}

impl Parents<'_> {
    /// A definition an output states off the plan's dimension, given the
    /// runs its members' coordinate holds in their parent: an output of
    /// one parent row, or one whose coordinate kept its identity, holds
    /// the first's runs.
    fn carried(
        &self,
        def: Def,
        name: &str,
        dims: &str,
        plan_dim: &str,
        ids: &[Option<usize>],
    ) -> Def {
        let several = ids.len() > 1 && !def.key.starts_with("fp:");
        let Some(Some(first)) = ids.first() else {
            return def;
        };
        if several || dims.split(',').any(|d| d == plan_dim) {
            return def;
        }
        let held = self.rel.coords_named(name).find(|c| c.held(*first));
        let Some(parent) = held.map(|c| self.rel.defs.get(c.def.value(*first))) else {
            return def;
        };
        if parent.run_count.unwrap_or(1) < 2
            || (parent.family, &parent.units) != (def.family, &def.units)
        {
            return def;
        }
        in_runs(def, parent)
    }
}

/// `def` holding the runs of `parent`, whose labels it states the ends of.
fn in_runs(def: Def, parent: &Def) -> Def {
    Def {
        step: parent.step.clone(),
        run_count: parent.run_count,
        runs: parent.runs.clone(),
        ..def
    }
}

/// Whether an output which states `def` of the coordinate `name` holds every
/// label this has between its ends: each of its members, `rows` of `rel`,
/// does so, and its step isn't rounded off their grid.
fn complete(rel: &Relation, name: &str, def: &Def, mut rows: impl Iterator<Item = usize>) -> bool {
    let rounded = |g: Terms| def.terms.is_none() && g.den > 1;
    let held = |i: usize| rel.coords_named(name).find(|c| c.held(i));
    let whole =
        |c: &CoordCol, i| c.complete.value(i) && !counted_on(rel, c, i).is_some_and(rounded);
    rows.all(|i| held(i).is_none_or(|c| whole(c, i)))
}

/// The exact grid row `i` states of the coordinate in a column: its
/// source's, or where that is `stale` that of the samples a selection left,
/// if the row tells its labels (`_with_exact_grids`).
fn exact(rel: &Relation, column: usize, i: usize, stale: bool) -> Option<Terms> {
    if !stale {
        return rel.defs.get(rel.coords[column].def.value(i)).grid();
    }
    let coord = known(rel, column, i)?;
    match coord.runs() {
        [Run::Exact(g)] => Some(Terms::of(g, coord.len().ok()? as i64)),
        _ => None,
    }
}

/// The rows of a relation restated as a plan's identity outputs (dascore's
/// `_materialize_lossy`): each presented row one output, its envelopes its
/// own as the frame shows them (a family the frame does not show states
/// none), its definitions' identities dropped on the dimensions `trimmed`.
/// `cands` are the rows the frame's families are decided on; `snapped`
/// gives rows the definitions of coordinates read as they load, and `cut`
/// the rows of which every coordinate cut along some of the dimensions is
/// among those: the others hold all their sources do there.
pub fn identity(
    rel: &Relation,
    cands: &Relation,
    trimmed: &HashSet<String>,
    token: &str,
    snapped: &HashMap<(usize, Arc<str>), Def>,
    cut: &Cut,
) -> Relation {
    let n = rel.len();
    let mut defs = Defs::default();
    let mut coords: Vec<CoordCol> = vec![];
    for (column, c) in rel.coords.iter().enumerate() {
        let shown = cands.shown(&c.name).contains(&c.family);
        let unknown = rel.unknown(&c.name);
        let mut codes: Vec<Option<u32>> = vec![None; n];
        let mut bare: Vec<Option<u32>> = vec![None; n];
        // read definitions of another kind than the column's
        let mut read: Vec<(usize, &Def)> = vec![];
        for i in (0..n).filter(|&i| c.held(i)) {
            if let Some(def) = snapped.get(&(i, c.name.clone())) {
                match def.family == c.family {
                    true => codes[i] = Some(defs.code(def.clone())),
                    false => read.push((i, def)),
                }
                continue;
            }
            let def = rel.defs.get(c.def.value(i));
            let dims = if c.dims.is_valid(i) {
                c.dims.value(i)
            } else {
                ""
            };
            let whole = cut.get(dims).is_some_and(|rows| !rows.contains(&i));
            let stale = !whole && dims.split(',').any(|d| trimmed.contains(d));
            let key = (!stale).then(|| def.key.clone());
            let units = c.units.is_valid(i).then(|| Arc::from(c.units.value(i)));
            // a coordinate without values, or one a selection emptied:
            // its identity and units only where it has a value identity;
            // a rider of unknown range stays held
            if !shown || (c.lo.get(i).is_none() && c.hi.get(i).is_none()) {
                let def = match unknown[i] {
                    true => Some(Stated::held(None, units)),
                    false => Stated::bare(key, units),
                };
                if let Some(def) = def {
                    bare[i] = Some(defs.code(def));
                }
                continue;
            }
            // a coordinate off the row's dimensions, on one a selection
            // trims, keeps its step but for a fractional grid's, and no
            // identity (`_aux_coord_info`)
            let rides = rel.rows.dims.is_valid(i)
                && !rel.rows.dims.value(i).split(',').any(|d| d == &*c.name);
            let fractional = def.grid().is_some_and(|g| g.den > 1);
            let stated = Stated {
                family: c.family,
                dtype: c.dtype.is_valid(i).then(|| Arc::from(c.dtype.value(i))),
                units,
                lo: c.lo.get(i),
                hi: c.hi.get(i),
                step: c.step.get(i).filter(|_| !(rides && stale && fractional)),
                key,
                grid: (!(rides && stale))
                    .then(|| exact(rel, column, i, stale))
                    .flatten(),
                float: def.float.zip(def.len),
            };
            let stated = stated.def_of(!(rides && stale));
            codes[i] = Some(defs.code(match def.run_count.unwrap_or(1) > 1 {
                true => in_runs(stated, def),
                false => stated,
            }));
        }
        if codes.iter().any(Option::is_some) {
            let mut out = c.clone();
            // a coordinate read as it loads states its own dtype
            let read = |i: usize| snapped.get(&(i, c.name.clone()))?.dtype.clone();
            let stated = |(i, x): (usize, Option<&str>)| read(i).or(x.map(Arc::from));
            out.dtype = strings(c.dtype.iter().enumerate().map(stated));
            out.def = UInt32Array::from(codes);
            coords.push(out);
        }
        if bare.iter().any(Option::is_some) {
            let mut out = c.clone();
            out.family = Family::Num;
            out.def = UInt32Array::from(bare);
            out.dtype = StringArray::from(vec![Some("float64"); n]);
            coords.push(out);
        }
        let kinds: Vec<Family> = distinct_families(read.iter().map(|(_, d)| d.family));
        for family in kinds {
            let (mut def, mut dtype) = (vec![None; n], vec![None; n]);
            for &(i, d) in read.iter().filter(|(_, d)| d.family == family) {
                def[i] = Some(defs.code(d.clone()));
                dtype[i] = d.dtype.clone();
            }
            let mut out = c.clone();
            out.family = family;
            out.def = UInt32Array::from(def);
            out.dtype = strings(dtype);
            coords.push(out);
        }
    }
    // a name's columns of one family become one
    coords = merge_families(coords);
    let defs = Arc::new(defs);
    let coords = coords
        .into_iter()
        .map(|c| {
            let def = c.def.clone();
            let mut out = CoordCol::of_defs(
                c.name.clone(),
                c.family,
                def.iter().collect(),
                c.dims.iter().map(|x| x.map(Arc::from)).collect(),
                c.dtype.iter().map(|x| x.map(Arc::from)).collect(),
                &defs,
            );
            // the stored dtype each row states stays the members'
            out.dtype = c.dtype.clone();
            let def = |i: usize| defs.get(out.def.value(i));
            let holed = |&i: &usize| c.held(i) && !complete(rel, &c.name, def(i), [i].into_iter());
            out.incomplete(&(0..n).filter(holed).collect::<Vec<_>>());
            out
        })
        .collect();
    let paths: Vec<String> = (0..n).map(|k| format!("{SCHEME}{token}/{k}")).collect();
    let keys: Vec<String> = (0..n).map(|k| k.to_string()).collect();
    let sizes: Vec<Option<i64>> = (0..n)
        .map(|i| {
            let r = &rel.rows;
            (r.data_size.is_valid(i) && !r.forgot.value(i)).then(|| r.data_size.value(i))
        })
        .collect();
    let rows = Rows {
        patch_row: Int64Array::from_iter_values(1..=n as i64),
        resolver: PrimitiveArray::<UInt8Type>::from(vec![Resolver::Plan as u8; n]),
        ordinal: Int64Array::from_iter_values(0..n as i64),
        source_path: StringArray::from_iter_values(paths.iter()),
        source_format: StringArray::from(vec!["plan"; n]),
        source_version: StringArray::from(vec![""; n]),
        source_patch_key: StringArray::from_iter_values(keys.iter()),
        mtime_ns: Int64Array::from(vec![None; n]),
        size_bytes: Int64Array::from(vec![None; n]),
        dims: rel.rows.dims.clone(),
        dtype: rel.rows.dtype.clone(),
        data_size: Int64Array::from(sizes),
        modified: BooleanArray::from(vec![false; n]),
        forgot: BooleanArray::from(vec![false; n]),
        emptied: BooleanArray::from(vec![false; n]),
        attrs_complete: BooleanArray::from(vec![false; n]),
    };
    // a plan's outputs state no lineage of their own, nor an attr of a kind
    // no row holds a value of, as their records skip missing values
    let held: Vec<crate::relation::AttrCol> = rel
        .attrs
        .iter()
        .filter(|a| !matches!(&*a.name, "origin_id" | "data_id"))
        .filter(|a| (0..a.values_len()).any(|i| a.values.is_valid(i)))
        .cloned()
        .collect();
    let attrs = first_seen(held, &rel.attrs);
    Relation {
        rows,
        coords,
        attrs,
        defs,
        side: Arc::new(Side::default()),
    }
}

impl Stated {
    /// The definition of a coordinate the members hold without values
    /// that can be stated: its identity where it has one, its units.
    pub fn held(key: Option<Arc<str>>, units: Option<Arc<str>>) -> Def {
        Stated::bare(key, units.clone()).unwrap_or_else(|| {
            let text = format!("{:?}", ("float64", &units));
            Def {
                key: Arc::from(format!("sum:{}", digest(&[text.as_bytes()]))),
                family: Family::Num,
                dtype: Some(Arc::from("float64")),
                len: None,
                units,
                exact: false,
                min: None,
                max: None,
                step: None,
                terms: None,
                float: None,
                direction: None,
                run_count: None,
                runs: vec![],
            }
        })
    }

    /// The definition of a coordinate the rows hold without values, which
    /// only a value identity states.
    fn bare(key: Option<Arc<str>>, units: Option<Arc<str>>) -> Option<Def> {
        // a join's digest identifies as a value identity does
        let key = match key {
            Some(k) if k.starts_with("cat:") => Arc::from(format!("fp:{}", &k[4..])),
            Some(k) if k.starts_with("fp:") => k,
            _ => return None,
        };
        Some(Def {
            key,
            family: Family::Num,
            dtype: Some(Arc::from("float64")),
            len: None,
            units,
            exact: false,
            min: None,
            max: None,
            step: None,
            terms: None,
            float: None,
            direction: None,
            run_count: None,
            runs: vec![],
        })
    }
}

/// The families met, in order of first meeting.
fn distinct_families(families: impl Iterator<Item = Family>) -> Vec<Family> {
    let mut out = vec![];
    for f in families {
        if !out.contains(&f) {
            out.push(f);
        }
    }
    out
}

/// Columns of one name and family joined, each row held by one of them.
fn merge_families(cols: Vec<CoordCol>) -> Vec<CoordCol> {
    let mut out: Vec<CoordCol> = vec![];
    for c in cols {
        match out
            .iter_mut()
            .find(|x| x.name == c.name && x.family == c.family)
        {
            Some(x) => {
                let def: Vec<Option<u32>> = (0..c.def.len())
                    .map(|i| {
                        if c.held(i) {
                            Some(c.def.value(i))
                        } else {
                            x.def.iter().nth(i).flatten()
                        }
                    })
                    .collect();
                let dims: Vec<Option<String>> = (0..c.def.len())
                    .map(|i| {
                        let pick = if c.held(i) { &c.dims } else { &x.dims };
                        pick.is_valid(i).then(|| pick.value(i).to_string())
                    })
                    .collect();
                let dtype: Vec<Option<String>> = (0..c.def.len())
                    .map(|i| {
                        let pick = if c.held(i) { &c.dtype } else { &x.dtype };
                        pick.is_valid(i).then(|| pick.value(i).to_string())
                    })
                    .collect();
                x.def = UInt32Array::from(def);
                x.dims = StringArray::from(dims);
                x.dtype = StringArray::from(dtype);
            }
            None => out.push(c),
        }
    }
    out
}

/// Attr columns in the order an index of the rows' records adds them:
/// each row's attrs in the frame's order, a name's kinds one frame column,
/// so a column comes in at the first row holding it.
/// `frame` holds the attr columns the frame's names are ordered by.
fn first_seen(
    cols: Vec<crate::relation::AttrCol>,
    frame: &[crate::relation::AttrCol],
) -> Vec<crate::relation::AttrCol> {
    let mut names: Vec<Arc<str>> = vec![];
    for c in frame {
        if !names.contains(&c.name) {
            names.push(c.name.clone());
        }
    }
    let first = |c: &crate::relation::AttrCol| {
        (0..c.values_len())
            .find(|&i| c.values.is_valid(i))
            .unwrap_or(usize::MAX)
    };
    let mut keyed: Vec<(usize, usize, usize, crate::relation::AttrCol)> = cols
        .into_iter()
        .enumerate()
        .map(|(k, c)| {
            let name = names.iter().position(|n| *n == c.name).expect("listed");
            (first(&c), name, k, c)
        })
        .collect();
    keyed.sort_by_key(|(row, name, k, _)| (*row, *name, *k));
    keyed.into_iter().map(|(_, _, _, c)| c).collect()
}

/// One output row as a plan states it, for restating as a relation row.
pub struct Row<'a> {
    pub id: i64,
    /// The relation row its other dimensions and attrs are carried from.
    pub first: usize,
    pub dims: Option<Arc<str>>,
    /// The planned dimension's definition, where the output holds it.
    pub planned: Option<Def>,
    /// Which policed columns it carries.
    pub carried: &'a [bool],
    pub dtype: Arc<str>,
    pub size: Option<i64>,
}

/// A plan's outputs as a relation (`_output_records`): each output's
/// planned dimension restated from its envelope and grid, a new one by its
/// length alone, one without values by the identity its members share; its
/// other dimensions and attrs carried from its partition's first row. A
/// concatenation's rider whose step passes an i64 is refused, as dascore's
/// plan refuses it.
pub fn outputs(
    (rel, parents): (&Relation, &Parents<'_>),
    plan: &Plan,
    name: &str,
    trimmed: &HashSet<String>,
    ranged: Option<&[bool]>,
    token: &str,
    conflict: Conflict,
) -> crate::error::Result<Relation> {
    let concat = plan.mode == Mode::Concat;
    let members = plan.grouped();
    let d = &rel.rows.dims;
    let rows: Vec<Row<'_>> = plan
        .outputs
        .iter()
        .zip(&members)
        .map(|(o, held)| {
            let dims = d.is_valid(o.first).then(|| d.value(o.first));
            // a new dimension follows its members' own
            let dims = dims.map(|d| match o.new_dim {
                true => {
                    let mut parts: Vec<&str> = d.split(',').filter(|x| !x.is_empty()).collect();
                    parts.push(name);
                    Arc::from(parts.join(","))
                }
                false => Arc::from(d),
            });
            Row {
                id: o.id,
                first: o.first,
                dims,
                planned: planned(o, held.len(), trimmed.contains(name)),
                carried: &o.carried,
                dtype: o.dtype.clone(),
                size: o.size,
            }
        })
        .collect();
    // a concatenation's member whose row a selection or an earlier plan cut
    // reads its riders as cut
    let read = |m: &Member| {
        let modified = m.modified || (concat && rel.rows.modified.value(m.row));
        fed_of(rel, m, modified, ranged)
    };
    // the member an output loads first leads: a descending one's top
    let fed = (members.iter().zip(&plan.outputs))
        .map(|(held, o)| {
            let mut fed: Vec<_> = held.iter().map(|m| read(m)).collect();
            if fed.last().is_some_and(|m| m.row == o.first) {
                fed.reverse();
            }
            fed
        })
        .collect();
    // the first data units any member states, which loading converts the
    // others to: a concatenation's, and a chunk's under a policy which does
    // not raise (`_carried_columns`)
    let data_units = (concat || conflict != Conflict::Raise).then(|| {
        let units = crate::plan::cells::values(rel, "data_units", false);
        let first = |held: &Vec<&Member>| {
            held.iter().find_map(|m| match &units[m.row] {
                crate::plan::cells::Key::Str(s) => Some(s.clone()),
                _ => None,
            })
        };
        members.iter().map(first).collect::<Vec<_>>()
    });
    let joined = Joined {
        fed,
        concat,
        conflict,
        data_units: data_units.filter(|u| u.iter().any(Option::is_some)),
        parents,
        filled: plan.fill.then(|| fill_held(plan)),
    };
    match restate(rel, &plan.policed, &rows, name, trimmed, token, joined) {
        (out, None) => Ok(out),
        (_, Some(refused)) => Err(refused),
    }
}

/// The definition an output of `members` members states its planned
/// dimension by. One of no labels is told by its identity alone, which a
/// selection along the dimension takes (`stale_def_keys`).
fn planned(o: &Output, members: usize, trimmed: bool) -> Option<Def> {
    if trimmed && (o.lo.is_none() || o.hi.is_none()) {
        return None;
    }
    if o.new_dim {
        let blank = crate::coords::build::from_shape(
            vec![members],
            crate::coords::build::Range::default(),
            None,
            None,
        );
        let key = blank
            .ok()
            .and_then(|c| c.data_id().ok())
            .map(|id| Arc::from(format!("fp:{id}")));
        return Stated::bare(key, None);
    }
    let (Some(lo), Some(hi)) = (&o.lo, &o.hi) else {
        return Stated::bare(o.key.clone(), o.units.clone());
    };
    let stated = Stated {
        family: o.family,
        dtype: o.coord_dtype.clone(),
        units: o.units.clone(),
        lo: Some(lo.clone()),
        hi: Some(hi.clone()),
        step: o.step.clone(),
        key: None,
        grid: o.grid.filter(|g| grid_fits(g, lo, hi)),
        float: o.float,
    };
    let mut def = stated.def();
    if !o.runs.is_empty() {
        def.exact = false;
        def.step = None;
        def.terms = None;
        def.run_count = Some(o.runs.len() as i64);
        def.runs = o.runs.clone();
        def.key = Arc::from(format!(
            "sum:{}",
            digest(&[format!("{:?}", (&def.min, &def.max, &def.runs, &def.units)).as_bytes()])
        ));
    }
    Some(def)
}

/// Each output of a fill: the samples its members hold (none in a gap),
/// and its size, its slice of the stretch's grid (`_fill_held`).
fn fill_held(plan: &Plan) -> Vec<(f64, f64)> {
    let at: HashMap<i64, usize> = plan
        .outputs
        .iter()
        .enumerate()
        .map(|(j, o)| (o.id, j))
        .collect();
    // ticks are subtracted as integers, which a float of a time rounds
    let span = |lo: &Bound, hi: &Bound| match (lo, hi) {
        (Bound::Ticks(a), Bound::Ticks(b)) => (*b as i128 - *a as i128) as f64,
        (Bound::Num(a), Bound::Num(b)) => b - a,
        _ => f64::NAN,
    };
    let num = |b: &Bound| match b {
        Bound::Ticks(t) => *t as f64,
        Bound::Num(x) => *x,
        Bound::Str(_) => f64::NAN,
    };

    let mut out: Vec<(f64, f64)> = plan
        .outputs
        .iter()
        .map(|o| match &o.stretch {
            Some(Stretch::Exact { size, .. } | Stretch::Float { size, .. }) => (0.0, *size as f64),
            _ => (0.0, f64::NAN),
        })
        .collect();
    for m in &plan.members {
        let j = at[&m.output];
        let o = &plan.outputs[j];
        use super::concat::{max_bound, min_bound};
        let (Some(lo), Some(hi)) = (&o.lo, &o.hi) else {
            continue;
        };
        let (low, high) = (max_bound(&m.lo, lo), min_bound(&m.hi, hi));
        let step = m.step.as_ref().map_or(f64::NAN, |s| num(s).abs());
        let width = span(&low, &high);
        if width >= 0.0 {
            // one sample is held whatever its step, which it may not state
            let steps = if width == 0.0 { 0.0 } else { width / step };
            out[j].0 += steps.round_ties_even() + 1.0;
        }
    }
    out
}

/// A member as the description of its output reads it. One an earlier
/// plan cut from its source, where its row keeps the source's range,
/// states its riders whole, so its window cuts them from that range
/// (`_trim_to_member_windows`).
fn fed_of(
    rel: &Relation,
    m: &Member,
    modified: bool,
    ranged: Option<&[bool]>,
) -> crate::plan::auxiliary::Fed {
    let ranged = ranged.is_some_and(|r| r[m.row]) && rel.rows.modified.value(m.row);
    crate::plan::auxiliary::Fed {
        row: m.row,
        window: (m.modified || ranged).then(|| (m.lo.clone(), m.hi.clone())),
        units: m.units.clone(),
        modified,
        ranged,
    }
}

/// How a plan joined its members, for describing what they hold off
/// their dimensions.
struct Joined<'a> {
    /// Each output's members.
    fed: Vec<Vec<crate::plan::auxiliary::Fed>>,
    concat: bool,
    conflict: Conflict,
    /// Each output's data units, where the plan restates them.
    data_units: Option<Vec<Option<Arc<str>>>>,
    parents: &'a Parents<'a>,
    /// A fill's outputs' held samples and sizes (`fill_held`).
    filled: Option<Vec<(f64, f64)>>,
}

/// Output rows as a relation: the planned dimension's definitions given,
/// the others and the attrs carried from each row's first relation row,
/// the coordinates off their dimensions described from their members;
/// beside it, a rider's refusal (`aux`).
fn restate(
    rel: &Relation,
    policed: &[String],
    rows: &[Row<'_>],
    name: &str,
    trimmed: &HashSet<String>,
    token: &str,
    joined: Joined<'_>,
) -> (Relation, Option<crate::error::Error>) {
    use crate::relation::{AttrCol, AttrValues};
    let n = rows.len();
    // each output's members' parent rows, in member order
    let ids: Vec<Vec<Option<usize>>> = joined
        .fed
        .iter()
        .map(|fed| {
            let mut seen = HashSet::new();
            fed.iter()
                .map(|f| joined.parents.rows[f.row])
                .filter(|id| seen.insert(*id))
                .collect()
        })
        .collect();
    let mut defs = Defs::default();
    // per coordinate name and family: each output's definition, dims, dtype
    type Fill = (
        Vec<Option<u32>>,
        Vec<Option<Arc<str>>>,
        Vec<Option<Arc<str>>>,
    );
    let mut fills: Vec<((Arc<str>, Family), Fill)> = vec![];
    let mut put =
        |key: (Arc<str>, Family), j: usize, code: u32, dims: Arc<str>, dtype: Option<Arc<str>>| {
            let at = match fills.iter().position(|(k, _)| *k == key) {
                Some(p) => p,
                None => {
                    fills.push((key, (vec![None; n], vec![None; n], vec![None; n])));
                    fills.len() - 1
                }
            };
            let f = &mut fills[at].1;
            f.0[j] = Some(code);
            f.1[j] = Some(dims);
            f.2[j] = dtype;
        };
    let carried = |o: &Row<'_>, column: &str| {
        policed
            .iter()
            .position(|c| c == column)
            .is_some_and(|c| o.carried[c])
    };
    for (j, o) in rows.iter().enumerate() {
        let i = o.first;
        let dims = o.dims.as_deref().unwrap_or("");
        for dim in dims.split(',').filter(|d| !d.is_empty()) {
            if dim == name {
                if let Some(def) = &o.planned {
                    let dtype = def.dtype.clone();
                    let family = def.family;
                    put(
                        (Arc::from(name), family),
                        j,
                        defs.code(def.clone()),
                        Arc::from(name),
                        dtype,
                    );
                }
                continue;
            }
            let shown = rel.shown(dim);
            let held = |c: &CoordCol| &*c.name == dim && c.held(i);
            let Some(column) = rel.coords.iter().position(held) else {
                continue;
            };
            let c = &rel.coords[column];
            let def = rel.defs.get(c.def.value(i));
            let cdims = if c.dims.is_valid(i) {
                c.dims.value(i)
            } else {
                dim
            };
            let stale = cdims.split(',').any(|d| trimmed.contains(d));
            if !shown.contains(&c.family) {
                let units = c.units.is_valid(i).then(|| Arc::from(c.units.value(i)));
                if let Some(bare) = Stated::bare((!stale).then(|| def.key.clone()), units) {
                    let dtype = Some(Arc::from("float64"));
                    put(
                        (c.name.clone(), Family::Num),
                        j,
                        defs.code(bare),
                        Arc::from(cdims),
                        dtype,
                    );
                }
                continue;
            }
            let keep = |e: &str| carried(o, &format!("{dim}{e}"));
            let stated = Stated {
                family: c.family,
                dtype: c.dtype.is_valid(i).then(|| Arc::from(c.dtype.value(i))),
                units: c.units.is_valid(i).then(|| Arc::from(c.units.value(i))),
                lo: keep("_min").then(|| c.lo.get(i)).flatten(),
                hi: keep("_max").then(|| c.hi.get(i)).flatten(),
                step: keep("_step").then(|| c.step.get(i)).flatten(),
                key: (!stale).then(|| def.key.clone()),
                grid: exact(rel, column, i, stale),
                float: def.float.zip(def.len),
            };
            if stated.lo.is_none() && stated.hi.is_none() {
                // no values stated: its identity alone, where it has one
                if let Some(bare) = Stated::bare(stated.key, stated.units) {
                    let dtype = Some(Arc::from("float64"));
                    let code = defs.code(bare);
                    put(
                        (c.name.clone(), Family::Num),
                        j,
                        code,
                        Arc::from(cdims),
                        dtype,
                    );
                }
                continue;
            }
            let def = joined
                .parents
                .carried(stated.def(), dim, cdims, name, &ids[j]);
            let code = defs.code(def);
            let dtype = c.dtype.is_valid(i).then(|| Arc::from(c.dtype.value(i)));
            put((c.name.clone(), c.family), j, code, Arc::from(cdims), dtype);
        }
    }
    let outputs: Vec<(Option<Arc<str>>, Vec<crate::plan::auxiliary::Fed>)> = rows
        .iter()
        .map(|o| o.dims.clone())
        .zip(joined.fed)
        .collect();
    let (held, refused) = crate::plan::auxiliary::aux(
        rel,
        &outputs,
        name,
        trimmed,
        (joined.concat, joined.conflict),
        joined.filled.as_deref(),
    );
    for (j, held) in held.into_iter().enumerate() {
        for h in held {
            let dtype = h.def.dtype.clone();
            let def = joined
                .parents
                .carried(h.def, &h.name, &h.dims, name, &ids[j]);
            let code = defs.code(def);
            put((h.name, h.family), j, code, h.dims, dtype);
        }
    }
    let defs = Arc::new(defs);
    fills.sort_by(|a, b| a.0.cmp(&b.0));
    let coords = fills
        .into_iter()
        .map(|((cname, fam), (def, dims, dtype))| {
            let mut col = CoordCol::of_defs(cname, fam, def, dims, dtype.clone(), &defs);
            col.dtype = StringArray::from(dtype.iter().map(|d| d.as_deref()).collect::<Vec<_>>());
            let members = |j: usize| outputs[j].1.iter().map(|m| m.row);
            let def = |j: usize| defs.get(col.def.value(j));
            let holed = |&j: &usize| col.held(j) && !complete(rel, &col.name, def(j), members(j));
            col.incomplete(&(0..n).filter(holed).collect::<Vec<_>>());
            col
        })
        .collect();
    // the attrs each output carries, from its first row
    let mut attrs: Vec<AttrCol> = vec![];
    let firsts = UInt32Array::from_iter_values(rows.iter().map(|o| o.first as u32));
    for a in rel
        .attrs
        .iter()
        .filter(|a| !matches!(&*a.name, "origin_id" | "data_id"))
    {
        let held: Vec<bool> = rows
            .iter()
            .map(|o| carried(o, &a.name) && a.values.is_valid(o.first))
            .collect();
        if !held.iter().any(|&x| x) {
            continue;
        }
        let picked = a.take(&firsts);
        let values = match picked.values {
            AttrValues::Num(v) => {
                AttrValues::Num((0..n).map(|k| held[k].then(|| v.value(k))).collect())
            }
            AttrValues::Str(v) => AttrValues::Str(
                (0..n)
                    .map(|k| held[k].then(|| v.value(k).to_string()))
                    .collect(),
            ),
            AttrValues::Bool(v) => {
                AttrValues::Bool((0..n).map(|k| held[k].then(|| v.value(k))).collect())
            }
            AttrValues::Ticks(v) => {
                AttrValues::Ticks((0..n).map(|k| held[k].then(|| v.value(k))).collect())
            }
        };
        attrs.push(AttrCol { values, ..picked });
    }
    if let Some(units) = joined.data_units {
        // members convert to the first data units any states, which the
        // row states too
        attrs.retain(|a| &*a.name != "data_units");
        attrs.push(AttrCol {
            name: Arc::from("data_units"),
            kind: crate::relation::Kind::Str,
            units: None,
            values: AttrValues::Str(units.iter().map(|x| x.as_deref()).collect()),
        });
    }
    let attrs = first_seen(attrs, &rel.attrs);
    let paths: Vec<String> = rows
        .iter()
        .map(|o| format!("{SCHEME}{token}/{}", o.id))
        .collect();
    let keys: Vec<String> = rows.iter().map(|o| o.id.to_string()).collect();
    let rows_out = Rows {
        patch_row: Int64Array::from_iter_values(1..=n as i64),
        resolver: PrimitiveArray::<UInt8Type>::from(vec![Resolver::Plan as u8; n]),
        ordinal: Int64Array::from_iter_values(0..n as i64),
        source_path: StringArray::from_iter_values(paths.iter()),
        source_format: StringArray::from(vec!["plan"; n]),
        source_version: StringArray::from(vec![""; n]),
        source_patch_key: StringArray::from_iter_values(keys.iter()),
        mtime_ns: Int64Array::from(vec![None; n]),
        size_bytes: Int64Array::from(vec![None; n]),
        dims: StringArray::from_iter(rows.iter().map(|o| o.dims.as_deref())),
        dtype: StringArray::from_iter_values(rows.iter().map(|o| o.dtype.to_string())),
        data_size: Int64Array::from(rows.iter().map(|o| o.size).collect::<Vec<_>>()),
        modified: BooleanArray::from(vec![false; n]),
        forgot: BooleanArray::from(vec![false; n]),
        emptied: BooleanArray::from(vec![false; n]),
        attrs_complete: BooleanArray::from(vec![false; n]),
    };
    let out = Relation {
        rows: rows_out,
        coords,
        attrs,
        defs,
        side: Arc::new(Side::default()),
    };
    (out, refused)
}

/// Whether an exact grid's first and last labels are the tick bounds given
/// (`grid_fits`): only times state one.
fn grid_fits(grid: &Terms, lo: &Bound, hi: &Bound) -> bool {
    let (Bound::Ticks(lo), Bound::Ticks(hi)) = (lo, hi) else {
        return false;
    };
    let Terms {
        num,
        den,
        phase,
        count,
    } = *grid;
    let (start, end) = if num < 0 { (*hi, *lo) } else { (*lo, *hi) };
    let step = (phase as i128 + (count as i128 - 1) * num as i128).div_euclid(den as i128);
    start as i128 + step == end as i128
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::output::tests::{member, output};
    use crate::relation::Bounds;
    use crate::relation::codec::tests::numeric;

    /// The dims of the one output a plan of `output` restates over a row
    /// along `x` whose dims are `dims`.
    fn dims_of(dims: Option<&str>, o: Output) -> Option<String> {
        let mut rel = numeric(&[(1, 0, &[("x", 0.0, 4.0, 1.0, 5)])]);
        rel.rows.dims = strings([dims]);
        let plan = Plan {
            mode: Mode::Concat,
            outputs: vec![o],
            members: vec![member(0, 0)],
            ..Default::default()
        };
        let parents = Parents {
            rel: &rel,
            rows: vec![Some(0)],
        };
        let none = HashSet::new();
        let out = outputs(
            (&rel, &parents),
            &plan,
            "time",
            &none,
            None,
            "t",
            Conflict::Raise,
        );
        let d = &out.unwrap().rows.dims;
        d.is_valid(0).then(|| d.value(0).to_string())
    }

    #[test]
    fn an_output_takes_its_first_rows_dims_and_a_new_dimension_after_them() {
        assert_eq!(dims_of(Some("x"), output(0, 0)).as_deref(), Some("x"));
        assert_eq!(dims_of(None, output(0, 0)), None);
        let new = Output {
            new_dim: true,
            ..output(0, 0)
        };
        assert_eq!(dims_of(Some("x"), new.clone()).as_deref(), Some("x,time"));
        assert_eq!(dims_of(None, new), None);
    }
    fn stated_range() -> Stated {
        Stated {
            family: Family::Num,
            dtype: Some(Arc::from("float64")),
            units: Some(Arc::from("m")),
            lo: Some(Bound::Num(1.5)),
            hi: Some(Bound::Num(7.5)),
            step: Some(Bound::Num(2.0)),
            key: None,
            grid: None,
            float: None,
        }
    }

    #[test]
    fn stated_ranges_keep_valid_steps_and_inclusive_lengths() {
        let stated = stated_range();
        let def = stated.def();
        assert_eq!(def.dtype.as_deref(), Some("float64"));
        assert_eq!(def.units.as_deref(), Some("m"));
        assert_eq!(def.len, Some(4));
        assert_eq!(def.min, Some(Bound::Num(1.5)));
        assert_eq!(def.max, Some(Bound::Num(7.5)));
        assert_eq!(def.step, Some(Bound::Num(2.0)));
        assert!(def.exact);
        assert!(def.key.starts_with("fp:"));
        assert!(stated.def_of(false).key.starts_with("sum:"));
        for step in [0.0, -0.0, f64::NAN] {
            let def = Stated {
                step: Some(Bound::Num(step)),
                ..stated.clone()
            }
            .def();
            assert_eq!(def.step, None);
            assert_eq!(def.len, None);
            assert!(!def.exact);
            assert!(def.key.starts_with("sum:"));
        }
        let descending = Stated {
            step: Some(Bound::Num(-2.0)),
            ..stated
        }
        .def();
        assert_eq!(descending.len, Some(4));
        assert_eq!(descending.step, Some(Bound::Num(-2.0)));
    }

    #[test]
    fn integer_envelopes_truncate_but_float_envelopes_keep_fractions() {
        for (dtype, lo, hi) in [
            ("int32", 1.0, 7.0),
            ("float32", 1.5, 7.5),
            ("object", 1.5, 7.5),
        ] {
            let stated = Stated {
                dtype: Some(Arc::from(dtype)),
                ..stated_range()
            };
            let def = stated.def();
            assert_eq!(def.min, Some(Bound::Num(lo)));
            assert_eq!(def.max, Some(Bound::Num(hi)));
            assert_eq!(
                def.dtype.as_deref(),
                Some(if dtype == "object" { "float64" } else { dtype })
            );
        }
        for (family, dtype) in [
            (Family::Time, "datetime64[ns]"),
            (Family::Dur, "timedelta64[ns]"),
            (Family::Str, "str"),
        ] {
            let stated = Stated {
                family,
                ..stated_range()
            };
            assert_eq!(&*recorded_dtype(&stated), dtype);
        }
    }

    #[test]
    fn an_exact_grid_needs_a_kept_identity_or_a_planned_dimension() {
        let grid = Terms {
            num: 7,
            den: 2,
            phase: 0,
            count: 4,
        };
        let stated = Stated {
            family: Family::Time,
            lo: Some(Bound::Ticks(0)),
            hi: Some(Bound::Ticks(10)),
            step: None,
            grid: Some(grid),
            units: Some(Arc::from("s")),
            ..stated_range()
        };
        for key in [None, Some(Arc::from("fp:source"))] {
            let def = Stated {
                key,
                ..stated.clone()
            }
            .def();
            assert_eq!(def.terms, Some((7, 2, 0)));
            assert_eq!(def.len, Some(4));
        }
        let def = Stated {
            key: Some(Arc::from("sum:source")),
            ..stated
        }
        .def();
        assert_eq!(def.terms, None);
        assert_eq!(def.len, None);
    }

    #[test]
    fn bare_coordinates_keep_only_value_and_concatenation_identities() {
        for (key, expected) in [
            ("fp:values", Some("fp:values")),
            ("cat:joined", Some("fp:joined")),
            ("sum:bounds", None),
        ] {
            let bare = Stated::bare(Some(Arc::from(key)), Some(Arc::from("m")));
            assert_eq!(bare.as_ref().map(|d| &*d.key), expected);
            if let Some(def) = bare {
                assert_eq!(def.dtype.as_deref(), Some("float64"));
                assert_eq!(def.units.as_deref(), Some("m"));
                assert_eq!(
                    (def.min, def.max, def.step, def.len),
                    (None, None, None, None)
                );
                assert!(!def.exact);
            }
        }
        assert!(Stated::bare(None, None).is_none());
    }

    #[test]
    fn parent_runs_are_carried_only_for_a_whole_compatible_coordinate() {
        use crate::relation::defs::RunRow;
        for count in [1, 2] {
            let mut rel = numeric(&[
                (1, 0, &[("y", 0.0, 1.0, 1.0, 2)]),
                (2, 0, &[("y", 0.0, 1.0, 1.0, 2)]),
            ]);
            let runs: Vec<_> = (0..count)
                .map(|i| RunRow {
                    count: 2,
                    min: Some(Bound::Num((i * 10) as f64)),
                    max: Some(Bound::Num((i * 10 + 1) as f64)),
                    step: Some(Bound::Num(1.0)),
                    grid: None,
                })
                .collect();
            let mut parent = rel.defs.get(rel.coords[0].def.value(0)).clone();
            parent.key = Arc::from("fp:parent");
            parent.max = runs.last().unwrap().max.clone();
            parent.len = Some(count * 2);
            parent.exact = count == 1;
            parent.step = (count == 1).then_some(Bound::Num(1.0));
            parent.run_count = Some(count);
            parent.runs = runs;
            let mut defs = Defs::default();
            let code = defs.code(parent.clone());
            rel.coords = vec![CoordCol::of_defs(
                Arc::from("y"),
                Family::Num,
                vec![Some(code); 2],
                vec![Some(Arc::from("y")); 2],
                vec![Some(Arc::from("float64")); 2],
                &defs,
            )];
            rel.defs = Arc::new(defs);
            let parents = Parents {
                rel: &rel,
                rows: vec![Some(0), Some(1)],
            };
            for (identified, ids, dims, units_match, expected) in [
                (false, vec![Some(0)], "y", true, true),
                (false, vec![Some(0), Some(1)], "y", true, false),
                (true, vec![Some(0), Some(1)], "y", true, true),
                (true, vec![Some(0)], "x", true, false),
                (true, vec![Some(0)], "y", false, false),
                (true, vec![None], "y", true, false),
            ] {
                let mut def = parent.clone();
                def.key = Arc::from(if identified {
                    "fp:parent"
                } else {
                    "sum:output"
                });
                def.runs.clear();
                def.run_count = None;
                if !units_match {
                    def.units = Some(Arc::from("s"));
                }
                let actual = parents.carried(def.clone(), "y", dims, "x", &ids);
                if expected && count == 2 {
                    assert_eq!(actual.runs, parent.runs);
                    assert_eq!(actual.run_count, Some(2));
                    assert_eq!(actual.key, def.key);
                } else {
                    assert_eq!(actual, def);
                }
            }
        }
    }

    #[test]
    fn member_windows_require_a_member_cut_or_a_previously_ranged_row() {
        let mut rel = numeric(&[(1, 0, &[("x", 0.0, 4.0, 1.0, 5)])]);
        for row_modified in [false, true] {
            rel.rows.modified = BooleanArray::from(vec![row_modified]);
            for ranged in [None, Some(false), Some(true)] {
                for cut in [false, true] {
                    let mut m = member(0, 0);
                    m.modified = cut;
                    m.units = Some(Arc::from("m"));
                    let flags = ranged.map(|r| [r]);
                    let fed = fed_of(
                        &rel,
                        &m,
                        cut || row_modified,
                        flags.as_ref().map(|r| &r[..]),
                    );
                    let was_ranged = ranged == Some(true) && row_modified;
                    assert_eq!(fed.ranged, was_ranged);
                    assert_eq!(
                        fed.window,
                        (cut || was_ranged).then(|| (m.lo.clone(), m.hi.clone()))
                    );
                    assert_eq!(fed.modified, cut || row_modified);
                    assert_eq!(fed.units.as_deref(), Some("m"));
                }
            }
        }
    }

    #[test]
    fn outputs_restate_planned_and_carried_coordinates_independently() {
        use crate::relation::{AttrCol, AttrValues, Kind};
        let mut rel = numeric(&[(1, 0, &[("x", 0.0, 4.0, 1.0, 5), ("y", 10.0, 13.0, 1.0, 4)])]);
        let mut ydef = Stated {
            lo: Some(Bound::Num(10.0)),
            hi: Some(Bound::Num(13.0)),
            step: Some(Bound::Num(1.0)),
            units: None,
            ..stated_range()
        }
        .def();
        ydef.float = Some(FloatTerms {
            grid: crate::coords::float_grid::Linspace {
                origin: 10.0,
                step: 1.0,
                count: 4,
            },
            first: 0,
            stride: 1,
        });
        let ycode = Arc::make_mut(&mut rel.defs).code(ydef.clone());
        rel.coords[1] = CoordCol::of_defs(
            Arc::from("y"),
            Family::Num,
            vec![Some(ycode)],
            vec![Some(Arc::from("y"))],
            vec![Some(Arc::from("float64"))],
            &rel.defs,
        );
        rel.attrs = vec![AttrCol {
            name: Arc::from("quality"),
            kind: Kind::Str,
            units: None,
            values: AttrValues::Str(strings([Some("good")])),
        }];
        for (trim, keep) in [
            (false, [true; 3]),
            (true, [true; 3]),
            (false, [false, true, true]),
            (false, [true, false, true]),
            (false, [false; 3]),
        ] {
            let mut selected = rel.clone();
            if trim {
                selected.coords[1].lo = Bounds::of(Family::Num, [Some(Bound::Num(11.0))]);
                selected.coords[1].hi = Bounds::of(Family::Num, [Some(Bound::Num(12.0))]);
            }
            let o = Output {
                lo: Some(Bound::Num(1.0)),
                hi: Some(Bound::Num(3.0)),
                step: Some(Bound::Num(1.0)),
                coord_dtype: Some(Arc::from("float64")),
                carried: [keep.as_slice(), &[true]].concat(),
                ..output(7, 0)
            };
            let m = Member {
                lo: Bound::Num(1.0),
                hi: Bound::Num(3.0),
                step: Some(Bound::Num(1.0)),
                modified: true,
                ..member(7, 0)
            };
            let plan = Plan {
                outputs: vec![o],
                members: vec![m],
                policed: ["y_min", "y_max", "y_step", "quality"]
                    .map(String::from)
                    .to_vec(),
                ..Default::default()
            };
            let parents = Parents {
                rel: &rel,
                rows: vec![Some(0)],
            };
            let trimmed = if trim {
                HashSet::from(["y".to_string()])
            } else {
                HashSet::new()
            };
            let out = outputs(
                (&selected, &parents),
                &plan,
                "x",
                &trimmed,
                None,
                "check",
                Conflict::Raise,
            )
            .unwrap();
            assert_eq!(out.len(), 1);
            assert_eq!(out.rows.source_path.value(0), "plan://check/7");
            assert_eq!(out.rows.dims.value(0), "x,y");
            assert_eq!(out.attrs.len(), 1);
            assert_eq!(&*out.attrs[0].name, "quality");
            let AttrValues::Str(values) = &out.attrs[0].values else {
                panic!("text quality");
            };
            assert_eq!(values.value(0), "good");
            let x = out.coords_named("x").next().unwrap();
            assert_eq!(x.lo.get(0), Some(Bound::Num(1.0)));
            assert_eq!(x.hi.get(0), Some(Bound::Num(3.0)));
            assert_eq!(out.defs.get(x.def.value(0)).len, Some(3));
            let y = out.coords_named("y").next().unwrap();
            let def = out.defs.get(y.def.value(0));
            assert_eq!(
                def.min,
                keep[0].then_some(Bound::Num(if trim { 11.0 } else { 10.0 }))
            );
            assert_eq!(
                def.max,
                keep[1].then_some(Bound::Num(if trim { 12.0 } else { 13.0 }))
            );
            assert_eq!(def.step, keep[2].then_some(Bound::Num(1.0)));
            // its grid between the ends it states, where it states both
            let ends = if trim { (11.0, 12.0) } else { (10.0, 13.0) };
            let grid = def.float_grid().map(|g| {
                let at = |k| g.labels(&[k], &DType::F64).unwrap().get(0).as_f64();
                (at(0), at(g.count - 1))
            });
            assert_eq!(grid, (keep[0] && keep[1]).then_some(ends));
            assert_eq!(def.key == ydef.key, !trim);
        }
    }

    #[test]
    fn attribute_order_follows_first_held_row_then_frame_order() {
        use crate::relation::{AttrCol, AttrValues, Kind};
        let attr = |name: &str, values: [Option<&str>; 2]| AttrCol {
            name: Arc::from(name),
            kind: Kind::Str,
            units: None,
            values: AttrValues::Str(strings(values)),
        };
        let a = attr("a", [None, Some("a1")]);
        let b = attr("b", [Some("b0"), None]);
        let c = attr("c", [Some("c0"), None]);
        let frame = [a.clone(), b.clone(), c.clone()];
        let out = first_seen(vec![c, a, b], &frame);
        assert_eq!(
            out.iter().map(|a| &*a.name).collect::<Vec<_>>(),
            ["b", "c", "a"]
        );
    }
    #[test]
    fn a_trimmed_dimension_states_the_exact_grid_of_what_is_left() {
        let mut rel = numeric(&[(1, 0, &[("x", 0.0, 4.0, 1.0, 5), ("y", 0.0, 3.0, 1.0, 4)])]);
        let source = Stated {
            family: Family::Time,
            lo: Some(Bound::Ticks(0)),
            hi: Some(Bound::Ticks(10)),
            step: Some(Bound::Ticks(3)),
            grid: Some(Terms {
                num: 7,
                den: 2,
                phase: 0,
                count: 4,
            }),
            units: Some(Arc::from("s")),
            ..stated_range()
        }
        .def();
        let code = Arc::make_mut(&mut rel.defs).code(source.clone());
        rel.coords[1] = CoordCol::of_defs(
            Arc::from("y"),
            Family::Time,
            vec![Some(code)],
            vec![Some(Arc::from("y"))],
            vec![Some(Arc::from("datetime64[ns]"))],
            &rel.defs,
        );
        let o = Output {
            lo: Some(Bound::Num(0.0)),
            hi: Some(Bound::Num(4.0)),
            step: Some(Bound::Num(1.0)),
            coord_dtype: Some(Arc::from("float64")),
            carried: vec![true; 3],
            ..output(0, 0)
        };
        let m = Member {
            hi: Bound::Num(4.0),
            step: Some(Bound::Num(1.0)),
            ..member(0, 0)
        };
        let plan = Plan {
            outputs: vec![o],
            members: vec![m],
            policed: ["y_min", "y_max", "y_step"].map(String::from).to_vec(),
            ..Default::default()
        };
        let parents = Parents {
            rel: &rel,
            rows: vec![Some(0)],
        };
        for trim in [false, true] {
            let mut selected = rel.clone();
            if trim {
                selected.coords[1].lo = Bounds::of(Family::Time, [Some(Bound::Ticks(3))]);
                selected.coords[1].hi = Bounds::of(Family::Time, [Some(Bound::Ticks(7))]);
            }
            let trimmed = if trim {
                HashSet::from(["y".to_string()])
            } else {
                HashSet::new()
            };
            let out = outputs(
                (&selected, &parents),
                &plan,
                "x",
                &trimmed,
                None,
                "check",
                Conflict::Raise,
            )
            .unwrap();
            let y = out.coords_named("y").next().unwrap();
            let def = out.defs.get(y.def.value(0));
            assert_eq!(def.terms, Some((7, 2, if trim { 1 } else { 0 })));
            assert_eq!(def.len, Some(if trim { 2 } else { 4 }));
            assert_eq!(def.key == source.key, !trim);
        }
    }

    #[test]
    fn an_output_is_complete_as_its_members_are_unless_its_step_is_rounded() {
        let mut rel = numeric(&[
            (1, 0, &[("x", 0.0, 4.0, 1.0, 5)]),
            (2, 1, &[("x", 5.0, 9.0, 1.0, 5)]),
        ]);
        let none = HashSet::new();
        let marks = |rel: &Relation| {
            let whole = identity(rel, rel, &none, "t", &HashMap::new(), &Cut::new());
            let parents = Parents {
                rel,
                rows: vec![Some(0), Some(1)],
            };
            let one = Output {
                lo: Some(Bound::Num(0.0)),
                hi: Some(Bound::Num(9.0)),
                step: Some(Bound::Num(1.0)),
                ..output(0, 0)
            };
            let plan = Plan {
                outputs: vec![one],
                members: vec![member(0, 0), member(0, 1)],
                ..Default::default()
            };
            let of = (rel, &parents);
            let joined = outputs(of, &plan, "x", &none, None, "t", Conflict::Raise);
            [whole, joined.unwrap()].map(|out| {
                let x = out.coords_named("x").next().unwrap();
                x.complete.iter().flatten().collect::<Vec<_>>()
            })
        };
        assert_eq!(marks(&rel), [vec![true, true], vec![true]]);
        rel.coords[0].incomplete(&[1]);
        assert_eq!(marks(&rel), [vec![true, false], vec![false]]);
        // times a third of a tick more than three apart
        let grid = Terms {
            num: 10,
            den: 3,
            phase: 0,
            count: 5,
        };
        let on = |grid: Option<Terms>| {
            Stated {
                family: Family::Time,
                dtype: Some(Arc::from("datetime64[ns]")),
                lo: Some(Bound::Ticks(0)),
                hi: Some(Bound::Ticks(13)),
                step: Some(Bound::Ticks(3)),
                units: None,
                grid,
                ..stated_range()
            }
            .def()
        };
        let mut defs = Defs::default();
        let (name, code) = (Arc::from("x"), vec![Some(defs.code(on(Some(grid))))]);
        let (dims, dtype) = (vec![Some(Arc::from("x"))], vec![None]);
        let mut rel = numeric(&[(1, 0, &[("x", 0.0, 4.0, 1.0, 5)])]);
        rel.coords = vec![CoordCol::of_defs(
            name,
            Family::Time,
            code,
            dims,
            dtype,
            &defs,
        )];
        rel.defs = Arc::new(defs);
        for (grid, whole) in [(Some(grid), true), (None, false)] {
            assert_eq!(complete(&rel, "x", &on(grid), [0].into_iter()), whole);
        }
    }

    #[test]
    fn loosened_merges_read_the_first_available_data_units() {
        use crate::relation::{AttrCol, AttrValues, Kind};
        let mut rel = numeric(&[
            (1, 0, &[("x", 0.0, 1.0, 1.0, 2)]),
            (2, 0, &[("x", 2.0, 3.0, 1.0, 2)]),
        ]);
        rel.attrs = vec![AttrCol {
            name: Arc::from("data_units"),
            kind: Kind::Str,
            units: None,
            values: AttrValues::Str(strings([None, Some("m/s")])),
        }];
        let cases = [
            (Mode::Chunk, Conflict::Raise),
            (Mode::Chunk, Conflict::KeepFirst),
            (Mode::Concat, Conflict::Raise),
        ];
        for (mode, conflict) in cases {
            let plan = Plan {
                mode,
                outputs: vec![Output {
                    lo: Some(Bound::Num(0.0)),
                    hi: Some(Bound::Num(3.0)),
                    step: Some(Bound::Num(1.0)),
                    ..output(0, 0)
                }],
                members: vec![
                    member(0, 0),
                    Member {
                        lo: Bound::Num(2.0),
                        hi: Bound::Num(3.0),
                        ..member(0, 1)
                    },
                ],
                ..Default::default()
            };
            let parents = Parents {
                rel: &rel,
                rows: vec![Some(0), Some(1)],
            };
            let out = outputs(
                (&rel, &parents),
                &plan,
                "x",
                &HashSet::new(),
                None,
                "t",
                conflict,
            )
            .unwrap();
            let units = out.attrs.iter().find(|a| &*a.name == "data_units");
            if (mode, conflict) != (Mode::Chunk, Conflict::Raise) {
                let AttrValues::Str(values) = &units.unwrap().values else {
                    panic!("text units")
                };
                assert_eq!(values.value(0), "m/s");
            } else {
                assert!(units.is_none());
            }
        }
    }

    #[test]
    fn concatenation_marks_a_previously_cut_rows_rider_modified() {
        use crate::coords::numeric::NumericCoord;
        use crate::values::{Column, FloatTy, Store};
        let labels = Column::floats(vec![0.0, 1.0, 4.0, 9.0, 16.0], FloatTy::F64);
        let coord = NumericCoord::from_labels(Arc::new(Store::from_column(&labels, vec![5])), None)
            .unwrap();
        let rider = Def::of_numeric(&coord, 8).unwrap();
        assert_eq!(rider.step, None);
        let mut rel = numeric(&[(1, 0, &[("x", 0.0, 4.0, 1.0, 5)])]);
        let code = Arc::make_mut(&mut rel.defs).code(rider.clone());
        rel.coords.push(CoordCol::of_defs(
            Arc::from("squared"),
            Family::Num,
            vec![Some(code)],
            vec![Some(Arc::from("x"))],
            vec![Some(Arc::from("float64"))],
            &rel.defs,
        ));
        for mode in [Mode::Chunk, Mode::Concat] {
            for modified in [false, true] {
                rel.rows.modified = BooleanArray::from(vec![modified]);
                let o = Output {
                    lo: Some(Bound::Num(0.0)),
                    hi: Some(Bound::Num(4.0)),
                    step: Some(Bound::Num(1.0)),
                    ..output(0, 0)
                };
                let m = Member {
                    hi: Bound::Num(4.0),
                    step: Some(Bound::Num(1.0)),
                    ..member(0, 0)
                };
                let plan = Plan {
                    mode,
                    outputs: vec![o],
                    members: vec![m],
                    ..Default::default()
                };
                let parents = Parents {
                    rel: &rel,
                    rows: vec![Some(0)],
                };
                let out = outputs(
                    (&rel, &parents),
                    &plan,
                    "x",
                    &HashSet::new(),
                    None,
                    "t",
                    Conflict::Raise,
                )
                .unwrap();
                let col = out.coords_named("squared").next().unwrap();
                let def = out.defs.get(col.def.value(0));
                assert_eq!(def.min, rider.min);
                assert_eq!(def.max, rider.max);
                assert_eq!(def.key == rider.key, !(mode == Mode::Concat && modified));
            }
        }
    }
}
