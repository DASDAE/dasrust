//! A plan's outputs as a relation (`planned._output_records` through an
//! index): each output row's coordinates restated from its envelopes, a
//! definition's identity kept only where it still describes the values,
//! and the rows sourced as `plan://<token>/<output>`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::types::UInt8Type;
use arrow_array::{Array, BooleanArray, Int64Array, PrimitiveArray, StringArray, UInt32Array};

use crate::coords::float_grid::FloatTerms;
use crate::coords::request::{Summary, summary_coord};
use crate::relation::defs::{Bound, Def, Defs, Terms};
use crate::relation::side::Side;
use crate::relation::{Bounds, CoordCol, Family, Relation, Resolver, Rows, strings};
use crate::values::ids::digest;
use crate::values::{DType, FloatTy};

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
    /// A float grid's terms and length, kept with the identity.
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
        let step = self.step.clone().filter(|b| match b {
            Bound::Num(x) => *x != 0.0 && !x.is_nan(),
            Bound::Ticks(x) => *x != 0,
            Bound::Str(_) => false,
        });
        // a range rebuilds every value
        let len = match (&self.lo, &self.hi, &step) {
            (Some(Bound::Num(a)), Some(Bound::Num(b)), Some(Bound::Num(s))) => {
                Some(((b - a) / s).abs().round_ties_even() as i64 + 1)
            }
            (Some(Bound::Ticks(a)), Some(Bound::Ticks(b)), Some(Bound::Ticks(s))) => {
                Some((((b - a) as f64) / (*s as f64)).abs().round_ties_even() as i64 + 1)
            }
            _ => None,
        };
        let data_id = self
            .key
            .as_deref()
            .and_then(|k| k.strip_prefix("fp:"))
            .map(String::from);
        // the grid is the source's, gone with its identity, but for the
        // plan's own on its dimension, stated without one (`_coord_record_from_row`)
        let planned = self.key.is_none();
        let grid = self.grid.filter(|_| data_id.is_some() || planned);
        // float terms, of the float32 or float64 labels they were taken from
        let float = self.float.filter(|_| {
            data_id.is_some() && matches!(named, Some(DType::Float(FloatTy::F32 | FloatTy::F64)))
        });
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
                float: None,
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
                let text = format!(
                    "{:?}",
                    (&dtype, &self.units, &lo, &hi, &step, len, self.family)
                );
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
        Def {
            step: parent.step.clone(),
            run_count: parent.run_count,
            runs: parent.runs.clone(),
            ..def
        }
    }
}

/// The columns with each snapped row's distance envelope as the row stated
/// it: a row caches its distance envelope, which dascore restates only for
/// time when it writes a restated definition (`write_sources`).
fn with_cached_distance(
    mut coords: Vec<CoordCol>,
    rel: &Relation,
    snapped: &HashMap<(usize, Arc<str>), Def>,
) -> Vec<CoordCol> {
    for out in coords.iter_mut().filter(|c| &*c.name == "distance") {
        let Some(old) = rel
            .coords_named("distance")
            .find(|c| c.family == out.family)
        else {
            continue;
        };
        let name = out.name.clone();
        let restated = |i: usize| snapped.contains_key(&(i, name.clone()));
        let kept = |now: &Bounds, was: &Bounds| {
            let row = |i: usize| match restated(i) {
                true => was.get(i),
                false => now.get(i),
            };
            Bounds::of(out.family, (0..rel.len()).map(row))
        };
        (out.lo, out.hi, out.step) = (
            kept(&out.lo, &old.lo),
            kept(&out.hi, &old.hi),
            kept(&out.step, &old.step),
        );
    }
    coords
}

/// The rows of a relation restated as a plan's identity outputs (dascore's
/// `_materialize_lossy`): each presented row one output, its envelopes its
/// own as the frame shows them (a family the frame does not show states
/// none), its definitions' identities dropped on the dimensions `trimmed`.
/// `cands` are the rows the frame's families are decided on; `snapped`
/// gives rows the definitions of coordinates read as they load.
pub fn identity(
    rel: &Relation,
    cands: &Relation,
    trimmed: &HashSet<String>,
    token: &str,
    snapped: &HashMap<(usize, Arc<str>), Def>,
) -> Relation {
    let n = rel.len();
    let mut defs = Defs::default();
    let mut coords: Vec<CoordCol> = vec![];
    for c in &rel.coords {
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
            let stale = dims.split(',').any(|d| trimmed.contains(d));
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
                grid: (!stale).then(|| def.grid()).flatten(),
                float: (!stale).then(|| def.float.zip(def.len)).flatten(),
            };
            codes[i] = Some(defs.code(stated.def_of(!(rides && stale))));
        }
        if codes.iter().any(Option::is_some) {
            let mut out = c.clone();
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
            out
        })
        .collect();
    let coords = with_cached_distance(coords, rel, snapped);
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

/// A chunk plan's outputs as a relation: each output's planned dimension
/// restated from its envelope and grid, its other dimensions and attrs
/// carried from its partition's first row (`_output_records`).
pub fn chunked(
    (rel, parents): (&Relation, &Parents<'_>),
    plan: &crate::plan::output::Plan,
    name: &str,
    trimmed: &HashSet<String>,
    ranged: Option<&[bool]>,
    token: &str,
    conflict: crate::plan::output::Conflict,
) -> Relation {
    let rows: Vec<Row<'_>> = plan
        .outputs
        .iter()
        .map(|o| {
            let fits = o.grid.filter(|g| grid_fits(g, &o.lo, &o.hi));
            let stated = Stated {
                family: o.family,
                dtype: o.coord_dtype.clone(),
                units: o.units.clone(),
                lo: Some(o.lo.clone()),
                hi: Some(o.hi.clone()),
                step: o.step.clone(),
                key: None,
                grid: fits,
                float: None,
            };
            let d = &rel.rows.dims;
            Row {
                id: o.id,
                first: o.first,
                dims: d.is_valid(o.first).then(|| Arc::from(d.value(o.first))),
                planned: Some(stated.def()),
                carried: &o.carried,
                dtype: o.dtype.clone(),
                size: o.size,
            }
        })
        .collect();
    let at: HashMap<i64, usize> = plan
        .outputs
        .iter()
        .enumerate()
        .map(|(j, o)| (o.id, j))
        .collect();
    let mut fed: Vec<Vec<crate::plan::aux::Fed>> = plan.outputs.iter().map(|_| vec![]).collect();
    for m in &plan.members {
        fed[at[&m.output]].push(fed_of(rel, m, m.modified, ranged));
    }
    let joined = Joined {
        fed,
        concat: false,
        conflict,
        data_units: None,
        parents,
        filled: plan.fill.then(|| fill_held(plan)),
    };
    // only a concatenation joins riders end to end
    restate(rel, &plan.policed, &rows, name, trimmed, token, joined).0
}

/// Each output of a fill: the samples its members hold (none in a gap),
/// and its size, its slice of the stretch's grid (`_fill_held`).
fn fill_held(plan: &crate::plan::output::Plan) -> Vec<(f64, f64)> {
    use crate::plan::output::Stretch;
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
        let (low, high) = (max_bound(&m.lo, &o.lo), min_bound(&m.hi, &o.hi));
        let step = m.step.as_ref().map_or(f64::NAN, |s| num(s).abs());
        let width = span(&low, &high);
        if width >= 0.0 {
            out[j].0 += (width / step).round_ties_even() + 1.0;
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
    m: &crate::plan::output::Member,
    modified: bool,
    ranged: Option<&[bool]>,
) -> crate::plan::aux::Fed {
    let ranged = ranged.is_some_and(|r| r[m.row]) && rel.rows.modified.value(m.row);
    crate::plan::aux::Fed {
        row: m.row,
        window: (m.modified || ranged).then(|| (m.lo.clone(), m.hi.clone())),
        units: m.units.clone(),
        modified,
        ranged,
    }
}

/// A concat plan's outputs as a relation: the joined dimension stated from
/// its members' envelope and segments, a new one by its length alone; a
/// rider's step past an i64 refused, as dascore's plan refuses it.
pub fn concatenated(
    (rel, parents): (&Relation, &Parents<'_>),
    plan: &crate::plan::concat::Plan,
    name: &str,
    trimmed: &HashSet<String>,
    ranged: Option<&[bool]>,
    token: &str,
    conflict: crate::plan::output::Conflict,
) -> crate::error::Result<Relation> {
    let rows: Vec<Row<'_>> = plan
        .outputs
        .iter()
        .map(|o| {
            let planned = if o.new_dim {
                let length = o.rows.len();
                let blank = crate::coords::build::from_shape(
                    vec![length],
                    crate::coords::build::Range::default(),
                    None,
                    None,
                );
                let key = blank
                    .ok()
                    .and_then(|c| c.data_id().ok())
                    .map(|id| Arc::from(format!("fp:{id}")));
                Stated::bare(key, None)
            } else if o.lo.is_none() {
                Stated::bare(o.key.clone(), o.units.clone())
            } else {
                let stated = Stated {
                    family: o.family.unwrap_or(Family::Num),
                    dtype: None,
                    units: o.units.clone(),
                    lo: o.lo.clone(),
                    hi: o.hi.clone(),
                    step: o.step.clone(),
                    key: None,
                    grid: None,
                    float: None,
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
                        digest(&[
                            format!("{:?}", (&def.min, &def.max, &def.runs, &def.units)).as_bytes()
                        ])
                    ));
                }
                Some(def)
            };
            let size = match o.rows.as_slice() {
                [one] => {
                    let r = &rel.rows;
                    (r.data_size.is_valid(*one) && !r.forgot.value(*one) && !r.modified.value(*one))
                        .then(|| r.data_size.value(*one))
                }
                _ => None,
            };
            Row {
                id: o.id,
                first: o.first,
                dims: o.dims.clone(),
                planned,
                carried: &o.carried,
                dtype: o.dtype.clone(),
                size,
            }
        })
        .collect();
    let fed = plan
        .outputs
        .iter()
        .map(|o| {
            o.members
                .iter()
                .map(|m| {
                    let modified = m.modified || rel.rows.modified.value(m.row);
                    fed_of(rel, m, modified, ranged)
                })
                .collect()
        })
        .collect();
    // the first data units any member states (`build_concat_plan`)
    let units = crate::plan::cells::values(rel, "data_units", false);
    let data_units: Vec<Option<Arc<str>>> = plan
        .outputs
        .iter()
        .map(|o| {
            o.rows.iter().find_map(|&i| match &units[i] {
                crate::plan::cells::Key::Str(s) => Some(s.clone()),
                _ => None,
            })
        })
        .collect();
    let joined = Joined {
        fed,
        concat: true,
        conflict,
        data_units: data_units.iter().any(Option::is_some).then_some(data_units),
        parents,
        filled: None,
    };
    match restate(rel, &plan.policed, &rows, name, trimmed, token, joined) {
        (out, None) => Ok(out),
        (_, Some(refused)) => Err(refused),
    }
}

/// How a plan joined its members, for describing what they hold off
/// their dimensions.
struct Joined<'a> {
    /// Each output's members.
    fed: Vec<Vec<crate::plan::aux::Fed>>,
    concat: bool,
    conflict: crate::plan::output::Conflict,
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
            let Some(c) = rel.coords_named(dim).find(|c| c.held(i)) else {
                continue;
            };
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
                grid: (!stale).then(|| def.grid()).flatten(),
                float: (!stale).then(|| def.float.zip(def.len)).flatten(),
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
    let outputs: Vec<(Option<Arc<str>>, Vec<crate::plan::aux::Fed>)> = rows
        .iter()
        .map(|o| o.dims.clone())
        .zip(joined.fed)
        .collect();
    let (held, refused) = crate::plan::aux::aux(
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
        // a concatenation converts its members to the first data units
        // any states, which its row states too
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
