//! A relation as bytes and back, for pickling a spool: its rows, the
//! definitions they reference and their side rows, nothing else.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::types::UInt8Type;
use arrow_array::{
    Array, BooleanArray, Float64Array, Int64Array, PrimitiveArray, StringArray, UInt32Array,
};

use super::defs::{Bound, Def, Defs, RunRow};
use super::side::{Side, SideRow};
use super::{AttrCol, AttrValues, Bounds, CoordCol, Family, Kind, Relation, Resolver, Rows};
use crate::coords::float_grid::{FloatTerms, Linspace};

/// Bytes that do not hold a relation.
#[derive(Debug)]
pub struct Malformed;

pub(crate) type Read<T> = Result<T, Malformed>;

pub(crate) struct W(pub Vec<u8>);

impl W {
    pub(crate) fn u64(&mut self, x: u64) {
        self.0.extend_from_slice(&x.to_le_bytes());
    }
    pub(crate) fn i64(&mut self, x: i64) {
        self.0.extend_from_slice(&x.to_le_bytes());
    }
    pub(crate) fn f64(&mut self, x: f64) {
        self.0.extend_from_slice(&x.to_le_bytes());
    }
    pub(crate) fn u8(&mut self, x: u8) {
        self.0.push(x);
    }
    pub(crate) fn str(&mut self, s: &str) {
        self.u64(s.len() as u64);
        self.0.extend_from_slice(s.as_bytes());
    }
    pub(crate) fn opt_str(&mut self, s: Option<&str>) {
        self.u8(u8::from(s.is_some()));
        if let Some(s) = s {
            self.str(s);
        }
    }
    pub(crate) fn opt_i64(&mut self, x: Option<i64>) {
        self.u8(u8::from(x.is_some()));
        if let Some(x) = x {
            self.i64(x);
        }
    }
    pub(crate) fn valid(&mut self, a: &dyn Array) {
        self.u64(a.len() as u64);
        for i in 0..a.len() {
            self.u8(u8::from(a.is_valid(i)));
        }
    }
    /// A column: its validity, then one value a row, `one` given the row
    /// where it is valid.
    fn column<A: Array>(&mut self, a: &A, mut one: impl FnMut(&mut Self, Option<usize>)) {
        self.valid(a);
        for i in 0..a.len() {
            one(self, a.is_valid(i).then_some(i));
        }
    }
    pub(crate) fn ints(&mut self, a: &Int64Array) {
        self.column(a, |w, i| w.i64(i.map_or(0, |i| a.value(i))));
    }
    pub(crate) fn floats(&mut self, a: &Float64Array) {
        self.column(a, |w, i| w.f64(i.map_or(0.0, |i| a.value(i))));
    }
    pub(crate) fn bools(&mut self, a: &BooleanArray) {
        self.column(a, |w, i| w.u8(u8::from(i.is_some_and(|i| a.value(i)))));
    }
    pub(crate) fn codes(&mut self, a: &UInt32Array) {
        self.column(a, |w, i| w.u64(i.map_or(0, |i| u64::from(a.value(i)))));
    }
    pub(crate) fn strs(&mut self, a: &StringArray) {
        self.column(a, |w, i| w.str(i.map_or("", |i| a.value(i))));
    }
    pub(crate) fn bound(&mut self, b: &Option<Bound>) {
        match b {
            None => self.u8(0),
            Some(Bound::Num(x)) => {
                self.u8(1);
                self.f64(*x);
            }
            Some(Bound::Ticks(x)) => {
                self.u8(2);
                self.i64(*x);
            }
            Some(Bound::Str(s)) => {
                self.u8(3);
                self.str(s);
            }
        }
    }
    pub(crate) fn bounds(&mut self, b: &Bounds) {
        match b {
            Bounds::Num(a) => {
                self.u8(0);
                self.floats(a);
            }
            Bounds::Ticks(a) => {
                self.u8(1);
                self.ints(a);
            }
            Bounds::Str(a) => {
                self.u8(2);
                self.strs(a);
            }
        }
    }
}

pub(crate) struct R<'a>(pub &'a [u8]);

impl R<'_> {
    pub(crate) fn take(&mut self, n: usize) -> Read<&[u8]> {
        if self.0.len() < n {
            return Err(Malformed);
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    pub(crate) fn u64(&mut self) -> Read<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().map_err(|_| Malformed)?,
        ))
    }
    pub(crate) fn i64(&mut self) -> Read<i64> {
        Ok(i64::from_le_bytes(
            self.take(8)?.try_into().map_err(|_| Malformed)?,
        ))
    }
    pub(crate) fn f64(&mut self) -> Read<f64> {
        Ok(f64::from_le_bytes(
            self.take(8)?.try_into().map_err(|_| Malformed)?,
        ))
    }
    pub(crate) fn u8(&mut self) -> Read<u8> {
        Ok(self.take(1)?[0])
    }
    /// A flag: 0 or 1, and no other byte.
    pub(crate) fn flag(&mut self) -> Read<bool> {
        match self.u8()? {
            x @ (0 | 1) => Ok(x == 1),
            _ => Err(Malformed),
        }
    }
    pub(crate) fn len(&mut self) -> Read<usize> {
        usize::try_from(self.u64()?).map_err(|_| Malformed)
    }
    pub(crate) fn str(&mut self) -> Read<String> {
        let n = self.len()?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| Malformed)
    }
    pub(crate) fn opt_str(&mut self) -> Read<Option<Arc<str>>> {
        Ok(if self.flag()? {
            Some(Arc::from(self.str()?))
        } else {
            None
        })
    }
    pub(crate) fn opt_i64(&mut self) -> Read<Option<i64>> {
        Ok(if self.flag()? {
            Some(self.i64()?)
        } else {
            None
        })
    }
    pub(crate) fn valid(&mut self) -> Read<Vec<bool>> {
        let n = self.len()?;
        (0..n).map(|_| self.flag()).collect()
    }
    /// A column: its validity, then one value a row, null where invalid.
    fn column<T, A: From<Vec<Option<T>>>>(
        &mut self,
        mut one: impl FnMut(&mut Self) -> Read<T>,
    ) -> Read<A> {
        let valid = self.valid()?;
        // grown as values are read, so bytes that stop short fail small
        let mut out = vec![];
        for v in valid {
            let x = one(self)?;
            out.push(v.then_some(x));
        }
        Ok(A::from(out))
    }
    pub(crate) fn ints(&mut self) -> Read<Int64Array> {
        self.column(Self::i64)
    }
    pub(crate) fn floats(&mut self) -> Read<Float64Array> {
        self.column(Self::f64)
    }
    pub(crate) fn bools(&mut self) -> Read<BooleanArray> {
        self.column(Self::flag)
    }
    pub(crate) fn codes(&mut self) -> Read<UInt32Array> {
        self.column(|r| u32::try_from(r.u64()?).map_err(|_| Malformed))
    }
    pub(crate) fn strs(&mut self) -> Read<StringArray> {
        self.column(Self::str)
    }
    pub(crate) fn bound(&mut self) -> Read<Option<Bound>> {
        Ok(match self.u8()? {
            0 => None,
            1 => Some(Bound::Num(self.f64()?)),
            2 => Some(Bound::Ticks(self.i64()?)),
            3 => Some(Bound::Str(Arc::from(self.str()?))),
            _ => return Err(Malformed),
        })
    }
    pub(crate) fn bounds(&mut self) -> Read<Bounds> {
        Ok(match self.u8()? {
            0 => Bounds::Num(self.floats()?),
            1 => Bounds::Ticks(self.ints()?),
            2 => Bounds::Str(self.strs()?),
            _ => return Err(Malformed),
        })
    }
}

pub(crate) fn family_code(f: Family) -> u8 {
    match f {
        Family::Num => 0,
        Family::Time => 1,
        Family::Dur => 2,
        Family::Str => 3,
    }
}

pub(crate) fn family_of(x: u8) -> Read<Family> {
    Ok(match x {
        0 => Family::Num,
        1 => Family::Time,
        2 => Family::Dur,
        3 => Family::Str,
        _ => return Err(Malformed),
    })
}

/// The relation with only the definitions and side rows its rows reference.
fn compact(rel: &Relation) -> Relation {
    let mut defs = Defs::default();
    let mut remap: HashMap<u32, u32> = HashMap::new();
    let coords = rel
        .coords
        .iter()
        .map(|c| {
            let mut out = c.clone();
            out.def = UInt32Array::from_iter(c.def.iter().map(|d| {
                d.map(|d| {
                    *remap
                        .entry(d)
                        .or_insert_with(|| defs.code(rel.defs.get(d).clone()))
                })
            }));
            out
        })
        .collect();
    Relation {
        rows: rel.rows.clone(),
        coords,
        attrs: rel.attrs.clone(),
        defs: Arc::new(defs),
        side: rel.side.clone(),
    }
}

/// The relation's rows, their definitions and side rows, as bytes.
pub fn encode(rel: &Relation) -> Vec<u8> {
    let rel = compact(rel);
    let mut w = W(vec![]);
    let r = &rel.rows;
    w.ints(&r.patch_row);
    w.valid(&r.resolver);
    for i in 0..r.resolver.len() {
        w.u8(r.resolver.value(i));
    }
    w.ints(&r.ordinal);
    for a in [
        &r.source_path,
        &r.source_format,
        &r.source_version,
        &r.source_patch_key,
    ] {
        w.strs(a);
    }
    w.ints(&r.mtime_ns);
    w.ints(&r.size_bytes);
    w.strs(&r.dims);
    w.strs(&r.dtype);
    w.ints(&r.data_size);
    for a in [&r.modified, &r.forgot, &r.emptied, &r.attrs_complete] {
        w.bools(a);
    }
    w.u64(rel.coords.len() as u64);
    for c in &rel.coords {
        w.str(&c.name);
        w.u8(family_code(c.family));
        w.codes(&c.def);
        w.strs(&c.dims);
        w.strs(&c.dtype);
        w.strs(&c.units);
        w.ints(&c.len);
        w.bools(&c.complete);
        w.bounds(&c.lo);
        w.bounds(&c.hi);
        w.bounds(&c.step);
        w.ints(&c.num);
        w.ints(&c.den);
        w.ints(&c.phase);
    }
    w.u64(rel.attrs.len() as u64);
    for a in &rel.attrs {
        w.str(&a.name);
        w.str(a.kind.name());
        w.opt_str(a.units.as_deref());
        match &a.values {
            AttrValues::Num(v) => {
                w.u8(0);
                w.floats(v);
            }
            AttrValues::Str(v) => {
                w.u8(1);
                w.strs(v);
            }
            AttrValues::Bool(v) => {
                w.u8(2);
                w.bools(v);
            }
            AttrValues::Ticks(v) => {
                w.u8(3);
                w.ints(v);
            }
        }
    }
    w.u64(rel.defs.items.len() as u64);
    for d in &rel.defs.items {
        w.str(&d.key);
        w.u8(family_code(d.family));
        w.opt_str(d.dtype.as_deref());
        w.opt_i64(d.len);
        w.opt_str(d.units.as_deref());
        w.u8(u8::from(d.exact));
        w.bound(&d.min);
        w.bound(&d.max);
        w.bound(&d.step);
        match d.terms {
            None => w.u8(0),
            Some((n, den, p)) => {
                w.u8(1);
                w.i64(n);
                w.i64(den);
                w.i64(p);
            }
        }
        match d.float {
            None => w.u8(0),
            Some(t) => {
                w.u8(1);
                w.f64(t.grid.origin);
                w.f64(t.grid.step);
                w.i64(t.grid.count);
                w.i64(t.first);
                w.i64(t.stride);
            }
        }
        w.opt_i64(d.run_count);
        w.opt_i64(d.direction);
        w.u64(d.runs.len() as u64);
        for run in &d.runs {
            w.i64(run.count);
            w.bound(&run.min);
            w.bound(&run.max);
            w.bound(&run.step);
        }
    }
    let rows = rel.rows.patch_row.values();
    w.u64(rows.len() as u64);
    for &row in rows.iter() {
        let s = rel.side.get(row);
        w.i64(row);
        w.opt_str(s.path_attrs.as_deref());
        w.opt_str(s.attr_dtypes.as_deref());
        w.opt_str(s.attr_defaults.as_deref());
        w.opt_str(s.data_offsets.as_deref());
        w.opt_i64(s.data_chunk_rows);
    }
    w.0
}

/// The relation the bytes hold.
pub fn decode(bytes: &[u8]) -> Result<Relation, Malformed> {
    let mut r = R(bytes);
    let patch_row = r.ints()?;
    let n = r.valid()?.len();
    let mut resolver = vec![];
    for _ in 0..n {
        resolver.push(r.u8()?);
    }
    let ordinal = r.ints()?;
    let (source_path, source_format, source_version, source_patch_key) =
        (r.strs()?, r.strs()?, r.strs()?, r.strs()?);
    let (mtime_ns, size_bytes) = (r.ints()?, r.ints()?);
    let (dims, dtype) = (r.strs()?, r.strs()?);
    let data_size = r.ints()?;
    let (modified, forgot, emptied, attrs_complete) =
        (r.bools()?, r.bools()?, r.bools()?, r.bools()?);
    let rows = Rows {
        patch_row,
        resolver: PrimitiveArray::<UInt8Type>::from(resolver),
        ordinal,
        source_path,
        source_format,
        source_version,
        source_patch_key,
        mtime_ns,
        size_bytes,
        dims,
        dtype,
        data_size,
        modified,
        forgot,
        emptied,
        attrs_complete,
    };
    let mut coords = vec![];
    for _ in 0..r.len()? {
        coords.push(CoordCol {
            name: Arc::from(r.str()?),
            family: family_of(r.u8()?)?,
            def: r.codes()?,
            dims: r.strs()?,
            dtype: r.strs()?,
            units: r.strs()?,
            len: r.ints()?,
            complete: r.bools()?,
            lo: r.bounds()?,
            hi: r.bounds()?,
            step: r.bounds()?,
            num: r.ints()?,
            den: r.ints()?,
            phase: r.ints()?,
        });
    }
    let mut attrs = vec![];
    for _ in 0..r.len()? {
        let name = Arc::from(r.str()?);
        let kind = Kind::parse(&r.str()?).ok_or(Malformed)?;
        let units = r.opt_str()?;
        let values = match r.u8()? {
            0 => AttrValues::Num(r.floats()?),
            1 => AttrValues::Str(r.strs()?),
            2 => AttrValues::Bool(r.bools()?),
            3 => AttrValues::Ticks(r.ints()?),
            _ => return Err(Malformed),
        };
        attrs.push(AttrCol {
            name,
            kind,
            units,
            values,
        });
    }
    let mut defs = Defs::default();
    let stated = r.len()?;
    for _ in 0..stated {
        let key = Arc::from(r.str()?);
        let family = family_of(r.u8()?)?;
        let dtype = r.opt_str()?;
        let len = r.opt_i64()?;
        let units = r.opt_str()?;
        let exact = r.flag()?;
        let (min, max, step) = (r.bound()?, r.bound()?, r.bound()?);
        let terms = if r.flag()? {
            Some((r.i64()?, r.i64()?, r.i64()?))
        } else {
            None
        };
        let float = if r.flag()? {
            Some(FloatTerms {
                grid: Linspace {
                    origin: r.f64()?,
                    step: r.f64()?,
                    count: r.i64()?,
                },
                first: r.i64()?,
                stride: r.i64()?,
            })
        } else {
            None
        };
        let run_count = r.opt_i64()?;
        let direction = r.opt_i64()?;
        let mut runs = vec![];
        for _ in 0..r.len()? {
            runs.push(RunRow {
                count: r.i64()?,
                min: r.bound()?,
                max: r.bound()?,
                step: r.bound()?,
                grid: None,
            });
        }
        defs.code(Def {
            key,
            family,
            dtype,
            len,
            units,
            exact,
            min,
            max,
            step,
            terms,
            float,
            run_count,
            direction,
            runs,
        });
    }
    let mut side = Side::default();
    for _ in 0..r.len()? {
        let row = r.i64()?;
        side.insert(
            row,
            SideRow {
                path_attrs: r.opt_str()?,
                attr_dtypes: r.opt_str()?,
                attr_defaults: r.opt_str()?,
                data_offsets: r.opt_str()?,
                data_chunk_rows: r.opt_i64()?,
            },
        );
    }
    if !r.0.is_empty() || defs.items.len() != stated {
        return Err(Malformed);
    }
    let rel = Relation {
        rows,
        coords,
        attrs,
        defs: Arc::new(defs),
        side: Arc::new(side),
    };
    if whole(&rel) { Ok(rel) } else { Err(Malformed) }
}

fn bounds_len(b: &Bounds) -> usize {
    match b {
        Bounds::Num(a) => a.len(),
        Bounds::Ticks(a) => a.len(),
        Bounds::Str(a) => a.len(),
    }
}

/// Whether a family's envelope values are of the type it holds.
fn of_family(b: &Bounds, family: Family) -> bool {
    matches!(
        (b, family),
        (Bounds::Num(_), Family::Num)
            | (Bounds::Ticks(_), Family::Time | Family::Dur)
            | (Bounds::Str(_), Family::Str)
    )
}

/// Whether a decoded relation keeps what the code reading it relies on:
/// every column as long as the rows, each resolver one there is, each
/// definition code one the table holds, each column's values of its family
/// or kind, and every grid's denominator positive.
fn whole(rel: &Relation) -> bool {
    let n = rel.len();
    let r = &rel.rows;
    let rows: [&dyn Array; 15] = [
        &r.resolver,
        &r.ordinal,
        &r.source_path,
        &r.source_format,
        &r.source_version,
        &r.source_patch_key,
        &r.mtime_ns,
        &r.size_bytes,
        &r.dims,
        &r.dtype,
        &r.data_size,
        &r.modified,
        &r.forgot,
        &r.emptied,
        &r.attrs_complete,
    ];
    let resolved = r
        .resolver
        .values()
        .iter()
        .all(|&x| x <= Resolver::Plan as u8);
    let defs = rel.defs.items.len();
    let coords = rel.coords.iter().all(|c| {
        let columns: [&dyn Array; 9] = [
            &c.def,
            &c.dims,
            &c.dtype,
            &c.units,
            &c.len,
            &c.complete,
            &c.num,
            &c.den,
            &c.phase,
        ];
        let envelopes = [&c.lo, &c.hi, &c.step];
        columns.iter().all(|a| a.len() == n)
            && envelopes
                .iter()
                .all(|b| bounds_len(b) == n && of_family(b, c.family))
            && c.def.iter().flatten().all(|d| (d as usize) < defs)
            && c.den.iter().flatten().all(|d| d > 0)
    });
    let attrs = rel.attrs.iter().all(|a| {
        let typed = matches!(
            (&a.values, a.kind),
            (AttrValues::Num(_), Kind::Num)
                | (AttrValues::Str(_), Kind::Str)
                | (AttrValues::Bool(_), Kind::Bool)
                | (AttrValues::Ticks(_), Kind::Time | Kind::Dur)
        );
        typed && a.values_len() == n
    });
    let grids = rel
        .defs
        .items
        .iter()
        .all(|d| d.terms.is_none_or(|(_, den, _)| den > 0));
    rows.iter().all(|a| a.len() == n) && resolved && coords && attrs && grids
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Two rows: a file row holding a distance coordinate and a hive
    /// attr, and a memory row holding neither.
    pub(crate) fn sample() -> Relation {
        let mut defs = Defs::default();
        let def = Def {
            key: Arc::from("fp:abc"),
            family: Family::Num,
            dtype: Some(Arc::from("float64")),
            len: Some(3),
            units: Some(Arc::from("m")),
            exact: true,
            min: Some(Bound::Num(0.0)),
            max: Some(Bound::Num(2.0)),
            step: Some(Bound::Num(1.0)),
            terms: None,
            float: None,
            run_count: Some(1),
            direction: None,
            runs: vec![],
        };
        let code = defs.code(def);
        let col = CoordCol::of_defs(
            Arc::from("distance"),
            Family::Num,
            vec![Some(code), None],
            vec![Some(Arc::from("distance")), None],
            vec![Some(Arc::from("float64")), None],
            &defs,
        );
        let mut side = Side::default();
        side.insert(
            7,
            SideRow {
                path_attrs: Some(Arc::from("{\"station\": \"A\"}")),
                ..SideRow::default()
            },
        );
        let rows = Rows {
            patch_row: Int64Array::from(vec![7, 8]),
            resolver: PrimitiveArray::<UInt8Type>::from(vec![0, 1]),
            ordinal: Int64Array::from(vec![0, 1]),
            source_path: StringArray::from(vec![Some("a.h5"), Some("memorypatch://x")]),
            source_format: StringArray::from(vec!["DASDAE", "memory"]),
            source_version: StringArray::from(vec!["1", ""]),
            source_patch_key: StringArray::from(vec!["", ""]),
            mtime_ns: Int64Array::from(vec![Some(5), None]),
            size_bytes: Int64Array::from(vec![Some(9), None]),
            dims: StringArray::from(vec![Some("distance"), None]),
            dtype: StringArray::from(vec!["f4", "f8"]),
            data_size: Int64Array::from(vec![Some(3), None]),
            modified: BooleanArray::from(vec![false, true]),
            forgot: BooleanArray::from(vec![false, true]),
            emptied: BooleanArray::from(vec![false, false]),
            attrs_complete: BooleanArray::from(vec![true, false]),
        };
        let attrs = vec![AttrCol {
            name: Arc::from("tag"),
            kind: Kind::Str,
            units: None,
            values: AttrValues::Str(StringArray::from(vec![Some("a"), None])),
        }];
        Relation {
            rows,
            coords: vec![col],
            attrs,
            defs: Arc::new(defs),
            side: Arc::new(side),
        }
    }

    /// A numeric coordinate as `numeric` holds it: `(name, min, max, step,
    /// length)`.
    pub(crate) type Held<'a> = (&'a str, f64, f64, f64, i64);

    /// Rows of numeric file patches, each coordinate its own dimension:
    /// per row its id, its ordinal and each coordinate it holds.
    pub(crate) fn numeric(rows: &[(i64, i64, &[Held<'_>])]) -> Relation {
        let mut names: Vec<&str> = vec![];
        for (_, _, held) in rows {
            for c in held.iter() {
                if !names.contains(&c.0) {
                    names.push(c.0);
                }
            }
        }
        let mut defs = Defs::default();
        let mut codes: Vec<Vec<Option<u32>>> = vec![vec![]; names.len()];
        for (k, (_, _, held)) in rows.iter().enumerate() {
            for (n, name) in names.iter().enumerate() {
                let code = held
                    .iter()
                    .find(|c| c.0 == *name)
                    .map(|&(_, lo, hi, step, len)| {
                        defs.code(Def {
                            key: Arc::from(format!("sum:{name}{k}").as_str()),
                            family: Family::Num,
                            dtype: Some(Arc::from("float64")),
                            len: Some(len),
                            units: None,
                            exact: true,
                            min: Some(Bound::Num(lo)),
                            max: Some(Bound::Num(hi)),
                            step: Some(Bound::Num(step)),
                            terms: None,
                            float: None,
                            run_count: Some(1),
                            direction: None,
                            runs: vec![],
                        })
                    });
                codes[n].push(code);
            }
        }
        let coords = names
            .iter()
            .zip(codes)
            .map(|(&name, code)| {
                let on = |c: &Option<u32>| c.map(|_| Arc::from(name));
                let dims = code.iter().map(on).collect();
                let dtypes = code
                    .iter()
                    .map(|c| c.map(|_| Arc::from("float64")))
                    .collect();
                CoordCol::of_defs(Arc::from(name), Family::Num, code, dims, dtypes, &defs)
            })
            .collect();
        let n = rows.len();
        let dims: Vec<String> = rows
            .iter()
            .map(|(_, _, held)| held.iter().map(|c| c.0).collect::<Vec<_>>().join(","))
            .collect();
        let rows = Rows {
            patch_row: Int64Array::from(rows.iter().map(|r| r.0).collect::<Vec<_>>()),
            resolver: PrimitiveArray::<UInt8Type>::from(vec![Resolver::File as u8; n]),
            ordinal: Int64Array::from(rows.iter().map(|r| r.1).collect::<Vec<_>>()),
            source_path: StringArray::from_iter_values(rows.iter().map(|r| format!("f{}.h5", r.0))),
            source_format: StringArray::from(vec!["DASDAE"; n]),
            source_version: StringArray::from(vec!["1"; n]),
            source_patch_key: StringArray::from(vec![""; n]),
            mtime_ns: Int64Array::from(vec![Some(0); n]),
            size_bytes: Int64Array::from(vec![Some(0); n]),
            dims: StringArray::from_iter_values(dims),
            dtype: StringArray::from(vec!["f4"; n]),
            data_size: Int64Array::from(vec![Some(0); n]),
            modified: BooleanArray::from(vec![false; n]),
            forgot: BooleanArray::from(vec![false; n]),
            emptied: BooleanArray::from(vec![false; n]),
            attrs_complete: BooleanArray::from(vec![true; n]),
        };
        Relation {
            rows,
            coords,
            attrs: vec![],
            defs: Arc::new(defs),
            side: Arc::new(Side::default()),
        }
    }

    #[test]
    fn round_trip_keeps_rows_defs_and_side() {
        let rel = sample();
        let back = decode(&encode(&rel)).expect("decodes");
        assert_eq!(back.len(), 2);
        assert_eq!(back.rows.source_path.value(1), "memorypatch://x");
        assert!(back.rows.mtime_ns.is_null(1));
        assert_eq!(back.defs.items, rel.defs.items);
        assert_eq!(back.side.get(7), rel.side.get(7));
        assert!(back.coords[0].held(0) && !back.coords[0].held(1));
        assert!(decode(&encode(&rel)[..10]).is_err());
    }

    #[test]
    fn malformed_structures_are_refused() {
        let broken: [fn(&mut Relation); 6] = [
            |rel| rel.rows.ordinal = Int64Array::from(vec![0]),
            |rel| rel.rows.resolver = PrimitiveArray::<UInt8Type>::from(vec![0, 9]),
            |rel| rel.coords[0].def = UInt32Array::from(vec![Some(5), None]),
            |rel| rel.coords[0].lo = Bounds::Str(StringArray::from(vec!["a", "b"])),
            |rel| rel.attrs[0].values = AttrValues::Num(Float64Array::from(vec![1.0, 2.0])),
            |rel| rel.coords[0].den = Int64Array::from(vec![Some(0), None]),
        ];
        assert!(whole(&sample()));
        for (k, breaks) in broken.iter().enumerate() {
            let mut rel = sample();
            breaks(&mut rel);
            assert!(!whole(&rel), "case {k}");
        }
        let mut short = sample();
        broken[0](&mut short);
        assert!(decode(&encode(&short)).is_err());
    }

    /// The sample with a text coordinate on the first row, and attrs of
    /// the bool, time and duration kinds.
    fn every_kind() -> Relation {
        let mut rel = sample();
        let mut defs = (*rel.defs).clone();
        let code = defs.code(Def {
            key: Arc::from("fp:txt"),
            family: Family::Str,
            dtype: Some(Arc::from("<U1")),
            len: Some(2),
            units: None,
            exact: false,
            min: Some(Bound::Str(Arc::from("a"))),
            max: Some(Bound::Str(Arc::from("b"))),
            step: None,
            terms: None,
            float: None,
            run_count: None,
            direction: None,
            runs: vec![],
        });
        rel.coords.push(CoordCol::of_defs(
            Arc::from("channel"),
            Family::Str,
            vec![Some(code), None],
            vec![Some(Arc::from("channel")), None],
            vec![Some(Arc::from("<U1")), None],
            &defs,
        ));
        rel.defs = Arc::new(defs);
        let col = |name: &str, kind, values| AttrCol {
            name: Arc::from(name),
            kind,
            units: None,
            values,
        };
        rel.attrs.extend([
            col(
                "flag",
                Kind::Bool,
                AttrValues::Bool(BooleanArray::from(vec![Some(true), None])),
            ),
            col(
                "stamp",
                Kind::Time,
                AttrValues::Ticks(Int64Array::from(vec![Some(5), None])),
            ),
            col(
                "span",
                Kind::Dur,
                AttrValues::Ticks(Int64Array::from(vec![None, Some(-3)])),
            ),
        ]);
        rel
    }

    #[test]
    fn round_trip_keeps_text_bounds_and_every_attr_kind() {
        let rel = every_kind();
        let back = decode(&encode(&rel)).expect("decodes");
        let text = &back.coords[1];
        assert_eq!((text.family, &*text.name), (Family::Str, "channel"));
        assert_eq!(text.lo.get(0), Some(Bound::Str(Arc::from("a"))));
        assert_eq!(text.hi.get(0), Some(Bound::Str(Arc::from("b"))));
        assert!(text.lo.is_null(1));
        assert_eq!(back.defs.items, rel.defs.items);
        let kinds: Vec<_> = back.attrs.iter().map(|a| (&*a.name, a.kind)).collect();
        assert_eq!(
            kinds,
            [
                ("tag", Kind::Str),
                ("flag", Kind::Bool),
                ("stamp", Kind::Time),
                ("span", Kind::Dur)
            ]
        );
        let shown: Vec<_> = back
            .attrs
            .iter()
            .map(|a| format!("{:?}", a.values))
            .collect();
        let given: Vec<_> = rel
            .attrs
            .iter()
            .map(|a| format!("{:?}", a.values))
            .collect();
        assert_eq!(shown, given);
    }

    #[test]
    fn unknown_tags_and_trailing_bytes_are_refused() {
        assert!(R(&[9]).bound().is_err());
        assert!(R(&[9]).bounds().is_err());
        // one row, valid, and a flag that is neither 0 nor 1
        let column = [&1u64.to_le_bytes()[..], &[1, 2]].concat();
        assert!(R(&column).bools().is_err() && R(&column[..8]).valid().is_err());
        for flag in [2, 255] {
            let bytes = [&[flag][..], &[0; 8]].concat();
            assert!(R(&bytes).opt_i64().is_err() && R(&bytes).opt_str().is_err());
        }
        assert!(family_of(9).is_err());
        let bytes = encode(&every_kind());
        let mut longer = bytes.clone();
        longer.push(0);
        assert!(decode(&longer).is_err());
        // the "tag" attr's kind, then its values' tag after no units
        let at = |bytes: &[u8], needle: &[u8]| {
            bytes
                .windows(needle.len())
                .position(|w| w == needle)
                .expect("found")
        };
        let kind = [&3u64.to_le_bytes()[..], b"str", &[0, 1]].concat();
        let mut tagged = bytes.clone();
        tagged[at(&bytes, &kind) + kind.len() - 1] = 9;
        assert!(decode(&tagged).is_err());
        let mut unknown = bytes.clone();
        unknown[at(&bytes, &kind) + 8] = b'x';
        assert!(decode(&unknown).is_err());
        // each family's code reads back as itself
        for f in [Family::Num, Family::Time, Family::Dur, Family::Str] {
            assert!(matches!(family_of(family_code(f)), Ok(x) if x == f));
        }
    }

    #[test]
    fn codes_and_denominators_at_their_limits() {
        let mut rel = sample();
        rel.coords[0].def = UInt32Array::from(vec![Some(1), None]);
        assert!(!whole(&rel), "a code one past the table");
        for (den, kept) in [(Some(3), true), (Some(0), false), (Some(-1), false)] {
            let mut rel = sample();
            rel.coords[0].den = Int64Array::from(vec![den, None]);
            assert_eq!(whole(&rel), kept, "{den:?}");
        }
        for (den, kept) in [(1, true), (0, false), (-1, false)] {
            let mut rel = sample();
            let mut defs = (*rel.defs).clone();
            defs.items[0].terms = Some((1, den, 0));
            rel.defs = Arc::new(defs);
            assert_eq!(whole(&rel), kept, "{den}");
        }
    }

    #[test]
    fn a_slice_carries_only_its_definitions() {
        let mut defs = Defs::default();
        let mk = |k: &str| Def {
            key: Arc::from(k),
            family: Family::Num,
            dtype: None,
            len: None,
            units: None,
            exact: false,
            min: None,
            max: None,
            step: None,
            terms: None,
            float: None,
            run_count: None,
            direction: None,
            runs: vec![],
        };
        let a = defs.code(mk("sum:a"));
        let b = defs.code(mk("sum:b"));
        let col = CoordCol::of_defs(
            Arc::from("x"),
            Family::Num,
            vec![Some(a), Some(b)],
            vec![None, None],
            vec![None, None],
            &defs,
        );
        let rel = Relation {
            rows: Rows {
                patch_row: Int64Array::from(vec![1, 2]),
                resolver: PrimitiveArray::<UInt8Type>::from(vec![1, 1]),
                ordinal: Int64Array::from(vec![0, 1]),
                source_path: StringArray::from(vec!["p", "q"]),
                source_format: StringArray::from(vec!["memory"; 2]),
                source_version: StringArray::from(vec![""; 2]),
                source_patch_key: StringArray::from(vec![""; 2]),
                mtime_ns: Int64Array::from(vec![None, None]),
                size_bytes: Int64Array::from(vec![None, None]),
                dims: StringArray::from(vec!["x"; 2]),
                dtype: StringArray::from(vec!["f8"; 2]),
                data_size: Int64Array::from(vec![1, 1]),
                modified: BooleanArray::from(vec![false; 2]),
                forgot: BooleanArray::from(vec![false; 2]),
                emptied: BooleanArray::from(vec![false; 2]),
                attrs_complete: BooleanArray::from(vec![true; 2]),
            },
            coords: vec![col],
            attrs: vec![],
            defs: Arc::new(defs),
            side: Arc::new(Side::default()),
        };
        let back = decode(&encode(&rel.take(&[1]))).expect("decodes");
        assert_eq!(back.defs.items.len(), 1);
        assert_eq!(&*back.defs.items[0].key, "sum:b");
    }
}
