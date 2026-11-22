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
use super::{AttrCol, AttrValues, Bounds, CoordCol, Family, Kind, Relation, Rows};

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
    pub(crate) fn ints(&mut self, a: &Int64Array) {
        self.valid(a);
        for i in 0..a.len() {
            self.i64(if a.is_valid(i) { a.value(i) } else { 0 });
        }
    }
    pub(crate) fn floats(&mut self, a: &Float64Array) {
        self.valid(a);
        for i in 0..a.len() {
            self.f64(if a.is_valid(i) { a.value(i) } else { 0.0 });
        }
    }
    pub(crate) fn bools(&mut self, a: &BooleanArray) {
        self.valid(a);
        for i in 0..a.len() {
            self.u8(u8::from(a.is_valid(i) && a.value(i)));
        }
    }
    pub(crate) fn codes(&mut self, a: &UInt32Array) {
        self.valid(a);
        for i in 0..a.len() {
            self.u64(if a.is_valid(i) {
                u64::from(a.value(i))
            } else {
                0
            });
        }
    }
    pub(crate) fn strs(&mut self, a: &StringArray) {
        self.valid(a);
        for i in 0..a.len() {
            self.str(if a.is_valid(i) { a.value(i) } else { "" });
        }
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
    pub(crate) fn len(&mut self) -> Read<usize> {
        usize::try_from(self.u64()?).map_err(|_| Malformed)
    }
    pub(crate) fn str(&mut self) -> Read<String> {
        let n = self.len()?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| Malformed)
    }
    pub(crate) fn opt_str(&mut self) -> Read<Option<Arc<str>>> {
        Ok(if self.u8()? == 1 {
            Some(Arc::from(self.str()?))
        } else {
            None
        })
    }
    pub(crate) fn opt_i64(&mut self) -> Read<Option<i64>> {
        Ok(if self.u8()? == 1 {
            Some(self.i64()?)
        } else {
            None
        })
    }
    pub(crate) fn valid(&mut self) -> Read<Vec<bool>> {
        let n = self.len()?;
        Ok(self.take(n)?.iter().map(|&x| x == 1).collect())
    }
    pub(crate) fn ints(&mut self) -> Read<Int64Array> {
        let valid = self.valid()?;
        let mut out = vec![];
        for v in valid {
            let x = self.i64()?;
            out.push(v.then_some(x));
        }
        Ok(Int64Array::from(out))
    }
    pub(crate) fn floats(&mut self) -> Read<Float64Array> {
        let valid = self.valid()?;
        let mut out = vec![];
        for v in valid {
            let x = self.f64()?;
            out.push(v.then_some(x));
        }
        Ok(Float64Array::from(out))
    }
    pub(crate) fn bools(&mut self) -> Read<BooleanArray> {
        let valid = self.valid()?;
        let mut out = vec![];
        for v in valid {
            let x = self.u8()? == 1;
            out.push(v.then_some(x));
        }
        Ok(BooleanArray::from(out))
    }
    pub(crate) fn codes(&mut self) -> Read<UInt32Array> {
        let valid = self.valid()?;
        let mut out = vec![];
        for v in valid {
            let x = u32::try_from(self.u64()?).map_err(|_| Malformed)?;
            out.push(v.then_some(x));
        }
        Ok(UInt32Array::from(out))
    }
    pub(crate) fn strs(&mut self) -> Read<StringArray> {
        let valid = self.valid()?;
        let mut out = vec![];
        for v in valid {
            let x = self.str()?;
            out.push(v.then_some(x));
        }
        Ok(StringArray::from(out))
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

fn family_code(f: Family) -> u8 {
    match f {
        Family::Num => 0,
        Family::Time => 1,
        Family::Dur => 2,
        Family::Str => 3,
    }
}

fn family_of(x: u8) -> Read<Family> {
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
    let mut side = Side::default();
    for &row in rel.rows.patch_row.values().iter() {
        side.insert(row, rel.side.get(row));
    }
    Relation {
        rows: rel.rows.clone(),
        coords,
        attrs: rel.attrs.clone(),
        defs: Arc::new(defs),
        side: Arc::new(side),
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
        w.bools(&c.exact);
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
        w.opt_i64(d.run_count);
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
            exact: r.bools()?,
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
    for _ in 0..r.len()? {
        let key = Arc::from(r.str()?);
        let family = family_of(r.u8()?)?;
        let dtype = r.opt_str()?;
        let len = r.opt_i64()?;
        let units = r.opt_str()?;
        let exact = r.u8()? == 1;
        let (min, max, step) = (r.bound()?, r.bound()?, r.bound()?);
        let terms = if r.u8()? == 1 {
            Some((r.i64()?, r.i64()?, r.i64()?))
        } else {
            None
        };
        let run_count = r.opt_i64()?;
        let mut runs = vec![];
        for _ in 0..r.len()? {
            runs.push(RunRow {
                count: r.i64()?,
                min: r.bound()?,
                max: r.bound()?,
                step: r.bound()?,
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
            run_count,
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
    if !r.0.is_empty() {
        return Err(Malformed);
    }
    Ok(Relation {
        rows,
        coords,
        attrs,
        defs: Arc::new(defs),
        side: Arc::new(side),
    })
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
            run_count: Some(1),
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
            run_count: None,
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
