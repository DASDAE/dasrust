//! A read patch's attrs, built as its reader builds the dict it validates:
//! the attrs its file's patches share, through the reader's unit steps,
//! then the patch's own fields over them; then `PatchAttrs`' fields in
//! order with their defaults, the rest after, and the ids the read stamps
//! from what they state (`_stamp_source_ids`). They are complete where the
//! class is plain `PatchAttrs` and it holds every value as given, and raw
//! otherwise. Moves to the core's `io::native` once the core's features
//! land.

use std::sync::Arc;

use dasrust_core::io::kernels::found::{Field, Fields, Payload, STORED_ORIGIN_ID, Then};
use dasrust_core::io::value::Value as H5Value;
use dasrust_core::values::ids::read::Ids;
use dasrust_core::values::{DType, Num, TimeUnit};

use crate::attrs::{Attrs, Value, base_attrs as base};

/// `PatchAttrs`' `max_length` of a tag.
const TAG_CHARS: usize = 100;

/// Names every attrs class takes off: the patch's dims, and the ids' old
/// names, whose values the stamped ids replace.
const TAKEN_OFF: [&str; 3] = ["dims", "patch_id", "processing_id"];

/// The dims a file's labels were snapped on, which a read stamps its ids
/// from, then drops, as it does `STORED_ORIGIN_ID`.
const SNAPPED_DIMS: &str = "_snapped_dims";

/// What a patch's attrs state of its read, as `_stamp_source_ids` reads
/// them: the origin id its file stores (else empty); the data id beside
/// it, None where dascore mints a random one; and the dims its labels were
/// snapped on.
#[derive(Default)]
pub struct Stated {
    pub stored: String,
    pub given: Option<String>,
    pub snapped: Option<String>,
}

/// The numpy dtypes of a patch's numbers, by name, as `dtype.str` names
/// them (`np.asarray(value).dtype.str`).
pub type Dtypes = Vec<(String, String)>;

/// Attrs being built: each value, with a number's numpy dtype, and whether
/// `PatchAttrs` holds them as given.
#[derive(Default)]
struct Built {
    entries: Vec<(String, Value, Option<DType>)>,
    plain: bool,
}

impl Built {
    fn set(&mut self, name: &str, value: Value) {
        self.set_typed(name, value, None);
    }

    fn set_typed(&mut self, name: &str, value: Value, dtype: Option<DType>) {
        match self.entries.iter_mut().find(|(n, ..)| n == name) {
            Some((_, held, typed)) => (*held, *typed) = (value, dtype),
            None => self.entries.push((name.to_string(), value, dtype)),
        }
    }

    fn get(&self, name: &str) -> Option<&Value> {
        self.entries
            .iter()
            .find(|(n, ..)| n == name)
            .map(|(_, v, _)| v)
    }

    fn remove(&mut self, name: &str) -> Option<(Value, Option<DType>)> {
        let at = self.entries.iter().position(|(n, ..)| n == name)?;
        let (_, value, dtype) = self.entries.remove(at);
        Some((value, dtype))
    }

    /// What the attrs state of their read: each name's text, empty where
    /// it is unset or empty; the data id only beside a stored origin id.
    fn stated(&self) -> Result<Stated, String> {
        let text = |name: &str| match self.get(name) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Str(s)) => Ok(Some(s.to_string())),
            Some(_) => Err(format!("a stated {name} that is not text")),
        };
        // an id unstated takes the value of its old name
        let id = |name: &str, old: &str| match self.get(name) {
            Some(_) => text(name),
            None => text(old),
        };
        let stored = text(STORED_ORIGIN_ID)?.unwrap_or_default();
        let origin = id("origin_id", "patch_id")?.unwrap_or_default();
        let data = id("data_id", "processing_id")?.unwrap_or_default();
        let given = match (stored.is_empty(), origin.is_empty() && data.is_empty()) {
            (true, _) => Some(String::new()),
            // `with_ids` mints both ids of attrs naming neither
            (false, true) => None,
            (false, false) => Some(data),
        };
        let snapped = text(SNAPPED_DIMS)?;
        Ok(Stated {
            stored,
            given,
            snapped,
        })
    }

    /// Each field set in turn, as the reader puts them in its dict; a
    /// value the API cannot hold is left out, and the attrs then raw.
    fn fill(&mut self, fields: &Fields) {
        for (name, field) in &fields.0 {
            let own = base().iter().any(|(n, _)| n == name);
            match value(field, own) {
                Some((value, plain)) => {
                    self.plain &= plain;
                    self.set_typed(name, value, dtype_of(field));
                }
                // units that do not read leave the attr out (`parse_units`)
                None if matches!(field, Field::Units(..)) => {
                    self.remove(name);
                }
                None => self.plain = false,
            }
        }
    }

    /// `convert_attr_units(attrs, name, to, from_units=from)`: the units
    /// the attr is stated in taken off. Where it states units it is
    /// converted, as only units that agree are here: their value is made a
    /// float; other units are kept beside it, and the attrs left raw.
    fn convert(&mut self, then: &Then) {
        let units_name = format!("{}_units", then.name);
        let units = match self.remove(&units_name) {
            Some((Value::Str(s), _)) if !s.is_empty() => s.to_string(),
            _ => then.from.to_string(),
        };
        let stated = self.get(then.name).filter(|v| **v != Value::Null);
        let Some(stated) = stated.cloned() else {
            return;
        };
        if units.is_empty() {
            return;
        }
        self.plain = false;
        match (units == then.to, float(&stated)) {
            (true, Some(x)) => self.set_typed(then.name, Value::Float(x), Some(DType::F64)),
            _ => self.set(&units_name, Value::from(units)),
        }
    }
}

/// A number or text `float(value)` reads.
fn float(value: &Value) -> Option<f64> {
    match value {
        Value::Int(i) => Some(*i as f64),
        Value::Float(x) => Some(*x),
        Value::Str(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// A field's value, and whether `PatchAttrs` holds it as given, of one of
/// its own fields or another; None where it is left out.
fn value(field: &Field, own: bool) -> Option<(Value, bool)> {
    Some(match field {
        Field::Text(t) => (Value::from(t.as_str()), true),
        Field::Float(x) => (Value::Float(*x), true),
        Field::Int(i) => (Value::Int(i64::try_from(*i).ok()?), true),
        Field::Bool(b) => (Value::Bool(*b), true),
        Field::None => (Value::Null, true),
        // a list held as stated is the history
        Field::Texts(t) | Field::List(t) => (
            Value::List(t.iter().map(|x| x.as_str().into()).collect()),
            own && matches!(field, Field::List(_)),
        ),
        Field::Quantity(t) | Field::Unit(t) => (Value::from(t.as_str()), false),
        // the text, else the other spelling (`parse_units`, unparsed here)
        Field::Units(text, other) => {
            let text = Some(text).filter(|t| !t.is_empty());
            let found = text.or(other.as_ref()).filter(|t| !t.is_empty())?;
            (Value::from(found.as_str()), false)
        }
        // `PatchAttrs` unpacks an array of one element for names not its own
        Field::Attr(stated, unpack) => attribute(stated, *unpack || !own)?,
    })
}

/// The numpy dtype of a field's number, as `PatchAttrs` holds it: a Python
/// int's or float's, or the numpy scalar's an attribute gives, an array of
/// one element unpacked to its element; None for any other.
fn dtype_of(field: &Field) -> Option<DType> {
    let num = match field {
        Field::Float(x) => Num::PyFloat(*x),
        Field::Int(i) => Num::PyInt(*i),
        Field::Attr(H5Value::Number(n), _) => *n,
        Field::Attr(H5Value::Numbers(store), _) if store.len() == 1 => {
            store.column()?.nums().next()?
        }
        _ => return None,
    };
    Some(num.dtype()).filter(|d| matches!(d, DType::Int(_) | DType::Float(_)))
}

/// An attribute's value as h5py gives it, `unbyte`d: an array of one
/// element as that element, held as given where it is unpacked; any other
/// as a list, which `PatchAttrs` refuses.
fn attribute(stated: &H5Value, unpacked: bool) -> Option<(Value, bool)> {
    if let Some(text) = stated.text() {
        return Some((Value::from(text), true));
    }
    let items: Vec<Value> = match stated {
        H5Value::Number(n) => return number(*n).map(|v| (v, true)),
        H5Value::Numbers(store) => store.column()?.nums().map(number).collect::<Option<_>>()?,
        H5Value::Strings { items, .. } => items
            .iter()
            .map(|b| String::from_utf8(b.clone()).ok().map(Value::from))
            .collect::<Option<_>>()?,
        _ => return None,
    };
    match <[Value; 1]>::try_from(items) {
        Ok([one]) => Some((one, unpacked)),
        Err(items) => Some((Value::List(items), false)),
    }
}

/// A numpy scalar as a value: times in nanoseconds, None for one in a finer
/// unit.
fn number(n: Num) -> Option<Value> {
    Some(match n {
        Num::Time(_, ty) if ty.unit > TimeUnit::Ns => return None,
        Num::Bool(b) => Value::Bool(b),
        Num::Int(i, _) | Num::PyInt(i) => Value::Int(i64::try_from(i).ok()?),
        Num::Float(x, _) | Num::PyFloat(x) => Value::Float(x),
        Num::Time(_, ty) if ty.delta => Value::Duration(n.ns_ticks()?),
        Num::Time(..) => Value::Time(n.ns_ticks()?),
    })
}

/// The value `PatchAttrs` holds of a field of its own, where it holds it
/// as given: no units for empty text.
fn kept(name: &str, value: Value) -> (Value, bool) {
    let as_given = match (name, &value) {
        ("data_units", Value::Str(s)) if s.is_empty() => return (Value::Null, true),
        ("data_type" | "data_category" | "origin_id" | "data_id", Value::Str(_)) => true,
        ("data_units", Value::Null) | ("history", Value::List(_)) => true,
        ("acquisition_key", Value::Str(s)) => s.is_empty(),
        ("tag", Value::Str(s)) => s.chars().count() <= TAG_CHARS,
        _ => false,
    };
    (value, as_given)
}

/// A patch's attrs: the file's shared ones through `then`, the payload's
/// fields over them, `PatchAttrs`' fields first with their defaults, and
/// the ids `stamp` gives of what they state, with the ids and the dtypes
/// of its numbers. Refused, with why, where a name the ids are stamped
/// from holds other than text.
pub fn attrs(
    shared: &Fields,
    then: &[Then],
    payload: &Payload,
    stamp: impl FnOnce(&Stated) -> Ids,
) -> Result<(Attrs, Ids, Dtypes), String> {
    // a payload of known names only keeps those its class takes
    let mut built = Built {
        plain: payload.class == "PatchAttrs" && !payload.known,
        ..Built::default()
    };
    built.fill(shared);
    for step in then {
        built.convert(step);
    }
    built.fill(&payload.fields);
    let stated = built.stated()?;
    let mut ids = stamp(&stated);
    // a data id dascore mints at random is left out, the attrs raw
    if stated.given.is_none() {
        ids.data_id.clear();
        built.plain = false;
    }
    let mut entries: Vec<(Arc<str>, Value)> = vec![];
    let mut dtypes: Dtypes = vec![];
    for (name, default) in base() {
        let value = match built.remove(name) {
            Some((v, _)) => {
                let (v, as_given) = kept(name, v);
                built.plain &= as_given;
                v
            }
            None => default,
        };
        entries.push((name.into(), value));
    }
    let big_endian = cfg!(target_endian = "big");
    for (name, value, dtype) in built.entries {
        if TAKEN_OFF.contains(&name.as_str()) || [STORED_ORIGIN_ID, SNAPPED_DIMS].contains(&&*name)
        {
            continue;
        }
        // coordinates as attrs, which `PatchAttrs` refuses
        built.plain &= name != "coords";
        if let Some(dtype) = dtype.filter(|_| matches!(value, Value::Int(_) | Value::Float(_))) {
            dtypes.push((name.clone(), dtype.descr(big_endian)));
        }
        entries.push((name.into(), value));
    }
    for (name, id) in [("origin_id", &ids.origin_id), ("data_id", &ids.data_id)] {
        let at = entries.iter().position(|(n, _)| &**n == name);
        entries[at.expect("a field of PatchAttrs")].1 = Value::from(id.as_str());
    }
    Ok((Attrs::stated(entries, built.plain), ids, dtypes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dasrust_core::io::kernels::found::Make;

    fn payload(class: &'static str, fields: Vec<(&str, Field)>) -> Payload {
        Payload {
            class: class.into(),
            make: Make::Dict,
            fields: Fields(fields.into_iter().map(|(n, f)| (n.into(), f)).collect()),
            known: false,
        }
    }

    /// The attrs built, stamped with ids of their own.
    fn built(shared: &Fields, then: &[Then], payload: &Payload) -> Attrs {
        let ids = |_: &Stated| Ids {
            origin_id: "o".into(),
            data_id: "d".into(),
        };
        attrs(shared, then, payload, ids).unwrap().0
    }

    #[test]
    fn numbers_keep_the_dtypes_numpy_gives_them() {
        use dasrust_core::values::dtype::{FloatTy, IntTy};
        let fields = vec![
            (
                "gain",
                Field::Attr(H5Value::Number(Num::Float(1.25, FloatTy::F32)), false),
            ),
            (
                "count",
                Field::Attr(H5Value::Number(Num::Int(7, IntTy::I16)), false),
            ),
            ("rate", Field::Float(100.0)),
            ("taps", Field::Int(3)),
            ("name", Field::Text("x".into())),
        ];
        let ids = |_: &Stated| Ids {
            origin_id: "o".into(),
            data_id: "d".into(),
        };
        let fields = payload("PatchAttrs", fields);
        let (_, _, dtypes) = attrs(&Fields::default(), &[], &fields, ids).unwrap();
        let named: Vec<(&str, &str)> = dtypes.iter().map(|(n, d)| (&**n, &**d)).collect();
        assert_eq!(
            named,
            [
                ("gain", "<f4"),
                ("count", "<i2"),
                ("rate", "<f8"),
                ("taps", "<i8")
            ]
        );
    }

    fn names(attrs: &Attrs) -> Vec<&str> {
        attrs.iter().map(|(n, _)| n).collect()
    }

    #[test]
    fn own_fields_come_first_with_their_defaults_and_ids() {
        let fields = vec![
            ("sample_rate", Field::Float(100.0)),
            ("tag", Field::Text("XX.00.HHZ".into())),
        ];
        let made = built(&Fields::default(), &[], &payload("PatchAttrs", fields));
        assert!(made.is_complete());
        assert_eq!(
            names(&made)[..5],
            [
                "data_type",
                "data_category",
                "data_units",
                "acquisition_key",
                "tag"
            ]
        );
        assert_eq!(names(&made)[8], "sample_rate");
        assert_eq!(made.get("tag"), Some(&Value::from("XX.00.HHZ")));
        assert_eq!(made.get("history"), Some(&Value::List(vec![])));
        assert_eq!(made.get("data_id"), Some(&Value::from("d")));
    }

    #[test]
    fn the_ids_are_stamped_from_what_the_attrs_state_which_is_dropped() {
        let fields = vec![
            ("_stored_origin_id", Field::Text("saved".into())),
            ("data_id", Field::Text("given".into())),
            ("_snapped_dims", Field::Text("time".into())),
        ];
        let mut seen = None;
        let stamp = |s: &Stated| {
            seen = Some((s.stored.clone(), s.given.clone(), s.snapped.clone()));
            Ids {
                origin_id: s.stored.clone(),
                data_id: s.given.clone().unwrap_or_default(),
            }
        };
        let fields = payload("PatchAttrs", fields);
        let (made, ..) = attrs(&Fields::default(), &[], &fields, stamp).unwrap();
        let stated = ("saved".into(), Some("given".into()), Some("time".into()));
        assert_eq!(seen, Some(stated));
        assert_eq!(made.get("origin_id"), Some(&Value::from("saved")));
        assert_eq!(made.get("data_id"), Some(&Value::from("given")));
        assert!(made.get("_stored_origin_id").is_none() && made.get("_snapped_dims").is_none());
        assert!(made.is_complete());
        // a data id stated with no stored origin id is the read's to stamp
        let alone = payload("PatchAttrs", vec![("data_id", Field::Text("given".into()))]);
        let none = || Ids {
            origin_id: String::new(),
            data_id: String::new(),
        };
        let given = |s: &Stated| {
            assert_eq!(s.given.as_deref(), Some(""));
            none()
        };
        attrs(&Fields::default(), &[], &alone, given).unwrap();
        // a stored origin id alone: dascore mints the data id at random
        let minted = payload(
            "PatchAttrs",
            vec![("_stored_origin_id", Field::Text("s".into()))],
        );
        let stamp = |s: &Stated| Ids {
            origin_id: s.stored.clone(),
            data_id: s.stored.clone(),
        };
        let (made, ids, _) = attrs(&Fields::default(), &[], &minted, stamp).unwrap();
        assert_eq!(ids.data_id, "");
        assert_eq!(made.get("data_id"), Some(&Value::from("")));
        assert!(!made.is_complete());
        let number = payload("PatchAttrs", vec![("_snapped_dims", Field::Int(3))]);
        let refused = attrs(&Fields::default(), &[], &number, |_| none());
        assert!(refused.is_err());
    }

    #[test]
    fn another_class_or_a_coerced_value_is_raw() {
        let plain = vec![("tag", Field::Text("a".into()))];
        let other = built(&Fields::default(), &[], &payload("FebusPatchAttrs", plain));
        assert!(!other.is_complete());
        let units = vec![("data_units", Field::Text("m/s".into()))];
        let made = built(&Fields::default(), &[], &payload("PatchAttrs", units));
        assert!(!made.is_complete());
        assert_eq!(made.get("data_units"), Some(&Value::from("m/s")));
        let long = vec![("tag", Field::Text("x".repeat(101)))];
        let made = built(&Fields::default(), &[], &payload("PatchAttrs", long));
        assert!(!made.is_complete());
    }

    #[test]
    fn units_that_agree_convert_and_others_stay_beside_their_value() {
        let shared = Fields(vec![
            ("gauge_length".into(), Field::Int(10)),
            ("gauge_length_units".into(), Field::Text("m".into())),
            ("pulse_width".into(), Field::Float(20.0)),
            ("pulse_width_units".into(), Field::Text("ns".into())),
        ]);
        let then = [
            Then {
                name: "gauge_length",
                to: "m",
                from: "",
            },
            Then {
                name: "pulse_width",
                to: "s",
                from: "",
            },
        ];
        let made = built(&shared, &then, &payload("X", vec![]));
        assert_eq!(made.get("gauge_length"), Some(&Value::Float(10.0)));
        assert_eq!(made.get("gauge_length_units"), None);
        assert_eq!(made.get("pulse_width"), Some(&Value::Float(20.0)));
        assert_eq!(made.get("pulse_width_units"), Some(&Value::from("ns")));
    }

    #[test]
    fn one_element_arrays_unpack_for_extras_and_where_the_reader_unpacks() {
        let one = H5Value::Strings {
            vlen: true,
            width: 0,
            items: vec![b"a".to_vec()],
            shape: vec![1],
        };
        assert_eq!(attribute(&one, true), Some((Value::from("a"), true)));
        let two = H5Value::Strings {
            vlen: true,
            width: 0,
            items: vec![b"a".to_vec(), b"b".to_vec()],
            shape: vec![2],
        };
        let listed = Value::List(vec!["a".into(), "b".into()]);
        assert_eq!(attribute(&two, true), Some((listed, false)));
        let field = |unpack| {
            payload(
                "PatchAttrs",
                vec![("tag", Field::Attr(one.clone(), unpack))],
            )
        };
        let packed = built(&Fields::default(), &[], &field(false));
        assert!(!packed.is_complete());
        assert!(built(&Fields::default(), &[], &field(true)).is_complete());
        let extra = payload(
            "PatchAttrs",
            vec![("gain", Field::Attr(one.clone(), false))],
        );
        assert!(built(&Fields::default(), &[], &extra).is_complete());
    }
}
