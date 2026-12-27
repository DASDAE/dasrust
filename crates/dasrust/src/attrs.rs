//! A patch's attributes: named values in order, marked complete where they
//! equal what dascore's validated attrs would hold, raw otherwise.

use std::sync::Arc;

/// `dft`'s note of the dimensions transformed when the samples were last real,
/// null where they never were. Private, but of the samples, so a merge keeps
/// the null one member has.
pub(crate) const REAL_AFTER: &str = "_dft_real_after";

/// One attribute's value.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Arc<str>),
    /// Nanoseconds since the epoch.
    Time(i64),
    /// Nanoseconds.
    Duration(i64),
    List(Vec<Value>),
}

impl From<bool> for Value {
    fn from(value: bool) -> Value {
        Value::Bool(value)
    }
}

impl From<i64> for Value {
    fn from(value: i64) -> Value {
        Value::Int(value)
    }
}

impl From<f64> for Value {
    fn from(value: f64) -> Value {
        Value::Float(value)
    }
}

impl From<&str> for Value {
    fn from(value: &str) -> Value {
        Value::Str(value.into())
    }
}

impl From<String> for Value {
    fn from(value: String) -> Value {
        Value::Str(value.into())
    }
}

impl From<Vec<Value>> for Value {
    fn from(value: Vec<Value>) -> Value {
        Value::List(value)
    }
}

/// Attributes by name, in the order first given; cheap to clone, so a
/// selection shares its patch's.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Attrs {
    entries: Arc<Vec<(Arc<str>, Value)>>,
    complete: bool,
}

impl Attrs {
    /// No attributes, raw.
    pub fn new() -> Attrs {
        Attrs::default()
    }

    pub fn get(&self, name: &str) -> Option<&Value> {
        self.entries
            .iter()
            .find(|(n, _)| &**n == name)
            .map(|(_, v)| v)
    }

    /// Set an attribute, in its place where it is already held. A change
    /// leaves the attributes raw, as nothing here validates them.
    pub fn insert(&mut self, name: &str, value: impl Into<Value>) {
        let value = value.into();
        let entries = Arc::make_mut(&mut self.entries);
        match entries.iter_mut().find(|(n, _)| &**n == name) {
            Some((_, held)) => *held = value,
            None => entries.push((name.into(), value)),
        }
        self.complete = false;
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.entries.iter().map(|(n, v)| (&**n, v))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Whether these equal what dascore's validated attrs hold, defaults
    /// and ids included; raw attributes are only what was stated.
    pub fn is_complete(&self) -> bool {
        self.complete
    }

    /// These attributes with another data id, as complete as they were: an
    /// operation's stamp, which dascore's validated attrs take too.
    pub(crate) fn stamped(&self, data_id: String) -> Attrs {
        let mut out = self.clone();
        out.insert("data_id", data_id);
        out.complete = self.complete;
        out
    }

    /// These attributes with an operation's value of a field of dascore's
    /// attrs, as complete as they were; raw attributes without the field
    /// gain none.
    pub(crate) fn restated(&self, name: &str, value: Value) -> Attrs {
        if self.get(name).is_none_or(|held| *held == value) {
            return self.clone();
        }
        let mut out = self.clone();
        out.insert(name, value);
        out.complete = self.complete;
        out
    }

    /// These attributes with a field of an operation's own, as complete as
    /// they were, as `stamped`.
    pub(crate) fn noted(&self, name: &str, value: Value) -> Attrs {
        let mut out = self.clone();
        out.insert(name, value);
        out.complete = self.complete;
        out
    }

    /// These attributes without the fields an operation noted.
    pub(crate) fn without(&self, names: &[&str]) -> Attrs {
        let mut out = self.clone();
        Arc::make_mut(&mut out.entries).retain(|(name, _)| !names.contains(&&**name));
        out
    }

    /// These attributes with a line added to their history, as complete as
    /// they were, as `stamped`.
    pub(crate) fn recorded(&self, line: String) -> Attrs {
        let mut lines = match self.get("history") {
            Some(Value::List(lines)) => lines.clone(),
            // one string is the sequence of its characters, as in dascore
            Some(Value::Str(text)) => text.chars().map(|c| c.to_string().into()).collect(),
            _ => vec![],
        };
        lines.push(line.into());
        let mut out = self.clone();
        out.insert("history", lines);
        out.complete = self.complete;
        out
    }

    /// Attributes a read or a merge built, in order, complete where they
    /// equal dascore's validated ones.
    #[cfg(any(feature = "spool", feature = "readers"))]
    pub(crate) fn stated(entries: Vec<(Arc<str>, Value)>, complete: bool) -> Attrs {
        Attrs {
            entries: Arc::new(entries),
            complete,
        }
    }
}

/// `PatchAttrs`' own fields, in order, with their defaults. Checked against
/// the class by the tests.
pub fn base_attrs() -> [(&'static str, Value); 8] {
    let empty = || Value::from("");
    [
        ("data_type", empty()),
        ("data_category", empty()),
        ("data_units", Value::Null),
        ("acquisition_key", empty()),
        ("tag", empty()),
        ("history", Value::List(vec![])),
        ("origin_id", empty()),
        ("data_id", empty()),
    ]
}

impl<K: AsRef<str>, V: Into<Value>> FromIterator<(K, V)> for Attrs {
    /// Raw attributes; a name given again takes its last value.
    fn from_iter<I: IntoIterator<Item = (K, V)>>(items: I) -> Attrs {
        let mut out = Attrs::new();
        for (name, value) in items {
            out.insert(name.as_ref(), value);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_set_again_keeps_its_place() {
        let mut attrs: Attrs = [("tag", Value::from("a")), ("station", "STA".into())]
            .into_iter()
            .collect();
        attrs.insert("tag", "b");
        let names: Vec<&str> = attrs.iter().map(|(n, _)| n).collect();
        assert_eq!(names, ["tag", "station"]);
        assert_eq!(attrs.get("tag"), Some(&Value::from("b")));
        assert_eq!(attrs.get("network"), None);
    }

    #[test]
    fn a_clone_is_unchanged_by_the_original() {
        let mut attrs = Attrs::new();
        attrs.insert("tag", "a");
        let copy = attrs.clone();
        attrs.insert("tag", "b");
        assert_eq!(copy.get("tag"), Some(&Value::from("a")));
        assert!(!attrs.is_complete());
    }
}
