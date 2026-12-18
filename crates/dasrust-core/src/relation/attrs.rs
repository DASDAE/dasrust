//! Attr columns: one per attr name and value kind, as the index holds them.

use std::sync::Arc;

use arrow_array::{Array, BooleanArray, Float64Array, Int64Array, StringArray, UInt32Array};

use super::take;

/// An attr value's kind, as the index's `value_kind` names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Num,
    Str,
    Bool,
    Time,
    Dur,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Num => "num",
            Kind::Str => "str",
            Kind::Bool => "bool",
            Kind::Time => "time",
            Kind::Dur => "dur",
        }
    }

    pub fn parse(name: &str) -> Option<Kind> {
        Some(match name {
            "num" => Kind::Num,
            "str" => Kind::Str,
            "bool" => Kind::Bool,
            "time" => Kind::Time,
            "dur" => Kind::Dur,
            _ => return None,
        })
    }
}

/// One kind's values.
#[derive(Clone, Debug)]
pub enum AttrValues {
    Num(Float64Array),
    Str(StringArray),
    Bool(BooleanArray),
    /// Nanoseconds, absolute for `Time`, a duration for `Dur`.
    Ticks(Int64Array),
}

impl AttrValues {
    pub fn is_valid(&self, i: usize) -> bool {
        match self {
            AttrValues::Num(a) => a.is_valid(i),
            AttrValues::Str(a) => a.is_valid(i),
            AttrValues::Bool(a) => a.is_valid(i),
            AttrValues::Ticks(a) => a.is_valid(i),
        }
    }

    /// Whether row `i` states a value: not null, NaN or "".
    pub fn states(&self, i: usize) -> bool {
        match self {
            AttrValues::Num(a) => a.is_valid(i) && !a.value(i).is_nan(),
            AttrValues::Str(a) => a.is_valid(i) && !a.value(i).is_empty(),
            AttrValues::Bool(a) => a.is_valid(i),
            AttrValues::Ticks(a) => a.is_valid(i),
        }
    }

    fn take(&self, i: &UInt32Array) -> AttrValues {
        match self {
            AttrValues::Num(a) => AttrValues::Num(take(a, i)),
            AttrValues::Str(a) => AttrValues::Str(take(a, i)),
            AttrValues::Bool(a) => AttrValues::Bool(take(a, i)),
            AttrValues::Ticks(a) => AttrValues::Ticks(take(a, i)),
        }
    }
}

/// One attr name in one kind.
#[derive(Clone, Debug)]
pub struct AttrCol {
    pub name: Arc<str>,
    pub kind: Kind,
    /// The canonical units of a number kind.
    pub units: Option<Arc<str>>,
    pub values: AttrValues,
}

impl AttrCol {
    /// How many rows it holds.
    pub fn values_len(&self) -> usize {
        match &self.values {
            AttrValues::Num(a) => a.len(),
            AttrValues::Str(a) => a.len(),
            AttrValues::Bool(a) => a.len(),
            AttrValues::Ticks(a) => a.len(),
        }
    }

    pub fn take(&self, i: &UInt32Array) -> AttrCol {
        AttrCol {
            name: self.name.clone(),
            kind: self.kind,
            units: self.units.clone(),
            values: self.values.take(i),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_read_back_by_their_names() {
        for kind in [Kind::Num, Kind::Str, Kind::Bool, Kind::Time, Kind::Dur] {
            assert_eq!(Kind::parse(kind.name()), Some(kind));
        }
        assert_eq!(Kind::parse("timedelta"), None);
    }
}
