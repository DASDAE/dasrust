//! A processing call as dascore spells it: the line the history gains
//! (`_call_str`) and the operation's id (`PatchProcessor.operation_id`).

use dasrust_core::coords::Coord;
use dasrust_core::units::{self, registry::Reads};
use dasrust_core::values::Column;
use dasrust_core::values::ids::Json;
use dasrust_core::values::listed::{listed, listed_of};
use dasrust_core::values::text::py_repr;

use super::amount::Amount;
use crate::error::Result;
use crate::ids;

/// An argument's value.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Arg {
    Null,
    Bool(bool),
    Int(i64),
    Text(String),
    Amount(Amount),
    Tuple(Vec<Arg>),
    /// An array of numbers or times of one axis.
    Labels(Column),
    /// A coordinate, as the history shows it, and its id.
    Coord(String, String),
}

impl From<Amount> for Arg {
    fn from(amount: Amount) -> Arg {
        Arg::Amount(amount)
    }
}

impl From<bool> for Arg {
    fn from(flag: bool) -> Arg {
        Arg::Bool(flag)
    }
}

impl From<usize> for Arg {
    fn from(count: usize) -> Arg {
        Arg::Int(count as i64)
    }
}

impl From<&str> for Arg {
    fn from(text: &str) -> Arg {
        Arg::Text(text.into())
    }
}

impl From<Option<&Amount>> for Arg {
    fn from(value: Option<&Amount>) -> Arg {
        value.map_or(Arg::Null, |amount| Arg::Amount(amount.clone()))
    }
}

impl Arg {
    /// A coordinate, shown as an array of its labels is, or where they are
    /// text, none, or of other than one axis, by the name of its class, as
    /// dascore shows what would be long.
    pub(super) fn of_coord(coord: &Coord) -> Result<Arg> {
        Ok(match coord {
            Coord::Text(text) => Arg::Coord("CoordString...".into(), text.id().into()),
            Coord::Numeric(held) if held.ndim() != 1 || held.is_blank() => {
                Arg::Coord("NumericCoord...".into(), held.id()?.into())
            }
            Coord::Numeric(held) => {
                let at = |places: &[i64]| Ok(held.index_values(places)?.nums().collect());
                let shown: Result<String> = listed_of(held.size(), at);
                Arg::Coord(shown?, held.id()?.into())
            }
        })
    }

    /// `_format_values`.
    fn shown(&self) -> String {
        match self {
            Arg::Null => "None".into(),
            Arg::Bool(true) => "True".into(),
            Arg::Bool(false) => "False".into(),
            Arg::Int(n) => n.to_string(),
            Arg::Text(text) => text.clone(),
            Arg::Amount(amount) => amount.shown(),
            Arg::Tuple(items) => {
                let items: Vec<String> = items.iter().map(Arg::shown).collect();
                format!("({})", items.join(","))
            }
            Arg::Labels(labels) => listed(labels),
            Arg::Coord(shown, _) => shown.clone(),
        }
    }

    /// As Python's `repr` shows it, in a message.
    pub(super) fn repr(&self) -> String {
        match self {
            Arg::Text(text) => py_repr(text),
            Arg::Amount(amount) => amount.repr(),
            Arg::Tuple(items) => {
                let items: Vec<String> = items.iter().map(Arg::repr).collect();
                format!("({})", items.join(", "))
            }
            Arg::Labels(labels) => format!("array({})", listed(labels)),
            _ => self.shown(),
        }
    }

    /// `encode`.
    fn json(&self) -> Json {
        match self {
            Arg::Null => Json::Null,
            Arg::Bool(b) => ids::tagged("$bool", Json::Bool(*b)),
            Arg::Int(n) => Json::Int((*n).into()),
            Arg::Text(text) => Json::str(text),
            Arg::Amount(amount) => match amount.parts() {
                (number, None) => ids::num_json(number),
                (number, Some(text)) => {
                    let read = units::times(number, text, &mut Reads::default());
                    let (number, units) = read.unwrap_or((number, text.into()));
                    let pair = vec![ids::num_json(number), Json::str(&units)];
                    ids::tagged("$quantity", Json::List(pair))
                }
            },
            Arg::Tuple(items) => Json::List(items.iter().map(Arg::json).collect()),
            Arg::Labels(labels) => {
                let descr = labels.dtype().descr(false);
                let held = ids::array_json(&descr, labels.len(), &labels.to_bytes());
                ids::tagged("$array", held)
            }
            Arg::Coord(_, id) => {
                ids::tagged("$id", Json::List(vec![Json::str("coord"), Json::str(id)]))
            }
        }
    }
}

/// A call of a processing method: dascore's name of it, the version of its
/// processor, and each argument, with whether it restates its default.
pub(super) struct Call {
    name: &'static str,
    version: &'static str,
    args: Vec<(String, Arg, bool)>,
}

impl Call {
    pub(super) fn new(name: &'static str, version: &'static str) -> Call {
        Call {
            name,
            version,
            args: vec![],
        }
    }

    pub(super) fn name(&self) -> &'static str {
        self.name
    }

    /// An argument dascore has no default for.
    pub(super) fn given(mut self, name: &str, value: impl Into<Arg>) -> Call {
        self.args.push((name.into(), value.into(), false));
        self
    }

    /// An argument with a default, which the id holds only where it differs.
    pub(super) fn option<A: Into<Arg>>(mut self, name: &str, value: A, default: A) -> Call {
        let (value, default) = (value.into(), default.into());
        let plain = value == default;
        self.args.push((name.into(), value, plain));
        self
    }

    /// The call as the history holds it: each argument not None, in order
    /// of its spelling.
    pub(super) fn line(&self) -> String {
        let mut args: Vec<String> = (self.args.iter())
            .filter(|(_, value, _)| *value != Arg::Null)
            .map(|(name, value, _)| format!("{name}={}", py_repr(&value.shown())))
            .collect();
        args.sort();
        format!("{}({})", self.name, args.join(","))
    }

    /// The id of the operation: its name, its version, and the arguments
    /// not at their defaults.
    pub(super) fn operation(&self) -> String {
        let args = (self.args.iter())
            .filter(|(_, _, plain)| !plain)
            .map(|(name, value, _)| (name.clone(), value.json()))
            .collect();
        ids::versioned(self.name, self.version, args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_default_is_shown_and_not_identified() {
        let call = |zerophase| {
            Call::new("pass_filter", "1.2")
                .given("time", Arg::Tuple(vec![Arg::Null, Arg::Int(10)]))
                .option("zerophase", zerophase, true)
        };
        assert_eq!(
            call(true).line(),
            "pass_filter(time='(None,10)',zerophase='True')"
        );
        let plain = Call::new("pass_filter", "1.2")
            .given("time", Arg::Tuple(vec![Arg::Null, Arg::Int(10)]));
        assert_eq!(call(true).operation(), plain.operation());
        assert_ne!(call(false).operation(), plain.operation());
    }
}
