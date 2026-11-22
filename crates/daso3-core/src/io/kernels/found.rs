//! What a kernel finds in a file: each patch as its reader's `get_metadata`
//! describes it (coordinates, dtype, the attrs payload its attrs class
//! validates, the array source it names), and the snap warnings the reader
//! would give, held until the kernel succeeds.

use std::sync::Arc;

use crate::io::h5::{Result, Value};
use crate::lazy::source::Layout;
use crate::manager::CoordManager;

/// The unit string dascore spells a stored unit as, or None for none;
/// declined where the unit does not parse.
pub type Units<'a> = dyn FnMut(&str) -> Result<Option<Arc<str>>> + 'a;

/// A set of names a reader iterates. A set of text iterates in an order
/// the process's hash seed sets, and how the set was built, which only the
/// interpreter knows.
pub enum NameSet<'a> {
    /// `set(names) - set(minus[0]) - ...`, the first set built from a dict
    /// of the names (sized at once) where `dict` says, else one name at a
    /// time.
    Built {
        names: &'a [String],
        dict: bool,
        minus: &'a [&'a [&'a str]],
    },
    /// A set dascore holds, by its qualified name.
    Held(&'a str),
}

/// The order Python iterates a set of names in.
pub type SetOrder<'a> = dyn FnMut(NameSet<'_>) -> Result<Vec<String>> + 'a;

/// What a read's or scan's `snap` names (`should_snap`).
#[derive(Clone, Debug, PartialEq)]
pub enum Snap {
    All(bool),
    Names(Vec<String>),
}

impl Snap {
    pub fn names(&self, name: &str) -> bool {
        match self {
            Snap::All(on) => *on,
            Snap::Names(names) => names.iter().any(|n| n == name),
        }
    }
}

/// What a kernel reads a file under.
pub struct Ctx<'a> {
    pub snap: Snap,
    pub max_shift: f64,
    /// `str(max_shift)`, as warnings name it.
    pub max_shift_text: String,
    /// `max_index_runs`.
    pub limit: usize,
    pub units: &'a mut Units<'a>,
    pub sets: &'a mut SetOrder<'a>,
    /// Each snap warning, in order: the coordinate and why its labels stay.
    pub kept: Vec<(String, String)>,
    /// Whether the shared attrs pass through `drop_unheld_attrs`, which
    /// warns of each it skips, before `then`.
    pub held: bool,
}

/// One attr value as the reader puts it in the dict it validates.
#[derive(Clone, Debug)]
pub enum Field {
    /// An attribute's value as h5py gives it, `unbyte`d, and with its one
    /// element unpacked where flagged (`maybe_get_items`).
    Attr(Value, bool),
    Text(String),
    /// A Python float.
    Float(f64),
    /// A Python int.
    Int(i128),
    Bool(bool),
    None,
    /// A tuple of text.
    Texts(Vec<String>),
    /// Units text, kept where `parse_units` reads it, else the second
    /// spelling where that reads, else dropped.
    Units(String, Option<String>),
    /// `dascore.get_quantity(text)`, which raises where the text is not
    /// units.
    Quantity(String),
}

/// The attrs a reader builds: names in the dict's order, the last setting
/// of a name winning in its first place, as a Python dict keeps them.
#[derive(Clone, Debug, Default)]
pub struct Fields(pub Vec<(String, Field)>);

impl Fields {
    pub fn set(&mut self, name: &str, value: Field) {
        match self.0.iter_mut().find(|(n, _)| n == name) {
            Some((_, v)) => *v = value,
            None => self.0.push((name.to_string(), value)),
        }
    }

    pub fn get(&self, name: &str) -> Option<&Field> {
        self.0.iter().find(|(n, _)| n == name).map(|(_, v)| v)
    }

    pub fn remove(&mut self, name: &str) -> Option<Field> {
        let at = self.0.iter().position(|(n, _)| n == name)?;
        Some(self.0.remove(at).1)
    }

    /// Every field of `other` set over these (`a | b`, `a.update(b)`).
    pub fn extend(&mut self, other: Fields) {
        for (name, value) in other.0 {
            self.set(&name, value);
        }
    }
}

/// A step the shared attrs pass through in Python
/// (`convert_attr_units(attrs, name, to, from_units=from)`).
#[derive(Clone, Debug, PartialEq)]
pub struct Then {
    pub name: &'static str,
    pub to: &'static str,
    pub from: &'static str,
}

/// How the reader validates its attrs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Make {
    /// `cls(**attrs)`.
    Call,
    /// `cls.from_dict(attrs)`.
    FromDict,
    /// `cls.model_validate(attrs)`.
    Validate,
    /// The dict itself, given to `PatchMeta`.
    Dict,
}

/// A patch's attrs payload: the fields it adds to the file's shared ones.
#[derive(Clone, Debug)]
pub struct Payload {
    /// The attrs class: its module and name.
    pub class: (&'static str, &'static str),
    pub make: Make,
    pub fields: Fields,
    /// Only the fields the class takes are validated (`get_attr_names`).
    pub known: bool,
}

/// The `ArraySource` a reader names its patch's data with.
#[derive(Clone, Debug, PartialEq)]
pub enum Named {
    /// None.
    Nothing,
    /// `ArraySource(key=key)`.
    Key(String),
    /// `_dataset_source(dataset, key=key)`: the key, and where plain reads
    /// find the dataset's rows with its shape, where they do.
    Dataset(String, Option<(Layout, Vec<u64>)>),
}

impl Named {
    /// The key a read of the data names.
    pub fn key(&self) -> &str {
        match self {
            Named::Nothing => "",
            Named::Key(k) | Named::Dataset(k, _) => k,
        }
    }
}

/// One patch a kernel found.
pub struct Patch {
    pub coords: CoordManager,
    /// `str(dtype)` of the data.
    pub dtype: String,
    pub attrs: Payload,
    pub source: Named,
}

/// What a kernel found in a file: the attrs its patches share, which pass
/// through `then` once, as the reader builds them once per file; then each
/// patch.
#[derive(Default)]
pub struct Found {
    pub shared: Fields,
    pub then: Vec<Then>,
    pub patches: Vec<Patch>,
}

/// A dascore constant a kernel holds a copy of, for the tests to compare.
pub enum Constant {
    /// A dict, in order.
    Map(&'static [(&'static str, &'static str)]),
    /// A tuple, list or set.
    Names(&'static [&'static str]),
}
