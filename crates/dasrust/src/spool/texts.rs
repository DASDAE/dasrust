//! The labels a spool's rows hold of text coordinates: what a row states
//! of them, and its member where it does not.

use std::collections::HashMap;
use std::sync::Arc;

use dasrust_core::coords::Coord;
use dasrust_core::coords::string::StringCoord;
use dasrust_core::relation::{Bounds, CoordCol, Relation};

use super::Spool;
use crate::error::Result;
use crate::patch::Patch;

/// What a row holds of a text coordinate.
pub(crate) enum Held<'r> {
    /// No coordinate of the name.
    None,
    /// Labels that are all this one.
    One(&'r str),
    /// Labels only its member tells.
    Text(Arc<Text>),
    /// A coordinate of the name whose labels are no text.
    Numbers,
}

/// A member's labels.
pub(crate) struct Text {
    pub coord: Arc<StringCoord>,
    /// Those all alike as one, as a row states them (how many there are, its
    /// other dimensions tell).
    pub labels: Arc<[Box<[u8]>]>,
}

impl Text {
    fn of(coord: &Arc<StringCoord>) -> Text {
        let labels = coord.values();
        let alike = labels.windows(2).all(|pair| pair[0] == pair[1]);
        let count = if alike {
            labels.len().min(1)
        } else {
            labels.len()
        };
        Text {
            coord: coord.clone(),
            labels: labels[..count].into(),
        }
    }
}

/// What the labels a row keeps of a coordinate follow from (`Texts::alike`).
type Alike = Vec<u64>;

/// The labels of a spool's rows, each read from a member once for the rows
/// that keep the same.
pub(crate) struct Texts<'s> {
    spool: &'s Spool,
    rows: &'s Relation,
    /// The dimensions along which the rows' members are not cut alike, nor
    /// as the rows state.
    apart: &'s [String],
    /// The member last made, and its row.
    made: Option<(usize, Patch)>,
    read: HashMap<Alike, Arc<Text>>,
}

impl<'s> Texts<'s> {
    pub fn of(spool: &'s Spool, rows: &'s Relation, apart: &'s [String]) -> Texts<'s> {
        Texts {
            spool,
            rows,
            apart,
            made: None,
            read: HashMap::new(),
        }
    }

    /// What row `i` holds of the coordinate `name`, whose columns are
    /// `cols`.
    pub fn get(&mut self, (name, cols): (&str, &[&'s CoordCol]), i: usize) -> Result<Held<'s>> {
        let Some(col) = cols.iter().find(|c| c.held(i)) else {
            return Ok(Held::None);
        };
        if let Some(label) = one(col, i) {
            return Ok(Held::One(label));
        }
        let alike = self.alike(col, i);
        if let Some(text) = alike.as_ref().and_then(|key| self.read.get(key)) {
            return Ok(Held::Text(text.clone()));
        }
        let member = match self.made.take().filter(|(row, _)| *row == i) {
            Some((_, member)) => member,
            None => self.spool.member(self.rows, i)?,
        };
        let held = match member.coords().entry(name).map(|e| &e.coord) {
            None => Held::None,
            Some(Coord::Numeric(_)) => Held::Numbers,
            Some(Coord::Text(text)) => {
                let text = Arc::new(Text::of(text));
                if let Some(key) = alike {
                    self.read.insert(key, text.clone());
                }
                Held::Text(text)
            }
        };
        self.made = Some((i, member));
        Ok(held)
    }

    /// Row `i`'s member, where it was made.
    pub fn taken(&mut self, i: usize) -> Option<Patch> {
        let made = self.made.take().filter(|(row, _)| *row == i);
        made.map(|(_, member)| member)
    }

    /// What tells the labels row `i` keeps of `col`, as the selections of a
    /// spool are the same of every row: the definition of `col`, and those
    /// of the coordinates along its dimensions, by which they are selected,
    /// with their ends, where a window cuts them. None where a definition
    /// does not name its labels, or where the rows are not cut alike.
    fn alike(&self, col: &CoordCol, i: usize) -> Option<Alike> {
        let dims: Vec<&str> = col.dims.value(i).split(',').collect();
        if dims.iter().any(|d| self.apart.iter().any(|a| a == d)) {
            return None;
        }
        let mut key = vec![u64::from(col.def.value(i))];
        for along in self.rows.coords.iter().filter(|c| c.held(i)) {
            if along.dims.value(i).split(',').any(|d| dims.contains(&d)) {
                let def = along.def.value(i);
                self.rows.defs.get(def).data_id()?;
                key.extend([u64::from(def), end(&along.lo, i), end(&along.hi, i)]);
            }
        }
        Some(key)
    }
}

/// The one label a row of a text column states; none where its text is not
/// the label's, U+FFFD for a code point text cannot hold.
fn one(col: &CoordCol, i: usize) -> Option<&str> {
    match (&col.lo, &col.hi) {
        (Bounds::Str(lo), Bounds::Str(hi)) if !col.lo.is_null(i) && !col.hi.is_null(i) => {
            let label = lo.value(i);
            let whole = label == hi.value(i) && !label.contains(char::REPLACEMENT_CHARACTER);
            whole.then_some(label)
        }
        _ => None,
    }
}

/// An end of a row's numbers or ticks, as bits.
fn end(bounds: &Bounds, i: usize) -> u64 {
    match bounds {
        Bounds::Num(x) if !bounds.is_null(i) => x.value(i).to_bits(),
        Bounds::Ticks(t) if !bounds.is_null(i) => t.value(i) as u64,
        _ => 0,
    }
}
