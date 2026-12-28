//! What a plan or a report along a dimension starts from: the frame's
//! columns, the attrs it groups by and the rows no selection emptied; and,
//! for those that cut rows into cells, the rows usable along the dimension,
//! split by kind, each kind read on its own where the whole read cannot
//! settle the family.

use std::borrow::Cow;

use super::along::{self, Origin, Read, Units};
use super::{cells, kinds};
use crate::error::{Error, Kind, Result};
use crate::relation::{Family, Relation};
use crate::values::text::py_repr;

/// The rows no selection emptied.
pub fn present(rel: &Relation) -> Vec<usize> {
    (0..rel.len())
        .filter(|&i| !rel.rows.emptied.value(i))
        .collect()
}

/// The `present` rows read along `name`, and those usable split by kind, a
/// row stating none with its `group`'s: `label` and `operation` name the
/// dimension and the verb where a row lacks it, and `along` says what is done
/// along numbers or times where a row holds text.
pub fn by_kind(
    rel: &Relation,
    present: &[usize],
    (name, origins): (&str, &[Origin]),
    group: &[String],
    units: &mut dyn Units,
    (raise, label, operation, along): (bool, &str, &str, &str),
) -> Result<(Read, Vec<Vec<usize>>)> {
    let read = along::prepared(rel, name, origins, units, present)?;
    let rows = along::usable(rel, &read, present, raise, label, operation)?;
    let text = |i: &usize| read.row_family[*i] == Some(Family::Str);
    if rows.iter().any(text) {
        return Err(Error::parameter(format!(
            "{along} numbers or times, but the dimension {} holds text.",
            py_repr(name)
        )));
    }
    let codes = || {
        let group: Vec<_> = group.iter().map(|g| cells::values(rel, g, false)).collect();
        cells::group_codes(rel, name, &rows, &group, Some(&read.units))
    };
    let parts = kinds::parts(rel, &rows, codes);
    Ok((read, parts))
}

/// A kind's rows read along `name`: the whole read, unless it leaves the
/// family undecided, as rows of several kinds do.
pub fn kind_read<'a>(
    rel: &Relation,
    (name, origins): (&str, &[Origin]),
    units: &mut dyn Units,
    whole: &'a Read,
    part: &[usize],
) -> Result<Cow<'a, Read>> {
    Ok(match whole.family {
        None if !part.is_empty() => Cow::Owned(along::prepared(rel, name, origins, units, part)?),
        _ => Cow::Borrowed(whole),
    })
}

/// The group names a plan or report partitions by: given names must be
/// frame columns; the config's are kept where they are (`_resolve_group_attrs`).
pub fn group_names(
    group: Option<&[String]>,
    kind: &[String],
    columns: &[String],
) -> Result<Vec<String>> {
    let mut out: Vec<String> = vec![];
    match group {
        Some(given) => {
            let missing: Vec<&String> = given.iter().filter(|x| !columns.contains(x)).collect();
            if !missing.is_empty() {
                let listed: Vec<String> = missing.iter().map(|x| py_repr(x)).collect();
                return Err(Error::text(
                    Kind::InvalidSpoolQuery,
                    format!(
                        "group attribute(s) [{}] do not exist on any patch in the spool.",
                        listed.join(", ")
                    ),
                ));
            }
            for x in given {
                if !out.contains(x) {
                    out.push(x.clone());
                }
            }
        }
        None => {
            for x in kind.iter().filter(|x| columns.contains(x)) {
                if !out.contains(x) {
                    out.push(x.clone());
                }
            }
        }
    }
    Ok(out)
}
