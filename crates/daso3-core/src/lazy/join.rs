//! Arrays joined end to end along one axis, reading nothing: dascore's
//! recipe `concat`.

use std::sync::Arc;

use super::block::{Block, Member, NEW_AXIS};
use super::chunk::Chunk;
use super::members::{Members, Part, every_axis};
use super::recipe::Recipe;
use crate::coords::numeric::CoordDType;
use crate::error::{Error, Result};
use crate::values::text::py_ints;

/// An array of fewer members than this joins by copying them; a larger
/// one by sharing its chunks.
const SHARED_MEMBERS: usize = 16;

/// The arrays laid end to end along `axis`, which may count from the end;
/// they agree on every other axis. The output's dtype is `dtype`, numpy's
/// `result_type` of theirs, which the caller states.
pub fn concat(recipes: &[&Recipe], axis: i64, dtype: Option<CoordDType>) -> Result<Recipe> {
    concat_via(recipes, axis, dtype, &[])
}

/// `concat`, the members of each array whose `via` is given cast to it
/// first, where a promotion a member at a time rounds them (dascore's
/// `cast_via`); arrays whose members are cast already take none.
pub fn concat_via(
    recipes: &[&Recipe],
    axis: i64,
    dtype: Option<CoordDType>,
    via: &[Option<CoordDType>],
) -> Result<Recipe> {
    let Some(first) = recipes.first() else {
        return Err(Error::parameter("At least one array is needed."));
    };
    let ndim = first.ndim();
    let mut ndims: Vec<usize> = recipes.iter().map(|r| r.ndim()).collect();
    ndims.sort_unstable();
    ndims.dedup();
    if ndims.len() > 1 {
        let listed: Vec<String> = ndims.iter().map(usize::to_string).collect();
        let msg = format!(
            "Arrays of [{}] dimensions cannot be combined.",
            listed.join(", ")
        );
        return Err(Error::parameter(msg));
    }
    let at = if axis < 0 { axis + ndim as i64 } else { axis };
    if !(0..ndim as i64).contains(&at) {
        let msg = format!("Axis {axis} is outside an array of {ndim} dimensions.");
        return Err(Error::parameter(msg));
    }
    let at = at as usize;
    let shapes: Vec<Vec<i64>> = recipes.iter().map(|r| r.shape()).collect();
    if (0..ndim).any(|a| a != at && shapes.iter().any(|s| s[a] != shapes[0][a])) {
        let listed: Vec<String> = shapes.iter().map(|s| py_ints(s)).collect();
        let msg = format!(
            "Arrays with shapes [{}] cannot be joined on axis {at}.",
            listed.join(", ")
        );
        return Err(Error::parameter(msg));
    }
    let dtype = dtype.unwrap_or_else(|| first.dtype().clone());
    let mut shape = shapes[0].clone();
    shape[at] = shapes.iter().map(|s| s[at]).sum();
    if recipes.iter().all(|r| r.stacks_along(at)) {
        let lengths: Vec<i64> = shapes.iter().map(|s| s[at]).collect();
        return stacked(recipes, at, &lengths, shape, dtype, via);
    }
    copied(recipes, at, shape, dtype, via)
}

/// The arrays' members clipped, moved into place and copied into one block.
pub(super) fn copied(
    recipes: &[&Recipe],
    at: usize,
    mut shape: Vec<i64>,
    dtype: CoordDType,
    via: &[Option<CoordDType>],
) -> Result<Recipe> {
    let ndim = shape.len();
    let shapes: Vec<Vec<i64>> = recipes.iter().map(|r| r.shape()).collect();
    let blocks = recipes
        .iter()
        .map(|r| r.block())
        .collect::<Result<Vec<_>>>()?;
    let width = blocks.iter().map(|b| b.ndim()).max().unwrap_or(ndim);
    shape.resize(width, 1);
    let sources: Vec<_> = blocks
        .iter()
        .flat_map(|b| b.sources.iter().cloned())
        .collect();
    let mut casts: Vec<_> = blocks
        .iter()
        .flat_map(|b| b.casts.iter().cloned())
        .collect();
    let mut placed = vec![];
    let (mut offset, mut source_base, mut cast_base) = (0i64, 0u32, 0u32);
    for (k, (block, recipe_shape)) in blocks.iter().zip(&shapes).enumerate() {
        let first = via.get(k).cloned().flatten().map(|d| {
            casts.push(d);
            casts.len() as u32 - 1
        });
        for m in 0..block.len() {
            let mut member = padded(block.member(m), width);
            member.out_start[at] += offset;
            member.out_stop[at] += offset;
            member.source += source_base;
            member.cast = member.cast.map(|c| c + cast_base).or(first);
            placed.push(member);
        }
        offset += recipe_shape[at];
        source_base += block.sources.len() as u32;
        cast_base += block.casts.len() as u32;
    }
    let mut out = Block::empty(shape, dtype, Arc::from(sources), Arc::from(casts));
    for member in placed {
        out.push(member);
    }
    Ok(Recipe::shown(out.canonical(), ndim))
}

/// Arrays whose members are whole slabs laid along `at`, joined by sharing
/// their chunks, each narrowed to what its view shows and moved into
/// place; small arrays' members are copied into a chunk of their own.
fn stacked(
    recipes: &[&Recipe],
    at: usize,
    lengths: &[i64],
    shape: Vec<i64>,
    dtype: CoordDType,
    via: &[Option<CoordDType>],
) -> Result<Recipe> {
    let ndim = shape.len();
    let (mut parts, mut small): (Vec<Part>, Vec<Part>) = (vec![], vec![]);
    let copied = |small: &mut Vec<Part>, parts: &mut Vec<Part>| -> Result<()> {
        if small.is_empty() {
            return Ok(());
        }
        let members = Members::of_parts(ndim, std::mem::take(small), Some(at), 1 << at);
        let block = members.block(
            shape.clone(),
            dtype.clone(),
            (0, members.len()),
            false,
            |m, out| out.push_ref(m),
        )?;
        parts.push(Part::whole(Arc::new(Chunk::of_block_whole(&block))));
        Ok(())
    };
    let mut offset = 0i64;
    for (k, (recipe, length)) in recipes.iter().zip(lengths).enumerate() {
        let via = via.get(k).and_then(Option::as_ref);
        if recipe.touched() >= SHARED_MEMBERS {
            copied(&mut small, &mut parts)?;
            recipe.parts_along(at, offset, via, &mut parts);
        } else {
            recipe.parts_along(at, offset, via, &mut small);
        }
        offset += length;
    }
    copied(&mut small, &mut parts)?;
    let count: usize = parts.iter().map(|p| p.hi - p.lo).sum();
    // the members' axis is the one their parts move along, whatever their count
    let stacks = match count {
        0 | 1 => every_axis(ndim),
        _ => 1 << at,
    };
    let members = Members::of_parts(ndim, parts, Some(at), stacks);
    Ok(Recipe::of_members(members, shape, dtype))
}

/// A member with inserted axes of length 1 after its own, to `width`.
fn padded(mut member: Member, width: usize) -> Member {
    let extra = width - member.out_start.len();
    member.out_start.extend(std::iter::repeat_n(0, extra));
    member.out_stop.extend(std::iter::repeat_n(1, extra));
    member.src_axis.extend(std::iter::repeat_n(NEW_AXIS, extra));
    member.src_start.extend(std::iter::repeat_n(0, extra));
    member.src_extent.extend(std::iter::repeat_n(0, extra));
    member
}
