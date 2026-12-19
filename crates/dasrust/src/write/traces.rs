//! A patch as the traces a file holds: one a channel, each with its codes,
//! over times they share.

use std::borrow::Cow;

use dasrust_core::coords::Coord;
use dasrust_core::io::write::{Codes, Result, Times, refused};
use ndarray::{ArrayView1, ArrayViewD, Axis, Ix1};

use crate::attrs::Value;
use crate::patch::Patch;

/// The dimension traces lie side by side along, as reads name it.
const CHANNEL: &str = "channel";
const TIME: &str = "time";

/// A patch's traces, in the order of its channels.
pub struct Traces<'a> {
    pub times: Times<'a>,
    /// Each trace's codes.
    pub codes: Vec<Codes>,
    /// The channels' axis; None where the patch is one trace of one
    /// dimension.
    axis: Option<usize>,
}

impl<'a> Traces<'a> {
    /// The traces of a patch, refused where it has other dimensions than
    /// `time`, or `channel` and `time`.
    pub fn of(patch: &'a Patch) -> Result<Traces<'a>> {
        let dims: Vec<&str> = patch.dims().iter().map(String::as_str).collect();
        let axis = match dims[..] {
            [TIME] => None,
            [CHANNEL, TIME] => Some(0),
            [TIME, CHANNEL] => Some(1),
            _ => {
                return refused(format!(
                    "its dimensions are ({}), where traces have time, or channel and time",
                    dims.join(", ")
                ));
            }
        };
        let count = axis.map_or(1, |axis| patch.shape()[axis]);
        if count == 0 {
            return refused("it holds no channels");
        }
        let times = Times::of(patch.coords().coord(TIME)?)?;
        Ok(Traces {
            times,
            codes: codes(patch, count)?,
            axis,
        })
    }

    /// One trace's samples, where they lie if they lie in one piece.
    pub fn samples<'v, T: Copy>(&self, all: &ArrayViewD<'v, T>, trace: usize) -> Cow<'v, [T]> {
        let lane = match self.axis {
            Some(axis) => all.clone().index_axis_move(Axis(axis), trace),
            None => all.clone(),
        };
        let lane: ArrayView1<'v, T> = (lane.into_dimensionality::<Ix1>())
            .expect("a patch of one or two dimensions has lanes of one");
        match lane.to_slice() {
            Some(samples) => Cow::Borrowed(samples),
            None => Cow::Owned(lane.to_vec()),
        }
    }
}

/// Each trace's codes: the labels of the text coordinate of a code's name
/// along the channels, else the attr of the name, the same for all.
fn codes(patch: &Patch, count: usize) -> Result<Vec<Codes>> {
    let mut out = vec![Codes::default(); count];
    type Field = fn(&mut Codes) -> &mut Option<String>;
    let fields: [(&str, Field); 5] = [
        ("source_id", |c| &mut c.source_id),
        ("network", |c| &mut c.network),
        ("station", |c| &mut c.station),
        ("location", |c| &mut c.location),
        ("seed_channel", |c| &mut c.seed_channel),
    ];
    for (name, field) in fields {
        match patch.coords().entry(name) {
            Some(entry) => {
                let Coord::Text(labels) = &entry.coord else {
                    return refused(format!("its coordinate {name} holds no text"));
                };
                if entry.dims != [CHANNEL] {
                    return refused(format!("its coordinate {name} does not lie along channel"));
                }
                for (trace, codes) in out.iter_mut().enumerate() {
                    *field(codes) = Some(labels.text(trace));
                }
            }
            None => match patch.attrs().get(name) {
                None | Some(Value::Null) => {}
                Some(Value::Str(code)) => {
                    for codes in &mut out {
                        *field(codes) = Some(code.to_string());
                    }
                }
                Some(_) => return refused(format!("its attr {name} is not text")),
            },
        }
    }
    Ok(out)
}
