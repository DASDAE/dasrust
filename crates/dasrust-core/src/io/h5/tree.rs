//! A file's objects as h5py shows them: each group's members in h5py's
//! order, each object's attributes, each dataset's shape, element type,
//! chunks and stored layout. Objects are parsed when first asked for, and
//! kept.

use std::sync::Arc;

use hdf5_reader::group::Group;
use hdf5_reader::messages::HdfMessage;
use hdf5_reader::messages::layout::DataLayout;
use hdf5_reader::messages::link::LinkTarget;
use hdf5_reader::{Dataset, Datatype};

use super::File;
use super::chunks::Chunks;
use super::layout::{self, Stored};
use super::values::{self, Elem};
use super::{Decline, Result};
use crate::io::value::{Attrs, Value};
use crate::lazy::source::Layout;
use crate::pool::locked;

/// A dataset's shape, element type, chunks, filters and where plain reads
/// find its rows.
#[derive(Clone, Debug)]
pub struct DsInfo {
    pub shape: Vec<u64>,
    /// A Null dataspace, whose shape h5py gives as None.
    pub null: bool,
    pub elem: Elem,
    /// A compound type's member names.
    pub fields: Option<Vec<String>>,
    /// h5py's `chunks`: one per axis, or None where not chunked.
    pub chunks: Option<Vec<u64>>,
    pub stored: Option<Stored>,
    /// As `dascore.utils.hdf5.stored_byte_layout` gives it.
    pub layout: Option<Layout>,
    /// What reads of a chunked dataset share while its file is held.
    pub chunked: Arc<Chunks>,
}

pub enum Kind {
    Group {
        group: Group,
        /// (name, is a group), in h5py's order (by name).
        members: Vec<(String, bool)>,
        /// Why looking members up here is not as h5py would.
        links: Option<&'static str>,
        /// The members track creation order, which h5py lists them in.
        ordered: bool,
    },
    Dataset {
        ds: Box<Dataset>,
        info: DsInfo,
    },
}

/// One object of a file.
pub struct Obj {
    pub path: String,
    pub address: u64,
    pub kind: Kind,
    /// By name, as h5py lists them unless `attrs_ordered`.
    pub attrs: Attrs,
    /// The attributes track creation order, which h5py lists them in.
    pub attrs_ordered: bool,
}

impl Obj {
    pub fn is_group(&self) -> bool {
        matches!(self.kind, Kind::Group { .. })
    }

    pub fn info(&self) -> Option<&DsInfo> {
        match &self.kind {
            Kind::Dataset { info, .. } => Some(info),
            Kind::Group { .. } => None,
        }
    }

    pub fn dataset(&self) -> Option<(&Dataset, &DsInfo)> {
        match &self.kind {
            Kind::Dataset { ds, info } => Some((ds, info)),
            Kind::Group { .. } => None,
        }
    }

    /// A group's members in h5py's order, None for a dataset; declined where
    /// looking them up is not as h5py would.
    pub fn members(&self) -> Result<Option<&[(String, bool)]>> {
        match &self.kind {
            Kind::Group { members, links, .. } => match links {
                Some(why) => Err(Decline::new(*why)),
                None => Ok(Some(members)),
            },
            Kind::Dataset { .. } => Ok(None),
        }
    }

    /// A group's members as h5py iterates them: declined where it lists
    /// them in creation order.
    pub fn listed(&self) -> Result<Option<&[(String, bool)]>> {
        if let Kind::Group { ordered: true, .. } = self.kind {
            return Err(Decline::new("members listed in creation order"));
        }
        self.members()
    }

    /// The attributes as h5py iterates them: declined where it lists them
    /// in creation order.
    pub fn listed_attrs(&self) -> Result<&Attrs> {
        if self.attrs_ordered {
            return Err(Decline::new("attributes listed in creation order"));
        }
        Ok(&self.attrs)
    }
}

/// How an object's links and attributes differ from what h5py lists.
struct Flags {
    links: Option<&'static str>,
    ordered: bool,
    attrs_ordered: bool,
}

fn flags(file: &File, address: u64) -> Result<Flags> {
    let header = file.hdf5()?.get_or_parse_header(address)?;
    let undefined = file.undefined();
    let mut out = Flags {
        links: None,
        ordered: false,
        attrs_ordered: false,
    };
    for message in &header.messages {
        match message {
            HdfMessage::LinkInfo(x) => {
                out.ordered |= x.creation_order_tracked;
                // the kinds of links in dense storage are not inspected
                if x.fractal_heap_address != undefined {
                    out.links = Some("links in dense storage");
                }
            }
            HdfMessage::AttributeInfo(x) => out.attrs_ordered |= x.creation_order_tracked,
            // the crate drops an external link and a dangling soft one
            HdfMessage::Link(x) if !matches!(x.target, LinkTarget::Hard { .. }) => {
                out.links = Some("a soft or external link");
            }
            _ => {}
        }
    }
    Ok(out)
}

/// A path in `/a/b` form; declined for one this does not resolve.
fn normalize(path: &str) -> Result<String> {
    let mut out = String::new();
    for part in path.split('/') {
        match part {
            "" => continue,
            "." | ".." => return Err(Decline::new("a relative path component")),
            x => {
                out.push('/');
                out.push_str(x);
            }
        }
    }
    Ok(if out.is_empty() { "/".into() } else { out })
}

impl File {
    /// The object at a path, None where there is none; declined where this
    /// does not resolve it as h5py would.
    pub fn obj(&self, path: &str) -> Result<Option<Arc<Obj>>> {
        let path = normalize(path)?;
        let objs = &self.structure()?.objs;
        if let Some(found) = locked(objs).get(&path) {
            return Ok(Some(found.clone()));
        }
        let made = if path == "/" {
            self.make_group(self.hdf5()?.root_group()?, path.clone())?
        } else {
            let cut = path.rfind('/').unwrap_or(0);
            let (parent, name) = (&path[..cut.max(1)], &path[cut + 1..]);
            let Some(parent) = self.obj(parent)? else {
                return Ok(None);
            };
            let Kind::Group { group, .. } = &parent.kind else {
                return Ok(None);
            };
            let Some(&(_, is_group)) = parent
                .members()?
                .and_then(|m| m.iter().find(|x| x.0 == name))
            else {
                return Ok(None);
            };
            if is_group {
                self.make_group(group.group(name)?, path.clone())?
            } else {
                self.make_dataset(group.dataset(name)?, path.clone())?
            }
        };
        let made = Arc::new(made);
        Ok(Some(locked(objs).entry(path).or_insert(made).clone()))
    }

    /// The root group.
    pub fn root(&self) -> Result<Arc<Obj>> {
        self.obj("/")?
            .ok_or_else(|| Decline::new("a file without a root"))
    }

    fn make_group(&self, group: Group, path: String) -> Result<Obj> {
        let address = group.address();
        let flags = flags(self, address)?;
        let (groups, datasets) = group.member_names()?;
        let mut members: Vec<(String, bool)> = groups
            .into_iter()
            .map(|x| (x, true))
            .chain(datasets.into_iter().map(|x| (x, false)))
            .collect();
        members.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        let mut attrs = values::attrs(group.attributes()?);
        for name in values::unusual(group.raw_attributes()?) {
            attrs.insert(name, Value::Unsupported);
        }
        Ok(Obj {
            path,
            address,
            kind: Kind::Group {
                group,
                members,
                links: flags.links,
                ordered: flags.ordered,
            },
            attrs,
            attrs_ordered: flags.attrs_ordered,
        })
    }

    fn make_dataset(&self, ds: Dataset, path: String) -> Result<Obj> {
        let address = ds.address();
        let flags = flags(self, address)?;
        let mut attrs = values::attrs(ds.attributes());
        for name in values::unusual(ds.raw_attributes()?) {
            attrs.insert(name, Value::Unsupported);
        }
        let elem = match Elem::of(ds.dtype()) {
            Elem::Num(..) if !values::standard(&ds.raw_datatype()?) => Elem::Other,
            elem => elem,
        };
        let fields = match ds.dtype() {
            Datatype::Compound { fields, .. } => {
                Some(fields.iter().map(|x| x.name.clone()).collect())
            }
            _ => None,
        };
        let shape = ds.shape().to_vec();
        // libhdf5 refuses a dataspace whose dimension exceeds its maximum
        let maxima = ds.max_dims().unwrap_or_default();
        if shape.iter().zip(maxima).any(|(n, max)| n > max) {
            return Err(Decline::new("a dimension past its maximum"));
        }
        // a version 4 layout states the element size as a last dim
        let chunks = ds
            .chunks()
            .map(|c| c.iter().take(shape.len()).map(|x| *x as u64).collect());
        let stored = layout::stored(self, address);
        // nor does it open values stored in fewer bytes than they take
        let held = match stored.as_ref().filter(|s| !s.external).map(|s| &s.layout) {
            Some(DataLayout::Compact { data }) => data.len() as u64,
            Some(DataLayout::Contiguous { address, size }) if *address != self.undefined() => *size,
            _ => u64::MAX,
        };
        if ds.raw_byte_len().is_ok_and(|bytes| bytes as u64 > held) {
            return Err(Decline::new("values past their storage"));
        }
        let null = shape.is_empty() && ds.num_elements()? == 0;
        let mut info = DsInfo {
            shape,
            null,
            elem,
            fields,
            chunks,
            stored,
            layout: None,
            chunked: Arc::default(),
        };
        info.layout = layout::plain(self, &ds, &info);
        Ok(Obj {
            path,
            address,
            kind: Kind::Dataset {
                ds: Box::new(ds),
                info,
            },
            attrs,
            attrs_ordered: flags.attrs_ordered,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::DataLayout;
    use crate::io::h5::{Elem, File, read};

    #[test]
    fn a_scalar_dataset_is_not_a_null_dataspace() {
        let file = super::super::layout_fixture();
        let obj = file.obj("cases/scalar").unwrap().unwrap();
        let info = obj.info().unwrap();
        assert!(info.shape.is_empty());
        assert!(!info.null);
    }

    #[test]
    fn datasets_that_need_numeric_conversion_decline_native_reads() {
        let file = super::super::layout_fixture();
        let ordinary = file.obj("contiguous").unwrap().unwrap();
        assert!(matches!(ordinary.info().unwrap().elem, Elem::Num(..)));
        let obj = file.obj("cases/packed").unwrap().unwrap();
        let (ds, info) = obj.dataset().unwrap();
        assert_eq!(info.elem, Elem::Other);
        assert!(info.layout.is_none());
        assert!(read::window(&file, ds, info, &[(0, 4)], &mut [0u8; 16]).is_err());
    }

    #[test]
    fn values_past_their_storage_decline() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/data/fuzz/h5simple_channels.h5"
        );
        // whose headers have no checksums
        let mut bytes = std::fs::read(path).unwrap();
        let file = File::of_bytes("whole", bytes.clone()).unwrap().unwrap();
        let obj = file.obj("/time").unwrap().unwrap();
        let DataLayout::Contiguous { address, size } =
            obj.info().unwrap().stored.as_ref().unwrap().layout
        else {
            panic!("a contiguous dataset")
        };
        let stated = [address.to_le_bytes(), size.to_le_bytes()].concat();
        let at = bytes.windows(16).position(|b| b == stated).unwrap();
        bytes[at + 8..at + 16].copy_from_slice(&(size - 1).to_le_bytes());
        let file = File::of_bytes("damaged", bytes).unwrap().unwrap();
        let refused = file.obj("/time").err().map(|e| e.0);
        assert_eq!(refused.as_deref(), Some("values past their storage"));
    }

    #[test]
    fn a_dimension_past_its_maximum_declines() {
        // a fuzzer's dataspace of 4 x 297,633,323,860 x 30 whose second
        // maximum is 5, which libhdf5 refuses to open
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/data/fuzz/h5simple_channels.h5"
        );
        let file = File::open(std::path::Path::new(path)).unwrap().unwrap();
        let refused = file.obj("/data").err().map(|e| e.0);
        assert_eq!(refused.as_deref(), Some("a dimension past its maximum"));
        assert!(file.obj("/time").unwrap().is_some());
    }
}
