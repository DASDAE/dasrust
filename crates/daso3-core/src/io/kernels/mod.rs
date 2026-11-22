//! The native kernels: formats whose metadata and data the engine reads
//! itself, and the reader the lazy fill asks for stored members of them.

pub mod ap_sensing;
pub mod dasdae;
pub mod dashdf5;
pub mod febus;
pub mod found;
pub mod gdr;
pub mod h5simple;
pub mod header;
pub mod neubrex;
pub mod nokia;
pub mod odh4;
pub mod optodas;
pub mod prodml;
pub mod sac;
pub mod segy;
pub mod silixa;
pub mod tdms;
pub mod terra15;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::coords::Coord;
use crate::coords::numeric::CoordDType;
use crate::coords::string::StringCoord;
use crate::io::h5::{self, Decline, Elem, File, Obj, Result, declined, read};
use crate::lazy::fill::Readers;
use crate::lazy::source::{Layout, Stored};
use crate::manager::CoordManager;
use crate::manager::build::{Form, Input, get_coord_manager};
use crate::pool::locked;
use crate::values::{DType, Store};
use found::{Ctx, Found};

/// A format the engine reads natively.
pub trait Kernel: Sync {
    /// The kernel's name.
    fn name(&self) -> &'static str;
    /// The dascore (format, version) pairs the kernel stands for.
    fn stands_for(&self) -> &'static [(&'static str, &'static str)];
    /// The patches of a file, as the reader's `get_metadata` describes them;
    /// DASDAE's own groups are decoded by `dasdae::metadata`.
    fn found(&self, _file: &File, _ctx: &mut Ctx<'_>) -> Result<Found> {
        Err(Decline::new("a kernel read by its own decoder"))
    }
    /// Read a window (half-open per stored axis) of the array a key names,
    /// stored as `dtype`, into `out` as stored, its byte order kept.
    fn read(
        &self,
        file: &File,
        key: &str,
        windows: &[(u64, u64)],
        dtype: &CoordDType,
        out: &mut [u8],
    ) -> Result<()>;
}

static READS: AtomicUsize = AtomicUsize::new(0);
static FOUND: AtomicUsize = AtomicUsize::new(0);

/// How many windows native kernels have read so far.
pub fn reads() -> usize {
    READS.load(Ordering::Relaxed)
}

/// How many files native kernels have decoded so far.
pub fn decoded() -> usize {
    dasdae::decoded() + FOUND.load(Ordering::Relaxed)
}

/// A kernel's patches of a file, counted where it decodes them.
pub fn found(kernel: &dyn Kernel, file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
    let out = kernel.found(file, ctx)?;
    FOUND.fetch_add(1, Ordering::Relaxed);
    Ok(out)
}

/// Where plain reads find a dataset's rows, with its shape, as
/// `_dataset_source` states them.
pub fn layout_of(obj: &Obj) -> Option<(Layout, Vec<u64>)> {
    let info = obj.info()?;
    Some((info.layout.clone()?, info.shape.clone()))
}

/// Every dascore constant the kernels hold copies of.
pub fn constants() -> impl Iterator<Item = &'static (&'static str, found::Constant)> {
    prodml::CONSTANTS
        .iter()
        .chain(febus::CONSTANTS)
        .chain(silixa::CONSTANTS)
        .chain(tdms::CONSTANTS)
        .chain(segy::CONSTANTS)
        .chain(gdr::CONSTANTS)
        .chain(odh4::CONSTANTS)
        .chain(h5simple::CONSTANTS)
        .chain(dashdf5::CONSTANTS)
}

/// A group's members, as (name, is a group).
pub fn members(obj: &Obj) -> Result<Vec<(String, bool)>> {
    match obj.listed()? {
        Some(m) => Ok(m.to_vec()),
        None => declined("a dataset where a group belongs"),
    }
}

/// A group's member, declined where it has none of the name.
pub fn child(file: &File, obj: &Obj, name: &str) -> Result<Arc<Obj>> {
    file.obj(&format!("{}/{name}", obj.path.trim_end_matches('/')))?
        .ok_or_else(|| Decline::new("a member not found"))
}

/// The dtype a dataset of numbers is stored as.
pub fn dtype_of(obj: &Obj) -> Result<CoordDType> {
    let Some(Elem::Num(num, big)) = obj.info().map(|i| i.elem) else {
        return declined("data of a type not read natively");
    };
    Ok(CoordDType {
        dtype: num.dtype(),
        big_endian: big,
    })
}

/// A patch's coordinates, each on the dimension it names (on its own name
/// where none), the dims in order.
pub fn manager(
    coords: Vec<(&str, Option<&str>, Coord)>,
    dims: &[impl AsRef<str>],
    limit: usize,
) -> Result<CoordManager> {
    let inputs: Vec<Input> = coords
        .into_iter()
        .map(|(name, on, made)| {
            let coord = made;
            let form = match on {
                None => Form::Simple,
                Some(dim) => Form::Nested {
                    dims: vec![dim.into()],
                    shape: coord.shape().to_vec(),
                },
            };
            Input {
                name: name.into(),
                form,
                coord: Some(coord),
            }
        })
        .collect();
    let dims = dims.iter().map(|d| d.as_ref().to_string()).collect();
    Ok(get_coord_manager(&inputs, Some(dims), None, &[], limit)?)
}

/// Text labels as numpy holds a tuple of them (`<U{n}`, at least one
/// character wide), as a coordinate.
pub fn text_coord(labels: &[String]) -> Result<Coord> {
    let width = labels
        .iter()
        .map(|l| l.chars().count())
        .max()
        .unwrap_or(0)
        .max(1);
    let mut bytes = Vec::with_capacity(labels.len() * width * 4);
    for label in labels {
        let mut count = 0;
        for c in label.chars() {
            bytes.extend_from_slice(&u32::from(c).to_le_bytes());
            count += 1;
        }
        bytes.extend(std::iter::repeat_n(0u8, (width - count) * 4));
    }
    let store = Store::new(DType::Str(width), false, vec![labels.len()], bytes);
    Ok(Coord::Text(Arc::new(StringCoord::new(Arc::new(store))?)))
}

/// Every value of a dataset of numbers, in C order.
pub fn read_numbers(obj: &Obj) -> Result<crate::values::Column> {
    let (ds, info) = obj.dataset().ok_or_else(|| Decline::new("a group"))?;
    let Elem::Num(num, big) = info.elem else {
        return Err(Decline::new("values of a type not read natively"));
    };
    let shape = h5::sizes(&info.shape)?;
    h5::bytes_of(&info.shape, num.size())?;
    let store = Store::new(num.dtype(), big, shape, ds.read_raw_bytes()?);
    store
        .column()
        .cloned()
        .ok_or_else(|| Decline::new("values not read"))
}

/// Declined where a patch's coordinates do not shape its stored data, as
/// dascore's read of it then raises.
pub fn fits(coords: &CoordManager, data: &Obj) -> Result<()> {
    let shape = coords.shape()?;
    let stored = data.info().map(|i| &i.shape[..]).unwrap_or_default();
    if shape.len() != stored.len() || shape.iter().zip(stored).any(|(a, b)| *a as u64 != *b) {
        return declined("coordinates of another shape than the data");
    }
    Ok(())
}

/// A window of the dataset a key names, or of `default` where the key is
/// empty, read as stored (`H5ArrayMixin.read_array`).
pub fn keyed_window(
    file: &File,
    key: &str,
    default: &str,
    windows: &[(u64, u64)],
    dtype: &CoordDType,
    out: &mut [u8],
) -> Result<()> {
    let path = if key.is_empty() { default } else { key };
    let data = file
        .obj(path)?
        .ok_or_else(|| Decline::new("no dataset at the key"))?;
    if dtype_of(&data)? != *dtype {
        return declined("data of another dtype");
    }
    let (ds, info) = data.dataset().ok_or_else(|| Decline::new("a group"))?;
    read::stored_window(file, ds, info, windows, out)
}

/// Every kernel.
pub const KERNELS: &[&dyn Kernel] = &[
    &dasdae::DASDAE,
    &prodml::PRODML,
    &prodml::PRODML_FLAT,
    &febus::FEBUS,
    &febus::FEBUS_BSL,
    &febus::FEBUS_MTX,
    &febus::FEBUS_T1,
    &terra15::TERRA15,
    &optodas::OPTODAS,
    &silixa::SILIXA_H5,
    &silixa::SILIXA_CARINA,
    &silixa::SILIXA_IDAS2,
    &sac::SAC,
    &tdms::TDMS,
    &segy::SEGY,
    &ap_sensing::AP_SENSING,
    &neubrex::NEUBREX_DAS,
    &neubrex::NEUBREX_RFS,
    &gdr::GDR,
    &odh4::ODH4,
    &nokia::NOKIA_H5,
    &h5simple::H5SIMPLE,
    &dashdf5::DASHDF5,
];

/// The kernel standing for a dascore format and version.
pub fn kernel(format: &str, version: &str) -> Option<&'static dyn Kernel> {
    KERNELS.iter().copied().find(|k| {
        k.stands_for()
            .iter()
            .any(|(f, v)| f.eq_ignore_ascii_case(format) && *v == version)
    })
}

/// The kernels a fill may read stored members with, and the files they
/// opened, each once per fill.
#[derive(Default)]
pub struct Natives {
    /// The (format, version) pairs read natively, uppercased formats.
    pub formats: Vec<(String, String)>,
    files: Mutex<HashMap<PathBuf, Arc<File>>>,
}

impl Natives {
    pub fn new(formats: Vec<(String, String)>) -> Natives {
        Natives {
            formats,
            files: Mutex::new(HashMap::new()),
        }
    }

    /// Hold an open file, so a read reuses it.
    pub fn hold(&self, file: Arc<File>) {
        let mut files = locked(&self.files);
        files.insert(file.path.clone(), file);
    }

    fn file(&self, path: &Path) -> Result<Arc<File>> {
        if let Some(found) = locked(&self.files).get(path) {
            return Ok(found.clone());
        }
        let opened = Arc::new(File::open(path)?.ok_or_else(|| Decline::new("dascore's to open"))?);
        let mut files = locked(&self.files);
        Ok(files.entry(path.to_path_buf()).or_insert(opened).clone())
    }

    fn kernel_of(&self, stored: &Stored) -> Option<&'static dyn Kernel> {
        let format = stored.format.to_uppercase();
        let ours = self
            .formats
            .iter()
            .any(|(f, v)| *f == format && **v == *stored.version);
        ours.then(|| kernel(&format, &stored.version)).flatten()
    }
}

impl Readers for Natives {
    fn claims(&self, stored: &Stored) -> bool {
        self.kernel_of(stored).is_some()
    }

    fn read(&self, stored: &Stored, windows: &[(i64, i64)], out: &mut [u8]) -> bool {
        let Some(kernel) = self.kernel_of(stored) else {
            return false;
        };
        let mut run = || -> Result<()> {
            let file = self.file(Path::new(&*stored.path))?;
            // the file a patch's metadata were read from, or none
            if stored.stat.is_some_and(|s| s != file.stat) {
                return Err(Decline::new("a file changed since it was read"));
            }
            let windows: Vec<(u64, u64)> = windows
                .iter()
                .map(|(a, z)| (*a as u64, *z as u64))
                .collect();
            kernel.read(&file, &stored.key, &windows, &stored.dtype, out)
        };
        let done = run().is_ok();
        if done {
            READS.fetch_add(1, Ordering::Relaxed);
        }
        done
    }
}
