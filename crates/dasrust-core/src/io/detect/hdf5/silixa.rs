//! Silixa HDF5: the `_version_check` of each version's class (`utils.py`):
//! `_get_version_string`, `_get_carina_version_string` and
//! `_get_idas2_version_string`.

use super::{claim, get, has_all, rank, root};
use crate::io::detect::{Answer, D};
use crate::io::h5::File;

pub const H5_ATTRS: [&str; 14] = [
    "CPUTimeStamp",
    "Fibre Length Multiplier",
    "Fibre Length per Metre",
    "GPSTimeStamp",
    "GaugeLength",
    "MeasureLength[m]",
    "PulseWidth[ns]",
    "SamplingFrequency[Hz]",
    "SpatialResolution[m]",
    "Start Distance (m)",
    "StartPosition[m]",
    "Stop Distance (m)",
    "SystemInfomation.Devices1.SerialNum",
    "Tags",
];
pub const CARINA_DATA: &str = "Fiber";
pub const CARINA_MAP: &str = "ChannelMap";
pub const CARINA_ATTRS: [&str; 15] = [
    "CPUTimeStamp",
    "Fibre Length Multiplier",
    "Fibre Length per Metre",
    "GPSTimeStamp",
    "GaugeLength",
    "MeasureLength[m]",
    "PulseWidth[ns]",
    "Samplerate",
    "SamplingFrequency[Hz]",
    "SpatialResolution[m]",
    "Start Distance (m)",
    "StartPosition[m]",
    "StartTime",
    "Stop Distance (m)",
    "SystemInfomation.Devices1.SerialNum",
];
pub const IDAS2_DATA: &str = "raw_das_data";
pub const IDAS2_ATTRS: [&str; 11] = [
    "channels",
    "cpu_time_stamp",
    "das_version",
    "fibre_length_multiplier",
    "gauge_length_m",
    "gps_time_stamp",
    "pulse_width_ns",
    "samples",
    "sampling_frequency_Hz",
    "spatial_resolution_m",
    "start_distance_m",
];

/// Version 1: the `Acoustic` object holds the attributes.
pub fn h5(file: &File, version: &str) -> D<Answer> {
    match get(file, "Acoustic")? {
        Some(o) if has_all(&o, &H5_ATTRS) => claim(version),
        _ => Ok(Answer::No),
    }
}

/// Version 2 (Carina): a 2-D fiber dataset, a channel map dataset, and the
/// root attributes.
pub fn carina(file: &File, version: &str) -> D<Answer> {
    if rank(get(file, CARINA_DATA)?.as_deref()) != 2 {
        return Ok(Answer::No);
    }
    // a Null dataspace's shape is None
    match get(file, CARINA_MAP)? {
        Some(o) if o.info().is_some_and(|i| !i.null) => {}
        _ => return Ok(Answer::No),
    }
    if has_all(&*root(file)?, &CARINA_ATTRS) {
        claim(version)
    } else {
        Ok(Answer::No)
    }
}

/// Version 3 (iDAS v2): the data object holds the attributes.
pub fn idas2(file: &File, version: &str) -> D<Answer> {
    match get(file, IDAS2_DATA)? {
        Some(o) if has_all(&o, &IDAS2_ATTRS) => claim(version),
        _ => Ok(Answer::No),
    }
}
