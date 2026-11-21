//! The built-in readers of other kinds of files: each checks a magic or
//! text at offset 0 that the HDF5 signature there contradicts (SEG-Y
//! refuses the signature itself), so none claims an HDF5 file.

pub const RULED_OUT: [&str; 15] = [
    "DASARROW",
    "FEBUS_G1_CSV",
    "MSEED",
    "NETCDF3",
    "NOKIAOFDR",
    "PICKLE",
    "RSF",
    "SEGY",
    "SENTEK",
    "SINTELA_BINARY",
    "SINTELA_PROTOBUF",
    "SR4731",
    "TDMS",
    "WAV",
    "WITSML",
];

pub fn ruled_out(format: &str) -> bool {
    RULED_OUT.contains(&format)
}
