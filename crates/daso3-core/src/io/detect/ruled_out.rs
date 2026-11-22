//! The built-in readers of other kinds of files without a detector here:
//! each checks a magic or text at offset 0 that the HDF5 signature there
//! contradicts, so none claims an HDF5 file.

pub const RULED_OUT: [&str; 12] = [
    "DASARROW",
    "FEBUS_G1_CSV",
    "NETCDF3",
    "NOKIAOFDR",
    "PICKLE",
    "RSF",
    "SENTEK",
    "SINTELA_BINARY",
    "SINTELA_PROTOBUF",
    "SR4731",
    "WAV",
    "WITSML",
];

pub fn ruled_out(format: &str) -> bool {
    RULED_OUT.contains(&format)
}
