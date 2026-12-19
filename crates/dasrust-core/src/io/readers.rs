//! The built-in dascore readers the engine stands in for: each format version, and
//! what the engine does for it (runs its detector, or rules it out for a
//! file starting with the HDF5 signature and leaves it to dascore for any
//! other). A reader is the engine's when its
//! class belongs to dascore, names one of these, and the installed dascore is the pin.

use super::detect::Detector;

/// What the engine does for a built-in reader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Detect(Detector),
    RuledOut,
}

/// The role of a built-in reader, by its public format name and version.
pub fn builtin(name: &str, version: &str) -> Option<Role> {
    BUILTINS
        .iter()
        .find(|(key, _)| *key == (name, version))
        .map(|(_, role)| *role)
}

/// The dependency release the engine was written against, as the package's
/// `[project].dependencies` pins it (read at build time, `io/pin.rs`).
pub fn pin() -> &'static str {
    env!("DASRUST_DASCORE_PIN")
}

/// Each built-in reader's public format name and version, and its role.
const BUILTINS: &[((&str, &str), Role)] = {
    use Detector::*;
    use Role::*;
    &[
        (("AI4EPS", "1"), Detect(Ai4eps)),
        (("APSensing", "10"), Detect(ApSensing)),
        (("ARAGON_NETCDF", "1"), Detect(Aragon)),
        (("ASDF", "1.0"), Detect(Asdf)),
        (("DASARROW", "1"), RuledOut),
        (("DASDAE", "1"), Detect(Dasdae)),
        (("DASDAE", "2"), Detect(Dasdae)),
        (("DASHDF5", "1.0"), Detect(Dashdf5)),
        (("DASVader", "1"), Detect(Dasvader)),
        (("febus", "1"), Detect(Febus)),
        (("febus", "2"), Detect(Febus)),
        (("febus_bsl_h5", "1"), Detect(FebusBsl)),
        (("febus_g1_csv", "1"), RuledOut),
        (("febus_mtx_h5", "1"), Detect(FebusMtx)),
        (("FEBUS_T1", "1"), Detect(FebusT1)),
        (("GDR_DAS", "1"), Detect(Gdr)),
        (("H5Simple", "1"), Detect(H5Simple)),
        (("MSEED", "2"), Detect(Mseed)),
        (("MSEED", "3"), Detect(Mseed)),
        (("NETCDF3", "1"), RuledOut),
        (("NETCDF_CF", "0"), Detect(NetcdfNoCf)),
        (("NETCDF_CF", "1.8"), Detect(NetcdfCf)),
        (("NeubrexDAS", "1"), Detect(NeubrexDas)),
        (("NeubrexRFS", "1"), Detect(NeubrexRfs)),
        (("NokiaOFDR", "1"), RuledOut),
        (("NokiaOFDRH5", "1"), Detect(NokiaH5)),
        (("ODH4", "1"), Detect(Odh4)),
        (("OptoDAS", "10"), Detect(OptoDas)),
        (("OptoDAS", "11"), Detect(OptoDas)),
        (("OptoDAS", "7"), Detect(OptoDas)),
        (("OptoDAS", "8"), Detect(OptoDas)),
        (("OptoDAS", "9"), Detect(OptoDas)),
        (("PICKLE", ""), RuledOut),
        (("PRODML", "2.0"), Detect(Prodml)),
        (("PRODML", "2.1"), Detect(Prodml)),
        (("PRODML_FLAT", "1"), Detect(ProdmlFlat)),
        (("PUNIU", "1"), Detect(Puniu)),
        (("rsf", "1"), RuledOut),
        (("SAC", "6"), Detect(Sac)),
        (("SAC", "7"), Detect(Sac)),
        (("segy", "0.0"), Detect(Segy)),
        (("segy", "0.100"), Detect(Segy)),
        (("segy", "1.0"), Detect(Segy)),
        (("segy", "2.0"), Detect(Segy)),
        (("segy", "2.1"), Detect(Segy)),
        (("sentek", "5"), RuledOut),
        (("Silixa_H5", "1"), Detect(SilixaH5)),
        (("Silixa_H5", "2"), Detect(SilixaCarina)),
        (("Silixa_H5", "3"), Detect(SilixaIdas2)),
        (("Sintela_Binary", "3"), RuledOut),
        (("Sintela_Protobuf", "1"), RuledOut),
        (("SR4731", "200"), RuledOut),
        (("TDMS", "4713"), Detect(Tdms)),
        (("TERRA15", "4"), Detect(Terra15)),
        (("TERRA15", "5"), Detect(Terra15)),
        (("TERRA15", "6"), Detect(Terra15)),
        (("Uptech_H5", "1"), Detect(Uptech)),
        (("WAV", ""), RuledOut),
        (("WITSML", "1.4.0.0"), RuledOut),
        (("WITSML", "1.4.1.1"), RuledOut),
        (("XDAS", "1"), Detect(Xdas)),
    ]
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reader_keys_are_names_and_versions() {
        assert_eq!(builtin("DASDAE", "2"), Some(Role::Detect(Detector::Dasdae)));
        assert_eq!(
            builtin("Silixa_H5", "1"),
            Some(Role::Detect(Detector::SilixaH5))
        );
        assert_eq!(
            builtin("Silixa_H5", "2"),
            Some(Role::Detect(Detector::SilixaCarina))
        );
        assert_eq!(builtin("WAV", ""), Some(Role::RuledOut));
        assert_eq!(builtin("DASDAE", "3"), None);
        assert_eq!(builtin("UNKNOWN", "2"), None);
    }

    #[test]
    fn reader_keys_are_unique() {
        let keys: std::collections::HashSet<_> = BUILTINS.iter().map(|(key, _)| key).collect();
        assert_eq!(keys.len(), BUILTINS.len());
    }

    #[test]
    fn the_pin_is_a_release() {
        assert!(pin().starts_with(|c: char| c.is_ascii_digit()));
        assert!(!pin().contains('+'));
    }
}
