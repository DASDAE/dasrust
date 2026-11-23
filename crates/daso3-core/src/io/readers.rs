//! The built-in dascore readers the engine stands in for: each class, and
//! what the engine does for it (runs its detector, or rules it out for a
//! file starting with the HDF5 signature and leaves it to dascore for any
//! other). A reader is the engine's when its
//! class is one of these and the installed dascore is the pinned commit.

use super::detect::Detector;

/// What the engine does for a built-in reader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Detect(Detector),
    RuledOut,
}

/// The role of a built-in reader, by its class's qualified name.
pub fn builtin(class: &str) -> Option<Role> {
    BUILTINS
        .iter()
        .find(|(c, _)| *c == class)
        .map(|(_, role)| *role)
}

/// The dascore commit the engine was written against: the mirror manifest's
/// pin.
pub fn pin() -> &'static str {
    const MANIFEST: &str = include_str!("../../../../docs/mirror.toml");
    MANIFEST
        .lines()
        .find_map(|line| line.strip_prefix("dascore = \"")?.strip_suffix('"'))
        .expect("the manifest states its pin")
}

/// Whether a dascore version (`0.1.26.dev730+g2acc27c4d`) is a build of the
/// pinned commit: its local part names the commit.
pub fn is_pin(version: &str) -> bool {
    let Some((_, local)) = version.split_once("+g") else {
        return false;
    };
    let commit = local.split('.').next().unwrap_or("");
    commit.len() >= 7 && commit.bytes().all(|b| b.is_ascii_hexdigit()) && pin().starts_with(commit)
}

/// What a built-in's metadata method snaps unless told otherwise
/// (`_default_snap`), which daso3 reads with whatever replaces the method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DefaultSnap {
    /// None: the reader decides.
    Unset,
    /// True: every coordinate.
    All,
    /// These coordinates; none for the empty tuple.
    Names(&'static [&'static str]),
}

/// The default snap of a native built-in, by its class's qualified name.
pub fn default_snap(class: &str) -> Option<DefaultSnap> {
    matches!(builtin(class), Some(Role::Detect(_))).then(|| {
        DEFAULT_SNAPS
            .iter()
            .find(|(c, _)| *c == class)
            .map_or(DefaultSnap::Names(&[]), |(_, snap)| *snap)
    })
}

/// Each native built-in whose default snap is not the empty tuple.
pub const DEFAULT_SNAPS: &[(&str, DefaultSnap)] = {
    use DefaultSnap::*;
    const TIME: DefaultSnap = Names(&["time"]);
    const BOTH: DefaultSnap = Names(&["time", "distance"]);
    &[
        ("dascore.io.dasdae.core.DASDAEV1", Unset),
        ("dascore.io.dasdae.core.DASDAEV2", Unset),
        ("dascore.io.dashdf5.core.DASHDF5", TIME),
        ("dascore.io.febus.core.FebusBSLH5V1", BOTH),
        ("dascore.io.febus.core.FebusMTXH5V1", BOTH),
        ("dascore.io.febus.core.FebusT1V1", BOTH),
        ("dascore.io.gdr.core.GDR_V1", TIME),
        ("dascore.io.h5simple.core.H5Simple", All),
        ("dascore.io.neubrex.core.NeubrexRFSV1", Names(&["distance"])),
        ("dascore.io.prodml.core.ProdMLV2_0", TIME),
        ("dascore.io.prodml.core.ProdMLV2_1", TIME),
        ("dascore.io.terra15.core.Terra15FormatterV4", TIME),
        ("dascore.io.terra15.core.Terra15FormatterV5", TIME),
        ("dascore.io.terra15.core.Terra15FormatterV6", TIME),
        ("dascore.io.uptech.core.UptechH5V1", TIME),
    ]
};

/// Each native built-in's class, by its qualified name.
pub fn natives() -> impl Iterator<Item = &'static str> {
    BUILTINS
        .iter()
        .filter(|(_, role)| matches!(role, Role::Detect(_)))
        .map(|(class, _)| *class)
}

/// Each built-in reader's class, by its qualified name, and its role.
const BUILTINS: &[(&str, Role)] = {
    use Detector::*;
    use Role::*;
    &[
        ("dascore.io.ai4eps.core.AI4EPSV1", Detect(Ai4eps)),
        ("dascore.io.ap_sensing.core.APSensingV10", Detect(ApSensing)),
        ("dascore.io.asdf.core.ASDFV1", Detect(Asdf)),
        ("dascore.io.arrow.core.ArrowV1", RuledOut),
        ("dascore.io.dasdae.core.DASDAEV1", Detect(Dasdae)),
        ("dascore.io.dasdae.core.DASDAEV2", Detect(Dasdae)),
        ("dascore.io.dashdf5.core.DASHDF5", Detect(Dashdf5)),
        ("dascore.io.dasvader.core.DASVaderV1", Detect(Dasvader)),
        ("dascore.io.febus.core.Febus1", Detect(Febus)),
        ("dascore.io.febus.core.Febus2", Detect(Febus)),
        ("dascore.io.febus.core.FebusBSLH5V1", Detect(FebusBsl)),
        ("dascore.io.febus.core.FebusG1CSV1", RuledOut),
        ("dascore.io.febus.core.FebusMTXH5V1", Detect(FebusMtx)),
        ("dascore.io.febus.core.FebusT1V1", Detect(FebusT1)),
        ("dascore.io.gdr.core.GDR_V1", Detect(Gdr)),
        ("dascore.io.h5simple.core.H5Simple", Detect(H5Simple)),
        ("dascore.io.mseed.core.MSeedV2", Detect(Mseed)),
        ("dascore.io.mseed.core.MSeedV3", Detect(Mseed)),
        ("dascore.io.netcdf.core.NetCDF3V1", RuledOut),
        ("dascore.io.netcdf.core.NetCDFNoCF", Detect(NetcdfNoCf)),
        ("dascore.io.netcdf.core.NetCDFCFV18", Detect(NetcdfCf)),
        ("dascore.io.neubrex.core.NeubrexDASV1", Detect(NeubrexDas)),
        ("dascore.io.neubrex.core.NeubrexRFSV1", Detect(NeubrexRfs)),
        ("dascore.io.nokia.core.NokiaOFDRV1", RuledOut),
        ("dascore.io.nokia.core.NokiaOFDRH5V1", Detect(NokiaH5)),
        ("dascore.io.odh4.core.ODH4V1", Detect(Odh4)),
        ("dascore.io.optodas.core.OptoDASV10", Detect(OptoDas)),
        ("dascore.io.optodas.core.OptoDASV11", Detect(OptoDas)),
        ("dascore.io.optodas.core.OptoDASV7", Detect(OptoDas)),
        ("dascore.io.optodas.core.OptoDASV8", Detect(OptoDas)),
        ("dascore.io.optodas.core.OptoDASV9", Detect(OptoDas)),
        ("dascore.io.pickle.core.PickleIO", RuledOut),
        ("dascore.io.prodml.core.ProdMLV2_0", Detect(Prodml)),
        ("dascore.io.prodml.core.ProdMLV2_1", Detect(Prodml)),
        ("dascore.io.prodml.core.ProdMLFlatV1", Detect(ProdmlFlat)),
        ("dascore.io.puniu.core.PuniuV1", Detect(Puniu)),
        ("dascore.io.rsf.core.RSFV1", RuledOut),
        ("dascore.io.sac.core.SacV6", Detect(Sac)),
        ("dascore.io.sac.core.SacV7", Detect(Sac)),
        ("dascore.io.segy.core.SegyV0_0", Detect(Segy)),
        ("dascore.io.segy.core.SegyV0_100", Detect(Segy)),
        ("dascore.io.segy.core.SegyV1_0", Detect(Segy)),
        ("dascore.io.segy.core.SegyV2_0", Detect(Segy)),
        ("dascore.io.segy.core.SegyV2_1", Detect(Segy)),
        ("dascore.io.sentek.core.SentekV5", RuledOut),
        ("dascore.io.silixah5.core.SilixaH5V1", Detect(SilixaH5)),
        ("dascore.io.silixah5.core.SilixaH5V2", Detect(SilixaCarina)),
        ("dascore.io.silixah5.core.SilixaH5V3", Detect(SilixaIdas2)),
        ("dascore.io.sintela.core.SintelaBinaryV3", RuledOut),
        ("dascore.io.sintela.core.SintelaProtobufV1", RuledOut),
        ("dascore.io.sr4731.core.SR4731V200", RuledOut),
        ("dascore.io.tdms.core.TDMSFormatterV4713", Detect(Tdms)),
        (
            "dascore.io.terra15.core.Terra15FormatterV4",
            Detect(Terra15),
        ),
        (
            "dascore.io.terra15.core.Terra15FormatterV5",
            Detect(Terra15),
        ),
        (
            "dascore.io.terra15.core.Terra15FormatterV6",
            Detect(Terra15),
        ),
        ("dascore.io.uptech.core.UptechH5V1", Detect(Uptech)),
        ("dascore.io.wav.core.WavIO", RuledOut),
        ("dascore.io.witsml.core.WITSMLV1400", RuledOut),
        ("dascore.io.witsml.core.WITSMLV1411", RuledOut),
        ("dascore.io.xdas.core.XdasV1", Detect(Xdas)),
    ]
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pin_is_a_commit() {
        assert_eq!(pin().len(), 40);
        assert!(pin().bytes().all(|b| b.is_ascii_hexdigit()));
    }

    #[test]
    fn versions_of_the_pin() {
        let short = &pin()[..9];
        assert!(is_pin(&format!("0.1.26.dev722+g{short}")));
        assert!(is_pin(&format!("0.1.26.dev722+g{short}.d20261122")));
        assert!(!is_pin("0.1.26"));
        assert!(!is_pin("0.1.26.dev722+g0000000"));
        assert!(!is_pin(&format!("0.1.26.dev722+g{}", &short[..6])));
    }
}
