//! The built-in dascore readers the engine stands in for: each class, what
//! the engine does for it (runs its detector, or rules it out for a file
//! starting with the HDF5 signature), and the dascore methods and functions
//! that stand behind it. Their source hashes at the pin are the mirror
//! manifest's. A reader is the engine's only while each of those is
//! dascore's own, unchanged.

use std::collections::HashMap;
use std::sync::OnceLock;

use super::detect::Detector;

/// What the engine does for a built-in reader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Detect(Detector),
    RuledOut,
}

/// A dascore definition a reader depends on, by qualified name: a method,
/// found on the reader's class by its last part, where the part before
/// names a class; else a function, found by the name. `attr=name` is a
/// class attribute bound to the function `name`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mirror(pub &'static str);

impl Mirror {
    /// The definition's qualified name.
    pub fn name(self) -> &'static str {
        self.0.split_once('=').map_or(self.0, |(_, name)| name)
    }

    /// The attribute the reader's class holds it under, for a method.
    pub fn attr(self) -> Option<&'static str> {
        if let Some((attr, _)) = self.0.split_once('=') {
            return Some(attr);
        }
        let mut parts = self.0.rsplit('.');
        let last = parts.next()?;
        let class = parts.next()?;
        class
            .starts_with(|c: char| c.is_ascii_uppercase())
            .then_some(last)
    }
}

/// Every reader's detection goes through dascore's `FiberIO.get_format`.
pub const GET_FORMAT: Mirror = Mirror("dascore.io.core.FiberIO.get_format");

/// One built-in reader.
#[derive(Clone, Copy, Debug)]
pub struct Builtin {
    /// The class's qualified name.
    pub class: &'static str,
    pub role: Role,
    pub mirrors: &'static [Mirror],
}

/// The built-in reader of a class, by its qualified name.
pub fn builtin(class: &str) -> Option<&'static Builtin> {
    BUILTINS.iter().find(|b| b.class == class)
}

/// The mirror manifest, which `scripts/pin_diff.py --write` keeps.
const MANIFEST: &str = include_str!("../../../../docs/mirror.toml");

/// The source hash at the pin of a definition daso3 mirrors, as the
/// manifest's `"name" = "hash"` lines state it.
pub fn hash(name: &str) -> Option<&'static str> {
    static HASHES: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let quoted = |s: &'static str| s.trim().strip_prefix('"')?.strip_suffix('"');
        MANIFEST
            .lines()
            .filter_map(|line| {
                let (name, hash) = line.split_once(" = ")?;
                Some((quoted(name)?, quoted(hash)?))
            })
            .collect()
    });
    hashes.get(name).copied()
}

pub const BUILTINS: &[Builtin] = &[
    Builtin {
        class: "dascore.io.ai4eps.core.AI4EPSV1",
        role: Role::Detect(Detector::Ai4eps),
        mirrors: &[
            Mirror("dascore.io.ai4eps.core.AI4EPSV1.get_version"),
            Mirror("dascore.io.ai4eps.utils._is_ai4eps"),
            Mirror("dascore.utils.hdf5.h5_matches_structure"),
        ],
    },
    Builtin {
        class: "dascore.io.ap_sensing.core.APSensingV10",
        role: Role::Detect(Detector::ApSensing),
        mirrors: &[
            Mirror("dascore.io.ap_sensing.core.APSensingV10.get_version"),
            Mirror("dascore.io.ap_sensing.utils._get_version_string"),
            Mirror("dascore.utils.misc._maybe_unpack"),
        ],
    },
    Builtin {
        class: "dascore.io.asdf.core.ASDFV1",
        role: Role::Detect(Detector::Asdf),
        mirrors: &[
            Mirror("dascore.io.asdf.core.ASDFV1.get_version"),
            Mirror("dascore.io.asdf.utils.get_asdf_version"),
        ],
    },
    Builtin {
        class: "dascore.io.arrow.core.ArrowV1",
        role: Role::RuledOut,
        mirrors: &[Mirror("dascore.io.arrow.core.ArrowV1.get_version")],
    },
    Builtin {
        class: "dascore.io.dasdae.core.DASDAEV1",
        role: Role::Detect(Detector::Dasdae),
        mirrors: &[Mirror("dascore.io.dasdae.core.DASDAEV1.get_version")],
    },
    Builtin {
        class: "dascore.io.dasdae.core.DASDAEV2",
        role: Role::Detect(Detector::Dasdae),
        mirrors: &[Mirror("dascore.io.dasdae.core.DASDAEV1.get_version")],
    },
    Builtin {
        class: "dascore.io.dashdf5.core.DASHDF5",
        role: Role::Detect(Detector::Dashdf5),
        mirrors: &[
            Mirror("dascore.io.dashdf5.core.DASHDF5.get_version"),
            Mirror("dascore.io.dashdf5.utils._get_cf_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.dasvader.core.DASVaderV1",
        role: Role::Detect(Detector::Dasvader),
        mirrors: &[
            Mirror("dascore.io.dasvader.core.DASVaderV1.get_version"),
            Mirror("dascore.io.dasvader.utils._is_dasvader_jld2"),
            Mirror("dascore.io.dasvader.utils._get_reference_names"),
        ],
    },
    Builtin {
        class: "dascore.io.febus.core.Febus1",
        role: Role::Detect(Detector::Febus),
        mirrors: &[
            Mirror("dascore.io.febus.core.Febus2.get_version"),
            Mirror("dascore.io.febus.a1utils._get_febus_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.febus.core.Febus2",
        role: Role::Detect(Detector::Febus),
        mirrors: &[
            Mirror("dascore.io.febus.core.Febus2.get_version"),
            Mirror("dascore.io.febus.a1utils._get_febus_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.febus.core.FebusBSLH5V1",
        role: Role::Detect(Detector::FebusBsl),
        mirrors: &[
            Mirror("dascore.io.febus.core.FebusBSLH5V1.get_version"),
            Mirror("dascore.io.febus.g1utils._bsl_version"),
            Mirror("dascore.io.febus.g1utils._get_g1_h5_version"),
            Mirror("dascore.io.febus.g1utils._get_g1_h5_mapped_attrs"),
            Mirror("dascore.utils.misc.maybe_get_items"),
            Mirror("dascore.utils.misc._maybe_unpack"),
        ],
    },
    Builtin {
        class: "dascore.io.febus.core.FebusG1CSV1",
        role: Role::RuledOut,
        mirrors: &[Mirror("dascore.io.febus.core.FebusG1CSV1.get_version")],
    },
    Builtin {
        class: "dascore.io.febus.core.FebusMTXH5V1",
        role: Role::Detect(Detector::FebusMtx),
        mirrors: &[
            Mirror("dascore.io.febus.core.FebusMTXH5V1.get_version"),
            Mirror("dascore.io.febus.g1utils._mtx_version"),
            Mirror("dascore.io.febus.g1utils._get_g1_h5_version"),
            Mirror("dascore.io.febus.g1utils._get_g1_h5_mapped_attrs"),
            Mirror("dascore.utils.misc.maybe_get_items"),
            Mirror("dascore.utils.misc._maybe_unpack"),
        ],
    },
    Builtin {
        class: "dascore.io.febus.core.FebusT1V1",
        role: Role::Detect(Detector::FebusT1),
        mirrors: &[
            Mirror("dascore.io.febus.core.FebusT1V1.get_version"),
            Mirror("dascore.io.febus.t1utils._is_t1_file"),
        ],
    },
    Builtin {
        class: "dascore.io.gdr.core.GDR_V1",
        role: Role::Detect(Detector::Gdr),
        mirrors: &[
            Mirror("dascore.io.gdr.core.GDR_V1.get_version"),
            Mirror("dascore.io.gdr.utils_das._get_version"),
            Mirror("dascore.utils.hdf5.h5_matches_structure"),
        ],
    },
    Builtin {
        class: "dascore.io.h5simple.core.H5Simple",
        role: Role::Detect(Detector::H5Simple),
        mirrors: &[
            Mirror("dascore.io.h5simple.core.H5Simple.get_version"),
            Mirror("dascore.io.h5simple.utils._is_h5simple"),
            Mirror("dascore.io.h5simple.utils._has_required_arrays"),
            Mirror("dascore.io.h5simple.utils._no_format_or_simple_specified"),
            Mirror("dascore.io.xdas.utils.is_xdas_file"),
            Mirror("dascore.utils.misc._maybe_unpack"),
        ],
    },
    Builtin {
        class: "dascore.io.mseed.core.MSeedV2",
        role: Role::RuledOut,
        mirrors: &[Mirror("dascore.io.mseed.core.MSeedV2.get_version")],
    },
    Builtin {
        class: "dascore.io.mseed.core.MSeedV3",
        role: Role::RuledOut,
        mirrors: &[Mirror("dascore.io.mseed.core.MSeedV2.get_version")],
    },
    Builtin {
        class: "dascore.io.netcdf.core.NetCDF3V1",
        role: Role::RuledOut,
        mirrors: &[Mirror("dascore.io.netcdf.core.NetCDF3V1.get_version")],
    },
    Builtin {
        class: "dascore.io.netcdf.core.NetCDFNoCF",
        role: Role::Detect(Detector::NetcdfNoCf),
        mirrors: &[
            Mirror("dascore.io.netcdf.core.NetCDFNoCF.get_version"),
            Mirror("dascore.io.netcdf.core._takes_cf"),
        ],
    },
    Builtin {
        class: "dascore.io.netcdf.core.NetCDFCFV18",
        role: Role::Detect(Detector::NetcdfCf),
        mirrors: &[
            Mirror("dascore.io.netcdf.core.NetCDFCFV18.get_version"),
            Mirror("dascore.io.netcdf.core._takes_cf"),
            Mirror("dascore.io.netcdf.utils.is_netcdf4_file"),
            Mirror("dascore.io.xdas.utils.is_xdas_file"),
        ],
    },
    Builtin {
        class: "dascore.io.neubrex.core.NeubrexDASV1",
        role: Role::Detect(Detector::NeubrexDas),
        mirrors: &[
            Mirror("dascore.io.neubrex.core.NeubrexDASV1.get_version"),
            Mirror("dascore.io.neubrex.utils_das._is_neubrex"),
        ],
    },
    Builtin {
        class: "dascore.io.neubrex.core.NeubrexRFSV1",
        role: Role::Detect(Detector::NeubrexRfs),
        mirrors: &[
            Mirror("dascore.io.neubrex.core.NeubrexRFSV1.get_version"),
            Mirror("dascore.io.neubrex.utils_rfs._is_neubrex"),
        ],
    },
    Builtin {
        class: "dascore.io.nokia.core.NokiaOFDRV1",
        role: Role::RuledOut,
        mirrors: &[Mirror("dascore.io.nokia.core.NokiaOFDRV1.get_version")],
    },
    Builtin {
        class: "dascore.io.nokia.core.NokiaOFDRH5V1",
        role: Role::Detect(Detector::NokiaH5),
        mirrors: &[Mirror("dascore.io.nokia.core.NokiaOFDRH5V1.get_version")],
    },
    Builtin {
        class: "dascore.io.odh4.core.ODH4V1",
        role: Role::Detect(Detector::Odh4),
        mirrors: &[
            Mirror("dascore.io.odh4.core.ODH4V1.get_version"),
            Mirror("dascore.io.odh4.utils._is_odh4"),
        ],
    },
    Builtin {
        class: "dascore.io.optodas.core.OptoDASV10",
        role: Role::Detect(Detector::OptoDas),
        mirrors: &[
            Mirror("dascore.io.optodas.core.OptoDASV8.get_version"),
            Mirror("dascore.io.optodas.utils._get_opto_das_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.optodas.core.OptoDASV11",
        role: Role::Detect(Detector::OptoDas),
        mirrors: &[
            Mirror("dascore.io.optodas.core.OptoDASV8.get_version"),
            Mirror("dascore.io.optodas.utils._get_opto_das_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.optodas.core.OptoDASV7",
        role: Role::Detect(Detector::OptoDas),
        mirrors: &[
            Mirror("dascore.io.optodas.core.OptoDASV8.get_version"),
            Mirror("dascore.io.optodas.utils._get_opto_das_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.optodas.core.OptoDASV8",
        role: Role::Detect(Detector::OptoDas),
        mirrors: &[
            Mirror("dascore.io.optodas.core.OptoDASV8.get_version"),
            Mirror("dascore.io.optodas.utils._get_opto_das_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.optodas.core.OptoDASV9",
        role: Role::Detect(Detector::OptoDas),
        mirrors: &[
            Mirror("dascore.io.optodas.core.OptoDASV8.get_version"),
            Mirror("dascore.io.optodas.utils._get_opto_das_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.pickle.core.PickleIO",
        role: Role::RuledOut,
        mirrors: &[Mirror("dascore.io.pickle.core.PickleIO.get_version")],
    },
    Builtin {
        class: "dascore.io.prodml.core.ProdMLV2_0",
        role: Role::Detect(Detector::Prodml),
        mirrors: &[
            Mirror("dascore.io.prodml.core.ProdMLV2_0.get_version"),
            Mirror("dascore.io.prodml.utils._get_prodml_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.prodml.core.ProdMLV2_1",
        role: Role::Detect(Detector::Prodml),
        mirrors: &[
            Mirror("dascore.io.prodml.core.ProdMLV2_0.get_version"),
            Mirror("dascore.io.prodml.utils._get_prodml_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.prodml.core.ProdMLFlatV1",
        role: Role::Detect(Detector::ProdmlFlat),
        mirrors: &[
            Mirror("dascore.io.prodml.core.ProdMLFlatV1.get_version"),
            Mirror("dascore.io.prodml.utils._is_flat_prodml"),
        ],
    },
    Builtin {
        class: "dascore.io.puniu.core.PuniuV1",
        role: Role::Detect(Detector::Puniu),
        mirrors: &[
            Mirror("dascore.io.puniu.core.PuniuV1.get_version"),
            Mirror("dascore.io.puniu.utils._is_puniu"),
            Mirror("dascore.io.puniu.utils._version"),
            Mirror("dascore.io.puniu.utils._scalar"),
            Mirror("dascore.io.puniu.utils._text"),
        ],
    },
    Builtin {
        class: "dascore.io.rsf.core.RSFV1",
        role: Role::RuledOut,
        mirrors: &[Mirror("dascore.io.rsf.core.RSFV1.get_version")],
    },
    Builtin {
        class: "dascore.io.segy.core.SegyV0_0",
        role: Role::RuledOut,
        mirrors: &[Mirror("dascore.io.segy.core.SegyV1_0.get_version")],
    },
    Builtin {
        class: "dascore.io.segy.core.SegyV0_100",
        role: Role::RuledOut,
        mirrors: &[Mirror("dascore.io.segy.core.SegyV1_0.get_version")],
    },
    Builtin {
        class: "dascore.io.segy.core.SegyV1_0",
        role: Role::RuledOut,
        mirrors: &[Mirror("dascore.io.segy.core.SegyV1_0.get_version")],
    },
    Builtin {
        class: "dascore.io.segy.core.SegyV2_0",
        role: Role::RuledOut,
        mirrors: &[Mirror("dascore.io.segy.core.SegyV1_0.get_version")],
    },
    Builtin {
        class: "dascore.io.segy.core.SegyV2_1",
        role: Role::RuledOut,
        mirrors: &[Mirror("dascore.io.segy.core.SegyV1_0.get_version")],
    },
    Builtin {
        class: "dascore.io.sentek.core.SentekV5",
        role: Role::RuledOut,
        mirrors: &[Mirror("dascore.io.sentek.core.SentekV5.get_version")],
    },
    Builtin {
        class: "dascore.io.silixah5.core.SilixaH5V1",
        role: Role::Detect(Detector::SilixaH5),
        mirrors: &[
            Mirror("dascore.io.silixah5.core.SilixaH5V1.get_version"),
            Mirror("_version_check=dascore.io.silixah5.utils._get_version_string"),
        ],
    },
    Builtin {
        class: "dascore.io.silixah5.core.SilixaH5V2",
        role: Role::Detect(Detector::SilixaCarina),
        mirrors: &[
            Mirror("dascore.io.silixah5.core.SilixaH5V1.get_version"),
            Mirror("_version_check=dascore.io.silixah5.utils._get_carina_version_string"),
        ],
    },
    Builtin {
        class: "dascore.io.silixah5.core.SilixaH5V3",
        role: Role::Detect(Detector::SilixaIdas2),
        mirrors: &[
            Mirror("dascore.io.silixah5.core.SilixaH5V1.get_version"),
            Mirror("_version_check=dascore.io.silixah5.utils._get_idas2_version_string"),
        ],
    },
    Builtin {
        class: "dascore.io.sintela.core.SintelaBinaryV3",
        role: Role::RuledOut,
        mirrors: &[Mirror(
            "dascore.io.sintela.core.SintelaBinaryV3.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.sintela.core.SintelaProtobufV1",
        role: Role::RuledOut,
        mirrors: &[Mirror(
            "dascore.io.sintela.core.SintelaProtobufV1.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.sr4731.core.SR4731V200",
        role: Role::RuledOut,
        mirrors: &[Mirror("dascore.io.sr4731.core.SR4731V200.get_version")],
    },
    Builtin {
        class: "dascore.io.tdms.core.TDMSFormatterV4713",
        role: Role::RuledOut,
        mirrors: &[Mirror(
            "dascore.io.tdms.core.TDMSFormatterV4713.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.terra15.core.Terra15FormatterV4",
        role: Role::Detect(Detector::Terra15),
        mirrors: &[
            Mirror("dascore.io.terra15.core.Terra15FormatterV4.get_version"),
            Mirror("dascore.io.terra15.utils._get_terra15_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.terra15.core.Terra15FormatterV5",
        role: Role::Detect(Detector::Terra15),
        mirrors: &[
            Mirror("dascore.io.terra15.core.Terra15FormatterV4.get_version"),
            Mirror("dascore.io.terra15.utils._get_terra15_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.terra15.core.Terra15FormatterV6",
        role: Role::Detect(Detector::Terra15),
        mirrors: &[
            Mirror("dascore.io.terra15.core.Terra15FormatterV4.get_version"),
            Mirror("dascore.io.terra15.utils._get_terra15_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.uptech.core.UptechH5V1",
        role: Role::Detect(Detector::Uptech),
        mirrors: &[
            Mirror("dascore.io.uptech.core.UptechH5V1.get_version"),
            Mirror("dascore.io.uptech.utils._is_uptech"),
        ],
    },
    Builtin {
        class: "dascore.io.wav.core.WavIO",
        role: Role::RuledOut,
        mirrors: &[Mirror("dascore.io.core.FiberIO.get_version")],
    },
    Builtin {
        class: "dascore.io.witsml.core.WITSMLV1400",
        role: Role::RuledOut,
        mirrors: &[Mirror("dascore.io.witsml.core.WITSMLV1411.get_version")],
    },
    Builtin {
        class: "dascore.io.witsml.core.WITSMLV1411",
        role: Role::RuledOut,
        mirrors: &[Mirror("dascore.io.witsml.core.WITSMLV1411.get_version")],
    },
    Builtin {
        class: "dascore.io.xdas.core.XdasV1",
        role: Role::Detect(Detector::Xdas),
        mirrors: &[
            Mirror("dascore.io.xdas.core.XdasV1.get_version"),
            Mirror("dascore.io.xdas.utils.is_xdas_file"),
        ],
    },
];
