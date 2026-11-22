//! The built-in dascore readers the engine stands in for: each class, what
//! the engine does for it (runs its detector, or rules it out for a file
//! starting with the HDF5 signature), and the dascore methods and functions
//! that stand behind it, each with its source hash at the pin. A reader is
//! the engine's only while each of those is dascore's own, unchanged.

use super::detect::Detector;

/// What the engine does for a built-in reader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Detect(Detector),
    RuledOut,
}

/// A dascore definition a reader depends on: a method found on the
/// reader's class by attribute, or a function found by its qualified name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mirror {
    pub attr: Option<&'static str>,
    pub name: &'static str,
}

impl Mirror {
    pub const fn attr(attr: &'static str, name: &'static str) -> Mirror {
        Mirror {
            attr: Some(attr),
            name,
        }
    }

    pub const fn function(name: &'static str) -> Mirror {
        Mirror { attr: None, name }
    }
}

/// Every reader's detection goes through dascore's `FiberIO.get_format`.
pub const GET_FORMAT: Mirror = Mirror::attr("get_format", "dascore.io.core.FiberIO.get_format");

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

/// The source hash at the pin of a definition the engine stands in for,
/// for detection or a kernel.
pub fn hash(name: &str) -> Option<&'static str> {
    HASHES.iter().find(|(n, _)| *n == name).map(|(_, h)| *h)
}

pub const BUILTINS: &[Builtin] = &[
    Builtin {
        class: "dascore.io.ai4eps.core.AI4EPSV1",
        role: Role::Detect(Detector::Ai4eps),
        mirrors: &[
            Mirror::attr("get_version", "dascore.io.ai4eps.core.AI4EPSV1.get_version"),
            Mirror::function("dascore.io.ai4eps.utils._is_ai4eps"),
            Mirror::function("dascore.utils.hdf5.h5_matches_structure"),
        ],
    },
    Builtin {
        class: "dascore.io.ap_sensing.core.APSensingV10",
        role: Role::Detect(Detector::ApSensing),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.ap_sensing.core.APSensingV10.get_version",
            ),
            Mirror::function("dascore.io.ap_sensing.utils._get_version_string"),
            Mirror::function("dascore.utils.misc._maybe_unpack"),
        ],
    },
    Builtin {
        class: "dascore.io.asdf.core.ASDFV1",
        role: Role::Detect(Detector::Asdf),
        mirrors: &[
            Mirror::attr("get_version", "dascore.io.asdf.core.ASDFV1.get_version"),
            Mirror::function("dascore.io.asdf.utils.get_asdf_version"),
        ],
    },
    Builtin {
        class: "dascore.io.arrow.core.ArrowV1",
        role: Role::RuledOut,
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.arrow.core.ArrowV1.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.dasdae.core.DASDAEV1",
        role: Role::Detect(Detector::Dasdae),
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.dasdae.core.DASDAEV1.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.dasdae.core.DASDAEV2",
        role: Role::Detect(Detector::Dasdae),
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.dasdae.core.DASDAEV1.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.dashdf5.core.DASHDF5",
        role: Role::Detect(Detector::Dashdf5),
        mirrors: &[
            Mirror::attr("get_version", "dascore.io.dashdf5.core.DASHDF5.get_version"),
            Mirror::function("dascore.io.dashdf5.utils._get_cf_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.dasvader.core.DASVaderV1",
        role: Role::Detect(Detector::Dasvader),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.dasvader.core.DASVaderV1.get_version",
            ),
            Mirror::function("dascore.io.dasvader.utils._is_dasvader_jld2"),
            Mirror::function("dascore.io.dasvader.utils._get_reference_names"),
        ],
    },
    Builtin {
        class: "dascore.io.febus.core.Febus1",
        role: Role::Detect(Detector::Febus),
        mirrors: &[
            Mirror::attr("get_version", "dascore.io.febus.core.Febus2.get_version"),
            Mirror::function("dascore.io.febus.a1utils._get_febus_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.febus.core.Febus2",
        role: Role::Detect(Detector::Febus),
        mirrors: &[
            Mirror::attr("get_version", "dascore.io.febus.core.Febus2.get_version"),
            Mirror::function("dascore.io.febus.a1utils._get_febus_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.febus.core.FebusBSLH5V1",
        role: Role::Detect(Detector::FebusBsl),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.febus.core.FebusBSLH5V1.get_version",
            ),
            Mirror::function("dascore.io.febus.g1utils._bsl_version"),
            Mirror::function("dascore.io.febus.g1utils._get_g1_h5_version"),
            Mirror::function("dascore.io.febus.g1utils._get_g1_h5_mapped_attrs"),
            Mirror::function("dascore.utils.misc.maybe_get_items"),
            Mirror::function("dascore.utils.misc._maybe_unpack"),
        ],
    },
    Builtin {
        class: "dascore.io.febus.core.FebusG1CSV1",
        role: Role::RuledOut,
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.febus.core.FebusG1CSV1.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.febus.core.FebusMTXH5V1",
        role: Role::Detect(Detector::FebusMtx),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.febus.core.FebusMTXH5V1.get_version",
            ),
            Mirror::function("dascore.io.febus.g1utils._mtx_version"),
            Mirror::function("dascore.io.febus.g1utils._get_g1_h5_version"),
            Mirror::function("dascore.io.febus.g1utils._get_g1_h5_mapped_attrs"),
            Mirror::function("dascore.utils.misc.maybe_get_items"),
            Mirror::function("dascore.utils.misc._maybe_unpack"),
        ],
    },
    Builtin {
        class: "dascore.io.febus.core.FebusT1V1",
        role: Role::Detect(Detector::FebusT1),
        mirrors: &[
            Mirror::attr("get_version", "dascore.io.febus.core.FebusT1V1.get_version"),
            Mirror::function("dascore.io.febus.t1utils._is_t1_file"),
        ],
    },
    Builtin {
        class: "dascore.io.gdr.core.GDR_V1",
        role: Role::Detect(Detector::Gdr),
        mirrors: &[
            Mirror::attr("get_version", "dascore.io.gdr.core.GDR_V1.get_version"),
            Mirror::function("dascore.io.gdr.utils_das._get_version"),
            Mirror::function("dascore.utils.hdf5.h5_matches_structure"),
        ],
    },
    Builtin {
        class: "dascore.io.h5simple.core.H5Simple",
        role: Role::Detect(Detector::H5Simple),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.h5simple.core.H5Simple.get_version",
            ),
            Mirror::function("dascore.io.h5simple.utils._is_h5simple"),
            Mirror::function("dascore.io.h5simple.utils._has_required_arrays"),
            Mirror::function("dascore.io.h5simple.utils._no_format_or_simple_specified"),
            Mirror::function("dascore.io.xdas.utils.is_xdas_file"),
            Mirror::function("dascore.utils.misc._maybe_unpack"),
        ],
    },
    Builtin {
        class: "dascore.io.mseed.core.MSeedV2",
        role: Role::RuledOut,
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.mseed.core.MSeedV2.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.mseed.core.MSeedV3",
        role: Role::RuledOut,
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.mseed.core.MSeedV2.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.netcdf.core.NetCDF3V1",
        role: Role::RuledOut,
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.netcdf.core.NetCDF3V1.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.netcdf.core.NetCDFNoCF",
        role: Role::Detect(Detector::NetcdfNoCf),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.netcdf.core.NetCDFNoCF.get_version",
            ),
            Mirror::function("dascore.io.netcdf.core._takes_cf"),
        ],
    },
    Builtin {
        class: "dascore.io.netcdf.core.NetCDFCFV18",
        role: Role::Detect(Detector::NetcdfCf),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.netcdf.core.NetCDFCFV18.get_version",
            ),
            Mirror::function("dascore.io.netcdf.core._takes_cf"),
            Mirror::function("dascore.io.netcdf.utils.is_netcdf4_file"),
            Mirror::function("dascore.io.xdas.utils.is_xdas_file"),
        ],
    },
    Builtin {
        class: "dascore.io.neubrex.core.NeubrexDASV1",
        role: Role::Detect(Detector::NeubrexDas),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.neubrex.core.NeubrexDASV1.get_version",
            ),
            Mirror::function("dascore.io.neubrex.utils_das._is_neubrex"),
        ],
    },
    Builtin {
        class: "dascore.io.neubrex.core.NeubrexRFSV1",
        role: Role::Detect(Detector::NeubrexRfs),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.neubrex.core.NeubrexRFSV1.get_version",
            ),
            Mirror::function("dascore.io.neubrex.utils_rfs._is_neubrex"),
        ],
    },
    Builtin {
        class: "dascore.io.nokia.core.NokiaOFDRV1",
        role: Role::RuledOut,
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.nokia.core.NokiaOFDRV1.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.nokia.core.NokiaOFDRH5V1",
        role: Role::Detect(Detector::NokiaH5),
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.nokia.core.NokiaOFDRH5V1.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.odh4.core.ODH4V1",
        role: Role::Detect(Detector::Odh4),
        mirrors: &[
            Mirror::attr("get_version", "dascore.io.odh4.core.ODH4V1.get_version"),
            Mirror::function("dascore.io.odh4.utils._is_odh4"),
        ],
    },
    Builtin {
        class: "dascore.io.optodas.core.OptoDASV10",
        role: Role::Detect(Detector::OptoDas),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.optodas.core.OptoDASV8.get_version",
            ),
            Mirror::function("dascore.io.optodas.utils._get_opto_das_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.optodas.core.OptoDASV11",
        role: Role::Detect(Detector::OptoDas),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.optodas.core.OptoDASV8.get_version",
            ),
            Mirror::function("dascore.io.optodas.utils._get_opto_das_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.optodas.core.OptoDASV7",
        role: Role::Detect(Detector::OptoDas),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.optodas.core.OptoDASV8.get_version",
            ),
            Mirror::function("dascore.io.optodas.utils._get_opto_das_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.optodas.core.OptoDASV8",
        role: Role::Detect(Detector::OptoDas),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.optodas.core.OptoDASV8.get_version",
            ),
            Mirror::function("dascore.io.optodas.utils._get_opto_das_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.optodas.core.OptoDASV9",
        role: Role::Detect(Detector::OptoDas),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.optodas.core.OptoDASV8.get_version",
            ),
            Mirror::function("dascore.io.optodas.utils._get_opto_das_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.pickle.core.PickleIO",
        role: Role::RuledOut,
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.pickle.core.PickleIO.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.prodml.core.ProdMLV2_0",
        role: Role::Detect(Detector::Prodml),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.prodml.core.ProdMLV2_0.get_version",
            ),
            Mirror::function("dascore.io.prodml.utils._get_prodml_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.prodml.core.ProdMLV2_1",
        role: Role::Detect(Detector::Prodml),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.prodml.core.ProdMLV2_0.get_version",
            ),
            Mirror::function("dascore.io.prodml.utils._get_prodml_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.prodml.core.ProdMLFlatV1",
        role: Role::Detect(Detector::ProdmlFlat),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.prodml.core.ProdMLFlatV1.get_version",
            ),
            Mirror::function("dascore.io.prodml.utils._is_flat_prodml"),
        ],
    },
    Builtin {
        class: "dascore.io.puniu.core.PuniuV1",
        role: Role::Detect(Detector::Puniu),
        mirrors: &[
            Mirror::attr("get_version", "dascore.io.puniu.core.PuniuV1.get_version"),
            Mirror::function("dascore.io.puniu.utils._is_puniu"),
            Mirror::function("dascore.io.puniu.utils._version"),
            Mirror::function("dascore.io.puniu.utils._scalar"),
            Mirror::function("dascore.io.puniu.utils._text"),
        ],
    },
    Builtin {
        class: "dascore.io.rsf.core.RSFV1",
        role: Role::RuledOut,
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.rsf.core.RSFV1.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.segy.core.SegyV0_0",
        role: Role::RuledOut,
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.segy.core.SegyV1_0.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.segy.core.SegyV0_100",
        role: Role::RuledOut,
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.segy.core.SegyV1_0.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.segy.core.SegyV1_0",
        role: Role::RuledOut,
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.segy.core.SegyV1_0.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.segy.core.SegyV2_0",
        role: Role::RuledOut,
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.segy.core.SegyV1_0.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.segy.core.SegyV2_1",
        role: Role::RuledOut,
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.segy.core.SegyV1_0.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.sentek.core.SentekV5",
        role: Role::RuledOut,
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.sentek.core.SentekV5.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.silixah5.core.SilixaH5V1",
        role: Role::Detect(Detector::SilixaH5),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.silixah5.core.SilixaH5V1.get_version",
            ),
            Mirror::attr(
                "_version_check",
                "dascore.io.silixah5.utils._get_version_string",
            ),
        ],
    },
    Builtin {
        class: "dascore.io.silixah5.core.SilixaH5V2",
        role: Role::Detect(Detector::SilixaCarina),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.silixah5.core.SilixaH5V1.get_version",
            ),
            Mirror::attr(
                "_version_check",
                "dascore.io.silixah5.utils._get_carina_version_string",
            ),
        ],
    },
    Builtin {
        class: "dascore.io.silixah5.core.SilixaH5V3",
        role: Role::Detect(Detector::SilixaIdas2),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.silixah5.core.SilixaH5V1.get_version",
            ),
            Mirror::attr(
                "_version_check",
                "dascore.io.silixah5.utils._get_idas2_version_string",
            ),
        ],
    },
    Builtin {
        class: "dascore.io.sintela.core.SintelaBinaryV3",
        role: Role::RuledOut,
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.sintela.core.SintelaBinaryV3.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.sintela.core.SintelaProtobufV1",
        role: Role::RuledOut,
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.sintela.core.SintelaProtobufV1.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.sr4731.core.SR4731V200",
        role: Role::RuledOut,
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.sr4731.core.SR4731V200.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.tdms.core.TDMSFormatterV4713",
        role: Role::RuledOut,
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.tdms.core.TDMSFormatterV4713.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.terra15.core.Terra15FormatterV4",
        role: Role::Detect(Detector::Terra15),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.terra15.core.Terra15FormatterV4.get_version",
            ),
            Mirror::function("dascore.io.terra15.utils._get_terra15_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.terra15.core.Terra15FormatterV5",
        role: Role::Detect(Detector::Terra15),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.terra15.core.Terra15FormatterV4.get_version",
            ),
            Mirror::function("dascore.io.terra15.utils._get_terra15_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.terra15.core.Terra15FormatterV6",
        role: Role::Detect(Detector::Terra15),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.terra15.core.Terra15FormatterV4.get_version",
            ),
            Mirror::function("dascore.io.terra15.utils._get_terra15_version_str"),
        ],
    },
    Builtin {
        class: "dascore.io.uptech.core.UptechH5V1",
        role: Role::Detect(Detector::Uptech),
        mirrors: &[
            Mirror::attr(
                "get_version",
                "dascore.io.uptech.core.UptechH5V1.get_version",
            ),
            Mirror::function("dascore.io.uptech.utils._is_uptech"),
        ],
    },
    Builtin {
        class: "dascore.io.wav.core.WavIO",
        role: Role::RuledOut,
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.core.FiberIO.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.witsml.core.WITSMLV1400",
        role: Role::RuledOut,
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.witsml.core.WITSMLV1411.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.witsml.core.WITSMLV1411",
        role: Role::RuledOut,
        mirrors: &[Mirror::attr(
            "get_version",
            "dascore.io.witsml.core.WITSMLV1411.get_version",
        )],
    },
    Builtin {
        class: "dascore.io.xdas.core.XdasV1",
        role: Role::Detect(Detector::Xdas),
        mirrors: &[
            Mirror::attr("get_version", "dascore.io.xdas.core.XdasV1.get_version"),
            Mirror::function("dascore.io.xdas.utils.is_xdas_file"),
        ],
    },
];
pub const HASHES: &[(&str, &str)] = &[
    (
        "dascore.io.ai4eps.core.AI4EPSV1.get_version",
        "6a2f4ab402ad2904711f69deca8d987e",
    ),
    (
        "dascore.io.ai4eps.utils._is_ai4eps",
        "c32b336b101d19ddd582957a90b431b0",
    ),
    (
        "dascore.io.ap_sensing.core.APSensingV10.get_version",
        "d63a2707b24b719f256a14aa24ee4060",
    ),
    (
        "dascore.io.ap_sensing.utils._get_version_string",
        "8140062cd24802770a7e963b0aa59178",
    ),
    (
        "dascore.io.arrow.core.ArrowV1.get_version",
        "3c1f62eade39c65753b948806ff60e20",
    ),
    (
        "dascore.io.asdf.core.ASDFV1.get_version",
        "92ff5b44cb4e8540df995bb7ad7aecfc",
    ),
    (
        "dascore.io.asdf.utils.get_asdf_version",
        "02e68d5865e906fc681d76cf07898a93",
    ),
    (
        "dascore.io.core.FiberIO._prepare_array_reader",
        "7a0fd565b0f428b528bb9a2a6d79e162",
    ),
    (
        "dascore.io.core.FiberIO._prepare_read",
        "5b918e78c569367a81a65082814e8a01",
    ),
    (
        "dascore.io.core.FiberIO.get_format",
        "64d2b2e1dd80e0e2825977897fe54117",
    ),
    (
        "dascore.io.core.FiberIO.get_version",
        "50de90536024a9ef4803274ccd95a6a1",
    ),
    (
        "dascore.io.core.FiberIO.read",
        "eae384919c9cbdee2d05ca0f94ecef47",
    ),
    (
        "dascore.io.core.FiberIO.scan",
        "f174fccd522ded32a4f31a49da306063",
    ),
    (
        "dascore.io.core.H5ArrayMixin._dataset_meta",
        "2bc60ddb8b26cfa373a9447980305689",
    ),
    (
        "dascore.io.core.H5ArrayMixin.read_array",
        "91e2323fe27de05a29ce43a7cc1c1d81",
    ),
    (
        "dascore.io.core._dataset_source",
        "6749c77178cbd52ca90b0a8fc2a7c847",
    ),
    (
        "dascore.io.dasdae.core.DASDAEV1._prepare_array_reader",
        "143def9e53410549e1c3d9a62e2fb261",
    ),
    (
        "dascore.io.dasdae.core.DASDAEV1._prepare_read",
        "a2075439c614f5c0f1f1b79829ef6570",
    ),
    (
        "dascore.io.dasdae.core.DASDAEV1.get_metadata",
        "c5de77fbd1fa060365ecc3c593ba1682",
    ),
    (
        "dascore.io.dasdae.core.DASDAEV1.get_version",
        "1fd2d51de8c42aebe5ecdb4abc41fa6b",
    ),
    (
        "dascore.io.dasdae.core.DASDAEV1.read_array",
        "5527f1d5ab8dae74d3c3aedd632ce82d",
    ),
    (
        "dascore.io.dasdae.utils._get_contents_from_patch_groups_generic",
        "ceb0c55ecfd92d247d042aa5f8fbcfa2",
    ),
    (
        "dascore.io.dasdae.utils._get_coords",
        "4f414ee5698036989afbcdf9f2033951",
    ),
    (
        "dascore.io.dasdae.utils._get_dims",
        "b23bf3110d69e20f5b835ae69ebfe13e",
    ),
    (
        "dascore.io.dasdae.utils._get_metadata_from_group",
        "aa13325588a3966ee4e74a258d21db4c",
    ),
    (
        "dascore.io.dasdae.utils._get_patch_group",
        "2bd68c991f4d697819d124020da2d656",
    ),
    (
        "dascore.io.dasdae.utils._is_legacy_file",
        "054ba997b7f6e44b4807adc71c8d9bd1",
    ),
    (
        "dascore.io.dasdae.utils._is_legacy_group",
        "10c94739daa7494917b0a369a04effa6",
    ),
    (
        "dascore.io.dasdae.utils._node_step",
        "15ece9354cd1a9ce46c6b549498fcfbd",
    ),
    (
        "dascore.io.dasdae.utils._read_array",
        "27fc91c70638a7a3fda0ceb55e1098d8",
    ),
    (
        "dascore.io.dasdae.utils._read_array_sample",
        "64a5ced9e3524c8cb52e3f496e5e01da",
    ),
    (
        "dascore.io.dasdae.utils._read_coord",
        "53d1a948bdb2497dcf940b617ee0dbfd",
    ),
    (
        "dascore.io.dasdae.utils._read_stored_coord",
        "8fef05da97eeac21c7d114a9488a01c5",
    ),
    (
        "dascore.io.dasdae.utils.read_grid_fields",
        "174ec19e1d8a63d5c7cc1f7f1fad7a17",
    ),
    (
        "dascore.io.dashdf5.core.DASHDF5.get_version",
        "990bb37b545d78b392fae327427c4d82",
    ),
    (
        "dascore.io.dashdf5.utils._get_cf_version_str",
        "9431a2d3f144459ea284dd307a644f97",
    ),
    (
        "dascore.io.dasvader.core.DASVaderV1.get_version",
        "08a53bedf6638c08f58c67e2977dcda5",
    ),
    (
        "dascore.io.dasvader.utils._get_reference_names",
        "8803d1e67095cfc3c1517fc6f9fb341d",
    ),
    (
        "dascore.io.dasvader.utils._is_dasvader_jld2",
        "792b0ac222d3cd18dbf5428bea6ac233",
    ),
    (
        "dascore.io.febus.a1utils._flatten_febus_info",
        "57d6d65f301cee2dcafde27f8818cda6",
    ),
    (
        "dascore.io.febus.a1utils._get_block_time",
        "9a9c3922bb531993ab4d61dbb6ac1d37",
    ),
    (
        "dascore.io.febus.a1utils._get_distance_coord",
        "521ed9b43cad28a0ec2104426a20e8f3",
    ),
    (
        "dascore.io.febus.a1utils._get_febus_attrs",
        "5e818391a0e26e38ef169ae4c5a93dbb",
    ),
    (
        "dascore.io.febus.a1utils._get_febus_coord_manager",
        "2c6284f2bc2ef67705d4f4b5fd436046",
    ),
    (
        "dascore.io.febus.a1utils._get_febus_version_str",
        "563c21d34ff0a2c6c2ca1409cd4ebd37",
    ),
    (
        "dascore.io.febus.a1utils._get_source_patch_key",
        "76a9a0d8a07c2215df3300eb7b807bba",
    ),
    (
        "dascore.io.febus.a1utils._get_time_coord",
        "3af5af198dd100146b895426113a650c",
    ),
    (
        "dascore.io.febus.a1utils._get_zone_time",
        "a9381c5baeb2f6361df362d787d24f35",
    ),
    (
        "dascore.io.febus.a1utils._read_febus_array",
        "7d6e2f79b7dd7ccc877cb0f7e69276a5",
    ),
    (
        "dascore.io.febus.a1utils._step_from_ms",
        "7bafee886059c8fd5ed60ba9ed374adc",
    ),
    (
        "dascore.io.febus.a1utils._yield_attrs_coords",
        "a7dec12179d852b51670f3370e8ee79f",
    ),
    (
        "dascore.io.febus.core.Febus2.get_metadata",
        "745d7b99c0631ad8cf11d859c52483e2",
    ),
    (
        "dascore.io.febus.core.Febus2.get_version",
        "4e391cdce0771eb0ccfe5b0684e86e0c",
    ),
    (
        "dascore.io.febus.core.Febus2.read_array",
        "54c2aeaa51c091d4d486e4f7cf03a849",
    ),
    (
        "dascore.io.febus.core.FebusBSLH5V1.get_metadata",
        "b4da20cdc3bab212a6b2aeb518229ae8",
    ),
    (
        "dascore.io.febus.core.FebusBSLH5V1.get_version",
        "a311653a35ee85bd486ca3040e6834fe",
    ),
    (
        "dascore.io.febus.core.FebusBSLH5V1.read_array",
        "50771aa4598e5ab87c40c18811087330",
    ),
    (
        "dascore.io.febus.core.FebusG1CSV1.get_version",
        "a1c7b7e594c0cc66fb0020318f32000a",
    ),
    (
        "dascore.io.febus.core.FebusMTXH5V1.get_metadata",
        "57b29c8da820dd9b62a4a84d98a57e7b",
    ),
    (
        "dascore.io.febus.core.FebusMTXH5V1.get_version",
        "3b570740b3c70e9121f6b21a8b2c124a",
    ),
    (
        "dascore.io.febus.core.FebusMTXH5V1.read_array",
        "af47a388022ec5a90bf59fc0fb82b3fc",
    ),
    (
        "dascore.io.febus.core.FebusT1V1.get_metadata",
        "876572ba489ea087f95b7e57f8991969",
    ),
    (
        "dascore.io.febus.core.FebusT1V1.get_version",
        "4a281be514a142db777affaa42a38dee",
    ),
    (
        "dascore.io.febus.core.FebusT1V1.read_array",
        "c3282376392d0db75953af69a68ecb35",
    ),
    (
        "dascore.io.febus.g1utils._bsl_version",
        "dbc4d7ec588a1459bbb2726af650fe90",
    ),
    (
        "dascore.io.febus.g1utils._get_bsl_attrs",
        "c3aab523c8c27b34614e488c4689ad9e",
    ),
    (
        "dascore.io.febus.g1utils._get_bsl_coords",
        "ecc3a6f10fa3c1a6bf033c3236600201",
    ),
    (
        "dascore.io.febus.g1utils._get_g1_h5_base_coords",
        "367dd8be3b57d38a54b33ead89577f99",
    ),
    (
        "dascore.io.febus.g1utils._get_g1_h5_mapped_attrs",
        "1ff96dcf2f6bc26d0fe57d1e2324d4be",
    ),
    (
        "dascore.io.febus.g1utils._get_g1_h5_version",
        "e2ee022e90623711fa9fc92ccf5c50fe",
    ),
    (
        "dascore.io.febus.g1utils._get_mtx_attrs",
        "c4bfdf9f3861ec409f270f3f2793af41",
    ),
    (
        "dascore.io.febus.g1utils._get_mtx_coords",
        "debcffe627164e85cc2ad52f6882deae",
    ),
    (
        "dascore.io.febus.g1utils._get_mtx_frequency",
        "f208abe238208428e1e6a3c555ab983c",
    ),
    (
        "dascore.io.febus.g1utils._mtx_version",
        "e5ae2023ebc188fbf7dced31a105c326",
    ),
    (
        "dascore.io.febus.t1utils._get_coords",
        "222533f855851779dd6e3c6838dcfa52",
    ),
    (
        "dascore.io.febus.t1utils._get_distance_coord",
        "98fc71bdf68badb3190d588a130b0076",
    ),
    (
        "dascore.io.febus.t1utils._get_t1_attrs",
        "79e6df9a1c7c08f0ee02a7ce93fa8dc6",
    ),
    (
        "dascore.io.febus.t1utils._get_time_coord",
        "dc6fa9ebca2991e92f4d44bfdc263ded",
    ),
    (
        "dascore.io.febus.t1utils._is_t1_file",
        "cba4ccca59ffbe662660f7d635ca45f7",
    ),
    (
        "dascore.io.febus.t1utils._scan_t1",
        "b069ae34047393909c162807b483d8a0",
    ),
    (
        "dascore.io.febus.t1utils._seconds",
        "da16df46982670bd33e511c5020c28d0",
    ),
    (
        "dascore.io.gdr.core.GDR_V1.get_version",
        "1ade150aae35d769312e59a5119665ca",
    ),
    (
        "dascore.io.gdr.utils_das._get_version",
        "62dae9149e3e513879cf031940997383",
    ),
    (
        "dascore.io.h5simple.core.H5Simple.get_version",
        "d82ac92335e93f5c9eb5d2f5ea494ca4",
    ),
    (
        "dascore.io.h5simple.utils._has_required_arrays",
        "89408c12f9f101c06c5d36fd68ddd17b",
    ),
    (
        "dascore.io.h5simple.utils._is_h5simple",
        "47e4b1ba44a8fe7d33e81a5d74b2f24c",
    ),
    (
        "dascore.io.h5simple.utils._no_format_or_simple_specified",
        "011a8f0f88b0911d1d5d74314807cdfa",
    ),
    (
        "dascore.io.mseed.core.MSeedV2.get_version",
        "225a0e40034f61ac92a82fcfa6ff1450",
    ),
    (
        "dascore.io.netcdf.core.NetCDF3V1.get_version",
        "79fdd7a2fc8d9f984b25e705e9db2ec9",
    ),
    (
        "dascore.io.netcdf.core.NetCDFCFV18.get_version",
        "2eb9f1e3c18738d810a1275bcb1a671b",
    ),
    (
        "dascore.io.netcdf.core.NetCDFNoCF.get_version",
        "f498b6f030483831c6bd2fc3358b40f8",
    ),
    (
        "dascore.io.netcdf.core._takes_cf",
        "d234fb1590a654b2ca62cd8662c329c1",
    ),
    (
        "dascore.io.netcdf.utils.is_netcdf4_file",
        "469dea136fe2cddf1bdcc6740307ad19",
    ),
    (
        "dascore.io.neubrex.core.NeubrexDASV1.get_version",
        "0dbf4a9e531ac880ca776dbb4a96fb4d",
    ),
    (
        "dascore.io.neubrex.core.NeubrexRFSV1.get_version",
        "730fcc41f1ea5366f742c8868bc20e80",
    ),
    (
        "dascore.io.neubrex.utils_das._is_neubrex",
        "b34ce3e7f13fe0694609658753cad591",
    ),
    (
        "dascore.io.neubrex.utils_rfs._is_neubrex",
        "5e2b49494fbf74b8ba6c403733939388",
    ),
    (
        "dascore.io.nokia.core.NokiaOFDRH5V1.get_version",
        "a84bc6b302d55194340f8864f50be8ff",
    ),
    (
        "dascore.io.nokia.core.NokiaOFDRV1.get_version",
        "0eb3ad58b4c826990baec2ce15e768f5",
    ),
    (
        "dascore.io.odh4.core.ODH4V1.get_version",
        "06eccb40b3c417b06af1eddb13e5ee8c",
    ),
    (
        "dascore.io.odh4.utils._is_odh4",
        "4e188e83db095f740a68df254ed3b2cd",
    ),
    (
        "dascore.io.optodas.core.OptoDASV8.get_metadata",
        "a241995ff5be17683f545caf8820f1b8",
    ),
    (
        "dascore.io.optodas.core.OptoDASV8.get_version",
        "807a43a0598b8e9f0dc59b5c035dd20d",
    ),
    (
        "dascore.io.optodas.core.OptoDASV8.read_array",
        "d91c0f38a2aaa68f58772e93f5ec6fbf",
    ),
    (
        "dascore.io.optodas.utils._apply_data_scale",
        "d0400918c468be7606adb71c011de9ec",
    ),
    (
        "dascore.io.optodas.utils._get_attr_dict",
        "f9206f971ddd86d148dba98923102ab6",
    ),
    (
        "dascore.io.optodas.utils._get_coord_manager",
        "3d77b5571343d45437274b90632aa037",
    ),
    (
        "dascore.io.optodas.utils._get_data_dtype",
        "40457b455c1f242d1dcacf4c27e98def",
    ),
    (
        "dascore.io.optodas.utils._get_data_scale",
        "b8bbff01ad663b601b6ea9065c14dba7",
    ),
    (
        "dascore.io.optodas.utils._get_dimensions",
        "dcd1708c5e1a4ecf8e5221d1a0bebf01",
    ),
    (
        "dascore.io.optodas.utils._get_opto_das_attrs",
        "52d42f6a4b52b358f69ff8ba90b3df8f",
    ),
    (
        "dascore.io.optodas.utils._get_opto_das_version_str",
        "81c3ff26fa58420aba701e57c8ebe111",
    ),
    (
        "dascore.io.optodas.utils._scalar",
        "8483a5dbbbfd26c6f57592bcba2fb0dd",
    ),
    (
        "dascore.io.optodas.utils._time_offset",
        "97f87153d7ae38da2da90a6498a25402",
    ),
    (
        "dascore.io.pickle.core.PickleIO.get_version",
        "98ab0c02b4b985a95e40bfaa3f97f831",
    ),
    (
        "dascore.io.prodml.core.ProdMLFlatV1.get_metadata",
        "a8cb9c7675046c87dec3c0bfa9f8253e",
    ),
    (
        "dascore.io.prodml.core.ProdMLFlatV1.get_version",
        "56e9cd8581b7853c9eee3fb7d655918f",
    ),
    (
        "dascore.io.prodml.core.ProdMLV2_0.get_metadata",
        "f06bd4eadf33190a32dedd73e08af495",
    ),
    (
        "dascore.io.prodml.core.ProdMLV2_0.get_version",
        "b3b979a8b27afdb8699a814208b9e2fe",
    ),
    (
        "dascore.io.prodml.core.ProdMLV2_0.read_array",
        "f76d55d9ba255f95dc4f812dc9e1bcb8",
    ),
    (
        "dascore.io.prodml.utils._get_custom_attrs",
        "61fbcf18deb2d8fd2390bf3452796789",
    ),
    (
        "dascore.io.prodml.utils._get_data_node",
        "14364bf02665c34e484a06a3fe7991fc",
    ),
    (
        "dascore.io.prodml.utils._get_data_unit_and_type",
        "9c280b83c76ecf9f2f0d6c57fcb99a76",
    ),
    (
        "dascore.io.prodml.utils._get_dims_from_attrs",
        "510fe704dd8aaf3acbf46c64ef5c8437",
    ),
    (
        "dascore.io.prodml.utils._get_distance_coord",
        "0beb000e6966c7240f6a0029e51e8f42",
    ),
    (
        "dascore.io.prodml.utils._get_fbe_data",
        "621176f080ff8aafda0706095cfb82b7",
    ),
    (
        "dascore.io.prodml.utils._get_flat_metadata",
        "bc4e64b15abc6a8255a82dd58cde7c5a",
    ),
    (
        "dascore.io.prodml.utils._get_node_dims",
        "58ae1ff5d1c1371692cc03ee3a8c018a",
    ),
    (
        "dascore.io.prodml.utils._get_processed_node_attr_coords",
        "dabd0289423c9ebb91ac0cac47a8fd39",
    ),
    (
        "dascore.io.prodml.utils._get_prodml_version_str",
        "0da18726d88cd73f86e353b6ea91f394",
    ),
    (
        "dascore.io.prodml.utils._get_raw_data",
        "0185a005ecd129a228434f1420df891b",
    ),
    (
        "dascore.io.prodml.utils._get_raw_node_attr_coords",
        "38a2a60536d73533fc2631fa28058087",
    ),
    (
        "dascore.io.prodml.utils._get_root_attrs",
        "a1f2348614105b6ccc5ab75ca03e846a",
    ),
    (
        "dascore.io.prodml.utils._get_time_coord",
        "ebd00f40dde1770bb3fdecc91606cd9a",
    ),
    (
        "dascore.io.prodml.utils._is_flat_prodml",
        "84e8ee7b3a2c35548fe680585404aae3",
    ),
    (
        "dascore.io.prodml.utils._node_dataset",
        "922a616930e7ee0aa71018026ada7523",
    ),
    (
        "dascore.io.prodml.utils._part_time",
        "31a7d0f747ed324506286f8072f98a7d",
    ),
    (
        "dascore.io.prodml.utils._time_unit",
        "7a7c07a3f69ce7f370a7659939fe2df5",
    ),
    (
        "dascore.io.prodml.utils._yield_data_nodes",
        "55776d1e74cb96f56ac71531bd4c3ec2",
    ),
    (
        "dascore.io.prodml.utils._yield_prodml_attrs_coords",
        "fa6b44e939751262a7df986063ab78c8",
    ),
    (
        "dascore.io.puniu.core.PuniuV1.get_version",
        "c038d87a4c9a9964ea9f13538a01f553",
    ),
    (
        "dascore.io.puniu.utils._is_puniu",
        "05f72f308e67c2eceb1fcda4fcec50f3",
    ),
    (
        "dascore.io.puniu.utils._scalar",
        "14c00a8cfab52c9fd2d9955662ae7440",
    ),
    (
        "dascore.io.puniu.utils._text",
        "1624ceaf18575cf9273aa72e018c0cf4",
    ),
    (
        "dascore.io.puniu.utils._version",
        "ea3f22e2acaec3ed6493eb4344887517",
    ),
    (
        "dascore.io.rsf.core.RSFV1.get_version",
        "83ceba42250768a22c9c1168f79832e5",
    ),
    (
        "dascore.io.segy.core.SegyV1_0.get_version",
        "fb87d1ae3fe5d1ca2412b6f96be01720",
    ),
    (
        "dascore.io.sentek.core.SentekV5.get_version",
        "b6e4cc07e54fb5092f59376dcf2a50e4",
    ),
    (
        "dascore.io.silixah5.core.SilixaH5V1.get_metadata",
        "481986732f22d78edec03a8b82e457c3",
    ),
    (
        "dascore.io.silixah5.core.SilixaH5V1.get_version",
        "fa9395c5f03e6afdfbd4bed47cad9df2",
    ),
    (
        "dascore.io.silixah5.utils._get_attr",
        "05add181428d3be007f2500000f04ebd",
    ),
    (
        "dascore.io.silixah5.utils._get_attr_dict",
        "38ba106d5c03cc79718373102f36a522",
    ),
    (
        "dascore.io.silixah5.utils._get_carina_attr",
        "c96d770ac2b6375b3aee40b6bf4fd9f3",
    ),
    (
        "dascore.io.silixah5.utils._get_carina_attrs_and_coords",
        "887455786ba46b6289c5163360ca2b0b",
    ),
    (
        "dascore.io.silixah5.utils._get_carina_distance_coord",
        "dd1f4a47c3203fd1b17defd2443ab54c",
    ),
    (
        "dascore.io.silixah5.utils._get_carina_time_coord",
        "5e0fb392f0b41fdff578a92cd6dff3f1",
    ),
    (
        "dascore.io.silixah5.utils._get_carina_version_string",
        "2809a0d446e038114b7279fb1a598cda",
    ),
    (
        "dascore.io.silixah5.utils._get_coords",
        "509f98ee89d90608cfed7795d9117014",
    ),
    (
        "dascore.io.silixah5.utils._get_distance_coord",
        "ec78c8a204e3b3f5d2f6fbb8f0d96628",
    ),
    (
        "dascore.io.silixah5.utils._get_idas2_attr",
        "a228401d0ae867e4b7e147ea449e0dd2",
    ),
    (
        "dascore.io.silixah5.utils._get_idas2_version_string",
        "a1f03d7403a7090f68f10c98f2f3f09e",
    ),
    (
        "dascore.io.silixah5.utils._get_time_coord",
        "a19ff72726e3efc48329e507233ae260",
    ),
    (
        "dascore.io.silixah5.utils._get_version_string",
        "0998bb714eab699bf58e770d457e18aa",
    ),
    (
        "dascore.io.silixah5.utils._read_time_string",
        "50dc000c17473aff24cd3326914f4b2a",
    ),
    (
        "dascore.io.silixah5.utils._validate_attrs",
        "086119185002e31b829ef9abd5beaf33",
    ),
    (
        "dascore.io.sintela.core.SintelaBinaryV3.get_version",
        "90dc6153b5fba2a72826c6c7d8de052d",
    ),
    (
        "dascore.io.sintela.core.SintelaProtobufV1.get_version",
        "798123244e2f64a87224c351f629be60",
    ),
    (
        "dascore.io.sr4731.core.SR4731V200.get_version",
        "0f88503aac9dc9616e6092f9917c0145",
    ),
    (
        "dascore.io.tdms.core.TDMSFormatterV4713.get_version",
        "e1c32770ea4e41a2d17eb24306d6e3bd",
    ),
    (
        "dascore.io.terra15.core.Terra15FormatterV4.get_metadata",
        "12e5b1ea5bfb116b01457b7f53c4bb6d",
    ),
    (
        "dascore.io.terra15.core.Terra15FormatterV4.get_version",
        "1f2ef6dd37f5d02780e522daf8fee0f7",
    ),
    (
        "dascore.io.terra15.core.Terra15FormatterV4.read_array",
        "0a9a7f3620de3feaee64c2f5c7cb0f23",
    ),
    (
        "dascore.io.terra15.utils._get_default_attrs",
        "bd4a05812e94d037152f2a6151ee19b1",
    ),
    (
        "dascore.io.terra15.utils._get_distance_coord",
        "30199cf67a8156f00ec3e354a644e74f",
    ),
    (
        "dascore.io.terra15.utils._get_terra15_version_str",
        "9122e8e5d6ba77f026aaad91afdb017c",
    ),
    (
        "dascore.io.terra15.utils._get_time_coord",
        "30016c2131d9280ca82ac720ac6cfd6a",
    ),
    (
        "dascore.io.terra15.utils._get_time_node",
        "e9843e6455591c2df09f75fb7c5c9416",
    ),
    (
        "dascore.io.terra15.utils._get_version_data_node",
        "d4927ad495163e09674c20d8a3fc317b",
    ),
    (
        "dascore.io.terra15.utils._get_written_count",
        "94bc127889690d32c7df7fa35718124c",
    ),
    (
        "dascore.io.terra15.utils._scan_terra15",
        "d884ef26ebbeaf6d456e9ec517ef05e4",
    ),
    (
        "dascore.io.uptech.core.UptechH5V1.get_version",
        "cf5b6ebb906e2feb599d7bc55ff2261b",
    ),
    (
        "dascore.io.uptech.utils._is_uptech",
        "646fee5d4d5f328d2a41a3b8db2f58bf",
    ),
    (
        "dascore.io.utils.drop_blank_attrs",
        "2c548cb06e76e18934e25df0280899e6",
    ),
    (
        "dascore.io.utils.resolve_keyed_source",
        "da9d3c42d003950117a774399e1fb1f9",
    ),
    (
        "dascore.io.utils.should_snap",
        "8e3fa0897f4ad50c4974d32145c345d3",
    ),
    (
        "dascore.io.utils.slice_dataset",
        "481887eb15000a1908b4986e89f2e250",
    ),
    (
        "dascore.io.utils.step_from_interval",
        "d3b61910f754ea6a97d76b970d45cba0",
    ),
    (
        "dascore.io.utils.step_from_rate",
        "4a8039274d5a8ec145b257a926d7c7c6",
    ),
    (
        "dascore.io.utils.stored_coord",
        "2e625555358a88cf9f3f14d12efd341d",
    ),
    (
        "dascore.io.utils.windows_to_slices",
        "081250e32cacab6da7864530e6daf0a1",
    ),
    (
        "dascore.io.witsml.core.WITSMLV1411.get_version",
        "69e0d0ed872c44714e710ee948d79cc2",
    ),
    (
        "dascore.io.xdas.core.XdasV1.get_version",
        "2ae8af2e0a3976f83e8ca2dabbd7993f",
    ),
    (
        "dascore.io.xdas.utils.is_xdas_file",
        "b8be1f66ca1217a21997b093c30d8b9e",
    ),
    (
        "dascore.utils.array.convert_bytes_to_strings",
        "724ba20374bd7168510fdd16657da2e0",
    ),
    (
        "dascore.utils.hdf5.h5_matches_structure",
        "c16d3375ae69d4d52084d492b6799b75",
    ),
    (
        "dascore.utils.misc._maybe_unpack",
        "ad3e573599e7c1a0f526808b6bfe99ad",
    ),
    (
        "dascore.utils.misc.maybe_get_items",
        "d69c2465280474ccad73a445df6de236",
    ),
    (
        "dascore.utils.misc.tukey_fence",
        "6b713a1e89f8c914741ddb769a9b06c6",
    ),
    (
        "dascore.utils.time._array_to_datetime64",
        "0fbca30b3153491e113a1336385f2084",
    ),
    (
        "dascore.utils.time._array_to_timedelta64",
        "54272424e87ac17d0744fa4c59b34b39",
    ),
    (
        "dascore.utils.time._float_array_to_ns",
        "e12b9d531d6d077605838724532a1b26",
    ),
    (
        "dascore.utils.time._float_to_timedelta64",
        "7d3869ef8e8363131d2288df40906b93",
    ),
    (
        "dascore.utils.time._pandas_timestamp",
        "acfb773362259213391ab1ec327e468d",
    ),
    (
        "dascore.utils.time._seconds_to_ns",
        "f55abb5135fd3aea02e85750e14780f0",
    ),
    (
        "dascore.utils.time.to_exact_fraction",
        "94a24be5b5797887239cd57d1aa12ac6",
    ),
];
