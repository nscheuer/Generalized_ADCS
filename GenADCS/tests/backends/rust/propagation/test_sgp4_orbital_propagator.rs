//! Native tests of the Rust SGP4/SDP4 kernel, TLE I/O and TLE fit.
//!
//! Reference numbers (independent of GenADCS): TEME rows are sgp4 2.27
//! `Satrec` (the Vallado et al. 2006 C++ code, WGS-72, opsmode 'i') on cases
//! of the SGP4-VER.TLE verification set, checked against the published
//! tcppver.out; GCRF rows are Skyfield 1.55 `EarthSatellite.at` GCRS vectors.
//! Generator: GenADCS/tests/conformance/propagation/generate_sgp4_reference.py.
use std::f64::consts::PI;

use crate::orbital_propagators::sgp4_orbital_propagator::{
    integrate_sgp4_from_epoch, integrate_sgp4_native, sgp4_gcrf, sgp4_gcrf_tsince,
    sgp4_init, sgp4_teme,
};
use crate::orbital_propagators::tle::{
    average_bstar, fit_tle, format_tle, parse_tle, tle_bstar_field, tle_checksum, tle_record,
    TLE_EARTH_MU,
};

struct TemeCase {
    line1: &'static str,
    line2: &'static str,
    tsince: f64,
    error: i32,
    r: [f64; 3],
    v: [f64; 3],
}

struct GcrfCase {
    line1: &'static str,
    line2: &'static str,
    jd: f64,
    r: [f64; 3],
    v: [f64; 3],
}

const TEME: &[TemeCase] = &[
    TemeCase {
        line1: "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753",
        line2: "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667",
        tsince: 0.0,
        error: 0,
        r: [7022.465292664, -1400.082967554, 0.039951554],
        v: [1.893841014513, 6.40589375921, 4.534807250355],
    },
    TemeCase {
        line1: "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753",
        line2: "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667",
        tsince: 2160.0,
        error: 0,
        r: [190.197969879, 7746.966536135, 5110.006754119],
        v: [-6.112325142014, 1.52700818352, -0.139152357883],
    },
    TemeCase {
        line1: "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753",
        line2: "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667",
        tsince: 4320.0,
        error: 0,
        r: [-9060.473735694, 4658.709525023, 813.686731534],
        v: [-2.232832782743, -4.110453489937, -3.157345433457],
    },
    TemeCase {
        line1: "1 04632U 70093B   04031.91070959 -.00000084  00000-0  10000-3 0  9955",
        line2: "2 04632  11.4628 273.1101 1450506 207.6000 143.9350  1.20231981 44145",
        tsince: -5064.0,
        error: 0,
        r: [-32982.568701013, -11125.549966088, -6803.284727715],
        v: [0.617446995613, -3.379240040601, 0.085954706659],
    },
    TemeCase {
        line1: "1 04632U 70093B   04031.91070959 -.00000084  00000-0  10000-3 0  9955",
        line2: "2 04632  11.4628 273.1101 1450506 207.6000 143.9350  1.20231981 44145",
        tsince: -4896.0,
        error: 0,
        r: [-15129.946945449, -36907.745262214, -3487.562567009],
        v: [2.581167186918, -1.524204736894, 0.504805762626],
    },
    TemeCase {
        line1: "1 04632U 70093B   04031.91070959 -.00000084  00000-0  10000-3 0  9955",
        line2: "2 04632  11.4628 273.1101 1450506 207.6000 143.9350  1.20231981 44145",
        tsince: 0.0,
        error: 0,
        r: [2334.114500848, -41920.44035349, -0.038674374],
        v: [2.82632103201, -0.065091663997, 0.570936053055],
    },
    TemeCase {
        line1: "1 06251U 62025E   06176.82412014  .00008885  00000-0  12808-3 0  3985",
        line2: "2 06251  58.0579  54.0425 0030035 139.1568 221.1854 15.56387291  6774",
        tsince: 0.0,
        error: 0,
        r: [3988.310226994, 5498.966572352, 0.900558787],
        v: [-3.290032737939, 2.357652819635, 6.496623474957],
    },
    TemeCase {
        line1: "1 06251U 62025E   06176.82412014  .00008885  00000-0  12808-3 0  3985",
        line2: "2 06251  58.0579  54.0425 0030035 139.1568 221.1854 15.56387291  6774",
        tsince: 1440.0,
        error: 0,
        r: [-2777.146823355, -5663.160317077, -2462.548891232],
        v: [4.915493146039, 0.123328992091, -5.896495090702],
    },
    TemeCase {
        line1: "1 06251U 62025E   06176.82412014  .00008885  00000-0  12808-3 0  3985",
        line2: "2 06251  58.0579  54.0425 0030035 139.1568 221.1854 15.56387291  6774",
        tsince: 2880.0,
        error: 0,
        r: [1159.278028972, 5056.601754954, 4353.494185789],
        v: [-5.968060340911, -2.314790405868, 4.23072266909],
    },
    TemeCase {
        line1: "1 11801U          80230.29629788  .01431103  00000-0  14311-1      13",
        line2: "2 11801  46.7916 230.4354 7318036  47.4722  10.4117  2.28537848    13",
        tsince: 0.0,
        error: 0,
        r: [7473.371024914, 428.947483124, 5828.748467827],
        v: [5.107155390863, 6.444680304626, -0.186133297342],
    },
    TemeCase {
        line1: "1 11801U          80230.29629788  .01431103  00000-0  14311-1      13",
        line2: "2 11801  46.7916 230.4354 7318036  47.4722  10.4117  2.28537848    13",
        tsince: 720.0,
        error: 0,
        r: [14271.290838582, 24110.443090094, -4725.763201432],
        v: [-0.320504528102, 2.679841539187, -2.084054354533],
    },
    TemeCase {
        line1: "1 11801U          80230.29629788  .01431103  00000-0  14311-1      13",
        line2: "2 11801  46.7916 230.4354 7318036  47.4722  10.4117  2.28537848    13",
        tsince: 1440.0,
        error: 0,
        r: [9787.878362555, 33753.322496668, -15030.798746254],
        v: [-1.094251552849, 0.923589905617, -1.522311007671],
    },
    TemeCase {
        line1: "1 14128U 83058A   06176.02844893 -.00000158  00000-0  10000-3 0  9627",
        line2: "2 14128  11.4384  35.2134 0011562  26.4582 333.5652  0.98870114 46093",
        tsince: 0.0,
        error: 0,
        r: [34747.579326962, 24502.371140789, -1.328329858],
        v: [-1.731642661907, 2.452772615436, 0.608510080692],
    },
    TemeCase {
        line1: "1 14128U 83058A   06176.02844893 -.00000158  00000-0  10000-3 0  9627",
        line2: "2 14128  11.4384  35.2134 0011562  26.4582 333.5652  0.98870114 46093",
        tsince: 1440.0,
        error: 0,
        r: [36366.591473955, 22023.542457205, -601.471218211],
        v: [-1.549681545806, 2.571788981157, 0.607057417735],
    },
    TemeCase {
        line1: "1 14128U 83058A   06176.02844893 -.00000158  00000-0  10000-3 0  9627",
        line2: "2 14128  11.4384  35.2134 0011562  26.4582 333.5652  0.98870114 46093",
        tsince: 2880.0,
        error: 0,
        r: [37802.253930452, 19433.573300194, -1198.666342264],
        v: [-1.359930579954, 2.677830902827, 0.60250746614],
    },
    TemeCase {
        line1: "1 20413U 83020D   05363.79166667  .00000000  00000-0  00000+0 0  7041",
        line2: "2 20413  12.3514 187.4253 7864447 196.3027 356.5478  0.24690082  7978",
        tsince: 0.0,
        error: 0,
        r: [25123.292907415, -13225.499662865, 3249.403518694],
        v: [0.488683419061, 4.79789759346, -0.961119692763],
    },
    TemeCase {
        line1: "1 20413U 83020D   05363.79166667  .00000000  00000-0  00000+0 0  7041",
        line2: "2 20413  12.3514 187.4253 7864447 196.3027 356.5478  0.24690082  7978",
        tsince: 2880.0,
        error: 0,
        r: [-175268.652990729, -74319.776254627, 11246.141771595],
        v: [0.217631369875, -0.633731090595, 0.132212490876],
    },
    TemeCase {
        line1: "1 20413U 83020D   05363.79166667  .00000000  00000-0  00000+0 0  7041",
        line2: "2 20413  12.3514 187.4253 7864447 196.3027 356.5478  0.24690082  7978",
        tsince: 4320.0,
        error: 0,
        r: [-119384.693964541, -108254.711153716, 19306.395818916],
        v: [1.091093313277, -0.076447478538, 0.038319281603],
    },
    TemeCase {
        line1: "1 23599U 95029B   06171.76535463  .00085586  12891-6  12956-2 0  2905",
        line2: "2 23599   6.9327   0.2849 5782022 274.4436  25.2425  4.47796565123555",
        tsince: 0.0,
        error: 0,
        r: [9892.637943407, 35.761449691, -1.082288376],
        v: [3.556643236715, 6.456009375102, 0.78361088985],
    },
    TemeCase {
        line1: "1 23599U 95029B   06171.76535463  .00085586  12891-6  12956-2 0  2905",
        line2: "2 23599   6.9327   0.2849 5782022 274.4436  25.2425  4.47796565123555",
        tsince: 360.0,
        error: 0,
        r: [11376.239416781, 12858.971213661, 1563.406601721],
        v: [-1.087665694862, 4.374693346994, 0.532207051063],
    },
    TemeCase {
        line1: "1 23599U 95029B   06171.76535463  .00085586  12891-6  12956-2 0  2905",
        line2: "2 23599   6.9327   0.2849 5782022 274.4436  25.2425  4.47796565123555",
        tsince: 720.0,
        error: 0,
        r: [7140.419458837, 20539.254853365, 2501.214693678],
        v: [-2.293173683869, 2.333507911861, 0.282716310797],
    },
    TemeCase {
        line1: "1 28057U 03049A   06177.78615833  .00000060  00000-0  35940-4 0  1836",
        line2: "2 28057  98.4283 247.6961 0000884  88.1964 271.9322 14.35478080140550",
        tsince: 0.0,
        error: 0,
        r: [-2715.282374856, -6619.264368891, -0.01341443],
        v: [-1.008587273275, 0.422782002783, 7.385272941602],
    },
    TemeCase {
        line1: "1 28057U 03049A   06177.78615833  .00000060  00000-0  35940-4 0  1836",
        line2: "2 28057  98.4283 247.6961 0000884  88.1964 271.9322 14.35478080140550",
        tsince: 1440.0,
        error: 0,
        r: [688.160565937, 4124.876189636, 5794.55994449],
        v: [2.810973664728, 5.479585562882, -4.224866315922],
    },
    TemeCase {
        line1: "1 28057U 03049A   06177.78615833  .00000060  00000-0  35940-4 0  1836",
        line2: "2 28057  98.4283 247.6961 0000884  88.1964 271.9322 14.35478080140550",
        tsince: 2880.0,
        error: 0,
        r: [1788.423345804, 1990.50530957, -6640.593377252],
        v: [-2.074169090639, -6.683381288034, -2.562777775602],
    },
    TemeCase {
        line1: "1 28350U 04020A   06167.21788666  .16154492  76267-5  18678-3 0  8894",
        line2: "2 28350  64.9977 345.6130 0024870 260.7578  99.9590 16.47856722116490",
        tsince: 0.0,
        error: 0,
        r: [6333.081231282, -1580.828523259, 90.693557204],
        v: [0.714634423442, 3.224246549563, 7.083128132289],
    },
    TemeCase {
        line1: "1 28350U 04020A   06167.21788666  .16154492  76267-5  18678-3 0  8894",
        line2: "2 28350  64.9977 345.6130 0024870 260.7578  99.9590 16.47856722116490",
        tsince: 840.0,
        error: 0,
        r: [-3713.795818306, -1382.661251301, -5122.451311359],
        v: [6.090931625542, -3.512629732827, -3.467571745776],
    },
    TemeCase {
        line1: "1 28350U 04020A   06167.21788666  .16154492  76267-5  18678-3 0  8894",
        line2: "2 28350  64.9977 345.6130 0024870 260.7578  99.9590 16.47856722116490",
        tsince: 1560.0,
        error: 1,
        r: [f64::NAN, f64::NAN, f64::NAN],
        v: [f64::NAN, f64::NAN, f64::NAN],
    },
    TemeCase {
        line1: "1 29141U 85108AA  06170.26783845  .99999999  00000-0  13519-0 0   718",
        line2: "2 29141  82.4288 273.4882 0015848 277.2124  83.9133 15.93343074  6828",
        tsince: 0.0,
        error: 0,
        r: [423.992955239, -6658.122561488, 136.130403564],
        v: [1.00637361288, 0.217309983262, 7.66258789224],
    },
    TemeCase {
        line1: "1 29141U 85108AA  06170.26783845  .99999999  00000-0  13519-0 0   718",
        line2: "2 29141  82.4288 273.4882 0015848 277.2124  83.9133 15.93343074  6828",
        tsince: 220.0,
        error: 0,
        r: [-104.0249097, 6304.318214051, 1960.087398815],
        v: [-1.108873823088, 2.259522809253, -7.351147709905],
    },
    TemeCase {
        line1: "1 29141U 85108AA  06170.26783845  .99999999  00000-0  13519-0 0   718",
        line2: "2 29141  82.4288 273.4882 0015848 277.2124  83.9133 15.93343074  6828",
        tsince: 440.0,
        error: 6,
        r: [244.634773977, -6304.05892752, -758.413743329],
        v: [1.086463031328, -0.900073376949, 7.797367365636],
    },
    TemeCase {
        line1: "1 33334U 78066F   06174.85818871  .00000620  00000-0  10000-3 0  6809",
        line2: "2 33334  68.4714 236.1303 5602877 123.7484 302.5767  0.00001000 67521",
        tsince: 0.0,
        error: 3,
        r: [f64::NAN, f64::NAN, f64::NAN],
        v: [f64::NAN, f64::NAN, f64::NAN],
    },
    TemeCase {
        line1: "1 20413U 83020D   05363.79166667  .00000000  00000-0  00000+0 0  7041",
        line2: "2 20413  12.3514 187.4253 7864447 196.3027 356.5478  0.24690082  7978",
        tsince: 0.0,
        error: 0,
        r: [25123.292907415, -13225.499662865, 3249.403518694],
        v: [0.488683419061, 4.79789759346, -0.961119692763],
    },
    TemeCase {
        line1: "1 20413U 83020D   05363.79166667  .00000000  00000-0  00000+0 0  7041",
        line2: "2 20413  12.3514 187.4253 7864447 196.3027 356.5478  0.24690082  7978",
        tsince: 1844170.0,
        error: 0,
        r: [-17163.940508328, -48981.47771614, 7620.370848805],
        v: [2.013607876513, 2.625684709679, -0.728516169181],
    },
    TemeCase {
        line1: "1 20413U 83020D   05363.79166667  .00000000  00000-0  00000+0 0  7041",
        line2: "2 20413  12.3514 187.4253 7864447 196.3027 356.5478  0.24690082  7978",
        tsince: 1844345.0,
        error: 6,
        r: [4839.047058098, -1699.509948832, -1325.237740224],
        v: [-2.31761417565, 11.889862728838, 0.044723196134],
    },
];

const GCRF: &[GcrfCase] = &[
    GcrfCase {
        line1: "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753",
        line2: "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667",
        jd: 2451723.28495062,
        r: [7022312.4694, -1400849.3105, -110.8066],
        v: [1894.6178898, 6405.5890353, 4534.9131717],
    },
    GcrfCase {
        line1: "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753",
        line2: "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667",
        jd: 2451724.53495062,
        r: [-9680250.9748, 2803538.8775, 124338.3823],
        v: [-906.4429534, -4659.297977, -3227.433226],
    },
    GcrfCase {
        line1: "1 11801U          80230.29629788  .01431103  00000-0  14311-1      13",
        line2: "2 11801  46.7916 230.4354 7318036  47.4722  10.4117  2.28537848    13",
        jd: 2444468.79629788,
        r: [7460339.6748, 461101.079, 5842969.7178],
        v: [5079.5336281, 6466.7509856, -176.2289342],
    },
    GcrfCase {
        line1: "1 11801U          80230.29629788  .01431103  00000-0  14311-1      13",
        line2: "2 11801  46.7916 230.4354 7318036  47.4722  10.4117  2.28537848    13",
        jd: 2444470.04629788,
        r: [-12732333.1307, 5032127.1508, -13869683.9909],
        v: [564.3499362, -3828.373591, 3067.5646896],
    },
    GcrfCase {
        line1: "1 28057U 03049A   06177.78615833  .00000060  00000-0  35940-4 0  1836",
        line2: "2 28057  98.4283 247.6961 0000884  88.1964 271.9322 14.35478080140550",
        jd: 2453913.28615833,
        r: [-2724876.4922, -6615320.3527, 1974.1516],
        v: [-1003.3125715, 424.5432158, 7385.8903505],
    },
    GcrfCase {
        line1: "1 28057U 03049A   06177.78615833  .00000060  00000-0  35940-4 0  1836",
        line2: "2 28057  98.4283 247.6961 0000884  88.1964 271.9322 14.35478080140550",
        jd: 2453914.53615833,
        r: [-1962327.5594, -6248999.5974, -2885460.9752],
        v: [-2023.4614472, -2472.0002988, 6742.9177519],
    },
];

fn norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn diff(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[test]
fn teme_matches_reference_table() {
    // The table is printed to 1e-9 km and 1e-12 km/s; a straight port agrees
    // with the reference C++ to well under 1e-6 km.
    for c in TEME {
        let record = tle_record(c.line1, c.line2, false).unwrap();
        let (code, r, v) = sgp4_teme(&record, c.tsince);
        assert_eq!(code, c.error, "{} at {}", &c.line1[2..7], c.tsince);
        if c.r[0].is_nan() {
            continue;
        }
        for i in 0..3 {
            assert!((r[i] - c.r[i]).abs() < 1e-6, "{} at {}", &c.line1[2..7], c.tsince);
            assert!((v[i] - c.v[i]).abs() < 1e-9, "{} at {}", &c.line1[2..7], c.tsince);
        }
    }
}

#[test]
fn gcrf_matches_skyfield() {
    // The package frame model agrees with Skyfield's IAU 2000A path to
    // 0.17 arcsec: allow 0.17 arcsec of arc plus 1 m (and 1 mm/s).
    let arcsec = PI / 180.0 / 3600.0;
    for c in GCRF {
        let record = tle_record(c.line1, c.line2, true).unwrap();
        let (code, r, v) = sgp4_gcrf(&record, c.jd).unwrap();
        assert_eq!(code, 0);
        assert!(norm(diff(r, c.r)) < 0.17 * arcsec * norm(c.r) + 1.0);
        assert!(norm(diff(v, c.v)) < 0.17 * arcsec * norm(c.v) + 1e-3);
    }
}

#[test]
fn checksum_and_parse() {
    // Published TLE lines with their published column-69 checksums.
    let l1 = "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753";
    let l2 = "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667";
    assert_eq!(tle_checksum(l1), 3);
    assert_eq!(tle_checksum(l2), 7);
    let t = parse_tle(l1, l2, true).unwrap();
    assert_eq!(t.satnum, 5);
    assert_eq!(t.classification, 'U');
    assert!((t.elements.inclo - 34.2682_f64.to_radians()).abs() < 1e-15);
    assert!((t.elements.ecco - 0.1859667).abs() < 1e-15);
    assert!((t.elements.bstar - 0.28098e-4).abs() < 1e-18);
    // 2000 day 179.78495062 = JD 2451543.5 + 179.78495062.
    assert!((t.elements.epoch_jd - 2451723.28495062).abs() < 1e-9);
    let bad = format!("{}4", &l1[..68]);
    assert!(parse_tle(&bad, l2, true).is_err());
    // Alpha-5 catalogue numbers: A0000 is 100000.
    let a5l1 = format!("1 A0005{}", &l1[7..]);
    let a5l2 = format!("2 A0005{}", &l2[7..]);
    assert_eq!(parse_tle(&a5l1, &a5l2, false).unwrap().satnum, 100005);
}

#[test]
fn bstar_field_and_format_round_trip() {
    assert_eq!(tle_bstar_field(0.0).unwrap(), " 00000-0");
    assert_eq!(tle_bstar_field(0.28098e-4).unwrap(), " 28098-4");
    assert_eq!(tle_bstar_field(-0.11606e-3).unwrap(), "-11606-3");
    // 0.999996e-3 rounds up to 100000 and carries into the exponent.
    assert_eq!(tle_bstar_field(0.999996e-3).unwrap(), " 10000-2");
    assert_eq!(tle_bstar_field(0.5).unwrap(), " 50000+0");
    assert!(tle_bstar_field(1e12).is_err());
    let deg = PI / 180.0;
    let lines = format_tle(
        2451723.28495062,
        34.2682 * deg,
        348.7242 * deg,
        0.1859667,
        331.7664 * deg,
        19.3264 * deg,
        10.82419157,
        0.28098e-4,
        5,
        'U',
    )
    .unwrap();
    assert_eq!(lines.0, "1 00005U 00000A   00179.78495062  .00000000  00000-0  28098-4 0  9994");
    assert_eq!(lines.1, "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157000007");
    let t = parse_tle(&lines.0, &lines.1, true).unwrap();
    let e = t.elements;
    let again = format_tle(
        e.epoch_jd,
        e.inclo,
        e.nodeo,
        e.ecco,
        e.argpo,
        e.mo,
        e.no_kozai * 1440.0 / (2.0 * PI),
        e.bstar,
        t.satnum,
        t.classification,
    )
    .unwrap();
    assert_eq!(again, lines);
}

#[test]
fn average_bstar_matches_hand_value() {
    // 1 kg cube, six 0.01 m^2 faces with Cd 2.2: sum Cd A / 4 = 0.033 m^2,
    // B* = 0.5 * 0.15696615 * 0.033 / 1 = 0.002589941475 by hand.
    let value = average_bstar(&[0.01; 6], &[2.2; 6], 1.0).unwrap();
    assert!((value - 0.002589941475).abs() < 1e-15);
    assert!(average_bstar(&[0.01; 6], &[2.2; 6], 0.0).is_err());
}

#[test]
fn fit_recovers_original_tle() {
    // Sample SGP4 at the TLE epoch and fit; the original TLE is the reference.
    // The fit stops once the position matches within the TLE rounding floor,
    // so the elements agree to a few units of their last printed digit.
    let deg = PI / 180.0;
    for index in [0usize, 21, 9] {
        let original = parse_tle(TEME[index].line1, TEME[index].line2, true).unwrap();
        let record = sgp4_init(&original.elements);
        let (code, r, v) = sgp4_gcrf(&record, original.elements.epoch_jd).unwrap();
        assert_eq!(code, 0);
        let fit = fit_tle(r, v, original.elements.epoch_jd, original.elements.bstar, 20, 20.0).unwrap();
        assert!(fit.residual_m <= 20.0_f64.max(norm(r) * 1e-4 * deg));
        let fitted = parse_tle(&fit.lines.0, &fit.lines.1, true).unwrap().elements;
        assert!((fitted.inclo - original.elements.inclo).abs() <= 2e-4 * deg);
        assert!((fitted.ecco - original.elements.ecco).abs() <= 5e-7);
        assert!((fitted.no_kozai - original.elements.no_kozai).abs() * 1440.0 / (2.0 * PI) <= 2e-6);
    }
    // Circular equatorial LEO: equinoctial elements keep the fit regular.
    let radius = 7.0e6;
    let fit = fit_tle(
        [radius, 0.0, 0.0],
        [0.0, (TLE_EARTH_MU / radius).sqrt(), 0.0],
        2461000.5,
        0.0,
        20,
        20.0,
    )
    .unwrap();
    assert!(fit.residual_m <= 20.0);
}

#[test]
fn errors_and_absolute_time_integration() {
    // 33334 has mean motion 1e-5 rev/day: SGP4 error 3 already at epoch.
    let bad = &TEME[30];
    let record = tle_record(bad.line1, bad.line2, false).unwrap();
    assert_eq!(record.init_error, bad.error);
    let mut y = vec![0.0; 13];
    y[0] = 1.0;
    let error = integrate_sgp4_native(y.clone(), record.elements.epoch_jd, 60.0, 600.0, 1, &record)
        .unwrap_err();
    assert!(error.starts_with("SGP4 error 3"));
    // A 60 s grid lands on the 28057 reference row at tsince 1440 min.
    let leo = tle_record(TEME[21].line1, TEME[21].line2, true).unwrap();
    let jd = leo.elements.epoch_jd;
    let (times, rows) = integrate_sgp4_native(y.clone(), jd, 60.0, 86400.0, 1440, &leo).unwrap();
    assert_eq!(times.len(), 2);
    assert_eq!(times[1], 86400.0);
    let (_, r, _) = sgp4_gcrf_tsince(&leo, 1440.0, leo.elements.epoch_jd + 1.0).unwrap();
    assert!(norm(diff([rows[1][7], rows[1][8], rows[1][9]], r)) < 1e-3);
    // Satrec.sgp4_tsince (sgp4 2.27) displacements at 10 and 20 us for 28057.
    let start = [rows[0][7], rows[0][8], rows[0][9]];
    let (times, resumed) = integrate_sgp4_from_epoch(y, jd, 1e-5, 1e-5, 1e-5, 1, &leo).unwrap();
    assert_eq!(times, [0.0, 1e-5]);
    for (row, expected) in resumed.iter().zip([0.074658118, 0.149316217]) {
        assert!((norm(diff([row[7], row[8], row[9]], start)) - expected).abs() < 1e-6);
    }
}

fn torque_free_runtime() -> crate::Runtime {
    let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    crate::Runtime {
        mu: 3.986_004_418e14,
        radius: 6_378_137.0,
        mass: 10.0,
        inertia: eye,
        inverse_inertia: eye,
        zonals: Vec::new(),
        normals: Vec::new(),
        arms: Vec::new(),
        areas: Vec::new(),
        drag_coefficients: Vec::new(),
        optical_coefficients: Vec::new(),
        dipole: [0.0; 3],
        sentman: None,
        atmosphere: atmosphere_native::NativeAtmosphere::default(),
        space_weather: Default::default(),
        body_disturbances: crate::BodyDisturbances::default(),
        mtq_axes: Vec::new(),
        mtq_max_dipole: Vec::new(),
        dipole_commands: Vec::new(),
        thruster_axes: Vec::new(),
        thruster_arms: Vec::new(),
        thruster_thrust: Vec::new(),
        thruster_enabled: Vec::new(),
        drag_force: false,
        drag_torque: false,
        srp_force: false,
        srp_torque: false,
        gravity_gradient: false,
        third_body: false,
        ephemeris: None,
        magnetic: None,
        wheel_axes: Vec::new(),
        wheel_inertias: Vec::new(),
        inverse_bus_inertia: eye,
        wheel_commands: Vec::new(),
        wheel_max_momentum: Vec::new(),
    }
}

#[test]
fn split_loop_flies_sgp4_and_rejects_orbit_forces() {
    use crate::orbital_propagators::sgp4_orbital_propagator::sgp4_orbit_at;
    use crate::separate_solver::integrate_uncoupled_on_orbit;
    let leo = tle_record(TEME[21].line1, TEME[21].line2, true).unwrap();
    let jd = leo.elements.epoch_jd + 0.25;
    // The initial orbit is replaced by SGP4 at jd; attitude is RK4.
    let y = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0];
    let mut runtime = torque_free_runtime();
    let (times, rows) = integrate_uncoupled_on_orbit(
        y.clone(),
        jd,
        10.0,
        95.0,
        &mut runtime,
        -1,
        false,
        500,
        3,
        false,
        || true,
        |_, _, _, _, _| Ok(()),
        Some((&leo, 1e-5)),
    )
    .unwrap();
    assert_eq!(times, vec![0.0, 30.0, 60.0, 90.0, 95.0]);
    for (t, row) in times.iter().zip(&rows) {
        let (r, v) = sgp4_orbit_at(&leo, jd, 1e-5 + *t).unwrap();
        assert!(norm(diff([row[7], row[8], row[9]], r)) < 1e-6);
        assert!(norm(diff([row[10], row[11], row[12]], v)) < 1e-9);
    }
    // Torque-free spin about z: the attitude still integrates (q stays unit).
    let last = rows.last().unwrap();
    let qn = (last[0] * last[0] + last[1] * last[1] + last[2] * last[2] + last[3] * last[3]).sqrt();
    assert!((qn - 1.0).abs() < 1e-12);
    // Zonal terms are rejected; a drag force is accepted as the B* source.
    let mut zonal = torque_free_runtime();
    zonal.zonals = vec![0.0, 0.0, 1.08262668e-3, 0.0, 0.0];
    let error = integrate_uncoupled_on_orbit(
        y.clone(), jd, 10.0, 20.0, &mut zonal, -1, false, 500, 1, false, || true, |_, _, _, _, _| Ok(()), Some((&leo, 0.0)),
    )
    .unwrap_err();
    assert!(error.contains("cannot apply zonal gravity terms"));
    let mut drag = torque_free_runtime();
    drag.drag_force = true;
    assert!(integrate_uncoupled_on_orbit(
        y, jd, 10.0, 20.0, &mut drag, -1, false, 500, 1, false, || true, |_, _, _, _, _| Ok(()), Some((&leo, 0.0)),
    )
    .is_ok());
}
