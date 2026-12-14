#pragma once
// Coefficient arrays are defined by the bundled upstream NRLMSISE-00 data
// source (D. Brodowski's C source code package, release 20041227). Model:
// Picone et al., J. Geophys. Res. 107(A12), 1468, 2002,
// doi:10.1029/2002JA009430. See docs/source/contributing/citations.rst.
extern "C" {
extern double pt[150];
extern double pd[9][150];
}
