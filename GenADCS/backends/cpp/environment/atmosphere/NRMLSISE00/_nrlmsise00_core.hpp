#pragma once
extern "C" {
#include "nrlmsise00_core.h"
}
namespace omni::environment {
void run_nrlmsise00(nrlmsise_input &input, nrlmsise_flags &flags,
                    nrlmsise_output &output, bool effective);
}
