"""Reference solutions (run in any Python environment; standard library only).

Prints {"<t>": final-state dict} for each requested final time ``t`` (seconds).
Each time is used exactly as given, not rounded to a whole number of steps: a
tool whose last state sits a few nanoseconds off the step grid (2.x keeps time
in Julian centuries) is compared with the reference at that same instant. See
``scenario.reference_solutions`` for the method and the error estimate.
"""

from __future__ import annotations

import json
import sys

from common import S


def main():
    out = {}
    for t, ref in S.reference_solutions(float(t) for t in sys.argv[1:]).items():
        ref["dcm_bi"] = S.quat_b_from_i_to_dcm(ref["q_b_from_i"])
        out[repr(t)] = ref
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    main()
