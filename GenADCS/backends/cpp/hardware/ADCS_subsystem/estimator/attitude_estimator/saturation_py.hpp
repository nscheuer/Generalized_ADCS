#pragma once

namespace omni::hardware::estimator {
inline constexpr const char *saturation_help =
    "saturation_policy controls gyro and magnetometer axes at their limits. "
    "'discard' (default) skips clipped axes. 'as_reported' uses the reported values. "
    "'censored' uses a one-sided observation. 'inflate' multiplies the affected "
    "noise variances by saturation_inflation, a finite factor greater than one "
    "required only for 'inflate'. The raw sensor readings stay unchanged.";
} // namespace omni::hardware::estimator
