#pragma once
// Richardson-extrapolated central difference d/ds f(s) at s = 0, for the
// analytic-rate tests. The steps halve from ``step``; a power-of-two step in
// days keeps every Julian date ``jd + s`` exact.
#include <cmath>
#include <vector>

template <typename F>
auto richardson_derivative(F &&function, double step, int levels) -> decltype(function(0.0)) {
  using Value = decltype(function(0.0));
  std::vector<std::vector<Value>> table(static_cast<std::size_t>(levels));
  for (int i = 0; i < levels; ++i) {
    const double h = std::ldexp(step, -i);
    auto &row = table[static_cast<std::size_t>(i)];
    row.push_back(Value((function(h) - function(-h)) / (2.0 * h)));
    double factor = 4.0;
    for (int k = 1; k <= i; ++k, factor *= 4.0) {
      const auto &above = table[static_cast<std::size_t>(i - 1)];
      row.push_back(
          Value(row[static_cast<std::size_t>(k - 1)] +
                (row[static_cast<std::size_t>(k - 1)] - above[static_cast<std::size_t>(k - 1)]) /
                    (factor - 1.0)));
    }
  }
  return table.back().back();
}
