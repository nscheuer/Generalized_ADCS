# Random Number Generation (`helpers.random`)

Counter-based Philox4x32-10 pseudo-random number generator and fixed Box-Muller normal mapping.

## Mathematical Model

Each 4-word counter block $(c_0, c_1, c_2, c_3) = (\text{tick}_{\text{lo}}, \text{tick}_{\text{hi}}, \text{sensor}, \text{block})$ is keyed by the 64-bit seed $(k_0, k_1)$ and iterated for 10 Philox rounds. Pairs of 32-bit unsigned words $(w_1, w_2)$ are mapped to uniform variates $u_i = (w_i + 0.5) / 2^{32} \in (0, 1)$ and transformed to independent standard normal variates via Box-Muller:

$$
z_1 = \sqrt{-2 \ln u_1} \cos(2\pi u_2), \qquad z_2 = \sqrt{-2 \ln u_1} \sin(2\pi u_2).
$$

In `simulate()`, the seed is the key, and the noise of the sensor at position $i$ of `adcs.sensors` at subsystem tick $t$ uses the counter $(t, i, \text{block})$. A disabled sensor keeps its position. All three backends use this layout, so the same seed gives the same readings on each backend, and runs with different seeds do not reuse each other's noise.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.helpers.random.philox
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::helpers::random

.. cpp:function:: std::array<std::uint32_t, 4> philox4x32(std::uint64_t seed, std::uint64_t tick, std::uint32_t sensor, std::uint32_t block)

   Generate four 32-bit output words for one Philox4x32-10 counter block.

.. cpp:function:: std::vector<double> standard_normals(std::uint64_t seed, std::uint64_t tick, std::uint32_t sensor, std::uint32_t count)

   Generate standard normal variates from Philox4x32-10 using Box-Muller.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: philox4x32(seed: u64, tick: u64, sensor: u32, block: u32) -> [u32; 4]

   Generate the four output words for one Philox counter block.

.. describe:: standard_normals(seed: u64, tick: u64, sensor: u32, count: usize) -> Vec<f64>

   Generate standard normal variates with the fixed Box-Muller mapping.
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Philox <../python_reference/helpers/random/philox>
```

<!-- Python module pages: generated end -->
