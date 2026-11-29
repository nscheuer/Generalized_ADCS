# State Backend

The `state` backend domain defines the spacecraft state representations shared across the Python, C++, and Rust backends:

- **Attitude State** (`attitude_state`): Orientation Hamilton quaternion $\mathbf{q} \in \mathbb{H}$ and body angular velocity $\boldsymbol{\omega} \in \mathbb{R}^3$.
- **Orbital State** (`orbital_state`): Cartesian position $\mathbf{r} \in \mathbb{R}^3$, velocity $\mathbf{v} \in \mathbb{R}^3$, epoch Julian date $t_{\mathrm{JD}}$, optional Keplerian elements, and optional ephemeris queries.
- **Internal State** (`internal_state`): Reaction wheel angular momentum vector $\mathbf{h}_w \in \mathbb{R}^N$.
- **Composite State** (`state`): Unified `State` container combining attitude, orbital, and internal states.

```{toctree}
:maxdepth: 2

attitude_state
orbital_state
internal_state
state
```
