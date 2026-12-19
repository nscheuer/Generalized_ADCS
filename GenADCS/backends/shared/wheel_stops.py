"""Resolve wheel stops against the body acceleration they actually produce."""

import numpy as np


def resolve_wheel_stops(
    axes: np.ndarray,
    rotors: np.ndarray,
    limits: np.ndarray,
    commands: np.ndarray,
    momenta: np.ndarray,
    start: np.ndarray,
    inertia: np.ndarray,
    torque: np.ndarray,
    gyro: np.ndarray,
    acceleration: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return body acceleration and free wheels, starting from the all-free solve.

    The search starts at zero relative momentum rate (feasible at either
    stop). A free wheel can move inward. Limit each move to the first wheel
    that would cross its stop and solve again with that wheel held. Once the
    free rates are feasible, release a held wheel if it would move inward
    under the new body acceleration. A wheel is only eligible at a stop
    reached both now and at the start of this RK substep.
    """
    n = commands.size
    free = np.ones(n, dtype=np.bool_)
    inward = np.zeros(n)
    # Bound repeated pivots in degenerate or ill-conditioned configurations.
    for _ in range(8 * n * n + 1):
        fraction = 1.0
        block = -1
        release = -1
        largest = 0.0
        for i in range(n):
            if momenta[i] >= limits[i] and start[i] >= limits[i]:
                sign = 1.0
            elif momenta[i] <= -limits[i] and start[i] <= -limits[i]:
                sign = -1.0
            else:
                continue
            trial = sign * (commands[i] + rotors[i] * np.dot(axes[i], acceleration))
            if free[i] and trial < 0.0:
                hit = inward[i] / (inward[i] - trial)
                if block < 0 or hit < fraction:
                    fraction, block = hit, i
            elif not free[i] and trial > largest:
                largest, release = trial, i
        if block < 0 and release < 0:
            return acceleration, free

        for i in range(n):
            if free[i] and abs(momenta[i]) >= limits[i]:
                trial = commands[i] + rotors[i] * np.dot(axes[i], acceleration)
                if momenta[i] < 0.0:
                    trial = -trial
                inward[i] = max(0.0, inward[i] + fraction * (trial - inward[i]))
        if block >= 0:
            free[block] = False
        else:
            free[release] = True
            inward[release] = 0.0

        effective = inertia.copy()
        applied = torque.copy()
        for i in range(n):
            if free[i]:
                effective -= rotors[i] * np.outer(axes[i], axes[i])
            else:
                applied -= axes[i] * commands[i]
        acceleration = np.linalg.solve(effective, applied - gyro)
    raise RuntimeError("reaction wheel stop solve did not converge")
