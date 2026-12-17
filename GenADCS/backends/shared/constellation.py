"""Setup shared by the constellation simulation entry points."""

import os
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_ONE_THREAD: ContextVar[bool] = ContextVar("genadcs_one_member_thread", default=False)


@contextmanager
def one_member_thread() -> Iterator[None]:
    """Run members one after another, where the caller already fills the processor."""
    token = _ONE_THREAD.set(True)
    try:
        yield
    finally:
        _ONE_THREAD.reset(token)


def member_threads(members: int) -> int:
    """Number of threads for the members of one constellation.

    One per member, up to the number of processors this process may use.
    """
    if _ONE_THREAD.get():
        return 1
    try:
        processors = len(os.sched_getaffinity(0))
    except AttributeError:  # macOS and Windows
        processors = os.cpu_count() or 1
    return max(1, min(members, processors))


def run_members(run: Callable[[int], Any], members: int, backend: str, progress: bool) -> list[Any]:
    """Return ``[run(0), run(1), ...]`` for native runs that release the GIL.

    A failure is raised for the lowest failing member. Ctrl-C stops the native
    loops. With more than one thread the counter shows finished members.
    """
    threads = member_threads(members)
    if threads == 1:
        return [run(i) for i in range(members)]
    from .montecarlo import _set_native_interrupt
    from .simulationresult.configuration.run import share_recording

    results = []
    with ThreadPoolExecutor(threads, initializer=share_recording()) as pool:
        try:
            # A member can be running before the last one is submitted.
            futures = [pool.submit(run, i) for i in range(members)]
            for i, future in enumerate(futures):
                # A wait without a limit ignores interrupts on Windows and from
                # _thread.interrupt_main() until the member is finished.
                while not future.done():
                    wait((future,), timeout=0.05)
                results.append(future.result())
                if progress:
                    print(
                        f"\rConstellation ({backend}): {i + 1}/{members} satellites",
                        end="",
                        flush=True,
                    )
        except KeyboardInterrupt:
            _set_native_interrupt(backend, True)
            try:
                pool.shutdown(wait=True, cancel_futures=True)
            finally:
                _set_native_interrupt(backend, False)
            raise
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    if progress:
        print()
    return results


def normalize_native_inputs(
    satellites,
    dynamics,
    states: Sequence,
) -> tuple[list, list, list]:
    """Broadcast single objects for the C++ and Rust adapters.

    The Python adapter recognizes its concrete configuration types instead
    and accepts arbitrary iterables of those types.
    """
    state_list = list(states)
    if not state_list:
        raise ValueError("states must be a nonempty sequence of State instances")

    def broadcast(value, label: str) -> list:
        count = len(state_list)
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            return [value] * count
        members = list(value)
        if len(members) != count:
            raise ValueError(f"expected {count} {label} to match states, got {len(members)}")
        return members

    return broadcast(satellites, "satellites"), broadcast(dynamics, "dynamics configs"), state_list


def constellation_epoch(state_list: Sequence[Any]) -> float:
    """Check the common UTC epoch after the backend normalizes its inputs."""
    epoch_jd = float(state_list[0].orbit.julian_date)
    for idx, st in enumerate(state_list):
        if abs(float(st.orbit.julian_date) - epoch_jd) > 1e-12:
            raise ValueError(f"all states must share the same julian_date (sat {idx} differs)")
    return epoch_jd
