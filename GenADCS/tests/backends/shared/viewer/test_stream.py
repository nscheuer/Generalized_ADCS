"""Drive the live server over an in-memory transport, without opening a port."""

from __future__ import annotations

import io
import json
import struct
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from GenADCS.backends.shared.viewer import stream
from GenADCS.backends.shared.viewer.protocol import MsgType, pack_frame, read_frame


def _receiver(source: io.BytesIO) -> MagicMock:
    def read_into(buffer: memoryview, size: int) -> int:
        return source.readinto(buffer[:size])

    receiver = MagicMock()
    receiver.recv_into.side_effect = read_into
    return receiver


@pytest.mark.parametrize("mode", ["broadcast", "lockstep"])
def test_live_server_handshake_delivery_and_shutdown(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    # Use the real accept, handshake and sender code with a scripted viewer.
    # In lockstep the client acknowledges sequence 1 after HELLO (sequence 0).
    connect = b'{"token":"unit-test","protocol":1}'
    messages = pack_frame(MsgType.CONNECT, connect)
    if mode == "lockstep":
        messages += pack_frame(MsgType.ACK, seq=1)
    incoming = io.BytesIO(messages)
    outgoing = io.BytesIO()
    viewer = _receiver(incoming)
    viewer.sendall.side_effect = outgoing.write
    sockets = MagicMock()
    sockets.timeout = TimeoutError
    sockets.create_server.return_value.accept.side_effect = [(viewer, None), OSError()]
    monkeypatch.setattr(stream, "socket", sockets)

    manifest: dict[str, Any] = {
        "channels": [{"name": "t_s", "width": 1}, {"name": "w_body", "width": 3}]
    }
    with stream.VizServer(mode=mode, token="unit-test") as server:
        server.begin_live(manifest, {})
        assert server.wait_for_client(timeout=2)
        server.publish_row("a", np.array([0.25, 1.0, -2.0, 3.0]))
        server.end_run("a")
        server.end_session()
        assert server.dropped_rows == 0

    outgoing.seek(0)
    reader = _receiver(outgoing)
    kind, seq, payload = read_frame(reader)
    assert (kind, seq) == (MsgType.HELLO, 0)
    assert json.loads(payload) == {
        "protocol": 1,
        "mode": f"live-{mode}",
        "manifest": manifest,
        "scene": {},
    }
    assert read_frame(reader) == (MsgType.ROW, 1, struct.pack("<Hc4d", 1, b"a", 0.25, 1, -2, 3))
    for seq, expected in [(2, {"run_id": "a"}), (3, {})]:
        kind, index, payload = read_frame(reader)
        assert (kind, index, json.loads(payload)) == (MsgType.END, seq, expected)
    assert incoming.read() == outgoing.read() == b""
    viewer.close.assert_called_once()
