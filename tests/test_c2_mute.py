"""C2 search mute (/cmd/c2/mute) for the elevation calibration (2026-12-03).

While ``until_unix`` is in the future C2 fires nothing; it expires by
itself and any etcd problem reads as not muted.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional

from dsart.services.coincidencer import MUTE_KEY, MuteGate

from test_c2_coincidencer_on_batch import _batch, _make_service, asyncio_test


class _Store:
    def __init__(self, doc: Optional[Dict[str, Any]] = None, fail: bool = False) -> None:
        self.doc, self.fail, self.reads = doc, fail, 0

    def get_dict(self, key: str) -> Optional[Dict[str, Any]]:
        self.reads += 1
        if self.fail:
            raise RuntimeError("etcd down")
        return self.doc if key == MUTE_KEY else None


def test_gate_mutes_only_until_expiry() -> None:
    now = [1000.0]
    g = MuteGate(_Store({"until_unix": 1060.0, "reason": "elevation cal"}),
                 cache_ttl_s=0.0, wall=lambda: now[0])
    assert g.muted() == (True, "elevation cal")
    now[0] = 1061.0
    assert g.muted() == (False, "")


def test_gate_fails_open() -> None:
    assert MuteGate(_Store(fail=True), cache_ttl_s=0.0).muted() == (False, "")
    assert MuteGate(_Store({"until_unix": "soon"}), cache_ttl_s=0.0).muted() == (False, "")
    assert MuteGate(_Store(None), cache_ttl_s=0.0).muted() == (False, "")
    assert MuteGate(None).muted() == (False, "")


def test_gate_caches_reads() -> None:
    st = _Store({"until_unix": time.time() + 60})
    g = MuteGate(st, cache_ttl_s=10.0)
    for _ in range(5):
        g.muted()
    assert st.reads == 1


@asyncio_test
async def test_muted_c2_fires_nothing_then_resumes(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, window_s=5.0)
    svc._mute_gate = MuteGate(_Store({"until_unix": time.time() + 600, "reason": "elcal"}),
                              cache_ttl_s=0.0)
    await svc._on_batch(_batch(mjd_start=60781.0, n=1, event_specnum_start=0), peer_repr="m")
    assert svc._counters["triggers_muted"] >= 1
    assert svc._counters["triggers_log_only"] == 0
    svc._mute_gate = MuteGate(_Store({"until_unix": time.time() - 1}), cache_ttl_s=0.0)
    await svc._on_batch(_batch(mjd_start=60781.01, n=1, event_specnum_start=10_000),
                        peer_repr="m2")
    assert svc._counters["triggers_log_only"] == 1
