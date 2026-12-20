"""Aşama bazlı süre ölçümü.

Tek bir ortalama FPS yanıltıcıdır: ara sıra gelen yavaş kareler canlı sistemde gecikme
patlamaları yaratır ama ortalamada kaybolur. Bu yüzden her aşama için p50 (medyan),
p95 ve p99 yüzdelikleri raporlanır. İlk ``warmup`` kare (CUDA ısınması, cuDNN seçimleri)
istatistiğe katılmaz.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np


class StageTimer:
    def __init__(self, warmup: int = 0) -> None:
        self.warmup = warmup
        self._samples: dict[str, list[float]] = defaultdict(list)
        self._seen: dict[str, int] = defaultdict(int)

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(stage, (time.perf_counter() - start) * 1000.0)

    def add(self, stage: str, ms: float) -> None:
        self._seen[stage] += 1
        if self._seen[stage] > self.warmup:
            self._samples[stage].append(ms)

    def summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for stage, values in self._samples.items():
            arr = np.asarray(values, dtype=np.float64)
            out[stage] = {
                "n": int(arr.size),
                "mean_ms": float(arr.mean()),
                "p50_ms": float(np.percentile(arr, 50)),
                "p95_ms": float(np.percentile(arr, 95)),
                "p99_ms": float(np.percentile(arr, 99)),
            }
        return out


def format_stage_table(summary: dict[str, dict[str, float]]) -> str:
    header = f"{'aşama':<8}{'n':>7}{'ort ms':>10}{'p50':>9}{'p95':>9}{'p99':>9}"
    rows = [header, "-" * len(header)]
    for stage, s in summary.items():
        rows.append(
            f"{stage:<8}{s['n']:>7}{s['mean_ms']:>10.1f}{s['p50_ms']:>9.1f}"
            f"{s['p95_ms']:>9.1f}{s['p99_ms']:>9.1f}"
        )
    return "\n".join(rows)
