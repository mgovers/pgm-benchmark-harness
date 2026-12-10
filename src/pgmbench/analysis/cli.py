# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""`pgmbench report`: one-off or periodic (--watch) report generation, designed to run next to a benchmark."""

from __future__ import annotations

import time
import traceback

from pgmbench import paths, sysinfo
from pgmbench.analysis.overview import refresh_overviews
from pgmbench.analysis.report import build_report
from pgmbench.analysis.stats import Settings


def run_report(
    campaigns: list[str],
    metric: str = "wall",
    margin: float = 0.02,
    keep_noisy: bool = False,
    watch: float | None = None,
    preliminary: bool = False,
) -> None:
    # stay off the benchmark core and below normal priority, so a running benchmark is not disturbed
    _, others = sysinfo.pick_benchmark_cpu()
    sysinfo.place_controller(others)
    s = Settings(metric=metric, margin=margin, drop_noisy=not keep_noisy, preliminary=preliminary)
    while True:
        for c in campaigns:
            t0 = time.perf_counter()
            try:
                out = build_report(c, s)
                print(
                    f"[{time.strftime('%H:%M:%S')}] {c}: {out} ({time.perf_counter() - t0:.1f} s)"
                    f"  -> also served at http://127.0.0.1:8765/report/{c}?metric={metric}"
                    + ("&preliminary=true" if preliminary else ""),
                    flush=True,
                )
                for ov in refresh_overviews(c, s):
                    print(f"[{time.strftime('%H:%M:%S')}] overview: {ov}", flush=True)
            except Exception:  # noqa: BLE001 - keep watching
                print(f"[{time.strftime('%H:%M:%S')}] {c}: report failed\n{traceback.format_exc()}", flush=True)
        if not watch:
            return
        time.sleep(watch * 60)


__all__ = ["paths", "run_report"]
