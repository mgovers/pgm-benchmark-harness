# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Command line entry point: ``uv run pgmbench <command>``."""

from __future__ import annotations

import argparse
from pathlib import Path

from pgmbench import paths


def _default_host() -> str:
    """Local setting, not in git: env PGMBENCH_HOST or results/server.toml (`host = "0.0.0.0"`). Read when the
    server starts, so a running chain script picks it up at its next campaign without being edited."""
    import os
    import tomllib

    if os.environ.get("PGMBENCH_HOST"):
        return os.environ["PGMBENCH_HOST"]
    f = paths.RESULTS / "server.toml"
    if f.exists():
        try:
            return str(tomllib.loads(f.read_text(encoding="utf-8")).get("host", "127.0.0.1"))
        except OSError, ValueError:
            pass
    return "127.0.0.1"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pgmbench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="build variants (configs/variants.toml): wheel + isolated env each")
    p_build.add_argument("names", nargs="*", help="variant names (default: main branch)")
    p_build.add_argument("--repo", type=Path, default=paths.DEFAULT_PGM_REPO)
    p_build.add_argument(
        "--define",
        action="append",
        default=[],
        metavar="NAME=REF[@TOOLCHAIN]",
        help="ad-hoc variant, e.g. old=1a2b3c4@msvc (toolchains: msvc, clang-cl, wsl-gcc, wsl-clang)",
    )
    p_build.add_argument("--force", action="store_true", help="rebuild even if the commit did not change")
    p_build.add_argument(
        "--low-impact",
        action="store_true",
        help="Windows builds: idle priority, off the benchmark core (to build while a campaign "
        "runs; WSL builds cannot be kept off a host core and are refused)",
    )
    sub.add_parser("variants", help="list the configured variants and their build state")

    p_serve = sub.add_parser("serve", help="start the REST control server (and optionally a campaign)")
    p_serve.add_argument(
        "--host",
        default=_default_host(),
        help="listen address (default: env PGMBENCH_HOST, else `host` in results/server.toml, "
        "else 127.0.0.1); 0.0.0.0 = reachable from other devices, read-only for them",
    )
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--start", metavar="CAMPAIGN", help="immediately start/resume this campaign")
    p_serve.add_argument(
        "--plan",
        default=None,
        help="plan name (configs/<plan>.toml): required to create a campaign, optional to resume",
    )
    p_serve.add_argument("--stop-at", help="local wall-clock stop time for --start, e.g. 07:30")
    p_serve.add_argument(
        "--aa", action="store_true", default=None, help="new campaign as A/A control: the baseline build in both slots"
    )
    p_serve.add_argument("--baseline", help="new campaign: baseline variant (slot 'main'; default: main)")
    p_serve.add_argument("--candidate", help="new campaign: candidate variant (slot 'branch'; default: branch)")
    p_serve.add_argument("--exit-when-done", action="store_true", help="shut the server down when the run ends")
    p_serve.add_argument(
        "--until-pass",
        type=int,
        metavar="N",
        help="end this run after pass N (plan unchanged; resume later to continue)",
    )

    p_plan = sub.add_parser("plan", help="print the cases a plan expands to (dry run)")
    p_plan.add_argument("plan")

    p_rep = sub.add_parser("report", help="statistics + visual HTML report (safe to run while benchmarking)")
    p_rep.add_argument("campaign", nargs="+", help="campaign name(s)")
    p_rep.add_argument(
        "--metric",
        choices=["wall", "cycles", "core"],
        default="wall",
        help="wall: Python API call wall time (default); cycles: process CPU time (TSC reference "
        "cycles); core: C++ core time from PGM's benchmark logger (needs core_reps)",
    )
    p_rep.add_argument("--margin", type=float, default=0.02, help="equivalence margin (0.02 = +-2%%)")
    p_rep.add_argument("--keep-noisy", action="store_true", help="do not drop reps flagged as noisy")
    p_rep.add_argument("--watch", type=float, metavar="MIN", help="regenerate every MIN minutes until Ctrl+C")
    p_rep.add_argument(
        "--preliminary",
        action="store_true",
        help="descriptive report from 1 trial per case on (report-prelim*.html); per-case verdicts still need 3 trials",
    )

    p_ov = sub.add_parser(
        "overview",
        help="combined overview of several campaigns (e.g. one per compiler), "
        "linking to their reports: results/_overview/<name>.html",
    )
    p_ov.add_argument("campaign", nargs="+", help="campaign names, in display order")
    p_ov.add_argument("--name", default="overview", help="overview name (file name)")
    p_ov.add_argument("--metric", choices=["wall", "cycles", "core"], default="wall")
    p_ov.add_argument("--margin", type=float, default=0.02, help="equivalence margin (0.02 = +-2%%)")

    args = parser.parse_args(argv)

    if args.command == "build":
        from pgmbench.build import build_all, load_variants, parse_define

        known = load_variants()
        defined = dict(parse_define(d) for d in args.define)
        known.update(defined)
        names = list(args.names) or ([] if defined else ["main", "branch"])
        names += [n for n in defined if n not in names]
        unknown = [n for n in names if n not in known]
        if unknown:
            parser.error(f"unknown variant(s) {unknown}; known: {', '.join(known)} (or use --define)")
        if args.low_impact:
            if any(known[n]["toolchain"].startswith("wsl-") for n in names):
                parser.error("--low-impact cannot keep WSL builds off the benchmark core; build them when idle")
            from pgmbench import sysinfo

            sysinfo.low_impact_self()
        build_all(args.repo.resolve(), {n: known[n] for n in names}, force=args.force)
    elif args.command == "variants":
        import json as _json

        from pgmbench.build import load_variants

        for n, v in load_variants().items():
            p = paths.build_info_path(n)
            st = "not built"
            if p.exists():
                b = _json.loads(p.read_text())
                st = f"built {b.get('sha', '?')[:10]} {b.get('compiler') or b.get('msvc', '')}"
            print(f"{n:16} {v['ref']:12} {v['toolchain']:10} {st}")
    elif args.command == "serve":
        from pgmbench.server import serve

        serve(
            args.host,
            args.port,
            start=args.start,
            plan=args.plan,
            stop_at=args.stop_at,
            aa=args.aa,
            baseline=args.baseline,
            candidate=args.candidate,
            exit_when_done=args.exit_when_done,
            until_pass=args.until_pass,
        )
    elif args.command == "plan":
        from pgmbench.plan import describe_plan

        describe_plan(args.plan)
    elif args.command == "report":
        from pgmbench.analysis.cli import run_report

        run_report(
            args.campaign,
            metric=args.metric,
            margin=args.margin,
            keep_noisy=args.keep_noisy,
            watch=args.watch,
            preliminary=args.preliminary,
        )
    elif args.command == "overview":
        from pgmbench import sysinfo
        from pgmbench.analysis.overview import build_overview
        from pgmbench.analysis.stats import Settings

        _, others = sysinfo.pick_benchmark_cpu()  # off the benchmark core, below normal priority
        sysinfo.place_controller(others)
        out = build_overview(args.campaign, Settings(metric=args.metric, margin=args.margin), args.name)
        print(f"overview: {out}  -> also served at http://127.0.0.1:8765/report/_overview/{out.name}")


if __name__ == "__main__":
    main()
