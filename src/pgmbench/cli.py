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


def _campaign_options(p: argparse.ArgumentParser) -> None:
    """Options to create / resume a campaign, shared by `serve --start` and `run`."""
    p.add_argument(
        "--plan",
        default=None,
        help="plan name (configs/<plan>.toml): required to create a campaign, optional to resume",
    )
    p.add_argument("--stop-at", help="local wall-clock stop time, e.g. 07:30")
    p.add_argument(
        "--aa", action="store_true", default=None, help="new campaign as A/A control: the baseline build in both slots"
    )
    p.add_argument("--baseline", help="new campaign: baseline variant (slot 'main'; default: main)")
    p.add_argument("--candidate", help="new campaign: candidate variant (slot 'branch'; default: branch)")
    p.add_argument(
        "--until-pass",
        type=int,
        metavar="N",
        help="end this run after pass N (plan unchanged; resume later to continue)",
    )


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
        help="ad-hoc variant, e.g. old=1a2b3c4@msvc (toolchains: Windows host msvc, clang-cl, wsl-gcc, "
        "wsl-clang; Linux/macOS host gcc, clang; default: the host's production-like one)",
    )
    p_build.add_argument("--force", action="store_true", help="rebuild even if the commit did not change")
    p_build.add_argument(
        "--low-impact",
        action="store_true",
        help="idle priority, off the benchmark core where the OS can pin (to build while a campaign "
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
    _campaign_options(p_serve)
    p_serve.add_argument("--exit-when-done", action="store_true", help="shut the server down when the run ends")

    p_run = sub.add_parser(
        "run",
        help="run a campaign in the foreground without a server (no port opened): "
        "like `serve --start CAMPAIGN --exit-when-done`",
    )
    p_run.add_argument("campaign", help="campaign to create or resume (results/<campaign>/)")
    _campaign_options(p_run)
    p_run.add_argument(
        "--progress-every", type=float, default=60.0, metavar="S", help="progress line interval in seconds"
    )

    p_status = sub.add_parser("status", help="campaign progress from the database (no server needed)")
    p_status.add_argument("campaign", nargs="?", help="campaign name (default: list all campaigns)")
    p_status.add_argument("--json", action="store_true", help="machine-readable output")

    p_stop = sub.add_parser(
        "stop", help="stop a running campaign via results/<campaign>/STOP (`run` and `serve` watch it)"
    )
    p_stop.add_argument("campaign")
    p_stop.add_argument("--immediate", action="store_true", help="cancel and discard the current trial")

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

    p_gate = sub.add_parser(
        "gate",
        help="fail-fast check between stages: exit 1 on hints of a regression (branch vs main raw or minus the "
        "internal A/A control); a hint to investigate, not a verdict. Writes results/<campaign>/gate.txt and "
        "gate.json (the hint rows and their cases). On a confirm campaign: exit 1 unless every hint row is shown "
        "small (upper 90%% bound of raw and corrected change below --margin)",
    )
    p_gate.add_argument("campaign", nargs="+", help="campaign name(s)")
    p_gate.add_argument("--threshold", type=float, default=0.01, help="change that counts (0.01 = 1%%)")
    p_gate.add_argument("--z", type=float, default=3.0, help="z = mean / SE a hint needs")
    p_gate.add_argument("--min-cases", type=int, default=5, help="cases a row needs")
    p_gate.add_argument(
        "--pooled",
        action="store_true",
        help="confirm campaigns: decide on the confirm trials pooled with the original's (default: the confirm "
        "trials alone, independent of the data that raised the hint)",
    )
    p_gate.add_argument(
        "--margin",
        type=float,
        default=0.02,
        help="confirm campaigns: a hint row disappeared only if the upper 90%% bound of its raw and corrected "
        "change are below this (0.02 = 2%%, the report's equivalence margin)",
    )
    p_gate.add_argument(
        "--accept",
        type=Path,
        default=None,
        help="TOML file of hint rows accepted after an investigation (default results/gate-ok/accept.toml): such a "
        "row is shown but does not count while its change stays within the entry's max_change",
    )

    p_conf = sub.add_parser(
        "confirm-plan",
        help="write the plan of a confirm campaign from results/<campaign>/gate.json: the campaign's frozen plan "
        "restricted to the cases of its hint rows, with more passes. Its gate keeps a hint unless the confirm "
        "data shows it small (upper 90%% bound below `gate --margin`)",
    )
    p_conf.add_argument("campaign")
    p_conf.add_argument(
        "--out", type=Path, required=True, help="plan file (.toml) or folder (<folder>/<campaign>-confirm.toml)"
    )
    p_conf.add_argument("--passes", type=int, default=5, help="fixed passes (no adaptive phase)")

    p_ov = sub.add_parser(
        "overview",
        help="combined overview of several campaigns (e.g. one per compiler), "
        "linking to their reports: results/_overview/<name>.html",
    )
    p_ov.add_argument(
        "campaign", nargs="*", help="campaign names, in display order (default: the existing overview's list)"
    )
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

        from pgmbench.build import HOST_TOOLCHAINS, load_variants

        for n, v in load_variants().items():
            p = paths.build_info_path(n)
            st = "not built" if v["toolchain"] in HOST_TOOLCHAINS else f"not buildable on this {paths.HOST} host"
            if p.exists():
                b = _json.loads(p.read_text())
                st = f"built {b.get('sha', '?')[:10]} {b.get('compiler') or b.get('msvc', '')}"
            print(f"{n:20} {v['ref']:12} {v['toolchain']:10} {st}")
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
    elif args.command == "run":
        from pgmbench.headless import run

        raise SystemExit(
            run(
                args.campaign,
                plan=args.plan,
                stop_at=args.stop_at,
                aa=args.aa,
                baseline=args.baseline,
                candidate=args.candidate,
                until_pass=args.until_pass,
                progress_every=args.progress_every,
            )
        )
    elif args.command == "status":
        from pgmbench.headless import show_status

        raise SystemExit(show_status(args.campaign, args.json))
    elif args.command == "stop":
        from pgmbench.headless import stop_command

        raise SystemExit(stop_command(args.campaign, args.immediate))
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
    elif args.command == "gate":
        from pgmbench.analysis.gate import gate

        raise SystemExit(
            gate(
                args.campaign,
                threshold=args.threshold,
                z=args.z,
                min_cases=args.min_cases,
                pooled=args.pooled,
                margin=args.margin,
                accept=args.accept,
            )
        )
    elif args.command == "confirm-plan":
        from pgmbench.analysis.gate import write_confirm_plan

        try:
            plan_file, n_cases = write_confirm_plan(args.campaign, args.out, args.passes)
        except (FileNotFoundError, ValueError) as e:
            print(f"confirm-plan: {e}")
            raise SystemExit(2) from None
        print(f"{plan_file}: {n_cases} case(s)")
    elif args.command == "overview":
        from pgmbench import sysinfo
        from pgmbench.analysis.overview import build_overview
        from pgmbench.analysis.stats import Settings

        camps = args.campaign
        if not camps:  # refresh: reuse the overview's stored campaign list (as POST /overview/<name>/refresh)
            import json as _json

            defs = paths.RESULTS / "_overview"
            try:
                camps = _json.loads((defs / f"{args.name}.json").read_text(encoding="utf-8"))["campaigns"]
            except OSError, ValueError, KeyError:
                existing = ", ".join(sorted(f.stem for f in defs.glob("*.json"))) or "none"
                parser.error(f"no overview {args.name!r} yet: give its campaigns (existing overviews: {existing})")
        _, others = sysinfo.pick_benchmark_cpu()  # off the benchmark core, below normal priority
        sysinfo.place_controller(others)
        out = build_overview(camps, Settings(metric=args.metric, margin=args.margin), args.name)
        print(f"overview: {out}  -> also served at http://127.0.0.1:8765/report/_overview/{out.name}")


if __name__ == "__main__":
    main()
