"""Command line entry point: ``uv run pgmbench <command>``."""

from __future__ import annotations

import argparse
from pathlib import Path

from pgmbench import paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pgmbench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="build Release/MSVC wheels of main and the checked-out branch")
    p_build.add_argument("--repo", type=Path, default=paths.DEFAULT_PGM_REPO)
    p_build.add_argument("--main-ref", default=paths.DEFAULT_VARIANTS["main"])
    p_build.add_argument("--branch-ref", default=paths.DEFAULT_VARIANTS["branch"])
    p_build.add_argument("--only", choices=["main", "branch"], help="build only one variant")
    p_build.add_argument("--force", action="store_true", help="rebuild even if the commit did not change")

    p_serve = sub.add_parser("serve", help="start the REST control server (and optionally a campaign)")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--start", metavar="CAMPAIGN", help="immediately start/resume this campaign")
    p_serve.add_argument("--plan", default=None,
                         help="plan name (configs/<plan>.toml): required to create a campaign, optional to resume")
    p_serve.add_argument("--stop-at", help="local wall-clock stop time for --start, e.g. 07:30")
    p_serve.add_argument("--aa", action="store_true", default=None,
                         help="new campaign as A/A control: the main build in both slots")
    p_serve.add_argument("--exit-when-done", action="store_true", help="shut the server down when the run ends")

    p_plan = sub.add_parser("plan", help="print the cases a plan expands to (dry run)")
    p_plan.add_argument("plan")

    p_rep = sub.add_parser("report", help="statistics + visual HTML report (safe to run while benchmarking)")
    p_rep.add_argument("campaign", nargs="+", help="campaign name(s)")
    p_rep.add_argument("--metric", choices=["wall", "cycles", "core"], default="wall",
                       help="wall: Python API call wall time (default); cycles: process CPU time (TSC reference "
                            "cycles); core: C++ core time from PGM's benchmark logger (needs core_reps)")
    p_rep.add_argument("--margin", type=float, default=0.02, help="equivalence margin (0.02 = +-2%%)")
    p_rep.add_argument("--keep-noisy", action="store_true", help="do not drop reps flagged as noisy")
    p_rep.add_argument("--watch", type=float, metavar="MIN", help="regenerate every MIN minutes until Ctrl+C")
    p_rep.add_argument("--preliminary", action="store_true",
                       help="descriptive report from 1 trial per case on (report-prelim*.html); per-case verdicts "
                            "still need 3 trials")

    args = parser.parse_args(argv)

    if args.command == "build":
        from pgmbench.build import build_all

        variants = {"main": args.main_ref, "branch": args.branch_ref}
        if args.only:
            variants = {args.only: variants[args.only]}
        build_all(args.repo.resolve(), variants, force=args.force)
    elif args.command == "serve":
        from pgmbench.server import serve

        serve(args.host, args.port, start=args.start, plan=args.plan, stop_at=args.stop_at, aa=args.aa,
              exit_when_done=args.exit_when_done)
    elif args.command == "plan":
        from pgmbench.plan import describe_plan

        describe_plan(args.plan)
    elif args.command == "report":
        from pgmbench.analysis.cli import run_report

        run_report(args.campaign, metric=args.metric, margin=args.margin, keep_noisy=args.keep_noisy,
                   watch=args.watch, preliminary=args.preliminary)


if __name__ == "__main__":
    main()
