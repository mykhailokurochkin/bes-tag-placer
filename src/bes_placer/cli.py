"""Command-line interface for BES Tag Placer."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from bes_placer.ai_strategist import refine_with_ai_strategist
from bes_placer.loader import load_challenge
from bes_placer.solver import solve_baseline, solve_deterministic
from bes_placer.validator import validate_result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bes-placer",
        description="Automated engineering drawing annotation placement (BES AI Challenge)",
    )
    parser.add_argument("input_zip", type=Path, help="Path to input *_snapshot.zip")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output result.json path (default: outputs/<stem>_result.json)",
    )
    parser.add_argument(
        "--mode",
        choices=["baseline", "deterministic", "hybrid"],
        default="deterministic",
        help="Solver mode (default: deterministic)",
    )
    parser.add_argument(
        "--max-ai-clusters",
        type=int,
        default=8,
        help="Max exception clusters sent to LLM strategist in hybrid mode (default: 8)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional path to save validation & metrics JSON report",
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    challenge = load_challenge(args.input_zip)
    t_load = time.perf_counter() - t0

    t1 = time.perf_counter()
    solver_stats: dict = {}
    ai_report_dict: dict | None = None
    if args.mode == "baseline":
        result = solve_baseline(challenge)
    else:
        state = solve_deterministic(challenge)
        if args.mode == "hybrid":
            ai_rep = refine_with_ai_strategist(state, max_clusters=args.max_ai_clusters)
            ai_report_dict = ai_rep.to_dict()
        solver_stats = state.stats
        result = state.to_result()
    t_solve = time.perf_counter() - t1

    t2 = time.perf_counter()
    report = validate_result(challenge, result)
    t_val = time.perf_counter() - t2

    out_path = args.output
    if out_path is None:
        out_dir = Path("outputs")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{args.input_zip.stem}_result.json"
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    out_path.write_text(json.dumps(result.to_json_dict(), indent=2), encoding="utf-8")

    summary = report.summary_dict()
    if solver_stats:
        summary["solver_stats"] = solver_stats
    if ai_report_dict is not None:
        summary["ai_strategist"] = ai_report_dict
    summary["timing_sec"] = {
        "load": round(t_load, 3),
        "solve": round(t_solve, 3),
        "validate": round(t_val, 3),
        "total": round(t_load + t_solve + t_val, 3),
    }
    summary["mode"] = args.mode

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0 if report.is_valid else 2


if __name__ == "__main__":
    raise SystemExit(main())
