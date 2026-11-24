from __future__ import annotations

import argparse
import json
from typing import List

from .route import route_atomic_rows


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.filter_cmd == "route":
        result = route_atomic_rows(args)
    elif args.filter_cmd == "judge":
        from .judge import judge_routed_rows

        result = judge_routed_rows(args)
    elif args.filter_cmd == "delta-score":
        from .delta_score import score_delta_rows

        result = score_delta_rows(args)
    elif args.filter_cmd == "select":
        from .select import select_scored_rows

        result = select_scored_rows(args)
    else:
        parser.error(f"unknown filter command: {args.filter_cmd}")
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="edit-miner filter-atomic")
    sub = parser.add_subparsers(dest="filter_cmd", required=True)

    route = sub.add_parser("route", help="Route atomic rows by build counterfactual status.")
    route.add_argument("--input", required=True, help="Input JSONL or directory containing source JSONLs.")
    route.add_argument("--output-dir", required=True)
    route.add_argument("--limit", type=int, default=None)
    route.add_argument(
        "--build-command",
        default=None,
        help=(
            "Shell command run on materialized before/after project files after build preflight. "
            "Package-manager commands are skipped for incomplete projects and routed to LLM judge."
        ),
    )
    route.add_argument("--build-timeout-s", type=float, default=600)
    route.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of atomic rows to route/build in parallel. Output order is preserved.",
    )
    route.add_argument(
        "--include-source-row",
        action="store_true",
        help="Write the original source row into routed.jsonl. Disabled by default because rows are large.",
    )
    route.add_argument(
        "--include-file-snapshots",
        action="store_true",
        help="Write full before/after project file snapshots into routed.jsonl.",
    )
    route.add_argument(
        "--omit-source-row",
        action="store_true",
        help=argparse.SUPPRESS,
    )

    judge = sub.add_parser("judge", help="Judge routed rows with dimension labels and scores.")
    judge.add_argument("--routed", required=True)
    judge.add_argument("--output-dir", required=True)
    judge.add_argument("--llm-config", default="configs/query.webdev.yaml")
    judge.add_argument("--model", default=None)
    judge.add_argument("--workers", type=int, default=1)
    judge.add_argument("--max-retries", type=int, default=2)
    judge.add_argument("--mock-judge", action="store_true")
    judge.add_argument("--include-low-priority", action="store_true")
    judge.add_argument("--limit", type=int, default=None)
    judge.add_argument("--max-payload-chars", type=int, default=60000)
    judge.add_argument("--max-field-chars", type=int, default=12000)

    delta = sub.add_parser("delta-score", help="Merge base/teacher losses and compute delta scores.")
    delta.add_argument("--kept", required=True)
    delta.add_argument("--output", required=True)
    delta.add_argument("--base-loss", default=None)
    delta.add_argument("--teacher-loss", default=None)
    delta.add_argument("--request-output", default=None)

    select = sub.add_parser("select", help="Select scored rows within token budget.")
    select.add_argument("--scored", required=True)
    select.add_argument("--output", required=True)
    select.add_argument("--max-token-proxy", type=int, required=True)
    select.add_argument("--cluster-cap", type=int, default=3)
    select.add_argument("--d3-weight", type=float, default=0.8)
    select.add_argument("--d2-complete-weight", type=float, default=1.2)
    select.add_argument("--d2-incomplete-weight", type=float, default=0.9)
    select.add_argument("--include-low-priority", action="store_true")
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
