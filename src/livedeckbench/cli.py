from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .env import load_local_env
from .paths import DEFAULT_DEFINITIONS_ROOT, DEFAULT_RUN_ROOT
from .workflows.evidence import EvidenceCollectionRequest, run_evidence_collection


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect browser evidence")
    sub = parser.add_subparsers(dest="command", required=True)
    evidence = sub.add_parser("collect-evidence")
    evidence.add_argument("--case", required=True)
    evidence.add_argument("--definitions", default=str(DEFAULT_DEFINITIONS_ROOT))
    evidence.add_argument("--env", default="")
    evidence.add_argument("--models", required=True)
    evidence.add_argument("--run-id", required=True)
    evidence.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))
    evidence.add_argument("--deck", action="append", default=[])
    evidence.add_argument("--probe-role", choices=("all", "entry", "sustained"), default="all")
    evidence.add_argument("--runtime-profile", default="")
    evidence.add_argument("--development-conformance", action="store_true")
    args = parser.parse_args(argv)
    load_local_env(Path(args.env) if args.env else None)
    result = run_evidence_collection(EvidenceCollectionRequest(
        case_root=Path(args.case),
        definitions_root=Path(args.definitions),
        models=tuple(x.strip() for x in args.models.split(",") if x.strip()),
        run_id=args.run_id,
        run_root=Path(args.run_root),
        decks=tuple(args.deck),
        development_conformance=args.development_conformance,
        runtime_profile_config=Path(args.runtime_profile) if args.runtime_profile else None,
        probe_role=args.probe_role,
    ))
    if result.message:
        print(result.message, file=sys.stderr if result.returncode else sys.stdout)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
