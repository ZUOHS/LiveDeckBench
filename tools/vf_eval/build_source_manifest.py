#!/usr/bin/env python3


from __future__ import annotations

import glob
import hashlib
import json
import os
import sys


_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.environ.get("NOVAPPT_BENCH_ROOT") or os.path.abspath(os.path.join(_HERE, "..", ".."))
CASES = os.environ.get("NOVAPPT_CASES_ROOT") or os.path.join(REPO_ROOT, "cases")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_80() -> set[str]:
    return {os.path.basename(p) for p in glob.glob(f"{CASES}/qbv3_*") if os.path.isdir(p)}


def find_decks(run_dir: str) -> dict[str, str]:

    found: dict[str, str] = {}
    patterns = (
        f"{run_dir}/*/output/deck.html",
        f"{run_dir}/*/deck.html",
        f"{run_dir}/samples/*/deck.html",
        f"{run_dir}/*/samples/*/deck.html",
    )
    for pat in patterns:
        for p in glob.glob(pat):
            if "/trash/" in p or "/.home/" in p:
                continue
            parts = p.split("/")
            qid = next((x for x in parts if x.startswith("qbv3_")), None)
            if not qid:
                qid = parts[-3] if parts[-2] == "output" else parts[-2]

            if "qbv3_" in qid:
                qid = "qbv3_" + qid.split("qbv3_", 1)[1]
            if qid.endswith("_noskill"):
                continue
            if os.path.getsize(p) > 0:
                found.setdefault(qid, p)
    return found


def main() -> int:
    if len(sys.argv) != 4:
        print("Usage: build_source_manifest.py RUN_DIR MODEL_ID OUTPUT_JSON")
        return 1
    run_dir, model_id, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    canon = canonical_80()
    if not canon:
        print(f"FATAL: no canonical cases under {CASES} (is cases/ populated?)", file=sys.stderr)
        return 1
    decks = find_decks(run_dir)

    artifacts, skipped_not_in_80, missing_anchor = [], [], []
    for qid, deck in sorted(decks.items()):
        if qid not in canon:
            skipped_not_in_80.append(qid)
            continue
        cr = f"{CASES}/{qid}"
        if not os.path.exists(f"{cr}/evaluation-plan.json"):
            missing_anchor.append(qid)
            continue
        real = os.path.realpath(deck)
        artifacts.append({
            "artifact_id": f"{qid}--{model_id}",
            "case_id": qid,
            "model_id": model_id,
            "case_root": cr,
            "deck_path": real,
            "deck_sha256": sha256_file(real),
        })

    manifest = {
        "schema_version": "noskill_source_manifest_v1",
        "state": "frozen",
        "artifact_count": len(artifacts),
        "source": {"origin": os.path.abspath(run_dir), "model_id": model_id},
        "artifacts": artifacts,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    print(f"{model_id}: {len(decks)} decks found, {len(artifacts)} in-80 with anchor -> {out_path}")
    if skipped_not_in_80:
        print(f"  skipped (qid NOT in canonical 80): {skipped_not_in_80}", file=sys.stderr)
    if missing_anchor:
        print(f"  skipped (no anchor in cases): {missing_anchor}", file=sys.stderr)
    return 0 if len(artifacts) == len(canon) else 2


if __name__ == "__main__":
    raise SystemExit(main())
