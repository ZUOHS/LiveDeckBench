#!/usr/bin/env python3


from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.environ.get("NOVAPPT_BENCH_ROOT") or os.path.abspath(os.path.join(_HERE, "..", ".."))
CASES = os.environ.get("NOVAPPT_CASES_ROOT") or os.path.join(REPO_ROOT, "cases")


def load_case(qid: str):
    query_path = os.path.join(CASES, qid, "query.md")
    meta = os.path.join(CASES, qid, "metadata.json")
    if not os.path.exists(query_path):
        return None
    with open(query_path, encoding="utf-8") as fh:
        text = fh.read()
    header, separator, body = text.partition("\n")
    if header.strip() != f"# {qid} Query" or not separator:
        raise ValueError(f"Invalid query header: {query_path}")
    q = body.strip()
    if not q:
        return None
    n_pages = ""
    if os.path.exists(meta):
        n_pages = json.load(open(meta, encoding="utf-8")).get("page_count", "") or ""
    return q, n_pages


def rel(p: str) -> str:
    return os.path.relpath(p, REPO_ROOT)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True, help="model tag; sample dirs group under it")
    ap.add_argument("--gen-root", default="", help="where sample dirs live (default runs-gen/<model_key>)")
    ap.add_argument("--lang", choices=["zh", "en", "all"], default="all")
    ap.add_argument("--out", default="", help="manifest csv path (default <gen_root>/manifest.csv)")
    ap.add_argument("--case-order", default="", help="JSON config with case_ids in the benchmark's input order")
    args = ap.parse_args()

    gen_root = args.gen_root or os.path.join(REPO_ROOT, "runs-gen", args.model_key)
    out_csv = args.out or os.path.join(gen_root, "manifest.csv")

    qids = sorted(os.path.basename(p) for p in glob.glob(f"{CASES}/qbv3_*") if os.path.isdir(p))
    if args.case_order:
        with open(args.case_order, encoding="utf-8") as fh:
            ordered = json.load(fh)["case_ids"]
        if len(ordered) != len(set(ordered)) or set(ordered) != set(qids):
            raise SystemExit("case-order must contain every canonical case exactly once")
        qids = ordered
    if args.lang != "all":
        qids = [q for q in qids if f"_{args.lang}_" in q]
    if not qids:
        print(f"FATAL: no cases under {CASES}", file=sys.stderr)
        return 1

    os.makedirs(gen_root, exist_ok=True)
    rows, missing = [], []
    for i, qid in enumerate(qids, 1):
        c = load_case(qid)
        if c is None:
            missing.append(qid)
            continue
        query, n_pages = c
        sample_dir = os.path.join(gen_root, f"{i:02d}_{qid}")
        os.makedirs(sample_dir, exist_ok=True)
        prompt_path = os.path.join(sample_dir, "prompt.txt")
        with open(prompt_path, "w", encoding="utf-8") as fh:
            fh.write(query)
        rows.append({
            "sample_dir": rel(sample_dir),
            "expected_deck_path": rel(os.path.join(sample_dir, "deck.html")),
            "local_prompt_path": rel(prompt_path),
            "n_pages": n_pages,
            "id": qid,
            "rank_total": i,
        })

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["sample_dir", "expected_deck_path",
                                           "local_prompt_path", "n_pages", "id", "rank_total"])
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {len(rows)} cases ({args.lang}) -> {out_csv}")
    print(f"  sample dirs + prompt.txt under: {gen_root}")
    if missing:
        print(f"  skipped (no query): {missing}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
