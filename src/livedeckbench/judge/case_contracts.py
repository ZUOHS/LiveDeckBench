from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from livedeckbench.case import CaseSpec


CONTRACT_SCHEMA_VERSION = "novapptbench_v12_contract_manifest_v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _clean_parent(value: Mapping[str, Any]) -> dict[str, Any]:
    page = value.get("page")
    if page is None:
        raise ValueError("page scoring parent must have a page")
    template_id = str(value.get("template_id") or "")
    strategy_id = str(value.get("strategy_id") or "")
    selection_id = str(value.get("selection_id") or "")
    if not all((template_id, strategy_id, selection_id)):
        raise ValueError("selection_id, template_id, and strategy_id are required")
    bindings = value.get("bindings") if isinstance(value.get("bindings"), Mapping) else {}
    contract = value.get("contract") if isinstance(value.get("contract"), Mapping) else {}
    origin_contract_id = str(
        bindings.get("origin_contract_id") or value.get("origin_contract_id") or ""
    ).strip()
    cell = "SC" if template_id.startswith("content.") else "DC"
    parent = {
        "selection_id": selection_id,
        "page": int(page),
        "cell": cell,
        "template_id": template_id,
        "strategy_id": strategy_id,
        "severity": str(value.get("severity") or "major"),
        "core": str(value.get("severity") or "") == "critical",
        "localized_label": str(value.get("localized_label") or ""),
        "source_span": str(bindings.get("source_span") or ""),
        "bindings": {
            "target": list(bindings.get("target") or []),
            "trigger": bindings.get("trigger"),
            "response": bindings.get("response"),
            "checkpoints": list(bindings.get("checkpoints") or []),
            "location_candidates": list(bindings.get("location_candidates") or []),
            "action_params": dict(bindings.get("action_params") or {}),
            "expectations": dict(bindings.get("expectations") or {}),
            "evidence_requirements": list(bindings.get("evidence_requirements") or []),
        },
        "contract": {
            "scope": contract.get("scope"),
            "trigger": dict(contract.get("trigger") or {}),
            "carrier": dict(contract.get("carrier") or {}),
            "temporal_pattern": list(contract.get("temporal_pattern") or []),
            "response": dict(contract.get("response") or {}),
            "relation": dict(contract.get("relation") or {}),
            "evidence": dict(contract.get("evidence") or {}),
        },
    }
    if origin_contract_id:
        parent["origin_contract_id"] = origin_contract_id
        parent["bindings"]["origin_contract_id"] = origin_contract_id
    if cell == "DC":
        quantifier = str(bindings.get("unit_quantifier") or contract.get("unit_quantifier") or "")
        minimum = bindings.get("minimum_successes", contract.get("minimum_successes"))
        units = bindings.get("declared_units", contract.get("declared_units"))
        if quantifier not in {"all", "any", "at_least"}:
            raise ValueError(f"{selection_id}: dynamic parent lacks a valid unit_quantifier")
        if isinstance(minimum, bool) or not isinstance(minimum, int):
            raise ValueError(f"{selection_id}: dynamic parent lacks integer minimum_successes")
        if not isinstance(units, list) or not units:
            raise ValueError(f"{selection_id}: dynamic parent lacks declared_units")
        normalized_units = [dict(unit) for unit in units if isinstance(unit, Mapping)]
        if len(normalized_units) != len(units):
            raise ValueError(f"{selection_id}: dynamic parent declared_units must be objects")
        for target in (parent["bindings"], parent["contract"]):
            target["unit_quantifier"] = quantifier
            target["minimum_successes"] = minimum
            target["declared_units"] = normalized_units
    return parent


def compile_contract_manifest(spec: CaseSpec) -> dict[str, Any]:
    selections = spec.selection.get("selections") or []
    parents = [
        _clean_parent(value)
        for value in selections
        if isinstance(value, Mapping) and value.get("page") is not None
    ]
    ids = [value["selection_id"] for value in parents]
    if len(ids) != len(set(ids)):
        raise ValueError("v12 contract manifest contains duplicate selection IDs")
    static = [value for value in parents if value["cell"] == "SC"]
    dynamic = [value for value in parents if value["cell"] == "DC"]
    delivery_checks = [
        {
            "id": str(row.get("id") or ""),
            "selection_id": str(row.get("selection_id") or ""),
            "template_id": str(row.get("template_id") or ""),
            "strategy_id": str(row.get("strategy_id") or ""),
            "text": str(row.get("text") or ""),
            "source_span": str(row.get("source_span") or ""),
        }
        for row in spec.score_checklist.get("delivery_checks") or []
        if isinstance(row, Mapping)
    ]
    expected_pages = set(range(1, spec.page_count + 1))
    static_pages = {value["page"] for value in static}
    dynamic_pages = {value["page"] for value in dynamic}
    if static_pages != expected_pages:
        raise ValueError(f"Static Checklist must cover every page; got {sorted(static_pages)}")
    if not dynamic_pages:
        raise ValueError("leaderboard case must declare at least one dynamic hook page")
    root = spec.root
    input_paths = [
        root / "query.md",
        root / "metadata.json",
        root / "requirements.json",
    ]
    return {
        "schema_version": CONTRACT_SCHEMA_VERSION,
        "case_id": spec.case_id,
        "page_count": spec.page_count,
        "language": spec.metadata.get("language") or spec.metadata.get("lang") or "zh",
        "inputs": [
            {"path": path.name, "sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in input_paths
        ],
        "static_checklist_parents": static,
        "dynamic_checklist_parents": dynamic,
        "delivery_contract": {
            "checks": delivery_checks,
            "dependency_profile": (
                "fully_offline_v1"
                if any(row["id"] == "D2" for row in delivery_checks)
                else "dazzle_deck_skill_v1"
            ),
        },
        "hook_pages": sorted(dynamic_pages),
        "ownership": {
            "SC": "query-specific static fulfillment",
            "DC": "query-specific dynamic fulfillment",
            "SR": "benchmark-wide static quality",
            "DR": "benchmark-wide entry-motion quality",
        },
    }


def contract_manifest_sha256(manifest: Mapping[str, Any]) -> str:
    serialized = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
