from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from PIL import Image, UnidentifiedImageError

DOMAIN_CALL_ID = "SR-DOMAIN"
DOMAIN_ITEMS = (
    "audience_outcome_alignment",
    "scenario_and_register_alignment",
    "deck_wide_coherence",
)
DOMAIN_CONTRACT_VERSION = "novapptbench_sr_domain_contract_v2_prompt_v13"
DOMAIN_EVIDENCE_VERSION = "novapptbench_sr_domain_evidence_v1"
DOMAIN_PROMPT_VERSION = "novapptbench_domain_prompt_v13_bilingual_l2"


class DomainJudgeError(ValueError):
    pass


def _language(value: Any) -> str:
    language = str(value or "").strip().lower()
    if language.startswith("en"):
        return "en"
    if language.startswith("zh") or language in {"cn", "chinese"}:
        return "zh"
    raise DomainJudgeError(f"unsupported Domain Judge language: {value!r}")


def _prompt_root(definitions_root: Path) -> Path:
    candidates = (
        definitions_root.parent / "prompts" / "judge",
        definitions_root.parent.parent / "prompts" / "judge",
    )
    for path in candidates:
        if path.is_dir():
            return path
    raise DomainJudgeError("judge is missing beside the definitions")


def load_domain_prompt(
    *, definitions_root: Path, domain_l2: str, language: str
) -> tuple[str, Path]:
    l2_id = str(domain_l2 or "").strip()
    if not l2_id:
        raise DomainJudgeError("frozen domain_l2 is missing")
    path = _prompt_root(definitions_root) / f"{l2_id}-{_language(language)}.md"
    if not path.is_file():
        raise DomainJudgeError(f"missing Domain Judge prompt: {path}")
    prompt = path.read_text(encoding="utf-8").strip()
    if not prompt or "```" in prompt:
        raise DomainJudgeError(f"Domain Judge prompt must be plain text: {path}")
    return prompt, path


def domain_response_schema() -> dict[str, Any]:
    item_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["id", "score", "evidence", "reason"],
        "properties": {
            "id": {"type": "string", "enum": list(DOMAIN_ITEMS)},
            "score": {"type": "number", "enum": [0, 1]},
            "evidence": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string"},
            },
            "reason": {"type": "string", "minLength": 1},
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["axis", "status", "reason", "items"],
        "properties": {
            "axis": {"type": "string", "enum": ["deck_domain"]},
            "status": {"type": "string", "enum": ["valid", "evaluator_invalid"]},
            "reason": {"type": "string", "minLength": 1},
            "items": {
                "type": "array",
                "maxItems": len(DOMAIN_ITEMS),
                "items": item_schema,
            },
        },
    }


def parse_domain_response(
    raw_response: str, *, allowed_evidence_labels: set[str]
) -> dict[str, Any]:
    try:
        payload = json.loads(raw_response)
    except json.JSONDecodeError as exc:
        raise DomainJudgeError("Domain Judge response must be strict JSON") from exc
    if not isinstance(payload, dict) or set(payload) != {
        "axis",
        "status",
        "reason",
        "items",
    }:
        raise DomainJudgeError("response must contain only axis, status, reason, and items")
    if payload["axis"] != "deck_domain":
        raise DomainJudgeError("axis must be deck_domain")
    status = payload["status"]
    reason = payload["reason"]
    rows = payload["items"]
    if status not in {"valid", "evaluator_invalid"} or not isinstance(reason, str) or not reason.strip():
        raise DomainJudgeError("invalid Domain Judge status or reason")
    if not isinstance(rows, list):
        raise DomainJudgeError("items must be a list")
    if status == "evaluator_invalid":
        if rows:
            raise DomainJudgeError("evaluator_invalid must return an empty items list")
        return {"axis": "deck_domain", "status": status, "reason": reason, "items": []}
    if len(rows) != len(DOMAIN_ITEMS):
        raise DomainJudgeError("valid response must contain exactly three items")
    normalized: list[dict[str, Any]] = []
    for expected_id, row in zip(DOMAIN_ITEMS, rows):
        if not isinstance(row, dict) or set(row) != {"id", "score", "evidence", "reason"}:
            raise DomainJudgeError("each item must contain only id, score, evidence, and reason")
        if row["id"] != expected_id:
            raise DomainJudgeError("items are not in the frozen order")
        score = row["score"]
        if isinstance(score, bool) or not isinstance(score, (int, float)) or float(score) not in {0.0, 1.0}:
            raise DomainJudgeError(f"{expected_id}.score must be numeric 0 or 1")
        evidence = row["evidence"]


        deck_unreachable = not allowed_evidence_labels
        if not isinstance(evidence, list) or not evidence:
            raise DomainJudgeError(f"{expected_id}.evidence must use supplied page labels")
        if not deck_unreachable and any(
            str(label) not in allowed_evidence_labels for label in evidence
        ):
            raise DomainJudgeError(f"{expected_id}.evidence must use supplied page labels")
        if not isinstance(row["reason"], str) or not row["reason"].strip():
            raise DomainJudgeError(f"{expected_id}.reason is required")
        normalized.append(
            {
                "id": expected_id,
                "score": int(score),
                "evidence": [str(label) for label in evidence],
                "reason": row["reason"].strip(),
            }
        )
    return {"axis": "deck_domain", "status": status, "reason": reason.strip(), "items": normalized}


def domain_parent_score(items: list[Mapping[str, Any]]) -> float:
    failed = sum(float(row.get("score", 0)) == 0.0 for row in items)
    return 1.0 if failed == 0 else 0.5 if failed == 1 else 0.0


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _taxonomy_card(
    definitions_root: Path, metadata: Mapping[str, Any]
) -> tuple[dict[str, Any], str]:
    path = definitions_root / "domain-taxonomy.json"
    taxonomy = _read(path)
    l1_id = str(metadata.get("domain_l1") or "").strip()
    l2_id = str(metadata.get("domain_l2") or "").strip()
    l1_rows = [
        row
        for row in taxonomy.get("l1_categories") or []
        if isinstance(row, Mapping) and str(row.get("id") or "") == l1_id
    ]
    if len(l1_rows) != 1:
        raise ValueError(f"domain_l1 {l1_id!r} is not in domain-taxonomy-v1")
    l1 = dict(l1_rows[0])
    l2_rows = [
        row
        for row in l1.get("scenarios") or []
        if isinstance(row, Mapping) and str(row.get("id") or "") == l2_id
    ]
    if len(l2_rows) != 1:
        raise ValueError(f"domain_l2 {l2_id!r} is not under {l1_id!r}")
    l2 = dict(l2_rows[0])
    return (
        {
            "taxonomy_version": taxonomy.get("schema_version"),
            "classification_rule": taxonomy.get("classification_rule"),
            "l1": {
                key: l1.get(key)
                for key in (
                    "id",
                    "name_zh",
                    "name_en",
                    "audience_outcome_test",
                )
            },
            "l2": {
                key: l2.get(key)
                for key in (
                    "id",
                    "name_zh",
                    "name_en",
                    "speaker_to_audience",
                    "setting",
                    "register",
                    "disjoint_rule",
                )
            },
        },
        _sha256(path),
    )


def domain_contract(
    *, query: str, metadata: Mapping[str, Any], definitions_root: Path
) -> dict[str, Any]:
    card, taxonomy_sha256 = _taxonomy_card(definitions_root, metadata)
    language = _language(metadata.get("language") or metadata.get("lang") or "zh")
    domain_l2 = str(metadata.get("domain_l2") or "").strip()
    prompt, prompt_path = load_domain_prompt(
        definitions_root=definitions_root,
        domain_l2=domain_l2,
        language=language,
    )
    return {
        "contract_version": DOMAIN_CONTRACT_VERSION,
        "group_id": DOMAIN_CALL_ID,
        "label": "整册意图与场景适配",
        "language": language,
        "judge_prompt_version": DOMAIN_PROMPT_VERSION,
        "judge_prompt": prompt,
        "judge_prompt_file": prompt_path.name,
        "judge_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "query": query,
        "frozen_domain": {
            key: metadata.get(key)
            for key in ("domain_l1", "domain_l1_name", "domain_l2", "domain_l2_name")
        },
        "taxonomy_card": card,
        "taxonomy_sha256": taxonomy_sha256,
        "children": [
            {"id": item_id, "score_scale": [0, 1]} for item_id in DOMAIN_ITEMS
        ],
        "parent_rule": "0/1/2+ failed children -> 1/0.5/0",
        "ownership_exclusions": [
            "page_content_anchors",
            "factual_accuracy",
            "layout_aesthetics",
            "animation",
            "interaction",
            "delivery",
        ],
    }


def _page_heading(entry: Mapping[str, Any]) -> str:
    layout = entry.get("layout_snapshot")
    if not isinstance(layout, Mapping):
        return ""
    for row in layout.get("elements") or []:
        if (
            isinstance(row, Mapping)
            and str(row.get("text_role") or "") == "heading"
            and str(row.get("text") or "").strip()
        ):
            return str(row["text"]).strip()
    return ""


def project_domain_evidence(
    *,
    query: str,
    metadata: Mapping[str, Any],
    page_count: int,
    definitions_root: Path,
    model_dir: Path,
    runtime_profile_id: str,
) -> dict[str, Any]:
    try:
        contract = domain_contract(
            query=query, metadata=metadata, definitions_root=definitions_root
        )
    except (FileNotFoundError, ValueError) as exc:
        return {
            "state": "evaluator_invalid",
            "invalid_reasons": [
                {"code": "invalid_domain_taxonomy", "detail": str(exc)}
            ],
            "evidence": {},
            "media": [],
        }

    state_path = model_dir / "probes" / "state_evidence_manifest.json"
    entry_path = model_dir / "probes" / "entry_reveal_trace.json"
    deck_path = model_dir / "deck.html"
    if not all(path.is_file() for path in (state_path, entry_path, deck_path)):
        missing = [
            str(path.relative_to(model_dir))
            for path in (state_path, entry_path, deck_path)
            if not path.is_file()
        ]
        return {
            "state": "evaluator_invalid",
            "invalid_reasons": [
                {"code": "domain_evidence_missing", "missing": missing}
            ],
            "evidence": {},
            "media": [],
        }

    state = _read(state_path)
    entry = _read(entry_path)
    continuous_path = model_dir / "probes" / "continuous_trace.json"
    continuous = _read(continuous_path) if continuous_path.is_file() else {"pages": {}}
    navigation_path = model_dir / "probes" / "navigation.json"
    navigation = _read(navigation_path) if navigation_path.is_file() else {"pages": []}
    navigation_rows = [
        row
        for row in navigation.get("pages") or []
        if isinstance(row, Mapping)
    ]
    deck_sha256 = _sha256(deck_path)
    invalid: list[dict[str, Any]] = []
    if str(state.get("deck_sha256") or "") != deck_sha256:
        invalid.append({"code": "domain_deck_sha_mismatch"})
    pages: list[dict[str, Any]] = []
    media: list[dict[str, Any]] = []
    for page in range(1, page_count + 1):
        state_page = (state.get("pages") or {}).get(str(page))
        entry_page = (entry.get("pages") or {}).get(str(page))
        if not isinstance(state_page, Mapping) or not isinstance(entry_page, Mapping):
            if navigation.get("pages") == []:
                pages.append({
                    "page": page, "attachment_label": None,
                    "evidence_available": False,
                    "capture_source": "degraded_capture_missing_page",
                    "page_identity": {"expected_page": page, "observed_page": None, "matches": None},
                })
            else:
                invalid.append({"code": "domain_page_missing", "page": page})
            continue
        baseline = state_page.get("baseline")
        baseline = baseline if isinstance(baseline, Mapping) else {}
        image = baseline.get("media")
        image = image if isinstance(image, Mapping) else {}
        relative = str(image.get("file") or "")
        image_path = (model_dir / relative).resolve()
        try:
            image_path.relative_to(model_dir.resolve())
        except ValueError:
            invalid.append({"code": "domain_media_outside_artifact", "page": page})
            continue
        nav = entry_page.get("nav")
        nav = nav if isinstance(nav, Mapping) else {}
        identity = nav.get("formal_media_page_identity")
        identity = identity if isinstance(identity, Mapping) else {}
        matching_frames = [
            row
            for row in entry_page.get("frames") or []
            if isinstance(row, Mapping)
            and Path(str(row.get("screenshot") or "")).name == image_path.name
        ]
        frame = matching_frames[-1] if matching_frames else {}
        identity_ok = (
            identity.get("matches") is True
            and int(identity.get("expected_page") or 0) == page
            and int(identity.get("observed_page") or 0) == page
            and frame.get("page_identity_matches") is True
            and int(frame.get("expected_page") or 0) == page
            and int(frame.get("observed_page") or 0) == page
        )
        fallback_used = False
        continuous_page = (continuous.get("pages") or {}).get(str(page))
        continuous_page = continuous_page if isinstance(continuous_page, Mapping) else {}
        continuous_video = continuous_page.get("temporal_video")
        continuous_video = continuous_video if isinstance(continuous_video, Mapping) else {}
        continuous_keyframes = [
            row
            for row in continuous_video.get("keyframes") or []
            if isinstance(row, Mapping) and row.get("file")
        ]
        if not identity_ok and (
            continuous_page.get("evidence_valid") is True
            and continuous_video.get("available") is True
            and continuous_video.get("page_identity_matches") is True
            and continuous_keyframes
        ):
            relative = f"screenshots/{continuous_keyframes[-1]['file']}"
            image_path = (model_dir / relative).resolve()
            fallback_used = True
            identity_ok = True
        navigation_row = next(
            (row for row in navigation_rows if row.get("target_page") == page),
            {},
        )
        if not navigation_rows and nav.get("target_page") == page:
            navigation_row = nav
        formal_identity = navigation_row.get("formal_media_page_identity")
        formal_identity = formal_identity if isinstance(formal_identity, Mapping) else {}
        navigation_failed = (
            not identity_ok
            and navigation_row.get("evidence_page_verified") is False
            and formal_identity.get("matches") is False
        )
        if not identity_ok and not navigation_failed:
            invalid.append({"code": "domain_page_identity_mismatch", "page": page})
            continue
        if navigation_failed and (not relative or not image_path.is_file()):
            pages.append(
                {
                    "page": page,
                    "title": "",
                    "visible_text_digest": "",
                    "visible_text_sha256": hashlib.sha256(b"").hexdigest(),
                    "attachment_label": None,
                    "image_sha256": None,
                    "page_identity": {
                        "expected_page": page,
                        "observed_page": formal_identity.get("observed_page"),
                        "matches": False,
                    },
                    "capture_source": "model_navigation_failed_no_target_surface",
                }
            )
            continue
        if not fallback_used and not navigation_failed and (
            baseline.get("status") != "reached"
            or not image_path.is_file()
        ):
            invalid.append({"code": "domain_settled_state_invalid", "page": page})
            continue
        actual_sha = _sha256(image_path)
        if not fallback_used and str(image.get("sha256") or "") != actual_sha:
            invalid.append({"code": "domain_media_sha_mismatch", "page": page})
            continue
        try:
            with Image.open(image_path) as decoded:
                width, height = decoded.size
        except (OSError, UnidentifiedImageError):
            invalid.append({"code": "domain_media_decode_failed", "page": page})
            continue
        if (width, height) != (1280, 720):
            invalid.append({"code": "domain_media_viewport_mismatch", "page": page})
            continue
        label = f"page-{page:02d}-settled"
        visible_text = str(
            baseline.get("visible_text")
            or entry_page.get("final_visible_text")
            or ""
        )
        pages.append(
            {
                "page": page,
                "title": "" if fallback_used or navigation_failed else _page_heading(entry_page),
                "visible_text_digest": visible_text,
                "visible_text_sha256": hashlib.sha256(
                    visible_text.encode("utf-8")
                ).hexdigest(),
                "attachment_label": label,
                "image_sha256": actual_sha,
                "page_identity": {
                    "expected_page": page,
                    "observed_page": formal_identity.get("observed_page")
                    if navigation_failed
                    else page,
                    "matches": not navigation_failed,
                },
                "capture_source": (
                    "requested_page_full_surface_fallback"
                    if fallback_used
                    else "model_navigation_failed_observed_surface"
                    if navigation_failed
                    else "settled_state_baseline"
                ),
                "runtime_diagnostics": {
                    "runtime_valid": baseline.get("runtime_valid"),
                    "runtime_errors": baseline.get("runtime_errors"),
                },
            }
        )
        media.append(
            {
                "kind": "image",
                "label": label,
                "path": relative,
                "sha256": actual_sha,
            }
        )

    if invalid or len(pages) != page_count:
        return {
            "state": "evaluator_invalid",
            "invalid_reasons": invalid
            or [{"code": "domain_page_count_mismatch"}],
            "evidence": {"contract": contract, "pages": pages},
            "media": media,
        }
    return {
        "state": "scoreable",
        "invalid_reasons": [],
        "evidence": {
            "schema_version": DOMAIN_EVIDENCE_VERSION,
            "deck_sha256": deck_sha256,
            "runtime_profile_id": runtime_profile_id,
            "query": query,
            "frozen_domain": contract["frozen_domain"],
            "taxonomy_card": contract["taxonomy_card"],
            "taxonomy_sha256": contract["taxonomy_sha256"],
            "pages": pages,
            "media_policy": (
                "ordered settled 1280x720 full-page screenshots only; "
                "no video or interaction states"
            ),
        },
        "media": media,
    }


def domain_judge_instruction(contract: Mapping[str, Any]) -> str:
    prompt = str(contract.get("judge_prompt") or "").strip()
    if not prompt:
        raise DomainJudgeError("frozen Domain Judge prompt is missing from the contract")
    return prompt
