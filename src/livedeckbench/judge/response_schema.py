from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

V12_SCHEMA_VERSION = "novapptbench_v23_binary_items_python_parent_response_v1"

STATIC_CHECKLIST = "static_checklist"
DYNAMIC_CHECKLIST = "dynamic_checklist"
STATIC_RUBRIC = "static_rubric"
DYNAMIC_RUBRIC = "dynamic_rubric"
CALL_TYPES = frozenset({STATIC_CHECKLIST, DYNAMIC_CHECKLIST, STATIC_RUBRIC, DYNAMIC_RUBRIC})

STATIC_VERDICTS = frozenset({"fail", "pass"})
DYNAMIC_VERDICTS = STATIC_VERDICTS
DC_ROLE_IDS = (
    "trigger_action",
    "target_state",
    "semantic_response",
    "completeness_synchronization",
)
DC_ROLE_SCORES = frozenset({0.0, 1.0})
EVALUATION_STATES = frozenset({"verified", "invalid", "needs_recollect"})
UNIT_QUANTIFIERS = frozenset({"all", "any", "at_least"})
UNIT_VERDICTS = frozenset({"fail", "pass", "not_evaluated"})
VISUAL_CHANGE_VERDICTS = frozenset({"yes", "no", "uncertain"})
DECLARED_RESPONSE_MATCHES = frozenset({"yes", "no", "uncertain"})

HARD_ISSUE_TYPES = frozenset(
    {
        "overflow_out_of_bounds",
        "text_clipped_truncated",
        "element_overlap_occlusion",
        "blank_or_broken_page",
        "layout_collapse",
        "low_readability_contrast",
        "glyph_or_font_rendering_failure",
        "main_visual_misplaced",
    }
)
SOFT_ISSUE_TYPES = frozenset(
    {
        "whitespace_imbalance",
        "misalignment",
        "weird_proportion",
        "weak_hierarchy",
        "unfinished_visual_expression",
    }
)
ISSUE_TYPES = frozenset({"none", *HARD_ISSUE_TYPES, *SOFT_ISSUE_TYPES})
SEVERITIES = frozenset({"none", "minor", "major", "critical", "ambiguous"})

_NA_SENTINELS = frozenset({"NA", "N/A", "NOT APPLICABLE", "NOT_APPLICABLE"})
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")


class V12SchemaError(ValueError):
    pass


class _DuplicateJSONKey(ValueError):
    pass


def normalize_language(language: str) -> str:
    value = str(language or "").strip().lower().replace("_", "-")
    if value == "zh" or value.startswith("zh-"):
        return "zh"
    if value == "en" or value.startswith("en-"):
        return "en"
    raise V12SchemaError(f"unsupported judge language: {language!r}")


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise _DuplicateJSONKey(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _reject_na(value: Any, path: str = "response") -> None:
    if isinstance(value, str) and value.strip().upper() in _NA_SENTINELS:
        raise V12SchemaError(f"{path} uses a forbidden NA sentinel")
    if isinstance(value, Mapping):
        for key, child in value.items():
            _reject_na(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_na(child, f"{path}[{index}]")


def _require_object(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise V12SchemaError(f"{path} must be an object")
    return value


def _require_exact_fields(value: Mapping[str, Any], expected: set[str], path: str) -> None:
    actual = set(value)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise V12SchemaError(f"{path} fields mismatch: missing={missing}, extra={extra}")


def _require_enum(value: Any, allowed: frozenset[str], path: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise V12SchemaError(f"{path} must be one of {sorted(allowed)}, got {value!r}")
    return value


def _require_nonempty_string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise V12SchemaError(f"{path} must be a non-empty string")
    return value


def _require_dc_role_score(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise V12SchemaError(f"{path} must be one of {sorted(DC_ROLE_SCORES)}")
    score = float(value)
    if score not in DC_ROLE_SCORES:
        raise V12SchemaError(f"{path} must be one of {sorted(DC_ROLE_SCORES)}")
    return score


def _require_string_list(value: Any, path: str, *, nonempty: bool = False) -> list[str]:
    if not isinstance(value, list):
        raise V12SchemaError(f"{path} must be an array")
    if nonempty and not value:
        raise V12SchemaError(f"{path} must not be empty")
    for index, item in enumerate(value):
        _require_nonempty_string(item, f"{path}[{index}]")
    return value


def _require_reason(value: Mapping[str, Any], language: str, path: str) -> None:
    field = "reason_zh" if language == "zh" else "reason_en"
    reason = _require_nonempty_string(value[field], f"{path}.{field}")
    if language == "zh" and not _CJK_RE.search(reason):
        raise V12SchemaError(f"{path}.{field} must contain a Chinese-language reason")
    if language == "en" and (not _ASCII_LETTER_RE.search(reason) or _CJK_RE.search(reason)):
        raise V12SchemaError(f"{path}.{field} must contain an English-language reason")


def _expected_ids(expected_item_ids: Sequence[str] | str) -> list[str]:
    values = [expected_item_ids] if isinstance(expected_item_ids, str) else list(expected_item_ids)
    if not values or any(not isinstance(item, str) or not item.strip() for item in values):
        raise V12SchemaError("expected_item_ids must contain non-empty strings")
    if len(values) != len(set(values)):
        raise V12SchemaError("expected_item_ids contains duplicates")
    return values


def _expected_unit_contract(
    response: Mapping[str, Any],
    *,
    expected_unit_ids: Sequence[str] | str | None,
    unit_quantifier: str | None,
    minimum_successes: int | None,
) -> tuple[list[str], str, int]:
    if expected_unit_ids is None:
        raise V12SchemaError(
            "dynamic checklist validation requires expected_unit_ids from the compiled contract"
        )
    unit_ids = _expected_ids(expected_unit_ids)
    if len(unit_ids) != len(set(unit_ids)):
        raise V12SchemaError("expected_unit_ids contains duplicates")

    if unit_quantifier is None:
        raise V12SchemaError(
            "dynamic checklist validation requires unit_quantifier from the compiled contract"
        )
    expected_quantifier = unit_quantifier
    quantifier = _require_enum(
        expected_quantifier,
        UNIT_QUANTIFIERS,
        "expected unit_quantifier",
    )
    if minimum_successes is None:
        raise V12SchemaError(
            "dynamic checklist validation requires minimum_successes from the compiled contract"
        )
    expected_minimum = minimum_successes
    if isinstance(expected_minimum, bool) or not isinstance(expected_minimum, int):
        raise V12SchemaError("expected minimum_successes must be an integer")
    minimum = int(expected_minimum)
    canonical = len(unit_ids) if quantifier == "all" else 1
    if quantifier in {"all", "any"} and minimum != canonical:
        raise V12SchemaError(f"{quantifier} requires minimum_successes={canonical}")
    if quantifier == "at_least" and not 1 <= minimum <= len(unit_ids):
        raise V12SchemaError(
            "at_least minimum_successes must be within the declared unit count"
        )
    return unit_ids, quantifier, minimum


def _validate_item_set(items: Any, expected_ids: list[str]) -> list[Mapping[str, Any]]:
    if not isinstance(items, list):
        raise V12SchemaError("response.items must be an array")
    rows = [_require_object(item, f"response.items[{index}]") for index, item in enumerate(items)]
    item_ids = [item.get("id") for item in rows]
    if any(not isinstance(item_id, str) or not item_id for item_id in item_ids):
        raise V12SchemaError("every response item requires a non-empty string id")
    if len(item_ids) != len(set(item_ids)):
        raise V12SchemaError("response.items contains duplicate item ids")
    missing = sorted(set(expected_ids) - set(item_ids))
    extra = sorted(set(item_ids) - set(expected_ids))
    if missing or extra:
        raise V12SchemaError(f"response item ids mismatch: missing={missing}, extra={extra}")
    return rows


def _validate_checklist(
    response: Mapping[str, Any],
    *,
    call_type: str,
    language: str,
    expected_ids: list[str],
    expected_unit_ids: Sequence[str] | str | None = None,
    unit_quantifier: str | None = None,
    minimum_successes: int | None = None,
) -> None:
    if len(expected_ids) != 1:
        raise V12SchemaError(f"{call_type} requires exactly one expected item id")
    reason_field = "reason_zh" if language == "zh" else "reason_en"
    common = {"evaluation_state", "item_id", reason_field, "evidence_refs"}
    if call_type == STATIC_CHECKLIST:
        expected_fields = common | {"verdict", "missing_or_wrong_requirements"}
    else:
        expected_fields = common | {
            "trigger_mode",
            "visual_state_comparison",
            "roles",
            "side_effects",
            "unit_quantifier",
            "minimum_successes",
            "declared_unit_ids",
            "unit_verdicts",
            "quantifier_satisfied",
        }
    _require_exact_fields(response, expected_fields, "response")
    state = _require_enum(response["evaluation_state"], EVALUATION_STATES, "response.evaluation_state")
    item_id = _require_nonempty_string(response["item_id"], "response.item_id")
    if item_id != expected_ids[0]:
        raise V12SchemaError(f"response.item_id must equal {expected_ids[0]!r}")
    _require_reason(response, language, "response")
    _require_string_list(response["evidence_refs"], "response.evidence_refs", nonempty=True)

    if call_type == STATIC_CHECKLIST:
        verdict = _require_enum(response["verdict"], STATIC_VERDICTS, "response.verdict")
        failures = _require_string_list(
            response["missing_or_wrong_requirements"], "response.missing_or_wrong_requirements"
        )
        if state == "verified" and verdict == "pass" and failures:
            raise V12SchemaError("a passing static checklist item cannot list missing requirements")
        if state == "verified" and verdict == "fail" and not failures:
            raise V12SchemaError("a failing static checklist item must list a missing or wrong requirement")
        return

    trigger = _require_enum(
        response["trigger_mode"],
        frozenset({"failed", "alternate", "declared"}),
        "response.trigger_mode",
    )
    comparison = _require_object(
        response["visual_state_comparison"],
        "response.visual_state_comparison",
    )
    _require_exact_fields(
        comparison,
        {
            "before_state",
            "after_state",
            "material_target_change",
            "matches_declared_response",
            "evidence_refs",
        },
        "response.visual_state_comparison",
    )
    _require_nonempty_string(
        comparison["before_state"],
        "response.visual_state_comparison.before_state",
    )
    _require_nonempty_string(
        comparison["after_state"],
        "response.visual_state_comparison.after_state",
    )
    _require_enum(
        comparison["material_target_change"],
        VISUAL_CHANGE_VERDICTS,
        "response.visual_state_comparison.material_target_change",
    )
    _require_enum(
        comparison["matches_declared_response"],
        DECLARED_RESPONSE_MATCHES,
        "response.visual_state_comparison.matches_declared_response",
    )
    _require_string_list(
        comparison["evidence_refs"],
        "response.visual_state_comparison.evidence_refs",
        nonempty=True,
    )
    rows = _validate_item_set(response["roles"], list(DC_ROLE_IDS))
    role_scores: dict[str, float] = {}
    for index, row in enumerate(rows):
        path = f"response.roles[{index}]"
        _require_exact_fields(row, {"id", "score_0_to_1", reason_field, "evidence_refs"}, path)
        role_scores[str(row["id"])] = _require_dc_role_score(
            row["score_0_to_1"], f"{path}.score_0_to_1"
        )
        _require_reason(row, language, path)
        _require_string_list(row["evidence_refs"], f"{path}.evidence_refs", nonempty=True)
    _require_string_list(response["side_effects"], "response.side_effects")
    required_unit_ids, expected_quantifier, expected_minimum = _expected_unit_contract(
        response,
        expected_unit_ids=expected_unit_ids,
        unit_quantifier=unit_quantifier,
        minimum_successes=minimum_successes,
    )
    actual_quantifier = _require_enum(
        response["unit_quantifier"], UNIT_QUANTIFIERS, "response.unit_quantifier"
    )
    if actual_quantifier != expected_quantifier:
        raise V12SchemaError(
            f"response.unit_quantifier must equal {expected_quantifier!r}"
        )
    declared_unit_ids = _require_string_list(
        response["declared_unit_ids"], "response.declared_unit_ids", nonempty=True
    )
    if declared_unit_ids != required_unit_ids:
        missing = sorted(set(required_unit_ids) - set(declared_unit_ids))
        extra = sorted(set(declared_unit_ids) - set(required_unit_ids))
        raise V12SchemaError(
            "response.declared_unit_ids mismatch: "
            f"missing={missing}, extra={extra}, order_matches={declared_unit_ids == required_unit_ids}"
        )
    actual_minimum = response["minimum_successes"]
    if isinstance(actual_minimum, bool) or not isinstance(actual_minimum, int):
        raise V12SchemaError("response.minimum_successes must be an integer")
    if actual_minimum != expected_minimum:
        raise V12SchemaError(
            f"response.minimum_successes must equal {expected_minimum}"
        )
    unit_rows = _validate_item_set(response["unit_verdicts"], required_unit_ids)
    pass_count = 0
    for index, row in enumerate(unit_rows):
        path = f"response.unit_verdicts[{index}]"
        _require_exact_fields(
            row,
            {"id", "verdict", reason_field, "evidence_refs"},
            path,
        )
        verdict = _require_enum(row["verdict"], UNIT_VERDICTS, f"{path}.verdict")
        if verdict == "pass":
            pass_count += 1
        _require_reason(row, language, path)
        _require_string_list(row["evidence_refs"], f"{path}.evidence_refs", nonempty=True)
    quantifier_satisfied = response["quantifier_satisfied"]
    if not isinstance(quantifier_satisfied, bool):
        raise V12SchemaError("response.quantifier_satisfied must be a boolean")
    computed_satisfied = pass_count >= expected_minimum
    if state == "verified" and quantifier_satisfied is not computed_satisfied:
        raise V12SchemaError(
            "response.quantifier_satisfied disagrees with the required unit verdicts"
        )
    if state == "verified" and any(
        row["verdict"] == "not_evaluated" for row in unit_rows
    ):
        if actual_quantifier == "all" or not computed_satisfied:
            raise V12SchemaError(
                "verified not_evaluated units require a satisfied any/at_least contract"
            )
    if state == "verified" and trigger == "failed" and role_scores["trigger_action"] != 0.0:
        raise V12SchemaError("failed trigger requires trigger_action=0")
    if state == "verified" and trigger == "alternate" and role_scores["trigger_action"] != 0.0:
        raise V12SchemaError("alternate trigger requires trigger_action=0")


def _validate_rubric(
    response: Mapping[str, Any], *, call_type: str, language: str, expected_ids: list[str]
) -> None:
    _require_exact_fields(response, {"evaluation_state", "items"}, "response")
    state = _require_enum(response["evaluation_state"], EVALUATION_STATES, "response.evaluation_state")
    rows = _validate_item_set(response["items"], expected_ids)
    reason_field = "reason_zh" if language == "zh" else "reason_en"

    for index, row in enumerate(rows):
        path = f"response.items[{index}]"
        if call_type == STATIC_RUBRIC:
            _require_exact_fields(
                row, {"id", "verdict", reason_field, "issue_type", "severity", "evidence_refs"}, path
            )
            verdict = _require_enum(row["verdict"], STATIC_VERDICTS, f"{path}.verdict")
            issue_type = _require_enum(row["issue_type"], ISSUE_TYPES, f"{path}.issue_type")
            severity = _require_enum(row["severity"], SEVERITIES, f"{path}.severity")
            if state == "verified" and verdict == "pass":
                valid_pass = (issue_type == "none" and severity == "none") or (
                    issue_type != "none" and severity == "minor"
                )
                if not valid_pass:
                    raise V12SchemaError(
                        f"{path} pass requires no issue or one diagnostic-only minor issue"
                    )
            if state == "verified" and verdict == "fail":
                if issue_type == "none" or severity not in {"major", "critical"}:
                    raise V12SchemaError(
                        f"{path} fail requires a classified major or critical issue"
                    )
            if state == "verified" and severity == "ambiguous":
                raise V12SchemaError(f"{path} ambiguous evidence requires evaluation_state=invalid")
        else:
            _require_exact_fields(row, {"id", "verdict", reason_field, "evidence_refs"}, path)
            _require_enum(row["verdict"], DYNAMIC_VERDICTS, f"{path}.verdict")
        _require_reason(row, language, path)
        _require_string_list(row["evidence_refs"], f"{path}.evidence_refs", nonempty=True)


def validate_v12_response(
    response: Mapping[str, Any],
    *,
    call_type: str,
    language: str,
    expected_item_ids: Sequence[str] | str,
    expected_unit_ids: Sequence[str] | str | None = None,
    unit_quantifier: str | None = None,
    minimum_successes: int | None = None,
) -> dict[str, Any]:


    if call_type not in CALL_TYPES:
        raise V12SchemaError(f"unsupported v12 call type: {call_type!r}")
    language = normalize_language(language)
    response = _require_object(response, "response")
    _reject_na(response)
    expected_ids = _expected_ids(expected_item_ids)
    if call_type in {STATIC_CHECKLIST, DYNAMIC_CHECKLIST}:
        _validate_checklist(
            response,
            call_type=call_type,
            language=language,
            expected_ids=expected_ids,
            expected_unit_ids=expected_unit_ids,
            unit_quantifier=unit_quantifier,
            minimum_successes=minimum_successes,
        )
    else:
        _validate_rubric(response, call_type=call_type, language=language, expected_ids=expected_ids)
    return dict(response)


def parse_v12_response(
    raw_response: str,
    *,
    call_type: str,
    language: str,
    expected_item_ids: Sequence[str] | str,
    expected_unit_ids: Sequence[str] | str | None = None,
    unit_quantifier: str | None = None,
    minimum_successes: int | None = None,
) -> dict[str, Any]:


    if not isinstance(raw_response, str) or not raw_response.strip():
        raise V12SchemaError("judge returned an empty response")
    try:
        decoded = json.loads(raw_response, object_pairs_hook=_object_without_duplicate_keys)
    except (json.JSONDecodeError, _DuplicateJSONKey) as exc:
        raise V12SchemaError(f"judge returned invalid strict JSON: {exc}") from exc
    return validate_v12_response(
        decoded,
        call_type=call_type,
        language=language,
        expected_item_ids=expected_item_ids,
        expected_unit_ids=expected_unit_ids,
        unit_quantifier=unit_quantifier,
        minimum_successes=minimum_successes,
    )


def response_json_schema(
    *,
    call_type: str,
    language: str,
    expected_item_ids: Sequence[str] | str,
    expected_unit_ids: Sequence[str] | str | None = None,
    unit_quantifier: str | None = None,
    minimum_successes: int | None = None,
) -> dict[str, Any]:


    if call_type not in CALL_TYPES:
        raise V12SchemaError(f"unsupported v12 call type: {call_type!r}")
    language = normalize_language(language)
    expected_ids = _expected_ids(expected_item_ids)
    reason_field = "reason_zh" if language == "zh" else "reason_en"
    string_array = {"type": "array", "items": {"type": "string"}}
    if call_type in {STATIC_CHECKLIST, DYNAMIC_CHECKLIST}:
        properties: dict[str, Any] = {
            "evaluation_state": {"type": "string", "enum": sorted(EVALUATION_STATES)},
            "item_id": {"type": "string", "enum": expected_ids},
            reason_field: {"type": "string"},
            "evidence_refs": string_array,
        }
        if call_type == STATIC_CHECKLIST:
            properties["verdict"] = {"type": "string", "enum": sorted(STATIC_VERDICTS)}
            properties["missing_or_wrong_requirements"] = string_array
        else:
            if expected_unit_ids is None:
                raise V12SchemaError(
                    "dynamic checklist schema requires expected_unit_ids from the compiled contract"
                )
            unit_ids = _expected_ids(expected_unit_ids)
            if unit_quantifier is None:
                raise V12SchemaError(
                    "dynamic checklist schema requires unit_quantifier from the compiled contract"
                )
            unit_quantifier = _require_enum(
                unit_quantifier, UNIT_QUANTIFIERS, "unit_quantifier"
            )
            if minimum_successes is None:
                raise V12SchemaError(
                    "dynamic checklist schema requires minimum_successes from the compiled contract"
                )
            if (
                isinstance(minimum_successes, bool)
                or not isinstance(minimum_successes, int)
            ):
                raise V12SchemaError("minimum_successes must be an integer")
            canonical = len(unit_ids) if unit_quantifier == "all" else 1
            if unit_quantifier in {"all", "any"} and minimum_successes != canonical:
                raise V12SchemaError(
                    f"{unit_quantifier} requires minimum_successes={canonical}"
                )
            if unit_quantifier == "at_least" and not 1 <= minimum_successes <= len(unit_ids):
                raise V12SchemaError(
                    "at_least minimum_successes must be within the declared unit count"
                )
            unit_id_schema: dict[str, Any] = {"type": "string"}
            unit_array_schema: dict[str, Any] = {
                "type": "array",
                "items": unit_id_schema,
                "minItems": 1,
            }
            unit_verdict_array: dict[str, Any] = {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "id": unit_id_schema,
                        "verdict": {"type": "string", "enum": sorted(UNIT_VERDICTS)},
                        reason_field: {"type": "string"},
                        "evidence_refs": string_array,
                    },
                    "required": ["id", "verdict", reason_field, "evidence_refs"],
                    "additionalProperties": False,
                },
            }
            unit_id_schema = {"type": "string", "enum": unit_ids}
            unit_array_schema.update(
                {
                    "items": unit_id_schema,
                    "minItems": len(unit_ids),
                    "maxItems": len(unit_ids),
                }
            )
            unit_verdict_array.update(
                {
                    "minItems": len(unit_ids),
                    "maxItems": len(unit_ids),
                }
            )
            unit_verdict_array["items"]["properties"]["id"] = unit_id_schema
            properties.update(
                {
                    "trigger_mode": {
                        "type": "string",
                        "enum": ["alternate", "declared", "failed"],
                    },
                    "visual_state_comparison": {
                        "type": "object",
                        "properties": {
                            "before_state": {"type": "string"},
                            "after_state": {"type": "string"},
                            "material_target_change": {
                                "type": "string",
                                "enum": sorted(VISUAL_CHANGE_VERDICTS),
                            },
                            "matches_declared_response": {
                                "type": "string",
                                "enum": sorted(DECLARED_RESPONSE_MATCHES),
                            },
                            "evidence_refs": string_array,
                        },
                        "required": [
                            "before_state",
                            "after_state",
                            "material_target_change",
                            "matches_declared_response",
                            "evidence_refs",
                        ],
                        "additionalProperties": False,
                    },
                    "roles": {
                        "type": "array",
                        "minItems": len(DC_ROLE_IDS),
                        "maxItems": len(DC_ROLE_IDS),
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string", "enum": list(DC_ROLE_IDS)},
                                "score_0_to_1": {
                                    "type": "number",
                                    "enum": sorted(DC_ROLE_SCORES),
                                },
                                reason_field: {"type": "string"},
                                "evidence_refs": string_array,
                            },
                            "required": ["id", "score_0_to_1", reason_field, "evidence_refs"],
                            "additionalProperties": False,
                        },
                    },
                    "side_effects": string_array,
                    "unit_quantifier": {
                        "type": "string",
                        "enum": [unit_quantifier],
                    },
                    "minimum_successes": {
                        "type": "integer",
                        "enum": [minimum_successes],
                    },
                    "declared_unit_ids": unit_array_schema,
                    "unit_verdicts": unit_verdict_array,
                    "quantifier_satisfied": {"type": "boolean"},
                }
            )
        return {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }

    item_properties: dict[str, Any] = {
        "id": {"type": "string", "enum": expected_ids},
        "verdict": {
            "type": "string",
            "enum": sorted(
                STATIC_VERDICTS if call_type == STATIC_RUBRIC else DYNAMIC_VERDICTS
            ),
        },
        reason_field: {"type": "string"},
        "evidence_refs": string_array,
    }
    if call_type == STATIC_RUBRIC:
        item_properties.update(
            {
                "issue_type": {"type": "string", "enum": sorted(ISSUE_TYPES)},
                "severity": {"type": "string", "enum": sorted(SEVERITIES)},
            }
        )
    return {
        "type": "object",
        "properties": {
            "evaluation_state": {"type": "string", "enum": sorted(EVALUATION_STATES)},
            "items": {
                "type": "array",
                "minItems": len(expected_ids),
                "maxItems": len(expected_ids),
                "items": {
                    "type": "object",
                    "properties": item_properties,
                    "required": list(item_properties),
                    "additionalProperties": False,
                },
            },
        },
        "required": ["evaluation_state", "items"],
        "additionalProperties": False,
    }


__all__ = [
    "CALL_TYPES",
    "DYNAMIC_CHECKLIST",
    "DYNAMIC_RUBRIC",
    "HARD_ISSUE_TYPES",
    "SOFT_ISSUE_TYPES",
    "STATIC_CHECKLIST",
    "STATIC_RUBRIC",
    "UNIT_QUANTIFIERS",
    "UNIT_VERDICTS",
    "V12_SCHEMA_VERSION",
    "V12SchemaError",
    "normalize_language",
    "parse_v12_response",
    "response_json_schema",
    "validate_v12_response",
]
