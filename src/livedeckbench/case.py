from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .paths import DEFAULT_DEFINITIONS_ROOT


SELECTION_CATALOG_REFERENCE = "../../definitions/contract-templates.json"
SELECTION_CATALOG_VERSION = "v2.1"
SELECTION_SCHEMA_VERSION = "novapptbench_checklist_selection_v1"
COMPATIBILITY_ARTIFACT_ROLE = "runtime_evidence_compatibility_expansion"


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


@dataclass(frozen=True)
class CaseSpec:
    root: Path
    definitions_root: Path
    query: str
    metadata: dict[str, Any]
    selection: dict[str, Any]
    probe_checklist: dict[str, Any]
    score_checklist: dict[str, Any]
    page_rubric: dict[str, Any]

    @property
    def case_id(self) -> str:
        return str(self.metadata["case_id"])

    @property
    def page_count(self) -> int:
        return int(self.metadata["page_count"])

    @classmethod
    def load(
        cls,
        root: str | Path,
        definitions_root: str | Path = DEFAULT_DEFINITIONS_ROOT,
        *,
        allow_unadmitted_development: bool = False,
    ) -> "CaseSpec":
        case_root = Path(root).resolve()
        defs = Path(definitions_root).resolve()
        required = [
            case_root / "query.md",
            case_root / "metadata.json",
            case_root / "requirements.json",
            case_root / "probe-checklist.json",
            case_root / "score-checklist.json",
            defs / "page-rubric.json",
            defs / "contract-templates.json",
            defs / "evidence-strategies.json",
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError("case package is incomplete: " + ", ".join(missing))
        metadata = read_json(case_root / "metadata.json")
        score_checklist = read_json(case_root / "score-checklist.json")
        spec = cls(
            root=case_root,
            definitions_root=defs,
            query=(case_root / "query.md").read_text(encoding="utf-8").strip(),
            metadata=metadata,
            selection=read_json(case_root / "requirements.json"),
            probe_checklist=read_json(case_root / "probe-checklist.json"),
            score_checklist=score_checklist,
            page_rubric=read_json(defs / "page-rubric.json"),
        )
        spec.validate(allow_unadmitted_development=allow_unadmitted_development)
        return spec

    def validate(self, *, allow_unadmitted_development: bool = False) -> None:
        if not self.query:
            raise ValueError("query.md is empty")
        if not self.metadata.get("case_id"):
            raise ValueError("metadata.case_id is required")
        if self.page_count < 1:
            raise ValueError("metadata.page_count must be positive")
        if allow_unadmitted_development and not (
            self.metadata.get("development_only") is True
            and self.metadata.get("non_leaderboard") is True
            and self.metadata.get("production_registry_member") is False
        ):
            raise ValueError(
                "unadmitted strategies are allowed only for explicit non-leaderboard development conformance cases"
            )
        if self.score_checklist.get("case_id") != self.case_id:
            raise ValueError("score checklist case_id does not match metadata")

        catalog = read_json(self.definitions_root / "contract-templates.json")
        registry = read_json(self.definitions_root / "evidence-strategies.json")
        strategy_ids = {str(value) for value in (registry.get("strategies") or {})}
        _validate_selection_manifest(
            self.selection,
            catalog,
            query=self.query,
            case_id=self.case_id,
            page_count=self.page_count,
            probe_checklist=self.probe_checklist,
            score_checklist=self.score_checklist,
            strategy_ids=strategy_ids,
            allow_non_admitted=allow_unadmitted_development,
        )

        pages = self.score_checklist.get("page_checklists") or []
        page_numbers = [int(page.get("page")) for page in pages]
        expected_pages = list(range(1, self.page_count + 1))
        if page_numbers != expected_pages:
            raise ValueError(f"checklist pages must be {expected_pages}, got {page_numbers}")

        items = [item for page in pages for item in (page.get("items") or [])]
        item_ids = [str(item.get("id")) for item in items]
        if len(item_ids) != len(set(item_ids)):
            raise ValueError("score checklist contains duplicate atom ids")

        groups = self.score_checklist.get("contract_groups") or []
        group_ids = [str(group.get("id")) for group in groups]
        if len(group_ids) != len(set(group_ids)):
            raise ValueError("score checklist contains duplicate contract group ids")
        known_groups = set(group_ids)
        for item in items:
            if str(item.get("contract_group")) not in known_groups:
                raise ValueError(f"unknown contract group for atom {item.get('id')}")

        template_status = {
            str(template.get("template_id")): str(template.get("implementation_status") or "")
            for template in catalog.get("templates") or []
        }
        unsupported = sorted(
            {
                f"{item.get('id')}:{item.get('template_id')}={template_status.get(str(item.get('template_id')), 'unknown')}"
                for item in items
                if template_status.get(str(item.get("template_id"))) != "admitted"
            }
        )
        if unsupported and not allow_unadmitted_development:
            raise ValueError("checklist uses non-admitted evaluation templates: " + ", ".join(unsupported))

        rubric_items = self.page_rubric.get("items") or []
        rubric_ids = [str(item.get("id")) for item in rubric_items]
        if len(rubric_ids) != 14 or len(rubric_ids) != len(set(rubric_ids)):
            raise ValueError("page rubric must contain 14 unique fixed items")
        axes = {str(item.get("axis")) for item in rubric_items}
        if axes != {"static", "animation"}:
            raise ValueError(f"page rubric axes must be static/animation, got {sorted(axes)}")

    def summary(self) -> dict[str, Any]:
        atoms = [
            item
            for page in self.score_checklist.get("page_checklists", [])
            for item in page.get("items", [])
        ]
        return {
            "case_id": self.case_id,
            "page_count": self.page_count,
            "language": self.metadata.get("language") or self.metadata.get("lang"),
            "domain_l1": self.metadata.get("domain_l1"),
            "domain_l2": self.metadata.get("domain_l2"),
            "selected_contracts": len(self.selection.get("selections", [])),
            "selection_source": "requirements.json",
            "compatibility_evidence_atoms": len(atoms),
            "compatibility_contract_groups": len(self.score_checklist.get("contract_groups", [])),
            "page_rubric_items": len(self.page_rubric.get("items", [])),
            "checklist_version": self.score_checklist.get("checklist_version"),
            "rubric_version": self.page_rubric.get("rubric_version"),
        }


def _validate_selection_manifest(
    manifest: dict[str, Any],
    catalog: dict[str, Any],
    *,
    query: str,
    case_id: str,
    page_count: int,
    probe_checklist: dict[str, Any],
    score_checklist: dict[str, Any],
    strategy_ids: set[str],
    allow_non_admitted: bool = False,
) -> None:
    if manifest.get("case_id") != case_id:
        raise ValueError("selection case_id does not match metadata")
    if manifest.get("schema_version") != SELECTION_SCHEMA_VERSION:
        raise ValueError(f"selection schema_version must be {SELECTION_SCHEMA_VERSION}")
    if manifest.get("template_catalog") != SELECTION_CATALOG_REFERENCE:
        raise ValueError(f"selection template_catalog must be {SELECTION_CATALOG_REFERENCE}")
    if manifest.get("catalog_version") != SELECTION_CATALOG_VERSION:
        raise ValueError(f"selection catalog_version must be {SELECTION_CATALOG_VERSION}")
    if catalog.get("catalog_version") != SELECTION_CATALOG_VERSION:
        raise ValueError(f"finite catalog version must be {SELECTION_CATALOG_VERSION}")
    if manifest.get("selection_mode") != "deterministic_finite_catalog":
        raise ValueError("selection mode must be deterministic_finite_catalog")
    ownership = manifest.get("ownership_policy")
    if not isinstance(ownership, dict) or ownership.get("semantically_duplicate_verdicts_forbidden") is not True:
        raise ValueError("selection manifest must forbid duplicate Checklist/Rubric verdicts")

    templates = catalog.get("templates")
    if not isinstance(templates, list):
        raise ValueError("finite catalog must contain templates: []")
    _validate_finite_catalog_templates(templates, strategy_ids)
    catalog_by_id = {
        str(template.get("template_id")): template
        for template in templates
        if isinstance(template, dict) and template.get("template_id")
    }
    selections = manifest.get("selections")
    if not isinstance(selections, list) or not selections:
        raise ValueError("selection manifest must contain a non-empty selections list")
    selection_ids = [str(item.get("selection_id") or "") for item in selections if isinstance(item, dict)]
    if len(selection_ids) != len(selections) or len(selection_ids) != len(set(selection_ids)):
        raise ValueError("selection manifest must contain unique non-empty selection_id values")

    canonical_binding_fields = {
        "target",
        "trigger",
        "response",
        "checkpoints",
        "source_span",
        "location_candidates",
        "action_params",
        "expectations",
        "evidence_requirements",
    }
    for selection in selections:
        if not isinstance(selection, dict):
            raise ValueError("every selection must be an object")
        selection_id = str(selection["selection_id"])
        template_id = str(selection.get("template_id") or "")
        template = catalog_by_id.get(template_id)
        if template is None:
            raise ValueError(f"selection {selection_id} uses unknown finite-catalog template {template_id!r}")
        status = str(template.get("implementation_status") or "")
        if status != "admitted" and not allow_non_admitted:
            raise ValueError(f"selection {selection_id} uses non-admitted template {template_id!r}: {status}")
        expected_strategy = str(template.get("strategy_id") or "")
        if selection.get("strategy_id") != expected_strategy:
            raise ValueError(f"selection {selection_id} strategy does not match finite catalog")
        if expected_strategy not in strategy_ids:
            raise ValueError(f"selection {selection_id} strategy is missing from eval strategy registry")
        if selection.get("score_unit") != "integer_0_to_5":
            raise ValueError(f"selection {selection_id} is not one integer 0-5 score unit")
        page = selection.get("page")
        if template.get("family") == "delivery":
            if page is not None:
                raise ValueError(f"delivery selection {selection_id} must use page=null")
        elif not isinstance(page, int) or not 1 <= page <= page_count:
            raise ValueError(f"selection {selection_id} page must be in 1..{page_count}")
        if selection.get("axis") not in {"delivery", "static", "dynamic", "interaction"}:
            raise ValueError(f"selection {selection_id} has invalid axis")
        if selection.get("severity") not in {"critical", "major", "minor"}:
            raise ValueError(f"selection {selection_id} has invalid severity")

        bindings = selection.get("bindings")
        if not isinstance(bindings, dict):
            raise ValueError(f"selection {selection_id} bindings must be an object")
        missing = sorted(canonical_binding_fields - set(bindings))
        if missing:
            raise ValueError(f"selection {selection_id} bindings missing execution fields: {missing}")
        required = _required_binding_fields(template)
        missing_required = sorted(
            field for field in required if field not in bindings or bindings.get(field) in (None, "", [])
        )
        if missing_required:
            raise ValueError(f"selection {selection_id} bindings missing catalog fields: {missing_required}")
        if not isinstance(bindings.get("location_candidates"), list):
            raise ValueError(f"selection {selection_id} location_candidates must be a list")
        if not isinstance(bindings.get("action_params"), dict):
            raise ValueError(f"selection {selection_id} action_params must be an object")
        expectations = bindings.get("expectations")
        if not isinstance(expectations, dict) or not {"before", "after", "checkpoints"}.issubset(expectations):
            raise ValueError(f"selection {selection_id} expectations must define before/after/checkpoints")
        if not isinstance(bindings.get("evidence_requirements"), list) or not bindings["evidence_requirements"]:
            raise ValueError(f"selection {selection_id} evidence_requirements must be non-empty")
        span = bindings.get("source_span")
        if not isinstance(span, str) or not span or span not in query:
            raise ValueError(f"selection {selection_id} source_span must be verbatim query provenance")

        roles = selection.get("internal_diagnostic_roles")
        allowed_roles = set(_diagnostic_roles(template))
        if not isinstance(roles, list) or not roles:
            raise ValueError(f"selection {selection_id} internal diagnostics must be non-empty")
        if not set(str(role) for role in roles).issubset(allowed_roles):
            raise ValueError(f"selection {selection_id} diagnostics are outside finite catalog")
        semantics = selection.get("evaluation_semantics")
        if not isinstance(semantics, dict) or semantics.get("diagnostics_are_internal") is not True:
            raise ValueError(f"selection {selection_id} diagnostics must remain internal")
        if semantics.get("judge_only_query_grounded") is not True:
            raise ValueError(f"selection {selection_id} must judge only query-grounded fulfillment")
        if semantics.get("generic_quality_owned_by_page_rubric") is not True:
            raise ValueError(f"selection {selection_id} must leave generic quality to Page Rubric")

    known_ids = set(selection_ids)
    for name, checklist in (("checklist.v1", probe_checklist), ("checklist.v2", score_checklist)):
        if checklist.get("artifact_role") != COMPATIBILITY_ARTIFACT_ROLE:
            raise ValueError(f"{name} is not marked as compatibility evidence expansion")
        if checklist.get("selection_manifest") != "requirements.json":
            raise ValueError(f"{name} does not reference requirements.json")
        for item in _checklist_items(checklist):
            if item.get("selection_id") not in known_ids:
                raise ValueError(f"{name} item {item.get('id')} has an unknown selection_id")


def _validate_finite_catalog_templates(templates: list[Any], strategy_ids: set[str]) -> None:
    template_ids = [
        str(template.get("template_id") or "")
        for template in templates
        if isinstance(template, dict)
    ]
    if len(template_ids) != len(templates) or any(not value for value in template_ids):
        raise ValueError("finite catalog templates must be objects with template_id")
    if len(template_ids) != len(set(template_ids)):
        raise ValueError("finite catalog contains duplicate template_id values")
    for template in templates:
        template_id = str(template["template_id"])
        if not isinstance(template.get("selector"), dict) or not template["selector"]:
            raise ValueError(f"finite catalog template {template_id!r} needs selector")
        strategy_id = str(template.get("strategy_id") or "")
        status = str(template.get("implementation_status") or "")
        if not strategy_id:
            raise ValueError(f"finite catalog template {template_id!r} needs strategy_id")
        if status == "admitted" and strategy_id not in strategy_ids:
            raise ValueError(f"admitted finite catalog template {template_id!r} uses unknown strategy")
        if not status:
            raise ValueError(f"finite catalog template {template_id!r} needs implementation_status")
        if not _required_binding_fields(template):
            raise ValueError(f"finite catalog template {template_id!r} needs slot schema")
        if not isinstance(template.get("evidence_gates"), list) or not template["evidence_gates"]:
            raise ValueError(f"finite catalog template {template_id!r} needs evidence_gates")
        if not _diagnostic_roles(template):
            raise ValueError(f"finite catalog template {template_id!r} needs internal diagnostics")
        localized = template.get("localized_label")
        has_localized = isinstance(localized, dict) and localized.get("zh") and localized.get("en")
        if not has_localized and not (template.get("label_zh") and template.get("label_en")):
            raise ValueError(f"finite catalog template {template_id!r} needs localized label")


def _required_binding_fields(template: dict[str, Any]) -> list[str]:
    fields = template.get("required_binding_fields")
    if isinstance(fields, list):
        return [str(value) for value in fields]
    slot_schema = template.get("slot_schema")
    if isinstance(slot_schema, list):
        return [str(value) for value in slot_schema]
    if isinstance(slot_schema, dict):
        fields = slot_schema.get("required") or slot_schema.get("required_fields") or []
        if isinstance(fields, list):
            return [str(value) for value in fields]
    return []


def _diagnostic_roles(template: dict[str, Any]) -> list[str]:
    values = template.get("internal_diagnostics") or template.get("diagnostic_blueprints") or []
    if isinstance(values, dict):
        values = values.get("roles") or values.get("items") or []
    roles = []
    for value in values if isinstance(values, list) else []:
        role = value.get("role") or value.get("id") if isinstance(value, dict) else value
        if role:
            roles.append(str(role))
    return roles


def _checklist_items(checklist: dict[str, Any]) -> list[dict[str, Any]]:
    items = [item for item in checklist.get("delivery_checks") or [] if isinstance(item, dict)]
    for page in checklist.get("page_checklists") or []:
        items.extend(item for item in page.get("items") or [] if isinstance(item, dict))
    return items
