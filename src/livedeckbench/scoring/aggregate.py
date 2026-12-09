from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

SCORE_VERSION = (
    "hard_query_score_v23_binary_children_strict_parent_domain_prompt_v13"
)
TERNARY_SCORES = frozenset({0.0, 0.5, 1.0})
GROUP_KEYS = (
    "content_anchors",
    "declared_dynamic",
    "fixed_static",
    "fixed_entry",
)


class HardScoreError(ValueError):
    pass


@dataclass(frozen=True)
class HardScoreResult:
    score_version: str
    total_0_to_100: float
    static_0_to_1: float
    dynamic_0_to_1: float
    group_scores_0_to_1: dict[str, float]
    denominators: dict[str, int]
    formula: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "score_version": self.score_version,
            "total_0_to_100": self.total_0_to_100,
            "static_0_to_1": self.static_0_to_1,
            "dynamic_0_to_1": self.dynamic_0_to_1,
            "group_scores_0_to_1": dict(self.group_scores_0_to_1),
            "denominators": dict(self.denominators),
            "formula": self.formula,
        }


def _score(
    value: Any,
    *,
    label: str,
    allowed: frozenset[float] = TERNARY_SCORES,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HardScoreError(f"{label} must be one of {sorted(allowed)}")
    normalized = float(value)
    if normalized not in allowed:
        raise HardScoreError(f"{label} must be one of {sorted(allowed)}")
    return normalized


def _page_scores(
    rows: Iterable[Mapping[str, Any]],
    *,
    page_count: int,
    label: str,
) -> list[float]:
    by_page: dict[int, float] = {}
    for row in rows:
        page = row.get("page")
        if isinstance(page, bool) or not isinstance(page, int):
            raise HardScoreError(f"{label}.page must be an integer")
        if page in by_page:
            raise HardScoreError(f"{label} has duplicate page {page}")
        by_page[page] = _score(
            row.get("score"),
            label=f"{label}[page={page}].score",
        )
    expected = set(range(1, page_count + 1))
    if set(by_page) != expected:
        raise HardScoreError(
            f"{label} must cover pages 1..{page_count}; got {sorted(by_page)}"
        )
    return [by_page[page] for page in range(1, page_count + 1)]


def _dynamic_scores(
    rows: Iterable[Mapping[str, Any]],
    *,
    expected_contract_ids: Iterable[str],
) -> list[float]:
    expected_pairs = [(str(row["contract_id"]), int(row["page"])) for row in expected_contract_ids]
    expected = [contract_id for contract_id, _ in expected_pairs]
    if not expected or len(expected) != len(set(expected)):
        raise HardScoreError("expected dynamic contracts must be a non-empty unique list")
    expected_pages = {contract_id: page for contract_id, page in expected_pairs}
    by_contract: dict[str, tuple[int, float]] = {}
    for row in rows:
        contract_id = str(row.get("contract_id") or "")
        if not contract_id:
            raise HardScoreError("declared_dynamic.contract_id is required")
        if contract_id in by_contract:
            raise HardScoreError(f"declared_dynamic has duplicate contract {contract_id}")
        page = row.get("page")
        if isinstance(page, bool) or not isinstance(page, int):
            raise HardScoreError(f"declared_dynamic[{contract_id}].page must be an integer")
        by_contract[contract_id] = (
            page,
            _score(row.get("score"), label=f"declared_dynamic[{contract_id}].score"),
        )
    if set(by_contract) != set(expected):
        raise HardScoreError(
            "declared_dynamic results must exactly match frozen contracts; "
            f"missing={sorted(set(expected) - set(by_contract))}, "
            f"extra={sorted(set(by_contract) - set(expected))}"
        )
    values: list[float] = []
    for contract_id in expected:
        page, score = by_contract[contract_id]
        if page != expected_pages[contract_id]:
            raise HardScoreError(
                f"declared_dynamic[{contract_id}] page {page} does not match frozen page "
                f"{expected_pages[contract_id]}"
            )
        values.append(score)
    return values


def _mean(values: list[float], *, label: str) -> float:
    if not values:
        raise HardScoreError(f"{label} has an empty denominator")
    return sum(values) / len(values)


def aggregate_hard_case(
    *,
    page_count: int,
    expected_dynamic_contract_ids: Iterable[Mapping[str, Any]],
    content_results: Iterable[Mapping[str, Any]],
    dynamic_results: Iterable[Mapping[str, Any]],
    static_results: Iterable[Mapping[str, Any]],
    entry_results: Iterable[Mapping[str, Any]],
    domain_result: Mapping[str, Any] | None,
) -> HardScoreResult:
    if isinstance(page_count, bool) or not isinstance(page_count, int) or page_count < 1:
        raise HardScoreError("page_count must be a positive integer")
    dynamic_parent_scores = _dynamic_scores(
        dynamic_results, expected_contract_ids=expected_dynamic_contract_ids
    )
    groups = {
        "content_anchors": _page_scores(
            content_results,
            page_count=page_count,
            label="content_anchors",
        ),
        "declared_dynamic": dynamic_parent_scores,
        "fixed_static": _page_scores(
            static_results, page_count=page_count, label="fixed_static"
        ),
        "fixed_entry": _page_scores(
            entry_results, page_count=page_count, label="fixed_entry"
        ),
    }
    if not isinstance(domain_result, Mapping):
        raise HardScoreError("SR-DOMAIN result is required")
    if str(domain_result.get("parent_id") or "") != "SR-DOMAIN":
        raise HardScoreError("SR-DOMAIN result has an invalid parent_id")
    domain_score = _score(domain_result.get("score"), label="SR-DOMAIN.score")
    means = {group: _mean(values, label=group) for group, values in groups.items()}
    rounded_means = {group: round(means[group], 6) for group in GROUP_KEYS}
    static_page = rounded_means["fixed_static"]
    static_rubric = round(0.90 * static_page + 0.10 * domain_score, 6)
    rounded_means["fixed_static"] = static_rubric
    rounded_means["fixed_static_page"] = static_page
    rounded_means["SR-DOMAIN"] = domain_score
    static = round(
        (rounded_means["content_anchors"] + static_rubric) / 2.0,
        6,
    )
    dynamic = round(
        (rounded_means["declared_dynamic"] + rounded_means["fixed_entry"]) / 2.0,
        6,
    )
    total = round(100.0 * static * dynamic, 6)
    return HardScoreResult(
        score_version=SCORE_VERSION,
        total_0_to_100=total,
        static_0_to_1=static,
        dynamic_0_to_1=dynamic,
        group_scores_0_to_1=rounded_means,
        denominators={
            **{group: len(groups[group]) for group in GROUP_KEYS},
            "fixed_static_page": len(groups["fixed_static"]),
            "SR-DOMAIN": 1,
        },
        formula=(
            "SR_case=0.90*SR_page+0.10*SR_DOMAIN; "
            "100*((SC_case+SR_case)/2)*((DC_case+DR_case)/2)"
        ),
    )
