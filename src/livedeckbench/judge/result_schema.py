from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .domain import DOMAIN_ITEMS

SCHEMA_VERSION = (
    "novapptbench_hard_judge_result_v23_binary_children_strict_parent_python_owned"
)
DYNAMIC_ROLES = (
    "trigger_or_action",
    "target_state",
    "semantic_response",
    "completeness_and_synchronization",
)
STATIC_ITEMS = ("SR1", "SR2", "SR3", "SR4", "SR5", "SR6")
ENTRY_ITEMS = ("ER1", "ER2", "ER3")


class HardJudgeError(ValueError):
    pass


@dataclass(frozen=True)
class ValidatedHardJudgement:
    axis: str
    status: str
    item_scores: dict[str, float]
    parent_score: float | None
    reason: str
    closure_scores: dict[str, dict[str, float]]


def _binary_rows(
    payload: Mapping[str, Any],
    *,
    key: str,
    expected_ids: Iterable[str],
    id_prefix: str = "",
) -> dict[str, float]:


    expected = tuple(expected_ids)
    rows = payload.get(key)
    if not isinstance(rows, list):
        raise HardJudgeError(f"{key} must be a list")
    scores: dict[str, float] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise HardJudgeError(f"{key} rows must be objects")
        if set(row) != {"id", "score", "evidence", "reason"}:
            raise HardJudgeError(
                f"{key} rows must contain only id, score, evidence, and reason"
            )
        item_id = str(row.get("id") or "")
        if not item_id or item_id in scores:
            raise HardJudgeError(f"{key} ids must be non-empty and unique")
        prefix = f"{id_prefix}{item_id}"
        value = row.get("score")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise HardJudgeError(f"{prefix}.score must be numeric")
        score = float(value)
        if score not in {0.0, 1.0}:
            raise HardJudgeError(f"{prefix}.score must be one of 0, 1")
        evidence = row.get("evidence")
        if not isinstance(evidence, list) or any(not isinstance(v, str) for v in evidence):
            raise HardJudgeError(f"{prefix}.evidence must be a string list")
        if not evidence:
            raise HardJudgeError(f"{prefix}.evidence must cite at least one artifact")
        if not str(row.get("reason") or "").strip():
            raise HardJudgeError(f"{prefix}.reason is required")
        scores[item_id] = score
    if set(scores) != set(expected):
        raise HardJudgeError(
            f"{key} do not match frozen ids; "
            f"missing={sorted(set(expected) - set(scores))}, "
            f"extra={sorted(set(scores) - set(expected))}"
        )
    return {item_id: scores[item_id] for item_id in expected}


def _aggregate_parent_score(items: Mapping[str, float]) -> float:
    failed = sum(value == 0.0 for value in items.values())
    return 1.0 if failed == 0 else 0.5 if failed == 1 else 0.0


def validate_hard_judgement(
    payload: Mapping[str, Any],
    *,
    axis: str,
    expected_content_anchors: Iterable[Mapping[str, Any]] = (),
    expected_unit_ids: Iterable[str] = (),
    expected_state_ids: Iterable[str] = (),
    expected_channel_ids: Iterable[str] = (),
    expected_relation_ids: Iterable[str] = (),
    expected_unit_quantifier: str = "all",
    expected_minimum_successes: int | None = None,
) -> ValidatedHardJudgement:
    required_top_level = {"schema_version", "axis", "status", "reason", "items"}
    if axis == "declared_dynamic":
        required_top_level.update(
            {
                "unit_results",
                "state_results",
                "response_channel_results",
                "relation_results",
            }
        )
    if set(payload) != required_top_level:
        raise HardJudgeError(
            "judge response contains missing or unsupported top-level fields"
        )
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise HardJudgeError("unexpected hard judge schema_version")
    if payload.get("axis") != axis:
        raise HardJudgeError("judge axis differs from requested axis")
    status = str(payload.get("status") or "")
    if status not in {"valid", "evaluator_invalid"}:
        raise HardJudgeError("status must be valid or evaluator_invalid")
    reason = str(payload.get("reason") or "").strip()
    if not reason:
        raise HardJudgeError("top-level reason is required")
    content_anchors = tuple(expected_content_anchors)
    expected = {
        "content_anchors": tuple(str(row.get("anchor_id") or "") for row in content_anchors),
        "declared_dynamic": DYNAMIC_ROLES,
        "fixed_static": STATIC_ITEMS,
        "fixed_entry": ENTRY_ITEMS,
        "deck_domain": DOMAIN_ITEMS,
    }.get(axis)
    if expected is None:
        raise HardJudgeError(f"unsupported hard judge axis: {axis}")
    if not expected:
        raise HardJudgeError(f"{axis} expected item ids must be non-empty")
    rows = payload.get("items")
    if status == "evaluator_invalid":
        if rows not in (None, []):
            raise HardJudgeError("evaluator_invalid must not contain numeric judgement items")
        return ValidatedHardJudgement(axis, status, {}, None, reason, {})
    scores = _binary_rows(payload, key="items", expected_ids=expected)
    closure: dict[str, dict[str, float]] = {}
    if axis == "declared_dynamic":
        closure = {
            "unit_results": _binary_rows(
                payload,
                key="unit_results",
                expected_ids=expected_unit_ids,
                id_prefix="unit_results.",
            ),
            "state_results": _binary_rows(
                payload,
                key="state_results",
                expected_ids=expected_state_ids,
                id_prefix="state_results.",
            ),
            "response_channel_results": _binary_rows(
                payload,
                key="response_channel_results",
                expected_ids=expected_channel_ids,
                id_prefix="response_channel_results.",
            ),
            "relation_results": _binary_rows(
                payload,
                key="relation_results",
                expected_ids=expected_relation_ids,
                id_prefix="relation_results.",
            ),
        }
    parent = _aggregate_parent_score(scores)
    return ValidatedHardJudgement(axis, status, scores, parent, reason, closure)


def hard_judge_instruction(axis: str, language: str = "zh") -> str:
    if language == "en":
        common = (
            "You are the independent evidence judge for Dynamic PPT Benchmark. Judge only the frozen "
            "contract and the supplied evidence index, screenshots, videos, and DOM/runtime summaries; "
            "never use model identity, historical scores, or other submissions. DOM presence or pixel "
            "change alone does not prove visible, semantically correct behavior. When evidence is "
            "sufficient, score every required fixed item strictly as 0 or 1. If media is corrupt or a "
            "critical interval is missing, return evaluator_invalid rather than guessing. Blur, occlusion, "
            "or unreadability visible inside decodable, correct-page media is submission output and must "
            "be scored as a failure of the affected items, not treated as media corruption. A decodable "
            "correct-page image is not corrupt merely because all slide content is blurred or unreadable; "
            "in that situation return valid with the affected binary items scored 0. Return only "
            "the current axis's required binary items with evidence and reasons, plus the schema-required "
            "status and top-level reason. Do not return a parent score, total score, aggregation result, "
            "or aggregation formula. "
            f"Output JSON conforming exactly to {SCHEMA_VERSION}. "
        )
        axis_text = {
            "content_anchors": (
                "Judge every frozen content anchor on the page. Score 1 only when it is factually "
                "correct, visible in a bound state, and complete; score 0 for a material omission, "
                "absence, key error, or reversed relationship. Check anchor.required_state_ids against "
                "state_evidence. With state_quantifier=any, one allowed reached state that clearly proves "
                "the content is sufficient; do not penalize other unreached interaction or animation "
                "states. With state_quantifier=all, every bound state must be correct. Content that "
                "appears only after interaction must be judged from the corresponding reached state; "
                "do not substitute another image for not_reached evidence. Return evaluator_invalid only "
                "when media is broken, state provenance is unclear, or evaluator evidence cannot support "
                "a reliable decision. DOM text does not prove visible correctness. If content is present "
                "and only contrast, type size, or crowding is weak, leave that to SR rather than "
                "penalizing SC. Verify numbers, units, entity relationships, qualifiers, negative "
                "constraints, and cross-slide consistency item by item. Frozen constraints are mandatory, "
                "not background notes. Scan final-state numbers, dates, percentages, parameters, and factual "
                "claims, then compare them with anchors and constraints. If the contract forbids rewriting "
                "or inventing content, list every unauthorized added fact in the top-level reason. A "
                "violated critical anchor or explicit negative constraint makes each affected item 0; "
                "score all items affected by broad fabrication, key numerical errors, or reversed "
                "relationships as 0. Do not judge animation, aesthetics, or interaction quality."
            ),
            "declared_dynamic": (
                "Judge only the four fixed roles of one frozen dynamic contract: trigger_or_action, "
                "target_state, semantic_response, and completeness_and_synchronization. Each role is "
                "binary: 1 only when fully satisfied, otherwise 0 for a material gap, with locatable "
                "evidence. Check every declared_unit under unit_quantifier, minimum_successes, ordering, "
                "and synchronization requirements. Return complete unit_results, state_results, "
                "response_channel_results, and relation_results; these closure rows explain the four "
                "roles and are not parent scores or extra aggregate items. The inputs contain the Query "
                "contract, objective Playwright action records, and full-page visual media. attempted only "
                "means an action was sent, and control_value only records a browser value; neither proves "
                "semantic success. Inspect each unit's aligned full video and before/mid/after images. "
                "Every required_state is independently required. When source_span or "
                "completion_condition names multiple actions or capabilities, each needs corresponding "
                "action and state evidence; one cannot stand for the others. DOM, control values, event "
                "logs, and pixel changes establish objective events only, not the named target, state, or "
                "semantic channel. trigger_or_action covers correct delivery of the declared action to "
                "the declared target. Keep resulting state and feedback in target_state and "
                "semantic_response, without duplicating the trigger failure. An undeclared substitute "
                "trigger makes trigger_or_action 0; ignore undeclared reset, replay, or extra attempts. "
                "With unit_quantifier=all, any missing required unit or response channel makes "
                "completeness_and_synchronization 0. If a unit is absent or unreached but no contradictory "
                "state appears, apply that gap directly to completeness only: target_state scores the "
                "correctness of states that visibly appear, and semantic_response scores the meaning of "
                "feedback that visibly appears. Do not mechanically copy one local omission into three "
                "role failures. If the pre-action page already visibly satisfies a requirement and the "
                "Query does not require a new toggle, replay, or incremental change, a credible action "
                "that leaves that correct state intact is an idempotent success. Establish the default "
                "state only from that unit's full-page before image, never from a machine conclusion. If "
                "the Query explicitly requires a transition or replay, visible incremental response is "
                "still required. Judge multi-target contracts unit by unit. For passive processes, inspect "
                "the declared-stage keyframes, full video, and labels. With "
                "process_media_origin=verified_entry_episode, the activation video is the primary evidence; "
                "judge stages in time order and do not infer the whole sequence from a final still. Missing "
                "mechanically extracted stage images is not a submission failure when the full video is "
                "reliable. Cite concrete timestamps and visible responses, not generic claims of success "
                "or change. For animation.entry, temporal_evidence.entry_timing_evidence carries objective "
                "per-animation timing sampled from WAAPI on the target page: distinct_delay_ms_values, "
                "content_bearing_distinct_delay_ms_values, content_bearing_staggered_animation_count, "
                "max_end_ms, per_animation_head, pixel_deltas, and max_pixel_delta. Treat these as fact, "
                "not as a supplementary hint: when the video and keyframes show the intended reveal and "
                "the timing summary shows multiple distinct content-bearing delays (or a non-trivial "
                "max_pixel_delta) matching the query, do not fail trigger_or_action or completeness on "
                "the mere claim that entry is missing. Conversely, when the summary shows every content-"
                "bearing animation starting at 0ms with a near-zero max_pixel_delta, do not credit "
                "staggered entry on the strength of markup alone. "
                "For multimodal_full_page_attribution, locate the named object in the full-page "
                "video using target_labels, spatial_hint, and bbox; an approximate_region bbox is only a "
                "search area. Generic canvas particles, glows, ripples, or background motion cannot satisfy "
                "a more specific named semantic carrier that is not visibly identifiable. Assign that "
                "missing carrier to completeness_and_synchronization=0; unless a visibly wrong state or "
                "meaning appears, do not duplicate it into target_state and semantic_response. Continuous "
                "motion conclusions must come from fresh-session full-page video. DOM, WAAPI, bbox, "
                "currentTime, and motion_locator_hints only help locate evidence, while static frames cannot "
                "override motion visible in video. Motion elsewhere does not replace motion of the target. "
                "Use judge_media with segment_map for timing, and inspect every "
                "media_chronology.state_group in Query order, including its action, video interval, and "
                "before/mid/after or declared-state full-page images. Do not use one group's response for "
                "another. Visual change proves only that states differ; verify the required semantics, "
                "values, and feedback. Keep the baseline and every declared unit in closure results even "
                "when a state is unreached. Apply only the Query's explicit thresholds; do not invent "
                "requirements for amplitude, duration, complexity, or drama. A subtle, fast, or brief "
                "animation passes when it is discernible and correctly expresses the named object, order, "
                "or meaning. If media and action records are complete, a missing target, state, or response "
                "is a submission failure. Return evaluator_invalid only when corrupt or wrong-page media, "
                "or missing action evidence, prevents a reliable judgment. Do not output parent or total "
                "scores."
            ),
            "fixed_static": (
                "The Query is hidden and this is the final deliverable, not a loading state. Judge SR1-SR6 "
                "separately as binary 0/1 items. A material failure for an item makes it 0; otherwise it is "
                "1. Record minor observations in the reason without deducting. Check complete boundaries, "
                "lack of occlusion, text readability, composition and whitespace, alignment and spacing, "
                "hierarchy, and visual language. A blank page, background-only page, or footer-only page is "
                "not minimalism. Material dead space, displaced focal content, collapsed layout, obvious "
                "overlap, clipping, and poor readability must affect the corresponding items; do not pass "
                "everything because the overall style looks polished. Before scoring SR1/SR3, inspect all "
                "four page edges: visibly clipped title or body text makes SR1=0 and, when reading is "
                "affected, SR3=0. Before SR4/SR6, check content occupancy and visual balance; localized "
                "content surrounded by purposeless empty space, visuals crowding text, or an obviously "
                "unfinished composition makes the relevant composition or hierarchy item 0. DOM bbox, "
                "overflow, covered_by, and text summaries only locate possible issues; confirm material "
                "overlap, clipping, or unreadability in reached-state screenshots. On interactive pages, "
                "inspect every reached stable state in state_evidence; a material failure in any reached "
                "state makes the relevant item 0. Do not score not_reached states or use them as positive "
                "evidence. Do not output a parent or total score."
            ),
            "fixed_entry": (
                "The Query is hidden. Judge ER1-ER3 separately as binary 0/1 items using ONLY the "
                "provided target-page entry video and the target-page terminal screenshot. Do NOT rely "
                "on DOM, WAAPI timing, animation counts, delay lists, pixel_delta summaries, HTML "
                "markup or CSS class names; any such summary — if present — MUST be ignored. Grade "
                "solely by what is visible in the video frames. "
                "ER1 · Main content actually enters: the target page's semantic main content — title, "
                "body text, chart/figure/data visualisation, and the intended visual focal elements — "
                "clearly enters within the clip and remains present in the terminal state. Page numbers, "
                "backgrounds, decorative particles, generic canvas motion, or a uniform whole-page fade "
                "cannot substitute for the main content entering. Score 0 when the main content is "
                "absent, appears only briefly and then disappears, or the video only shows the previous "
                "page exiting without the target page's main content arriving. "
                "ER2 · Entry has perceivable layering: the video shows at least two clearly distinct "
                "moments/waves at which target-page elements arrive (e.g. title before body, left before "
                "right, headers before rows, block-by-block reveal, waterfall stagger — any form of "
                "visible temporal separation counts). Score 0 only when every target-page element "
                "arrives in a single instant OR the whole page performs one unified fade/translate/scale "
                "to its final state with no perceivable staggering. Brief, subtle, or fast layering "
                "still counts as long as ≥2 distinct arrival moments are discernible. "
                "ER3 · Terminal state is stable and readable: after entry completes the frame settles — "
                "no residual looping animation, flicker, unresolved motion, elements stopping in wrong "
                "positions, overlaps that break readability, or lingering error/loading indicators. "
                "The opening of a WYSIWYG clip may show the preceding page exiting while the target page "
                "enters. Use the terminal screenshot to identify which elements belong to the target "
                "page, and judge only their entry; do not credit or penalise the outgoing page's exit. "
                "Do not output a parent or total score."
            ),
        }.get(axis)
        if axis_text is None:
            raise HardJudgeError(f"unsupported hard judge axis: {axis}")
        return common + axis_text
    if language != "zh":
        raise HardJudgeError(f"unsupported hard judge language: {language}")

    common = (
        "你是 Dynamic PPT Benchmark 的独立证据裁判。不得根据模型身份、历史分数或其他作品判断。"
        "只使用给定 evidence index、截图、视频、DOM/runtime 摘要和冻结合同。"
        "DOM 存在或检测到像素变化不能代替视觉可见与语义正确。"
        "证据足够时严格逐项给分；证据损坏或关键时段缺失时返回 evaluator_invalid，不能猜测。"
        "若媒体文件可解码、页身份正确，画面内可见的模糊、遮挡或文字不可读是作品输出，"
        "必须对受影响子项评分，不得当作媒体损坏。即使整页主体都模糊或不可读，"
        "只要文件可解码且页身份正确，也必须返回 valid 并将受影响子项判0。"
        "只返回当前轴规定的0/1小项、对应证据和理由；不要返回父分、总分或聚合结果。"
        f"只输出符合 {SCHEMA_VERSION} 的 JSON。"
    )
    axis_text = {
        "content_anchors": (
            "逐个判断本页冻结内容锚点，严格使用二值 0/1：事实正确、在绑定状态中可见且完整才为 1；"
            "存在实质缺口、缺失、关键错误或关系相反就是 0。"
            "必须按 anchor.required_state_ids 核对 state_evidence；"
            "anchor.state_quantifier=any 时，只要任一允许且 reached 的状态清楚证明该内容，就不能因"
            "其他交互或动画状态未到达而再次扣分；只有 anchor.state_quantifier=all 才要求每个状态"
            "都正确。交互后才出现的内容应使用对应 reached 状态，not_reached 不得用其他截图替代。"
            "只有媒体损坏、状态来源不明或评测器无法可靠判定状态时才返回 evaluator_invalid。"
            "DOM 文字存在不等于画面可见正确；但内容确实存在而仅有低对比度、字号或拥挤问题时，"
            "事实归 SC，视觉可读性归 SR，不要在 SC 重复扣分。"
            "数值、单位、实体关系、限定词、负约束与跨页一致性必须逐项核对。"
            "冻结 constraints 是独立的强制要求，不是背景说明。先扫描终态画面中的数字、日期、"
            "百分比、参数和事实断言，再逐条与 anchors 和 constraints 对照；若合同明确禁止"
            "自行改动或另编内容，任何未获允许的新增事实都必须在顶层 reason 中列出。"
            "critical 锚点或明确负约束被违反时，对应小项必须为 0；大范围编造、关键数值"
            "错误或关系相反时，所有受影响小项必须据实判 0。"
            "不要判断动画、美学或交互质量。"
        ),
        "declared_dynamic": (
            "只判断一个冻结动态合同的四个角色：trigger_or_action、target_state、semantic_response、"
            "completeness_and_synchronization。四项只能使用二值 0/1：完整成立为 1，"
            "存在实质缺口即为 0，并给出可定位证据。"
            "必须逐个核对 declared_units，并按 unit_quantifier、minimum_successes、顺序和同步要求判断；"
            "必须完整返回 unit_results、state_results、response_channel_results、relation_results；"
            "正式输入只有 Query 合同、Playwright 的客观动作记录和全页视觉媒体；脚本没有资格替你判断"
            "状态是否到达、反馈是否正确。attempted 只表示动作已发出，control_value 只表示浏览器记录值，"
            "都不是语义通过。必须直接查看每个 unit 对齐的完整视频与 before/mid/after 图片。"
            "required_states 中每个状态都是独立必查要求，不是同义提示。若 source_span 或"
            "completion_condition 明确并列多种动作或能力（例如旋转与缩放、成功落点与失败反馈、正例与"
            "负例结果），每一种都必须有对应动作/状态证据；不得用其中一种概括其余要求。reason 只描述了"
            "部分 required_states 或动作时，不能把全部 state_results 和四个角色一并判满。"
            "DOM、控件值、事件记录和像素变化只能证明客观操作事实，不能替代合同点名的具体目标、状态与"
            "语义通道。trigger_or_action 只判断声明动作是否正确送达声明目标；动作后的"
            "目标状态与语义反馈分别归 target_state 和 semantic_response，不得混入 trigger 重复扣分；"
            "使用未声明的替代触发时 trigger_or_action 必须为 0；未声明的 reset、replay 或额外次数不评分。"
            "unit_quantifier=all 时，只要"
            "一个必达 unit 或必需 response channel 未完成，completeness_and_synchronization"
            "不能为 1。closure 明细只帮助判断四个角色，不是额外评分项。同一个 unit 缺失或"
            "未到达而没有呈现相反状态时，只直接影响"
            "completeness；target_state 判断已经可见到达的状态是否正确，只有出现错误状态才为 0；"
            "semantic_response 判断已经可见的反馈含义是否正确，只有出现错误含义才为 0。不得把同一个"
            "局部缺失机械复制成 target_state、semantic_response、completeness 三个独立失败。"
            "如果操作前页面默认状态已经满足 Query 要求，且 Query 没有明确要求再次切换、重播或"
            "产生增量变化，那么可信操作后该状态仍正确即可视为状态已到达；不得只因像素没有新增变化"
            "判定失败。默认态只能依据该 unit 的 before 全页画面判断，不存在机器默认态结论。"
            "多目标合同必须逐 unit 独立判断，一个幂等 unit 不能连坐其他已成功 unit。"
            "如果你的 reason 已确认某个 unit 在操作前就清楚显示了合同要求的高亮、文字、数值或图示，"
            "且该 unit 的可信操作已经送达，那么在未要求 replay/toggle 的合同中，该 unit 必须按"
            "idempotent success 计为已到达；再以“没有新增变化”为由判它失败是自相矛盾的。"
            "若 Query 明确要求切换、重播或状态变化，则仍必须看到对应增量响应。"
            "对于 passive process，必须逐个查看声明阶段对应的关键帧、完整视频与标签后自行判断。"
            "当 process_media_origin=verified_entry_episode 时，完整视频就是页面激活触发的正式过程主证据；"
            "必须逐帧按时间顺序判断各声明阶段，最终态静帧不能反推所有内容从一开始就同时出现。"
            "若没有可靠的逐阶段静帧，直接依据完整视频判断，不得把缺少机械阶段图当作模型失败。"
            "必须在对应 unit 的 evidence 与 reason 中引用具体时间点和可见响应，不能只写"
            "“交互成功”或“有变化”。"
            "对于 animation.entry，temporal_evidence.entry_timing_evidence 提供目标页 WAAPI 采集的"
            "客观逐动画时序：distinct_delay_ms_values、content_bearing_distinct_delay_ms_values、"
            "content_bearing_staggered_animation_count、max_end_ms、per_animation_head、pixel_deltas、"
            "max_pixel_delta。这些是事实证据而非补充提示：当视频和关键帧确实呈现出题目要求的入场，"
            "且时序摘要显示多个不同的 content_bearing 延迟（或 max_pixel_delta 非平凡）与 Query 相符时，"
            "不得仅以“看起来没入场”为由把 trigger_or_action 或 completeness 判 0；反过来，若摘要中"
            "所有 content_bearing 动画都是 delay=0 且 max_pixel_delta 接近 0，也不得只凭 HTML 标记"
            "认定存在错峰入场。"
            "若 target_binding.binding_mode=multimodal_full_page_attribution，必须先在完整页面视频中"
            "按 target_labels、spatial_hint 和 bbox 指示的页面区域视觉定位合同点名的对象，再判断"
            "该对象的运动；bbox 标记 approximate_region 时它只是搜索范围，不是已确认目标。"
            "若点名的语义载体本身不可见、不可辨认，只能看到通用 Canvas、粒子、光斑、水纹或其他"
            "背景装饰在动，则该背景不能兑现更具体的声明目标。此时把具名载体缺失归到"
            "completeness_and_synchronization=0；除非画面明确呈现了错误状态或错误含义，不得再把同一"
            "缺失复制成 target_state 与 semantic_response 两个失败。不得仅凭 target_labels 的"
            "文字描述，把通用光斑或线条想象成游船、江面、波光、数据流等未实际可见的对象。只有完整"
            "页面本身清楚呈现点名载体，且视频能把运动视觉归因到该载体时，才允许给 1。"
            "持续动画的正式结论必须来自 fresh-session 的完整全页视频；DOM、WAAPI、bbox、currentTime"
            "只描述采集事实并帮助视觉定位，不能据此断言目标静止或不存在。静态关键帧也不能否定"
            "完整视频中直接可见的运动。motion_locator_hints 只告诉你应在完整画面的哪些区域查找"
            "具名运动载体，必须回到视频确认其可见运动和 Query 语义。"
            "页面其他区域有运动不能代替目标对象运动，也不能因为全页运动幅度较小就忽略指定区域"
            "在连续视频中的可见位移、脉冲或形态变化。"
            "judge_media 是按声明操作裁出的正式时间证据，segment_map 给出它与 full_capture 的对应关系；"
            "media_chronology.state_groups 按 Query 声明顺序把每个 unit 的操作、video-1 时间段和"
            "before→mid→after/declared_state 全页图片放在同一组。必须逐组判断完再进入下一组，"
            "不得只看第一组，也不得用一组的变化替代另一组。画面发生变化只证明状态不同；是否到达"
            "Query 指定状态、数值和反馈仍须逐组核对语义。"
            "状态表固定列出 baseline 和每个声明 unit，不能因某状态未到达而缩短清单。"
            "严格只按 Query 的原始要求判断，不得额外发明动画幅度、持续时长、复杂度或戏剧性门槛。"
            "轻微、快速或短暂的动画只要在正式视频中可辨认，并正确表达 Query 点名的对象、顺序或语义，"
            "就属于已实现；只有 Query 明确规定时长、强度、阶段数或同步关系时，才按这些细节扣分。"
            "必须区分作品失败与采证失败：媒体可读且操作记录完整时，目标、状态或反馈没有出现就按作品"
            "未实现评分；只有媒体损坏、错页或动作记录本身缺失到无法判断时才返回 evaluator_invalid。"
            "closure 只用于解释四个角色；不得输出父分或总分。"
        ),
        "fixed_static": (
            "查询不可见。这是最终交付成品，不是加载中。分别用二值 0/1 判断 SR1-SR6，"
            "禁止给任何静态子项 0.5：有符合本项 material fail 边界的实质缺陷就是 0，"
            "没有实质缺陷就是 1；minor 观察只写入 reason，不扣分。"
            "完整边界、无遮挡、文字可读、构图留白、对齐间距、层级与视觉语言。"
            "空白、只剩背景或页脚不是极简设计；大片无意义死白、主视觉偏位、布局塌缩、"
            "明显遮挡、裁切和低可读性必须严格作用于对应子项。不要因整体看起来高级而全部给 1。"
            "给 SR1/SR3 之前必须逐边查看完整页面：标题或正文在左、右、上、下边界被可见截断时，"
            "SR1 必须为 0；若截断影响阅读，SR3 也必须为 0。给 SR4/SR6 之前必须检查内容占用与视觉"
            "重心：主要内容挤在局部而其余区域形成大片无意义死白、主视觉压迫文字、或页面明显像未排版"
            "草稿时，对应构图/层级项必须为 0，不能因没有遮挡就判满。"
            "DOM bbox、overflow、covered_by 和文本摘要只用于定位疑点，不能单独证明视觉遮挡、裁切"
            "或不可读；这些 material fail 必须在对应 reached-state 截图中可见确认。"
            "交互页必须检查 state_evidence 中所有 reached 的稳定状态；任一 reached 状态出现本项"
            "material fail 就让该项为 0。not_reached 状态不归 SR 扣分，也不能作为通过证据。"
            "不得输出父分或总分。"
        ),
        "fixed_entry": (
            "查询不可见。只使用提供的目标页入场视频和目标页终态截图，分别用二值 0/1 判断 ER1-ER3。"
            "禁止使用 DOM、WAAPI 时序、动画计数、延迟列表、pixel_delta 摘要、HTML 标记或 CSS 类名；"
            "即便上下文里出现类似摘要也一律忽略。判断只基于视频画面所见。"
            "ER1 · 主要内容真正入场：目标页的语义主体——标题、正文、图表/图形/数据可视化和作品预期的"
            "视觉焦点元素——在片段内清楚入场并保留在终态。页码、背景、装饰粒子、通用 canvas 动效或"
            "整页统一淡入不能替代主要内容入场。主要内容缺席、短暂出现后消失、或视频只展示上一页退出"
            "而目标页主要内容未到位时，判 0。"
            "ER2 · 入场有可感的层次：视频里能看出目标页元素至少有两个明显不同的到达时刻/波次"
            "（例如先标题后正文、先左后右、先表头后行、按块分段揭示、瀑布式 stagger——任何形式的"
            "可见时间分离都算）。只有当目标页所有元素在同一瞬同时到位，或整页做一次统一的 "
            "fade/translate/缩放就完成入场且没有可感错峰时才判 0。层次即使短暂、细微或快速，只要能"
            "辨认出 ≥2 个不同到达时刻就算通过。"
            "ER3 · 终态稳定可读：入场结束后画面稳定——无残留循环动画、闪烁、未收拢的运动、元素停在"
            "错误位置、遮挡致不可读、或残留的错误/加载提示。"
            "所见即所得视频开头可能同时包含上一页退出和目标页进入。必须以目标页终态截图为参照，"
            "先识别哪些元素属于目标页，再只评判它们的入场；不给上一页退出加分也不因它扣分。"
            "不得输出父分或总分。"
        ),
    }.get(axis)
    if axis_text is None:
        raise HardJudgeError(f"unsupported hard judge axis: {axis}")
    return common + axis_text
