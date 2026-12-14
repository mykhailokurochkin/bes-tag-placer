"""AI Strategist layer (OpenAI-compatible / Qwen) with strict anonymization & Validator Gate.

Design principles:
1. Data minimization: Only anonymized local cluster summaries (relative coordinates
   shifted to (0, 0), opaque target aliases T1..Tk, quadrant free-space ratios) are sent.
   No raw snapshotId, element IDs, category names, or full-sheet geometry leave the machine.
2. Tool-calling / Strategist pattern: The LLM never invents raw coordinates. It chooses
   a high-level layout action (staircase side, inline, split, or independent reflow).
3. Validator Gate & Rollback: Every LLM-guided re-layout is executed by the geometric
   engine and accepted ONLY if it has 0 hard defects and strictly improves coverage or cost.
4. Graceful fallback: Missing API keys, network errors, timeouts, or invalid JSON responses
   never crash the pipeline and are transparently logged in AIUsageReport.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

from bes_placer.grouping import ElementBundle, find_best_bundle_layout
from bes_placer.models import Element, TagSize
from bes_placer.solver import (
    SolveState,
    commit_candidate,
    commit_group_candidate,
    find_best_single_placement,
)
from bes_placer.spatial import PlacedItem, ViewportSpatialIndex

StrategyName = Literal[
    "staircase_left_below",
    "staircase_left_above",
    "staircase_right_below",
    "staircase_right_above",
    "inline_left",
    "inline_right",
    "split_two_sides",
    "independent_reflow",
    "keep",
]

SideName = Literal["left", "right", "bottom", "top"]


class StrategistDecision(BaseModel):
    strategy: StrategyName = "keep"
    preferred_sides: list[SideName] = Field(default_factory=lambda: ["left", "right", "bottom", "top"])
    rationale: str = ""

    @field_validator("preferred_sides", mode="before")
    @classmethod
    def _normalize_sides(cls, v: Any) -> Any:
        if not isinstance(v, list):
            return v
        aliases = {"above": "top", "up": "top", "below": "bottom", "down": "bottom"}
        out = []
        for item in v:
            s = str(item).strip().lower()
            s = aliases.get(s, s)
            if s in ("left", "right", "bottom", "top") and s not in out:
                out.append(s)
        return out or ["left", "right", "bottom", "top"]


@dataclass
class AIUsageReport:
    enabled: bool = False
    provider_base_url: str = ""
    model: str = ""
    fallback_reason: str | None = None
    clusters_inspected: int = 0
    calls_made: int = 0
    calls_accepted: int = 0
    calls_rejected_by_gate: int = 0
    calls_failed: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    elapsed_sec: float = 0.0
    decisions_log: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "provider_base_url": self.provider_base_url,
            "model": self.model,
            "fallback_reason": self.fallback_reason,
            "clusters_inspected": self.clusters_inspected,
            "calls_made": self.calls_made,
            "calls_accepted": self.calls_accepted,
            "calls_rejected_by_gate": self.calls_rejected_by_gate,
            "calls_failed": self.calls_failed,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "elapsed_sec": round(self.elapsed_sec, 3),
            "decisions_sample": self.decisions_log[:10],
        }


SYSTEM_PROMPT = """You are an engineering drafting layout strategist for automated MEP annotation placement.
You receive an ANONYMIZED local cluster of parallel runs (relative coordinates in mm, origin at (0,0)) along with:
- current_strategy (already tried by the deterministic solver!)
- current placement metrics (placed_count, omitted_count, leader_model_hits, mean_leader_length_mm)
- approximate free-space slot counts in the 4 quadrants around the cluster (left, right, above, below).

IMPORTANT: The deterministic solver ALREADY evaluated all basic staircase/inline directions and chose `current_strategy`.
If `omitted > 0`, `leader_model_hits > 20`, or `mean_leader_length_mm > 35`, DO NOT repeat `current_strategy` — instead choose:
- "independent_reflow" (ungroup and place each tag independently into nearest free pockets — often cuts leader length & hits dramatically in dense zones!)
- "split_two_sides" (split bundle into two subgroups on opposite sides)
- or an alternative staircase/inline direction only if clearly better.
If the cluster already has 0 omitted, low hits, and short leaders, choose "keep".

Respond ONLY with valid JSON matching:
{"strategy": "<staircase_left_below|staircase_left_above|staircase_right_below|staircase_right_above|inline_left|inline_right|split_two_sides|independent_reflow|keep>", "preferred_sides": ["left"|"right"|"bottom"|"top", ...], "rationale": "<1 concise sentence>"}"""


def anonymize_bundle_summary(
    bundle: ElementBundle,
    index: ViewportSpatialIndex,
    cat_sizes: dict[str, TagSize],
    current_items: list[PlacedItem],
    current_strategy: str = "unknown",
) -> dict[str, Any]:
    """Build a strictly anonymized local summary of a bundle (zero real IDs or sheet coords)."""
    xs: list[float] = []
    ys: list[float] = []
    for el in bundle.elements:
        _, p0, p1 = bundle.seg_info[el.id]
        xs.extend([p0[0], p1[0]])
        ys.extend([p0[1], p1[1]])
    ox, oy = min(xs), min(ys)
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))

    # Count free static slots in 4 quadrants within 50mm of cluster center
    max_ts = max((cat_sizes[e.categoryId] for e in bundle.elements), key=lambda t: t.width * t.height)
    slots = index.get_static_free_slots(max_ts)
    quads = {"left": 0, "right": 0, "above": 0, "below": 0}
    for sx, sy in slots:
        dx = sx - cx
        dy = sy - cy
        if dx * dx + dy * dy > 55.0 * 55.0:
            continue
        if dx < -3.0:
            quads["left"] += 1
        elif dx > 3.0:
            quads["right"] += 1
        if dy > 3.0:
            quads["above"] += 1
        elif dy < -3.0:
            quads["below"] += 1

    targets = []
    for k, el in enumerate(bundle.elements, start=1):
        seg_len, p0, p1 = bundle.seg_info[el.id]
        ts = cat_sizes[el.categoryId]
        targets.append(
            {
                "alias": f"T{k}",
                "rel_segment": [
                    [round(p0[0] - ox, 1), round(p0[1] - oy, 1)],
                    [round(p1[0] - ox, 1), round(p1[1] - oy, 1)],
                ],
                "length_mm": round(seg_len, 1),
                "tag_size_mm": [round(ts.width, 1), round(ts.height, 1)],
            }
        )

    placed_count = len(current_items)
    omitted_count = len(bundle.elements) - placed_count
    model_hits = sum(it.model_hits for it in current_items)
    mean_len = (
        sum(it.leader_length for it in current_items) / placed_count
        if placed_count > 0
        else 0.0
    )

    return {
        "orientation": bundle.orientation,
        "count": len(bundle.elements),
        "overlap_span_mm": round(bundle.overlap_hi - bundle.overlap_lo, 1),
        "current_strategy": current_strategy,
        "current_metrics": {
            "placed": placed_count,
            "omitted": omitted_count,
            "leader_model_hits": model_hits,
            "mean_leader_length_mm": round(mean_len, 1),
        },
        "nearby_free_space_slots": quads,
        "targets": targets,
    }


def _estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Rough cost estimate per 1M tokens (Qwen-Plus / Qwen-2.5 defaults; 0 for local Ollama)."""
    m = model.lower()
    if "ollama" in m or ":" in m:
        return 0.0
    # Approximate Qwen-Plus / DashScope pricing (~$0.40/1M in, $1.20/1M out)
    in_rate = 0.40
    out_rate = 1.20
    if "turbo" in m or "flash" in m or "mini" in m:
        in_rate, out_rate = 0.10, 0.30
    elif "max" in m or "72b" in m:
        in_rate, out_rate = 1.20, 3.60
    return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0


def _call_llm_strategist(
    client: Any,
    model: str,
    payload: dict[str, Any],
    timeout_sec: float = 20.0,
) -> tuple[StrategistDecision | None, int, int, str | None]:
    """Call OpenAI-compatible chat completion API and strictly parse StrategistDecision."""
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload)},
            ],
            temperature=0.1,
            max_tokens=1024,
            response_format={"type": "json_object"},
            timeout=timeout_sec,
        )
        raw = (resp.choices[0].message.content or "").strip()
        usage = getattr(resp, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)

        # Strip optional <think>...</think> blocks (Qwen3 reasoning) and markdown fences
        if "</think>" in raw:
            raw = raw.split("</think>", 1)[1].strip()
        if raw.startswith("```"):
            raw = raw.strip("`")
            if raw.lower().startswith("json"):
                raw = raw[4:].strip()
        # Extract JSON object if surrounded by extra text
        if not raw.startswith("{") and "{" in raw and "}" in raw:
            raw = raw[raw.index("{") : raw.rindex("}") + 1]

        decision = StrategistDecision.model_validate_json(raw)
        return (decision, p_tok, c_tok, None)
    except Exception as exc:
        return (None, 0, 0, f"{type(exc).__name__}: {exc}")


def _apply_decision_with_gate(
    bundle: ElementBundle,
    decision: StrategistDecision,
    index: ViewportSpatialIndex,
    cat_sizes: dict[str, TagSize],
) -> tuple[bool, dict[str, Any]]:
    """Execute LLM decision on bundle and accept ONLY if Validator Gate confirms improvement."""
    if decision.strategy == "keep":
        return (False, {"action": "keep"})

    el_ids = [e.id for e in bundle.elements]
    saved_items: list[PlacedItem] = []
    for eid in el_ids:
        it = index.remove_placement(eid)
        if it is not None:
            saved_items.append(it)

    old_placed = len(saved_items)
    old_cost = sum(it.cost for it in saved_items) + 250.0 * (len(bundle.elements) - old_placed)

    new_items: list[PlacedItem] = []

    if decision.strategy == "independent_reflow":
        sides = tuple(decision.preferred_sides) if decision.preferred_sides else (
            "left",
            "right",
            "bottom",
            "top",
        )
        for el in bundle.elements:
            cand = find_best_single_placement(
                index, el, cat_sizes[el.categoryId], preferred_sides=sides, wide_rescue=True
            )
            if cand is not None:
                new_items.append(commit_candidate(index, el, cand))

    elif decision.strategy == "split_two_sides" and len(bundle.elements) >= 2:
        mid = len(bundle.elements) // 2
        for sub_idx, sub_els in enumerate((bundle.elements[:mid], bundle.elements[mid:])):
            if len(sub_els) >= 2:
                sub_b = ElementBundle(
                    bundle_id=f"{bundle.bundle_id}_ai{sub_idx + 1}",
                    orientation=bundle.orientation,
                    elements=sub_els,
                    seg_info={e.id: bundle.seg_info[e.id] for e in sub_els},
                    overlap_lo=bundle.overlap_lo,
                    overlap_hi=bundle.overlap_hi,
                )
                gc = find_best_bundle_layout(sub_b, index, cat_sizes)
                if gc is not None:
                    new_items.extend(commit_group_candidate(index, gc, sub_b.bundle_id))
                    continue
            # Fallback to single placement for any leftover in subgroup
            for el in sub_els:
                cand = find_best_single_placement(index, el, cat_sizes[el.categoryId], wide_rescue=True)
                if cand is not None:
                    new_items.append(commit_candidate(index, el, cand))

    else:
        # Specific staircase_* or inline_* strategy requested by LLM
        gc = find_best_bundle_layout(
            bundle, index, cat_sizes, preferred_strategy=decision.strategy
        )
        if gc is not None:
            new_items.extend(commit_group_candidate(index, gc, bundle.bundle_id))

    new_placed = len(new_items)
    new_cost = sum(it.cost for it in new_items) + 250.0 * (len(bundle.elements) - new_placed)

    improved = (new_placed > old_placed) or (
        new_placed == old_placed and new_cost < old_cost - 1.0
    )

    if improved:
        return (
            True,
            {
                "action": decision.strategy,
                "old_placed": old_placed,
                "new_placed": new_placed,
                "old_cost": round(old_cost, 1),
                "new_cost": round(new_cost, 1),
            },
        )

    # Roll back strictly to previous deterministic placements
    for it in new_items:
        index.remove_placement(it.target_id)
    for it in saved_items:
        index.add_placement(it)
    return (
        False,
        {
            "action": decision.strategy,
            "rejected": True,
            "old_placed": old_placed,
            "new_placed": new_placed,
            "old_cost": round(old_cost, 1),
            "new_cost": round(new_cost, 1),
        },
    )


def refine_with_ai_strategist(
    state: SolveState,
    max_clusters: int = 8,
    client_override: Any | None = None,
) -> AIUsageReport:
    """Inspect top exception clusters using Qwen/OpenAI-compatible LLM and refine via Validator Gate."""
    load_dotenv()
    t0 = time.perf_counter()

    base_url = os.getenv("LLM_BASE_URL", "").strip()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "qwen-plus").strip() or "qwen-plus"

    report = AIUsageReport(
        enabled=False,
        provider_base_url=base_url or "(unset)",
        model=model,
    )

    if client_override is None:
        if not api_key:
            report.fallback_reason = "LLM_API_KEY is not set; fell back cleanly to deterministic solver."
            report.elapsed_sec = time.perf_counter() - t0
            return report
        from openai import OpenAI

        kwargs: dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        client = OpenAI(**kwargs)
    else:
        client = client_override

    report.enabled = True
    cat_sizes = {c.id: c.tagSize for c in state.challenge.settings.categories}

    # Rank candidate exception bundles across all viewports:
    # prioritize bundles with omitted elements, high model_hits, or long leaders
    scored_bundles: list[tuple[float, str, ElementBundle]] = []
    for vid, bundles in state.bundles_by_vp.items():
        index = state.indices[vid]
        for b in bundles:
            items = [index.placed[e.id] for e in b.elements if e.id in index.placed]
            omitted = len(b.elements) - len(items)
            hits = sum(it.model_hits for it in items)
            mean_len = sum(it.leader_length for it in items) / max(1, len(items))
            severity = 100.0 * omitted + 12.0 * hits + max(0.0, mean_len - 18.0)
            if severity > 15.0:
                scored_bundles.append((severity, vid, b))

    scored_bundles.sort(key=lambda x: x[0], reverse=True)
    selected = scored_bundles[:max_clusters]
    report.clusters_inspected = len(selected)

    for severity, vid, bundle in selected:
        index = state.indices[vid]
        cur_items = [index.placed[e.id] for e in bundle.elements if e.id in index.placed]
        cur_strat = state.bundle_strategies.get(bundle.bundle_id, "ungrouped_or_partial")
        payload = anonymize_bundle_summary(
            bundle, index, cat_sizes, cur_items, current_strategy=cur_strat
        )

        report.calls_made += 1
        decision, p_tok, c_tok, err = _call_llm_strategist(client, model, payload)
        report.prompt_tokens += p_tok
        report.completion_tokens += c_tok
        report.total_tokens += p_tok + c_tok

        if err or decision is None:
            report.calls_failed += 1
            report.decisions_log.append(
                {"bundle": bundle.bundle_id, "status": "failed", "error": err}
            )
            continue

        accepted, meta = _apply_decision_with_gate(bundle, decision, index, cat_sizes)
        if accepted:
            report.calls_accepted += 1
        else:
            report.calls_rejected_by_gate += 1

        report.decisions_log.append(
            {
                "bundle": bundle.bundle_id,
                "status": "accepted" if accepted else "rejected_or_kept",
                "rationale": decision.rationale,
                **meta,
            }
        )

    report.estimated_cost_usd = _estimate_cost_usd(
        model, report.prompt_tokens, report.completion_tokens
    )
    report.elapsed_sec = time.perf_counter() - t0
    return report
