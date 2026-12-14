"""Multi-stage geometric placement solver (Baseline v1 + Full Deterministic v2).

Stages in Deterministic v2:
1. Parallel bundle detection & crossing-free Inline/Staircase group placement.
2. Constrained-first single-element placement with anchor-segment optimization.
3. Wide-radius rescue + bump-and-relocate pass for omitted elements.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from shapely.geometry import LineString, box as shapely_box

from bes_placer.grouping import (
    ElementBundle,
    GroupCandidate,
    detect_bundles,
    find_best_bundle_layout,
)
from bes_placer.router import route_orthogonal_astar
from bes_placer.models import (
    Bounds,
    Challenge,
    Element,
    Placement,
    PlacementResult,
    Point,
    TagSize,
    tag_bounds,
)
from bes_placer.spatial import (
    PlacedItem,
    ViewportSpatialIndex,
    build_leader_variants,
    element_orientation,
    sample_anchors,
)


@dataclass
class CandidatePlacement:
    position: Point
    leader: list[Point]
    box: Bounds
    model_hits: int
    leader_length: float
    cost: float


@dataclass
class SolveState:
    """Mutable per-viewport solver state (shared with AI Strategist in hybrid mode)."""

    challenge: Challenge
    indices: dict[str, ViewportSpatialIndex] = field(default_factory=dict)
    bundles_by_vp: dict[str, list[ElementBundle]] = field(default_factory=dict)
    bundle_strategies: dict[str, str] = field(default_factory=dict)
    unplaced_by_vp: dict[str, list[Element]] = field(default_factory=dict)
    stats: dict[str, int] = field(default_factory=dict)

    def to_result(self) -> PlacementResult:
        placements: list[Placement] = []
        for idx in self.indices.values():
            for item in idx.placed.values():
                placements.append(item.placement)
        return PlacementResult(
            schemaVersion=self.challenge.snapshot.schemaVersion,
            snapshotId=self.challenge.snapshot.snapshotId,
            placements=placements,
        )


def _score_candidate(
    leader: list[Point],
    model_hits: int,
    leader_length: float,
    side: str,
) -> float:
    bends = max(0, len(leader) - 2)
    landing_bonus = 0.0
    if side in ("left", "right") and len(leader) >= 2:
        p_prev, p_end = leader[-2], leader[-1]
        if abs(p_end[1] - p_prev[1]) <= 1e-2 and abs(p_end[0] - p_prev[0]) >= 0.5:
            landing_bonus = 1.5
    side_penalty = 0.0 if side in ("left", "right") else 2.0
    return leader_length + 18.0 * model_hits + 1.8 * bends + side_penalty - landing_bonus


def _candidate_positions_around_anchor(
    anchor: Point,
    tag_size: TagSize,
    side: str,
    dist: float,
    perp_shift: float,
) -> Point:
    ax, ay = anchor
    w, h = tag_size.width, tag_size.height
    if side == "left":
        x = ax + dist
        y = ay - h * 0.5 + perp_shift
    elif side == "right":
        x = ax - dist - w
        y = ay - h * 0.5 + perp_shift
    elif side == "bottom":
        x = ax - w * 0.5 + perp_shift
        y = ay + dist
    else:
        x = ax - w * 0.5 + perp_shift
        y = ay - dist - h
    return (round(x, 4), round(y, 4))


def find_best_single_placement(
    index: ViewportSpatialIndex,
    element: Element,
    tag_size: TagSize,
    preferred_sides: tuple[str, ...] = ("left", "right", "bottom", "top"),
    wide_rescue: bool = False,
    ignore_targets: set[str] | None = None,
) -> CandidatePlacement | None:
    """Fast hybrid search: tight near-rings + vectorized static free-slot bank."""
    anchors = sample_anchors(element, max_points=11 if wide_rescue else 7)
    if not anchors:
        return None

    best: CandidatePlacement | None = None

    # Pass 1: ultra-fast near-anchor pockets (clean inline/orthogonal exits within 18mm)
    near_dists = (2.0, 4.5, 8.0, 13.0, 19.0)
    near_shifts = (0.0, 4.0, -4.0, 9.0, -9.0)
    for dist in near_dists:
        if best is not None and best.model_hits == 0 and best.cost < dist - 2.0:
            break
        for anchor in anchors[:5]:
            for side in preferred_sides:
                for shift in near_shifts:
                    pos = _candidate_positions_around_anchor(
                        anchor, tag_size, side, dist, shift
                    )
                    box = tag_bounds(pos, tag_size)
                    if not index.is_box_free(
                        box, clearance=0.30, ignore_targets=ignore_targets
                    ):
                        continue
                    for leader in build_leader_variants(anchor, box, side):
                        ok, hits, length = index.evaluate_leader(
                            leader, element.id, box, ignore_targets=ignore_targets
                        )
                        if not ok:
                            continue
                        cost = _score_candidate(leader, hits, length, side)
                        if best is None or cost < best.cost:
                            best = CandidatePlacement(
                                position=pos,
                                leader=leader,
                                box=box,
                                model_hits=hits,
                                leader_length=length,
                                cost=cost,
                            )
                            if hits == 0 and length <= 7.0:
                                return best

    if best is not None and best.model_hits == 0 and best.leader_length <= 20.0:
        return best

    # Pass 2: Query precomputed vectorized static free-slot bank (O(1) static check!)
    slots = index.get_static_free_slots(tag_size)
    if slots:
        import numpy as np

        slot_arr = np.asarray(slots, dtype=np.float64)
        anc_arr = np.asarray(anchors, dtype=np.float64)
        # Center of each slot
        cx = slot_arr[:, 0] + tag_size.width * 0.5
        cy = slot_arr[:, 1] + tag_size.height * 0.5
        # Minimum squared distance from each slot to any sampled anchor
        dx = cx[:, None] - anc_arr[None, :, 0]
        dy = cy[:, None] - anc_arr[None, :, 1]
        d2 = dx * dx + dy * dy
        min_anc_idx = np.argmin(d2, axis=1)
        min_d2 = d2[np.arange(len(slots)), min_anc_idx]

        # Sort slots by distance to nearest anchor, and inspect up to `target_free_checks`
        # actually dynamically-free slots (never truncating before finding open white space!)
        target_free_checks = 45 if wide_rescue else 25
        max_scan = 2500 if wide_rescue else 300
        if len(slots) > max_scan:
            top_idx = np.argpartition(min_d2, max_scan)[:max_scan]
            top_idx = top_idx[np.argsort(min_d2[top_idx])]
        else:
            top_idx = np.argsort(min_d2)

        dyn_clearance = 0.05 if wide_rescue else 0.20
        free_checked = 0
        for si in top_idx:
            dist_est = math.sqrt(float(min_d2[si]))
            if best is not None and best.model_hits == 0 and dist_est > best.cost + 8.0:
                break
            pos = slots[int(si)]
            box = tag_bounds(pos, tag_size)
            if not index.is_box_dynamically_free(
                box, clearance=dyn_clearance, ignore_targets=ignore_targets
            ):
                continue
            free_checked += 1
            if free_checked > target_free_checks and best is not None:
                break
            if free_checked > target_free_checks * 3:
                break

            # Try best anchor for this slot (plus 1 alternate anchor in rescue mode)
            a_idx = int(min_anc_idx[si])
            try_anchors = [anchors[a_idx]]
            if wide_rescue and len(anchors) > 1:
                alt = anchors[(a_idx + len(anchors) // 2) % len(anchors)]
                try_anchors.append(alt)

            for anchor in try_anchors:
                # Pick natural attachment sides facing the anchor first
                bcx = pos[0] + tag_size.width * 0.5
                bcy = pos[1] + tag_size.height * 0.5
                sides_order: list[str] = []
                sides_order.append("left" if anchor[0] <= bcx else "right")
                sides_order.append("bottom" if anchor[1] <= bcy else "top")
                if wide_rescue:
                    for s in ("left", "right", "bottom", "top"):
                        if s not in sides_order:
                            sides_order.append(s)

                for side in sides_order:
                    for leader in build_leader_variants(
                        anchor, box, side, include_detours=wide_rescue
                    ):
                        ok, hits, length = index.evaluate_leader(
                            leader, element.id, box, ignore_targets=ignore_targets
                        )
                        if not ok:
                            continue
                        cost = _score_candidate(leader, hits, length, side)
                        if best is None or cost < best.cost:
                            best = CandidatePlacement(
                                position=pos,
                                leader=leader,
                                box=box,
                                model_hits=hits,
                                leader_length=length,
                                cost=cost,
                            )
                            if hits == 0 and length <= 14.0:
                                return best

    return best


def commit_candidate(
    index: ViewportSpatialIndex,
    element: Element,
    cand: CandidatePlacement,
    group_id: str | None = None,
) -> PlacedItem:
    pl = Placement(
        targetId=element.id,
        position=cand.position,
        leader=cand.leader,
    )
    line = LineString(pl.leader)
    item = PlacedItem(
        target_id=element.id,
        element=element,
        placement=pl,
        box=cand.box,
        box_geom=shapely_box(*cand.box),
        leader_line=line,
        leader_bounds=line.bounds,
        model_hits=cand.model_hits,
        leader_length=cand.leader_length,
        cost=cand.cost,
        group_id=group_id,
    )
    index.add_placement(item)
    return item


def commit_group_candidate(
    index: ViewportSpatialIndex,
    group: GroupCandidate,
    bundle_id: str,
) -> list[PlacedItem]:
    items: list[PlacedItem] = []
    for el, pos, leader, box, hits, length in group.placements:
        cand = CandidatePlacement(
            position=pos,
            leader=leader,
            box=box,
            model_hits=hits,
            leader_length=length,
            cost=length + 18.0 * hits,
        )
        items.append(commit_candidate(index, el, cand, group_id=bundle_id))
    return items


def _try_place_bundle_with_split(
    bundle: ElementBundle,
    index: ViewportSpatialIndex,
    cat_sizes: dict[str, TagSize],
    preferred_strategy: str | None = None,
) -> tuple[list[Element], str | None]:
    """Attempt placing a bundle; if blocked and size >= 4, try splitting into two halves."""
    cand = find_best_bundle_layout(
        bundle, index, cat_sizes, preferred_strategy=preferred_strategy
    )
    if cand is not None:
        commit_group_candidate(index, cand, bundle.bundle_id)
        return (list(bundle.elements), cand.strategy)

    if len(bundle.elements) >= 4:
        mid = len(bundle.elements) // 2
        placed_els: list[Element] = []
        for sub_idx, sub_els in enumerate((bundle.elements[:mid], bundle.elements[mid:])):
            sub_bundle = ElementBundle(
                bundle_id=f"{bundle.bundle_id}_s{sub_idx + 1}",
                orientation=bundle.orientation,
                elements=sub_els,
                seg_info={e.id: bundle.seg_info[e.id] for e in sub_els},
                overlap_lo=bundle.overlap_lo,
                overlap_hi=bundle.overlap_hi,
            )
            sub_cand = find_best_bundle_layout(sub_bundle, index, cat_sizes)
            if sub_cand is not None:
                commit_group_candidate(index, sub_cand, sub_bundle.bundle_id)
                placed_els.extend(sub_els)
        if placed_els:
            return (placed_els, "split_bundle")

    return ([], None)


def _bump_and_relocate_rescue(
    index: ViewportSpatialIndex,
    element: Element,
    cat_sizes: dict[str, TagSize],
) -> bool:
    """Try temporarily lifting 1 nearby placed tag to place a stuck element, then re-place both."""
    anc = element.anchor
    if anc is None:
        return False
    tag_size = cat_sizes[element.categoryId]

    # Find up to 6 nearest placed tags
    nearby: list[tuple[float, str]] = []
    for tid, item in index.placed.items():
        cx = 0.5 * (item.box[0] + item.box[2])
        cy = 0.5 * (item.box[1] + item.box[3])
        d = math.hypot(cx - anc[0], cy - anc[1])
        if d <= 60.0:
            nearby.append((d, tid))
    nearby.sort(key=lambda x: x[0])

    for _, blocker_id in nearby[:6]:
        saved = index.remove_placement(blocker_id)
        if saved is None:
            continue
        cand_new = find_best_single_placement(index, element, tag_size, wide_rescue=True)
        if cand_new is not None:
            commit_candidate(index, element, cand_new)
            blocker_size = cat_sizes[saved.element.categoryId]
            cand_reloc = find_best_single_placement(
                index, saved.element, blocker_size, wide_rescue=True
            )
            if cand_reloc is not None:
                commit_candidate(index, saved.element, cand_reloc)
                return True
            # Roll back both
            index.remove_placement(element.id)
        index.add_placement(saved)

    return False


def _astar_rescue_placement(
    index: ViewportSpatialIndex,
    element: Element,
    tag_size: TagSize,
) -> CandidatePlacement | None:
    """Use orthogonal A* routing to reach nearby dynamically-free slots through crowded zones."""
    anchors = sample_anchors(element, max_points=7)
    slots = index.get_static_free_slots(tag_size)
    if not anchors or not slots:
        return None

    import numpy as np

    slot_arr = np.asarray(slots, dtype=np.float64)
    anc_arr = np.asarray(anchors, dtype=np.float64)
    cx = slot_arr[:, 0] + tag_size.width * 0.5
    cy = slot_arr[:, 1] + tag_size.height * 0.5
    dx = cx[:, None] - anc_arr[None, :, 0]
    dy = cy[:, None] - anc_arr[None, :, 1]
    d2 = dx * dx + dy * dy
    min_anc_idx = np.argmin(d2, axis=1)
    min_d2 = d2[np.arange(len(slots)), min_anc_idx]

    order = np.argsort(min_d2)
    best: CandidatePlacement | None = None
    free_checked = 0

    for si in order[:3500]:
        pos = slots[int(si)]
        box = tag_bounds(pos, tag_size)
        if not index.is_box_dynamically_free(box, clearance=0.05):
            continue
        free_checked += 1
        if free_checked > 22:
            break

        anc = anchors[int(min_anc_idx[si])]
        bcx = pos[0] + tag_size.width * 0.5
        bcy = pos[1] + tag_size.height * 0.5
        sides = (
            ("left" if anc[0] <= bcx else "right"),
            ("bottom" if anc[1] <= bcy else "top"),
        )
        for side in sides:
            routed = route_orthogonal_astar(
                index, anc, box, side, element.id, step=2.5, pad_mm=24.0
            )
            if routed is None:
                continue
            leader, hits, length = routed
            cost = _score_candidate(leader, hits, length, side)
            if best is None or cost < best.cost:
                best = CandidatePlacement(
                    position=pos,
                    leader=leader,
                    box=box,
                    model_hits=hits,
                    leader_length=length,
                    cost=cost,
                )
                if hits <= 2 and length <= 55.0:
                    return best

    return best


def solve_baseline(challenge: Challenge) -> PlacementResult:
    """Baseline v1 solver: single-element constrained-first placement (no grouping)."""
    cat_sizes = {c.id: c.tagSize for c in challenge.settings.categories}
    eligible = challenge.eligible_elements()

    by_vp: dict[str, list[Element]] = {}
    for el in eligible:
        by_vp.setdefault(el.viewportId or "__sheet__", []).append(el)

    all_placements: list[Placement] = []
    for vid, els in by_vp.items():
        index = ViewportSpatialIndex(challenge, vid)
        ordered = sorted(
            els,
            key=lambda e: (
                1 if (e.anchorRegion and e.anchorRegion.segments) else 0,
                element_orientation(e)[1],
                e.id,
            ),
        )
        for el in ordered:
            cand = find_best_single_placement(index, el, cat_sizes[el.categoryId])
            if cand is not None:
                all_placements.append(commit_candidate(index, el, cand).placement)

    return PlacementResult(
        schemaVersion=challenge.snapshot.schemaVersion,
        snapshotId=challenge.snapshot.snapshotId,
        placements=all_placements,
    )


def solve_deterministic(challenge: Challenge) -> SolveState:
    """Full Deterministic v2 solver: bundles (Inline/Staircase) + singles + rescue."""
    cat_sizes = {c.id: c.tagSize for c in challenge.settings.categories}
    eligible = challenge.eligible_elements()

    by_vp: dict[str, list[Element]] = {}
    for el in eligible:
        by_vp.setdefault(el.viewportId or "__sheet__", []).append(el)

    state = SolveState(
        challenge=challenge,
        stats={
            "bundles_detected": 0,
            "bundles_placed": 0,
            "elements_in_bundles": 0,
            "elements_single": 0,
            "elements_rescued": 0,
            "elements_omitted": 0,
        },
    )

    for vid, els in by_vp.items():
        index = ViewportSpatialIndex(challenge, vid)
        state.indices[vid] = index

        # Stage 1: Detect parallel bundles & place crossing-free Inline / Staircase groups
        bundles = detect_bundles(els, index)
        state.bundles_by_vp[vid] = bundles
        state.stats["bundles_detected"] += len(bundles)

        # Place larger bundles first while white space around parallel runs is still open
        placed_ids: set[str] = set()
        for bundle in sorted(bundles, key=lambda b: (-len(b.elements), b.bundle_id)):
            grp_placed, strat = _try_place_bundle_with_split(bundle, index, cat_sizes)
            if grp_placed:
                state.stats["bundles_placed"] += 1
                state.stats["elements_in_bundles"] += len(grp_placed)
                if strat:
                    state.bundle_strategies[bundle.bundle_id] = strat
                for e in grp_placed:
                    placed_ids.add(e.id)

        # Stage 2: Constrained-first single placement for remaining elements
        remaining = [e for e in els if e.id not in placed_ids]
        remaining.sort(
            key=lambda e: (
                1 if (e.anchorRegion and e.anchorRegion.segments) else 0,
                element_orientation(e)[1],
                e.id,
            )
        )

        still_unplaced: list[Element] = []
        for el in remaining:
            cand = find_best_single_placement(index, el, cat_sizes[el.categoryId])
            if cand is not None:
                commit_candidate(index, el, cand)
                state.stats["elements_single"] += 1
            else:
                still_unplaced.append(el)

        # Stage 3: Wide Rescue + A* Multi-Bend Routing + Bump-and-Relocate for stuck elements
        final_unplaced: list[Element] = []
        for el in still_unplaced:
            cand = find_best_single_placement(
                index, el, cat_sizes[el.categoryId], wide_rescue=True
            )
            if cand is not None:
                commit_candidate(index, el, cand)
                state.stats["elements_rescued"] += 1
                continue
            astar_cand = _astar_rescue_placement(index, el, cat_sizes[el.categoryId])
            if astar_cand is not None:
                commit_candidate(index, el, astar_cand)
                state.stats["elements_rescued"] += 1
                continue
            if _bump_and_relocate_rescue(index, el, cat_sizes):
                state.stats["elements_rescued"] += 1
                continue
            final_unplaced.append(el)

        state.unplaced_by_vp[vid] = final_unplaced
        state.stats["elements_omitted"] += len(final_unplaced)

    return state
