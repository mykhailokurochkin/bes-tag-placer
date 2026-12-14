"""Parallel bundle detection and crossing-free Inline / Staircase group layout.

Implements drafting patterns from Annotation_Pattern_Atlas.pdf:
- P01, P05, P13: Local grouping only; never pull distant bundles to a global margin.
- P03, P06, P28: Split groups separated by solid barriers.
- P07, P12, P14, P27: Crossing-free monotone ordering for staircase & inline columns.
- P09: Slide anchors along anchorRegion.segments to shorten leaders and exit cleanly.
- P15: Cap subgroup size to avoid transitive chaining.
- P24: Horizontal landings on side-attached tags.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from shapely.geometry import LineString, box as shapely_box

from bes_placer.models import Bounds, Element, Point, TagSize, side_midpoints, tag_bounds
from bes_placer.spatial import (
    ViewportSpatialIndex,
    element_primary_segment,
    point_on_segment_at_coord,
)


@dataclass
class ElementBundle:
    bundle_id: str
    orientation: str  # 'V' or 'H'
    elements: list[Element]
    # Primary segment info per element: (length, p0, p1)
    seg_info: dict[str, tuple[float, Point, Point]]
    overlap_lo: float  # shared Y min (for V) or shared X min (for H)
    overlap_hi: float  # shared Y max (for V) or shared X max (for H)


@dataclass
class GroupCandidate:
    strategy: str  # e.g. 'staircase_left_below', 'inline_right', ...
    side: str  # 'left' or 'right' (which side of the tag the leader attaches to)
    placements: list[tuple[Element, Point, list[Point], Bounds, int, float]]
    total_cost: float
    total_model_hits: int
    mean_leader_length: float


def detect_bundles(
    elements: list[Element],
    index: ViewportSpatialIndex,
    max_lateral_gap: float = 15.0,
    min_overlap: float = 2.0,
    max_group_size: int = 6,
) -> list[ElementBundle]:
    """Detect clean local parallel bundles of vertical or horizontal runs."""
    v_items: list[tuple[float, float, float, Element, Point, Point, float]] = []
    h_items: list[tuple[float, float, float, Element, Point, Point, float]] = []

    for el in elements:
        if not (el.anchorRegion and el.anchorRegion.segments):
            continue
        orient, seg_len, p0, p1 = element_primary_segment(el)
        if seg_len < 3.0:
            continue
        if orient == "V":
            x_mid = 0.5 * (p0[0] + p1[0])
            y_lo, y_hi = min(p0[1], p1[1]), max(p0[1], p1[1])
            v_items.append((x_mid, y_lo, y_hi, el, p0, p1, seg_len))
        elif orient == "H":
            y_mid = 0.5 * (p0[1] + p1[1])
            x_lo, x_hi = min(p0[0], p1[0]), max(p0[0], p1[0])
            h_items.append((y_mid, x_lo, x_hi, el, p0, p1, seg_len))

    bundles: list[ElementBundle] = []
    bid = 0

    def _cluster_axis(
        items: list[tuple[float, float, float, Element, Point, Point, float]],
        orient: str,
    ) -> None:
        nonlocal bid
        # Sort by lateral coordinate (x for V, y for H)
        items.sort(key=lambda t: (t[0], t[1]))
        used: set[int] = set()

        for i in range(len(items)):
            if i in used:
                continue
            lat_i, lo_i, hi_i, el_i, p0_i, p1_i, len_i = items[i]
            group_idxs = [i]
            cur_lat = lat_i
            cur_lo, cur_hi = lo_i, hi_i

            for j in range(i + 1, len(items)):
                if j in used:
                    continue
                lat_j, lo_j, hi_j, el_j, p0_j, p1_j, len_j = items[j]
                if lat_j - cur_lat > max_lateral_gap:
                    break
                # Total span cap to prevent wide transitive chains (P15)
                if lat_j - lat_i > max_lateral_gap * 2.5:
                    break
                new_lo = max(cur_lo, lo_j)
                new_hi = min(cur_hi, hi_j)
                if new_hi - new_lo < min_overlap:
                    continue

                # Check barrier between previous element and candidate (P03, P28)
                mid_long = 0.5 * (new_lo + new_hi)
                prev_lat = items[group_idxs[-1]][0]
                if orient == "V":
                    pt_a, pt_b = (prev_lat, mid_long), (lat_j, mid_long)
                else:
                    pt_a, pt_b = (mid_long, prev_lat), (mid_long, lat_j)

                group_owners = {items[idx][3].id for idx in group_idxs} | {el_j.id}
                if index.has_barrier_between(pt_a, pt_b, ignore_owners=group_owners):
                    continue

                group_idxs.append(j)
                cur_lat = lat_j
                cur_lo, cur_hi = new_lo, new_hi
                if len(group_idxs) >= max_group_size:
                    break

            if len(group_idxs) >= 2:
                for idx in group_idxs:
                    used.add(idx)
                bid += 1
                grp_els = [items[idx][3] for idx in group_idxs]
                seg_info = {
                    items[idx][3].id: (items[idx][6], items[idx][4], items[idx][5])
                    for idx in group_idxs
                }
                bundles.append(
                    ElementBundle(
                        bundle_id=f"B{bid:03d}_{orient}",
                        orientation=orient,
                        elements=grp_els,
                        seg_info=seg_info,
                        overlap_lo=cur_lo,
                        overlap_hi=cur_hi,
                    )
                )

    _cluster_axis(v_items, "V")
    _cluster_axis(h_items, "H")
    return bundles


def _validate_group_layout(
    index: ViewportSpatialIndex,
    proposals: list[tuple[Element, Point, list[Point], Bounds]],
    strategy: str,
    side: str,
    clearance: float = 0.30,
    ignore_targets: set[str] | None = None,
) -> GroupCandidate | None:
    """Atomically validate all boxes & leaders of a candidate group layout."""
    box_geoms = []
    for _, _, _, box in proposals:
        if not index.is_box_free(box, clearance=clearance, ignore_targets=ignore_targets):
            return None
        box_geoms.append(shapely_box(*box))

    # Check pairwise box non-overlap within group
    for i in range(len(box_geoms)):
        for j in range(i + 1, len(box_geoms)):
            if box_geoms[i].intersects(box_geoms[j]):
                return None

    placed_leaders: list[LineString] = []
    out: list[tuple[Element, Point, list[Point], Bounds, int, float]] = []
    total_hits = 0
    total_len = 0.0
    total_bends = 0

    for idx, (el, pos, leader, box) in enumerate(proposals):
        other_boxes = [bg for k, bg in enumerate(box_geoms) if k != idx]
        ok, hits, length = index.evaluate_leader(
            leader,
            el.id,
            box,
            ignore_targets=ignore_targets,
            extra_boxes=other_boxes,
            extra_leaders=placed_leaders,
        )
        if not ok:
            return None
        placed_leaders.append(LineString(leader))
        total_hits += hits
        total_len += length
        total_bends += max(0, len(leader) - 2)
        out.append((el, pos, leader, box, hits, length))

    n = len(out)
    # Group alignment bonus: cohesive staircase/inline layout beats scattered tags (P02, P11)
    alignment_bonus = 3.5 * n
    total_cost = total_len + 18.0 * total_hits + 1.5 * total_bends - alignment_bonus
    return GroupCandidate(
        strategy=strategy,
        side=side,
        placements=out,
        total_cost=total_cost,
        total_model_hits=total_hits,
        mean_leader_length=total_len / max(1, n),
    )


def find_best_bundle_layout(
    bundle: ElementBundle,
    index: ViewportSpatialIndex,
    cat_sizes: dict[str, TagSize],
    preferred_strategy: str | None = None,
    ignore_targets: set[str] | None = None,
) -> GroupCandidate | None:
    """Evaluate crossing-free Inline and Staircase layouts for a parallel bundle."""
    els = bundle.elements
    n = len(els)
    if n < 2:
        return None

    max_w = max(cat_sizes[e.categoryId].width for e in els)
    max_h = max(cat_sizes[e.categoryId].height for e in els)
    row_step = max_h + 1.4  # crisp vertical clearance (P17)
    best: GroupCandidate | None = None

    def _consider(cand: GroupCandidate | None) -> None:
        nonlocal best
        if cand is None:
            return
        if preferred_strategy and cand.strategy == preferred_strategy:
            cand.total_cost -= 8.0  # honor AI strategist hint when geometrically valid
        if best is None or cand.total_cost < best.total_cost:
            best = cand

    if bundle.orientation == "V":
        # Elements are already sorted left-to-right by x
        xs = [0.5 * (bundle.seg_info[e.id][1][0] + bundle.seg_info[e.id][2][0]) for e in els]
        x_min, x_max = xs[0], xs[-1]
        y_lo, y_hi = bundle.overlap_lo, bundle.overlap_hi
        y_mid = 0.5 * (y_lo + y_hi)

        # Candidate anchor Y bands: bottom exit, top exit, middle (P14, P09)
        y_anchors = [y_lo + 0.5, y_hi - 0.5, y_mid]
        offsets_x = (3.5, 7.0, 12.0, 20.0, 32.0)
        offsets_y = (2.5, 6.0, 11.0, 18.0)

        # 1. Staircase layouts (Left/Right × Below/Above) — crossing-free by construction!
        for side_dir in ("left", "right"):
            # side_dir='left' -> tags sit LEFT of x_min, leaders attach to tag 'right' midpoint
            attach_side = "right" if side_dir == "left" else "left"
            for vert_dir in ("below", "above"):
                strat = f"staircase_{side_dir}_{vert_dir}"
                y_anchor_list = [y_lo + 0.4, y_mid] if vert_dir == "below" else [y_hi - 0.4, y_mid]
                for y_anc in y_anchor_list:
                    # Compute exact anchor on each vertical segment at y_anc
                    anchors: list[Point] = []
                    valid_anc = True
                    for e in els:
                        _, p0, p1 = bundle.seg_info[e.id]
                        pt = point_on_segment_at_coord(p0, p1, "y", y_anc)
                        if pt is None:
                            valid_anc = False
                            break
                        anchors.append(pt)
                    if not valid_anc:
                        continue

                    # Crossing-free row ordering (P12, P14):
                    # - left+below:  x_0 (leftmost) -> top row (idx 0), x_{n-1} -> bottom row (idx n-1)
                    # - left+above:  x_0 (leftmost) -> bottom row (idx 0), x_{n-1} -> top row (idx n-1)
                    # - right+below: x_{n-1} (rightmost) -> top row (idx 0), x_0 -> bottom row (idx n-1)
                    # - right+above: x_{n-1} (rightmost) -> bottom row (idx 0), x_0 -> top row (idx n-1)
                    order = list(range(n)) if side_dir == "left" else list(range(n - 1, -1, -1))

                    for ox in offsets_x:
                        col_x = (x_min - ox - max_w) if side_dir == "left" else (x_max + ox)
                        for oy in offsets_y:
                            proposals = []
                            for rank, el_idx in enumerate(order):
                                el = els[el_idx]
                                ts = cat_sizes[el.categoryId]
                                anc = anchors[el_idx]
                                if vert_dir == "below":
                                    ty = y_anc - oy - ts.height - rank * row_step
                                else:
                                    ty = y_anc + oy + rank * row_step
                                # Right-align boxes when on left side, left-align when on right side
                                tx = (col_x + (max_w - ts.width)) if side_dir == "left" else col_x
                                pos = (round(tx, 4), round(ty, 4))
                                box = tag_bounds(pos, ts)
                                attach = side_midpoints(box)[attach_side]
                                leader = [anc, (anc[0], attach[1]), attach]
                                proposals.append((el, pos, leader, box))
                            _consider(
                                _validate_group_layout(
                                    index,
                                    proposals,
                                    strategy=strat,
                                    side=attach_side,
                                    ignore_targets=ignore_targets,
                                )
                            )
                            if best is not None and best.total_model_hits == 0 and best.mean_leader_length < 18.0:
                                return best

        # 2. Inline layouts (Left / Right) when overlap span can fit all rows
        needed_h = (n - 1) * row_step + max_h
        if (y_hi - y_lo) >= needed_h - 1.0:
            base_ys = [
                y_mid - needed_h * 0.5,
                y_lo + 0.5,
                y_hi - needed_h - 0.5,
            ]
            for side_dir in ("right", "left"):
                attach_side = "left" if side_dir == "right" else "right"
                strat = f"inline_{side_dir}"
                for ox in (3.0, 6.5, 11.0, 18.0):
                    col_x = (x_max + ox) if side_dir == "right" else (x_min - ox - max_w)
                    for base_y in base_ys:
                        proposals = []
                        ok_anc = True
                        for idx, el in enumerate(els):
                            ts = cat_sizes[el.categoryId]
                            tx = (col_x + (max_w - ts.width)) if side_dir == "left" else col_x
                            ty = base_y + idx * row_step
                            pos = (round(tx, 4), round(ty, 4))
                            box = tag_bounds(pos, ts)
                            attach = side_midpoints(box)[attach_side]
                            _, p0, p1 = bundle.seg_info[el.id]
                            anc = point_on_segment_at_coord(p0, p1, "y", attach[1])
                            if anc is None:
                                ok_anc = False
                                break
                            leader = [anc, attach]
                            proposals.append((el, pos, leader, box))
                        if ok_anc:
                            _consider(
                                _validate_group_layout(
                                    index,
                                    proposals,
                                    strategy=strat,
                                    side=attach_side,
                                    ignore_targets=ignore_targets,
                                )
                            )

    elif bundle.orientation == "H":
        # Elements are sorted bottom-to-top by y
        ys = [0.5 * (bundle.seg_info[e.id][1][1] + bundle.seg_info[e.id][2][1]) for e in els]
        y_min, y_max = ys[0], ys[-1]
        x_lo, x_hi = bundle.overlap_lo, bundle.overlap_hi
        x_mid = 0.5 * (x_lo + x_hi)

        # 1. Inline outer-face exits (Left / Right of the horizontal run ends — P09, P27!)
        for side_dir in ("right", "left"):
            attach_side = "left" if side_dir == "right" else "right"
            strat = f"inline_{side_dir}"
            # Anchor at outer end of each run
            anchors = []
            for e in els:
                _, p0, p1 = bundle.seg_info[e.id]
                anc = p1 if side_dir == "right" else p0
                anchors.append((round(anc[0], 4), round(anc[1], 4)))
            ref_x = max(a[0] for a in anchors) if side_dir == "right" else min(a[0] for a in anchors)
            mid_y = 0.5 * (y_min + y_max)
            total_h = (n - 1) * row_step + max_h

            for ox in (3.5, 7.0, 12.0, 20.0, 32.0):
                col_x = (ref_x + ox) if side_dir == "right" else (ref_x - ox - max_w)
                for y_shift in (0.0, 6.0, -6.0, 14.0, -14.0):
                    base_y = mid_y - total_h * 0.5 + y_shift
                    proposals = []
                    for idx, el in enumerate(els):
                        ts = cat_sizes[el.categoryId]
                        tx = (col_x + (max_w - ts.width)) if side_dir == "left" else col_x
                        ty = base_y + idx * row_step
                        pos = (round(tx, 4), round(ty, 4))
                        box = tag_bounds(pos, ts)
                        attach = side_midpoints(box)[attach_side]
                        anc = anchors[idx]
                        if abs(anc[1] - attach[1]) <= 0.15:
                            leader = [anc, attach]
                        else:
                            # Short horizontal landing (P24)
                            sign = -1.0 if attach_side == "left" else 1.0
                            shoulder = (round(attach[0] + sign * min(2.5, ox * 0.45), 4), attach[1])
                            leader = [anc, shoulder, attach]
                        proposals.append((el, pos, leader, box))
                    _consider(
                        _validate_group_layout(
                            index,
                            proposals,
                            strategy=strat,
                            side=attach_side,
                            ignore_targets=ignore_targets,
                        )
                    )
                    if best is not None and best.total_model_hits == 0 and best.mean_leader_length < 18.0:
                        return best

        # 2. Staircase above / below horizontal runs with staggered anchors (P07 & staircase_annotation.webp!)
        stagger = min(4.0, max(1.8, (x_hi - x_lo) / max(1, n + 1)))
        if (x_hi - x_lo) >= stagger * (n - 1) + 1.0:
            x_centers = [x_mid, x_lo + stagger * n * 0.6, x_hi - stagger * n * 0.6]
            for vert_dir in ("above", "below"):
                for side_dir in ("right", "left"):
                    attach_side = "left" if side_dir == "right" else "right"
                    strat = f"staircase_{side_dir}_{vert_dir}"
                    for xc in x_centers:
                        x_start = xc - 0.5 * stagger * (n - 1)
                        # Crossing-free stagger:
                        # - above+right: top run (y_{n-1}) gets rightmost x & bottom tag row;
                        #                bottom run (y_0) gets leftmost x & top tag row!
                        # - above+left:  top run gets leftmost x & bottom tag row;
                        #                bottom run gets rightmost x & top tag row!
                        # - below+right: bottom run (y_0) gets rightmost x & top tag row;
                        #                top run (y_{n-1}) gets leftmost x & bottom tag row!
                        # - below+left:  bottom run gets leftmost x & top tag row;
                        #                top run gets rightmost x & bottom tag row!
                        if vert_dir == "above":
                            # order from closest-to-runs (top run y_{n-1}) to farthest (y_0)
                            el_order = list(range(n - 1, -1, -1))
                        else:
                            el_order = list(range(n))

                        for ox in (4.0, 9.0, 16.0):
                            for oy in (3.0, 7.5, 14.0):
                                proposals = []
                                ok_anc = True
                                for rank, el_idx in enumerate(el_order):
                                    el = els[el_idx]
                                    ts = cat_sizes[el.categoryId]
                                    # Innermost rank gets x closest to the tag column
                                    if side_dir == "right":
                                        x_anc = x_start + (n - 1 - rank) * stagger
                                        col_x = x_start + (n - 1) * stagger + ox
                                        tx = col_x
                                    else:
                                        x_anc = x_start + rank * stagger
                                        col_x = x_start - ox - max_w
                                        tx = col_x + (max_w - ts.width)

                                    _, p0, p1 = bundle.seg_info[el.id]
                                    anc = point_on_segment_at_coord(p0, p1, "x", x_anc)
                                    if anc is None:
                                        ok_anc = False
                                        break
                                    if vert_dir == "above":
                                        ty = y_max + oy + rank * row_step
                                    else:
                                        ty = y_min - oy - ts.height - rank * row_step
                                    pos = (round(tx, 4), round(ty, 4))
                                    box = tag_bounds(pos, ts)
                                    attach = side_midpoints(box)[attach_side]
                                    leader = [anc, (anc[0], attach[1]), attach]
                                    proposals.append((el, pos, leader, box))
                                if ok_anc:
                                    _consider(
                                        _validate_group_layout(
                                            index,
                                            proposals,
                                            strategy=strat,
                                            side=attach_side,
                                            ignore_targets=ignore_targets,
                                        )
                                    )

    return best
