"""Independent geometric validator and quality scorer for BES tag placements.

Verifies all hard constraints from the BES AI Challenge specification and
computes readability metrics aligned with Annotation_Pattern_Atlas.pdf.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

from shapely.geometry import LineString, Point as ShapelyPoint, box as shapely_box
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from bes_placer.loader import element_geometries, existing_tag_geometries
from bes_placer.models import (
    Bounds,
    Challenge,
    Element,
    Placement,
    PlacementResult,
    Point,
    side_midpoints,
    tag_bounds,
)

EPS_BOUND = 1e-3
EPS_ANCHOR = 1.5e-2
EPS_ATTACH = 1.5e-2


def point_to_segment_distance(p: Point, a: Point, b: Point) -> float:
    vx = b[0] - a[0]
    vy = b[1] - a[1]
    d2 = vx * vx + vy * vy
    if d2 <= 1e-12:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    t = max(0.0, min(1.0, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / d2))
    qx = a[0] + t * vx
    qy = a[1] + t * vy
    return math.hypot(p[0] - qx, p[1] - qy)


def is_valid_anchor(pt: Point, element: Element, tol: float = EPS_ANCHOR) -> bool:
    if element.anchor is not None:
        if math.hypot(pt[0] - element.anchor[0], pt[1] - element.anchor[1]) <= tol:
            return True
    if element.anchorRegion is not None:
        for a, b in element.anchorRegion.segments:
            if point_to_segment_distance(pt, a, b) <= tol:
                return True
    return False


def attached_side(pt: Point, box: Bounds, tol: float = EPS_ATTACH) -> str | None:
    for side, mid in side_midpoints(box).items():
        if math.hypot(pt[0] - mid[0], pt[1] - mid[1]) <= tol:
            return side
    return None


def polyline_length(pts: list[Point]) -> float:
    return sum(
        math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
        for i in range(1, len(pts))
    )


def box_inside(inner: Bounds, outer: Bounds, tol: float = EPS_BOUND) -> bool:
    return (
        inner[0] >= outer[0] - tol
        and inner[1] >= outer[1] - tol
        and inner[2] <= outer[2] + tol
        and inner[3] <= outer[3] + tol
    )


def point_inside(pt: Point, outer: Bounds, tol: float = EPS_BOUND) -> bool:
    return (
        outer[0] - tol <= pt[0] <= outer[2] + tol
        and outer[1] - tol <= pt[1] <= outer[3] + tol
    )


@dataclass
class ValidationReport:
    snapshot_id: str
    eligible_count: int
    placed_count: int
    omitted_count: int
    coverage_pct: float

    # Hard defect counts (must all be 0 for a geometrically valid solution)
    duplicate_targets: int = 0
    ineligible_targets: int = 0
    body_outside_view: int = 0
    body_outside_sheet: int = 0
    leader_outside_view: int = 0
    leader_outside_sheet: int = 0
    off_anchor: int = 0
    bad_attachment: int = 0
    body_model_overlaps: int = 0
    body_existing_overlaps: int = 0
    body_body_overlaps: int = 0
    leader_own_body: int = 0
    leader_other_body: int = 0
    leader_existing_contacts: int = 0
    leader_leader_intersections: int = 0

    # Soft readability metrics
    leaders_touching_other_geometry: int = 0
    mean_leader_length_mm: float = 0.0
    p95_leader_length_mm: float = 0.0
    max_leader_length_mm: float = 0.0
    mean_bends: float = 0.0
    horizontal_landing_pct: float = 0.0

    # Per-target defect details (capped for concise reporting)
    defect_samples: list[str] = field(default_factory=list)
    defective_target_ids: set[str] = field(default_factory=set)

    @property
    def total_hard_defects(self) -> int:
        return (
            self.duplicate_targets
            + self.ineligible_targets
            + self.body_outside_view
            + self.body_outside_sheet
            + self.leader_outside_view
            + self.leader_outside_sheet
            + self.off_anchor
            + self.bad_attachment
            + self.body_model_overlaps
            + self.body_existing_overlaps
            + self.body_body_overlaps
            + self.leader_own_body
            + self.leader_other_body
            + self.leader_existing_contacts
            + self.leader_leader_intersections
        )

    @property
    def is_valid(self) -> bool:
        return self.total_hard_defects == 0

    def summary_dict(self) -> dict:
        return {
            "snapshotId": self.snapshot_id,
            "eligible": self.eligible_count,
            "placed": self.placed_count,
            "omitted": self.omitted_count,
            "coverage_pct": round(self.coverage_pct, 2),
            "is_valid": self.is_valid,
            "total_hard_defects": self.total_hard_defects,
            "hard_defects": {
                "duplicate_targets": self.duplicate_targets,
                "ineligible_targets": self.ineligible_targets,
                "body_outside_view": self.body_outside_view,
                "body_outside_sheet": self.body_outside_sheet,
                "leader_outside_view": self.leader_outside_view,
                "leader_outside_sheet": self.leader_outside_sheet,
                "off_anchor": self.off_anchor,
                "bad_attachment": self.bad_attachment,
                "body_model_overlaps": self.body_model_overlaps,
                "body_existing_overlaps": self.body_existing_overlaps,
                "body_body_overlaps": self.body_body_overlaps,
                "leader_own_body": self.leader_own_body,
                "leader_other_body": self.leader_other_body,
                "leader_existing_contacts": self.leader_existing_contacts,
                "leader_leader_intersections": self.leader_leader_intersections,
            },
            "soft_metrics": {
                "leaders_touching_other_geometry": self.leaders_touching_other_geometry,
                "mean_leader_length_mm": round(self.mean_leader_length_mm, 2),
                "p95_leader_length_mm": round(self.p95_leader_length_mm, 2),
                "max_leader_length_mm": round(self.max_leader_length_mm, 2),
                "mean_bends": round(self.mean_bends, 2),
                "horizontal_landing_pct": round(self.horizontal_landing_pct, 2),
            },
        }


def validate_result(challenge: Challenge, result: PlacementResult) -> ValidationReport:
    """Run full geometric validation and readability scoring on a PlacementResult."""
    snap = challenge.snapshot
    sett = challenge.settings

    if result.schemaVersion != snap.schemaVersion or result.snapshotId != snap.snapshotId:
        raise ValueError("Result schemaVersion/snapshotId does not match snapshot")

    cat_map = challenge.category_map()
    vp_map = challenge.viewport_map()
    eligible_list = challenge.eligible_elements()
    eligible_map = {e.id: e for e in eligible_list}

    report = ValidationReport(
        snapshot_id=snap.snapshotId,
        eligible_count=len(eligible_list),
        placed_count=0,
        omitted_count=0,
        coverage_pct=0.0,
    )

    def _record_defect(tid: str, msg: str) -> None:
        report.defective_target_ids.add(tid)
        if len(report.defect_samples) < 30:
            report.defect_samples.append(f"{tid}: {msg}")

    # Build per-viewport obstacle STRtrees
    vp_obstacle_geoms: dict[str, list[BaseGeometry]] = {}
    vp_obstacle_owners: dict[str, list[str]] = {}

    for el in snap.elements:
        if el.source == "link" and sett.placement.ignoreLinkedElements:
            continue
        vid = el.viewportId or "__sheet__"
        geoms = element_geometries(el)
        if not geoms:
            continue
        vp_obstacle_geoms.setdefault(vid, []).extend(geoms)
        vp_obstacle_owners.setdefault(vid, []).extend([el.id] * len(geoms))

    vp_obstacle_trees: dict[str, STRtree] = {
        vid: STRtree(geoms) for vid, geoms in vp_obstacle_geoms.items() if geoms
    }

    # Build per-viewport existing tag trees
    vp_existing_bodies: dict[str, list[BaseGeometry]] = {}
    vp_existing_leaders: dict[str, list[BaseGeometry]] = {}
    for et in snap.existingTags:
        vid = et.viewportId or "__sheet__"
        bodies, leaders = existing_tag_geometries(et)
        if bodies:
            vp_existing_bodies.setdefault(vid, []).extend(bodies)
        if leaders:
            vp_existing_leaders.setdefault(vid, []).extend(leaders)

    vp_existing_body_trees = {
        vid: STRtree(g) for vid, g in vp_existing_bodies.items() if g
    }
    vp_existing_leader_trees = {
        vid: STRtree(g) for vid, g in vp_existing_leaders.items() if g
    }

    seen_targets: set[str] = set()
    valid_placements: list[tuple[Placement, Element, Bounds, BaseGeometry, LineString]] = []
    lengths: list[float] = []
    bends_list: list[int] = []
    side_attached = 0
    horiz_landing = 0

    for pl in result.placements:
        tid = pl.targetId
        if tid in seen_targets:
            report.duplicate_targets += 1
            _record_defect(tid, "duplicate targetId")
            continue
        seen_targets.add(tid)

        el = eligible_map.get(tid)
        if el is None:
            report.ineligible_targets += 1
            _record_defect(tid, "target is not an eligible host element")
            continue

        cat = cat_map[el.categoryId]
        box = tag_bounds(pl.position, cat.tagSize)
        box_geom = shapely_box(*box)
        leader_line = LineString(pl.leader)
        vid = el.viewportId or "__sheet__"
        vp_bounds = vp_map[vid].bounds if vid in vp_map else snap.bounds

        # 1. Sheet and viewport bounds
        if not box_inside(box, snap.bounds):
            report.body_outside_sheet += 1
            _record_defect(tid, "body outside sheet")
        if not box_inside(box, vp_bounds):
            report.body_outside_view += 1
            _record_defect(tid, "body outside viewport")

        if any(not point_inside(pt, snap.bounds) for pt in pl.leader):
            report.leader_outside_sheet += 1
            _record_defect(tid, "leader outside sheet")
        if any(not point_inside(pt, vp_bounds) for pt in pl.leader):
            report.leader_outside_view += 1
            _record_defect(tid, "leader outside viewport")

        # 2. Anchor validity & attachment midpoint
        if not is_valid_anchor(pl.leader[0], el):
            report.off_anchor += 1
            _record_defect(tid, "leader start is not on anchor or anchorRegion")

        side = attached_side(pl.leader[-1], box)
        if side is None:
            report.bad_attachment += 1
            _record_defect(tid, "leader end is not at a tag side midpoint")
        else:
            if side in ("left", "right"):
                side_attached += 1
                p_prev, p_end = pl.leader[-2], pl.leader[-1]
                if abs(p_end[1] - p_prev[1]) <= 1e-2 and abs(p_end[0] - p_prev[0]) >= 0.5:
                    horiz_landing += 1

        # 3. Body vs model geometry (including host element and fills with holes)
        tree = vp_obstacle_trees.get(vid)
        if tree is not None:
            geoms = vp_obstacle_geoms[vid]
            for idx in tree.query(box_geom):
                if box_geom.intersects(geoms[idx]):
                    report.body_model_overlaps += 1
                    _record_defect(tid, "body overlaps model geometry")
                    break

        # 4. Body vs existing annotations
        eb_tree = vp_existing_body_trees.get(vid)
        el_tree = vp_existing_leader_trees.get(vid)
        hit_existing = False
        if eb_tree is not None:
            for idx in eb_tree.query(box_geom):
                if box_geom.intersects(vp_existing_bodies[vid][idx]):
                    hit_existing = True
                    break
        if not hit_existing and el_tree is not None:
            for idx in el_tree.query(box_geom):
                if box_geom.intersects(vp_existing_leaders[vid][idx]):
                    hit_existing = True
                    break
        if hit_existing:
            report.body_existing_overlaps += 1
            _record_defect(tid, "body overlaps existing annotation")

        # 5. Leader vs own body interior
        # A valid leader only touches its own tag body at the exact attachment point.
        if leader_line.length > 1e-6:
            shrunk_box = box_geom.buffer(-1e-3)
            if not shrunk_box.is_empty and leader_line.intersects(shrunk_box):
                report.leader_own_body += 1
                _record_defect(tid, "leader passes through own tag body")

        # 6. Leader vs existing annotations
        hit_ex_leader = False
        if eb_tree is not None:
            for idx in eb_tree.query(leader_line):
                if leader_line.intersects(vp_existing_bodies[vid][idx]):
                    hit_ex_leader = True
                    break
        if not hit_ex_leader and el_tree is not None:
            for idx in el_tree.query(leader_line):
                if leader_line.intersects(vp_existing_leaders[vid][idx]):
                    hit_ex_leader = True
                    break
        if hit_ex_leader:
            report.leader_existing_contacts += 1
            _record_defect(tid, "leader touches existing annotation")

        # 7. Soft metric: leader touching unrelated model geometry
        if tree is not None:
            geoms = vp_obstacle_geoms[vid]
            owners = vp_obstacle_owners[vid]
            anchor_pt = ShapelyPoint(pl.leader[0])
            for idx in tree.query(leader_line):
                if owners[idx] == tid:
                    continue
                if leader_line.intersects(geoms[idx]):
                    # Ignore incidental contact right at the anchor point (e.g. fitting touching conduit)
                    inter = leader_line.intersection(geoms[idx])
                    if inter.distance(anchor_pt) > 0.15 or inter.length > 0.2:
                        report.leaders_touching_other_geometry += 1
                        break

        lengths.append(polyline_length(pl.leader))
        bends_list.append(max(0, len(pl.leader) - 2))
        valid_placements.append((pl, el, box, box_geom, leader_line))

    # Pairwise checks across placed tags (grouped by viewport for speed)
    by_vp: dict[str, list[tuple[Placement, Element, Bounds, BaseGeometry, LineString]]] = {}
    for item in valid_placements:
        vid = item[1].viewportId or "__sheet__"
        by_vp.setdefault(vid, []).append(item)

    for vid, items in by_vp.items():
        if len(items) < 2:
            continue
        boxes = [it[3] for it in items]
        leaders = [it[4] for it in items]
        tids = [it[0].targetId for it in items]

        box_tree = STRtree(boxes)
        leader_tree = STRtree(leaders)

        # Body vs body overlaps
        seen_body_pairs: set[tuple[int, int]] = set()
        for i, b in enumerate(boxes):
            for j in box_tree.query(b):
                if j <= i:
                    continue
                pair = (i, j)
                if pair in seen_body_pairs:
                    continue
                if b.intersects(boxes[j]):
                    seen_body_pairs.add(pair)
                    report.body_body_overlaps += 1
                    _record_defect(tids[i], f"body overlaps {tids[j]}")

        # Leader vs other tag body
        for i, l in enumerate(leaders):
            for j in box_tree.query(l):
                if j == i:
                    continue
                if l.intersects(boxes[j]):
                    report.leader_other_body += 1
                    _record_defect(tids[i], f"leader passes through tag {tids[j]}")

        # Leader vs leader intersections (including collinear overlaps, P23)
        seen_leader_pairs: set[tuple[int, int]] = set()
        for i, l in enumerate(leaders):
            for j in leader_tree.query(l):
                if j <= i:
                    continue
                pair = (i, j)
                if pair in seen_leader_pairs:
                    continue
                if l.intersects(leaders[j]):
                    seen_leader_pairs.add(pair)
                    report.leader_leader_intersections += 1
                    _record_defect(tids[i], f"leader intersects leader of {tids[j]}")

    report.placed_count = len(valid_placements)
    report.omitted_count = max(0, report.eligible_count - report.placed_count)
    report.coverage_pct = (
        (100.0 * report.placed_count / report.eligible_count)
        if report.eligible_count > 0
        else 100.0
    )
    if lengths:
        sorted_len = sorted(lengths)
        report.mean_leader_length_mm = sum(lengths) / len(lengths)
        report.p95_leader_length_mm = sorted_len[int(0.95 * (len(sorted_len) - 1))]
        report.max_leader_length_mm = sorted_len[-1]
        report.mean_bends = sum(bends_list) / len(bends_list)
    if side_attached > 0:
        report.horizontal_landing_pct = 100.0 * horiz_landing / side_attached

    return report
