"""Fast spatial indexing, C-level GEOS collision queries, and anchor sampling."""

from __future__ import annotations

import math
from dataclasses import dataclass

from shapely.geometry import LineString, Point as ShapelyPoint, box as shapely_box
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from bes_placer.loader import element_geometries, existing_tag_geometries
from bes_placer.models import (
    Bounds,
    Challenge,
    Element,
    Placement,
    Point,
    TagSize,
    side_midpoints,
)
from bes_placer.validator import box_inside, point_inside, polyline_length

BOUND_MARGIN = 0.15  # stay safely inside viewport/sheet borders


def intersect_bounds(a: Bounds, b: Bounds) -> Bounds:
    return (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))


def sample_anchors(element: Element, max_points: int = 11) -> list[Point]:
    """Generate well-distributed valid anchor points along anchorRegion or fixed anchor."""
    pts: list[Point] = []
    if element.anchor is not None:
        pts.append(element.anchor)

    if element.anchorRegion and element.anchorRegion.segments:
        segs = element.anchorRegion.segments
        seg_infos = []
        for a, b in segs:
            L = math.hypot(b[0] - a[0], b[1] - a[1])
            seg_infos.append((L, a, b))
        seg_infos.sort(key=lambda x: x[0], reverse=True)

        total_len = sum(s[0] for s in seg_infos)
        for L, a, b in seg_infos:
            if L < 1e-6:
                pts.append(a)
                continue
            n_seg = max(2, int(round((max_points - 1) * (L / max(total_len, 1e-6)))))
            n_seg = min(n_seg, max_points)
            inset = min(1.5, L * 0.12) if L > 4.0 else 0.0
            t0 = inset / L
            t1 = 1.0 - t0
            for k in range(n_seg):
                t = t0 + (t1 - t0) * (k / max(1, n_seg - 1))
                pts.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            pts.append(a)
            pts.append(b)

    dedup: list[Point] = []
    for p in pts:
        if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 0.6 for q in dedup):
            dedup.append((round(p[0], 4), round(p[1], 4)))
            if len(dedup) >= max_points + 2:
                break
    return dedup


def element_primary_segment(element: Element) -> tuple[str, float, Point, Point]:
    """Return (orientation 'H'|'V'|'D'|'P', length, p0, p1) of dominant anchor/geometry segment."""
    segs: list[tuple[Point, Point]] = []
    if element.anchorRegion and element.anchorRegion.segments:
        segs = element.anchorRegion.segments
    else:
        for path in element.geometry:
            for i in range(1, len(path)):
                segs.append((path[i - 1], path[i]))
    if not segs:
        p = element.anchor or (0.0, 0.0)
        return ("P", 0.0, p, p)

    best_len = -1.0
    best_a, best_b = segs[0]
    for a, b in segs:
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        if L > best_len:
            best_len = L
            best_a, best_b = a, b

    if best_len < 1e-3:
        return ("P", 0.0, best_a, best_b)
    dx = abs(best_b[0] - best_a[0])
    dy = abs(best_b[1] - best_a[1])
    if dy <= 0.12 * dx:
        # Canonicalize left-to-right
        p0, p1 = (best_a, best_b) if best_a[0] <= best_b[0] else (best_b, best_a)
        return ("H", best_len, p0, p1)
    if dx <= 0.12 * dy:
        # Canonicalize bottom-to-top
        p0, p1 = (best_a, best_b) if best_a[1] <= best_b[1] else (best_b, best_a)
        return ("V", best_len, p0, p1)
    return ("D", best_len, best_a, best_b)


def element_orientation(element: Element) -> tuple[str, float]:
    orient, length, _, _ = element_primary_segment(element)
    return (orient, length)


def point_on_segment_at_coord(
    a: Point, b: Point, axis: str, target_val: float
) -> Point | None:
    """Find point on segment (a, b) with x==target_val (axis='x') or y==target_val (axis='y')."""
    idx = 0 if axis == "x" else 1
    v0, v1 = a[idx], b[idx]
    lo, hi = (v0, v1) if v0 <= v1 else (v1, v0)
    if target_val < lo - 1e-4 or target_val > hi + 1e-4:
        return None
    if abs(v1 - v0) < 1e-9:
        return (round((a[0] + b[0]) * 0.5, 4), round((a[1] + b[1]) * 0.5, 4))
    t = max(0.0, min(1.0, (target_val - v0) / (v1 - v0)))
    return (
        round(a[0] + t * (b[0] - a[0]), 4),
        round(a[1] + t * (b[1] - a[1]), 4),
    )


@dataclass
class PlacedItem:
    target_id: str
    element: Element
    placement: Placement
    box: Bounds
    box_geom: BaseGeometry
    leader_line: LineString
    leader_bounds: Bounds
    model_hits: int
    leader_length: float
    cost: float
    group_id: str | None = None


class ViewportSpatialIndex:
    """Fast C-level GEOS collision & readability query engine for a single viewport."""

    def __init__(self, challenge: Challenge, viewport_id: str) -> None:
        self.viewport_id = viewport_id
        snap = challenge.snapshot
        sett = challenge.settings
        vp_map = challenge.viewport_map()
        vp_bounds = vp_map[viewport_id].bounds if viewport_id in vp_map else snap.bounds
        raw_allowed = intersect_bounds(vp_bounds, snap.bounds)
        self.allowed_bounds: Bounds = (
            raw_allowed[0] + BOUND_MARGIN,
            raw_allowed[1] + BOUND_MARGIN,
            raw_allowed[2] - BOUND_MARGIN,
            raw_allowed[3] - BOUND_MARGIN,
        )

        # Static model obstacles
        self.obstacle_geoms: list[BaseGeometry] = []
        self.obstacle_owners: list[str] = []
        for el in snap.elements:
            if (el.viewportId or "__sheet__") != viewport_id:
                continue
            if el.source == "link" and sett.placement.ignoreLinkedElements:
                continue
            geoms = element_geometries(el)
            if geoms:
                self.obstacle_geoms.extend(geoms)
                self.obstacle_owners.extend([el.id] * len(geoms))

        self.obstacle_tree = STRtree(self.obstacle_geoms) if self.obstacle_geoms else None

        # Existing annotations
        self.existing_bodies: list[BaseGeometry] = []
        self.existing_leaders: list[BaseGeometry] = []
        for et in snap.existingTags:
            if (et.viewportId or "__sheet__") != viewport_id:
                continue
            b, l = existing_tag_geometries(et)
            self.existing_bodies.extend(b)
            self.existing_leaders.extend(l)

        self.existing_body_tree = STRtree(self.existing_bodies) if self.existing_bodies else None
        self.existing_leader_tree = (
            STRtree(self.existing_leaders) if self.existing_leaders else None
        )

        # Dynamic placements
        self.placed: dict[str, PlacedItem] = {}
        # Cached vectorized static free-slot banks keyed by (round(w,2), round(h,2))
        self._slot_banks: dict[tuple[float, float], list[Point]] = {}

    def get_static_free_slots(
        self, tag_size: TagSize, step_x: float = 4.0, step_y: float = 2.2
    ) -> list[Point]:
        """Vectorized C-level GEOS scan returning statically-free (x, y) tag positions."""
        key = (round(tag_size.width, 2), round(tag_size.height, 2))
        if key in self._slot_banks:
            return self._slot_banks[key]

        x0, y0, x1, y1 = self.allowed_bounds
        w, h = tag_size.width, tag_size.height
        if x1 - x0 < w or y1 - y0 < h:
            self._slot_banks[key] = []
            return []

        import numpy as np

        xs = np.arange(x0 + 0.1, x1 - w - 0.1, step_x)
        ys = np.arange(y0 + 0.1, y1 - h - 0.1, step_y)
        if len(xs) == 0 or len(ys) == 0:
            self._slot_banks[key] = []
            return []

        gx, gy = np.meshgrid(xs, ys, indexing="xy")
        fx = gx.ravel()
        fy = gy.ravel()
        pad = 0.12
        boxes = [
            shapely_box(x - pad, y - pad, x + w + pad, y + h + pad)
            for x, y in zip(fx, fy)
        ]

        blocked = np.zeros(len(boxes), dtype=bool)
        if self.obstacle_tree is not None:
            hit_pairs = self.obstacle_tree.query(boxes, predicate="intersects")
            if hit_pairs.size > 0:
                blocked[hit_pairs[0]] = True
        if self.existing_body_tree is not None:
            hit_pairs = self.existing_body_tree.query(boxes, predicate="intersects")
            if hit_pairs.size > 0:
                blocked[hit_pairs[0]] = True
        if self.existing_leader_tree is not None:
            hit_pairs = self.existing_leader_tree.query(boxes, predicate="intersects")
            if hit_pairs.size > 0:
                blocked[hit_pairs[0]] = True

        free_idx = np.nonzero(~blocked)[0]
        slots = [(round(float(fx[i]), 3), round(float(fy[i]), 3)) for i in free_idx]
        self._slot_banks[key] = slots
        return slots

    def is_box_dynamically_free(
        self,
        box: Bounds,
        clearance: float = 0.20,
        ignore_targets: set[str] | None = None,
    ) -> bool:
        """Check only against dynamic placed tags/leaders (for pre-verified static slots)."""
        cx0 = box[0] - clearance
        cy0 = box[1] - clearance
        cx1 = box[2] + clearance
        cy1 = box[3] + clearance
        for tid, item in self.placed.items():
            if ignore_targets and tid in ignore_targets:
                continue
            bx0, by0, bx1, by1 = item.box
            if not (cx1 < bx0 or cx0 > bx1 or cy1 < by0 or cy0 > by1):
                return False
        check_geom = None
        for tid, item in self.placed.items():
            if ignore_targets and tid in ignore_targets:
                continue
            lx0, ly0, lx1, ly1 = item.leader_bounds
            if not (cx1 < lx0 or cx0 > lx1 or cy1 < ly0 or cy0 > ly1):
                if check_geom is None:
                    check_geom = shapely_box(cx0, cy0, cx1, cy1)
                if check_geom.intersects(item.leader_line):
                    return False
        return True

    def add_placement(self, item: PlacedItem) -> None:
        self.placed[item.target_id] = item

    def remove_placement(self, target_id: str) -> PlacedItem | None:
        return self.placed.pop(target_id, None)

    def has_barrier_between(
        self, p1: Point, p2: Point, ignore_owners: set[str]
    ) -> bool:
        """Check whether unrelated static model geometry sits directly between p1 and p2 (P03/P28)."""
        if self.obstacle_tree is None:
            return False
        if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) < 1e-4:
            return False
        seg = LineString([p1, p2])
        hits = self.obstacle_tree.query(seg, predicate="intersects")
        for idx in hits:
            if self.obstacle_owners[idx] not in ignore_owners:
                return True
        return False

    def is_box_free(
        self,
        box: Bounds,
        clearance: float = 0.25,
        ignore_targets: set[str] | None = None,
    ) -> bool:
        """Fast C-level GEOS check whether a tag box is free of all hard obstacles."""
        if not box_inside(box, self.allowed_bounds, tol=0.0):
            return False

        check_box = (
            box[0] - clearance,
            box[1] - clearance,
            box[2] + clearance,
            box[3] + clearance,
        )
        cx0, cy0, cx1, cy1 = check_box

        # 1. Fast AABB check against dynamic placements first (pure Python floats, super fast)
        for tid, item in self.placed.items():
            if ignore_targets and tid in ignore_targets:
                continue
            bx0, by0, bx1, by1 = item.box
            if not (cx1 < bx0 or cx0 > bx1 or cy1 < by0 or cy0 > by1):
                return False

        check_geom = shapely_box(*check_box)

        # 2. C-level STRtree predicate="intersects" against static model obstacles
        if self.obstacle_tree is not None:
            if len(self.obstacle_tree.query(check_geom, predicate="intersects")) > 0:
                return False

        # 3. Existing annotations
        if self.existing_body_tree is not None:
            if len(self.existing_body_tree.query(check_geom, predicate="intersects")) > 0:
                return False
        if self.existing_leader_tree is not None:
            if len(self.existing_leader_tree.query(check_geom, predicate="intersects")) > 0:
                return False

        # 4. Dynamic placed leaders
        for tid, item in self.placed.items():
            if ignore_targets and tid in ignore_targets:
                continue
            lx0, ly0, lx1, ly1 = item.leader_bounds
            if not (cx1 < lx0 or cx0 > lx1 or cy1 < ly0 or cy0 > ly1):
                if check_geom.intersects(item.leader_line):
                    return False

        return True

    def evaluate_leader(
        self,
        leader_pts: list[Point],
        target_id: str,
        box: Bounds,
        ignore_targets: set[str] | None = None,
        extra_boxes: list[BaseGeometry] | None = None,
        extra_leaders: list[LineString] | None = None,
    ) -> tuple[bool, int, float]:
        """Validate a leader polyline and return (is_hard_valid, model_hits, length)."""
        if len(leader_pts) < 2 or len(leader_pts) > 32:
            return (False, 0, 0.0)
        for pt in leader_pts:
            if not point_inside(pt, self.allowed_bounds, tol=0.0):
                return (False, 0, 0.0)

        line = LineString(leader_pts)
        if not line.is_valid or line.length < 1e-4:
            return (False, 0, 0.0)

        # Must not cross own tag body interior
        box_geom = shapely_box(*box)
        shrunk = box_geom.buffer(-1e-3)
        if not shrunk.is_empty and line.intersects(shrunk):
            return (False, 0, 0.0)

        # Must not touch existing annotations
        if self.existing_body_tree is not None:
            if len(self.existing_body_tree.query(line, predicate="intersects")) > 0:
                return (False, 0, 0.0)
        if self.existing_leader_tree is not None:
            if len(self.existing_leader_tree.query(line, predicate="intersects")) > 0:
                return (False, 0, 0.0)

        # Must not intersect extra tentative group boxes/leaders
        if extra_boxes:
            for eb in extra_boxes:
                if line.intersects(eb):
                    return (False, 0, 0.0)
        if extra_leaders:
            for el in extra_leaders:
                if line.intersects(el) or line.distance(el) < 0.05:
                    return (False, 0, 0.0)

        # Must not intersect any other placed tag body or placed leader
        lx0, ly0, lx1, ly1 = line.bounds
        pad = 0.08
        for tid, item in self.placed.items():
            if tid == target_id or (ignore_targets and tid in ignore_targets):
                continue
            bx0, by0, bx1, by1 = item.box
            if not (lx1 + pad < bx0 or lx0 - pad > bx1 or ly1 + pad < by0 or ly0 - pad > by1):
                if line.intersects(item.box_geom):
                    return (False, 0, 0.0)
            olx0, oly0, olx1, oly1 = item.leader_bounds
            if not (
                lx1 + pad < olx0 or lx0 - pad > olx1 or ly1 + pad < oly0 or ly0 - pad > oly1
            ):
                if line.intersects(item.leader_line) or line.distance(item.leader_line) < 0.05:
                    return (False, 0, 0.0)

        # Soft check: count intersections with unrelated model geometry (C-level query!)
        model_hits = 0
        if self.obstacle_tree is not None:
            anchor_pt = ShapelyPoint(leader_pts[0])
            hits = self.obstacle_tree.query(line, predicate="intersects")
            for idx in hits:
                if self.obstacle_owners[idx] == target_id:
                    continue
                inter = line.intersection(self.obstacle_geoms[idx])
                if inter.distance(anchor_pt) > 0.15 or inter.length > 0.2:
                    model_hits += 1

        return (True, model_hits, polyline_length(leader_pts))


def build_leader_variants(
    anchor: Point,
    box: Bounds,
    side: str,
    landing_mm: float = 2.5,
    include_detours: bool = False,
) -> list[list[Point]]:
    """Build clean leader topologies (straight, 1-bend orthogonal, horizontal landing, optional 2-bend opo)."""
    attach = side_midpoints(box)[side]
    ax, ay = anchor
    tx, ty = attach
    variants: list[list[Point]] = []

    if side in ("left", "right"):
        sign = -1.0 if side == "left" else 1.0
        dx = (ax - tx) * sign
        dy = abs(ay - ty)

        if dy <= 0.15 and dx > 0.2:
            variants.append([anchor, attach])
            if not include_detours:
                return variants

        if dx > 0.2:
            variants.append([anchor, (ax, ty), attach])

        if dx > landing_mm + 0.5:
            shoulder = (tx + sign * landing_mm, ty)
            variants.append([anchor, shoulder, attach])
            if include_detours:
                # 2-bend orthogonal (opo): horizontal from anchor, vertical at mid-x, horizontal landing
                mid_x = round(0.5 * (ax + tx), 4)
                variants.append([anchor, (mid_x, ay), (mid_x, ty), attach])
                # Vertical-first detour at shoulder x
                variants.append([anchor, (shoulder[0], ay), shoulder, attach])

        variants.append([anchor, attach])
    else:
        sign = 1.0 if side == "top" else -1.0
        dy = (ay - ty) * sign
        dx = abs(ax - tx)
        if dx <= 0.15 and dy > 0.2:
            variants.append([anchor, attach])
            if not include_detours:
                return variants
        if dy > 0.2:
            variants.append([anchor, (tx, ay), attach])
        if include_detours and dy > 1.0:
            mid_y = round(0.5 * (ay + ty), 4)
            variants.append([anchor, (ax, mid_y), (tx, mid_y), attach])
        variants.append([anchor, attach])

    return variants
