"""Orthogonal A* multi-bend leader router for ultra-dense drawing zones.

Used as a final rescue stage when straight (s), 1-bend (po), and 2-bend (opo)
leaders are blocked by surrounding placed tags or leaders. Routes cleanly around
placed obstacles on a local 2mm grid with turn penalties, then collapses collinear
points and verifies the exact polyline via Shapely.
"""

from __future__ import annotations

import heapq
import math
from typing import Iterable

from shapely.geometry import Point as ShapelyPoint, box as shapely_box

from bes_placer.models import Bounds, Point, side_midpoints
from bes_placer.spatial import ViewportSpatialIndex


def _simplify_polyline(pts: list[Point]) -> list[Point]:
    """Remove duplicate and strictly collinear intermediate points."""
    if len(pts) <= 2:
        return pts
    out: list[Point] = [pts[0]]
    for pt in pts[1:]:
        if math.hypot(pt[0] - out[-1][0], pt[1] - out[-1][1]) < 1e-4:
            continue
        if len(out) >= 2:
            a, b, c = out[-2], out[-1], pt
            # Check collinearity (horizontal, vertical, or general cross product)
            cross = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
            if cross < 1e-4:
                # Ensure c extends past b (not backtracking)
                dot = (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1])
                if dot >= -1e-6:
                    out[-1] = c
                    continue
        out.append(pt)
    return out


def _rasterize_segment(
    a: Point,
    b: Point,
    x0: float,
    y0: float,
    step: float,
    nx: int,
    ny: int,
    blocked: bytearray,
    pad_cells: int = 0,
) -> None:
    """Mark grid cells touched by line segment (a, b) as blocked."""
    dist = math.hypot(b[0] - a[0], b[1] - a[1])
    samples = max(2, int(math.ceil(dist / (step * 0.45))) + 1)
    for k in range(samples):
        t = k / (samples - 1)
        px = a[0] + t * (b[0] - a[0])
        py = a[1] + t * (b[1] - a[1])
        ix = int(round((px - x0) / step))
        iy = int(round((py - y0) / step))
        for dx in range(-pad_cells, pad_cells + 1):
            gx = ix + dx
            if 0 <= gx < nx:
                for dy in range(-pad_cells, pad_cells + 1):
                    gy = iy + dy
                    if 0 <= gy < ny:
                        blocked[gy * nx + gx] = 1


def _rasterize_box(
    box: Bounds,
    x0: float,
    y0: float,
    step: float,
    nx: int,
    ny: int,
    blocked: bytearray,
    pad_mm: float = 0.5,
) -> None:
    ix0 = max(0, int(math.floor((box[0] - pad_mm - x0) / step)))
    ix1 = min(nx - 1, int(math.ceil((box[2] + pad_mm - x0) / step)))
    iy0 = max(0, int(math.floor((box[1] - pad_mm - y0) / step)))
    iy1 = min(ny - 1, int(math.ceil((box[3] + pad_mm - y0) / step)))
    if ix0 > ix1 or iy0 > iy1:
        return
    for gy in range(iy0, iy1 + 1):
        row = gy * nx
        for gx in range(ix0, ix1 + 1):
            blocked[row + gx] = 1


def route_orthogonal_astar(
    index: ViewportSpatialIndex,
    anchor: Point,
    box: Bounds,
    side: str,
    target_id: str,
    step: float = 2.5,
    pad_mm: float = 22.0,
    max_expansions: int = 3500,
) -> tuple[list[Point], int, float] | None:
    """Find a hard-valid multi-bend orthogonal leader from anchor to box side midpoint."""
    attach = side_midpoints(box)[side]
    # Step 1.5mm outside attachment midpoint for clean perpendicular landing
    normals = {"left": (-1.5, 0.0), "right": (1.5, 0.0), "bottom": (0.0, -1.5), "top": (0.0, 1.5)}
    nx_off, ny_off = normals[side]
    port: Point = (round(attach[0] + nx_off, 4), round(attach[1] + ny_off, 4))

    ab = index.allowed_bounds
    x0 = max(ab[0] + 0.2, min(anchor[0], port[0]) - pad_mm)
    y0 = max(ab[1] + 0.2, min(anchor[1], port[1]) - pad_mm)
    x1 = min(ab[2] - 0.2, max(anchor[0], port[0]) + pad_mm)
    y1 = min(ab[3] - 0.2, max(anchor[1], port[1]) + pad_mm)

    nx = int(math.floor((x1 - x0) / step)) + 1
    ny = int(math.floor((y1 - y0) / step)) + 1
    if nx < 3 or ny < 3 or nx * ny > 18000:
        return None

    blocked = bytearray(nx * ny)

    # Rasterize own box, all placed boxes, and all placed leaders inside local window
    _rasterize_box(box, x0, y0, step, nx, ny, blocked, pad_mm=0.35)
    for tid, item in index.placed.items():
        if tid == target_id:
            continue
        bx = item.box
        if not (bx[2] < x0 - 2.0 or bx[0] > x1 + 2.0 or bx[3] < y0 - 2.0 or bx[1] > y1 + 2.0):
            _rasterize_box(bx, x0, y0, step, nx, ny, blocked, pad_mm=0.55)
        lb = item.leader_bounds
        if not (lb[2] < x0 - 2.0 or lb[0] > x1 + 2.0 or lb[3] < y0 - 2.0 or lb[1] > y1 + 2.0):
            pts = item.placement.leader
            for k in range(1, len(pts)):
                _rasterize_segment(pts[k - 1], pts[k], x0, y0, step, nx, ny, blocked, pad_cells=0)

    # Start & goal grid nodes
    sx = max(0, min(nx - 1, int(round((anchor[0] - x0) / step))))
    sy = max(0, min(ny - 1, int(round((anchor[1] - y0) / step))))
    gx = max(0, min(nx - 1, int(round((port[0] - x0) / step))))
    gy = max(0, min(ny - 1, int(round((port[1] - y0) / step))))

    # Ensure start & goal nodes themselves are passable
    blocked[sy * nx + sx] = 0
    blocked[gy * nx + gx] = 0

    # A* with state (x, y, last_dir) where last_dir in {-1, 0, 1, 2, 3}
    dirs = ((1, 0), (-1, 0), (0, 1), (0, -1))
    turn_penalty = 2.2
    start_h = abs(gx - sx) + abs(gy - sy)
    pq: list[tuple[float, float, int, int, int]] = [(start_h, 0.0, sx, sy, -1)]
    best_g: dict[tuple[int, int, int], float] = {(sx, sy, -1): 0.0}
    parent: dict[tuple[int, int, int], tuple[int, int, int]] = {}

    goal_state: tuple[int, int, int] | None = None
    expansions = 0

    while pq and expansions < max_expansions:
        f, g, cx, cy, cdir = heapq.heappop(pq)
        if cx == gx and cy == gy:
            goal_state = (cx, cy, cdir)
            break
        if g > best_g.get((cx, cy, cdir), 1e18) + 1e-9:
            continue
        expansions += 1

        for d_idx, (dx, dy) in enumerate(dirs):
            nx_i = cx + dx
            ny_i = cy + dy
            if not (0 <= nx_i < nx and 0 <= ny_i < ny):
                continue
            if blocked[ny_i * nx + nx_i]:
                continue
            ng = g + 1.0 + (turn_penalty if (cdir != -1 and cdir != d_idx) else 0.0)
            st = (nx_i, ny_i, d_idx)
            if ng < best_g.get(st, 1e18):
                best_g[st] = ng
                parent[st] = (cx, cy, cdir)
                h = abs(gx - nx_i) + abs(gy - ny_i)
                heapq.heappush(pq, (ng + h, ng, nx_i, ny_i, d_idx))

    if goal_state is None:
        return None

    # Reconstruct grid path
    grid_pts: list[Point] = []
    cur = goal_state
    while cur in parent:
        cx, cy, _ = cur
        grid_pts.append((round(x0 + cx * step, 4), round(y0 + cy * step, 4)))
        cur = parent[cur]
    grid_pts.append((round(x0 + sx * step, 4), round(y0 + sy * step, 4)))
    grid_pts.reverse()

    # Connect exact anchor -> grid path -> port -> exact attach midpoint
    raw_pts: list[Point] = [anchor]
    if len(grid_pts) >= 2:
        # Snap first elbow orthogonally from anchor to grid_pts[1]
        raw_pts.append((anchor[0], grid_pts[0][1]))
        raw_pts.extend(grid_pts)
    else:
        raw_pts.extend(grid_pts)
    raw_pts.append((port[0], raw_pts[-1][1]))
    raw_pts.append(port)
    raw_pts.append(attach)

    leader = _simplify_polyline(raw_pts)
    if not (2 <= len(leader) <= 32):
        return None

    # Exact Shapely hard-constraint verification!
    ok, hits, length = index.evaluate_leader(leader, target_id, box)
    if not ok:
        return None
    return (leader, hits, length)
