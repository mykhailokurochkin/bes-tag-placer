"""Archive loader and Shapely geometry builders for BES snapshots."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Iterable

from shapely.geometry import LineString, Polygon, box as shapely_box
from shapely.geometry.base import BaseGeometry
from shapely.validation import make_valid

from bes_placer.models import Challenge, Element, ExistingTag, Fill, Point


def load_challenge(path: str | Path) -> Challenge:
    """Load a Challenge from a snapshot ZIP archive or extracted directory."""
    p = Path(path)
    if p.is_dir():
        snap_raw = json.loads((p / "snapshot.json").read_text(encoding="utf-8"))
        sett_raw = json.loads((p / "settings" / "challenge.json").read_text(encoding="utf-8"))
    elif p.is_file() and p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p, "r") as zf:
            snap_raw = json.loads(zf.read("snapshot.json").decode("utf-8"))
            sett_raw = json.loads(zf.read("settings/challenge.json").decode("utf-8"))
    else:
        raise FileNotFoundError(f"Unsupported snapshot input path: {p}")

    return Challenge.model_validate({"snapshot": snap_raw, "settings": sett_raw})


def fill_to_polygon(fill: Fill) -> BaseGeometry | None:
    """Convert a Fill (outer ring + optional holes) to a valid Shapely geometry.

    Holes inside a fill are treated as empty space, per specification.
    """
    if not fill.rings or len(fill.rings[0]) < 3:
        return None
    outer = fill.rings[0]
    holes = [r for r in fill.rings[1:] if len(r) >= 3]
    try:
        poly = Polygon(shell=outer, holes=holes)
        if not poly.is_valid:
            poly = make_valid(poly)
        if poly.is_empty:
            return None
        return poly
    except Exception:
        return None


def paths_to_geometries(paths: Iterable[list[Point]]) -> list[BaseGeometry]:
    geoms: list[BaseGeometry] = []
    for path in paths:
        if len(path) < 2:
            continue
        # Filter consecutive duplicate points to avoid degenerate zero-length lines
        pts: list[Point] = [path[0]]
        for pt in path[1:]:
            if pt != pts[-1]:
                pts.append(pt)
        if len(pts) >= 2:
            geoms.append(LineString(pts))
    return geoms


def element_geometries(element: Element) -> list[BaseGeometry]:
    """Return all Shapely geometries (stroke paths + filled polygons with holes) for an element."""
    geoms = paths_to_geometries(element.geometry)
    if element.fills:
        for fill in element.fills:
            poly = fill_to_polygon(fill)
            if poly is not None:
                geoms.append(poly)
    return geoms


def existing_tag_geometries(tag: ExistingTag) -> tuple[list[BaseGeometry], list[BaseGeometry]]:
    """Return (body_geoms, leader_geoms) for an ExistingTag."""
    bodies: list[BaseGeometry] = []
    leaders: list[BaseGeometry] = []

    if tag.textBoxes:
        for tb in tag.textBoxes:
            if len(tb) >= 3:
                poly = Polygon(tb)
                if not poly.is_valid:
                    poly = make_valid(poly)
                if not poly.is_empty:
                    bodies.append(poly)
    if not bodies:
        bodies.append(shapely_box(*tag.box))

    if len(tag.leader) >= 2:
        leaders.extend(paths_to_geometries([tag.leader]))
    if tag.annotationPaths:
        leaders.extend(paths_to_geometries(tag.annotationPaths))

    return bodies, leaders
