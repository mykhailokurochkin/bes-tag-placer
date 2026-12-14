"""Pydantic data models matching the BES AI Challenge snapshot and result contracts."""

from __future__ import annotations

import math
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Point = tuple[float, float]
Bounds = tuple[float, float, float, float]  # (minX, minY, maxX, maxY)


class CoordinateSystem(BaseModel):
    unit: Literal["mm"] = "mm"
    space: Literal["sheetPaper"] = "sheetPaper"
    origin: Literal["bottom-left"] = "bottom-left"
    yAxis: Literal["up"] = "up"


class Viewport(BaseModel):
    id: str
    bounds: Bounds


class Fill(BaseModel):
    rings: list[list[Point]]
    color: Optional[str] = None
    alpha: Optional[float] = None


class AnchorRegion(BaseModel):
    type: Literal["segments"] = "segments"
    segments: list[tuple[Point, Point]]


class Element(BaseModel):
    id: str
    source: Literal["host", "link"]
    categoryId: str
    viewportId: Optional[str] = None
    geometry: list[list[Point]] = Field(default_factory=list)
    fills: Optional[list[Fill]] = None
    color: Optional[str] = None
    anchor: Optional[Point] = None
    anchorRegion: Optional[AnchorRegion] = None


class ExistingTag(BaseModel):
    box: Bounds
    leader: list[Point] = Field(default_factory=list)
    annotationPaths: Optional[list[list[Point]]] = None
    textBoxes: Optional[list[list[Point]]] = None
    text: Optional[str] = None
    fontSizeMm: Optional[float] = None
    targetId: Optional[str] = None
    targetIds: Optional[list[str]] = None
    viewportId: Optional[str] = None


class Snapshot(BaseModel):
    schemaVersion: str
    snapshotId: str
    coordinateSystem: CoordinateSystem
    bounds: Bounds
    viewports: list[Viewport]
    elements: list[Element] = Field(default_factory=list)
    existingTags: list[ExistingTag] = Field(default_factory=list)
    captureWarnings: Optional[list[str]] = None


class TagSize(BaseModel):
    width: float
    height: float

    @model_validator(mode="after")
    def _positive(self) -> TagSize:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Tag dimensions must be positive")
        return self


class Category(BaseModel):
    id: str
    name: str
    enabled: bool
    tagText: Optional[str] = None
    fontSizeMm: Optional[float] = None
    tagSize: TagSize


class PlacementFlags(BaseModel):
    ignoreLinkedElements: bool = False
    skipAlreadyTaggedElements: bool = True


class Settings(BaseModel):
    schemaVersion: str
    snapshotId: str
    placement: PlacementFlags
    categories: list[Category]


class Challenge(BaseModel):
    snapshot: Snapshot
    settings: Settings

    @model_validator(mode="after")
    def _matching_identity(self) -> Challenge:
        if (
            self.snapshot.schemaVersion != self.settings.schemaVersion
            or self.snapshot.snapshotId != self.settings.snapshotId
        ):
            raise ValueError("Snapshot and settings schemaVersion/snapshotId mismatch")
        return self

    def category_map(self) -> dict[str, Category]:
        return {c.id: c for c in self.settings.categories}

    def viewport_map(self) -> dict[str, Viewport]:
        return {v.id: v for v in self.snapshot.viewports}

    def already_tagged_ids(self) -> set[str]:
        ids: set[str] = set()
        for tag in self.snapshot.existingTags:
            if tag.targetId:
                ids.add(tag.targetId)
            if tag.targetIds:
                ids.update(tag.targetIds)
        return ids

    def eligible_elements(self) -> list[Element]:
        enabled_cats = {c.id for c in self.settings.categories if c.enabled}
        already = (
            self.already_tagged_ids()
            if self.settings.placement.skipAlreadyTaggedElements
            else set()
        )
        return [
            e
            for e in self.snapshot.elements
            if e.source == "host"
            and e.categoryId in enabled_cats
            and e.id not in already
        ]


class Placement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    targetId: str
    position: Point
    leader: list[Point]

    @field_validator("position")
    @classmethod
    def _finite_pos(cls, v: Point) -> Point:
        if not (math.isfinite(v[0]) and math.isfinite(v[1])):
            raise ValueError("position must contain finite coordinates")
        return (round(float(v[0]), 4), round(float(v[1]), 4))

    @field_validator("leader")
    @classmethod
    def _valid_leader(cls, v: list[Point]) -> list[Point]:
        if not (2 <= len(v) <= 32):
            raise ValueError(f"leader must have 2..32 points, got {len(v)}")
        cleaned: list[Point] = []
        for x, y in v:
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError("leader contains non-finite coordinate")
            cleaned.append((round(float(x), 4), round(float(y), 4)))
        return cleaned


class PlacementResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schemaVersion: str
    snapshotId: str
    placements: list[Placement]

    def to_json_dict(self) -> dict:
        return {
            "schemaVersion": self.schemaVersion,
            "snapshotId": self.snapshotId,
            "placements": [
                {
                    "targetId": p.targetId,
                    "position": [p.position[0], p.position[1]],
                    "leader": [[pt[0], pt[1]] for pt in p.leader],
                }
                for p in self.placements
            ],
        }


def tag_bounds(position: Point, tag_size: TagSize) -> Bounds:
    x, y = position
    return (x, y, x + tag_size.width, y + tag_size.height)


def side_midpoints(box: Bounds) -> dict[str, Point]:
    x0, y0, x1, y1 = box
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    return {
        "left": (x0, cy),
        "right": (x1, cy),
        "bottom": (cx, y0),
        "top": (cx, y1),
    }
