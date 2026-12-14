"""Unit tests for loader and geometric validator."""

from pathlib import Path

from bes_placer.loader import load_challenge
from bes_placer.models import (
    AnchorRegion,
    Category,
    Challenge,
    CoordinateSystem,
    Element,
    Fill,
    Placement,
    PlacementFlags,
    PlacementResult,
    Settings,
    Snapshot,
    TagSize,
    Viewport,
)
from bes_placer.validator import validate_result

DATA_DIR = Path("/Users/admin/projects/personal-development/bes-ai-challenge-c/data/snapshots")


def _make_synthetic_challenge() -> Challenge:
    # A 100x100 viewport with a filled frame (outer 20..80, hole 35..65) and 2 host targets
    frame_fill = Fill(
        rings=[
            [(20.0, 20.0), (80.0, 20.0), (80.0, 80.0), (20.0, 80.0), (20.0, 20.0)],
            [(35.0, 35.0), (65.0, 35.0), (65.0, 65.0), (35.0, 65.0), (35.0, 35.0)],
        ]
    )
    snap = Snapshot(
        schemaVersion="0.4-fills",
        snapshotId="test-synth",
        coordinateSystem=CoordinateSystem(),
        bounds=(0.0, 0.0, 120.0, 120.0),
        viewports=[Viewport(id="v1", bounds=(10.0, 10.0, 110.0, 110.0))],
        elements=[
            Element(
                id="e_wall",
                source="host",
                categoryId="walls",
                viewportId="v1",
                geometry=[],
                fills=[frame_fill],
                anchor=(20.0, 20.0),
            ),
            Element(
                id="e_1",
                source="host",
                categoryId="pipes",
                viewportId="v1",
                geometry=[[(40.0, 50.0), (42.0, 50.0)]],
                anchor=(41.0, 50.0),
                anchorRegion=AnchorRegion(segments=[((40.0, 50.0), (42.0, 50.0))]),
            ),
            Element(
                id="e_2",
                source="host",
                categoryId="pipes",
                viewportId="v1",
                geometry=[[(15.0, 85.0), (15.0, 95.0)]],
                anchor=(15.0, 90.0),
                anchorRegion=AnchorRegion(segments=[((15.0, 85.0), (15.0, 95.0))]),
            ),
        ],
        existingTags=[],
    )
    sett = Settings(
        schemaVersion="0.4-fills",
        snapshotId="test-synth",
        placement=PlacementFlags(ignoreLinkedElements=False, skipAlreadyTaggedElements=True),
        categories=[
            Category(id="walls", name="Walls", enabled=False, tagSize=TagSize(width=10.0, height=3.0)),
            Category(id="pipes", name="Pipes", enabled=True, tagSize=TagSize(width=10.0, height=3.0)),
        ],
    )
    return Challenge(snapshot=snap, settings=sett)


def test_hole_is_free_space_and_valid_placements_pass() -> None:
    ch = _make_synthetic_challenge()
    res = PlacementResult(
        schemaVersion="0.4-fills",
        snapshotId="test-synth",
        placements=[
            # Inside the hole (35..65): box [45, 48.5, 55, 51.5]
            Placement(targetId="e_1", position=(45.0, 48.5), leader=[(42.0, 50.0), (45.0, 50.0)]),
            # Cleanly to the right of e_2: box [20, 88.5, 30, 91.5]
            Placement(targetId="e_2", position=(20.0, 88.5), leader=[(15.0, 90.0), (20.0, 90.0)]),
        ],
    )
    rep = validate_result(ch, res)
    assert rep.is_valid, rep.defect_samples
    assert rep.placed_count == 2
    assert rep.coverage_pct == 100.0
    assert rep.leaders_touching_other_geometry == 0


def test_solid_fill_and_viewport_and_crossings_detected() -> None:
    ch = _make_synthetic_challenge()
    res = PlacementResult(
        schemaVersion="0.4-fills",
        snapshotId="test-synth",
        placements=[
            # Overlaps solid wall at x=22..32, y=22..25 + off-anchor + bad attachment
            Placement(targetId="e_1", position=(22.0, 22.0), leader=[(41.0, 55.0), (22.0, 22.0)]),
            # Outside viewport (x=105..115 > 110)
            Placement(targetId="e_2", position=(105.0, 88.5), leader=[(15.0, 90.0), (105.0, 90.0)]),
        ],
    )
    rep = validate_result(ch, res)
    assert not rep.is_valid
    assert rep.body_model_overlaps == 1
    assert rep.off_anchor == 1
    assert rep.bad_attachment == 1
    assert rep.body_outside_view == 1


def test_load_real_required_snapshots() -> None:
    for fname, expected_eligible in [("03_snapshot.zip", 259), ("02_snapshot.zip", 546)]:
        path = DATA_DIR / fname
        if not path.exists():
            continue
        ch = load_challenge(path)
        assert len(ch.eligible_elements()) == expected_eligible
        empty_res = PlacementResult(
            schemaVersion=ch.snapshot.schemaVersion,
            snapshotId=ch.snapshot.snapshotId,
            placements=[],
        )
        rep = validate_result(ch, empty_res)
        assert rep.is_valid
        assert rep.eligible_count == expected_eligible
        assert rep.omitted_count == expected_eligible
