"""Edge-case tests: linked elements, existingTags, viewport borders, and CLI fallback."""

from __future__ import annotations

import json
from pathlib import Path

from bes_placer.cli import main as cli_main
from bes_placer.loader import load_challenge
from bes_placer.models import (
    Category,
    Challenge,
    CoordinateSystem,
    Element,
    ExistingTag,
    PlacementFlags,
    Settings,
    Snapshot,
    TagSize,
    Viewport,
)
from bes_placer.solver import solve_deterministic
from bes_placer.validator import validate_result

QUICK_START = Path("/Users/admin/projects/personal-development/bes-ai-challenge-c/samples/quick-start.zip")


def test_quick_start_linked_elements_and_flag() -> None:
    if not QUICK_START.exists():
        return
    ch = load_challenge(QUICK_START)
    # Default flag: linked elements are obstacles and never tagged
    state1 = solve_deterministic(ch)
    res1 = state1.to_result()
    rep1 = validate_result(ch, res1)
    assert rep1.is_valid, rep1.defect_samples
    assert rep1.coverage_pct == 100.0
    assert rep1.ineligible_targets == 0

    # Flip ignoreLinkedElements=True: still never tags linked elements, 0 hard defects
    ch.settings.placement.ignoreLinkedElements = True
    state2 = solve_deterministic(ch)
    rep2 = validate_result(ch, state2.to_result())
    assert rep2.is_valid, rep2.defect_samples
    assert rep2.coverage_pct == 100.0


def test_existing_tags_skip_and_avoidance() -> None:
    # Two host elements: e1 is already tagged by existingTag, e2 sits right below existingTag's leader
    snap = Snapshot(
        schemaVersion="0.4-fills",
        snapshotId="edge-existing",
        coordinateSystem=CoordinateSystem(),
        bounds=(0.0, 0.0, 120.0, 120.0),
        viewports=[Viewport(id="v1", bounds=(10.0, 10.0, 110.0, 110.0))],
        elements=[
            Element(
                id="e1",
                source="host",
                categoryId="pipes",
                viewportId="v1",
                geometry=[[(30.0, 60.0), (40.0, 60.0)]],
                anchor=(35.0, 60.0),
            ),
            Element(
                id="e2",
                source="host",
                categoryId="pipes",
                viewportId="v1",
                geometry=[[(50.0, 50.0), (50.0, 55.0)]],
                anchor=(50.0, 52.0),
            ),
            # Linked element in same enabled category — MUST NEVER be tagged!
            Element(
                id="link_1",
                source="link",
                categoryId="pipes",
                viewportId="v1",
                geometry=[[(80.0, 80.0), (90.0, 80.0)]],
            ),
        ],
        existingTags=[
            ExistingTag(
                box=(60.0, 58.0, 72.0, 61.0),
                leader=[(35.0, 60.0), (60.0, 59.5)],
                targetId="e1",
                viewportId="v1",
            )
        ],
    )
    sett = Settings(
        schemaVersion="0.4-fills",
        snapshotId="edge-existing",
        placement=PlacementFlags(ignoreLinkedElements=False, skipAlreadyTaggedElements=True),
        categories=[
            Category(id="pipes", name="Pipes", enabled=True, tagSize=TagSize(width=12.0, height=3.0))
        ],
    )
    ch = Challenge(snapshot=snap, settings=sett)
    state = solve_deterministic(ch)
    res = state.to_result()
    rep = validate_result(ch, res)

    assert rep.is_valid, rep.defect_samples
    placed_ids = {p.targetId for p in res.placements}
    assert "e1" not in placed_ids  # skipped because skipAlreadyTaggedElements=True
    assert "link_1" not in placed_ids  # never tag linked elements
    assert "e2" in placed_ids
    assert rep.body_existing_overlaps == 0
    assert rep.leader_existing_contacts == 0


def test_viewport_corner_boundary_constraint() -> None:
    # Anchor 1mm inside top-right corner of viewport — must push tag left/down inside viewport (P18/P31)
    snap = Snapshot(
        schemaVersion="0.4-fills",
        snapshotId="edge-corner",
        coordinateSystem=CoordinateSystem(),
        bounds=(0.0, 0.0, 200.0, 200.0),
        viewports=[Viewport(id="v1", bounds=(10.0, 10.0, 80.0, 80.0))],
        elements=[
            Element(
                id="e_corner",
                source="host",
                categoryId="pipes",
                viewportId="v1",
                geometry=[[(78.0, 78.0), (79.0, 78.0)]],
                anchor=(79.0, 78.0),
            )
        ],
        existingTags=[],
    )
    sett = Settings(
        schemaVersion="0.4-fills",
        snapshotId="edge-corner",
        placement=PlacementFlags(),
        categories=[
            Category(id="pipes", name="Pipes", enabled=True, tagSize=TagSize(width=14.0, height=3.5))
        ],
    )
    ch = Challenge(snapshot=snap, settings=sett)
    res = solve_deterministic(ch).to_result()
    rep = validate_result(ch, res)
    assert rep.is_valid, rep.defect_samples
    assert rep.placed_count == 1
    assert rep.body_outside_view == 0
    assert rep.leader_outside_view == 0


def test_cli_default_hybrid_fallback_without_key(tmp_path: Path, monkeypatch) -> None:
    if not QUICK_START.exists():
        return
    monkeypatch.setattr("bes_placer.ai_strategist.load_dotenv", lambda *a, **kw: False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    out_json = tmp_path / "out.json"
    rep_json = tmp_path / "rep.json"

    rc = cli_main([str(QUICK_START), "-o", str(out_json), "--report", str(rep_json)])
    assert rc == 0
    assert out_json.exists()
    rep = json.loads(rep_json.read_text(encoding="utf-8"))
    assert rep["is_valid"] is True
    assert rep["mode"] == "hybrid"
    assert rep["ai_strategist"]["enabled"] is False
    assert rep["ai_strategist"]["fallback_reason"] is not None
