"""Unit tests for the Qwen / OpenAI-compatible AI Strategist layer."""

from __future__ import annotations

import json
from types import SimpleNamespace

from bes_placer.ai_strategist import anonymize_bundle_summary, refine_with_ai_strategist
from bes_placer.models import (
    AnchorRegion,
    Category,
    Challenge,
    CoordinateSystem,
    Element,
    PlacementFlags,
    Settings,
    Snapshot,
    TagSize,
    Viewport,
)
from bes_placer.solver import solve_deterministic
from bes_placer.validator import validate_result


def _make_bundle_challenge() -> Challenge:
    # 3 parallel vertical conduits shifted far from origin (x=500..510, y=400..440)
    els = [
        Element(
            id=f"SECRET_CONDUIT_{i}",
            source="host",
            categoryId="OST_Conduit_Secret",
            viewportId="v1",
            geometry=[[(500.0 + i * 5.0, 400.0), (500.0 + i * 5.0, 440.0)]],
            anchor=(500.0 + i * 5.0, 420.0),
            anchorRegion=AnchorRegion(
                segments=[((500.0 + i * 5.0, 400.0), (500.0 + i * 5.0, 440.0))]
            ),
        )
        for i in range(3)
    ]
    snap = Snapshot(
        schemaVersion="0.4-fills",
        snapshotId="CONFIDENTIAL_PROJECT_999",
        coordinateSystem=CoordinateSystem(),
        bounds=(0.0, 0.0, 1000.0, 1000.0),
        viewports=[Viewport(id="v1", bounds=(450.0, 350.0, 600.0, 500.0))],
        elements=els,
        existingTags=[],
    )
    sett = Settings(
        schemaVersion="0.4-fills",
        snapshotId="CONFIDENTIAL_PROJECT_999",
        placement=PlacementFlags(),
        categories=[
            Category(
                id="OST_Conduit_Secret",
                name="Secret Conduits",
                enabled=True,
                tagSize=TagSize(width=12.0, height=3.0),
            )
        ],
    )
    return Challenge(snapshot=snap, settings=sett)


class _MockClient:
    def __init__(self, reply_text: str | None = None, raise_err: bool = False) -> None:
        self._reply = reply_text
        self._raise = raise_err
        self.captured_payloads: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        user_msg = kwargs["messages"][1]["content"]
        self.captured_payloads.append(json.loads(user_msg))
        if self._raise:
            raise RuntimeError("Simulated API timeout")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self._reply))],
            usage=SimpleNamespace(prompt_tokens=180, completion_tokens=45),
        )


def test_anonymization_strips_confidential_identifiers() -> None:
    ch = _make_bundle_challenge()
    state = solve_deterministic(ch)
    vid = "v1"
    bundle = state.bundles_by_vp[vid][0]
    idx = state.indices[vid]
    items = [idx.placed[e.id] for e in bundle.elements if e.id in idx.placed]
    cat_sizes = {c.id: c.tagSize for c in ch.settings.categories}

    summary = anonymize_bundle_summary(bundle, idx, cat_sizes, items)
    raw_str = json.dumps(summary)
    assert "SECRET_CONDUIT" not in raw_str
    assert "CONFIDENTIAL_PROJECT" not in raw_str
    assert "OST_Conduit_Secret" not in raw_str
    # Coordinates shifted to local origin (0, 0)
    first_seg = summary["targets"][0]["rel_segment"]
    assert first_seg[0][0] == 0.0
    assert first_seg[0][1] == 0.0


def test_missing_api_key_falls_back_cleanly(monkeypatch) -> None:
    monkeypatch.setattr("bes_placer.ai_strategist.load_dotenv", lambda *a, **kw: False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    ch = _make_bundle_challenge()
    state = solve_deterministic(ch)
    ai_rep = refine_with_ai_strategist(state)
    assert not ai_rep.enabled
    assert ai_rep.fallback_reason is not None
    assert validate_result(ch, state.to_result()).is_valid


def test_invalid_json_and_api_error_handled_safely() -> None:
    ch = _make_bundle_challenge()
    state = solve_deterministic(ch)
    # Force one item's cost high so the bundle enters exception queue
    for it in state.indices["v1"].placed.values():
        it.model_hits = 3

    bad_client = _MockClient(reply_text="NOT VALID JSON {{{")
    rep1 = refine_with_ai_strategist(state, client_override=bad_client)
    assert rep1.calls_made == 1
    assert rep1.calls_failed == 1
    assert validate_result(ch, state.to_result()).is_valid

    err_client = _MockClient(raise_err=True)
    rep2 = refine_with_ai_strategist(state, client_override=err_client)
    assert rep2.calls_made == 1
    assert rep2.calls_failed == 1
    assert validate_result(ch, state.to_result()).is_valid


def test_validator_gate_preserves_zero_hard_defects() -> None:
    ch = _make_bundle_challenge()
    state = solve_deterministic(ch)
    for it in state.indices["v1"].placed.values():
        it.model_hits = 3

    good_reply = json.dumps(
        {
            "strategy": "staircase_right_below",
            "preferred_sides": ["left", "right"],
            "rationale": "Right-below staircase offers ample open white space.",
        }
    )
    mock = _MockClient(reply_text=good_reply)
    rep = refine_with_ai_strategist(state, client_override=mock)
    assert rep.enabled
    assert rep.calls_made == 1
    assert rep.calls_failed == 0
    assert rep.total_tokens == 225
    assert validate_result(ch, state.to_result()).is_valid
