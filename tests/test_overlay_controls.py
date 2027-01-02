# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

import pytest

from quantv2.ui import overlay_controls as overlay


def test_overlay_core():
    assert overlay.leverage_cap([0.8, 0.8], 1.0) == [0.5, 0.5]
    assert overlay.overlay_weight(0.5, 1.0, 0.2) == pytest.approx(0.7)
    assert overlay.volatility_target(0.2, 0.1) == pytest.approx(0.5)
    assert overlay.breadth_score(70, 30) == pytest.approx(0.4)
    assert overlay.rotation_rank({"A": 1.0, "B": 2.0}, 1) == ["B"]
    assert overlay.crisis_guard(-0.2, 0.2)["scale"] == 0.5


def test_overlay_blend_neutral_decay_event_golden():
    assert len(str(overlay.registry_record("demo", {"window": 20})["digest"])) == 64
    assert overlay.blender_weights({"A": [1.0], "B": [0.0]}, {"A": 3.0, "B": 1.0}) == [0.75]
    neutral = overlay.neutral_weights([3.0, 1.0])
    assert sum(neutral) == pytest.approx(0.0)
    assert sum(overlay.decay_weights(4, 2.0)) == pytest.approx(1.0)
    assert overlay.event_window(2, 5)["inside"] is True
    assert overlay.property_invariants([0.5, -0.5], 1.0) is True
    assert overlay.golden_snapshot({"B": 1.23456789, "A": 1.0}) == {"A": 1.0, "B": 1.234568}


@pytest.mark.parametrize(
    "call",
    [
        lambda: overlay.leverage_cap([1.0], 3.0),
        lambda: overlay.overlay_weight(0.5, 1.0, 0.9),
        lambda: overlay.breadth_score(0, 0),
    ],
)
def test_overlay_rejects_unsafe(call):
    with pytest.raises(ValueError):
        call()
