"""Bowling-rules engine: every outcome of every rule, from known synthetic measurements."""

from __future__ import annotations

from functools import cache

from bowlsense.config import load_settings
from bowlsense.pipeline import analyze_delivery, delivery_metrics
from bowlsense.render.clipping import ClipWindow
from bowlsense.rules import evaluate_delivery, front_foot_no_ball, short_pitched_count, throwing
from bowlsense.schemas import DeliveryMetrics, NoBallResult
from synth.skeleton_gen import SynthParams, generate

S = load_settings()
R = S.rules


@cache
def _delivery(ext: float, view: str = "side") -> DeliveryMetrics:
    seq = generate(SynthParams(elbow_extension_deg=ext, fps=120.0, view=view)).sequence
    a = analyze_delivery(seq, S)
    return delivery_metrics(0, a, seq, ClipWindow(start=0, stop=len(seq.frames), release=0), {}, S)


def test_throwing_outcomes() -> None:
    assert throwing(_delivery(8.0), 120.0, R).result == "LEGAL"
    clear = throwing(_delivery(28.0), 120.0, R)
    assert clear.result == "ILLEGAL" and clear.reliability == "verified"
    assert clear.measurement is not None and clear.measurement > 20 and clear.evidence
    assert len(clear.frames) == 2 and clear.timestamps_s  # most-bent and release frames


def test_unreliable_camera_still_decides_with_low_reliability() -> None:
    d = _delivery(28.0)
    unverified = d.model_copy(
        update={"legality": d.legality.model_copy(update={"screened": False})}
    )
    res = throwing(unverified, 120.0, R)
    assert res.result == "ILLEGAL" and res.reliability == "estimated"
    assert "Low confidence" in res.reason


def test_unmeasured_elbow_is_not_detectable() -> None:
    d = _delivery(8.0)
    gone = d.model_copy(update={"legality": d.legality.model_copy(
        update={"measured": False, "verdict": "cannot_judge"})})  # fmt: skip
    assert throwing(gone, 120.0, R).result == "NOT_DETECTABLE"


def test_learned_verdict_decides_the_throwing_rule() -> None:
    """Weak footage (30 fps, front/behind) can't measure the angle, so the learned check's
    verdict must reach the rule as LEGAL/ILLEGAL instead of NOT_DETECTABLE."""
    d = _delivery(8.0)
    weak = d.legality.model_copy(
        update={
            "measured": False,
            "method": "learned",
            "verdict": "not_legal",
            "flagged": True,
            "learned_p_illegal": 0.87,
            "elbow_extension_deg": 0.0,
            "verdict_text": "Illegal (learned check). 87% likely illegal.",
        }
    )
    res = throwing(d.model_copy(update={"legality": weak}), 30.0, R)
    assert res.result == "ILLEGAL" and res.reliability == "estimated"
    assert res.confidence == "low" and res.measurement is None
    assert any("Learned check" in e and "87%" in e for e in res.evidence)
    legal = weak.model_copy(update={"verdict": "legal", "flagged": False, "learned_p_illegal": 0.2})
    assert throwing(d.model_copy(update={"legality": legal}), 30.0, R).result == "LEGAL"


def test_front_foot_no_ball() -> None:
    d = _delivery(8.0)
    cal = d.model_copy(
        update={"legality": d.legality.model_copy(update={"front_foot_no_ball": True})}
    )
    assert front_foot_no_ball(cal, 120.0, R).result == "ILLEGAL"
    auto = d.model_copy(update={"no_ball": NoBallResult(status="no_ball", margin_cm=6.0, note="x")})
    res = front_foot_no_ball(auto, 120.0, R)
    assert res.result == "POSSIBLE_VIOLATION" and res.reliability == "estimated"
    none = d.model_copy(update={"no_ball": None})
    assert front_foot_no_ball(none, 120.0, R).result == "NOT_DETECTABLE"


def test_rules_that_need_more_than_the_footage_say_why() -> None:
    out = {r.rule_id: r for r in evaluate_delivery(_delivery(8.0), 120.0, R)}
    assert set(out) == set(R.enabled)
    for rid in ("BACK_FOOT_NO_BALL", "HIGH_FULL_TOSS", "WIDE"):
        assert out[rid].result == "NOT_DETECTABLE" and "needs" in out[rid].reason
    assert all(r.rule_version == R.ruleset_version for r in out.values())


def test_short_pitched_per_over() -> None:
    d = _delivery(8.0)
    assert short_pitched_count([d] * 6, R).result == "NOT_DETECTABLE"  # no calibrated lengths
    over = [d.model_copy(update={"length": x}) for x in
            ("short", "bouncer", "short", "good", "full", "good")]  # fmt: skip
    res = short_pitched_count(over, R)
    assert res.result == "POSSIBLE_VIOLATION" and res.measurement == 3.0
    ok = [d.model_copy(update={"length": "good"})] * 6
    assert short_pitched_count(ok, R).result == "LEGAL"


def test_hand_measured_elbow_decides_the_throwing_rule() -> None:
    from bowlsense.schemas import ManualElbow

    d = _delivery(8.0)
    man = ManualElbow(frames=[10, 14, 18], angles_deg=[150.0, 146.0, 172.0], extension_deg=26.0,
                      most_bent_frame=14, release_frame=18)  # fmt: skip
    res = throwing(d.model_copy(update={"manual_elbow": man}), 120.0, R)
    assert res.result == "ILLEGAL" and res.reliability == "verified" and res.measurement == 26.0
    near = man.model_copy(update={"extension_deg": 16.0})
    assert throwing(d.model_copy(update={"manual_elbow": near}), 120.0, R).result == "ILLEGAL"
