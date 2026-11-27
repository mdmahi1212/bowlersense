"""Session against session: direction-aware classification, noise, and an evidence-only
coach review."""

from __future__ import annotations

from bowlsense.analysis.session_compare import _status, compare_sessions
from bowlsense.config import load_settings
from bowlsense.pipeline import analyze_delivery, delivery_metrics
from bowlsense.render.clipping import ClipWindow
from bowlsense.schemas import FatigueResult, SessionResult, WorkloadResult
from synth.skeleton_gen import SynthParams, generate

S = load_settings()


def _session(sid: str, **kw: float) -> SessionResult:
    seq = generate(SynthParams(fps=120.0, **kw)).sequence
    a = analyze_delivery(seq, S)
    d = delivery_metrics(0, a, seq, ClipWindow(start=0, stop=len(seq.frames), release=0), {}, S)
    return SessionResult(
        session_id=sid, deliveries=[d], consistency_score=None,
        fatigue=FatigueResult(baseline_deliveries=1, drifts=[], fatigue_index=0.0, alert=False,
                              alert_reasons=[]),
        workload=WorkloadResult(balls_this_session=1), similar_pros=[], coach_report="",
        quality_warnings=[], artifacts={}, fps=120.0, width=1920, height=1080,
        view="side", bowling_arm="right", frame_count=len(seq.frames),
    )  # fmt: skip


def test_direction_and_noise() -> None:
    assert _status("higher", 3.0, 5.0) == "improved"
    assert _status("higher", 3.0, -5.0) == "declined"
    assert _status("lower", 3.0, -5.0) == "improved"
    assert _status("lower", 3.0, 2.0) == "unchanged"  # within noise is never an improvement
    assert _status("none", 3.0, 9.0) == "changed"  # e.g. stride: neither way is better


def test_identical_sessions_are_unchanged() -> None:
    a = _session("a")
    cmp = compare_sessions(a, a)
    assert not cmp.improved and not cmp.declined
    assert all(m.status in ("unchanged", "not_comparable") for m in cmp.metrics)


def test_a_fixed_knee_shows_as_improved_with_evidence() -> None:
    before = _session("a", knee_flex_change_deg=32.0)
    after = _session("b", knee_flex_change_deg=4.0)
    cmp = compare_sessions(before, after)
    knee = next(m for m in cmp.metrics if m.key == "knee_collapse")
    assert knee.status == "improved" and knee.diff is not None and knee.diff < -10
    assert "Front-knee collapse" in cmp.coach_review and "Improved:" in cmp.coach_review
