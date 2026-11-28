"""Bowling-rules engine: each Law/regulation is a separate, configurable rule that turns the
measurements the vision pipeline produced into an outcome with its evidence.

Outcomes:
- LEGAL / ILLEGAL: the measurement is reliable enough to decide.
- POSSIBLE_VIOLATION: over the limit, but within the measurement's error margin or estimated
  from uncalibrated 2D video, so it needs review.
- INCONCLUSIVE: measured, but too unreliable to decide either way.
- NOT_DETECTABLE: the footage can't show it (e.g. no calibrated crease, no batter in view).

Rules never invent evidence: a rule that needs data the footage doesn't provide says
NOT_DETECTABLE and what is missing. The rule set (Law edition / playing conditions) comes from
``config/default.yaml`` (``rules:``) so editions are never mixed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from bowlsense.config import RulesSettings
from bowlsense.schemas import DeliveryMetrics, RuleResult, SessionResult

Rule = Callable[[DeliveryMetrics, float, RulesSettings], RuleResult]


def _t(frames: Sequence[int], fps: float) -> list[float]:
    return [round(f / fps, 3) for f in frames] if fps > 0 else []


def throwing(d: DeliveryMetrics, fps: float, cfg: RulesSettings) -> RuleResult:
    """Illegal bowling action (ICC regulation): elbow extension between the bowling arm
    reaching horizontal and ball release, hyperextension excluded, against the limit
    (15 deg). 2D video is screening: ILLEGAL needs a verified measurement clearly beyond the
    limit plus its error margin; a range that crosses the limit because the release frame is
    only estimated is INCONCLUSIVE."""
    leg = d.legality
    base = {
        "rule_id": "THROWING",
        "name": "Illegal bowling action (elbow extension)",
        "law": cfg.throwing_law,
        "rule_version": cfg.ruleset_version,
        "threshold": leg.threshold_deg,
        "unit": "deg",
    }
    frames = [f for f in (leg.most_bent_frame, d.phases.release) if f is not None and f >= 0]
    abs_frames = [d.clip_start + f for f in frames]
    evidence = []
    if leg.most_bent_deg is not None and leg.release_elbow_deg is not None:
        evidence.append(
            f"Elbow {leg.most_bent_deg:.0f} deg at its most bent (frame {abs_frames[0]}) and "
            f"{leg.release_elbow_deg:.0f} deg at release (frame {abs_frames[-1]})."
        )
    man = d.manual_elbow
    if man is not None:  # measured by hand: decides, with a small clicking margin
        m_frames = [d.clip_start + man.most_bent_frame, d.clip_start + man.release_frame]
        over = man.extension_deg > leg.threshold_deg
        clear = man.extension_deg > leg.threshold_deg + cfg.manual_margin_deg
        result = "ILLEGAL" if clear else "POSSIBLE_VIOLATION" if over else "LEGAL"
        return RuleResult(
            **base, result=result, measurement=round(man.extension_deg, 1),
            confidence="high" if fps >= cfg.high_fps else "medium", reliability="verified",
            reason="Measured by hand on the video: "
            + {"LEGAL": "within the limit.", "ILLEGAL": "clearly over the limit.",
               "POSSIBLE_VIOLATION": "over the limit by less than the clicking margin."}[result],
            evidence=[f"Hand-measured elbow {min(man.angles_deg):.0f} deg at its most bent and "
                      f"{man.angles_deg[-1]:.0f} deg at release ({len(man.frames)} frames)."],
            frames=m_frames, timestamps_s=_t(m_frames, fps),
        )  # fmt: skip
    if not leg.measured:
        return RuleResult(**base, result="NOT_DETECTABLE", measurement=None, confidence="low",
                          reliability="unavailable", reason=leg.verdict_text, evidence=evidence,
                          frames=abs_frames, timestamps_s=_t(abs_frames, fps))  # fmt: skip
    ext = leg.elbow_extension_deg
    margin = cfg.throwing_margin_deg + (0.0 if fps >= cfg.high_fps else cfg.low_fps_margin_deg)
    evidence.append(
        f"Extension {ext:.1f} deg (limit {leg.threshold_deg:.0f} deg, measurement margin "
        f"+-{margin:.0f} deg at {fps:.0f} fps)."
    )
    if leg.extension_range_deg is not None:
        lo, hi = leg.extension_range_deg
        evidence.append(
            f"Release estimated, not seen: {lo:.1f}-{hi:.1f} deg across its uncertainty."
        )
    if leg.straddles_limit():  # the uncertain release frame alone decides it
        return RuleResult(**base, result="INCONCLUSIVE", measurement=round(ext, 1),
                          confidence="low", reliability="estimated", reason=leg.verdict_text,
                          evidence=evidence, frames=abs_frames,
                          timestamps_s=_t(abs_frames, fps))  # fmt: skip
    if not leg.screened:  # camera angle / fps / phases make it unreliable
        result = "LEGAL" if ext <= leg.threshold_deg else "INCONCLUSIVE"
        reliability = "estimated"
    elif ext <= leg.threshold_deg:
        result, reliability = "LEGAL", "verified"
    elif ext > leg.threshold_deg + margin:
        result, reliability = "ILLEGAL", "verified"
    else:
        result, reliability = "POSSIBLE_VIOLATION", "verified"
    reason = {
        "LEGAL": "The elbow straightened within the limit.",
        "ILLEGAL": "The elbow straightened clearly beyond the limit plus the measurement margin "
        "(2D video screening, not the official 3D test).",
        "POSSIBLE_VIOLATION": "Over the limit but within the measurement margin: review it "
        "(the official test uses 3D motion capture).",
        "INCONCLUSIVE": "Over the limit, but this clip can't measure the elbow reliably (camera "
        "angle or frame rate). Re-film side-on at 120+ fps.",
    }[result]
    return RuleResult(**base, result=result, measurement=round(ext, 1),
                      confidence=leg.confidence, reliability=reliability,
                      reason=reason, evidence=evidence, frames=abs_frames,
                      timestamps_s=_t(abs_frames, fps))  # fmt: skip


def front_foot_no_ball(d: DeliveryMetrics, fps: float, cfg: RulesSettings) -> RuleResult:
    """Front-foot no-ball: some part of the front foot, grounded or raised, must land behind
    the popping crease. Decided from the calibrated crease when there is one; otherwise from
    the auto-detected crease line (an estimate)."""
    ffc = d.clip_start + d.phases.ffc
    base = {"rule_id": "FRONT_FOOT_NO_BALL", "name": "Front-foot no-ball", "law": cfg.no_ball_law,
            "rule_version": cfg.ruleset_version, "threshold": 0.0, "unit": "cm",
            "frames": [ffc], "timestamps_s": _t([ffc], fps)}  # fmt: skip
    if d.legality.front_foot_no_ball is not None:  # calibrated popping crease
        bad = d.legality.front_foot_no_ball
        return RuleResult(**base, result="ILLEGAL" if bad else "LEGAL", measurement=None,
                          confidence="medium", reliability="verified",
                          reason=("No part of the front foot landed behind the popping crease."
                                  if bad else "The front foot landed behind the popping crease."),
                          evidence=["Front heel checked against the calibrated popping crease at "
                                    f"front-foot contact (frame {ffc})."])  # fmt: skip
    nb = d.no_ball
    if nb is None or nb.status == "not_found":
        return RuleResult(**base, result="NOT_DETECTABLE", measurement=None, confidence="low",
                          reliability="unavailable",
                          reason=(nb.note if nb else "No crease line was found near the front "
                                  "foot.") + " Calibrate the pitch on the session page to check "
                          "it.", evidence=[])  # fmt: skip
    over = nb.status == "no_ball"
    return RuleResult(**base, result="POSSIBLE_VIOLATION" if over else "LEGAL",
                      measurement=nb.margin_cm, confidence="low", reliability="estimated",
                      reason=("The heel appears to land beyond the crease line (auto-detected, "
                              "uncalibrated): check the frame." if over else
                              "The heel appears to land behind the crease line (auto-detected)."),
                      evidence=[f"Heel {abs(nb.margin_cm or 0):.0f} cm "
                                f"{'beyond' if over else 'behind'} the line."])  # fmt: skip


def _not_detectable(rule_id: str, name: str, law: str, needs: str) -> Rule:
    def rule(d: DeliveryMetrics, fps: float, cfg: RulesSettings) -> RuleResult:
        return RuleResult(rule_id=rule_id, name=name, law=law, rule_version=cfg.ruleset_version,
                          result="NOT_DETECTABLE", measurement=None, threshold=None, unit="",
                          confidence="low", reliability="unavailable",
                          reason=f"Not detectable from this footage: needs {needs}.",
                          evidence=[], frames=[], timestamps_s=[])  # fmt: skip

    rule.__doc__ = f"{name}: needs {needs}, which a single bowling video does not provide."
    return rule


def wide(d: DeliveryMetrics, fps: float, cfg: RulesSettings) -> RuleResult:
    """Wide: judged against where the striker stands, which the bowling view doesn't show.
    With a calibrated pitch the line at the bounce is reported as evidence only."""
    res = _not_detectable("WIDE", "Wide", cfg.wide_law, "the striker's position and the ball's "
                          "path as it passes the batter")(d, fps, cfg)  # fmt: skip
    if d.line:
        res = res.model_copy(update={"evidence": [f"Line at the bounce: {d.line} (calibrated)."]})
    return res


DELIVERY_RULES: dict[str, Rule] = {
    "THROWING": throwing,
    "FRONT_FOOT_NO_BALL": front_foot_no_ball,
    "BACK_FOOT_NO_BALL": _not_detectable(
        "BACK_FOOT_NO_BALL",
        "Back-foot no-ball",
        "MCC Law 21.5.1",
        "a calibrated return crease in view at back-foot contact",
    ),
    "HIGH_FULL_TOSS": _not_detectable(
        "HIGH_FULL_TOSS",
        "High full toss (above waist)",
        "MCC Law 41.7",
        "the striker in view and the ball's height as it reaches them",
    ),
    "WIDE": wide,
}


def evaluate_delivery(d: DeliveryMetrics, fps: float, cfg: RulesSettings) -> list[RuleResult]:
    """Every enabled rule for one delivery, in the configured order."""
    return [DELIVERY_RULES[r](d, fps, cfg) for r in cfg.enabled if r in DELIVERY_RULES]


def short_pitched_count(deliveries: Sequence[DeliveryMetrics], cfg: RulesSettings) -> RuleResult:
    """Short-pitched deliveries per over (playing-condition limit). Counted from calibrated
    lengths only; the Law's height test (above the striker's shoulder) can't be checked
    from the bowling view, so a count over the limit is a POSSIBLE_VIOLATION."""
    base = {"rule_id": "SHORT_PITCHED", "name": "Short-pitched deliveries per over",
            "law": cfg.short_pitched_law, "rule_version": cfg.ruleset_version,
            "threshold": float(cfg.short_pitched_per_over), "unit": "per over"}  # fmt: skip
    lengths = [d.length for d in deliveries]
    if not any(lengths):
        return RuleResult(**base, result="NOT_DETECTABLE", measurement=None, confidence="low",
                          reliability="unavailable", frames=[], timestamps_s=[],
                          reason="Needs the pitch calibrated to measure each ball's length.",
                          evidence=[])  # fmt: skip
    overs = [lengths[i : i + 6] for i in range(0, len(lengths), 6)]
    counts = [sum(1 for x in o if x in cfg.short_lengths) for o in overs]
    worst = max(counts)
    over = worst > cfg.short_pitched_per_over
    return RuleResult(**base, result="POSSIBLE_VIOLATION" if over else "LEGAL",
                      measurement=float(worst), confidence="low", reliability="estimated",
                      reason=(f"An over had {worst} short-pitched deliveries (limit "
                              f"{cfg.short_pitched_per_over}); the height test can't be "
                              "checked from this view." if over else
                              "Within the per-over limit (by length; height not checkable)."),
                      evidence=[f"Over {i + 1}: {c} short" for i, c in enumerate(counts)],
                      frames=[], timestamps_s=[])  # fmt: skip


def with_rules(result: SessionResult, cfg: RulesSettings) -> SessionResult:
    """``result`` with every delivery's rule outcomes and the session-level rules filled in
    (recomputed from the stored measurements, so older saved sessions get them too)."""
    deliveries = [
        d.model_copy(update={"rules": evaluate_delivery(d, result.fps, cfg)})
        for d in result.deliveries
    ]
    session = [short_pitched_count(deliveries, cfg)] if deliveries else []
    return result.model_copy(update={"deliveries": deliveries, "session_rules": session})
