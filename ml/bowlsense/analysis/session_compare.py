"""Session against session (or against a chosen standard session): every metric both
sessions measured, the change, what the change means for that metric, and a coach review
built only from those numbers.

Each metric declares which direction is better (or that neither is, e.g. stride length is
individual) and a noise threshold: changes smaller than that are "unchanged", never called
an improvement. Metrics only one session measured are listed as not comparable.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
from pydantic import BaseModel

from bowlsense.coach.drills import drills_for
from bowlsense.schemas import DeliveryMetrics, SessionResult

Direction = Literal["higher", "lower", "none"]
Status = Literal["improved", "declined", "unchanged", "changed", "not_comparable"]


class MetricChange(BaseModel):
    """One metric in both sessions."""

    key: str
    label: str
    unit: str
    direction: Direction
    noise: float
    a: float | None
    b: float | None
    diff: float | None
    pct: float | None  # only where a ratio is meaningful
    status: Status


class SessionComparison(BaseModel):
    """``GET /compare``: B against A (A = the earlier session or the standard)."""

    a_id: str
    b_id: str
    a_is_standard: bool
    metrics: list[MetricChange]
    improved: list[str]
    declined: list[str]
    unchanged: list[str]
    not_comparable: list[str]
    coach_review: str


def _mean(xs: list[float | None]) -> float | None:
    v = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else None


def _bm(key: str) -> Callable[[DeliveryMetrics], float | None]:
    return lambda d: next((m.value for m in d.biomechanics if m.key == key), None)


def _ms(a: str, b: str) -> Callable[[DeliveryMetrics], float | None]:
    def f(d: DeliveryMetrics) -> float | None:
        ev = d.release_event
        fps = (ev.frame / ev.t) if ev and ev.t else None
        if not fps:
            return None
        pa, pb = getattr(d.phases, a), getattr(d.phases, b)
        return (pb - pa) / fps * 1000.0 if pb > pa else None

    return f


Getter = Callable[[DeliveryMetrics], float | None]

# key, label, unit, direction, noise, per-delivery value, is a % change meaningful
CATALOGUE: list[tuple[str, str, str, Direction, float, Getter, bool]] = [
    ("technique", "Technique score", "/100", "higher", 3.0, lambda d: d.technique_score, False),
    ("injury", "Injury load", "/100", "lower", 5.0, lambda d: d.injury.overall, False),
    ("elbow_ext", "Elbow straightening", "deg", "lower", 3.0,
     lambda d: d.legality.elbow_extension_deg if d.legality.measured else None, False),
    ("release_elbow", "Elbow at release", "deg", "none", 4.0,
     lambda d: d.legality.release_elbow_deg, False),
    ("release_height", "Release height", "% height", "higher", 2.0,
     lambda d: d.release_height_pct, False),
    ("stride", "Delivery stride", "% height", "none", 3.0, lambda d: d.stride_pct, False),
    ("arm_speed", "Peak arm speed", "deg/s", "higher", 50.0, _bm("arm_angular_velocity"), True),
    ("knee_collapse", "Front-knee collapse", "deg", "lower", 4.0,
     lambda d: d.fault_measurements.get("KNEE_COLLAPSE"), False),
    ("lateral_flexion", "Trunk side-bend at release", "deg", "lower", 4.0,
     lambda d: d.fault_measurements.get("LATERAL_FLEXION"), False),
    ("stride_time", "Back-foot to front-foot", "ms", "none", 15.0, _ms("bfc", "ffc"), True),
    ("brace_time", "Front-foot contact to release", "ms", "none", 15.0,
     _ms("ffc", "release"), True),
    ("speed", "Ball speed (calibrated)", "km/h", "higher", 2.0, lambda d: d.speed_kmh, True),
    ("faults", "Faults per delivery", "", "lower", 0.3, lambda d: float(len(d.faults)), False),
]  # fmt: skip


def _status(direction: Direction, noise: float, diff: float) -> Status:
    if abs(diff) < noise:
        return "unchanged"
    if direction == "none":
        return "changed"
    better = diff > 0 if direction == "higher" else diff < 0
    return "improved" if better else "declined"


def compare_sessions(
    a: SessionResult, b: SessionResult, a_is_standard: bool = False
) -> SessionComparison:
    """Every catalogued metric of B against A, classified per its own direction and noise."""
    rows: list[MetricChange] = []
    for key, label, unit, direction, noise, fn, ratio in CATALOGUE:
        va = _mean([fn(d) for d in a.deliveries])
        vb = _mean([fn(d) for d in b.deliveries])
        if va is None or vb is None:
            rows.append(MetricChange(key=key, label=label, unit=unit, direction=direction,
                                     noise=noise, a=va, b=vb, diff=None, pct=None,
                                     status="not_comparable"))  # fmt: skip
            continue
        diff = vb - va
        pct = diff / abs(va) * 100.0 if ratio and abs(va) > 1e-9 else None
        rows.append(MetricChange(key=key, label=label, unit=unit, direction=direction,
                                 noise=noise, a=round(va, 2), b=round(vb, 2),
                                 diff=round(diff, 2), pct=None if pct is None else round(pct, 1),
                                 status=_status(direction, noise, diff)))  # fmt: skip
    group = {s: [r.label for r in rows if r.status == s]
             for s in ("improved", "declined", "unchanged", "not_comparable")}  # fmt: skip
    return SessionComparison(
        a_id=a.session_id, b_id=b.session_id, a_is_standard=a_is_standard, metrics=rows,
        improved=group["improved"], declined=group["declined"], unchanged=group["unchanged"],
        not_comparable=group["not_comparable"],
        coach_review=coach_review(a, b, rows, a_is_standard),
    )  # fmt: skip


def _fmt(r: MetricChange) -> str:
    unit = "" if r.unit in ("", "/100") else f" {r.unit}"
    return f"{r.label} {r.a:g} -> {r.b:g}{unit}"


def coach_review(
    a: SessionResult, b: SessionResult, rows: list[MetricChange], a_is_standard: bool
) -> str:
    """A short review from the measured changes only: what improved, declined, held, what is
    within noise, and drills for the faults that are still there in B."""
    ref = "the standard" if a_is_standard else "the earlier session"
    imp = [r for r in rows if r.status == "improved"]
    dec = [r for r in rows if r.status == "declined"]
    same = [r for r in rows if r.status == "unchanged"]
    lines = [f"Compared with {ref} ({len(a.deliveries)} vs {len(b.deliveries)} deliveries):"]
    lines.append("Improved: " + ("; ".join(_fmt(r) for r in imp) if imp else "nothing clearly."))
    lines.append("Declined: " + ("; ".join(_fmt(r) for r in dec) if dec else "nothing clearly."))
    if same:
        lines.append("Within measurement noise (treat as unchanged): "
                     + ", ".join(r.label for r in same) + ".")  # fmt: skip
    counts: dict[str, int] = {}
    names: dict[str, str] = {}
    for d in b.deliveries:
        for f in d.faults:
            counts[f.code] = counts.get(f.code, 0) + 1
            names[f.code] = f.name
    top = sorted(counts, key=lambda c: -counts[c])[:2]
    if top:
        tips = []
        for c in top:
            drill = next(iter(drills_for(c)), None)
            tips.append(f"{names[c]} ({counts[c]}/{len(b.deliveries)} balls)"
                        + (f": {drill.name} ({drill.reps})" if drill else ""))  # fmt: skip
        lines.append("Priorities next session: " + "; ".join(tips) + ".")
    elif dec:
        lines.append(f"Priority next session: {dec[0].label}.")
    lines.append("Differences come from 2D video; small changes can be camera or tracking noise.")
    return "\n".join(lines)
