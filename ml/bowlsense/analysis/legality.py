"""Module A: elbow-extension legality screening and front-foot no-ball check.

2D video screening only. The official ICC test uses 3D motion capture; ``LegalityResult.note``
always says so.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from bowlsense.analysis.net_extension import measure_net_extension
from bowlsense.config import LegalitySettings
from bowlsense.errors import CalibrationError, InvalidInputError
from bowlsense.geometry.angles import (
    FloatArray,
    elevation_angle,
    joint_angle,
    keypoint_array,
    keypoint_track,
)
from bowlsense.geometry.body import joint
from bowlsense.schemas import KEYPOINT_NAMES, Confidence, LegalityResult, PhaseEvents, PoseSequence

Point = tuple[float, float]


def _track3(seq: PoseSequence, name: str) -> FloatArray:
    """(frames, 3) x, y, z of one joint; ``NaN`` where it or its depth is missing."""
    out = np.full((len(seq.frames), 3), np.nan)
    for i, f in enumerate(seq.frames):
        k = f.keypoints.get(name)
        if k is not None and k.z is not None:
            out[i] = (k.x, k.y, k.z)
    return out


ARM_3D_MIN_COVERAGE = 0.8  # use 3D only when the lifted depth covers most frames


def arm_is_3d(seq: PoseSequence) -> bool:
    """True when the bowling arm has 3D-lifted depth (MotionBERT) on most frames."""
    if not seq.frames:
        return False
    names = [joint(seq.bowling_arm, "bowling", p) for p in ("shoulder", "elbow", "wrist")]
    have = np.all([np.isfinite(_track3(seq, n)[:, 2]) for n in names], axis=0)
    return float(np.mean(have)) >= ARM_3D_MIN_COVERAGE


def elbow_angles(seq: PoseSequence, use_3d: bool = False) -> FloatArray:
    """Bowling-arm elbow angle per frame (180 = straight); ``NaN`` where a joint is missing.

    2D by default. ``use_3d`` measures in MotionBERT's lifted 3D when the sequence has depth;
    it is off because on 275 labelled real releases the lifted elbow read a median 147 deg
    (10% below 60 deg) against 160 deg in 2D, for arms that are nearly straight there."""
    arm = seq.bowling_arm
    names = [joint(arm, "bowling", p) for p in ("shoulder", "elbow", "wrist")]
    if use_3d and arm_is_3d(seq):
        return joint_angle(*(_track3(seq, n) for n in names))
    return joint_angle(*(keypoint_track(seq, n) for n in names))


def foreshortened(seq: PoseSequence, min_ratio: float) -> FloatArray:
    """Per frame: True where the bowling upper arm or forearm looks shorter on screen than
    ``min_ratio`` of its normal (95th-percentile) length, i.e. it points towards or away from
    the camera. A 2D elbow angle there is unreliable: the arm *looks* bent when it isn't."""
    arm = seq.bowling_arm
    sh, el, wr = (
        keypoint_track(seq, joint(arm, "bowling", p)) for p in ("shoulder", "elbow", "wrist")
    )
    upper = np.linalg.norm(el - sh, axis=1)
    fore = np.linalg.norm(wr - el, axis=1)
    out = np.zeros(len(seq.frames), dtype=bool)
    for seg in (upper, fore):
        if np.isfinite(seg).sum() < 3:
            continue
        normal = float(np.nanpercentile(seg, 95))
        if normal > 0:
            out |= np.nan_to_num(seg / normal, nan=1.0) < min_ratio
    return out


def without_hyperextension(
    seq: PoseSequence, angles: FloatArray, side_min_deg: float
) -> FloatArray:
    """Elbow angles with hyperextension removed, as the ICC regulation requires.

    An inside angle can't tell an elbow bent the normal way from one bent backwards past
    straight (hyperextension), so a hyperextending arm would read as a bend that then
    "straightens". The side the elbow bends to is the sign of the 2D cross product of the
    upper arm and the forearm; the normal (flexion) side is the one taken by the clearly bent
    frames (more than ``side_min_deg`` from straight, which hyperextension never reaches).
    Frames bent to the other side are hyperextension and count as straight (180 deg)."""
    arm = seq.bowling_arm
    sh, el, wr = (
        keypoint_track(seq, joint(arm, "bowling", p)) for p in ("shoulder", "elbow", "wrist")
    )
    upper, fore = el - sh, wr - el
    cross = upper[:, 0] * fore[:, 1] - upper[:, 1] * fore[:, 0]
    bend = 180.0 - angles
    clear = np.isfinite(cross) & np.isfinite(bend) & (bend > side_min_deg)
    if not clear.any():
        return angles  # never clearly bent: the side can't be told (and it hardly matters)
    side = np.sign(float(np.sum(np.sign(cross[clear]))))
    if side == 0:
        return angles
    backwards = np.isfinite(cross) & (np.sign(cross) == -side)
    return np.where(backwards, 180.0, angles)


def reliable_elbow_angles(seq: PoseSequence, settings: LegalitySettings) -> FloatArray:
    """Elbow angles with the foreshortened frames removed (``NaN``), so a single frame where
    the arm points at the camera can't fake a bend and a "straightening", and with
    hyperextension counted as straight (``without_hyperextension``)."""
    angles = elbow_angles(seq, settings.use_3d_elbow)
    if not (settings.use_3d_elbow and arm_is_3d(seq)):
        angles = without_hyperextension(seq, angles, settings.flexion_side_min_deg)
    return np.where(foreshortened(seq, settings.min_segment_ratio), np.nan, angles)


def elbow_extension(angles: FloatArray, arm_horizontal: int, release: int) -> float:
    """How much the arm straightens between arm-horizontal and release.

    ``max(angle over [AH, release]) - min(angle over [AH, frame of that max])``: from the
    most-flexed point up to the straightest point that follows it.

    Raises:
        InvalidInputError: if the window is empty or has no valid angle.
    """
    if not 0 <= arm_horizontal <= release < angles.shape[0]:
        raise InvalidInputError(
            f"Need 0 <= arm_horizontal ({arm_horizontal}) <= release ({release}) < "
            f"{angles.shape[0]} frames."
        )
    window = angles[arm_horizontal : release + 1]
    if not np.isfinite(window).any():
        raise InvalidInputError(
            "The elbow is not visible between arm-horizontal and release, so elbow extension "
            "can't be measured. Film side-on with the bowling arm unobstructed."
        )
    k = int(np.nanargmax(window))
    return float(window[k] - np.nanmin(window[: k + 1]))


def fitted_elbow_angles(
    angles: FloatArray, arm_horizontal: int, release: int, fps: float, settings: LegalitySettings
) -> FloatArray:
    """Smooth elbow angles over ``[AH, release]`` with a least-squares polynomial.

    The elbow straightens in about 50 ms (a handful of frames), so general keypoint
    smoothing flattens it, while raw angles are noisy and ``max - min`` picks up that noise.
    A low-order polynomial fitted over the window (padded by ``fit_pad_s``) follows a smooth
    straightening while averaging noise across every frame. Outside the window the result is
    ``NaN``.

    Raises:
        InvalidInputError: if too few valid angles are available for the fit.
    """
    n = angles.shape[0]
    pad = round(settings.fit_pad_s * fps)
    lo, hi = max(0, arm_horizontal - pad), min(n - 1, release + pad)
    t = np.arange(lo, hi + 1, dtype=np.float64)
    seg = angles[lo : hi + 1]
    ok = np.isfinite(seg)
    if int(ok.sum()) < 2:
        raise InvalidInputError(
            "Too few frames with a visible elbow around release to measure extension. "
            "Film at 120 fps or more with the bowling arm unobstructed."
        )
    # few frames (low fps: arm-horizontal to release can be 2-3 frames at 30 fps): fit a lower
    # degree than configured rather than not measuring at all (such clips are unverified)
    degree = min(settings.fit_degree, int(ok.sum()) - 1)
    coeffs = np.polyfit(t[ok] - arm_horizontal, seg[ok], degree)
    out = np.full(n, np.nan)
    window = np.arange(arm_horizontal, release + 1, dtype=np.float64)
    out[arm_horizontal : release + 1] = np.clip(
        np.polyval(coeffs, window - arm_horizontal), 0.0, 180.0
    )
    return out


def _confidence(seq: PoseSequence, phases: PhaseEvents, settings: LegalitySettings) -> Confidence:
    _, conf = keypoint_array(seq)
    names = [joint(seq.bowling_arm, "bowling", p) for p in ("elbow", "wrist")]
    cols = [KEYPOINT_NAMES.index(n) for n in names]
    window = conf[phases.arm_horizontal : phases.release + 1][:, cols]
    mean_conf = float(window.mean()) if window.size else 0.0
    if seq.fps >= settings.high_conf_fps and mean_conf > settings.high_conf_keypoint:
        return "high"
    if seq.fps >= settings.medium_conf_fps:
        return "medium"
    return "low"


def front_foot_no_ball(
    seq: PoseSequence, phases: PhaseEvents, popping_crease: Sequence[Point]
) -> bool:
    """True if no part of the front foot is behind the popping crease at front-foot contact.

    The front heel is used (the toe if the heel isn't detected). "Behind" is the bowler's side
    of the line, taken from where the back foot landed at back-foot contact. A heel exactly
    on the line is not behind it (no-ball).

    Raises:
        CalibrationError: if the crease isn't two distinct points or the back foot sits on it.
        InvalidInputError: if the needed keypoints are missing.
    """
    if len(popping_crease) != 2:
        raise CalibrationError("The popping crease needs exactly two image points.")
    a = np.asarray(popping_crease[0], dtype=np.float64)
    b = np.asarray(popping_crease[1], dtype=np.float64)
    direction = b - a
    if float(np.hypot(*direction)) < 1e-9:
        raise CalibrationError("The two popping-crease points are identical.")

    def side(p: FloatArray) -> float:
        rel = p - a
        return float(direction[0] * rel[1] - direction[1] * rel[0])

    arm = seq.bowling_arm
    back = keypoint_track(seq, joint(arm, "back", "ankle"))[phases.bfc]
    if not np.isfinite(back).all():
        raise InvalidInputError("Back ankle not visible at back-foot contact.")
    bowler_side = side(back)
    if bowler_side == 0.0:
        raise CalibrationError("The back foot is on the crease line; check the crease points.")
    heel = keypoint_track(seq, joint(arm, "front", "heel"))[phases.ffc]
    if not np.isfinite(heel).all():
        heel = keypoint_track(seq, joint(arm, "front", "toe"))[phases.ffc]
    if not np.isfinite(heel).all():
        raise InvalidInputError("Front heel and toe not visible at front-foot contact.")
    behind = side(heel) * bowler_side > 0.0
    return not behind


def _arm_horizontal_plausible(
    seq: PoseSequence, phases: PhaseEvents, settings: LegalitySettings
) -> bool:
    """Arm-horizontal must come before release, no more than ``screen_max_window_s`` before
    it, and the upper arm must really be (near) horizontal there: within
    ``arm_horizontal_tolerance_deg`` when the exact crossing wasn't seen. It is defined by the
    arm alone (ICC), so it isn't checked against the foot contacts."""
    ah, rel = phases.arm_horizontal, phases.release
    if not (0 <= ah < rel and (rel - ah) / seq.fps <= settings.screen_max_window_s):
        return False
    arm = seq.bowling_arm
    sh = keypoint_track(seq, joint(arm, "bowling", "shoulder"))[ah]
    el = keypoint_track(seq, joint(arm, "bowling", "elbow"))[ah]
    if not (np.isfinite(sh).all() and np.isfinite(el).all()):
        return True  # not visible exactly there: the phase detector placed it from neighbours
    elev = float(elevation_angle(sh, el))
    return abs(elev) <= settings.arm_horizontal_tolerance_deg


def screening_problems(
    seq: PoseSequence, phases: PhaseEvents, extension: float, settings: LegalitySettings
) -> list[str]:
    """Why this clip can't be screened for elbow extension (empty list = it can)."""
    problems = []
    if seq.fps < settings.screen_min_fps:
        problems.append(
            f"the video is {seq.fps:.0f} fps; at least {settings.screen_min_fps:.0f} fps is "
            "needed to see the elbow straighten"
        )
    if seq.view not in settings.screen_views:
        problems.append(f"the camera is {seq.view}-on; elbow angles need a side-on camera")
    if not phases.bfc < phases.release or phases.release <= 0:
        problems.append("the release couldn't be placed after the delivery stride")
    elif phases.confidence < settings.screen_min_phase_confidence and not (
        phases.bfc <= phases.ffc <= phases.release
    ):
        problems.append("the delivery phases couldn't be found reliably")
    if extension > settings.screen_max_plausible_deg:
        problems.append(
            f"the measured {extension:.0f} deg is beyond what an elbow can straighten, so the "
            "arm wasn't tracked correctly"
        )
    return problems


def legality_verdict(
    extension: float, limit: float, flagged: bool, problems: Sequence[str] = ()
) -> tuple[Literal["legal", "not_legal", "cannot_judge"], str]:
    """The verdict for one measured delivery (2D screening, not the ICC test): legal when the
    elbow straightened no more than the limit, illegal when more.

    A measurement the clip can't fully support (``problems``: camera angle, frame rate, ...)
    still gives legal or illegal from the angle, and says so in words; its confidence is
    "low". Caution: from in front or behind, or at 30 fps, a straightening can be missed (on
    36 labelled real clips some illegal actions measured about 0 deg there)."""
    word = "Illegal" if flagged else "Legal"
    rel = "more than" if flagged else "within"
    text = f"{word}: the elbow straightened {extension:.1f} deg, {rel} the {limit:.0f} deg limit."
    if problems:
        text += (
            " Low confidence: " + "; ".join(problems) + ". Re-film side-on at 120+ fps to "
            "confirm."
        )
    return ("not_legal" if flagged else "legal"), text


NOTE = "2D video screening only. The official ICC test uses 3D motion capture."


def _not_measured(
    settings: LegalitySettings, text: str, reason: str, release_deg: float | None = None
) -> LegalityResult:
    """A delivery whose elbow extension can't be measured: no verdict either way."""
    return LegalityResult(
        elbow_extension_deg=0.0,
        threshold_deg=settings.elbow_extension_threshold_deg,
        flagged=False,
        screened=False,
        measured=False,
        verdict="cannot_judge",
        verdict_text=text,
        not_screened_reason=reason,
        confidence="low",
        note=NOTE,
        front_foot_no_ball=None,
        release_elbow_deg=release_deg,
    )


def assess_legality(
    seq: PoseSequence,
    phases: PhaseEvents,
    settings: LegalitySettings,
    raw: PoseSequence | None = None,
    popping_crease: Sequence[Point] | None = None,
) -> LegalityResult:
    """Screen the bowling action as the ICC regulation defines it, with the net-extension
    procedure from bowlsense-main (``net_extension.measure_net_extension``): the elbow angle at
    release minus the most-bent angle since the upper arm last rose through horizontal,
    straightening only, against the 15 deg limit; plus the front-foot no-ball if the crease is
    calibrated.

    ``seq`` is the cleaned (smoothed) sequence. ``raw`` is the same clip gated and gap-filled
    but not smoothed; when given, the angles come from it, because smoothing flattens the
    straightening peak at release (about 3 deg low on synthetic 240 fps bowlers).

    Two outcomes for a measured delivery, legal or illegal, always decided from the angle; the
    clip's weaknesses (camera angle, frame rate, few clean frames) lower the confidence and are
    named. ``cannot_judge`` only when no elbow angle at all is visible around release.
    """
    limit = settings.elbow_extension_threshold_deg
    net = measure_net_extension(raw if raw is not None else seq, phases.release, settings)
    if not net.measured:
        return _not_measured(
            settings,
            "Not measurable: the bowling elbow isn't visible between arm-horizontal and "
            "release in this clip, so there is no angle to judge. Film side-on with the "
            "bowling arm in view, or mark the elbow by hand.",
            "Not measured: " + " ".join(net.notes),
        )
    extension = net.net_extension_deg
    problems = screening_problems(seq, phases, extension, settings)
    flagged = extension > limit
    verdict, verdict_text = legality_verdict(extension, limit, flagged, problems)
    verdict_text += (
        f" Elbow {net.min_angle_deg:.0f} deg at its most bent and "
        f"{net.angle_at_release_deg:.0f} deg at release (measurement margin "
        f"+-{net.error_margin_deg:.0f} deg)."
    )
    if net.notes:
        verdict_text += " " + " ".join(net.notes)
    confidence = _confidence(seq, phases, settings)
    if net.tier == "medium" and confidence == "high":
        confidence = "medium"
    if net.tier == "low" or problems:
        confidence = "low"
    reason = ("Unverified: " + "; ".join(problems) + ".") if problems else None
    note = NOTE + (f" {reason}" if reason else "")
    return LegalityResult(
        release_elbow_deg=net.angle_at_release_deg,
        most_bent_deg=net.min_angle_deg,
        most_bent_frame=net.min_frame,
        elbow_extension_deg=extension,
        threshold_deg=limit,
        flagged=flagged,
        screened=not problems,
        verdict=verdict,
        verdict_text=verdict_text,
        not_screened_reason=reason,
        confidence=confidence,
        note=note,
        front_foot_no_ball=(
            None if popping_crease is None else front_foot_no_ball(seq, phases, popping_crease)
        ),
    )
