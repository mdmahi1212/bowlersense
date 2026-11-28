"""Module A: elbow-extension legality screening and front-foot no-ball check.

2D video screening only. The official ICC test uses 3D motion capture; ``LegalityResult.note``
always says so.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from bowlsense.config import LegalitySettings
from bowlsense.errors import CalibrationError, InvalidInputError
from bowlsense.geometry.angles import FloatArray, joint_angle, keypoint_array, keypoint_track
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
    """Arm-horizontal must come before release and no more than ``screen_max_window_s``
    before it. It is defined by the arm alone (ICC), so it isn't checked against the foot
    contacts, which are the least reliable events in close-ups."""
    window_s = (phases.release - phases.arm_horizontal) / seq.fps
    return 0 <= phases.arm_horizontal < phases.release and window_s <= settings.screen_max_window_s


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
    """The plain-language verdict for one delivery (2D screening, not the ICC test).

    A trustworthy measurement gives within the limit (<= limit) or above it (> limit). An
    untrustworthy one (``problems``: camera angle, frame rate, ...) is inconclusive either
    way: on 36 labelled real clips filmed at 30 fps from in front or behind, illegal actions
    measured about 0 deg, because such a camera can't see the elbow straighten. The measured
    number is still given as a rough guide."""
    if problems:
        side = "over" if flagged else "within"
        return "cannot_judge", (
            f"Inconclusive: {extension:.1f} deg of straightening was measured ({side} the "
            f"{limit:.0f} deg limit), but " + "; ".join(problems) + ", so this video can't "
            "confirm it either way. Re-film side-on at 120+ fps to check."
        )
    if flagged:
        return "not_legal", (
            f"Above limit: the elbow straightened {extension:.1f} deg, more than the "
            f"{limit:.0f} deg limit."
        )
    return "legal", (
        f"Within limit: the elbow straightened {extension:.1f} deg, within the "
        f"{limit:.0f} deg limit."
    )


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


def _extension_to(
    angles: FloatArray, ah: int, end: int, fps: float, settings: LegalitySettings
) -> tuple[float, FloatArray]:
    """Extension over ``[ah, end]`` and the fitted angles it was read from."""
    fitted = fitted_elbow_angles(angles, ah, end, fps, settings)
    return elbow_extension(fitted, ah, end), fitted


def assess_legality(
    seq: PoseSequence,
    phases: PhaseEvents,
    settings: LegalitySettings,
    raw: PoseSequence | None = None,
    popping_crease: Sequence[Point] | None = None,
    release_window: int = 0,
) -> LegalityResult:
    """Screen the bowling action as the ICC regulation defines it: how far the elbow
    straightens from the moment the bowling arm reaches horizontal until the ball is
    released (hyperextension excluded), against the 15 deg limit; plus no-ball if calibrated.

    ``seq`` is the cleaned (smoothed) sequence. ``raw`` is the same clip gated and gap-filled
    but not smoothed; when given, elbow angles come from it, so general smoothing doesn't
    flatten the extension. The angles are then fitted over the window
    (``fitted_elbow_angles``; on synthetic bowlers this is 2.6 deg mean error against 7.6 deg
    for raw angles, which jitter pushes upwards).

    The window must start at a real arm-horizontal: if it can't be found the delivery is not
    measured (no stand-in window). ``release_window`` is how uncertain the release frame is
    (+- frames; 0 = exact, e.g. the ball seen leaving the hand): the extension is also read
    with the release at both ends, and when that range crosses the limit the result is
    inconclusive. Clips that can't support a trustworthy measurement (camera angle, frame
    rate, ...) are unverified and never called over the limit; see ``screening_problems``.
    """
    measured_seq = raw if raw is not None else seq
    angles = reliable_elbow_angles(measured_seq, settings)
    limit = settings.elbow_extension_threshold_deg
    n = angles.shape[0]
    rel = phases.release
    lo = max(0, rel - 2)
    at_release = angles[lo : rel + 3]
    release_deg = float(np.nanmedian(at_release)) if np.isfinite(at_release).any() else None
    if not _arm_horizontal_plausible(seq, phases, settings):
        return _not_measured(
            settings,
            "Not measurable: the moment the bowling arm reaches horizontal (where the ICC "
            "measurement starts) couldn't be found in this clip, so the straightening can't "
            "be measured. Film side-on with the whole arm action in view.",
            "Not measured: arm-horizontal (the start of the ICC window) wasn't found.",
            release_deg,
        )
    ah = phases.arm_horizontal
    try:
        extension, fitted = _extension_to(angles, ah, rel, seq.fps, settings)
        ext_range: tuple[float, float] | None = None
        if release_window > 0:
            early = max(ah + 1, rel - release_window)
            late = min(n - 1, rel + release_window)
            ext_range = (
                _extension_to(angles, ah, early, seq.fps, settings)[0] if early < rel
                else extension,
                _extension_to(angles, ah, late, seq.fps, settings)[0] if late > rel
                else extension,
            )  # fmt: skip
    except InvalidInputError as err:  # elbow hidden around release: report, don't abort
        return _not_measured(
            settings,
            "Not measurable: the bowling elbow isn't visible between arm-horizontal and "
            "release in this clip, so there is no angle to judge. Film side-on with the "
            "bowling arm in view.",
            f"Not measured: {err}",
            release_deg,
        )
    confidence = _confidence(seq, phases, settings)
    note = NOTE
    if settings.use_3d_elbow and arm_is_3d(measured_seq):
        note += " The elbow was measured in 3D estimated from the video (MotionBERT)."
    if seq.view not in ("side", "unknown"):
        confidence = "low"
        note += " Elbow angles are only reliable from a side-on camera."
    problems = screening_problems(seq, phases, extension, settings)
    reason = None
    if problems:
        reason = "Unverified: " + "; ".join(problems) + "."
        note += " " + reason
        confidence = "low"
    if release_deg is not None and release_deg < settings.min_release_elbow_deg:
        return _not_measured(
            settings,
            f"Not measurable: the elbow measures {release_deg:.0f} deg at release, but a "
            "bowling arm is almost straight there, so the arm wasn't tracked correctly in "
            "this clip (often the camera angle). Film side-on with the arm clearly in view.",
            reason or "Not measured: the arm wasn't tracked correctly at release.",
            release_deg,
        ).model_copy(update={"note": note, "elbow_extension_deg": extension})
    if extension > settings.screen_max_plausible_deg:  # no elbow does that: a tracking error
        return _not_measured(
            settings,
            f"Not measurable: the measured {extension:.0f} deg is more than an elbow can "
            "straighten, so the arm wasn't tracked correctly in this clip. Film side-on "
            "with the bowling arm clearly in view.",
            reason or "Not measured: implausible straightening (tracking error).",
            release_deg,
        ).model_copy(update={"note": note, "elbow_extension_deg": extension})
    win = fitted[ah : rel + 1]
    k = int(np.nanargmax(win)) if np.isfinite(win).any() else 0
    bent = int(np.nanargmin(win[: k + 1])) if np.isfinite(win[: k + 1]).any() else 0
    straddle = ext_range is not None and ext_range[0] <= limit < ext_range[1]
    if straddle and ext_range is not None:
        verdict: Literal["legal", "not_legal", "cannot_judge"] = "cannot_judge"
        verdict_text = (
            f"Inconclusive: the elbow straightened {ext_range[0]:.1f}-{ext_range[1]:.1f} deg "
            f"depending on the exact release frame (estimated to +-{release_window} frames), "
            f"which crosses the {limit:.0f} deg limit. Mark the release frame by hand, or "
            "film so the ball is visible leaving the hand, to decide."
        )
    else:
        verdict, verdict_text = legality_verdict(extension, limit, extension > limit, problems)
    return LegalityResult(
        release_elbow_deg=release_deg,
        most_bent_deg=float(win[bent]) if np.isfinite(win[bent]) else None,
        most_bent_frame=ah + bent,
        elbow_extension_deg=extension,
        extension_range_deg=ext_range,
        threshold_deg=limit,
        flagged=verdict == "not_legal",  # only a verified, decisive measurement is flagged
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
