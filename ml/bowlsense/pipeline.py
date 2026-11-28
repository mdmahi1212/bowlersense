"""Orchestration: video -> pose sequence (front end) -> per-delivery analysis (modules A-E).

``run_pipeline`` is the full session pipeline: clipping, modules A-G, rendering, coach and PDF.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from bowlsense.analysis.alignment import assess_alignment
from bowlsense.analysis.biomech import biomech_curves, biomechanics
from bowlsense.analysis.compare import compare_to_references, consistency, load_references
from bowlsense.analysis.delivery import assess_ball
from bowlsense.analysis.fatigue import assess_fatigue, assess_workload, delivery_fatigue_input
from bowlsense.analysis.faults import assess_faults
from bowlsense.analysis.injury import assess_injury, injury_features
from bowlsense.analysis.legality import assess_legality
from bowlsense.analysis.noball import detect_no_ball, rough_speed_kmh
from bowlsense.config import Settings
from bowlsense.detect.action import (
    action_evidence,
    arm_raise,
    better_bowler,
    box_height,
    candidate_tracks,
)
from bowlsense.detect.ball import YoloBallDetector, track_ball
from bowlsense.detect.person import (
    PersonTrack,
    match_anchor,
    select_bowler,
    track_people_in_video,
)
from bowlsense.detect.selector import load_selector
from bowlsense.errors import (
    BowlSenseError,
    InvalidInputError,
    PhaseDetectionError,
    PoseQualityError,
)
from bowlsense.geometry.angles import FloatArray, keypoint_track
from bowlsense.geometry.body import (
    BowlingArmResult,
    detect_bowling_arm,
    detect_bowling_arm_at_release,
    estimate_height_px,
    joint,
    runup_window,
)
from bowlsense.geometry.pitch import PitchCalibration
from bowlsense.io.quality import (
    check_pose,
    check_video,
    estimate_view,
    sharpness,
    video_quality,
)
from bowlsense.io.slowmo import SlowMotion, capture_fps_from_metadata, estimate_slowmo, retime
from bowlsense.io.video import VideoInfo, iter_frames, probe_video, read_frame
from bowlsense.phases.ball_release import refine_release_with_ball
from bowlsense.phases.heuristic import detect_phases, refine_release
from bowlsense.phases.model import load_phase_model
from bowlsense.phases.seqclf import load_classifier
from bowlsense.pose.base import PoseBackend, load_backend
from bowlsense.pose.smoothing import clean_sequence
from bowlsense.render.clipping import ClipWindow, clip_windows, find_releases, sub_sequence
from bowlsense.rules import with_rules
from bowlsense.schemas import (
    KEYPOINT_NAMES,
    AlignmentResult,
    AngleSeries,
    Arm,
    BallTrack,
    ConsistencyResult,
    DeliveryAnalysis,
    DeliveryMetrics,
    DeliveryTypeResult,
    FatigueResult,
    FramePose,
    NoBallResult,
    PeopleTracks,
    PoseSequence,
    ReleaseEvent,
    SessionResult,
    TrackedPerson,
    View,
    WorkloadResult,
)

log = logging.getLogger(__name__)
Point = tuple[float, float]


class FrontEndResult(BaseModel):
    """The bowler's raw pose from a video, plus what was learned about the recording."""

    model_config = ConfigDict(frozen=True)

    video: VideoInfo
    sequence: PoseSequence  # raw keypoints; view and bowling arm filled in
    warnings: list[str]
    bowler_track_id: int | None
    backend: str
    video_fps: float = 0.0  # the file's own (playback) frame rate
    slow_motion: SlowMotion = SlowMotion(factor=1.0, source="none")
    arm_method: str = "unknown"  # how the bowling arm was decided
    arm_confident: bool = True  # False: a best guess the user should confirm
    view_source: str = "estimated"  # "user" when set on upload / in the session settings


def _visible_frames(seq: PoseSequence) -> int:
    return sum(any(kp is not None for kp in f.keypoints.values()) for f in seq.frames)


def _pose_from_json(path: Path, info: VideoInfo) -> PoseSequence:
    if not path.is_file():
        raise InvalidInputError(f"Pose JSON not found: {path}")
    seq = PoseSequence.model_validate_json(path.read_text(encoding="utf-8"))
    if (seq.width, seq.height) != (info.width, info.height):
        raise InvalidInputError(
            f"Pose JSON is for a {seq.width}x{seq.height} video but {Path(info.path).name} is "
            f"{info.width}x{info.height}."
        )
    ratio = seq.fps / info.fps
    if abs(seq.fps - info.fps) > 0.5 and not (ratio > 1.5 and abs(ratio - round(ratio)) < 0.05):
        raise InvalidInputError(
            f"Pose JSON is at {seq.fps:g} fps but the video is {info.fps:g} fps."
        )
    return seq


def choose_bowling_arm(
    seq: PoseSequence, settings: Settings, known: Arm | None = None
) -> BowlingArmResult:
    """The bowling arm: the bowler profile's if known; else the elbow raised at release
    (release from the learned phase model, when enabled); else peak wrist speed.

    On real 30 fps match footage the elbow-at-learned-release rule was right 84.5% of the
    time (94% on the held-out test videos) against 59% for peak wrist speed.
    """
    if known is not None:
        return BowlingArmResult(arm=known, left_peak_px_s=float("nan"),
                                right_peak_px_s=float("nan"), method="profile")  # fmt: skip
    weights = settings.storage.models_path / settings.phases.model_file
    if settings.phases.use_model and weights.is_file():
        model = load_phase_model(weights)
        best = max(
            (model.predict(seq.model_copy(update={"bowling_arm": a})) for a in ("right", "left")),
            key=lambda p: p.release_confidence,
        )
        return detect_bowling_arm_at_release(seq, best.release)
    return detect_bowling_arm(seq)


def extract_pose(
    video: Path,
    settings: Settings,
    *,
    backend: str | None = None,
    allow_low_fps: bool = False,
    bowler_track_id: int | None = None,
    pose_json: Path | None = None,
    bowling_arm: Arm | None = None,
    people_out: Path | None = None,
    bowler_anchor: list[tuple[int, tuple[float, float, float, float]]] | None = None,
    slow_motion: float | None = 1.0,
    camera_view: View | None = None,
) -> FrontEndResult:
    """Video -> the bowler's pose sequence with view and bowling arm set.

    With ``pose_json`` the keypoints come from that file (a saved ``PoseSequence``) instead
    of the detector and pose model; the video is still checked. ``bowling_arm`` (from the
    bowler's profile) skips arm detection. With ``pose.lift_3d`` on, MotionBERT fills ``z``.
    ``people_out`` receives every tracked person (``PeopleTracks``) as soon as tracking is
    done, so the user can pick the right bowler even if a later step fails.

    ``slow_motion`` is how many times the clip is slowed down (1 = real time, ``None`` =
    detect it). The returned sequence and ``video.fps`` are on the real-time base
    (file fps x factor); ``video_fps`` keeps the file's own rate for playback.
    ``camera_view`` (from the user) replaces the estimated camera view.
    """
    info = probe_video(video)
    pick_warning = ""
    file_fps = info.fps
    if slow_motion is not None:  # known factor: fail fast on a clip that is too slow anyway
        check_video(info.model_copy(update={"fps": file_fps * slow_motion}), settings.video,
                    allow_low_fps)  # fmt: skip
    saved_factor: float | None = None
    track_id: int | None = None
    used_backend = "pose-json"
    if pose_json is not None:
        seq = _pose_from_json(pose_json, info)
        if seq.fps > file_fps * 1.5:  # a saved pose already on a slow-motion time base
            saved_factor = seq.fps / file_fps
            seq = retime(seq, 1.0 / saved_factor)
    else:
        name = backend or settings.pose.backend
        models = settings.storage.models_path
        tracks = track_people_in_video(video, models, settings.detect, info.fps)
        selector_file = models / settings.detect.selector_model
        scorer = load_selector(selector_file) if selector_file.is_file() else None
        if bowler_anchor:  # the user's pick, by where they were (ids can change)
            bowler_track_id = match_anchor(tracks, bowler_anchor)
            if bowler_track_id is None:
                pick_warning = (
                    "The person you picked couldn't be found again, so the bowler "
                    "was chosen automatically. Pick them again on the session page."
                )
        bowler = select_bowler(
            tracks, info.width, settings.detect.min_track_frames, bowler_track_id,
            scorer=scorer, frame_height=info.height, n_frames=info.frame_count,
            min_size_frac=settings.detect.min_size_frac,
            dominant_ratio=settings.detect.dominant_mover_ratio,
        )  # fmt: skip
        track_id, used_backend = bowler.track_id, name
        people: PeopleTracks | None = None
        if people_out is not None:
            people = PeopleTracks(
                width=info.width, height=info.height, fps=info.fps,
                frame_count=info.frame_count, chosen_track_id=bowler.track_id,
                chosen_by="user" if bowler_track_id is not None else "auto",
                people=[
                    TrackedPerson(track_id=t.track_id, frames=t.frames,
                                  boxes=[tuple(round(v, 1) for v in b) for b in t.boxes])
                    for t in tracks if len(t.frames) >= settings.detect.min_track_frames
                ],
            )  # fmt: skip
            people_out.parent.mkdir(parents=True, exist_ok=True)
            people_out.write_text(people.model_dump_json(), encoding="utf-8")
        pose = load_backend(name, settings.pose, models)
        frames = _track_pose(video, bowler, pose, info.fps)
        if not frames:
            raise InvalidInputError(f"No frames could be decoded from {video.name}.")
        if bowler_track_id is None:  # automatic pick: make sure this person actually bowls
            det = settings.detect
            mine = action_evidence([
                arm_raise(f.keypoints, box_height(bowler, f.frame_idx), det.action_min_conf)
                for f in frames if bowler.box_at(f.frame_idx) is not None
            ])  # fmt: skip
            switch = better_bowler(
                bowler, mine,
                candidate_tracks(tracks, det.min_track_frames, det.min_size_frac,
                                 det.action_candidates),
                video, pose, max(1, round(info.fps / det.action_sample_fps)),
                det.action_min_conf, det.action_min_raise, det.action_margin,
            )  # fmt: skip
            if switch is not None:
                log.info("bowler: switched from track %d to track %d (arm action)",
                         bowler.track_id, switch.track_id)  # fmt: skip
                bowler = switch
                track_id = bowler.track_id
                frames = _track_pose(video, bowler, pose, info.fps)
                if people is not None and people_out is not None:
                    people = people.model_copy(update={"chosen_track_id": bowler.track_id})
                    people_out.write_text(people.model_dump_json(), encoding="utf-8")
        seq = PoseSequence(fps=info.fps, width=info.width, height=info.height, frames=frames)

    if saved_factor is not None:
        slowmo = SlowMotion(factor=saved_factor, source="user" if slow_motion else "auto")
    elif (
        slow_motion is None
        and (captured := capture_fps_from_metadata(video)) is not None
        and (captured > file_fps * 1.5)
    ):  # the phone recorded the real capture rate: use it instead of estimating
        slowmo = SlowMotion(factor=round(captured / file_fps, 3), source="file")
    elif slow_motion is None:
        rough = clean_sequence(seq, settings.pose)
        rough = rough.model_copy(
            update={"bowling_arm": choose_bowling_arm(rough, settings, bowling_arm).arm}
        )
        slowmo = estimate_slowmo(rough, settings)
    elif slow_motion != 1.0:
        slowmo = SlowMotion(factor=float(slow_motion), source="user")
    else:
        slowmo = SlowMotion(factor=1.0, source="none")
    seq = retime(seq, slowmo.factor)
    info = info.model_copy(update={"fps": file_fps * slowmo.factor})
    warnings = check_video(info, settings.video, allow_low_fps)
    if pick_warning:
        warnings.append(pick_warning)
    if slowmo.factor != 1.0:
        how = {"auto": "detected", "file": "read from the file"}.get(slowmo.source, "set")
        warnings.insert(
            0,
            f"Slow-motion video ({how} about {slowmo.factor:g}x): analysed at the real-time "
            f"rate of {info.fps:.0f} fps (the file is {file_fps:.0f} fps)."
            + (" The factor is estimated, so speeds are approximate." if how == "detected" else ""),
        )
    cleaned = clean_sequence(seq, settings.pose)
    arm_switched = False
    arm_result = choose_bowling_arm(cleaned, settings, bowling_arm)
    arm = arm_result.arm
    cleaned = cleaned.model_copy(update={"bowling_arm": arm})
    try:
        first_release = find_releases(cleaned, settings.clipping)[0]
    except PhaseDetectionError:
        if bowling_arm is not None:  # the profile's arm: trust it
            raise
        other: Arm = "left" if arm == "right" else "right"
        flipped = cleaned.model_copy(update={"bowling_arm": other})
        first_release = find_releases(flipped, settings.clipping)[0]  # raises if neither arm
        log.info("bowling arm switched to %s: the %s wrist never rose above the shoulder",
                 other, arm)  # fmt: skip
        arm, cleaned = other, flipped
        arm_switched = True
    arm_confident = arm_is_confident(cleaned, arm_result, settings) and not arm_switched
    if not arm_confident:
        warnings.append(
            f"The bowling arm ({arm}-arm) is a best guess ({arm_result.method.replace('_', ' ')}"
            "): check it under 'Camera view & bowling arm' and re-analyse if it's wrong."
        )
    window = runup_window(cleaned, settings.body, release=first_release)
    view = camera_view or estimate_view(cleaned, window, settings.video, release=first_release)
    warnings += check_pose(seq, _visible_frames(seq), settings.video)
    log.info("front end: %s arm (%s), %s view, %d warning(s)", arm, arm_result.method, view,
             len(warnings))  # fmt: skip
    seq = seq.model_copy(update={"bowling_arm": arm, "view": view})
    if settings.pose.wrist_refine and used_backend != "pose-json":  # keep imported poses as-is
        from bowlsense.pose.refine import refine_wrist

        seq = refine_wrist(video, seq, find_releases(cleaned, settings.clipping), settings.pose)
    if settings.pose.lift_3d:  # optional, feature-flagged; every module works in 2D without it
        from bowlsense.pose.lift3d import lift_sequence, load_lifter

        lifter = load_lifter(
            settings.storage.models_path / settings.pose.lift_model, settings.pose.lift_window
        )
        seq = lift_sequence(seq, lifter)
    return FrontEndResult(
        video=info,
        sequence=seq,
        warnings=warnings,
        bowler_track_id=track_id,
        backend=used_backend,
        video_fps=file_fps,
        slow_motion=slowmo,
        arm_method="profile" if bowling_arm else arm_result.method,
        arm_confident=arm_confident,
        view_source="user" if camera_view else "estimated",
    )


def _track_pose(video: Path, track: PersonTrack, pose: PoseBackend, fps: float) -> list[FramePose]:
    """The pose model on ``track``'s box in every frame of the video (empty where unseen)."""
    empty = dict.fromkeys(KEYPOINT_NAMES)
    frames: list[FramePose] = []
    for idx, frame in iter_frames(video):
        box = track.box_at(idx)
        kps = pose.estimate(frame, box) if box is not None else dict(empty)
        frames.append(FramePose(frame_idx=idx, t=idx / fps, keypoints=kps))
    return frames


def models_used(settings: Settings, backend: str) -> dict[str, str]:
    """The model files this run actually used (role -> file), for the Models page."""
    pose = (
        settings.pose.rtm_model
        if backend == "rtm"
        else settings.pose.mediapipe_model if backend == "mediapipe" else "imported keypoints"
    )
    used = {"pose": pose, "person_detector": settings.detect.yolo_model,
            "ball_detector": settings.detect.yolo_model}  # fmt: skip
    if settings.phases.use_model:
        used["release_model"] = settings.phases.model_file
    if settings.pose.lift_3d:
        used["lift_3d"] = settings.pose.lift_model
    return used


def arm_is_confident(seq: PoseSequence, arm: BowlingArmResult, settings: Settings) -> bool:
    """Whether the detected bowling arm is clear-cut: from the profile/user, a clear elbow
    height difference at release, or one wrist clearly faster than the other."""
    if arm.method == "profile":
        return True
    if arm.method == "elbow_at_release" and arm.elbow_margin_px is not None:
        try:
            height = estimate_height_px(seq, settings.body).height_px
        except BowlSenseError:
            return False
        return arm.elbow_margin_px >= settings.body.arm_confident_elbow_frac * height
    if arm.method == "wrist_speed":
        return arm.ratio >= settings.body.arm_confident_speed_ratio
    return False


def classify_delivery_type(
    seq: PoseSequence, release: int, weights: Path
) -> DeliveryTypeResult | None:
    """Pace or spin from the learned sequence classifier (2.5 s before to 0.5 s after
    release); ``None`` when no trained model is present."""
    if not weights.is_file():
        return None
    fps = seq.fps
    a, z = max(0, release - round(2.5 * fps)), min(len(seq.frames), release + round(0.5 * fps) + 1)
    probs = load_classifier(weights).predict_proba(
        seq.model_copy(update={"frames": seq.frames[a:z]})
    )
    p_fast = probs.get("fast", 0.0)
    return DeliveryTypeResult(delivery_type="fast" if p_fast >= 0.5 else "spin", p_fast=p_fast)


def analyze_delivery(
    raw: PoseSequence,
    settings: Settings,
    *,
    delivery_idx: int = 0,
    popping_crease: Sequence[Point] | None = None,
    fatigue_index: float | None = None,
    release: int | None = None,
) -> DeliveryAnalysis:
    """Run phases and modules A-D on one delivery's raw pose sequence. ``release`` (a frame
    of this clip, e.g. set by the user) overrides the detected release."""
    seq = clean_sequence(raw, settings.pose)
    unsmoothed = clean_sequence(raw, settings.pose, smooth=False)
    height = estimate_height_px(seq, settings.body).height_px
    models = settings.storage.models_path
    learned_release: int | None = release
    if learned_release is None and settings.phases.use_model:
        # The learned model finds the release robustly on low-fps match footage; the rules
        # are frame-precise on clean high-fps clips. Use the rules when they agree with the
        # model to within ``phases.model_agreement_s``, else trust the model.
        pred = load_phase_model(models / settings.phases.model_file).predict(seq)
        guess = pred.release
        if pred.step_frames > 1.0:  # model ran on a subsampled clip: refine at full rate
            arm = seq.bowling_arm
            guess = refine_release(
                keypoint_track(seq, joint(arm, "bowling", "wrist")),
                keypoint_track(seq, joint(arm, "bowling", "shoulder")),
                seq.fps, guess, int(np.ceil(pred.step_frames)),
                settings.phases.release_refine_frames,
            )  # fmt: skip
        by_rules = detect_phases(seq, height, settings.phases, raw=unsmoothed)
        tolerance = round(settings.phases.model_agreement_s * seq.fps)
        learned_release = None if abs(by_rules.release - guess) <= tolerance else guess
    phases = detect_phases(seq, height, settings.phases, raw=unsmoothed, release=learned_release)
    type_file = models / settings.delivery.type_model_file
    delivery_type = classify_delivery_type(seq, phases.release, type_file)
    # the release is exact when given (seen leaving the hand, or set by the user); otherwise
    # it is estimated to +- release_estimate_window_s, which legality takes into account
    release_window = (
        0
        if release is not None
        else max(1, round(settings.phases.release_estimate_window_s * seq.fps))
    )
    legality = assess_legality(
        seq, phases, settings.legality, raw=unsmoothed, popping_crease=popping_crease,
        release_window=release_window,
    )  # fmt: skip
    try:
        alignment = assess_alignment(seq, phases, settings.alignment, raw=unsmoothed)
    except PoseQualityError as err:  # shoulders/hips hidden: report it, don't abort
        alignment = AlignmentResult(
            action_type="unknown", shoulder_angle_bfc_deg=None, hip_angle_bfc_deg=None,
            hip_shoulder_diff_bfc_deg=None, counter_rotation_deg=None,
            counter_rotation_flagged=None, hip_shoulder_sep_ffc_deg=None,
            notes=[f"Alignment not measured: {err}"],
        )  # fmt: skip
    faults = assess_faults(seq, phases, height, settings, raw=unsmoothed)
    features = injury_features(seq, phases, alignment, faults, settings, fatigue_index)
    return DeliveryAnalysis(
        height_px=height,
        phases=phases,
        legality=legality,
        alignment=alignment,
        faults=faults,
        injury=assess_injury(features, settings.injury),
        fatigue_input=delivery_fatigue_input(delivery_idx, seq, phases, height, faults, settings),
        delivery_type=delivery_type,
        release_source=(
            "user" if release is not None else "model" if learned_release is not None else "rules"
        ),
    )


class SessionAnalysis(BaseModel):
    """Every delivery found in one video, with its clip window, plus session fatigue."""

    windows: list[ClipWindow]
    deliveries: list[DeliveryAnalysis]
    fatigue: FatigueResult
    consistency: ConsistencyResult


def _with_ball(
    front: FrontEndResult,
    cleaned: PoseSequence,
    window: ClipWindow,
    delivery: DeliveryAnalysis,
    detector: YoloBallDetector,
    calibration: PitchCalibration | None,
    settings: Settings,
) -> DeliveryAnalysis:
    """Track the ball from this delivery's release and add module F's metrics."""
    release = window.start + delivery.phases.release
    wrist = keypoint_track(cleaned, joint(cleaned.bowling_arm, "bowling", "wrist"))[release]
    if not np.isfinite(wrist).all():
        track = BallTrack(points=[])
    else:
        frames = iter_frames(Path(front.video.path), max(0, release - 1))
        track = track_ball(
            frames, detector, release, (float(wrist[0]), float(wrist[1])), front.video.fps,
            settings.ball, settings.delivery.first_ball_within_frames,
        )  # fmt: skip
    ball = assess_ball(track, calibration, front.video.fps, settings.delivery)
    return delivery.model_copy(update={"ball": ball, "ball_track": track})


def analyze_session(
    front: FrontEndResult,
    settings: Settings,
    popping_crease: Sequence[Point] | None = None,
    calibration: PitchCalibration | None = None,
    track_ball_flight: bool = True,
) -> SessionAnalysis:
    """Split the video into deliveries around each release and analyse each one (modules
    A-E), then track the ball from each release (module F)."""
    raw = front.sequence
    cleaned = clean_sequence(raw, settings.pose)
    releases = find_releases(cleaned, settings.clipping)
    windows = clip_windows(releases, len(raw.frames), raw.fps, settings.clipping)
    log.info("session: %d deliver%s found", len(windows), "y" if len(windows) == 1 else "ies")
    deliveries = [
        analyze_delivery(
            sub_sequence(raw, w), settings, delivery_idx=i, popping_crease=popping_crease
        )
        for i, w in enumerate(windows)
    ]
    if track_ball_flight:
        detector = YoloBallDetector(settings.storage.models_path, settings.detect, settings.ball)
        if settings.phases.ball_release:  # the exact frame the ball leaves the hand
            for i, (w, d) in enumerate(zip(windows, deliveries, strict=True)):
                if d.release_source == "user":
                    continue
                found = refine_release_with_ball(
                    Path(front.video.path), cleaned, w.start + d.phases.release, d.height_px,
                    detector, settings.phases,
                )  # fmt: skip
                if found is not None and found != w.start + d.phases.release:
                    redo = analyze_delivery(
                        sub_sequence(raw, w), settings, delivery_idx=i,
                        popping_crease=popping_crease, release=found - w.start,
                    )  # fmt: skip
                    deliveries[i] = redo.model_copy(update={"release_source": "ball"})
        deliveries = [
            _with_ball(front, cleaned, w, d, detector, calibration, settings)
            for w, d in zip(windows, deliveries, strict=True)
        ]
    references = load_references(settings.compare.reference_path)
    if references:
        deliveries = [
            d.model_copy(
                update={
                    "comparisons": compare_to_references(
                        clean_sequence(sub_sequence(raw, w), settings.pose).model_copy(
                            update={"bowling_arm": raw.bowling_arm}
                        ),
                        d.phases,
                        references,
                        settings.compare,
                    )
                }
            )
            for w, d in zip(windows, deliveries, strict=True)
        ]
    fatigue = assess_fatigue([d.fatigue_input for d in deliveries], settings.fatigue)
    return SessionAnalysis(
        windows=windows,
        deliveries=deliveries,
        fatigue=fatigue,
        consistency=consistency(deliveries, settings.compare),
    )


# --- full session pipeline (Phase 12) -----------------------------------------------------------

ProgressFn = Callable[[float, str], None]


class PipelineOptions(BaseModel):
    """Per-run choices (CLI flags / API session fields)."""

    model_config = ConfigDict(frozen=True)

    backend: str | None = None
    allow_low_fps: bool = False
    bowler_track_id: int | None = None
    # (frame, box) pairs sampled from the picked person's track: re-matching uses all of them,
    # so one unlucky frame can't silently drop the user's pick.
    bowler_anchor: list[tuple[int, tuple[float, float, float, float]]] | None = None
    pose_json: Path | None = None
    bowling_arm: Arm | None = None
    calibration_points: list[list[float]] | None = None
    use_llm: bool = True
    slow_motion: float | None = None  # slow-down factor; None = detect, 1 = real time
    camera_view: View | None = None  # None = estimate it
    recorded_on: date | None = None
    workload_history: list[tuple[date, int]] | None = None  # None: no bowler profile


def _series(name: str, values: FloatArray) -> AngleSeries:
    return AngleSeries(
        name=name,
        values=[float(v) if np.isfinite(v) else None for v in values],
        frames=list(range(len(values))),
    )


def delivery_angles(seq: PoseSequence) -> list[AngleSeries]:
    """The charted angle series of one (cleaned) delivery clip."""
    from bowlsense.analysis.legality import elbow_angles
    from bowlsense.render.overlay import front_knee_angles
    from bowlsense.render.report_pdf import trunk_lean

    return [
        _series("elbow", elbow_angles(seq)),
        _series("front_knee", front_knee_angles(seq)),
        _series("trunk_lean", trunk_lean(seq)),
    ]


def delivery_metrics(
    idx: int,
    analysis: DeliveryAnalysis,
    clip: PoseSequence,
    window: ClipWindow,
    keyframes: dict[str, str],
    settings: Settings | None = None,
) -> DeliveryMetrics:
    """Flatten one ``DeliveryAnalysis`` into the ``DeliveryMetrics`` contract."""
    m = analysis.faults.measurements
    stride = m.get("OVERSTRIDE", m.get("UNDERSTRIDE"))
    ball = analysis.ball
    return DeliveryMetrics(
        delivery_idx=idx,
        phases=analysis.phases,
        action_type=analysis.alignment.action_type,
        legality=analysis.legality,
        faults=analysis.faults.faults,
        technique_score=analysis.faults.technique_score,
        injury=analysis.injury,
        speed_kmh=ball.speed_kmh if ball else None,
        length=ball.length if ball else None,
        line=ball.line if ball else None,
        pitch_xy=ball.pitch_xy if ball else None,
        release_height_pct=m.get("LOW_RELEASE"),
        stride_pct=stride,
        angles=delivery_angles(clip),
        clip_start=window.start,
        clip_stop=window.stop,
        alignment=analysis.alignment,
        fault_measurements=m,
        not_measured=analysis.faults.not_measured,
        delivery_type=analysis.delivery_type,
        release_source=analysis.release_source,
        ball_notes=ball.notes if ball else [],
        ball_track=analysis.ball_track,
        comparisons=analysis.comparisons,
        keyframes=keyframes,
        biomechanics=(
            biomechanics(clip, analysis.phases, analysis.height_px, analysis.alignment, settings)
            if settings is not None
            else []
        ),
        biomech_curves=(
            biomech_curves(clip, settings.pose.savgol_window_s) if settings is not None else []
        ),
        release_event=release_event(analysis, clip, window, settings),
        speed_estimate_kmh=(
            rough_speed_kmh(
                analysis.ball_track.points,
                window.start + analysis.phases.release,
                clip.fps,
                analysis.height_px,
                clip.view,
                settings.delivery,
            )
            if settings is not None
            and analysis.ball_track is not None
            and not (ball and ball.speed_kmh is not None)
            else None
        ),
    )


def cut_off_warnings(metrics: Sequence[DeliveryMetrics], fps: float) -> list[str]:
    """Warn when a delivery's clip ends at (or right after) its release: the video or the
    bowler's tracking stopped there, so follow-through measures are missing."""
    out = []
    for d in metrics:
        stop = d.clip_stop if d.clip_stop is not None else d.clip_start + d.phases.release + 1
        after = (stop - (d.clip_start + d.phases.release)) / max(fps, 1e-6)
        if after < 0.15:
            out.append(
                f"Delivery {d.delivery_idx + 1}: the video or the bowler's tracking ends right at "
                "the release, so the follow-through can't be measured and the release frame may "
                "be off. Keep filming for a second after the ball is bowled."
            )
    return out


def release_event(
    analysis: DeliveryAnalysis, clip: PoseSequence, window: ClipWindow, settings: Settings | None
) -> ReleaseEvent:
    """The release with its evidence: joint positions, the ball if seen, method, and an
    honest +-window when it is an estimate rather than seen in the footage."""
    rel = analysis.phases.release
    f = clip.frames[min(max(rel, 0), len(clip.frames) - 1)] if clip.frames else None

    def at(part: str) -> tuple[float, float] | None:
        kp = f.keypoints.get(joint(clip.bowling_arm, "bowling", part)) if f else None
        return None if kp is None else (round(kp.x, 1), round(kp.y, 1))

    absolute = window.start + rel
    ball = None
    if analysis.ball_track is not None:
        ball = next(((round(x, 1), round(y, 1)) for fr, x, y, _ in analysis.ball_track.points
                     if fr == absolute), None)  # fmt: skip
    exact = analysis.release_source in ("ball", "user")
    est_window = 0
    if not exact:
        secs = settings.phases.release_estimate_window_s if settings else 0.01
        est_window = max(1, round(secs * clip.fps))
    return ReleaseEvent(
        frame=absolute, t=round(absolute / clip.fps, 4) if clip.fps else 0.0,
        method=analysis.release_source, reliability="exact" if exact else "estimated",
        window_frames=est_window, confidence=float(analysis.phases.confidence),
        arm=clip.bowling_arm, wrist=at("wrist"), elbow=at("elbow"), shoulder=at("shoulder"),
        ball=ball,
    )  # fmt: skip


def mark_provenance(
    metrics: list[DeliveryMetrics], raw: PoseSequence, min_conf: float
) -> list[DeliveryMetrics]:
    """Label each bowling-arm joint at release as "detected" (the pose model saw it with
    confidence >= ``min_conf`` in the raw, unsmoothed pose) or "interpolated" (filled from
    neighbouring frames). A release with interpolated joints is an estimate."""
    by = {f.frame_idx: f for f in raw.frames}
    out = []
    for m in metrics:
        ev = m.release_event
        if ev is None:
            out.append(m)
            continue
        f = by.get(ev.frame)
        src = {}
        for part in ("shoulder", "elbow", "wrist"):
            kp = f.keypoints.get(joint(raw.bowling_arm, "bowling", part)) if f else None
            src[part] = "detected" if kp is not None and kp.conf >= min_conf else "interpolated"
        upd: dict[str, object] = {"joint_source": src}
        if "interpolated" in src.values() and ev.reliability == "exact" and ev.method == "ball":
            upd["reliability"] = "estimated"
        out.append(m.model_copy(update={"release_event": ev.model_copy(update=upd)}))
    return out


def front_foot_check(
    video: Path,
    cleaned: PoseSequence,
    window: ClipWindow,
    analysis: DeliveryAnalysis,
    settings: Settings,
) -> NoBallResult | None:
    """Auto-detected crease no-ball screen at this delivery's front-foot contact."""
    ffc = window.start + analysis.phases.ffc
    pose = next((f for f in cleaned.frames if f.frame_idx == ffc), None)
    try:
        frame = read_frame(video, ffc)
    except BowlSenseError:
        return None
    return detect_no_ball(frame, pose, cleaned.bowling_arm, analysis.height_px, settings.delivery)


def similar_actions(deliveries: Sequence[DeliveryAnalysis]) -> list[tuple[str, float]]:
    """Reference actions by mean similarity over the session, best first."""
    sims: dict[str, list[float]] = {}
    for d in deliveries:
        for c in d.comparisons:
            sims.setdefault(c.name, []).append(c.similarity_pct)
    ranked = [(name, round(float(np.mean(v)), 1)) for name, v in sims.items()]
    return sorted(ranked, key=lambda kv: -kv[1])


def run_pipeline(
    video: Path,
    out_dir: Path,
    settings: Settings,
    *,
    session_id: str,
    options: PipelineOptions | None = None,
    progress: ProgressFn | None = None,
    track_ball_flight: bool = True,
) -> SessionResult:
    """Video -> every artifact (overlay, keyframes, charts, PDF, pose.json, result.json) in
    ``out_dir`` and the ``SessionResult`` (artifact paths relative to ``out_dir``)."""
    from bowlsense.coach.llm import generate_report
    from bowlsense.coach.prompts import summarise_session
    from bowlsense.geometry.pitch import calibrate
    from bowlsense.render.keyframes import export_keyframes
    from bowlsense.render.overlay import OverlayPainter, OverlaySegment, render_overlay
    from bowlsense.render.report_pdf import ReportDelivery, ReportInput, build_report

    opts = options or PipelineOptions()

    timings: dict[str, float] = {}  # seconds spent in each stage (measured)
    clock: dict[str, float | str] = {"stage": "", "t0": time.perf_counter()}

    def report(pct: float, stage: str) -> None:
        now = time.perf_counter()
        if clock["stage"]:
            name = str(clock["stage"])
            timings[name] = round(timings.get(name, 0.0) + now - float(clock["t0"]), 3)
        clock["stage"], clock["t0"] = stage, now
        log.info("pipeline %3.0f%% %s", pct, stage)
        if progress is not None:
            progress(pct, stage)

    report(2, "checking video and estimating pose")
    front = extract_pose(
        video, settings, backend=opts.backend, allow_low_fps=opts.allow_low_fps,
        bowler_track_id=opts.bowler_track_id, pose_json=opts.pose_json,
        bowling_arm=opts.bowling_arm, people_out=out_dir / "people.json",
        bowler_anchor=opts.bowler_anchor,
        slow_motion=opts.slow_motion, camera_view=opts.camera_view,
    )  # fmt: skip
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pose.json").write_text(front.sequence.model_dump_json(), encoding="utf-8")
    report(45, "analysing deliveries")
    points = opts.calibration_points
    calibration = calibrate([(p[0], p[1]) for p in points]) if points else None
    session = analyze_session(
        front, settings, calibration=calibration, track_ball_flight=track_ball_flight
    )
    report(65, "rendering overlay video")
    cleaned = clean_sequence(front.sequence, settings.pose)
    segments = [
        OverlaySegment(start=w.start, stop=w.stop, phases=d.phases, legality=d.legality)
        for w, d in zip(session.windows, session.deliveries, strict=True)
    ]
    overlay = render_overlay(video, cleaned, segments, out_dir / "overlay.mp4", settings.render)
    report(80, "exporting keyframes")
    painter = OverlayPainter(cleaned, segments, settings.render)
    report_deliveries, metrics = [], []
    artifacts = {"overlay": overlay.name, "pose": "pose.json"}
    for i, (seg, delivery) in enumerate(zip(segments, session.deliveries, strict=True)):
        folder = out_dir / "keyframes" / f"delivery_{i + 1:02d}"
        keyframes = export_keyframes(video, painter, seg, folder, settings.render)
        rel = {ev: p.relative_to(out_dir).as_posix() for ev, p in keyframes.items()}
        clip = sub_sequence(cleaned, session.windows[i])
        report_deliveries.append(
            ReportDelivery(index=i, analysis=delivery, sequence=clip, keyframes=keyframes)
        )
        metrics.append(
            delivery_metrics(i, delivery, clip, session.windows[i], rel, settings).model_copy(
                update={
                    "no_ball": front_foot_check(
                        video, cleaned, session.windows[i], delivery, settings
                    )
                }
            )
        )
    report(88, "writing coach report")
    seq = front.sequence
    summary = summarise_session(
        session.deliveries, session.fatigue, session.consistency, seq.view, seq.bowling_arm,
        settings,
    )  # fmt: skip
    (out_dir / "coach_summary.json").write_text(summary.model_dump_json(), encoding="utf-8")
    artifacts["coach_summary"] = "coach_summary.json"
    coach = generate_report(summary, settings.coach, use_llm=opts.use_llm)
    report(94, "building PDF report")
    pdf = build_report(
        ReportInput(
            video_name=video.name, created=datetime.now(), view=seq.view,
            bowling_arm=seq.bowling_arm, fps=front.video.fps,
            quality_warnings=front.warnings, deliveries=report_deliveries,
            coach_text=coach.text,
        ),
        out_dir / "report.pdf", out_dir / "charts",
        settings.legality.elbow_extension_threshold_deg,
    )  # fmt: skip
    artifacts["report"] = pdf.name
    today = opts.recorded_on or datetime.now(UTC).date()
    n = len(session.deliveries)
    workload = (
        assess_workload(opts.workload_history, today, n, settings.workload)
        if opts.workload_history is not None
        else WorkloadResult(balls_this_session=n, note="No bowler profile: workload not tracked.")
    )
    metrics = mark_provenance(metrics, front.sequence, settings.pose.min_conf)
    result = SessionResult(
        session_id=session_id,
        deliveries=metrics,
        consistency_score=session.consistency.score,
        fatigue=session.fatigue,
        workload=workload,
        similar_pros=similar_actions(session.deliveries),
        coach_report=coach.text,
        quality_warnings=front.warnings + cut_off_warnings(metrics, front.video.fps),
        artifacts=artifacts,
        fps=front.video.fps,
        width=front.video.width,
        height=front.video.height,
        frame_count=front.video.frame_count,
        view=seq.view,
        bowling_arm=seq.bowling_arm,
        quality=video_quality(
            front.video, front.video.fps, front.sequence, sharpness(video), settings.video
        ),
        stage_timings_s=dict(timings),
        frames_analysed=len(front.sequence.frames),
        models_used=models_used(settings, front.backend),
        bowling_arm_method=front.arm_method,
        bowling_arm_confident=front.arm_confident,
        view_source=front.view_source,
        pose_backend=front.backend,
        bowler_track_id=front.bowler_track_id,
        video_fps=front.video_fps or front.video.fps,
        slow_motion_factor=front.slow_motion.factor,
        slow_motion_source=front.slow_motion.source,
        consistency=session.consistency,
        coach_source=coach.source,
        coach_note=coach.note,
    )
    result = with_rules(result, settings.rules)

    (out_dir / "result.json").write_text(result.model_dump_json(indent=1), encoding="utf-8")
    report(100, "done")
    return result


def reanalyse_delivery(
    video: Path,
    out_dir: Path,
    result: SessionResult,
    index: int,
    release: int,
    settings: Settings,
) -> SessionResult:
    """Re-run one delivery with the release at clip frame ``release`` (set by the user),
    reusing the saved pose (``out_dir/pose.json``); keyframes are redrawn, ball metrics kept.
    Returns the updated result (also written to ``out_dir/result.json``)."""
    from bowlsense.render.keyframes import export_keyframes
    from bowlsense.render.overlay import OverlayPainter, OverlaySegment

    pose = PoseSequence.model_validate_json((out_dir / "pose.json").read_text(encoding="utf-8"))
    old = result.deliveries[index]
    stop = old.clip_stop or len(pose.frames)
    if not 0 < release < stop - old.clip_start:
        raise InvalidInputError(f"Release frame {release} is outside this delivery's clip.")
    window = ClipWindow(start=old.clip_start, stop=stop, release=old.clip_start + release)
    analysis = analyze_delivery(
        sub_sequence(pose, window), settings, delivery_idx=index, release=release
    )
    cleaned = clean_sequence(pose, settings.pose)
    clip = sub_sequence(cleaned, window)
    refs = load_references(settings.compare.reference_path)
    analysis = analysis.model_copy(
        update={
            "ball": None,
            "comparisons": (
                compare_to_references(clip, analysis.phases, refs, settings.compare) if refs else []
            ),
        }
    )
    segments = []
    for i, d in enumerate(result.deliveries):
        phases = analysis.phases if i == index else d.phases
        legality = analysis.legality if i == index else d.legality
        segments.append(OverlaySegment(start=d.clip_start, stop=d.clip_stop or len(pose.frames),
                                       phases=phases, legality=legality))  # fmt: skip
    painter = OverlayPainter(cleaned, segments, settings.render)
    folder = out_dir / "keyframes" / f"delivery_{index + 1:02d}"
    keyframes = export_keyframes(video, painter, segments[index], folder, settings.render)
    rel = {ev: p.relative_to(out_dir).as_posix() for ev, p in keyframes.items()}
    new = delivery_metrics(index, analysis, clip, window, rel, settings).model_copy(
        update={
            "speed_kmh": old.speed_kmh, "length": old.length, "line": old.line,
            "pitch_xy": old.pitch_xy, "ball_notes": old.ball_notes, "ball_track": old.ball_track,
            "no_ball": front_foot_check(video, cleaned, window, analysis, settings),
        }
    )  # fmt: skip
    deliveries = list(result.deliveries)
    deliveries[index] = new
    updated = with_rules(result.model_copy(update={"deliveries": deliveries}), settings.rules)
    (out_dir / "result.json").write_text(updated.model_dump_json(indent=1), encoding="utf-8")
    return updated
