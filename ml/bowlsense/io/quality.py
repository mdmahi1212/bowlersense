"""Recording-quality checks and camera-view estimation (spec Section 5)."""

from __future__ import annotations

import numpy as np

from bowlsense.config import VideoSettings
from bowlsense.errors import LowFpsError
from bowlsense.geometry.angles import keypoint_array, keypoint_track, midpoint
from bowlsense.io.video import VideoInfo
from bowlsense.schemas import KEYPOINT_NAMES, PoseSequence, VideoQuality, View


def check_video(info: VideoInfo, settings: VideoSettings, allow_low_fps: bool = False) -> list[str]:
    """Frame-rate and resolution checks on the file itself.

    Raises:
        LowFpsError: below ``min_fps_hard`` unless ``allow_low_fps``.
    """
    warnings: list[str] = []
    if info.fps < settings.min_fps_hard:
        if not allow_low_fps:
            raise LowFpsError(info.fps, settings.min_fps_hard)
        warnings.append(
            f"Video is {info.fps:.0f} fps, below the {settings.min_fps_hard:.0f} fps minimum; "
            "phase timing, elbow and release metrics are unreliable."
        )
    elif info.fps < settings.min_fps_recommended:
        warnings.append(
            f"Video is {info.fps:.0f} fps (below {settings.min_fps_recommended:.0f}): release "
            "metrics less reliable. Use slow-motion recording if your phone has it."
        )
    if min(info.width, info.height) < settings.min_height_px:
        warnings.append(
            f"Resolution {info.width}x{info.height} is below {settings.min_height_px}p; "
            "keypoints will be less precise."
        )
    return warnings


def check_pose(seq: PoseSequence, bowler_frames: int, settings: VideoSettings) -> list[str]:
    """Checks on the tracked bowler: visibility and keypoint confidence."""
    warnings: list[str] = []
    n = len(seq.frames)
    visible = bowler_frames / n if n else 0.0
    if visible < settings.min_bowler_visible_frac:
        warnings.append(
            f"The bowler was found in only {visible:.0%} of frames (want "
            f"{settings.min_bowler_visible_frac:.0%}). Keep the whole run-up in frame."
        )
    _, conf = keypoint_array(seq)
    core = [KEYPOINT_NAMES.index(k) for k in KEYPOINT_NAMES[:17]]  # body joints, not feet
    detected = conf[:, core][conf[:, core] > 0]
    mean_conf = float(detected.mean()) if detected.size else 0.0
    if mean_conf < settings.min_mean_keypoint_conf:
        warnings.append(
            f"Mean keypoint confidence is {mean_conf:.2f} (want "
            f"{settings.min_mean_keypoint_conf:.2f}). Improve lighting or move the camera closer."
        )
    return warnings


def head_profile(
    seq: PoseSequence, centre: int, half_s: float, min_conf: float
) -> tuple[float, float] | None:
    """(ear-to-ear width, nose offset from the ear midpoint), both image-x over torso length,
    medians within ``centre +- half_s``.

    A bowler keeps looking at the target through the delivery, so the head is a steadier
    clue to the camera angle than the shoulders (which turn during the action). Seen from
    the side the head is in profile: the ears overlap and the nose sticks out past them.
    From in front or behind, the nose sits between the ears. None when the head or torso
    isn't visible."""
    h = max(1, round(half_s * seq.fps))
    widths, offsets = [], []
    for f in seq.frames[max(0, centre - h) : centre + h + 1]:
        k = f.keypoints
        le, re_, nose = k.get("l_ear"), k.get("r_ear"), k.get("nose")
        ls, rs, lh, rh = (k.get(n) for n in ("l_shoulder", "r_shoulder", "l_hip", "r_hip"))
        if not (le and re_ and nose and ls and rs and lh and rh):
            continue
        if min(le.conf, re_.conf) < min_conf:
            continue
        torso = float(np.hypot((ls.x + rs.x - lh.x - rh.x) / 2, (ls.y + rs.y - lh.y - rh.y) / 2))
        if torso > 0:
            widths.append(abs(le.x - re_.x) / torso)
            offsets.append(abs(nose.x - (le.x + re_.x) / 2) / torso)
    if not widths:
        return None
    return float(np.median(widths)), float(np.median(offsets))


def estimate_view(
    seq: PoseSequence,
    runup: tuple[int, int],
    settings: VideoSettings,
    release: int | None = None,
) -> View:
    """Side vs front vs behind.

    From the run-up: running across a side-on camera, the shoulders are seen edge-on
    (narrow); running towards or away from the camera they're seen at full width. Front vs
    behind: a bowler approaching the camera grows, one running away shrinks.

    When the run-up says little (no run-up in the clip, or no clear approach towards or away
    from the camera) and ``release`` is given, the head decides: a head in profile around
    release (``head_profile``: the nose well out past the ears) means a side-on camera. Without
    that, the shoulder order decides: facing the camera, a person's right shoulder is on the
    image left.
    """

    def by_head() -> View | None:
        if release is None:
            return None
        head = head_profile(seq, release, settings.head_window_s, settings.head_min_conf)
        if head is None:
            return None
        width, offset = head
        profile = offset >= settings.side_nose_offset_strong or (
            offset >= settings.side_nose_offset and offset >= settings.side_nose_ratio * width
        )
        return "side" if profile else None

    start, stop = runup
    if stop - start < 2:
        return by_head() or "unknown"
    l_sh = keypoint_track(seq, "l_shoulder")[start:stop]
    r_sh = keypoint_track(seq, "r_shoulder")[start:stop]
    nose = keypoint_track(seq, "nose")[start:stop, 1]
    ankles = np.fmax(
        keypoint_track(seq, "l_ankle")[start:stop, 1], keypoint_track(seq, "r_ankle")[start:stop, 1]
    )
    size = ankles - nose
    ok = np.isfinite(size) & (size > 0) & np.isfinite(l_sh[:, 0]) & np.isfinite(r_sh[:, 0])
    if ok.sum() < 2:
        return by_head() or "unknown"
    width = np.abs(l_sh[ok, 0] - r_sh[ok, 0]) / size[ok]
    if float(np.median(width)) < settings.front_view_width_ratio:
        return "side"
    sizes = size[ok]
    k = max(1, len(sizes) // 4)
    change = float(np.median(sizes[-k:]) / np.median(sizes[:k]) - 1.0)
    if change > settings.approach_size_change:
        return "front"
    if change < -settings.approach_size_change:
        return "behind"
    head = by_head()
    if head is not None:
        return head
    order = np.median(r_sh[ok, 0] - l_sh[ok, 0])
    return "front" if order < 0 else "behind"


def bowler_centre_track(seq: PoseSequence) -> np.ndarray:
    """Hip midpoint per frame (used by tests and diagnostics)."""
    return midpoint(keypoint_track(seq, "l_hip"), keypoint_track(seq, "r_hip"))


def sharpness(video: object, samples: int = 20) -> float | None:
    """Median variance of the Laplacian over ``samples`` evenly spaced frames: low values mean
    a blurry image (motion blur or focus). None if no frame could be read."""
    import cv2

    from bowlsense.io.video import iter_frames, probe_video

    info = probe_video(video)  # type: ignore[arg-type]
    n = max(1, info.frame_count)
    wanted = {round(i * (n - 1) / max(1, samples - 1)) for i in range(samples)}
    values = [
        float(cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        for idx, f in iter_frames(video, 0, max(wanted) + 1)  # type: ignore[arg-type]
        if idx in wanted
    ]
    return float(np.median(values)) if values else None


KEY_JOINTS = ("l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
              "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle", "nose")  # fmt: skip


def _clip(v: float) -> float:
    return float(min(1.0, max(0.0, v)))


def video_quality(
    info: VideoInfo, real_fps: float, seq: PoseSequence, blur: float | None, settings: VideoSettings
) -> VideoQuality:
    """A 0-100 recording-quality score from measured facts: resolution, real-time frame rate,
    sharpness, how often the bowler was tracked, and how visible the key joints were."""
    frames = len(seq.frames) or 1
    tracked = sum(any(kp is not None for kp in f.keypoints.values()) for f in seq.frames)
    confs = [
        kp.conf for f in seq.frames for j in KEY_JOINTS if (kp := f.keypoints.get(j)) is not None
    ]
    visibility = float(np.mean(confs)) if confs else 0.0
    parts = {
        "resolution": _clip(info.width * info.height / (1280 * 720)),
        "frame_rate": _clip(real_fps / settings.min_fps_recommended),
        "sharpness": (
            _clip((blur or 0.0) / settings.sharp_laplacian_var) if blur is not None else 0.0
        ),
        "tracking": _clip(tracked / frames * visibility / 0.8),
    }
    weights = {"resolution": 0.25, "frame_rate": 0.30, "sharpness": 0.20, "tracking": 0.25}
    score = 100.0 * sum(weights[k] * v for k, v in parts.items())
    return VideoQuality(
        score=round(score, 1), width=info.width, height=info.height, real_fps=round(real_fps, 1),
        blur_variance=None if blur is None else round(blur, 1),
        bowler_tracked_frac=round(tracked / frames, 3), joint_visibility=round(visibility, 3),
        components={k: round(100 * v, 1) for k, v in parts.items()},
    )  # fmt: skip
