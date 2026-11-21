"""Release refined by the ball leaving the hand.

The release is the last frame the ball is still in the bowling hand. Around the predicted
release, the ball is detected in a window around the bowling wrist on every frame; while it
is in the hand it stays within a hand's reach of the wrist, and after release its distance
from the wrist grows frame after frame. The release is the last "in hand" frame before the
ball is seen moving away. When the ball isn't seen clearly enough (tiny ball, motion blur,
low frame rate) the prediction is kept.
"""

from __future__ import annotations

import logging
from itertools import pairwise
from pathlib import Path

import numpy as np

from bowlsense.config import PhaseSettings
from bowlsense.detect.ball import Detector
from bowlsense.geometry.body import joint
from bowlsense.io.video import iter_frames
from bowlsense.schemas import PoseSequence

log = logging.getLogger(__name__)


def ball_wrist_distances(
    video: Path,
    seq: PoseSequence,
    centre: int,
    half: int,
    detector: Detector,
) -> dict[int, float]:
    """Video frame -> distance (pixels) from the bowling wrist to the nearest ball candidate,
    for the frames in ``[centre - half, centre + half]`` where both are seen. ``seq`` uses
    video frame numbers (``frame_idx``)."""
    name = joint(seq.bowling_arm, "bowling", "wrist")
    wrist = {f.frame_idx: f.keypoints.get(name) for f in seq.frames}
    out: dict[int, float] = {}
    lo, hi = max(0, centre - half), centre + half + 1
    for idx, frame in iter_frames(video, lo, hi):
        w = wrist.get(idx)
        if w is None:
            continue
        cands = detector(frame, (w.x, w.y))
        if cands:
            out[idx] = min(float(np.hypot(x - w.x, y - w.y)) for x, y, _ in cands)
    return out


def release_from_distances(
    dist: dict[int, float], height_px: float, settings: PhaseSettings
) -> int | None:
    """The last frame the ball is in the hand (within ``ball_hand_radius_h`` body heights
    of the wrist) that is followed by at least ``ball_leave_frames`` detections moving away
    (distance beyond the radius and growing). None when that pattern isn't seen."""
    if height_px <= 0:
        return None
    radius = settings.ball_hand_radius_h * height_px
    frames = sorted(dist)
    for i in range(len(frames) - 1, -1, -1):
        f = frames[i]
        if dist[f] > radius:
            continue
        after = [dist[g] for g in frames[i + 1 :] if g - f <= settings.ball_leave_window]
        if len(after) < settings.ball_leave_frames:
            continue
        away = after[: settings.ball_leave_frames]
        if all(d > radius for d in away) and all(b > a for a, b in pairwise(away)):
            return f
    return None


def refine_release_with_ball(
    video: Path,
    seq: PoseSequence,
    release: int,
    height_px: float,
    detector: Detector,
    settings: PhaseSettings,
) -> int | None:
    """``release`` (a video frame) moved to where the ball leaves the hand, if that is seen
    within ``ball_refine_window_s`` of it; otherwise None."""
    half = max(2, round(settings.ball_refine_window_s * seq.fps))
    dist = ball_wrist_distances(video, seq, release, half, detector)
    found = release_from_distances(dist, height_px, settings)
    if found is not None and found != release:
        log.info("release refined by the ball leaving the hand: frame %d -> %d", release, found)
    return found
