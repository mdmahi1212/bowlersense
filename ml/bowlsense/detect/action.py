"""Bowling-action evidence for tracked people: whose wrist goes well above their shoulders.

The track scorer picks the bowler from how tracks move, which breaks when the camera pans with
the bowler (broadcast slow motion, aerial shots): the bowler then barely moves on screen while
fielders walk across it. Every delivery, though, puts the bowling wrist far above the
shoulders, which a walking or standing fielder, umpire or batter almost never does. The
pipeline checks the chosen track for that and, when it is missing, tests the other people.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from bowlsense.detect.person import PersonTrack
from bowlsense.io.video import iter_frames
from bowlsense.pose.base import KeypointMap, PoseBackend

log = logging.getLogger(__name__)


def arm_raise(keypoints: KeypointMap, box_height: float, min_conf: float) -> float | None:
    """How far the higher wrist is above the higher shoulder, as a fraction of the person's
    box height (positive = above); ``None`` when a wrist or the shoulders aren't seen."""
    shoulders = [k for n in ("l_shoulder", "r_shoulder") if (k := keypoints.get(n)) is not None]
    wrists = [k for n in ("l_wrist", "r_wrist") if (k := keypoints.get(n)) is not None]
    shoulders = [k for k in shoulders if k.conf >= min_conf]
    wrists = [k for k in wrists if k.conf >= min_conf]
    if not shoulders or not wrists or box_height <= 0:
        return None
    return (min(k.y for k in shoulders) - min(k.y for k in wrists)) / box_height


def action_evidence(raises: Sequence[float | None], rank: int = 3) -> float:
    """The ``rank``-th highest arm raise (a single mis-detected frame can't fake an action);
    ``-1`` when fewer frames were measured."""
    values = sorted((r for r in raises if r is not None), reverse=True)
    return values[rank - 1] if len(values) >= rank else -1.0


def box_height(track: PersonTrack, frame: int) -> float:
    """Height of the track's box in ``frame`` (0 if not seen)."""
    b = track.box_at(frame)
    return 0.0 if b is None else float(b[3] - b[1])


def evidence_for_tracks(
    video: Path,
    tracks: Sequence[PersonTrack],
    pose: PoseBackend,
    step: int,
    min_conf: float,
) -> dict[int, float]:
    """``action_evidence`` per track id, running the pose model on every ``step``-th frame
    each track was seen in (one pass over the video)."""
    if not tracks:
        return {}
    boxes = {t.track_id: dict(zip(t.frames, t.boxes, strict=True)) for t in tracks}
    first = min(t.frames[0] for t in tracks)
    last = max(t.frames[-1] for t in tracks)
    raises: dict[int, list[float | None]] = {t.track_id: [] for t in tracks}
    for idx, frame in iter_frames(video, first, last + 1):
        if (idx - first) % step:
            continue
        for tid, by_frame in boxes.items():
            box = by_frame.get(idx)
            if box is not None:
                kps = pose.estimate(frame, box)
                raises[tid].append(arm_raise(kps, float(box[3] - box[1]), min_conf))
    return {tid: action_evidence(r) for tid, r in raises.items()}


def better_bowler(
    chosen: PersonTrack,
    chosen_evidence: float,
    candidates: Sequence[PersonTrack],
    video: Path,
    pose: PoseBackend,
    step: int,
    min_conf: float,
    min_raise: float,
    margin: float,
) -> PersonTrack | None:
    """Another candidate whose arm action is clearly stronger than the chosen track's, when
    the chosen track shows none (``chosen_evidence`` below ``min_raise``); else ``None``."""
    if chosen_evidence >= min_raise:
        return None
    others = [t for t in candidates if t.track_id != chosen.track_id]
    scores = evidence_for_tracks(video, others, pose, step, min_conf)
    if not scores:
        return None
    best_id = max(scores, key=scores.__getitem__)
    best = scores[best_id]
    log.info(
        "bowler check: track %d arm raise %.2f; best other track %d %.2f",
        chosen.track_id,
        chosen_evidence,
        best_id,
        best,
    )
    if best >= min_raise and best >= chosen_evidence + margin:
        return next(t for t in others if t.track_id == best_id)
    return None


def candidate_tracks(
    tracks: Sequence[PersonTrack], min_frames: int, min_size_frac: float, limit: int
) -> list[PersonTrack]:
    """The longest usable tracks (not tiny next to the biggest person), at most ``limit``."""
    usable = [t for t in tracks if len(t.frames) >= min_frames]
    if not usable:
        return []
    sizes = [float(np.median([b[3] - b[1] for b in t.boxes])) for t in usable]
    big = max(sizes)
    kept = [t for t, h in zip(usable, sizes, strict=True) if h >= min_size_frac * big]
    return sorted(kept, key=lambda t: len(t.frames), reverse=True)[:limit]
