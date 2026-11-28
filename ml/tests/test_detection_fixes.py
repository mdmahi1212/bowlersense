"""Detection fixes found on real uploads: release model on high-fps clips, side view from the
head in profile, and the bowler arm-action check."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bowlsense.config import Settings
from bowlsense.detect.action import (
    action_evidence,
    arm_raise,
    better_bowler,
    candidate_tracks,
)
from bowlsense.detect.person import PersonTrack
from bowlsense.io.quality import estimate_view, head_profile
from bowlsense.phases.features import resample_for_model
from bowlsense.phases.heuristic import refine_release
from bowlsense.schemas import FramePose, Keypoint, PoseSequence


def kp(x: float, y: float, conf: float = 0.9) -> Keypoint:
    return Keypoint(x=x, y=y, z=None, conf=conf)


KpMap = dict[str, Keypoint | None]


def seq_of(points: list[KpMap], fps: float) -> PoseSequence:
    frames = [FramePose(frame_idx=i, t=i / fps, keypoints=dict(p)) for i, p in enumerate(points)]
    return PoseSequence(
        fps=fps, width=1920, height=1080, view="unknown", bowling_arm="right", frames=frames
    )


# --- release model on high-fps clips ------------------------------------------------------


def test_resample_keeps_low_fps_clips_whole() -> None:
    seq = seq_of([{} for _ in range(40)], fps=30.0)
    sub, idx = resample_for_model(seq, 30.0)
    assert sub is seq and list(idx) == list(range(40))


def test_resample_brings_slow_motion_to_training_rate() -> None:
    seq = seq_of([{} for _ in range(240)], fps=240.0)
    sub, idx = resample_for_model(seq, 30.0)
    assert sub.fps == pytest.approx(30.0)
    assert len(sub.frames) == 30
    assert list(idx[:3]) == [0, 8, 16]
    assert sub.frames[2] is seq.frames[16]


def test_refine_release_finds_the_exact_frame_near_a_coarse_guess() -> None:
    n = 200
    wrist = np.zeros((n, 2))
    shoulder = np.zeros((n, 2))
    t = np.arange(n)
    wrist[:, 0] = 500 + 300 * np.sin((t - 120) / 12)  # fastest at frame 120
    wrist[:, 1] = 300 + 0.05 * (t - 120) ** 2  # highest (smallest y) at frame 120
    shoulder[:, 1] = 400
    assert refine_release(wrist, shoulder, 240.0, centre=116, radius=8, refine_frames=3) == 120


# --- camera view from the head -------------------------------------------------------------


def head(nose_dx: float, ear_w: float) -> KpMap:
    """A standing person (torso 200 px) whose nose is ``nose_dx`` from the ear midpoint."""
    return {
        "nose": kp(500 + nose_dx, 100),
        "l_ear": kp(500 - ear_w / 2, 105),
        "r_ear": kp(500 + ear_w / 2, 105),
        "l_shoulder": kp(470, 150),
        "r_shoulder": kp(530, 150),
        "l_hip": kp(480, 350),
        "r_hip": kp(520, 350),
    }


def test_head_in_profile_is_measured() -> None:
    seq = seq_of([head(40, 10)] * 30, fps=60.0)
    width, offset = head_profile(seq, 15, 0.2, 0.3) or (0.0, 0.0)
    assert width == pytest.approx(10 / 200)
    assert offset == pytest.approx(40 / 200)


def test_no_runup_side_clip_is_side_from_the_head(settings: Settings) -> None:
    seq = seq_of([head(45, 10)] * 60, fps=60.0)
    assert estimate_view(seq, (0, 0), settings.video, release=30) == "side"


def test_no_runup_face_on_clip_is_not_called_side(settings: Settings) -> None:
    seq = seq_of([head(2, 50)] * 60, fps=60.0)
    assert estimate_view(seq, (0, 0), settings.video, release=30) == "unknown"


# --- bowler arm-action check ---------------------------------------------------------------


def person(wrist_y: float) -> KpMap:
    return {"r_shoulder": kp(0, 200), "l_shoulder": kp(10, 200), "r_wrist": kp(0, wrist_y)}


def test_arm_raise_is_relative_to_body_height() -> None:
    assert arm_raise(person(100), 400.0, 0.3) == pytest.approx(0.25)
    assert arm_raise({"r_shoulder": kp(0, 200)}, 400.0, 0.3) is None


def test_action_evidence_ignores_a_single_glitch() -> None:
    assert action_evidence([0.9, 0.0, 0.01, None, 0.02]) == pytest.approx(0.01)
    assert action_evidence([0.3]) == -1.0


class FakePose:
    """Pose backend that puts the wrist high only for one track's box."""

    name = "fake"

    def __init__(self, bowler_box_x: float) -> None:
        self.x = bowler_box_x

    def estimate(self, frame: object, bbox: tuple[float, float, float, float]) -> KpMap:
        return person(50.0 if bbox[0] == self.x else 250.0)


def track(tid: int, x: float, n: int = 40) -> PersonTrack:
    return PersonTrack(
        track_id=tid, frames=list(range(n)), boxes=[(x, 0.0, x + 100, 400.0)] * n, confs=[0.9] * n
    )


def test_better_bowler_switches_to_the_person_who_bowls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import bowlsense.detect.action as action

    monkeypatch.setattr(action, "iter_frames", lambda video, a, b: ((i, None) for i in range(a, b)))
    fielder, bowler = track(1, 0.0), track(2, 500.0)
    found = better_bowler(
        fielder, -0.1, [fielder, bowler], tmp_path / "v.mp4", FakePose(500.0), 1, 0.3, 0.15, 0.08
    )
    assert found is not None and found.track_id == 2


def test_better_bowler_keeps_a_pick_that_bowls(tmp_path: Path) -> None:
    pick = track(2, 500.0)
    assert (
        better_bowler(
            pick,
            0.4,
            [pick, track(1, 0.0)],
            tmp_path / "v.mp4",
            FakePose(500.0),
            1,
            0.3,
            0.15,
            0.08,
        )
        is None
    )


def test_candidate_tracks_prefers_long_tracks_and_drops_tiny_people() -> None:
    tiny = PersonTrack(track_id=9, frames=list(range(100)), boxes=[(0, 0, 5, 20)] * 100,
                       confs=[0.9] * 100)  # fmt: skip
    got = candidate_tracks([track(1, 0.0, 20), track(2, 0.0, 60), tiny], 10, 0.4, 5)
    assert [t.track_id for t in got] == [2, 1]


# --- slow motion from the phone's metadata -------------------------------------------------


def test_capture_fps_is_read_from_phone_metadata(tmp_path: Path) -> None:
    import subprocess

    from bowlsense.io.slowmo import capture_fps_from_metadata
    from bowlsense.render.ffmpeg import ffmpeg_exe

    def clip(name: str, extra: list[str]) -> Path:
        out = tmp_path / name
        subprocess.run(
            [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi",
             "-i", "testsrc=size=64x48:rate=30", "-t", "0.2", *extra, str(out)],
            check=True,
        )  # fmt: skip
        return out

    tagged = clip("slowmo.mp4", ["-metadata", "com.android.capture.fps=240.000000",
                                 "-movflags", "use_metadata_tags"])  # fmt: skip
    assert capture_fps_from_metadata(tagged) == pytest.approx(240.0)
    assert capture_fps_from_metadata(clip("plain.mp4", [])) is None
