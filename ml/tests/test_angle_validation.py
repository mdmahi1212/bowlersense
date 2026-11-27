"""Angle maths edge cases (upgrade brief section 6.3): internal elbow angle convention
(180 = straight), mirrored views, degenerate vectors, huge coordinates, determinism, and the
foreshortening guard used by legality."""

from __future__ import annotations

import numpy as np

from bowlsense.analysis.legality import elbow_extension, foreshortened
from bowlsense.geometry.angles import joint_angle
from bowlsense.schemas import FramePose, Keypoint, PoseSequence


def test_internal_angle_convention() -> None:
    s, e = np.array([0.0, 0.0]), np.array([0.0, 100.0])
    assert joint_angle(s, e, np.array([0.0, 200.0])) == 180.0  # straight
    assert abs(float(joint_angle(s, e, np.array([100.0, 100.0]))) - 90.0) < 1e-9  # right angle
    assert abs(float(joint_angle(s, e, np.array([0.0, 0.0])))) < 1e-9  # folded


def test_mirrored_view_gives_the_same_angle() -> None:
    rng = np.random.default_rng(1)
    for _ in range(50):
        a, b, c = rng.uniform(0, 1000, (3, 2))
        mirror = np.array([-1.0, 1.0])
        assert np.isclose(joint_angle(a, b, c), joint_angle(a * mirror, b * mirror, c * mirror))


def test_zero_length_vectors_are_nan_not_a_number() -> None:
    p = np.array([5.0, 5.0])
    assert np.isnan(joint_angle(p, p, np.array([9.0, 9.0])))  # shoulder on top of the elbow
    assert np.isnan(joint_angle(np.array([0.0, 0.0]), p, p))  # wrist on top of the elbow


def test_huge_coordinates_stay_in_range() -> None:
    a, b, c = np.array([1e9, 0.0]), np.array([0.0, 0.0]), np.array([-1e9, 1e-3])
    ang = float(joint_angle(a, b, c))
    assert 0.0 <= ang <= 180.0 and np.isfinite(ang)


def test_same_input_same_result() -> None:
    a, b, c = np.array([1.5, 2.5]), np.array([3.0, 7.0]), np.array([9.0, 1.0])
    assert {float(joint_angle(a, b, c)) for _ in range(20)} == {float(joint_angle(a, b, c))}


def test_extension_is_change_not_static_angle() -> None:
    # straight all the way (178 deg): zero extension, never "over the limit"
    assert elbow_extension(np.full(10, 178.0), 0, 9) == 0.0
    # bent 150 then straight 172: 22 deg of extension
    angles = np.array([160, 155, 150, 158, 165, 172], dtype=float)
    assert elbow_extension(angles, 0, 5) == 22.0


def _arm(upper: list[float]) -> PoseSequence:
    frames = []
    for i, u in enumerate(upper):
        kp = {
            "r_shoulder": Keypoint(x=0.0, y=0.0, z=None, conf=0.9),
            "r_elbow": Keypoint(x=0.0, y=u, z=None, conf=0.9),
            "r_wrist": Keypoint(x=0.0, y=u + 100.0, z=None, conf=0.9),
        }
        frames.append(FramePose(frame_idx=i, t=i / 100, keypoints=kp))
    return PoseSequence(fps=100, width=400, height=400, view="side", bowling_arm="right",
                        frames=frames)  # fmt: skip


def test_foreshortened_frames_are_flagged() -> None:
    seq = _arm([100.0, 100.0, 50.0, 100.0, 98.0])  # frame 2: upper arm at half length
    assert foreshortened(seq, 0.75).tolist() == [False, False, True, False, False]
