"""Net elbow extension, the legality procedure ported from bowlsense-main.

ICC regulation: how far the elbow straightens between the upper arm reaching horizontal on
the delivery upswing and ball release. Measured here as

    net extension = elbow angle at release - most-bent elbow angle in [arm-horizontal, release]

with 2D joint angles (180 = straight), counting straightening only. Over the limit (15 deg) is
illegal. Two things make it work on ordinary phone footage (30 fps, front or behind views):

* Arm-horizontal is the **last** upward crossing of horizontal before release, searched over a
  fixed lookback, so the gather swing (a bent elbow there is normal) never counts.
* Frames are filtered by trust tiers (arm segment length against the body's proportions,
  keypoint confidence) that **relax step by step** instead of refusing, so the frames that
  show the throw are kept.

On the 36 labelled clips of the Illegal Bowling Action dataset this procedure scored 33/36
(14/15 illegal caught, 2/21 legal flagged) in bowlsense-main.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from bowlsense.config import LegalitySettings
from bowlsense.geometry.angles import FloatArray, joint_angle, keypoint_array, keypoint_track
from bowlsense.geometry.body import joint
from bowlsense.pose.smoothing import savgol_window, smooth_runs
from bowlsense.schemas import KEYPOINT_NAMES, PoseSequence

UPPER_ARM_FRAC = 0.186  # upper arm / standing height (Drillis-Contini)
FOREARM_FRAC = 0.146  # forearm / standing height
LEG_TORSO_FRAC = 0.779  # thigh + shank + hip-to-shoulder / standing height
TIERS = ("high", "medium", "low")


@dataclass
class NetExtension:
    """One delivery's net elbow extension and how it was measured."""

    measured: bool
    horizontal_frame: int
    horizontal_found: bool
    release_frame: int
    tier: str | None = None
    net_extension_deg: float = 0.0
    min_angle_deg: float | None = None
    min_frame: int | None = None
    angle_at_release_deg: float | None = None
    error_margin_deg: float = 0.0
    frames_used: int = 0
    frames_excluded: int = 0
    notes: list[str] = field(default_factory=list)


def stature_px(seq: PoseSequence) -> float:
    """Standing height in pixels from thigh + shank + hip-to-shoulder (= 0.779 of height),
    taken at the 90th percentile over the clip (the least foreshortened frames). ``NaN`` when
    the legs and trunk are never visible."""
    sums = []
    for s in ("l", "r"):
        hip, knee, ankle, sh = (keypoint_track(seq, f"{s}_{p}") for p in
                                ("hip", "knee", "ankle", "shoulder"))  # fmt: skip
        sums.append(
            np.linalg.norm(hip - knee, axis=1)
            + np.linalg.norm(knee - ankle, axis=1)
            + np.linalg.norm(sh - hip, axis=1)
        )
    seg = np.vstack(sums)
    if not np.isfinite(seg).any():
        return float("nan")
    best = np.fmax(seg[0], seg[1])  # per frame, the longer side (NaN only if both hidden)
    return float(np.nanpercentile(best[np.isfinite(best)], 90) / LEG_TORSO_FRAC)


def smooth_arm_track(track: FloatArray, fps: float, settings: LegalitySettings) -> FloatArray:
    """Savitzky-Golay smoothing of one ``(frames, 2)`` keypoint track, per valid run, with a
    cubic polynomial over ``smooth_window_s`` (as bowlsense-main): it averages out jitter but,
    unlike a quadratic, keeps the elbow's straightening peak at release."""
    order = settings.smooth_polyorder
    window = savgol_window(fps, settings.smooth_window_s, order)
    valid = np.asarray(np.isfinite(track).all(axis=1), dtype=bool)
    out = track.copy()
    for d in range(track.shape[1]):
        out[:, d] = smooth_runs(track[:, d], valid, window, order)
    return out


def upper_arm_elevation(sh: FloatArray, el: FloatArray) -> FloatArray:
    """Upper-arm angle up from hanging straight down, in degrees (0 = hanging, 90 =
    horizontal, 180 = straight up), from image coordinates (y down)."""
    v = el - sh
    down = np.array([0.0, 1.0])  # image y points down
    norm = np.linalg.norm(v, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (v @ down) / norm
    return np.asarray(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))), dtype=np.float64)


def find_arm_horizontal(
    elev: FloatArray, release: int, fps: float, settings: LegalitySettings
) -> tuple[int, bool]:
    """The ICC start frame: the last upward crossing of ``upper_arm_horizontal_deg`` before
    release within ``horizontal_lookback_s``; else the first frame above it in that window;
    else ``fallback_window_s`` before release (``found`` False)."""
    hz = settings.upper_arm_horizontal_deg
    lo = max(0, release - round(settings.horizontal_lookback_s * fps))
    for i in range(release, lo, -1):
        if np.isfinite(elev[i]) and np.isfinite(elev[i - 1]) and elev[i] >= hz > elev[i - 1]:
            return i, True
    for i in range(lo, release + 1):
        if np.isfinite(elev[i]) and elev[i] >= hz:
            return i, True
    return max(0, release - round(settings.fallback_window_s * fps)), False


def measure_net_extension(
    seq: PoseSequence, release: int, settings: LegalitySettings
) -> NetExtension:
    """Net elbow extension for the delivery released at ``release`` (see module docstring).

    ``measured`` is False only when no tier leaves at least two usable elbow frames in the
    window and a usable frame within 2 of release.

    Below ``late_release_below_fps`` the real release falls between two frames and the
    detected one is usually the earlier, which cuts off the last of the straightening; the
    release is then moved ``late_release_frames`` later (on the 36 labelled 30 fps clips this
    took illegal actions caught from 11/15 to 15/15, legal flagged 1/21 -> 2/21). At higher
    frame rates the straightest usable frame up to ``release_search_s`` after the detected
    release is read instead (an estimated release is good to about +-10 ms)."""
    n = len(seq.frames)
    if seq.fps < settings.late_release_below_fps:
        release += settings.late_release_frames
    release = int(min(max(release, 0), n - 1))
    arm = seq.bowling_arm
    names = [joint(arm, "bowling", p) for p in ("shoulder", "elbow", "wrist")]
    sh, el, wr = (smooth_arm_track(keypoint_track(seq, nm), seq.fps, settings) for nm in names)
    _, conf_all = keypoint_array(seq)
    conf = conf_all[:, [KEYPOINT_NAMES.index(nm) for nm in names]].min(axis=1)
    angles = joint_angle(sh, el, wr)

    height = stature_px(seq)
    up_len = np.linalg.norm(el - sh, axis=1)
    fo_len = np.linalg.norm(wr - el, axis=1)
    if np.isfinite(height) and height > 0:
        r_up, r_fo = up_len / (UPPER_ARM_FRAC * height), fo_len / (FOREARM_FRAC * height)
    else:
        r_up = r_fo = np.ones(n)
    side_on = seq.view in ("side", "unknown")

    def usable(tier: str) -> np.ndarray:
        if tier == "high":
            vis = settings.vis_threshold
            lo = settings.seg_min_frac if side_on else settings.seg_min_frac_front
            hi = settings.seg_max_frac
        elif tier == "medium":
            vis, lo, hi = settings.vis_threshold, settings.seg_min_frac, settings.seg_max_frac
        else:  # only gross landmark errors removed
            vis, lo, hi = settings.low_vis_threshold, settings.low_seg_min_frac, 2.0
        with np.errstate(invalid="ignore"):
            return np.asarray(
                np.isfinite(angles) & (conf >= vis) & (r_up >= lo) & (r_fo >= lo)
                & (r_up <= hi) & (r_fo <= hi)
            )  # fmt: skip

    th, found = find_arm_horizontal(upper_arm_elevation(sh, el), release, seq.fps, settings)
    res = NetExtension(measured=False, horizontal_frame=th, horizontal_found=found,
                       release_frame=release)  # fmt: skip
    if not found:
        res.notes.append(
            f"Arm-horizontal not detected; the window starts {settings.fallback_window_s:g} s "
            f"before release (frame {th})."
        )
    win = np.arange(th, release + 1)
    for tier in TIERS:
        ok = usable(tier)
        valid = win[ok[win]]
        br = next((f for f in (release, release - 1, release + 1, release - 2, release + 2)
                   if 0 <= f < n and ok[f]), None)  # fmt: skip
        need = settings.min_elbow_frames if tier != "low" else 2
        if br is not None and len(valid) >= need:
            break
    else:
        res.notes.append(
            f"No measurable elbow angle between frame {th} and release (frame {release}): the "
            "arm isn't visible. Mark the elbow by hand to verify."
        )
        return res
    elbow = np.where(ok, angles, np.nan)
    if seq.fps >= settings.late_release_below_fps:
        # an estimated release is good to about +-release_search_s: read the straightest
        # usable frame up to that much after it, so an early estimate doesn't cut the peak
        later = range(br, min(n, br + round(settings.release_search_s * seq.fps) + 1))
        br = max((f for f in later if ok[f]), key=lambda f: float(elbow[f]), default=br)
        valid = np.arange(th, br + 1)[ok[th : br + 1]]
    k = int(np.argmin(elbow[valid]))
    res.measured, res.tier = True, tier
    res.min_angle_deg = float(elbow[valid][k])
    res.min_frame = int(valid[k])
    res.angle_at_release_deg = float(elbow[br])
    res.release_frame = int(br)
    res.net_extension_deg = max(0.0, res.angle_at_release_deg - res.min_angle_deg)
    res.frames_used = len(valid)
    res.frames_excluded = int((np.isfinite(angles[win]) & ~ok[win]).sum())
    margin = settings.margin_side_deg if side_on else settings.margin_other_deg
    if float(np.mean(conf[valid])) < settings.margin_low_vis_conf:
        margin += settings.margin_low_vis_deg
    if seq.fps < settings.margin_low_fps:
        margin += settings.margin_low_fps_deg
    res.error_margin_deg = margin
    if res.frames_excluded:
        res.notes.append(
            f"{res.frames_excluded} frame(s) in the window excluded (foreshortened arm or "
            "landmark error)."
        )
    if tier != "high":
        res.notes.append(
            f"{tier.capitalize()}-confidence estimate: too few clean elbow frames "
            f"({res.frames_used} used)."
        )
    if br != release:
        res.notes.append(f"Release frame {release} not clearly visible; used frame {br}.")
    if not side_on:
        res.notes.append(
            "Front/behind view: part of an elbow bend can be hidden, so results lean towards "
            "legal. Side-on video is most accurate."
        )
    return res
