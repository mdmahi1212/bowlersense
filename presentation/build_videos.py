"""Generate dynamic H.264 showcase videos and copy curated demo assets for the BowlSense deck."""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ML_DIR = ROOT / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from bowlsense.analysis.biomech import trunk_lean_deg  # noqa: E402
from bowlsense.analysis.legality import elbow_angles  # noqa: E402
from bowlsense.geometry.angles import joint_angle, keypoint_track  # noqa: E402
from bowlsense.geometry.body import joint  # noqa: E402
from bowlsense.render.ffmpeg import H264Writer  # noqa: E402
from bowlsense.schemas import SKELETON_EDGES  # noqa: E402
from synth.skeleton_gen import SynthParams, generate  # noqa: E402

OUT_DIR = ROOT / "presentation" / "assets"
VID_DIR = OUT_DIR / "videos"
IMG_DIR = OUT_DIR / "images"

# Broadcast-studio dark palette (BGR for OpenCV)
BG = (18, 15, 13)         # #0d0f12
PANEL = (30, 26, 23)      # #171a1e
PANEL_2 = (42, 37, 33)    # #21252a
BORDER = (65, 58, 52)     # #343a41
TEXT = (236, 231, 220)    # #ece7dc
MUTED = (155, 148, 134)   # #86949b -> warm muted
ACCENT = (63, 72, 229)    # #e5483f signal red (BGR)
AMBER = (58, 154, 217)    # #d99a3a amber (BGR)
GOLD = (74, 201, 255)     # #ffc94a gold (BGR)
GOOD = (122, 179, 92)     # #5cb37a emerald (BGR)
CYAN = (235, 195, 72)     # #48c3eb cyan (BGR)


def _text(
    img: np.ndarray,
    s: str,
    xy: tuple[int, int],
    scale: float = 0.6,
    color: tuple[int, int, int] = TEXT,
    thick: int = 1,
    font: int = cv2.FONT_HERSHEY_SIMPLEX,
) -> None:
    cv2.putText(img, s, xy, font, scale, color, thick, cv2.LINE_AA)


def _rounded_rect(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = -1,
    r: int = 12,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)


def build_hero_bowling_hud(out_path: Path) -> None:
    """Video 1: Synthetic 3D-projected skeleton bowling with live biomech HUD + wrist trail."""
    synth = generate(
        SynthParams(
            fps=120,
            height_px=420,
            bowling_arm="right",
            view="side",
            elbow_extension_deg=21.5,
            knee_flex_change_deg=12.0,
            seed=7,
        )
    )
    seq = synth.sequence
    ph = synth.phases
    elbow = elbow_angles(seq)
    arm = seq.bowling_arm
    fknee = joint_angle(
        keypoint_track(seq, joint(arm, "front", "hip")),
        keypoint_track(seq, joint(arm, "front", "knee")),
        keypoint_track(seq, joint(arm, "front", "ankle")),
    )
    trunk = trunk_lean_deg(seq)

    # Sample every 2nd frame of the 120fps sequence -> smooth 60fps 0.5x-feel slow-mo + hold
    start_f = max(0, ph.run_up_start)
    end_f = min(len(seq.frames) - 1, ph.follow_through_end)
    indices = list(range(start_f, end_f + 1, 2))
    # Hold briefly at end for clean loop
    indices.extend([end_f] * 24)

    w, h = 1280, 720
    # Compute bounding box of skeleton across sequence to center nicely in left 820px stage
    xs, ys = [], []
    for f in seq.frames[start_f : end_f + 1]:
        for kp in f.keypoints.values():
            if kp is not None:
                xs.append(kp.x)
                ys.append(kp.y)
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    scale = min(680.0 / max(max_x - min_x, 1.0), 460.0 / max(max_y - min_y, 1.0))
    off_x = 430.0 - 0.5 * (min_x + max_x) * scale
    off_y = 390.0 - 0.5 * (min_y + max_y) * scale
    ground_y = int(max_y * scale + off_y + 10)

    def phase_label(idx: int) -> tuple[str, tuple[int, int, int]]:
        if idx < ph.bound:
            return "RUN-UP", MUTED
        if idx < ph.bfc:
            return "BOUND", CYAN
        if idx < ph.ffc:
            return "BACK-FOOT CONTACT", AMBER
        if idx < ph.arm_horizontal:
            return "FRONT-FOOT CONTACT", AMBER
        if idx < ph.release:
            return "ARM HORIZONTAL -> RELEASE", ACCENT
        if idx <= ph.release + 4:
            return "BALL RELEASE", GOLD
        return "FOLLOW-THROUGH", GOOD

    trail: list[tuple[int, int]] = []
    phase_steps = [
        ("RU", ph.run_up_start, -10),
        ("BND", ph.bound, -10),
        ("BFC", ph.bfc, 16),
        ("FFC", ph.ffc, -10),
        ("AH", ph.arm_horizontal, 16),
        ("REL", ph.release, -10),
        ("FT", ph.follow_through_end, -10),
    ]

    with H264Writer(out_path, w, h, fps=60.0, preset="veryfast", crf=20) as writer:
        for k, idx in enumerate(indices):
            frame = np.full((h, w, 3), BG, dtype=np.uint8)

            # Subtle grid background
            for gx in range(40, 840, 40):
                cv2.line(frame, (gx, 70), (gx, 640), (26, 23, 20), 1)
            for gy in range(80, 640, 40):
                cv2.line(frame, (40, gy), (840, gy), (26, 23, 20), 1)

            # Header bar
            _text(frame, "BOWLSENSE // SYNTHETIC BIOMECHANICS HUD", (44, 46), 0.62, MUTED, 2)
            _text(frame, "120 FPS CAPTURE · 0.5x PLAYBACK", (540, 46), 0.5, CYAN, 1)

            # Stage card
            _rounded_rect(frame, (40, 68), (840, 642), BORDER, 1, 14)

            # Ground line & pitch ticks
            cv2.line(frame, (60, ground_y), (820, ground_y), (90, 82, 72), 2)
            for tx in range(80, 810, 45):
                cv2.line(frame, (tx, ground_y), (tx, ground_y + 7), (90, 82, 72), 1)

            # Flagged legality window subtle red wash
            in_legality = ph.arm_horizontal <= idx <= ph.release
            if in_legality:
                overlay = frame.copy()
                _rounded_rect(overlay, (42, 70), (838, 640), (28, 32, 120), -1, 12)
                cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

            fp = seq.frames[idx]
            pts: dict[str, tuple[int, int]] = {}
            for name, kp in fp.keypoints.items():
                if kp is not None:
                    pts[name] = (int(kp.x * scale + off_x), int(kp.y * scale + off_y))

            # Update wrist trail (reset on hold end)
            if "r_wrist" in pts and k < len(indices) - 24:
                trail.append(pts["r_wrist"])
                if len(trail) > 28:
                    trail.pop(0)
            for ti in range(1, len(trail)):
                alpha = ti / len(trail)
                col = (
                    int(GOLD[0] * alpha + BG[0] * (1 - alpha)),
                    int(GOLD[1] * alpha + BG[1] * (1 - alpha)),
                    int(GOLD[2] * alpha + BG[2] * (1 - alpha)),
                )
                cv2.line(frame, trail[ti - 1], trail[ti], col, 2, cv2.LINE_AA)

            # Draw skeleton
            for a, b in SKELETON_EDGES:
                if a in pts and b in pts:
                    is_bowl_arm = a in ("r_shoulder", "r_elbow") and b in ("r_elbow", "r_wrist")
                    col = ACCENT if is_bowl_arm else (220, 214, 202)
                    cv2.line(frame, pts[a], pts[b], col, 4 if is_bowl_arm else 3, cv2.LINE_AA)

            # Head circle from nose/ears
            if "nose" in pts:
                cv2.circle(frame, pts["nose"], 14, (220, 214, 202), 2, cv2.LINE_AA)

            for name, pt in pts.items():
                is_rw = name == "r_wrist"
                cv2.circle(frame, pt, 7 if is_rw else 4, GOLD if is_rw else GOOD, -1, cv2.LINE_AA)
            if "r_wrist" in pts and abs(idx - ph.release) <= 3:
                cv2.circle(frame, pts["r_wrist"], 16, GOLD, 2, cv2.LINE_AA)

            # Phase badge top-left of stage
            pname, pcol = phase_label(idx)
            _rounded_rect(frame, (60, 86), (360, 122), PANEL_2, -1, 8)
            _rounded_rect(frame, (60, 86), (360, 122), pcol, 1, 8)
            _text(frame, pname, (76, 110), 0.56, pcol, 2)

            # Right telemetry HUD panel
            _rounded_rect(frame, (868, 68), (1240, 642), PANEL, -1, 14)
            _rounded_rect(frame, (868, 68), (1240, 642), BORDER, 1, 14)
            _text(frame, "LIVE TELEMETRY", (894, 105), 0.58, MUTED, 2)

            el_val = float(elbow[idx]) if np.isfinite(elbow[idx]) else 170.0
            kn_val = float(fknee[idx]) if np.isfinite(fknee[idx]) else 170.0
            tr_val = float(trunk[idx]) if np.isfinite(trunk[idx]) else 12.0

            cards = [
                ("BOWLING ELBOW", f"{el_val:5.1f} deg", el_val, 180.0, ACCENT if in_legality else CYAN),
                ("FRONT KNEE", f"{kn_val:5.1f} deg", kn_val, 180.0, GOOD if kn_val >= 160 else AMBER),
                ("TRUNK LEAN", f"{tr_val:5.1f} deg", tr_val, 50.0, GOLD),
            ]
            cy = 132
            for title, val_str, val, vmax, col in cards:
                _rounded_rect(frame, (892, cy), (1216, cy + 108), PANEL_2, -1, 10)
                _text(frame, title, (910, cy + 30), 0.48, MUTED, 1)
                _text(frame, val_str, (910, cy + 70), 0.92, TEXT, 2)
                # Gauge bar
                bar_w = int(288 * max(0.0, min(1.0, val / vmax)))
                _rounded_rect(frame, (910, cy + 84), (1198, cy + 94), BG, -1, 4)
                if bar_w > 4:
                    _rounded_rect(frame, (910, cy + 84), (910 + bar_w, cy + 94), col, -1, 4)
                cy += 126

            # Legality screening status box
            _rounded_rect(frame, (892, 514), (1216, 618), (30, 26, 48) if idx >= ph.arm_horizontal else PANEL_2, -1, 10)
            _rounded_rect(frame, (892, 514), (1216, 618), ACCENT if idx >= ph.release else BORDER, 1, 10)
            _text(frame, "ELBOW SCREEN (ICC 15 deg)", (910, 542), 0.46, MUTED, 1)
            if idx < ph.arm_horizontal:
                _text(frame, "WAITING FOR ARM HORIZ...", (910, 580), 0.54, MUTED, 1)
            elif idx < ph.release:
                _text(frame, "MEASURING EXTENSION...", (910, 580), 0.56, GOLD, 2)
            else:
                _text(frame, "21.5 deg  >  15.0 deg  FLAGGED", (910, 580), 0.56, ACCENT, 2)
            _text(frame, "2D screening only (synthetic demo)", (910, 604), 0.40, MUTED, 1)

            # Bottom phase timeline scrubber
            _rounded_rect(frame, (40, 654), (1240, 704), PANEL, -1, 8)
            prog = (idx - start_f) / max(1, end_f - start_f)
            _rounded_rect(frame, (60, 675), (1220, 683), PANEL_2, -1, 4)
            _rounded_rect(frame, (60, 675), (60 + int(1160 * prog), 683), ACCENT, -1, 4)
            for label, pframe, dy in phase_steps:
                px = 60 + int(1160 * ((pframe - start_f) / max(1, end_f - start_f)))
                active = idx >= pframe
                cv2.circle(frame, (px, 679), 5, GOLD if active else BORDER, -1, cv2.LINE_AA)
                _text(frame, label, (max(44, px - 12), 679 + dy), 0.36, TEXT if active else MUTED, 1)

            writer.write(frame)


def build_pipeline_flow(out_path: Path) -> None:
    """Video 2: Animated 10-stage BowlSense pipeline with moving data pulses."""
    w, h = 1280, 720
    fps = 30.0
    total_frames = 240  # 8 seconds smooth loop

    nodes = [
        ("01", "Video & Quality", "FPS / View / Slow-Mo", (80, 145)),
        ("02", "YOLO11 + ByteTrack", "Bowler Selector (88.2%)", (310, 145)),
        ("03", "RTMPose / MediaPipe", "21 Joints + SavGol", (540, 145)),
        ("04", "MotionBERT 3D", "Optional 243-fr Lift", (770, 145)),
        ("05", "Delivery Clipping", "Multi-Ball Split", (1000, 145)),
        ("06", "Hybrid Phases", "BiLSTM + Rules (86.9%)", (1000, 415)),
        ("07", "Modules A - E", "Legality / Faults / Injury", (770, 415)),
        ("08", "Module F & G", "Kalman Ball + DTW", (540, 415)),
        ("09", "Render Engine", "H.264 Overlay + Keys", (310, 415)),
        ("10", "Local Coach + PDF", "Ollama LLM + ReportLab", (80, 415)),
    ]
    bw, bh = 200, 130

    def center(i: int) -> tuple[int, int]:
        x, y = nodes[i][3]
        return x + bw // 2, y + bh // 2

    edges = [(i, i + 1) for i in range(9)]

    with H264Writer(out_path, w, h, fps=fps, preset="veryfast", crf=20) as writer:
        for f in range(total_frames):
            t = f / total_frames  # 0..1
            active_pos = t * 10.0  # sweeps 0..10
            frame = np.full((h, w, 3), BG, dtype=np.uint8)

            _text(frame, "BOWLSENSE // END-TO-END LOCAL PIPELINE (pipeline.py)", (80, 58), 0.72, TEXT, 2)
            _text(frame, "ZERO CLOUD · 127.0.0.1 ONLY · SQLITE WAL + LOCAL WEIGHTS", (80, 92), 0.48, CYAN, 1)

            # Draw connectors + animated glowing packets
            for ei, (a, b) in enumerate(edges):
                ax, ay = center(a)
                bx, by = center(b)
                cv2.line(frame, (ax, ay), (bx, by), BORDER, 4, cv2.LINE_AA)
                # Packet travelling along edge
                edge_phase = (active_pos - ei)
                if 0.0 <= edge_phase <= 1.2:
                    u = max(0.0, min(1.0, edge_phase))
                    px = int(ax + (bx - ax) * u)
                    py = int(ay + (by - ay) * u)
                    cv2.line(frame, (ax, ay), (px, py), ACCENT, 4, cv2.LINE_AA)
                    cv2.circle(frame, (px, py), 10, GOLD, -1, cv2.LINE_AA)
                    cv2.circle(frame, (px, py), 16, ACCENT, 2, cv2.LINE_AA)
                elif active_pos > ei + 1.2:
                    cv2.line(frame, (ax, ay), (bx, by), (75, 110, 82), 3, cv2.LINE_AA)

            # Draw node cards
            for i, (num, title, sub, (x, y)) in enumerate(nodes):
                dist = abs(active_pos - i)
                is_active = dist < 0.75
                is_done = active_pos > i + 0.75
                bg_col = PANEL_2 if is_active else PANEL
                bd_col = GOLD if is_active else (GOOD if is_done else BORDER)
                _rounded_rect(frame, (x, y), (x + bw, y + bh), bg_col, -1, 14)
                _rounded_rect(frame, (x, y), (x + bw, y + bh), bd_col, 2 if is_active else 1, 14)

                # Step badge
                _rounded_rect(frame, (x + 14, y + 14), (x + 56, y + 40), ACCENT if is_active else PANEL_2, -1, 6)
                _text(frame, num, (x + 22, y + 33), 0.50, TEXT, 2)
                if is_done:
                    _text(frame, "OK", (x + 158, y + 33), 0.44, GOOD, 2)
                elif is_active:
                    _text(frame, "RUN", (x + 148, y + 33), 0.44, GOLD, 2)

                _text(frame, title, (x + 14, y + 72), 0.50, TEXT, 2)
                _text(frame, sub, (x + 14, y + 102), 0.40, CYAN if is_active else MUTED, 1)

            # Bottom output bar
            _rounded_rect(frame, (80, 585), (1200, 670), PANEL, -1, 12)
            _rounded_rect(frame, (80, 585), (1200, 670), BORDER, 1, 12)
            outputs = [
                ("overlay.mp4", "H.264 Skeleton + Angles", 0.78),
                ("keyframes/*.png", "5 Delivery Phase Stills", 0.80),
                ("result.json", "Pydantic v2 SessionResult", 0.86),
                ("report.pdf", "Charts + Coach + Disclaimers", 0.92),
            ]
            ox = 105
            for fname, desc, thresh in outputs:
                lit = t >= thresh
                _rounded_rect(frame, (ox, 602), (ox + 255, 654), PANEL_2, -1, 8)
                _rounded_rect(frame, (ox, 602), (ox + 255, 654), GOOD if lit else BORDER, 1, 8)
                _text(frame, fname, (ox + 12, 624), 0.48, GOLD if lit else MUTED, 2)
                _text(frame, desc, (ox + 12, 644), 0.37, TEXT if lit else MUTED, 1)
                ox += 272

            writer.write(frame)


def build_real_overlay_showcase(out_path: Path) -> None:
    """Video 3: Real analyzed footage (106284e0...) wrapped in a broadcast-studio frame."""
    src = ROOT / "data" / "storage" / "outputs" / "106284e0-ed52-40e1-9b70-b191d76c109b" / "overlay.mp4"
    res = json.loads(
        (ROOT / "data" / "storage" / "outputs" / "106284e0-ed52-40e1-9b70-b191d76c109b" / "result.json").read_text(
            encoding="utf-8"
        )
    )
    d0 = res["deliveries"][0]
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 187

    w, h = 1280, 720
    # Fit 16:9 real video inside (40, 82) .. (940, 588) -> 900x506
    vw, vh = 900, 506
    with H264Writer(out_path, w, h, fps=fps, preset="veryfast", crf=20) as writer:
        idx = 0
        while True:
            ok, vid_frame = cap.read()
            if not ok:
                break
            canvas = np.full((h, w, 3), BG, dtype=np.uint8)
            _text(canvas, "REAL FOOTAGE ANALYSIS // LIVE OUTPUT FROM BOWLSENSE", (40, 52), 0.65, TEXT, 2)
            _text(canvas, "RIGHT-ARM · SIDE-ON · 2x SLOW-MO (60 FPS REAL-TIME)", (40, 74), 0.43, CYAN, 1)

            resized = cv2.resize(vid_frame, (vw, vh), interpolation=cv2.INTER_AREA)
            canvas[86 : 86 + vh, 40 : 40 + vw] = resized
            _rounded_rect(canvas, (38, 84), (42 + vw, 88 + vh), BORDER, 2, 8)

            # Right telemetry sidebar
            _rounded_rect(canvas, (962, 84), (1242, 594), PANEL, -1, 14)
            _rounded_rect(canvas, (962, 84), (1242, 594), BORDER, 1, 14)

            _text(canvas, "SESSION METRICS", (984, 118), 0.52, MUTED, 2)

            # Verdict card
            _rounded_rect(canvas, (982, 136), (1222, 232), (35, 32, 65), -1, 10)
            _rounded_rect(canvas, (982, 136), (1222, 232), ACCENT, 2, 10)
            _text(canvas, "LEGALITY VERDICT", (998, 162), 0.42, MUTED, 1)
            _text(canvas, "NOT LEGAL", (998, 198), 0.80, ACCENT, 2)
            _text(
                canvas,
                f"Extension: {d0['legality']['elbow_extension_deg']:.1f} deg (>15)",
                (998, 222),
                0.42,
                TEXT,
                1,
            )

            # Technique + Release stats
            stats = [
                ("TECHNIQUE SCORE", f"{d0['technique_score']:.1f} / 100", AMBER),
                ("RELEASE HEIGHT", f"{d0['release_height_pct']:.1f}% height", CYAN),
                ("DELIVERY STRIDE", f"{d0['stride_pct']:.1f}% height", GOOD),
                ("AI COACH SOURCE", "Local Ollama LLM", GOLD),
            ]
            sy = 250
            for label, val, col in stats:
                _rounded_rect(canvas, (982, sy), (1222, sy + 72), PANEL_2, -1, 8)
                _text(canvas, label, (998, sy + 24), 0.39, MUTED, 1)
                _text(canvas, val, (998, sy + 54), 0.56, col, 2)
                sy += 84

            # Progress bar at bottom
            _rounded_rect(canvas, (40, 616), (1242, 684), PANEL, -1, 10)
            prog = idx / max(1, total - 1)
            _rounded_rect(canvas, (64, 646), (1218, 656), PANEL_2, -1, 4)
            _rounded_rect(canvas, (64, 646), (64 + int(1154 * prog), 656), ACCENT, -1, 4)
            _text(canvas, f"FRAME {idx + 1:03d} / {total:03d}   |   POSE: RTMPose-m Halpe-26   |   TRACKER: YOLO11 + ByteTrack", (64, 636), 0.42, TEXT, 1)
            _text(canvas, "2D video screening only. Official ICC testing uses 3D motion capture.", (64, 676), 0.38, MUTED, 1)

            writer.write(canvas)
            idx += 1
    cap.release()


def build_ball_kalman_pitch(out_path: Path) -> None:
    """Video 4: Animated Kalman ball tracker (bridging occlusion) + 4-point pitch homography map."""
    w, h = 1280, 720
    fps = 60.0
    total = 330  # 5.5 s

    # Simulate physical 2D side-view trajectory in left canvas (x: 110..730, ground y=540)
    # Release at (120, 220), bounce at t=0.58 at x=540, y=540, then rises to x=720, y=420
    t_bounce = 0.58
    t_occ0, t_occ1 = 0.30, 0.43  # missed YOLO detections bridged by Kalman filter

    def ball_xy(u: float) -> tuple[float, float]:
        if u <= t_bounce:
            tau = u / t_bounce
            x = 130.0 + (540.0 - 130.0) * tau
            y = 220.0 + 90.0 * tau + 230.0 * (tau * tau)
        else:
            tau = (u - t_bounce) / (1.0 - t_bounce)
            x = 540.0 + (735.0 - 540.0) * tau
            y = 540.0 - 210.0 * tau + 95.0 * (tau * tau)
        return x, y

    trail_det: list[tuple[int, int]] = []
    trail_kal: list[tuple[int, int]] = []

    with H264Writer(out_path, w, h, fps=fps, preset="veryfast", crf=20) as writer:
        for f in range(total):
            u = min(1.0, f / (total - 45))
            frame = np.full((h, w, 3), BG, dtype=np.uint8)

            _text(frame, "MODULE F // KALMAN BALL TRACKING & PITCH HOMOGRAPHY", (44, 50), 0.65, TEXT, 2)
            _text(frame, "YOLO sports ball (conf 0.1) + Constant-Velocity Gravity Kalman Filter -> 20.12 m Pitch Map", (44, 76), 0.44, CYAN, 1)

            # Left panel: Side-view flight + Kalman bridge
            _rounded_rect(frame, (44, 98), (770, 646), PANEL, -1, 14)
            _rounded_rect(frame, (44, 98), (770, 646), BORDER, 1, 14)
            _text(frame, "SIDE-ON FLIGHT & GRAVITY KALMAN FILTER", (68, 130), 0.48, MUTED, 2)

            # Pitch surface & stumps
            cv2.line(frame, (75, 540), (745, 540), (95, 110, 90), 3)
            # Bowler popping crease & batter stumps
            cv2.line(frame, (130, 535), (130, 550), TEXT, 2)
            cv2.line(frame, (680, 540), (680, 475), GOLD, 3)
            cv2.line(frame, (686, 540), (686, 475), GOLD, 3)

            bx, by = ball_xy(u)
            ibx, iby = int(bx), int(by)
            occluded = t_occ0 <= u <= t_occ1

            if f < total - 45:
                if occluded:
                    trail_kal.append((ibx, iby))
                else:
                    trail_det.append((ibx, iby))

            # Draw trails
            for p in trail_det:
                cv2.circle(frame, p, 3, ACCENT, -1, cv2.LINE_AA)
            for i in range(1, len(trail_kal)):
                if i % 2 == 0:
                    cv2.line(frame, trail_kal[i - 1], trail_kal[i], CYAN, 3, cv2.LINE_AA)

            # 480-px ROI box following ball
            roi = 52
            _rounded_rect(
                frame,
                (ibx - roi, iby - roi),
                (ibx + roi, iby + roi),
                CYAN if occluded else GOLD,
                1,
                6,
            )
            _text(
                frame,
                "KALMAN PREDICT (MISS <= 4)" if occluded else "YOLO DET + KALMAN",
                (max(62, ibx - 75), max(160, iby - roi - 10)),
                0.38,
                CYAN if occluded else GOLD,
                1,
            )

            # Draw ball
            cv2.circle(frame, (ibx, iby), 10, CYAN if occluded else ACCENT, -1, cv2.LINE_AA)
            cv2.circle(frame, (ibx, iby), 11, TEXT, 1, cv2.LINE_AA)

            # Bounce marker
            if u >= t_bounce:
                pulse = 10 + int(14 * abs(math.sin((u - t_bounce) * 12.0)))
                cv2.circle(frame, (540, 540), pulse, GOLD, 2, cv2.LINE_AA)
                _text(frame, "BOUNCE REVERSAL", (465, 582), 0.44, GOLD, 2)

            # Right panel: Top-down calibrated pitch map (20.12 m x 3.05 m)
            _rounded_rect(frame, (796, 98), (1236, 646), PANEL, -1, 14)
            _rounded_rect(frame, (796, 98), (1236, 646), BORDER, 1, 14)
            _text(frame, "CALIBRATED TOP-DOWN PITCH MAP", (820, 130), 0.48, MUTED, 2)

            # Pitch rectangle
            px0, py0, px1, py1 = 875, 165, 1155, 535
            _rounded_rect(frame, (px0, py0), (px1, py1), (36, 48, 38), -1, 6)
            _rounded_rect(frame, (px0, py0), (px1, py1), (110, 135, 110), 2, 6)

            # Length zones from batter stumps (top = py0+30)
            zones = [
                ("YORKER (<2m)", py0 + 30, py0 + 75, (48, 52, 95)),
                ("FULL (2-6m)", py0 + 75, py0 + 160, (44, 68, 54)),
                ("GOOD (6-8m)", py0 + 160, py0 + 215, (52, 82, 58)),
                ("SHORT (8-10m)", py0 + 215, py0 + 275, (65, 62, 42)),
            ]
            for zname, zy0, zy1, zcol in zones:
                cv2.rectangle(frame, (px0 + 2, zy0), (px1 - 2, zy1), zcol, -1)
                cv2.line(frame, (px0, zy1), (px1, zy1), (120, 135, 120), 1)
                _text(frame, zname, (px0 + 12, (zy0 + zy1) // 2 + 5), 0.38, TEXT, 1)

            # Stumps & popping crease (4 homography corners)
            cv2.line(frame, (px0, py0 + 30), (px1, py0 + 30), TEXT, 2)
            cv2.line(frame, (px0, py1 - 35), (px1, py1 - 35), TEXT, 2)
            for cx, cy in ((px0, py0 + 30), (px1, py0 + 30), (px0, py1 - 35), (px1, py1 - 35)):
                cv2.circle(frame, (cx, cy), 5, GOLD, -1, cv2.LINE_AA)

            # Plot bounce dot when ball bounces
            if u >= t_bounce:
                land_x, land_y = 1038, py0 + 185  # Good length, off-stump corridor
                r_dot = 12 + int(6 * math.sin((u - t_bounce) * 10.0))
                cv2.circle(frame, (land_x, land_y), r_dot, GOLD, 2, cv2.LINE_AA)
                cv2.circle(frame, (land_x, land_y), 8, ACCENT, -1, cv2.LINE_AA)
                _text(frame, "6.4m · OFF", (land_x + 16, land_y + 5), 0.40, GOLD, 2)

            # Metric pills at bottom of right panel
            _rounded_rect(frame, (820, 555), (1010, 624), PANEL_2, -1, 8)
            _text(frame, "RELEASE SPEED", (834, 578), 0.36, MUTED, 1)
            _text(frame, "138.4 km/h" if u > 0.2 else "--.- km/h", (834, 608), 0.56, GOLD, 2)

            _rounded_rect(frame, (1026, 555), (1216, 624), PANEL_2, -1, 8)
            _text(frame, "LENGTH / LINE", (1040, 578), 0.36, MUTED, 1)
            _text(frame, "GOOD / OFF" if u >= t_bounce else "TRACKING...", (1040, 608), 0.54, GOOD if u >= t_bounce else CYAN, 2)

            _text(frame, "Note: Speed & length are withheld (None) when pitch is uncalibrated.", (44, 682), 0.42, MUTED, 1)
            writer.write(frame)


def build_slowmo_reel_showcase(out_path: Path) -> None:
    """Video 5: Wrap real slow-mo cropped reel_0f688.mp4 cleanly in 1280x720 broadcast frame."""
    src = ROOT / "data" / "storage" / "outputs" / "7f0f545e-d1e8-4e6c-88c8-e55544e1fa23" / "clips" / "reel_0f688.mp4"
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 214

    w, h = 1280, 720
    with H264Writer(out_path, w, h, fps=fps, preset="veryfast", crf=20) as writer:
        idx = 0
        while True:
            ok, vid_frame = cap.read()
            if not ok:
                break
            canvas = np.full((h, w, 3), BG, dtype=np.uint8)
            # Center-left reel (404x720 scaled to 356x634)
            rh = 620
            rw = int(vid_frame.shape[1] * (rh / vid_frame.shape[0]))
            resized = cv2.resize(vid_frame, (rw, rh), interpolation=cv2.INTER_AREA)
            x0, y0 = 120, 52
            canvas[y0 : y0 + rh, x0 : x0 + rw] = resized
            _rounded_rect(canvas, (x0 - 2, y0 - 2), (x0 + rw + 2, y0 + rh + 2), GOLD, 2, 10)

            # Right panel explaining what the class sees
            _rounded_rect(canvas, (540, 52), (1220, 672), PANEL, -1, 14)
            _rounded_rect(canvas, (540, 52), (1220, 672), BORDER, 1, 14)
            _text(canvas, "8x SLOW-MOTION RELEASE CLIP", (575, 108), 0.72, TEXT, 2)
            _text(canvas, "Generated by bowlsense/render/clip.py", (575, 140), 0.48, CYAN, 1)

            bullets = [
                ("01  Bowler-Centred Crop", "Auto-crops around visible joints (+/- 25% pad) across release -0.35s to +0.25s."),
                ("02  Wrist Trajectory Trail", "Draws the fading bowling-wrist arc so arm slot and release height stand out."),
                ("03  Live Joint Angles", "Burns in frame-accurate elbow and front-knee angles with confidence-coloured dots."),
                ("04  Release Freeze Hold", "Freezes 0.8 s right on the detected release frame (BiLSTM + kinematic rules)."),
                ("05  Instant Share Export", "Exports as browser-ready H.264 MP4 or 480px GIF directly from the studio."),
            ]
            import textwrap
            by = 195
            for head, desc in bullets:
                _rounded_rect(canvas, (575, by), (1185, by + 76), PANEL_2, -1, 10)
                _text(canvas, head, (595, by + 26), 0.50, GOLD, 2)
                lines = textwrap.wrap(desc, width=62)
                for li, line in enumerate(lines[:2]):
                    _text(canvas, line, (595, by + 50 + li * 17), 0.39, TEXT, 1)
                by += 90

            prog = idx / max(1, total - 1)
            _rounded_rect(canvas, (575, 646), (1185, 654), BG, -1, 4)
            _rounded_rect(canvas, (575, 646), (575 + int(610 * prog), 654), ACCENT, -1, 4)

            writer.write(canvas)
            idx += 1
    cap.release()


def copy_curated_images() -> None:
    """Copy key real keyframes, charts, and evaluation figures into presentation/assets/images/."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    # Keyframes from 106284e0 (1920x1080 real side-on clip) -> resize nicely for light deck footprint
    kf_src = ROOT / "data" / "storage" / "outputs" / "106284e0-ed52-40e1-9b70-b191d76c109b" / "keyframes" / "delivery_01"
    for name in ("03_bfc.png", "04_ffc.png", "05_arm_horizontal.png", "06_release.png", "07_follow_through_end.png"):
        p = kf_src / name
        if p.is_file():
            img = cv2.imread(str(p))
            if img is not None:
                small = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(IMG_DIR / f"kf_{name}"), small)

    # Delivery angle chart
    chart_p = ROOT / "data" / "storage" / "outputs" / "106284e0-ed52-40e1-9b70-b191d76c109b" / "charts" / "delivery_01_angles.png"
    if chart_p.is_file():
        shutil.copy2(chart_p, IMG_DIR / "delivery_01_angles.png")

    # Single-image mode annotated output
    img_mode = ROOT / "data" / "storage" / "outputs" / "images" / "51997495-97c5-46a9-9810-03dd225da7ea" / "annotated.png"
    if img_mode.is_file():
        shutil.copy2(img_mode, IMG_DIR / "image_mode_annotated.png")

    # Evaluation confusion matrices (Bowler arm, Camera view, Legality, Faults pooled)
    figs = ROOT / "data" / "eval" / "figures"
    for src_name, dst_name in (
        ("confusion_01.png", "eval_cm_arm_learned.png"),
        ("confusion_03.png", "eval_cm_camera_view.png"),
        ("confusion_04.png", "eval_cm_legality.png"),
        ("confusion_05.png", "eval_cm_faults_pooled.png"),
    ):
        p = figs / src_name
        if p.is_file():
            shutil.copy2(p, IMG_DIR / dst_name)


def main() -> None:
    VID_DIR.mkdir(parents=True, exist_ok=True)
    copy_curated_images()
    print("Rendering 01_hero_bowling_hud.mp4...")
    build_hero_bowling_hud(VID_DIR / "01_hero_bowling_hud.mp4")
    print("Rendering 02_pipeline_flow.mp4...")
    build_pipeline_flow(VID_DIR / "02_pipeline_flow.mp4")
    print("Rendering 03_real_overlay_showcase.mp4...")
    build_real_overlay_showcase(VID_DIR / "03_real_overlay_showcase.mp4")
    print("Rendering 04_ball_kalman_pitch.mp4...")
    build_ball_kalman_pitch(VID_DIR / "04_ball_kalman_pitch.mp4")
    print("Rendering 05_release_slowmo_reel.mp4...")
    build_slowmo_reel_showcase(VID_DIR / "05_release_slowmo_reel.mp4")
    print("All presentation videos and curated assets built successfully.")


if __name__ == "__main__":
    main()
