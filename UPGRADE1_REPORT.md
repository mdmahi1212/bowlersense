# Upgrade 1 — implementation report

## A. Project merger
- **Kept from Project A (this repo):** the whole analysis engine (YOLO11 + ByteTrack tracking, RTMPose-x/m, learned release model, phases, biomechanics, faults, injury, fatigue, ball tracking), SQLite/worker architecture, Next.js app, Video Lab (delivery player, track dock, release loop, plates — unchanged).
- **Adopted from Project B (`C:\dev\alt\bowlsense-main`):** camera-view & bowling-arm override with one-click re-analysis, measured video-quality score (resolution, fps, Laplacian sharpness, tracking/visibility), manual elbow digitising that overrides the automatic legality, per-session "unavailable, not zero" policy.
- **Not adopted from B:** its MediaPipe-only pose and rule-only release (weaker than A's measured pipeline).

## B. Critical bugs fixed (root cause → fix)
- Pick-the-bowler loop: pick stored as tracker ID, IDs change on re-tracking → pick stored as sampled positions, matched by vote; fallback with warning instead of failure.
- Stale worker after restart processed uploads with old code → launcher in a Windows job object (children die with it; verified 7→0 processes).
- Bowler track split at release (YOLO11x) cut the delivery → overlap stitching by box containment (bowler-pick benchmark 87.1 → 89.4 % test).
- "Illegal at 170–178°": legality measured straightening including foreshortened (arm-at-camera) frames → those frames excluded; unverified measurements can no longer be "illegal"; release vs most-bent angles shown.
- Fake zeros: unmeasured elbow extension shown as 0.0°, fatigue 0 with too few balls → shown as "—" with the reason; technique score is `null` when unmeasurable.
- Whole analysis aborted by one module (faults, alignment, injury, height, arm, release gate) → each reports "not measured"; close-ups use torso/arm height; wrist-never-above-shoulder uses highest-wrist frames.
- Missing `match_anchor` import (crash on picking a bowler), wrong video exit on panoramas (person detection size now adapts to frame shape).

## C. Accuracy
- Pose (85 held-out labelled real clips, `data/eval/pose_compare.json`): accurate profile RTMPose-x 384×288 + flip vs RTMPose-m: bowling arm 70.2 % vs 61.9 %, wrist lost near release 0.9 % vs 10.5 %, learned release ±1 frame 70.2 % vs 73.7 %. Wrist optical-flow refinement measured harmful → off.
- Ball-leaves-hand release refinement: fires rarely on 30 fps broadcast (1 better, 0 worse); fires on clear close-ups.
- Bowler pick: 89.4 % test / 84.5 % train (labelled broadcast footage).
- Limits: no labelled data for the user's phone/slow-mo clips; legality is 2D screening.

## D. Features implemented
Rules engine (`ml/bowlsense/rules.py`): THROWING, FRONT_FOOT_NO_BALL, BACK_FOOT_NO_BALL, HIGH_FULL_TOSS, WIDE, SHORT_PITCHED (per over) with outcomes LEGAL / ILLEGAL / POSSIBLE_VIOLATION / INCONCLUSIVE / NOT_DETECTABLE, rule id, version, law, measurement, threshold, confidence, reliability, reason, evidence, frames, timestamps; configurable rule set (`config/default.yaml`). Release event record (frame, time, method, exact/estimated ± window, joints, ball, detected/interpolated joints). Arm/view confidence + override. Manual elbow verification. Video-quality score. Models page (installed files, in-use, measured run times per stage, measured accuracy or "Not evaluated"). Dashboard, Reports, cancellation, stage timings, models-used per session.

## E. Comparison
`/compare`: Session vs Session and Session vs Standard (any session marked "Mark as standard"); dual synced video studio with ghost skeletons; 13 metrics with direction (higher/lower/none) and noise threshold → improved / declined / unchanged / changed / not comparable; coach review generated only from the measured changes and the B session's faults (drills).

## F. UI
Navigation: Dashboard, Analyse, Sessions, Bowlers, Team, Compare, Models, Reports, Settings (+ dark-mode switch). New: rules table, quality card, view/arm card, manual-verify panel, release provenance line, cancel button. Video Lab unchanged; global theme not forced dark (it would change the Video Lab's look) — one click in the header.

## G. Testing (actual)
- Python: 803 passed, 0 failed, 1 skipped (real-clip test dir empty).
- Web: 14 unit passed; 1 Playwright end-to-end passed (upload → analysis → session/delivery/legality/rules/manual-verify/nav).
- Real-world: 19 distinct uploaded videos run through the full pipeline: 17 analysed; 2 correctly rejected (an empty webcam recording, a rendered stick-figure clip).
- NOT RUN: left-arm real footage beyond the dataset; poor-lighting and multi-delivery real videos (none uploaded).

## H. Remaining
- No labelled validation set from the user's own cameras (needed to measure release/legality accuracy on that footage).
- Back-foot no-ball, high full toss, wide: NOT_DETECTABLE without return-crease calibration / batter in view.
- Single-camera 2D: legality is screening, not the ICC 3D test.

## I. Run
```
python scripts/setup.py
python scripts/download_models.py
python run.py
python scripts/check.py      # all lint, types, tests, web build, e2e
```

## J. Status
- COMPLETED AND VERIFIED: rules engine, legality fixes, bowler pick, track stitching, launcher, quality, view/arm override, manual elbow, models page, comparison modes, cancel, provenance, fallbacks, dashboard/reports.
- IMPLEMENTED, NOT FULLY VERIFIED on real data: ball-leaves-hand release (few clear examples), short-pitched counting (needs calibrated sessions).
- NOT IMPLEMENTED: multi-view 3D triangulation; back-foot/high-full-toss/wide detection (footage cannot show them).
