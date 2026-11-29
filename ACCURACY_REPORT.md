# Detection & legality accuracy — measured 2026-11-28

Everything below was measured on real or synthetic footage with known answers. Nothing is estimated.

## Legality procedure — updated 2026-11-29

Legal/illegal now uses the **net-extension procedure from bowlsense-main**
(`ml/bowlsense/analysis/net_extension.py`): elbow angle at release minus the most-bent angle
since the upper arm last rose through horizontal (searched 0.7 s back), straightening only,
over 15° = illegal. Frames are filtered by trust tiers that relax instead of refusing, so every
delivery with a visible elbow gets Legal or Illegal; weak footage lowers the confidence and says
why. Arm keypoints are smoothed with a cubic Savitzky–Golay filter (keeps the release peak).
Below 60 fps the release is read one frame after the detected one (the real release lies
between frames); at 60+ fps the straightest frame within 10 ms after it.

**Same 36 labelled clips (15 illegal, 21 legal), every version run on the same machine:**

| Version | Correct | Illegal caught | Legal wrongly flagged |
|---|---|---|---|
| **Now: net-extension procedure** | **33/36 (91.7%)** | **13/15** | **1/21** |
| bowlsense-main (its own saved results) | 33/36 (91.7%) | 14/15 | 2/21 |
| Before the merge (22 Nov, commit 053689c) | 28/36 | 7/15 | 0/21 (1 not measured) |
| Hybrid angle + learned check (uncommitted, replaced) | 28/36 | 9/15 | 2/21 |
| 28 Nov committed version | 0 decided (all Inconclusive / Not measurable) | 0/15 | 0/21 |
| Two-frame check from the Illegal-Bowling repo (not ICC-correct: counts bending) | 34/36 | 14/15 | 1/21 |

The 30 fps late-release frame was chosen on these clips (11/15 → 13/15 illegal caught), so
treat 91.7% as optimistic for new bowlers. Misses: clips 31 and 32 (illegal, read 14.0°), clip
9 (legal, read 46°). Synthetic bowlers (120/240 fps, side-on): the Section 10 tests pass
(8° not flagged, 22° flagged, within ±3°).

The sections below describe the 28 Nov state and are kept for the record.

## What changed and why (each change was measured before it was kept)

| Problem found on real clips | Fix | Evidence |
|---|---|---|
| Panning/aerial cameras: a fielder was tracked instead of the bowler (Archer, WhatsApp aerial clip) | After the automatic pick, check that the person actually bowls (a wrist well above the shoulders); if not, test the other people and switch | Archer and the WhatsApp clip now track the bowler; the Archer release comes from the ball leaving the hand |
| The release model (trained on 30 fps match video) was fed 240–300 fps slow-motion frames | Clips are brought to 30 fps for the model, then the release is pinned at full rate | Unchanged on 30 fps test videos; slow-motion clips no longer get run-up "releases" |
| Side-on clips without a run-up were called "front-on" (shoulders turn wide at delivery) | When the run-up is unclear, a head in profile around release (nose well past the ears) means side-on | Labelled broadcast views: 93.2% before and after (no regression); your side-on clips now read "side" |
| Elbow measured from MotionBERT 3D lift | Legality uses 2D (with arm-at-camera frames removed) | 275 real releases: 3D median 147° (10% under 58°), 2D median 160° for near-straight arms |
| Hyperextension could count as straightening | Signed bend: bending backwards past straight counts as straight | Unit tests |
| No arm-horizontal → a stand-in 80 ms window | Not measurable instead (ICC window starts at arm-horizontal, defined by the arm only) | Unit tests |
| Release frame only estimated | Extension read with the release at both ends of its uncertainty (±10 ms, measured); crossing 15° → Inconclusive | Synthetic release error: mean 7.3 ms, 90% within 8.3 ms |
| Unverifiable clips (front/behind, < 60 fps) said "within limit (unverified)" | Inconclusive either way; the measured value is shown as a guide | 36 labelled real clips: 6 illegal actions read ≈ 0° on such footage |
| One clip with no measurable injury input aborted the whole analysis | Injury load "not measured" | 3 Dataset2 clips now analyse |
| Slow motion missed when the arm whips past the camera | Arm speed read only while the arm is seen near full length, with a glitch filter | Archer (camera cut) now detected as slow motion |
| Tried and rejected: model-release guard "wrist must be up" | Removed | Cut held-out release accuracy from 86.9% to 81.0% |

## Results

**Release frame (84 held-out real deliveries, 30 fps match footage):** 86.9% within ±1 frame, 89.3% within ±2.

**Legality, synthetic bowlers with known straightening (72, side-on, 120/240 fps):** 93.7% correct
where decided; 9 inconclusive (mostly 14–19°); mean error 3.5°. The smoothing fit is kept:
mean error 2.6° vs 7.6° (biased +6.4°) for raw angles.

**Legality, 36 labelled real clips (Illegal-Bowling-Action dataset: 30 fps phone video, mostly
front/behind):** all Inconclusive (30) or Not measurable (6). There are no false verdicts. Before this
change, 6 illegal actions read "within limit". That kind of camera can't see the elbow straighten.

**Learned legal/illegal check on the same 36 clips:** 72.2% leave-one-out (9/15 illegal caught,
4/21 legal wrongly flagged), vs 47% for the angle rule on that footage. It is **not used**: it
learned that illegal bowlers there hold a more bent arm, which the ICC rule does not penalise,
and the same bowlers appear on both sides of every split. Re-run it with
`python -m train.eval_legality_labelled` when labelled high-fps side-on clips exist.

**Front-foot no-ball, real umpire-labelled clips (Dataset2 test split), without a calibrated crease:**

| Clips | Result |
|---|---|
| 5 real no-balls | 3 flagged "possible no-ball", 2 not detectable |
| 21 legal balls | 6 legal, 4 false "possible no-ball", 8 not detectable, 3 analysed after the injury fix |
| 12 wides | all "not detectable" (by design: needs the batter and wide lines) |

The automatic crease check finds no-balls but raises false alarms. Calibrate the crease (4 clicks) for a decisive result.

## Your uploads, checked frame by frame (final run)

| Clip | Release frame | Verdict |
|---|---|---|
| Pat Cummins (slow motion) | 147: ball just leaving the hand (was 107, the gather) | correct |
| Jofra Archer, first clip | 961: bowling arm over the top (was 917, the front arm) | correct |
| Video Project 3 | 116: arm over the top (was 69, the gather) | correct |
| Jofra Archer, second clip | 642: front arm up in the gather; the ball leaves at about 690 | **wrong**: slow motion over-estimated (10x) widened the ball search |
| WhatsApp aerial replay | right bowler now; slow-motion replay saved at 30 fps not recognised | set "Slow motion" on upload |
| Empty webcam recording, stick-figure animation | rejected (no bowler) | correct |

Also added: a phone's real capture rate is read from the video file (Android
`com.android.capture.fps`) instead of being estimated. None of the uploaded clips carry it
(they were re-encoded by editors or downloads), but original phone slow-motion files do.

Tried and not shipped: repairing left/right label flips between frames. On the 84 held-out
test deliveries it changed nothing at a strict threshold and cut bowling-arm accuracy from
94.0% to 92.9% at a looser one.

## Training data

* `C:\dev\dataset` (40 match videos, 279 labelled releases): trained the release model, bowler
  selector and pace/spin classifier; split by video (18 train / 8 test / 14 challenge).
* `Dataset2` / `archive.zip` and the Illegal-Bowling dataset: never trained on, so they are
  independent test sets.

## Known limits

* Pose labels left/right are sometimes swapped in profile (Archer, Rashid Khan read "left"):
  the arm *measured* is right, but its name is wrong. Correct it on the session page.
* Slow-motion replays saved at 30 fps without obvious arm speed are not always detected; set
  "Slow motion" when uploading.
* Elbow legality needs side-on video at 120+ fps to be verified; 2D is screening, not the ICC test.
