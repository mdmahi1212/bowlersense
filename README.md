# BowlSense

**AI analysis of cricket bowling actions from video, running 100% on your own computer.**

Give BowlSense a video (or a photo) of a bowler. It finds the bowler, tracks their skeleton
frame by frame, splits the clip into deliveries, finds the key moments of each delivery, and
reports:

- **Legal / Illegal bowling action** (ICC 15° elbow-extension rule, 2D screening), with the
  evidence frames and a confidence;
- **front-foot no-ball** (possible / not detectable without a calibrated crease);
- **technique faults** with severity, drills and a technique score;
- **injury-risk screening** (transparent rule model, body risk map);
- **33 biomechanics measurements** at back-foot contact, front-foot contact and release;
- **ball speed, length and line** with a pitch map (needs a 4-click crease calibration);
- **fatigue, consistency and workload (ACWR)** across a session and over time;
- **comparison** with reference actions and with earlier sessions (DTW);
- a **coach report and chat** from a local LLM (Ollama) or a built-in template, and a **PDF**.

Everything appears in a local web dashboard, and a command-line tool produces the same
results without the web app.

- **No cloud.** No accounts, no hosted APIs, no telemetry. The database is a SQLite file, files
  stay in `data/`, and the AI coach is a local LLM.
- **Offline after setup.** Model weights download once. After that everything works with the
  network unplugged; `BOWLSENSE_OFFLINE=1` makes any non-localhost connection fail.
- The API and web app listen on `127.0.0.1` only.

> **Disclaimers.** The legality check is **2D video screening only**; the official ICC test
> uses 3D motion capture. Injury risk is a **transparent rule-based screening estimate, not a
> trained medical model and not medical advice**.

A full description of every part of the system, with diagrams and figures, is in
[`docs/BowlSense_Project_Details.docx`](docs/BowlSense_Project_Details.docx).

---

## Contents

1. [Measured accuracy](#measured-accuracy)
2. [Quick start](#quick-start)
3. [Recording good footage](#recording-good-footage)
4. [Using it](#using-it)
5. [How it works: the pipeline](#how-it-works-the-pipeline)
6. [How the legality check works](#how-the-legality-check-works)
7. [Architecture](#architecture)
8. [Features](#features)
9. [Modules](#modules)
10. [API](#api)
11. [Data and storage](#data-and-storage)
12. [Models](#models)
13. [Development and testing](#development-and-testing)
14. [Project layout](#project-layout)
15. [Limitations](#limitations)

---

## Measured accuracy

Every number is measured against labels, never estimated. "Real" means labelled real footage;
"synthetic" means generated bowlers whose answers are known exactly (used where no real labels
exist). Full tables: [`ACCURACY_REPORT.md`](ACCURACY_REPORT.md), `data/eval/report.md`, and the
**Model evaluation** page in the app (confusion matrices, precision/recall/F1, MAE/RMSE/R²).

| What | Result | Data |
|---|---|---|
| **Legal vs illegal action** | **91.7%** (33/36): illegal caught 13/15, legal wrongly flagged 1/21 | real: 36 expert-labelled clips (Illegal Bowling Action dataset, 30 fps phone video) |
| Legal vs illegal, synthetic bowlers | 92.7% (82 bowlers, all decided) | synthetic, 0–30° extension, both arms, 120/240 fps, 2 px noise, plus front-on |
| Elbow-extension measurement | MAE 2.6° (eval suite, 30 bowlers) to 3.0° (evaluate.py, 18 side-on) | synthetic |
| Release frame (learned model + rules) | 86.9% within ±1 frame | real: 84 held-out match deliveries |
| Release frame (learned BiLSTM alone) | 75.3% within ±1 frame, 96.5% within ±5 | real: 255 crops |
| Right person picked as the bowler | 88.2% (old rule 71.8%; tracker ceiling 95.3%) | real: 85 held-out deliveries |
| Bowling arm | 94.0% | real: 84 held-out deliveries |
| Camera view (side / front / behind) | 93.2% | real: 278 clips |
| Technique faults (10 pooled) | 93.6% | synthetic |
| Pace vs spin | 63.1% (indicative only) | real: 84 held-out deliveries |
| Ball speed | 1.85% mean error | synthetic, calibrated |
| Phase events (BFC, FFC, arm-horizontal, release) | 0.25–2.4 frames mean error | synthetic, 120/240 fps |

How the legality versions compare on the same 36 real clips:

| Version | Correct | Illegal caught | Legal flagged |
|---|---|---|---|
| **Current: net-extension procedure** | **33/36** | **13/15** | **1/21** |
| Before the two projects were merged (22 Nov) | 28/36 | 7/15 | 0/21 |
| Hybrid angle + learned check (replaced) | 28/36 | 9/15 | 2/21 |
| 28 Nov version | none decided (all "Inconclusive") | 0/15 | 0/21 |

The 30 fps release adjustment was chosen on these 36 clips, so treat 91.7% as optimistic for
bowlers it hasn't seen.

---

## Quick start

```bash
python scripts/setup.py              # one time: Python venv + packages, web app, database
ml/.venv/Scripts/python scripts/download_models.py   # one time: model weights (Linux/macOS: ml/.venv/bin/python)
python run.py                        # starts everything and opens http://127.0.0.1:3000
```

`run.py` migrates the database, checks the model files and Ollama, starts the API (port 8000),
the job worker and the web app (port 3000), and opens the browser. If a port is busy it picks
the next free one and says so. Ctrl+C stops everything. Options: `--no-browser`, `--dev` (hot
reload), `--offline`.

### Requirements

| | Minimum | Recommended |
|---|---|---|
| RAM | 8 GB | 16 GB |
| GPU | none (CPU works) | NVIDIA GPU with CUDA (pose and detection run several times faster) |
| Software | Python 3.11, Node.js 20+ | [uv](https://docs.astral.sh/uv/) (faster installs) |
| Disk | about 3 GB (packages and models) | plus about 5 GB for the Ollama model |

### Windows

```powershell
py -3.11 scripts\setup.py
ml\.venv\Scripts\python scripts\download_models.py
py run.py
```

### Linux / macOS

```bash
python3.11 scripts/setup.py
ml/.venv/bin/python scripts/download_models.py
python3 run.py
```

With an NVIDIA GPU, `setup.py` detects it (`nvidia-smi`) and installs the CUDA builds from
`ml/requirements-gpu.txt` (PyTorch + onnxruntime-gpu, about 2.5 GB). Pass `--cpu` to skip them
or `--gpu` to force them. Without a GPU, BowlSense falls back to the CPU with a log line. The
GPU can be switched off on the Settings page.

### The AI coach (optional, local)

1. Install Ollama from ollama.com (one time).
2. `ollama pull llama3.1:8b` (about 4.7 GB). On laptops with less RAM use `qwen2.5:3b` and pick
   it on the Settings page.

Without Ollama, BowlSense writes a rule-based coaching report from the same numbers and drills.
Only the JSON metrics are ever sent to the model, never video or images, and only to
`localhost:11434`.

### Running fully offline

After `setup.py` and `download_models.py`, unplug the network or set `BOWLSENSE_OFFLINE=1`
(`python run.py --offline`): any connection except localhost then raises an error. The test
suite includes an offline run of the full pipeline and the API.

---

## Recording good footage

- **120 fps or more** (phone slow-motion mode). 60 fps is the minimum for confident release
  metrics; 30 fps clips are analysed but marked low confidence.
- **Tripod, side-on** to the crease, about **10 m** away, at about hip height. Side-on is best
  for legality; a front-on camera adds alignment checks (counter-rotation, mixed action,
  side-bend, head position).
- The **whole body in frame** from the run-up to the end of the follow-through.
- Good light, a plain background, one bowler in view if possible.
- For speed, length and line the **crease corners must be visible**; click them once on the
  session page to calibrate.

---

## Using it

- **Web app.** Upload a video (or several), pick or create a bowler, optionally set the camera
  view and slow-motion factor. Watch live progress, then read the session dashboard: legality
  verdict per delivery, technique score, injury gauge, consistency, fatigue trend, pitch map,
  coach report and chat, PDF. Open a delivery for the analysis studio: frame-accurate player
  with the live skeleton, phase timeline, release spotlight, synced angle charts, faults with
  "jump to frame", body risk map, biomechanics tables, measuring tool, manual elbow
  verification and "set release here".
- **Command line** (no web app or database needed):

  ```bash
  cd ml
  .venv/Scripts/python -m bowlsense.cli analyze path/to/video.mp4 --out results/ \
      [--allow-low-fps] [--calib calib.json] [--no-llm] [--backend mediapipe] \
      [--bowling-arm left] [--view side] [--slow-motion 4]
  ```

  Writes `result.json`, `pose.json`, `overlay.mp4`, `keyframes/`, `charts/` and `report.pdf`.
- **Evaluation** (course-report tables): `ml/.venv/Scripts/python scripts/evaluate.py` and
  `ml/.venv/Scripts/python -m train.eval_suite` (writes `data/eval/` and feeds the Model
  evaluation page).

---

## How it works: the pipeline

```mermaid
flowchart TD
  V[Video or photo] --> Q[Quality check<br/>fps, resolution, slow-motion factor, visibility]
  Q --> D[Person detection YOLO11 + ByteTrack<br/>track stitching, colour-split identity swaps]
  D --> S[Pick the bowler<br/>learned selector + arm-action check]
  S --> P[Pose on the bowler crop<br/>RTMPose via rtmlib, MediaPipe fallback]
  P --> C[Clean keypoints<br/>confidence gate, gap fill, Savitzky-Golay]
  C --> A[Bowling arm + camera view + body height]
  A --> L{3D lift?}
  L -- optional --> M[MotionBERT 3D]
  L -- default --> K
  M --> K[Split into deliveries]
  K --> PH[Phases per delivery<br/>run-up, bound, BFC, FFC, arm-horizontal, release, follow-through<br/>rules + learned BiLSTM release]
  PH --> MOD[Per-delivery modules<br/>legality, no-ball, alignment, faults, biomechanics,<br/>injury, ball speed/length/line, pace or spin]
  MOD --> RU[Rules engine<br/>Legal / Illegal / Possible violation / Not detectable + evidence]
  RU --> SES[Session modules<br/>consistency, fatigue, workload ACWR, DTW comparison, bowler ID]
  SES --> R[Render<br/>overlay video, keyframes, charts, release clip, reel, poster]
  R --> CO[Coach<br/>local Ollama or template]
  CO --> OUT[result.json + PDF + database + dashboard]
```

Stage by stage:

1. **Quality check** (`io/quality.py`, `io/slowmo.py`): frame rate (hard minimum 60 fps unless
   allowed, warning below 120), resolution, how often the bowler is visible, keypoint
   confidence, camera view, and the slow-motion factor (from phone metadata, the user, or how
   fast the bowling arm turns).
2. **Bowler detection** (`detect/person.py`, `detect/selector.py`, `detect/action.py`): YOLO11
   finds people, ByteTrack links them, broken tracks are stitched, identity swaps are split by
   clothing colour. A logistic-regression selector trained on labelled match video picks the
   bowler; a check that the chosen person really bowls (wrist above the shoulders) switches to
   another person on panning cameras.
3. **Pose** (`pose/rtm.py`, `pose/mediapipe_backend.py`): RTMPose (ONNX Runtime, no mmcv) on the
   bowler's crop with 20% padding, mapped back to full-frame coordinates and to 21 named
   keypoints. MediaPipe is the fallback backend. An accurate GPU profile uses RTMPose-x with a
   flip test.
4. **Cleaning** (`pose/smoothing.py`): keypoints below confidence 0.3 are dropped, gaps of up to
   5 frames are interpolated, then Savitzky–Golay smoothing; long gaps stay empty.
5. **Body** (`geometry/body.py`): standing height in pixels (so distances are % of height),
   bowling arm (wrist speed, or the elbow at the learned release), left-arm mirroring.
6. **Deliveries** (`render/clipping.py`): each release in a long video becomes one delivery
   (release − 2.5 s to + 1.5 s).
7. **Phases** (`phases/heuristic.py`, `phases/model.py`, `phases/ball_release.py`): run-up start,
   bound, back-foot contact, front-foot contact, arm-horizontal, release, follow-through end.
   The release comes from a learned BiLSTM refined by rules and, when visible, by the ball
   leaving the hand.
8. **Per-delivery analysis** (`analysis/`): legality, no-ball, alignment, ten faults,
   biomechanics, injury risk, ball tracking and delivery type.
9. **Rules engine** (`rules.py`): each Law/regulation is a configurable rule that turns
   measurements into an outcome (Legal, Illegal, Possible violation, Not detectable) with its
   evidence frames and timestamps.
10. **Session analysis**: consistency, fatigue drift, acute:chronic workload, DTW similarity to
    reference actions, bowler identification.
11. **Rendering** (`render/`): H.264 overlay video (faststart, plays in browsers), keyframe
    PNGs, charts, slow-motion release clip, highlight reel, poster, PDF.
12. **Coach** (`coach/`): drills per fault, local LLM report and chat, template fallback.

---

## How the legality check works

The ICC regulation allows the bowling elbow to **straighten by at most 15°** between the moment
the upper arm reaches horizontal and ball release. BowlSense measures this from 2D video with
the **net-extension procedure** (ported from the bowlsense-main project,
`analysis/net_extension.py`):

```mermaid
flowchart LR
  R[Release frame] --> H[Search 0.7 s back for the LAST upward crossing<br/>of horizontal by the upper arm]
  H --> W[Window: arm-horizontal to release]
  W --> T[Keep trustworthy elbow frames<br/>tier high, then medium, then low<br/>arm-segment length vs body proportions + keypoint confidence]
  T --> N[Net extension = elbow angle at release<br/>minus most-bent angle in the window]
  N --> V{> 15°?}
  V -- yes --> I[Illegal]
  V -- no --> L[Legal]
```

- **Arm-horizontal** is the last upward crossing before release, so the gather swing (where a
  bent elbow is normal) never counts.
- **Trust tiers relax instead of refusing.** On weak footage (30 fps, front or behind views)
  the stricter filters would remove the very frames that show a throw; relaxing them keeps
  those frames, and the verdict is marked low confidence with the reason.
- **Straightening only.** Bending is never counted as a throw.
- **Release timing.** Below 60 fps the real release falls between two frames, so the frame after
  the detected one is read; at 60 fps and above, the straightest frame within 10 ms after it.
- **Arm smoothing.** A cubic Savitzky–Golay filter keeps the straightening peak at release.
- **Manual verification.** On the delivery page you can click shoulder, elbow and wrist on key
  frames; a hand measurement overrides the automatic one.
- **Outcomes.** Legal or Illegal for every delivery with a visible elbow; "Can't measure" only
  when no elbow is visible around release.

---

## Architecture

```mermaid
flowchart LR
  subgraph Browser["Browser (127.0.0.1:3000)"]
    UI["Next.js app (App Router, TypeScript, Tailwind)<br/>upload · dashboard · sessions · delivery studio · compare<br/>bowlers · team · reports · models · evaluation · settings"]
  end
  subgraph API["FastAPI (127.0.0.1:8000)"]
    R["REST + Server-Sent Events + Range file serving"]
  end
  subgraph Worker["Job worker (separate process)"]
    P["pipeline.run_pipeline"]
  end
  DB[("SQLite, WAL<br/>data/bowlsense.db")]
  FS[("data/storage<br/>raw/ · outputs/")]
  M[("models/<br/>YOLO11 · RTMPose · MediaPipe · MotionBERT<br/>phase BiLSTM · bowler selector · pace/spin")]
  O["Ollama (localhost:11434)<br/>optional"]
  UI -- "upload (XHR progress), fetch, SSE" --> R
  R -- "sessions, jobs, results" --> DB
  R -- "files" --> FS
  Worker -- "poll + claim job (BEGIN IMMEDIATE)" --> DB
  Worker -- "progress %, stage" --> DB
  P --> FS
  P --> M
  P -. "metrics JSON only" .-> O
```

- **Web app** (`web/`): Next.js App Router, TypeScript, Tailwind, Recharts. Types are generated
  from the Python schemas (`npm run gen-types`), never hand-written.
- **API** (`ml/bowlsense/api.py`): FastAPI + Uvicorn, CORS limited to the local web port,
  uploads streamed to disk in chunks (max 500 MB; mp4/mov/avi/jpg/png).
- **Worker** (`ml/bowlsense/worker.py`): polls the `jobs` table every 2 s, claims a job
  atomically, reports progress per stage for the live status stream, retries up to 2 times and
  stores the traceback on failure.
- **Database** (`ml/bowlsense/db/`): SQLAlchemy 2 + Alembic on SQLite with WAL and foreign keys,
  so the API and worker write at the same time. File paths are stored relative to
  `data/storage/`; deleting a session deletes its files.

---

## Features

**Analysis**
- Legal / Illegal action with evidence frames, confidence, measurement margin and manual
  verification; front-foot no-ball; wide (not detectable without batter and lines).
- Ten technique faults (knee collapse, over/under-stride, head falling away, side-bend, weak
  front arm, run-up slowing, low release, out-of-sequence rotation, short follow-through) with
  severity, a technique score and drills.
- 33 biomechanics measurements with the camera view each one needs; joint angle and
  angular-velocity curves; kinetic chain timing; centre of mass; arm path.
- Action type (side-on, front-on, semi-open, mixed), counter-rotation, hip-shoulder separation.
- Injury-risk screening (lumbar, knee, shoulder, side strain, fatigue) with the top drivers in
  plain words and a body risk map on the real release frame.
- Ball tracking with a Kalman filter, crease calibration, speed, bounce, length and line zones,
  pitch map; rough speed without calibration is clearly marked.
- Pace vs spin classification; slow-motion detection; camera-view detection with override.
- Image mode: posture checks on a single photo at a chosen phase.

**Session and bowler**
- Consistency score, release consistency, fatigue drift and alerts, workload ACWR with the safe
  band, spell limits, readiness.
- Comparison with synthetic reference actions (DTW, per-joint deviation, ghost skeleton),
  session vs session, "what changed", and a standard/target action with coach review.
- Bowler profiles, progress over time, goals, drill plan, notes, team view.

**Outputs**
- Overlay video (skeleton, angles, phase banner), keyframes, slow-motion release clip (MP4/GIF),
  highlight reel, contact sheet, poster, PDF report with appendix.
- Coach report and chat (local LLM or template).

**App**
- Live analysis dock with progress and stage, cancel, batch upload, webcam capture.
- Analysis studio: frame-accurate player, live skeleton, onion skin, angle dials, measuring tool.
- Models page with installed models and measured run times; Model evaluation page with
  confusion matrices and regression plots.
- Dark ink-green theme with bundled local fonts; accessible risk colours always paired with
  text.
- Settings: coach model, pose backend and accuracy profile, GPU, storage usage, delete all data.

---

## Modules

| Module | File | What it does |
|---|---|---|
| Quality | `io/quality.py`, `io/slowmo.py` | fps, resolution, visibility, keypoint confidence, slow-motion factor |
| Detection | `detect/person.py`, `detect/selector.py`, `detect/action.py`, `detect/ball.py` | YOLO11 + ByteTrack, learned bowler selector, arm-action check, ball + Kalman |
| Pose | `pose/rtm.py`, `pose/mediapipe_backend.py`, `pose/smoothing.py`, `pose/lift3d.py`, `pose/refine.py` | RTMPose (ONNX), MediaPipe fallback, cleaning, optional MotionBERT 3D |
| Geometry | `geometry/angles.py`, `geometry/body.py`, `geometry/pitch.py` | angles, velocities, height, bowling arm, mirroring, pitch homography |
| Phases | `phases/heuristic.py`, `phases/model.py`, `phases/ball_release.py` | rule-based events, learned BiLSTM release, ball-leaves-hand refinement |
| A Legality | `analysis/net_extension.py`, `analysis/legality.py` | net elbow extension vs 15°, confidence, no-ball |
| No-ball | `analysis/noball.py` | front-foot position at FFC against the popping crease |
| B Alignment | `analysis/alignment.py` | shoulder/hip lines, action type, counter-rotation, separation |
| C Faults | `analysis/faults.py` | 10 faults, severity, technique score |
| Biomechanics | `analysis/biomech.py` | 33 measurements, curves, kinetic chain |
| D Injury | `analysis/injury.py` | weighted rule model, drivers |
| E Fatigue | `analysis/fatigue.py` | drift from baseline deliveries, ACWR |
| F Ball | `analysis/delivery.py`, `analysis/delivery_type.py` | speed, length, line, pitch map, pace/spin |
| G Compare | `analysis/compare.py`, `analysis/session_compare.py`, `analysis/bowler_id.py` | DTW, consistency, session comparison, bowler ID |
| Rules | `rules.py` | Law/regulation rules with outcomes and evidence |
| H Coach | `coach/drills.py`, `coach/llm.py`, `coach/prompts.py` | drills, Ollama report and chat, template fallback |
| I Render | `render/` | overlay, keyframes, clipping, release clip, PDF and appendix |
| J Image | `image_mode.py` | single-photo posture checks |

The reference actions in `data/reference/` are synthetic ("Reference: textbook side-on" and so
on). None is named after a real player.

---

## API

All endpoints are on `http://127.0.0.1:8000`.

| Area | Endpoints |
|---|---|
| Health and models | `GET /health`, `GET /models`, `GET /evaluation`, `GET /llm/models` |
| Sessions | `POST /sessions` (upload), `GET /sessions`, `GET/DELETE /sessions/{id}`, `GET /sessions/{id}/events` (SSE), `POST /sessions/{id}/cancel`, `POST /sessions/{id}/settings`, `POST /sessions/{id}/calibration`, `GET /sessions/{id}/people`, `POST /sessions/{id}/bowler`, `POST /sessions/{id}/standard`, `GET /sessions/{id}/video`, `GET /sessions/{id}/report.pdf`, `GET /sessions/{id}/reel.mp4` |
| Coach | `GET/POST /sessions/{id}/coach`, `GET /drills` |
| Deliveries | `GET /deliveries/{id}`, `POST /deliveries/{id}/release`, `PUT/DELETE /deliveries/{id}/manual-elbow`, `GET/PUT /deliveries/{id}/annotations`, `GET /deliveries/{id}/clip`, `GET /deliveries/{id}/poster.png` |
| Bowlers | `GET/POST /bowlers`, `GET /bowlers/{id}/workload`, `GET /bowlers/{id}/progress`, `GET/PUT /bowlers/{id}/goals`, `GET/POST/PUT /bowlers/{id}/plan` |
| Other | `GET /compare`, `GET /references`, `POST /analyze/image`, `GET /files/{path}` (Range), `GET/PUT /settings`, `DELETE /data` (needs `{"confirm": "DELETE"}`) |

---

## Data and storage

| Table | Holds |
|---|---|
| `bowlers` | name, height, bowling arm, bowling type |
| `sessions` | bowler, video path, fps, view, status, error, calibration |
| `jobs` | queue for the worker: status, attempts, lock, last error |
| `deliveries` | phases, action type, speed, length, line, pitch point, scores, legality |
| `delivery_metrics` | angle series |
| `faults` | code, severity, value, threshold, frames |
| `session_summaries` | consistency, fatigue, workload, comparison, coach report, PDF, overlay |
| `coach_messages` | coach chat history |

Files: uploads in `data/storage/raw/<uuid>.<ext>` (uploaded names are never used as paths),
results in `data/storage/outputs/`. Configuration: `config/default.yaml`; settings-page
overrides in `data/settings.json`.

---

## Models

| Model | Use | Source |
|---|---|---|
| YOLO11n / YOLO11x | people and ball | Ultralytics weights |
| RTMPose-m / RTMPose-x (Halpe-26) | 2D pose | rtmlib ONNX |
| MediaPipe Pose Landmarker | fallback pose | Google |
| MotionBERT-lite | optional 3D lift (off: 2D measured better) | ONNX export |
| Phase BiLSTM (`phase_model.pt`) | release frame | trained on 279 labelled real releases |
| Bowler selector (`bowler_selector.json`) | pick the bowler | logistic regression on labelled match video |
| Pace/spin BiGRU (`delivery_type_seq.pt`) | delivery type | trained on labelled match video |
| Legality check (`legality_check.json`) | research only, not used for verdicts | logistic regression on the 36 labelled clips |

`scripts/download_models.py` fetches the public weights once into `models/`; the small trained
models are in the repository.

---

## Development and testing

```bash
python scripts/setup.py --dev
ml/.venv/Scripts/python scripts/check.py     # or: make check
```

`check.py` runs the local-only URL check, ruff, black, mypy (strict), pytest with coverage
(about 470 tests, 95% line coverage of `bowlsense`), and the web checks: ESLint + Prettier,
`next build`, Vitest and a Playwright smoke test.

Tests need neither the internet nor real videos: a synthetic skeleton generator
(`ml/synth/skeleton_gen.py`) produces bowlers with controllable elbow extension, stride,
counter-rotation, knee collapse, frame rate, view, arm, noise and dropout, and their exact
ground truth. Put real clips in `ml/tests/data/real/` to run the optional real-video test.

Re-measure legality on labelled clips:

```bash
cd ml
.venv/Scripts/python -m bowlsense.cli analyze <clip>.mp4 --out <outputs>/<clip> --allow-low-fps --no-llm   # per clip
.venv/Scripts/python -m train.eval_legality_labelled <outputs> <labels.csv|.ods> --write-eval ../data/eval/legality_labelled.json
.venv/Scripts/python -m train.eval_suite
```

---

## Project layout

```
bowlersense/
├── run.py                  one-command launcher (API + worker + web, Ollama check)
├── config/default.yaml     every threshold, weight and model name
├── scripts/                setup, model download, evaluation, checks
├── ml/
│   ├── bowlsense/          the Python package (pipeline, analysis, API, worker, CLI)
│   ├── synth/              synthetic skeleton generator
│   ├── train/              training and evaluation scripts
│   └── tests/              pytest suite
├── web/                    Next.js app (pages in app/, components/, generated lib/types.ts)
├── data/                   database, storage, reference actions, evaluation outputs
├── models/                 model weights
├── docs/                   project details document
└── presentation/           class deck, slides and build scripts
```

---

## Limitations

- 2D video gives approximate joint angles; out-of-plane motion is foreshortened. The legality
  check is screening, not the ICC 3D test. From in front or behind, part of an elbow bend can be
  hidden, so results lean towards legal; side-on 120+ fps footage is the most accurate.
- On the 36 labelled clips, 2 illegal actions read 14.0° (just under the limit) and 1 legal
  action read over it.
- Speed, length and line need a crease calibration and a camera that sees the ball's flight;
  without them BowlSense reports nothing rather than a guess.
- The bowler selector is right 88.2% of the time on held-out videos. If it picks the wrong
  person, use "Wrong person? Pick the bowler" on the session page.
- Auto-detected slow-motion factors are approximate; set the factor on upload when known.
- Pose labels can swap left/right in profile; correct the bowling arm on the session page.
- Pace/spin classification is about 63% accurate; treat it as indicative.
- CPU-only pose estimation takes a few minutes for a long clip.
- Injury risk is a screening heuristic, not a diagnosis.
