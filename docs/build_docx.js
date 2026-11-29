// Run from a folder with the docx npm package installed (npm install docx@9): node docs/build_docx.js
// Builds docs/BowlSense_Project_Details.docx from docs/figures and the project facts.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, ImageRun, Table, TableRow,
  TableCell, WidthType, ShadingType, BorderStyle, LevelFormat, TableOfContents, PageBreak,
  Footer, Header, PageNumber, TabStopType,
} = require("docx");

const ROOT = "C:/dev/bowlersense";
const FIG = path.join(ROOT, "docs", "figures");
const OUT = path.join(ROOT, "docs", "BowlSense_Project_Details.docx");
const W = 9026; // A4 content width in DXA with 1" margins
const INK = "14302A", LIME = "7FB800", GREY = "5F6B66", LIGHT = "E8F0EC";

// ---------- helpers ----------
const runs = (text) => {
  // **bold** and `code` inline markup
  const out = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun(text.slice(last, m.index)));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true }));
    else out.push(new TextRun({ text: t.slice(1, -1), font: "Consolas", size: 20, color: INK }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun(text.slice(last)));
  return out;
};
const P = (text, opts = {}) => new Paragraph({ children: runs(text), spacing: { after: 120 }, ...opts });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)], pageBreakBefore: true });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] });
const B = (t, level = 0) => new Paragraph({ numbering: { reference: "bullets", level }, children: runs(t), spacing: { after: 60 } });
const N = (t) => new Paragraph({ numbering: { reference: "steps", level: 0 }, children: runs(t), spacing: { after: 60 } });
const Code = (t) => new Paragraph({
  children: [new TextRun({ text: t, font: "Consolas", size: 18, color: INK })],
  shading: { type: ShadingType.CLEAR, fill: "F3F5F4", color: "auto" }, spacing: { after: 60 },
});
const Caption = (t) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { after: 240 },
  children: [new TextRun({ text: t, italics: true, size: 18, color: GREY })],
});
function Img(file, widthPx, caption) {
  const p = path.join(FIG, file);
  const data = fs.readFileSync(p);
  const type = file.endsWith(".jpg") ? "jpg" : "png";
  // read PNG/JPG size
  let w, h;
  if (type === "png") { w = data.readUInt32BE(16); h = data.readUInt32BE(20); }
  else {
    let i = 2;
    while (i < data.length) {
      const marker = data[i + 1], len = data.readUInt16BE(i + 2);
      if (marker >= 0xc0 && marker <= 0xc3) { h = data.readUInt16BE(i + 5); w = data.readUInt16BE(i + 7); break; }
      i += 2 + len;
    }
  }
  const height = Math.round((widthPx * h) / w);
  const out = [new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 },
    children: [new ImageRun({ type, data, transformation: { width: widthPx, height },
      altText: { title: caption || file, description: caption || file, name: file } })],
  })];
  if (caption) out.push(Caption(caption));
  return out;
}
const border = { style: BorderStyle.SINGLE, size: 4, color: "B9C4BF" };
const borders = { top: border, bottom: border, left: border, right: border };
function T(headers, rows, widths) {
  const total = widths.reduce((a, b) => a + b, 0);
  const scale = W / total;
  const ws = widths.map((x) => Math.floor(x * scale));
  ws[ws.length - 1] += W - ws.reduce((a, b) => a + b, 0);
  const cell = (text, i, head) => new TableCell({
    borders, width: { size: ws[i], type: WidthType.DXA },
    shading: head ? { type: ShadingType.CLEAR, fill: INK, color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ children: head
      ? [new TextRun({ text, bold: true, color: "FFFFFF", size: 19 })]
      : runs(text).map((r) => r), spacing: { after: 0 } })],
  });
  return new Table({
    width: { size: W, type: WidthType.DXA }, columnWidths: ws,
    rows: [
      new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, i, true)) }),
      ...rows.map((r) => new TableRow({ children: r.map((c, i) => cell(String(c), i, false)) })),
    ],
  });
}
const gap = () => new Paragraph({ children: [], spacing: { after: 120 } });

// ---------- content ----------
const c = [];

// Title page
c.push(
  new Paragraph({ spacing: { before: 2400, after: 200 }, alignment: AlignmentType.LEFT,
    children: [new TextRun({ text: "UNIVERSITY AI COURSE PROJECT", bold: true, color: LIME, size: 22 })] }),
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("BowlSense")] }),
  new Paragraph({ spacing: { after: 400 }, children: [new TextRun({
    text: "AI analysis of cricket bowling actions from video — complete project details",
    size: 32, color: INK })] }),
  P("This document describes every part of BowlSense: what it does, how the pipeline and each analysis module work, the machine-learning models, the web application, the API, the database, the configuration, how accuracy was measured and what the results are, how the project was built and tested, and its limitations."),
  P("**Status:** all 16 build phases complete; legality check restored with the net-extension procedure (29 Nov 2026)."),
  P("**Repository:** github.com/mdmahi1212/bowlersense"),
  P("**Runs:** 100% locally — Python 3.11 (FastAPI, PyTorch, ONNX Runtime) and Next.js, SQLite, optional Ollama."),
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Contents")] }),
  new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  P("(In Word, right-click the table and choose Update Field to fill in page numbers.)"),
);

// 1 Introduction
c.push(H1("1. Introduction"));
c.push(H2("1.1 The problem"));
c.push(P("Fast bowlers are judged on two things a coach cannot see reliably with the naked eye: whether the bowling arm straightens illegally (the ICC allows at most 15° of elbow extension between the arm reaching horizontal and ball release), and whether the action contains technique faults that cost pace or cause injury. The official legality test needs a biomechanics lab with 3D motion capture. Most players and coaches only have a phone."));
c.push(H2("1.2 The goal"));
c.push(P("BowlSense turns an ordinary video of a bowler into a full action analysis on a student laptop: skeleton tracking, the key moments of each delivery, a Legal / Illegal screening verdict, technique faults with drills, injury-risk screening, ball speed, length and line, fatigue and workload, comparison with reference actions, and a coaching report — shown in a local web dashboard and a PDF."));
c.push(H2("1.3 Design principles"));
[
  "**100% local.** No cloud services, hosted APIs, accounts or telemetry. Database = a SQLite file; files = the local `data/storage/` folder; the AI coach = a local LLM through Ollama with a template fallback.",
  "**Offline after setup.** Model weights download once. `BOWLSENSE_OFFLINE=1` makes every non-localhost network call fail, and the test suite runs the full pipeline in that mode.",
  "**Measured, not claimed.** Every accuracy number comes from labelled real footage or from synthetic bowlers whose answers are known exactly.",
  "**Fail loudly, never fake.** Custom errors with actionable messages; a measurement that is not possible is reported as \"not measured\", never as zero.",
  "**Configurable.** Every threshold, weight and model name lives in `config/default.yaml`.",
  "**Both arms.** Left-arm bowlers are detected automatically and mirrored; every test runs for both arms.",
].forEach((t) => c.push(B(t)));
c.push(P("**Disclaimers:** the legality check is 2D video screening, not the ICC 3D test. Injury risk is a transparent rule-based screening estimate, not a trained medical model and not medical advice."));

// 2 At a glance
c.push(H1("2. The system at a glance"));
c.push(P("Input: a video (mp4/mov/avi, any frame rate; 120 fps or more is best) or a single photo. Output: everything below, per delivery and per session."));
c.push(T(["Area", "What BowlSense produces"], [
  ["Legality", "Legal / Illegal per delivery from net elbow extension vs 15°, confidence, evidence frames, measurement margin; manual verification by clicking joints"],
  ["No-ball", "Front-foot no-ball check against the popping crease (possible / not detectable without calibration)"],
  ["Technique", "10 faults with severity 0–100, a technique score, drills for each fault"],
  ["Biomechanics", "33 measurements at back-foot contact, front-foot contact and release; joint angle and angular-velocity curves; kinetic chain timing"],
  ["Alignment", "Action type (side-on, front-on, semi-open, mixed), shoulder counter-rotation, hip–shoulder separation"],
  ["Injury risk", "Lumbar, knee, shoulder, side-strain and fatigue components, overall score and band, top drivers, body risk map"],
  ["Ball", "Kalman-tracked ball, speed (km/h), bounce point, length and line zones, pitch map (needs a 4-click crease calibration)"],
  ["Session", "Consistency, release consistency, fatigue drift and alerts, workload ACWR, spell limits"],
  ["Comparison", "DTW similarity to reference actions, per-joint deviation, session vs session, standard action"],
  ["Coach", "Plain-language report and chat from a local LLM or the template"],
  ["Outputs", "Skeleton overlay video, keyframes, charts, slow-motion release clip, highlight reel, poster, PDF, result.json"],
], [1.3, 4.7]));

// 3 Architecture
c.push(H1("3. Architecture"));
c.push(...Img("architecture.png", 600, "Figure 1. Runtime architecture: browser, API, worker, database, file storage, models and the optional local LLM — all on 127.0.0.1."));
c.push(H2("3.1 Components"));
c.push(T(["Component", "Technology", "Role"], [
  ["Web app", "Next.js (App Router), TypeScript, Tailwind CSS, Recharts", "Upload, live progress, dashboards, analysis studio, compare, bowlers, evaluation, settings"],
  ["API", "FastAPI + Uvicorn on 127.0.0.1:8000", "REST endpoints, Server-Sent Events for live status, file serving with HTTP Range"],
  ["Worker", "Separate Python process", "Polls the jobs table every 2 s, claims a job atomically, runs the pipeline, reports progress, retries twice"],
  ["Pipeline", "OpenCV, Ultralytics YOLO11, rtmlib (RTMPose), MediaPipe, NumPy, SciPy, PyTorch", "Video → skeleton → deliveries → analysis → outputs"],
  ["Database", "SQLite + SQLAlchemy 2 + Alembic, WAL mode, foreign keys", "Bowlers, sessions, jobs, deliveries, metrics, faults, summaries, coach messages"],
  ["Storage", "Local folders `data/storage/raw` and `outputs`", "Uploads saved as <uuid>.<ext>; overlays, keyframes, PDFs"],
  ["Coach LLM", "Ollama on localhost:11434 (llama3.1:8b or qwen2.5:3b)", "Coaching report and chat; template fallback when not running"],
  ["Launcher", "`run.py`", "Migrates the DB, checks models and Ollama, starts API + worker + web, picks free ports, opens the browser"],
], [1.2, 2.4, 3.4]));
c.push(H2("3.2 How a job flows"));
[
  "The browser uploads the video with an XHR progress bar to `POST /sessions`; the API streams it to disk in chunks (max 500 MB) and creates a session and a job.",
  "The worker claims the job inside a `BEGIN IMMEDIATE` transaction, so two workers can never take the same job.",
  "While the pipeline runs, the worker writes the current stage and percentage; the API streams them to the browser over SSE (`/sessions/{id}/events`), with 2-second polling as a fallback.",
  "Results are written to the database and to `data/storage/outputs`; the dashboard loads them when the status becomes done.",
  "On failure the traceback is stored in `last_error` and the job is retried up to two times; input errors (bad file, no bowler) are not retried.",
].forEach((t) => c.push(N(t)));

// 4 Pipeline
c.push(H1("4. The processing pipeline"));
c.push(...Img("pipeline.png", 600, "Figure 2. The analysis pipeline from video to outputs (`ml/bowlsense/pipeline.py`)."));
const stages = [
  ["Quality check", "`io/quality.py`, `io/slowmo.py`", "Frame rate (hard minimum 60 fps unless allowed; warning below 120), resolution (< 720p warns), how often the bowler is visible (< 70% warns), mean keypoint confidence (< 0.5 warns). Slow-motion factor from phone metadata (`com.android.capture.fps`), the user, or the peak rotation speed of the bowling arm."],
  ["Person detection", "`detect/person.py`", "YOLO11 finds people; ByteTrack links them over time. Broken tracks are stitched (same place and size within 1 s, joined at release), identity swaps are split by torso clothing colour."],
  ["Bowler selection", "`detect/selector.py`, `detect/action.py`", "A logistic-regression selector trained on labelled match video scores each track (motion, speed, size, coverage, position, relative to others). A check that the chosen person really bowls (wrist above the shoulders) switches person on panning cameras. The user can override on the session page."],
  ["Pose", "`pose/rtm.py`, `pose/mediapipe_backend.py`", "RTMPose (ONNX Runtime through rtmlib) on the bowler's crop with 20% padding, mapped back to full-frame coordinates and to 21 named keypoints (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles, heels, toes). MediaPipe is the fallback. The accurate GPU profile uses RTMPose-x with a flip test."],
  ["Cleaning", "`pose/smoothing.py`", "Keypoints with confidence < 0.3 are dropped; gaps ≤ 5 frames are linearly interpolated; then Savitzky–Golay smoothing (window ≈ fps/10, order 2). Longer gaps stay empty."],
  ["Body", "`geometry/body.py`", "Standing height in pixels (ankle-to-nose in the run-up × 1.07, or body segments when there is no run-up) so distances are % of height. Bowling arm from peak wrist speed or the elbow at the learned release; left-arm bowlers are mirrored."],
  ["3D lift (optional)", "`pose/lift3d.py`", "MotionBERT-lite lifts the 2D skeleton to 3D behind a feature flag. Off by default: on 275 real releases the 2D elbow measured better."],
  ["Deliveries", "`render/clipping.py`", "Each release in a long video becomes one delivery from 2.5 s before to 1.5 s after release."],
  ["Phases", "`phases/`", "Run-up start, bound, back-foot contact (BFC), front-foot contact (FFC), arm-horizontal, release, follow-through end (Section 5)."],
  ["Per-delivery modules", "`analysis/`", "Legality and no-ball, alignment, faults, biomechanics, injury, ball and delivery type (Sections 6–7)."],
  ["Rules engine", "`rules.py`", "Turns measurements into outcomes for each Law/regulation with evidence frames and timestamps."],
  ["Session modules", "`analysis/fatigue.py`, `compare.py`, `bowler_id.py`", "Consistency, fatigue drift, acute:chronic workload, DTW similarity, bowler identification."],
  ["Rendering", "`render/`", "Overlay video (H.264, re-muxed with ffmpeg faststart so browsers play it), keyframes, charts, release clip, reel, poster, PDF."],
  ["Coach", "`coach/`", "Drills per fault; local Ollama report and chat with only the JSON metrics; template fallback."],
];
c.push(T(["Stage", "Code", "What happens"], stages, [1.3, 1.6, 4.4]));

// 5 Phases
c.push(H1("5. Delivery phases"));
c.push(...Img("phases.png", 600, "Figure 3. The seven phase events of one delivery; the ICC legality window runs from arm-horizontal to release."));
c.push(T(["Event", "How it is found"], [
  ["Release", "A BiLSTM trained on 279 labelled real releases (run at its 30 fps training rate) finds the neighbourhood; rules refine it to the peak bowling-wrist speed with the wrist above the shoulder; when the ball is visible, the frame it leaves the hand wins."],
  ["Arm-horizontal", "The last frame before release where the upper arm (shoulder → elbow) rises through horizontal."],
  ["Front-foot contact (FFC)", "The front ankle's vertical velocity goes from downward to about zero and stays there ≥ 3 frames, searching back from release (up to 0.4 s)."],
  ["Back-foot contact (BFC)", "The same test on the back ankle, searching back from FFC (up to 0.35 s)."],
  ["Bound", "The highest jump point (minimum hip height) between the run-up and BFC."],
  ["Run-up start", "The first frame where hip horizontal speed exceeds 20% of its peak."],
  ["Follow-through end", "After release, where hip speed drops below 15% of its peak (or the end of the clip)."],
], [1.6, 5.4]));
c.push(P("The events must be in order (run-up < bound < BFC < FFC < arm-horizontal < release < follow-through). If not, the confidence is lowered, the failed constraint is logged and the best guess is still returned. On synthetic bowlers the mean errors are 0.79 frames (BFC), 1.38 (FFC), 0.25 (arm-horizontal) and 2.38 (release); with 10% keypoint dropout, 1.09 frames."));

// 6 Legality
c.push(H1("6. The legality check (core feature)"));
c.push(H2("6.1 The rule"));
c.push(P("ICC regulation: the elbow of the bowling arm may straighten by at most **15°** between the moment the upper arm reaches horizontal and the moment the ball is released. Bending more is allowed; only straightening counts. The official test uses 3D motion capture; BowlSense screens from 2D video."));
c.push(H2("6.2 The net-extension procedure"));
c.push(...Img("legality_flow.png", 600, "Figure 4. How each delivery is judged (`analysis/net_extension.py`, ported from the bowlsense-main project)."));
c.push(Code("net extension = elbow angle at release − most-bent elbow angle in [arm-horizontal, release]"));
c.push(Code("Illegal if net extension > 15°, otherwise Legal"));
c.push(H3("Step by step"));
[
  "**Arm keypoints** (shoulder, elbow, wrist) come from the gap-filled, unsmoothed track and are smoothed with a cubic Savitzky–Golay filter over 0.1 s. A cubic keeps the straightening peak at release; a quadratic read about 3° low at 240 fps.",
  "**Elbow angle** per frame = the angle at the elbow between upper arm and forearm (180° = straight), with a clipped arccos so it never returns NaN.",
  "**Arm-horizontal** is searched over 0.7 s before release: the last frame where the upper arm rises through 80° from hanging down. Using the last crossing means the gather swing, where a bent elbow is normal, never counts. If none is found the window starts 0.2 s before release and a note says so.",
  "**Trust tiers.** A frame is usable when the keypoint confidence and the on-screen arm-segment lengths (against body proportions: upper arm 0.186 × height, forearm 0.146 × height) are plausible. The high tier is strictest; if it leaves fewer than 3 usable frames the medium tier is tried, then the low tier, which only removes gross landmark errors. The procedure relaxes instead of refusing.",
  "**Release reading.** Below 60 fps the real release lies between two frames and the detector usually picks the earlier, cutting off the final straightening, so the frame after it is read. At 60 fps and above, the straightest usable frame within 10 ms after the detected release is read (an estimated release is good to about ±10 ms).",
  "**Net extension** = the angle at release minus the most-bent angle in the window; never negative.",
  "**Confidence** comes from the frame rate (high needs 200 fps and clean keypoints; medium 120 fps), the tier used, and screening problems (below 60 fps, not side-on, phases out of order, implausible value). Low confidence never hides the verdict; it explains it.",
  "**Measurement margin** shown with the verdict: ±5° side-on, ±8° from front or behind, +3° if arm confidence < 0.7, +3° below 100 fps.",
  "**Manual verification.** On the delivery page the user can click shoulder, elbow and wrist on key frames; a hand measurement overrides the automatic one.",
].forEach((t) => c.push(B(t)));
c.push(H2("6.3 Outcomes"));
c.push(T(["Outcome", "When"], [
  ["Legal", "Net extension ≤ 15°"],
  ["Illegal", "Net extension > 15°"],
  ["Can't measure", "No usable elbow angle around release in any tier (arm hidden)"],
], [1.5, 5.5]));
c.push(P("Every verdict states the angles (most bent and at release), the margin, the frames and any reasons for low confidence, and always carries the note \"2D video screening only. The official ICC test uses 3D motion capture.\""));
c.push(H2("6.4 Why this procedure — measured on real clips"));
c.push(P("Five approaches were run on the same **36 expert-labelled real clips** (Illegal Bowling Action Detection dataset: 15 illegal, 21 legal; 30 fps phone video from the side, front and behind)."));
c.push(...Img("legality_versions.png", 560, "Figure 5. Correct verdicts and illegal actions caught by each version."));
c.push(T(["Version", "Correct", "Illegal caught", "Legal wrongly flagged", "Note"], [
  ["**Current: net-extension**", "**33/36 (91.7%)**", "**13/15**", "**1/21**", "ICC-correct; decides every clip"],
  ["bowlsense-main (reference project)", "33/36", "14/15", "2/21", "its own saved results"],
  ["Before the projects were merged (22 Nov)", "28/36", "7/15", "0/21", "smoothed polynomial fit; missed half the throws"],
  ["Hybrid angle + learned check", "28/36", "9/15", "2/21", "learned check judged weak footage"],
  ["28 Nov version", "0 decided", "0/15", "0/21", "every clip \"Inconclusive\""],
  ["Two-frame check (Illegal-Bowling repo)", "34/36", "14/15", "1/21", "not ICC-correct: counts bending too"],
], [2.4, 1.1, 1.0, 1.2, 1.9]));
c.push(...Img("legality_cm_real.png", 300, "Figure 6. Confusion matrix on the 36 real clips."));
c.push(...Img("legality_per_clip.png", 600, "Figure 7. Net extension per clip against the 15° limit. Faded bars are wrong verdicts: clips 31 and 32 (illegal, read 14.0°) and clip 9 (legal, read 46°)."));
c.push(P("Caveat: the 30 fps late-release rule was chosen on these same 36 clips (it raised illegal actions caught from 11/15 to 13/15), so 91.7% is optimistic for bowlers the system has not seen. On synthetic bowlers with known extension (0–30°, both arms, 120/240 fps, 2 px noise, plus front-on views) the verdict is right 92.7% of the time (82 bowlers, all decided) and the extension is measured with a mean error of 2.6–3.0°."));
c.push(H2("6.5 Example: a real illegal delivery"));
c.push(...Img("real_overlay_release.jpg", 580, "Figure 8. Overlay at release for clip 17 (labelled illegal): skeleton, live elbow and front-knee angles, phase banner and the red tint of a flagged legality window."));
c.push(...Img("real_angles.png", 470, "Figure 9. Elbow, front-knee and trunk angles over time for the same delivery, with the phase events marked."));

// 7 Other modules
c.push(H1("7. The other analysis modules"));
c.push(H2("7.1 Front-foot no-ball"));
c.push(P("At front-foot contact, the front heel (or toe if the heel is hidden) must be behind the popping crease. With a calibrated crease the answer is decisive; without one, white crease pixels are searched near the foot (bright, unsaturated, receding steeply from a side-on camera) and the result is \"possible no-ball\" or \"not detectable\"."));
c.push(H2("7.2 Alignment (module B)"));
[
  "Shoulder-line and hip-line angles (most meaningful from a front view).",
  "Action type at BFC: side-on (both closed), front-on (both open), semi-open (in between, matching) or mixed (|shoulder − hip| > 30°).",
  "Shoulder counter-rotation from BFC to the minimum before FFC, flagged above 30°.",
  "Hip–shoulder separation at FFC. From a side-on camera only measurable values are reported; the rest say \"needs front view\".",
].forEach((t) => c.push(B(t)));
c.push(H2("7.3 Technique faults (module C)"));
c.push(P("Each fault returns a severity 0–100 that ramps linearly from its threshold to its full point; `technique score = 100 − weighted mean severity`."));
c.push(T(["Code", "Rule (default threshold)", "View", "Weight"], [
  ["KNEE_COLLAPSE", "Front-knee flexion increase FFC → release > 20°", "side", "1.5"],
  ["OVERSTRIDE", "Stride at FFC > 90% of height", "side", "1"],
  ["UNDERSTRIDE", "Stride < 65% of height", "side", "1"],
  ["HEAD_FALL", "Head offset from front foot at release > 15% of height", "front", "1"],
  ["LATERAL_FLEXION", "Trunk side-bend at release > 30°", "front", "1.5"],
  ["WEAK_FRONT_ARM", "Non-bowling wrist below shoulder height at FFC", "side", "0.7"],
  ["RUNUP_DECEL", "Hip speed drops > 15% from peak in the final strides", "side", "0.7"],
  ["LOW_RELEASE", "Release height < 115% of standing height", "side", "0.7"],
  ["CHAIN_ORDER", "Peak angular velocity not pelvis → trunk → arm", "side", "1"],
  ["SHORT_FOLLOW", "Hip travel after release < 40% of stride", "side", "0.5"],
], [1.6, 3.6, 0.7, 0.7]));
c.push(P("Each fault has 2–3 drills (name, description, reps) in `coach/drills.py`. On synthetic bowlers the ten faults are detected correctly 93.6% of the time (pooled)."));
c.push(H2("7.4 Biomechanics"));
c.push(P("`analysis/biomech.py` reports 33 measurements at BFC, FFC and release (joint angles, segment angles, stride, release height, speeds, timing and the kinetic chain), each tagged with the camera view it needs, plus angle and angular-velocity curves for five joints, centre of mass and arm path."));
c.push(H2("7.5 Injury risk (module D)"));
c.push(P("A transparent weighted rule model — not a trained medical model. Each driver scores 0–100 linearly between a low and a high bound; a component is the mean of its drivers; the overall score is the weighted sum."));
c.push(T(["Component", "Drivers (0 → 100 between bounds)", "Weight"], [
  ["Lumbar", "Counter-rotation 10°→40°, mixed action (→ 100), lateral flexion 15°→40°", "0.40"],
  ["Knee", "Knee collapse 0°→40°, stride 85%→110% of height", "0.20"],
  ["Shoulder", "Arm slot 20°→60° from vertical, arm angular velocity 1,500→3,000°/s", "0.15"],
  ["Side strain", "Lateral flexion + trunk rotation speed 400→1,000°/s", "0.15"],
  ["Fatigue modifier", "Session fatigue index 0→100", "0.10"],
], [1.4, 4.6, 0.8]));
c.push(P("Bands: < 35 low, 35–65 medium, > 65 high, always shown with text, never colour alone. The top three drivers are given in plain words, and a body risk map is drawn on the real release frame. A component whose inputs cannot be measured is reported as \"not measured\" instead of aborting."));
c.push(H2("7.6 Fatigue and workload (module E)"));
[
  "Baseline = the mean of deliveries 1–6. Each later delivery's change in run-up speed, release height, peak wrist speed and technique score feeds a fatigue index (0–100; weights 0.3 / 0.2 / 0.3 / 0.2).",
  "Alert when the index exceeds 40 or the fault count rises by 2 or more against the baseline.",
  "Workload: balls per session stored per bowler; acute (7-day) ÷ chronic (28-day rolling average) ratio, flagged above 1.5, shown with the 0.8–1.3 safe band; spell limits by age.",
].forEach((t) => c.push(B(t)));
c.push(H2("7.7 Ball, speed, length and line (module F)"));
[
  "YOLO `sports ball` detections at low confidence near the bowling hand at release, then forward in time; a Kalman filter (constant velocity + gravity) links them and bridges up to 4 missed frames.",
  "Pitch calibration: the user clicks the four crease corners once (or white crease lines are detected); a homography maps the image to a top-down pitch in metres using the 20.12 m × 3.05 m geometry.",
  "Speed = distance between projected ball positions over the first 5–10 frames after release ÷ time × 3.6. Without calibration the speed is `None`, never a guess; a rough side-view estimate is clearly labelled.",
  "Length zones from the batter's stumps: yorker < 2 m, full 2–6, good 6–8, short 8–10, bouncer > 10. Line bands relative to middle stump. All deliveries form the pitch map.",
  "Pace vs spin from a BiGRU sequence classifier (63% on held-out real deliveries — indicative only).",
].forEach((t) => c.push(B(t)));
c.push(H2("7.8 Comparison and consistency (module G)"));
[
  "Per-frame feature vector of normalised joint angles (elbow, knee, shoulder, trunk, hip–shoulder separation), time-normalised from BFC to follow-through.",
  "DTW (tslearn) against each reference action; similarity = 100 × exp(−distance / scale); per-joint deviation bars; a synced ghost skeleton.",
  "Consistency score = 100 − normalised spread of the key metrics across deliveries.",
  "Bowler ID: a small sequence classifier, trained only when at least 3 bowlers have 20+ deliveries each; otherwise \"insufficient data\".",
  "Reference actions are synthetic (\"Reference: textbook side-on\" and so on); none is named after a real player.",
].forEach((t) => c.push(B(t)));
c.push(H2("7.9 Rules engine"));
c.push(P("`rules.py` makes each Law/regulation a separate configurable rule: throwing (elbow extension), front-foot no-ball, wide and short-pitched count. Each returns LEGAL, ILLEGAL, POSSIBLE_VIOLATION or NOT_DETECTABLE with the measurement, threshold, confidence, reliability (verified / estimated), reason, evidence sentences, frames and timestamps. The rule set and Law edition come from the config so editions are never mixed."));
c.push(H2("7.10 Coach (module H)"));
c.push(P("Only the JSON metrics (never video or images) are sent to the local Ollama server (`POST localhost:11434/api/chat`, model from the config). The system prompt asks for a friendly, concrete coach that cites the numbers, prioritises the top three issues, gives no medical diagnosis and stays under 250 words. The model list is checked first (`/api/tags`); timeout 120 s, one retry. On any failure — or with Ollama stopped — the template report is used: intro, top three faults with their numbers, drills, risk summary and disclaimers. The chat keeps the session metrics as context."));
c.push(H2("7.11 Image mode (module J)"));
c.push(P("A single photo goes through pose estimation and the checks that work on one frame: front-knee angle, trunk flexion, head position and arm slot, at the phase the user picks (BFC, FFC, release or auto)."));

// 8 Outputs
c.push(H1("8. Rendering and outputs"));
c.push(P("Keyframes are saved at back-foot contact, front-foot contact, arm-horizontal, release and the end of the follow-through:"));
for (const [f, cap] of [["real_kf_03_bfc.jpg", "Back-foot contact"], ["real_kf_04_ffc.jpg", "Front-foot contact"], ["real_kf_05_arm_horizontal.jpg", "Arm-horizontal (start of the ICC window)"], ["real_kf_06_release.jpg", "Release"], ["real_kf_07_follow_through_end.jpg", "Follow-through end"]]) {
  c.push(...Img(f, 420, `Figure. ${cap} — clip 17 of the labelled dataset.`));
}
c.push(T(["Output", "Details"], [
  ["Overlay video", "Skeleton lines, joint dots coloured by confidence, live elbow and front-knee angles, phase banner, red tint inside a flagged legality window; H.264 MP4 re-muxed with ffmpeg (veryfast, +faststart) so browsers can seek"],
  ["Keyframes", "PNGs at BFC, FFC, arm-horizontal, release, follow-through end"],
  ["Charts", "Elbow, front-knee and trunk angles over time with the phase markers and the 15° band"],
  ["Release clip", "Slow-motion release clip (MP4 or GIF) cropped to the bowler"],
  ["Reel and poster", "Session highlight reel; per-delivery poster image; contact sheet"],
  ["PDF report", "Summary (scores, risk band, legality), fault table, keyframe strip, charts, coach report, disclaimers, appendix"],
  ["result.json", "The full SessionResult (pydantic schema) for any other tool"],
], [1.5, 5.5]));

// 9 Models
c.push(H1("9. Machine-learning models and data"));
c.push(T(["Model", "Type", "Used for", "Trained on / source"], [
  ["YOLO11n / YOLO11x", "CNN detector", "People and ball", "Ultralytics pretrained weights"],
  ["RTMPose-m / RTMPose-x (Halpe-26)", "Top-down pose (ONNX)", "2D skeleton", "rtmlib pretrained"],
  ["MediaPipe Pose Landmarker", "Pose", "Fallback backend", "Google pretrained"],
  ["MotionBERT-lite", "Transformer", "Optional 3D lift (off)", "Pretrained, ONNX export"],
  ["Phase model", "BiLSTM", "Release frame", "279 labelled releases in 40 match videos (18 train / 8 test / 14 challenge, split by video)"],
  ["Bowler selector", "Logistic regression (JSON weights)", "Pick the bowler", "Labelled bowler boxes in the same videos"],
  ["Delivery type", "BiGRU", "Pace vs spin", "Same dataset"],
  ["Legality check", "Logistic regression", "Research only, not used for verdicts", "The 36 labelled legality clips (72% leave-one-out)"],
], [1.8, 1.5, 1.4, 2.3]));
c.push(P("Datasets: a labelled match-footage set (40 videos, 279 releases with bowler boxes) for training and held-out testing; Dataset2 (umpire-labelled no-balls and wides) and the Illegal Bowling Action Detection dataset (36 labelled clips) as independent test sets never used for training. Models load once per process; CUDA is used when present, with a CPU fallback and a log line."));

// 10 Evaluation
c.push(H1("10. Evaluation and results"));
c.push(P("Classification tasks get a confusion matrix, accuracy, balanced accuracy, precision, recall and F1 (per class, macro and weighted) and the majority baseline; measurements get MAE, RMSE, R² and bias (`bowlsense/evaluation.py`, `train/eval_suite.py`, shown on the Model evaluation page). `scripts/evaluate.py` prints the course-report table."));
c.push(T(["Task", "Result", "n", "Data"], [
  ["Legal vs illegal action", "91.7% (13/15 caught, 1/21 flagged)", "36", "real"],
  ["Legal vs illegal action", "92.7%", "82", "synthetic"],
  ["Elbow extension measurement", "MAE 2.6–3.0°", "18–30", "synthetic"],
  ["Release within ±1 frame (learned + rules)", "86.9%", "84", "real"],
  ["Release within ±1 frame (BiLSTM alone)", "75.3% (±5 frames: 96.5%; MAE 43 ms)", "255", "real"],
  ["Release within ±1 frame (rules alone)", "48.2% (MAE 162 ms)", "255", "real"],
  ["Bowler picked correctly", "88.2% (old rule 71.8%; tracker ceiling 95.3%)", "85", "real"],
  ["Bowling arm (elbow at learned release)", "94.0%", "84", "real"],
  ["Camera view", "93.2%", "278", "real"],
  ["Pace vs spin", "63.1%", "84", "real"],
  ["Technique faults, 10 pooled", "93.6%", "156", "synthetic"],
  ["Phase events (BFC / FFC / AH / release)", "0.79 / 1.38 / 0.25 / 2.38 frames", "48", "synthetic"],
  ["Phase events with 10% dropout", "1.09 frames", "192", "synthetic"],
  ["Counter-rotation", "MAE 1.7°", "12", "synthetic"],
  ["Stride length", "MAE 0.5% of height", "12", "synthetic"],
  ["Ball speed (calibrated)", "1.85% mean error", "12", "synthetic"],
], [2.8, 2.6, 0.6, 1.0]));
c.push(H2("10.1 Confusion matrices"));
for (const [f, cap, w] of [
  ["eval_cm_legality_real.png", "Legality on the 36 real labelled clips", 260],
  ["eval_cm_legality_synth.png", "Legality on synthetic bowlers", 260],
  ["eval_cm_arm.png", "Bowling arm on real held-out deliveries", 260],
  ["eval_cm_view.png", "Camera view on real clips", 280],
  ["eval_cm_faults.png", "Technique faults (10 pooled), synthetic", 260],
  ["eval_cm_pacespin.png", "Pace vs spin on real held-out deliveries", 260],
]) c.push(...Img(f, w, `Figure. ${cap}.`));
c.push(...Img("eval_reg_elbow.png", 300, "Figure. Measured vs true elbow extension on synthetic bowlers."));

// 11 Web app
c.push(H1("11. The web application"));
c.push(P("Dark ink-green theme with lime and red accents and locally bundled fonts (Barlow, Barlow Condensed, JetBrains Mono); a grouped sidebar with a collapsible rail; a top bar with breadcrumb and search; a live analysis dock. Every page handles loading, empty and error states; risk colours always come with text."));
c.push(T(["Page", "What it shows"], [
  ["Upload (/)", "Drag-and-drop or batch upload, webcam capture, bowler pick/create, camera view and slow-motion options, recording tips, to-scale filming plan, last-analysis reel"],
  ["Dashboard (/dashboard)", "Overview of recent sessions and outcomes"],
  ["Sessions (/sessions)", "History list with status and verdicts"],
  ["Session (/sessions/[id])", "Live status (SSE), legality per delivery, technique score, injury gauge, consistency, fatigue trend, pitch map, delivery list, coach report and chat, PDF, calibration, pick the bowler"],
  ["Delivery studio (/deliveries/[id])", "Frame-accurate player with live skeleton and overlay toggle, phase timeline, release spotlight, keyframe strip, synced angle charts, faults with jump-to-frame, body risk map, biomechanics, measuring tool, manual elbow verification, set release"],
  ["Delivery vs reference (/deliveries/[id]/vs)", "Side-by-side synced comparison with a ghost skeleton"],
  ["Compare (/compare, /compare/reference)", "Reference actions, per-joint deviation bars"],
  ["Session compare (/sessions/compare)", "Session vs session, what changed"],
  ["Bowlers (/bowlers)", "Profiles, history, workload ACWR chart, progress, goals, drill plan, readiness"],
  ["Team (/team)", "All bowlers at a glance"],
  ["Reports (/reports)", "PDFs and exports"],
  ["Models (/models)", "Installed models, the ones in use, measured run times, measured accuracy"],
  ["Model evaluation (/evaluation)", "Confusion matrices and regression plots, real vs synthetic"],
  ["Settings (/settings)", "Ollama model, pose backend and accuracy profile, GPU, storage usage, delete all data"],
], [2.0, 5.0]));

// 12 API
c.push(H1("12. API reference"));
c.push(P("All endpoints are on http://127.0.0.1:8000. CORS is limited to the local web port. Uploads accept mp4/mov/avi/jpg/png up to 500 MB (others get 415) and are streamed to disk in chunks."));
c.push(T(["Method", "Path", "Purpose"], [
  ["GET", "/health", "Model load status, GPU yes/no"],
  ["POST", "/sessions", "Multipart upload → session + job"],
  ["GET", "/sessions, /sessions/{id}", "List (filter by bowler) / status + SessionResult"],
  ["GET", "/sessions/{id}/events", "SSE stream: status, %, stage"],
  ["DELETE", "/sessions/{id}", "Delete a session and its files"],
  ["POST", "/sessions/{id}/cancel, /settings, /calibration, /bowler, /standard", "Cancel; per-session options; 4 crease points; pick the bowler; set a standard"],
  ["GET", "/sessions/{id}/people, /video, /report.pdf, /reel.mp4", "Tracked people; source video; PDF; highlight reel"],
  ["GET/POST", "/sessions/{id}/coach", "Coach chat history / message → reply"],
  ["GET", "/deliveries/{id}", "Full DeliveryMetrics"],
  ["POST", "/deliveries/{id}/release", "Set the release frame and re-analyse"],
  ["PUT/DELETE", "/deliveries/{id}/manual-elbow", "Hand-measured elbow points"],
  ["GET/PUT", "/deliveries/{id}/annotations", "Measuring-tool annotations"],
  ["GET", "/deliveries/{id}/clip, /poster.png", "Release clip; poster"],
  ["GET/POST", "/bowlers", "List / create bowler profiles"],
  ["GET", "/bowlers/{id}/workload, /progress", "ACWR history; progress over time"],
  ["GET/PUT/POST", "/bowlers/{id}/goals, /plan", "Goals; drill plan"],
  ["GET", "/compare, /references, /drills", "Comparison data; reference actions; drill library"],
  ["POST", "/analyze/image", "Image mode (synchronous)"],
  ["GET", "/models, /evaluation, /llm/models", "Models page; evaluation report; pulled Ollama models"],
  ["GET/PUT", "/settings", "Local settings"],
  ["GET", "/files/{path}", "Outputs only, with HTTP Range; path traversal rejected"],
  ["DELETE", "/data", "Delete all local data (body {\"confirm\": \"DELETE\"})"],
], [1.0, 2.9, 3.1]));
c.push(P("CLI with no web app or database: `python -m bowlsense.cli analyze video.mp4 --out out/ [--allow-low-fps] [--calib calib.json] [--no-llm] [--backend mediapipe] [--bowling-arm left] [--view side] [--slow-motion 4] [--pose-from-json pose.json]` writes result.json, pose.json, overlay.mp4, keyframes, charts and report.pdf."));

// 13 Data
c.push(H1("13. Data and storage"));
c.push(...Img("db_schema.png", 600, "Figure. Database tables and their relations."));
c.push(T(["Table", "Columns"], [
  ["bowlers", "name, height_cm, bowling_arm, bowling_type, dob"],
  ["sessions", "bowler_id, recorded_at, video_path (relative), fps, view, status (queued / processing / done / failed), error, calibration JSON"],
  ["jobs", "session_id, status, attempts, locked_at, last_error"],
  ["deliveries", "session_id, idx, phases JSON, action_type, speed_kmh, length, line, pitch_x/y, technique_score, injury_overall, injury_band, legality_flagged, elbow_extension_deg"],
  ["delivery_metrics", "delivery_id, name, values JSON (angle series)"],
  ["faults", "delivery_id, code, severity, value, threshold, frames JSON"],
  ["session_summaries", "session_id, consistency, fatigue/workload/similar JSON, coach_report, pdf_path, overlay_path"],
  ["coach_messages", "session_id, role, content"],
], [1.6, 5.4]));
c.push(P("Every table has a UUID string primary key and a UTC `created_at`. Foreign keys cascade on delete (`PRAGMA foreign_keys=ON` on every connection) and WAL mode lets the API and worker write at the same time (tested with two processes). Deleting a session also deletes its files; \"Delete all my data\" wipes the rows and the storage folders. Uploaded file names are never used as paths."));
c.push(H2("13.1 Data contracts"));
c.push(P("Every module consumes and produces pydantic v2 models from `schemas.py`: Keypoint, FramePose, PoseSequence, PhaseEvents, BallTrack, AngleSeries, Fault, RiskComponent, InjuryRisk, LegalityResult, DeliveryMetrics, SessionResult and the rule results. The web app's TypeScript types are generated from their JSON Schema (`npm run gen-types`), never written by hand."));

// 14 Config
c.push(H1("14. Configuration"));
c.push(P("`config/default.yaml` holds every threshold, weight and model name; the Settings page writes local overrides to `data/settings.json`. Key values:"));
c.push(T(["Setting", "Default", "Meaning"], [
  ["video.min_fps_hard / recommended", "60 / 120", "Hard minimum and recommended frame rate"],
  ["pose.backend, min_conf, max_gap_frames", "rtm, 0.3, 5", "Pose backend and cleaning"],
  ["legality.elbow_extension_threshold_deg", "15", "ICC limit"],
  ["legality.horizontal_lookback_s / upper_arm_horizontal_deg", "0.7 / 80", "Arm-horizontal search"],
  ["legality.vis_threshold / seg_min_frac / seg_min_frac_front", "0.5 / 0.55 / 0.75", "Trust tiers"],
  ["legality.late_release_below_fps / late_release_frames", "60 / 1", "Low-fps release reading"],
  ["legality.release_search_s", "0.01", "High-fps release search"],
  ["legality.smooth_window_s / smooth_polyorder", "0.1 / 3", "Arm smoothing"],
  ["alignment.mixed_threshold_deg / counter_rotation_flag_deg", "30 / 30", "Action type, counter-rotation flag"],
  ["faults.*", "see Section 7.3", "Fault thresholds and weights"],
  ["injury.weights / bands", "0.40/0.20/0.15/0.15/0.10; 35/65", "Injury model"],
  ["fatigue.baseline_deliveries / alert_index", "6 / 40", "Fatigue"],
  ["workload.acwr_flag", "1.5", "Workload flag"],
  ["delivery.length_zones_m", "2 / 6 / 8 / 10", "Length zones"],
  ["coach.model / timeout_s / max_words", "llama3.1:8b / 120 / 250", "Coach"],
  ["server.host / api_port / web_port", "127.0.0.1 / 8000 / 3000", "Loopback only"],
], [3.0, 1.6, 2.4]));

// 15 Privacy
c.push(H1("15. Privacy, offline operation and safety"));
[
  "No cloud, accounts or telemetry; YOLO, Ultralytics sync and Next.js telemetry are disabled.",
  "Servers bind to 127.0.0.1; CORS only allows the local web port.",
  "`BOWLSENSE_OFFLINE=1` installs a socket guard that blocks every non-localhost connection; the full synthetic pipeline and the API tests pass under it.",
  "A grep check in `make check` fails if any runtime code contains a URL other than localhost.",
  "The LLM only ever receives JSON metrics, only on localhost.",
  "Uploads are saved as <uuid>.<ext>; the file endpoint rejects path traversal; secrets only from environment variables.",
  "Disclaimers appear in the UI, the PDF and the coach report: legality = screening only; injury = not medical advice.",
].forEach((t) => c.push(B(t)));

// 16 Testing
c.push(H1("16. Testing and quality"));
c.push(H2("16.1 Synthetic skeleton generator"));
c.push(P("`ml/synth/skeleton_gen.py` builds a parametric 2D/3D stick figure with anthropometric segment lengths and a keyframed bowling action (run-up, bound, BFC, FFC, a full arm circle, release, follow-through) interpolated with cubic splines. Every parameter a module measures can be set: fps, height, bowling arm, elbow extension, counter-rotation, knee flexion change, stride, lateral flexion, release height, run-up deceleration, view, noise, dropout — and the true phase frames are returned. `render_to_video` draws it to MP4 so the video I/O and overlay code are smoke-tested too."));
c.push(H2("16.2 Required tests (all pass)"));
[
  "Phases recovered within ±2 frames at 120 fps with 2 px noise; within ±3 frames with 10% dropout.",
  "Legality: 8° → legal, 22° → illegal, measured within ±3°.",
  "Alignment: counter-rotation within ±5°; a mixed action is classified as mixed.",
  "Faults: each fires past its threshold and not below it.",
  "Injury: monotonic — raising any driver never lowers its component.",
  "Left-arm: the same tests pass with `bowling_arm='left'`.",
  "API, worker (two processes, no `database is locked`), Alembic migration, cascade delete, offline mode.",
].forEach((t) => c.push(B(t)));
c.push(H2("16.3 Checks"));
c.push(P("`scripts/check.py` (or `make check`) runs the local-only URL check, ruff, black, mypy (strict), pytest with coverage (about 470 tests, 95% line coverage of the `bowlsense` package), and the web checks: ESLint + Prettier, `next build`, Vitest and a Playwright smoke test that uploads a synthetic video and sees results."));

// 17 Setup
c.push(H1("17. Setup and usage"));
c.push(Code("python scripts/setup.py                              # venv, packages, web app, database"));
c.push(Code("ml/.venv/Scripts/python scripts/download_models.py   # model weights (once)"));
c.push(Code("python run.py                                        # opens http://127.0.0.1:3000"));
c.push(T(["", "Minimum", "Recommended"], [
  ["RAM", "8 GB", "16 GB"],
  ["GPU", "none (CPU works)", "NVIDIA with CUDA (several times faster)"],
  ["Software", "Python 3.11, Node.js 20+", "uv for faster installs"],
  ["Disk", "about 3 GB", "plus about 5 GB for the Ollama model"],
], [1.4, 2.6, 3.0]));
c.push(H2("17.1 Recording good footage"));
[
  "120 fps or more (phone slow-motion mode); 60 fps minimum for confident release metrics.",
  "Tripod, side-on to the crease, about 10 m away, at hip height; side-on is best for legality.",
  "The whole body in frame from run-up to follow-through; good light; one bowler in view.",
  "Crease corners visible for speed, length and line; a front-on camera adds alignment checks.",
].forEach((t) => c.push(B(t)));

// 18 History
c.push(H1("18. Project history"));
c.push(T(["Date", "Milestone"], [
  ["19 Nov", "Phases 1–3: scaffold for the 100%-local spec, synthetic generator, geometry and smoothing"],
  ["20 Nov", "Phases 4–16: phases, modules A–G, real-video front end, rendering, ball tracking, coach, full pipeline + API + worker, database, web app, image mode, launcher, offline gate; training on the real dataset; bowler selector; legality verdict; slow-motion detection; analysis studio; model evaluation page"],
  ["21 Nov", "UI redesigns, 26 extra features, GPU accurate profile, accuracy measured on 85 real test clips, robustness fixes"],
  ["22 Nov", "Real-video fixes: track joins at release, planted-stance foot contacts, ball-leaves-hand release"],
  ["28 Nov", "Merge with bowlsense-main (rules engine, manual elbow verification, models page, session comparison, dashboard, reports); ink-green UI redesign; ICC legality and detection fixes; real-footage testing on 36 labelled clips"],
  ["29 Nov", "Legality verdicts restored with bowlsense-main's net-extension procedure: 33/36 on the labelled clips"],
  ["30 Nov", "Real legality confusion matrix in the evaluation suite; README and this document"],
], [1.0, 6.0]));

// 19 Limitations
c.push(H1("19. Limitations"));
[
  "2D video gives approximate joint angles; out-of-plane motion is foreshortened. The legality check is screening, not the ICC 3D test; from in front or behind part of a bend can be hidden, so results lean towards legal.",
  "On the 36 labelled clips, 2 illegal actions read 14.0° (just under the limit) and 1 legal action read over it; the 30 fps release rule was tuned on those clips.",
  "Speed, length and line need a crease calibration and a camera that sees the ball's flight.",
  "The bowler selector is right 88.2% of the time; the user can pick the right person.",
  "Auto-detected slow-motion factors are approximate; pose labels can swap left/right in profile.",
  "Pace/spin classification is about 63% accurate.",
  "Injury risk is a screening heuristic, not a diagnosis.",
  "CPU-only pose estimation takes a few minutes for a long clip.",
].forEach((t) => c.push(B(t)));
c.push(H2("Future work"));
[
  "Collect labelled high-frame-rate side-on clips to validate legality on new bowlers (and retire the tuned release rule if needed).",
  "Hand-labelled keypoints for a pose PCK benchmark.",
  "More pace/spin training data; spin subtypes from hand keypoints.",
  "Multi-camera fusion for true 3D elbow angles.",
].forEach((t) => c.push(B(t)));

// Appendix
c.push(H1("Appendix: repository layout"));
[
  "run.py — one-command launcher",
  "config/default.yaml — thresholds, weights, model names",
  "scripts/ — setup, model download, evaluation, checks",
  "ml/bowlsense/ — Python package: pipeline, io, detect, pose, geometry, phases, analysis, rules, coach, render, db, api, worker, cli",
  "ml/synth/ — synthetic skeleton generator",
  "ml/train/ — training and evaluation scripts",
  "ml/tests/ — pytest suite",
  "web/ — Next.js app: app/ pages, components/, lib/ (generated types)",
  "data/ — database, storage, reference actions, evaluation outputs",
  "models/ — model weights",
  "docs/ — this document and its figure generator (`make_figures.py`)",
  "presentation/ — class deck, slides and build scripts",
].forEach((t) => c.push(B(t)));

// ---------- document ----------
const doc = new Document({
  creator: "BowlSense", title: "BowlSense — Project Details",
  description: "Complete project details for BowlSense",
  styles: {
    default: { document: { run: { font: "Arial", size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: "Arial", size: 72, bold: true, color: INK }, paragraph: { spacing: { before: 0, after: 120 } } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: "Arial", size: 34, bold: true, color: INK }, paragraph: { spacing: { before: 240, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: "Arial", size: 27, bold: true, color: INK }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: "Arial", size: 23, bold: true, color: GREY }, paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [
      { level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } },
      { level: 1, format: LevelFormat.BULLET, text: "\u2013", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1080, hanging: 270 } } } },
    ] },
    { reference: "steps", levels: [
      { level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 360 } } } },
    ] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
      children: [new TextRun({ text: "BowlSense — Project Details", size: 16, color: GREY })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: ["Page ", PageNumber.CURRENT, " of ", PageNumber.TOTAL_PAGES], size: 16, color: GREY })] })] }) },
    children: c,
  }],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT, buf.length); });
