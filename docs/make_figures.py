"""Diagrams and charts for docs/BowlSense_Project_Details.docx.

Run: ml/.venv/Scripts/python docs/make_figures.py
Writes PNGs into docs/figures/. Reads data/eval/legality_labelled.json for the real-clip charts.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
INK, LIME, RED, GREY, BLUE, AMBER = "#14302a", "#7fb800", "#c0392b", "#5f6b66", "#2e6fa7", "#d68910"
FILL = {"in": "#e8f0ec", "ml": "#e3eefa", "an": "#eef6dc", "out": "#fbeedd", "store": "#f0f0f0"}


def box(ax, x, y, w, h, text, kind="ml", size=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=FILL[kind], ec=INK, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            color=INK, weight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2, label=None, dashed=False, at=0.5, dx=0.0, dy=0.12):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                                 color=GREY, lw=1.3, linestyle="--" if dashed else "-"))
    if label:
        ax.text(x1 + (x2 - x1) * at + dx, y1 + (y2 - y1) * at + dy, label, ha="center",
                fontsize=7.5, color=GREY, style="italic",
                bbox={"fc": "white", "ec": "none", "pad": 0.5})


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h), dpi=200)
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def architecture():
    fig, ax = canvas(11, 6.2)
    box(ax, 0.3, 4.3, 3.0, 1.4, "Browser  127.0.0.1:3000\nNext.js web app\n"
        "upload · dashboard · studio\ncompare · evaluation · settings", "in", 8.5)
    box(ax, 4.1, 4.3, 2.8, 1.4, "FastAPI  127.0.0.1:8000\nREST · Server-Sent Events\n"
        "Range file serving", "ml", 8.5, True)
    box(ax, 7.9, 4.3, 2.8, 1.4, "Job worker\n(separate process)\npipeline.run_pipeline",
        "an", 8.5, True)
    box(ax, 1.3, 1.7, 2.8, 1.2, "SQLite (WAL)\ndata/bowlsense.db\nsessions · jobs · results",
        "store", 8.5)
    box(ax, 4.6, 1.7, 2.8, 1.2, "data/storage\nraw/ uploads\noutputs/ videos, PDFs",
        "store", 8.5)
    box(ax, 7.9, 1.7, 2.6, 1.2, "models/\nYOLO11 · RTMPose\nphase BiLSTM · selector", "store", 8)
    box(ax, 7.9, 0.0, 2.6, 0.9, "Ollama  localhost:11434\n(optional local LLM)", "out", 8)
    arrow(ax, 3.3, 5.0, 4.1, 5.0, "HTTP + SSE", dy=0.15)
    arrow(ax, 4.5, 4.3, 3.2, 2.9, "rows", at=0.5, dx=-0.35)
    arrow(ax, 5.8, 4.3, 5.8, 2.9, "files", at=0.5, dx=0.35)
    arrow(ax, 7.9, 4.55, 4.0, 2.9, "claim job · progress", at=0.3, dx=-0.3, dy=0.25)
    arrow(ax, 8.1, 4.3, 7.1, 2.9, "outputs", at=0.55, dx=0.45)
    arrow(ax, 9.2, 4.3, 9.2, 2.9, "weights", at=0.5, dx=0.45)
    arrow(ax, 10.65, 4.3, 10.65, 0.9, "metrics JSON", dashed=True, at=0.5, dx=0.0)
    ax.text(5.5, 5.95, "Everything runs on 127.0.0.1 — no cloud, no accounts, no telemetry",
            ha="center", fontsize=9, color=INK, weight="bold")
    save(fig, "architecture.png")


def pipeline():
    steps = [
        ("Video or photo", "in"), ("Quality check\nfps · resolution\nslow motion", "ml"),
        ("Detect people\nYOLO11 + ByteTrack", "ml"), ("Pick the bowler\nlearned selector\n+ arm check", "ml"),
        ("Pose on bowler crop\nRTMPose / MediaPipe", "ml"), ("Clean keypoints\ngate · gap fill\nSavitzky–Golay", "ml"),
        ("Arm · view · height", "ml"), ("Split into deliveries", "ml"),
        ("Phases\nBFC · FFC\narm-horizontal · release", "an"),
        ("Per-delivery modules\nlegality · no-ball · faults\nbiomech · injury\nball · pace/spin", "an"),
        ("Rules engine\noutcome + evidence", "an"), ("Session modules\nconsistency · fatigue\nACWR · DTW", "an"),
        ("Render\noverlay · keyframes\ncharts · clips", "out"), ("Coach\nOllama or template", "out"),
        ("result.json · PDF\ndatabase · dashboard", "out"),
    ]
    cols, w, h = 5, 2.15, 1.15
    fig, ax = canvas(12, 5.6)
    pos = []
    for i, (t, k) in enumerate(steps):
        r, c = divmod(i, cols)
        c = c if r % 2 == 0 else cols - 1 - c
        x, y = 0.2 + c * 2.4, 4.3 - r * 1.85
        box(ax, x, y, w, h, t, k, 7)
        pos.append((x, y))
    for i in range(len(pos) - 1):
        (x1, y1), (x2, y2) = pos[i], pos[i + 1]
        if abs(y1 - y2) < 0.01:
            if x2 > x1:
                arrow(ax, x1 + w, y1 + h / 2, x2, y2 + h / 2)
            else:
                arrow(ax, x1, y1 + h / 2, x2 + w, y2 + h / 2)
        else:
            arrow(ax, x1 + w / 2, y1, x2 + w / 2, y2 + h)
    save(fig, "pipeline.png")


def legality_flow():
    fig, ax = canvas(11, 3.2)
    items = [
        ("Release frame\n(BiLSTM + rules\n+ ball leaving hand)", "ml"),
        ("Search 0.7 s back for the\nLAST upward crossing of\nhorizontal (upper arm)", "ml"),
        ("Trust tiers\nhigh → medium → low\nsegment length + confidence", "an"),
        ("Net extension =\nangle at release −\nmost-bent angle", "an"),
        ("> 15° → Illegal\n≤ 15° → Legal\n+ confidence, reasons", "out"),
    ]
    for i, (t, k) in enumerate(items):
        box(ax, 0.2 + i * 2.2, 1.0, 1.95, 1.4, t, k, 8)
        if i:
            arrow(ax, 0.2 + i * 2.2 - 0.25, 1.7, 0.2 + i * 2.2, 1.7)
    ax.text(5.5, 0.45, "Below 60 fps the release is read one frame later; at 60+ fps the straightest "
            "frame within 10 ms after it. Straightening only; bending is never counted.",
            ha="center", fontsize=8, color=GREY)
    save(fig, "legality_flow.png")


def phases_timeline():
    fig, ax = plt.subplots(figsize=(11, 2.6), dpi=200)
    ev = [("run-up start", 0), ("bound", 52), ("BFC", 64), ("FFC", 74), ("arm-horizontal", 78),
          ("release", 82), ("follow-through end", 100)]
    ax.hlines(0, 0, 100, color=INK, lw=2)
    for i, (n, x) in enumerate(ev):
        ax.plot(x, 0, "o", color=RED if n == "release" else LIME, ms=9, mec=INK)
        ax.text(x, 0.35 if i % 2 == 0 else -0.5, n, ha="center", fontsize=9, color=INK)
    ax.axvspan(78, 82, color=RED, alpha=0.12)
    ax.text(80, 0.9, "ICC window", ha="center", fontsize=8, color=RED)
    ax.set_ylim(-1, 1.2)
    ax.set_xlim(-3, 103)
    ax.axis("off")
    save(fig, "phases.png")


def legality_versions():
    names = ["Current\nnet-extension", "bowlsense-main", "Pre-merge\n(22 Nov)", "Hybrid\nlearned check",
             "28 Nov\n(inconclusive)"]
    correct = [33, 33, 28, 28, 0]
    caught = [13, 14, 7, 9, 0]
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=200)
    xs = range(len(names))
    ax.bar([x - 0.2 for x in xs], correct, 0.4, color=INK, label="correct of 36")
    ax.bar([x + 0.2 for x in xs], caught, 0.4, color=LIME, label="illegal caught of 15")
    for x, c, k in zip(xs, correct, caught, strict=True):
        ax.text(x - 0.2, c + 0.6, str(c), ha="center", fontsize=8)
        ax.text(x + 0.2, k + 0.6, str(k), ha="center", fontsize=8)
    ax.set_xticks(list(xs), names, fontsize=8)
    ax.set_ylim(0, 40)
    ax.set_ylabel("clips")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Legality versions on the same 36 labelled real clips", fontsize=10)
    save(fig, "legality_versions.png")


def legality_real():
    rows = json.loads((ROOT / "data" / "eval" / "legality_labelled.json").read_text("utf-8"))["rows"]
    # confusion matrix
    cm = [[0, 0], [0, 0]]
    idx = {"legal": 0, "not_legal": 1}
    for r in rows:
        if r["verdict"] is not None:
            cm[idx[r["truth"]]][idx[r["verdict"]]] += 1
    fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=200)
    ax.imshow(cm, cmap="Greens")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=16,
                    color="white" if cm[i][j] > 10 else INK)
    ax.set_xticks([0, 1], ["Legal", "Illegal"])
    ax.set_yticks([0, 1], ["Legal", "Illegal"])
    ax.set_xlabel("BowlSense verdict")
    ax.set_ylabel("Expert label")
    ax.set_title("36 real clips: 91.7% correct", fontsize=10)
    save(fig, "legality_cm_real.png")
    # extension per clip
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=200)
    for i, r in enumerate(rows):
        ext = min(r["extension_deg"] or 0, 60)
        ok = (r["verdict"] == "not_legal") == (r["truth"] == "not_legal")
        ax.bar(i, ext, color=(RED if r["truth"] == "not_legal" else BLUE), alpha=1 if ok else 0.35,
               edgecolor=INK if not ok else "none", lw=1.2)
    ax.axhline(15, color=AMBER, lw=1.5, ls="--")
    ax.text(len(rows) - 0.5, 16.5, "15° limit", ha="right", color=AMBER, fontsize=8)
    ax.set_xticks(range(len(rows)), [r["clip"] for r in rows], fontsize=6)
    ax.set_ylabel("net extension (°, capped at 60)")
    ax.set_xlabel("clip (red = labelled illegal, blue = legal; faded = wrong verdict)")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "legality_per_clip.png")


def db_schema():
    fig, ax = canvas(11, 4.6)
    tables = [
        ("bowlers", "id · name · height_cm\nbowling_arm · bowling_type", 0.2, 3.0),
        ("sessions", "id · bowler_id · video_path\nfps · view · status · calibration", 3.0, 3.0),
        ("jobs", "id · session_id · status\nattempts · locked_at · last_error", 5.8, 3.0),
        ("deliveries", "id · session_id · idx · phases\nscores · legality · speed · pitch", 3.0, 1.2),
        ("delivery_metrics", "delivery_id · name\nvalues (angle series)", 0.2, 1.2),
        ("faults", "delivery_id · code · severity\nvalue · threshold · frames", 5.8, 1.2),
        ("session_summaries", "session_id · consistency · fatigue\nworkload · coach_report · pdf", 8.4, 3.0),
        ("coach_messages", "session_id · role · content", 8.4, 1.2),
    ]
    for name, cols, x, y in tables:
        box(ax, x, y, 2.4, 1.2, f"{name}\n{cols}", "store", 7.5)
    for (x1, y1, x2, y2) in [(2.6, 3.6, 3.0, 3.6), (5.4, 3.6, 5.8, 3.6), (4.2, 3.0, 4.2, 2.4),
                             (3.0, 1.8, 2.6, 1.8), (5.4, 1.8, 5.8, 1.8), (5.4, 4.0, 8.4, 4.0),
                             (5.0, 3.0, 8.4, 2.0)]:
        arrow(ax, x1, y1, x2, y2)
    ax.text(5.5, 0.6, "SQLite with WAL and foreign keys ON DELETE CASCADE; file paths stored relative "
            "to data/storage", ha="center", fontsize=8, color=GREY)
    save(fig, "db_schema.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    architecture()
    pipeline()
    legality_flow()
    phases_timeline()
    legality_versions()
    legality_real()
    db_schema()
    print("figures in", OUT)


if __name__ == "__main__":
    main()
