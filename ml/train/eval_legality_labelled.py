"""Legality on labelled real clips: the ICC rule as BowlSense applies it, and a learned check.

Input: a folder of ``bowlsense.cli analyze`` outputs, one sub-folder per clip named after the
video (``<out>/<name>/result.json`` and ``pose.json``), and a labels file mapping clip name to
``legal`` / ``illegal`` (CSV with ``video,class`` columns, or the ``.ods`` sheet that ships with
the "Illegal Bowling Action Detection" dataset).

It prints:

* the rule's outcomes (within / above the 15 deg limit, inconclusive, not measurable),
* a logistic regression on 2D elbow features around release, scored leave-one-out.

The learned check is **not** used for verdicts. On the 36-clip dataset (30 fps phone video,
mostly front-on or from behind) it reached 72% leave-one-out, but by learning that the illegal
bowlers there hold a more bent arm, which is not what the ICC rule measures, and the same
bowlers appear on both sides of each split. Re-run it when labelled high-fps side-on clips
exist.

Run: ``python -m train.eval_legality_labelled <outputs> <labels.csv|.ods>``
"""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from bowlsense.analysis.legality import elbow_angles, without_hyperextension
from bowlsense.config import load_settings
from bowlsense.pose.smoothing import clean_sequence
from bowlsense.schemas import PoseSequence

FEATURES = ("straightening", "range", "most_bent", "at_release", "spread")


def read_labels(path: Path) -> dict[str, bool]:
    """Clip name -> True if illegal, from a CSV (``video,class``) or an ``.ods`` sheet."""
    rows: list[list[str]] = []
    if path.suffix.lower() == ".ods":
        ns = {
            "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
            "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
        }
        root = ElementTree.fromstring(zipfile.ZipFile(path).read("content.xml"))
        for row in root.iter(f"{{{ns['table']}}}table-row"):
            cells = [
                " ".join(p.text or "" for p in c.iter(f"{{{ns['text']}}}p"))
                for c in row.findall("table:table-cell", ns)
            ]
            rows.append([c.strip() for c in cells])
    else:
        with path.open(encoding="utf-8") as f:
            rows = [r for r in csv.reader(f)]
    return {r[0]: r[1].lower() == "illegal" for r in rows[1:] if len(r) >= 2 and r[0] and r[1]}


def elbow_features(out: Path, window_s: float = 0.25) -> list[float] | None:
    """2D bowling-elbow features (hyperextension excluded) over the last ``window_s`` before
    the detected release; None if the clip wasn't analysed."""
    if not (out / "result.json").is_file():
        return None
    s = load_settings()
    result = json.loads((out / "result.json").read_text("utf-8"))
    d = result["deliveries"][0]
    seq = PoseSequence.model_validate_json((out / "pose.json").read_text("utf-8"))
    raw = clean_sequence(seq.model_copy(update={"bowling_arm": result["bowling_arm"]}), s.pose,
                         smooth=False)  # fmt: skip
    angles = without_hyperextension(raw, elbow_angles(raw), s.legality.flexion_side_min_deg)
    rel = d["clip_start"] + d["phases"]["release"]
    seg = angles[max(0, rel - max(2, round(window_s * raw.fps))) : rel + 2]
    ok = seg[np.isfinite(seg)]
    if ok.size < 2:
        return [0.0, 0.0, 180.0, 180.0, 0.0]
    k = int(np.nanargmax(seg))
    return [
        float(np.nanmax(seg) - np.nanmin(seg[: k + 1])),
        float(ok.max() - ok.min()),
        float(ok.min()),
        float(ok[-1]),
        float(ok.std()),
    ]


def rule_outcome(out: Path) -> str:
    """The app's verdict for the clip: within / above / inconclusive / not measurable."""
    if not (out / "result.json").is_file():
        return "failed"
    leg = json.loads((out / "result.json").read_text("utf-8"))["deliveries"][0]["legality"]
    if leg["verdict"] == "legal":
        return "within"
    if leg["verdict"] == "not_legal":
        return "above"
    return "inconclusive" if leg.get("measured", True) else "not measurable"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("outputs", type=Path, help="folder of per-clip analysis outputs")
    p.add_argument("labels", type=Path, help="labels CSV (video,class) or .ods")
    args = p.parse_args()
    labels = read_labels(args.labels)
    names, x, y, rule = [], [], [], []
    for name, illegal in sorted(labels.items(), key=lambda kv: (len(kv[0]), kv[0])):
        out = args.outputs / name
        rule.append((illegal, rule_outcome(out)))
        feats = elbow_features(out)
        if feats is not None:
            names.append(name)
            x.append(feats)
            y.append(illegal)
    print("Rule (ICC window, 2D screening):")
    for truth in (False, True):
        counts: dict[str, int] = {}
        for t, o in rule:
            if t == truth:
                counts[o] = counts.get(o, 0) + 1
        print(f"  {'illegal' if truth else 'legal':7} clips: {counts}")
    if len(set(y)) < 2:
        print("Learned check skipped: both classes are needed.")
        return
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    xa, ya = np.array(x), np.array(y)
    pred = np.zeros(len(ya), dtype=bool)
    for i in range(len(ya)):
        keep = np.arange(len(ya)) != i
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(C=0.5, class_weight="balanced"))  # fmt: skip
        pred[i] = bool(clf.fit(xa[keep], ya[keep]).predict(xa[i : i + 1])[0])
    tp, fn = int((pred & ya).sum()), int((~pred & ya).sum())
    fp, tn = int((pred & ~ya).sum()), int((~pred & ~ya).sum())
    print(f"Learned check, leave-one-out on {len(ya)} clips: accuracy "
          f"{float(np.mean(pred == ya)):.3f} (illegal caught {tp}/{tp + fn}, "
          f"legal wrongly flagged {fp}/{fp + tn})")  # fmt: skip
    for j, f in enumerate(FEATURES):
        print(f"  {f:13} legal median {np.median(xa[~ya, j]):6.1f}   "
              f"illegal median {np.median(xa[ya, j]):6.1f}")  # fmt: skip


if __name__ == "__main__":
    main()
