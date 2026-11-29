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

from bowlsense.analysis.legality_check import FEATURES, elbow_window_features, seq_angles
from bowlsense.config import load_settings
from bowlsense.pose.smoothing import clean_sequence
from bowlsense.schemas import PoseSequence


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


def elbow_features(out: Path) -> list[float] | None:
    """The learned check's features (``elbow_window_features``) for one analysed clip;
    None if the clip wasn't analysed."""
    if not (out / "result.json").is_file():
        return None
    s = load_settings()
    result = json.loads((out / "result.json").read_text("utf-8"))
    d = result["deliveries"][0]
    seq = PoseSequence.model_validate_json((out / "pose.json").read_text("utf-8"))
    raw = clean_sequence(seq.model_copy(update={"bowling_arm": result["bowling_arm"]}), s.pose,
                         smooth=False)  # fmt: skip
    angles = seq_angles(raw, s.legality.flexion_side_min_deg)
    rel = d["clip_start"] + d["phases"]["release"]
    feats = elbow_window_features(angles, rel, raw.fps)
    return feats if feats is not None else [0.0, 0.0, 180.0, 180.0, 0.0]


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


def write_eval_rows(outputs: Path, labels: dict[str, bool], dest: Path) -> None:
    """Per-clip truth and the app's final verdict, for the evaluation suite."""
    rows = []
    for name, illegal in sorted(labels.items(), key=lambda kv: (len(kv[0]), kv[0])):
        res = outputs / name / "result.json"
        leg = (json.loads(res.read_text("utf-8"))["deliveries"][0]["legality"]
               if res.is_file() else None)  # fmt: skip
        rows.append({
            "clip": name, "truth": "not_legal" if illegal else "legal",
            "verdict": None if leg is None or leg["verdict"] == "cannot_judge" else leg["verdict"],
            "extension_deg": None if leg is None else round(leg["elbow_extension_deg"], 1),
        })  # fmt: skip
    dest.write_text(json.dumps({"dataset": "Illegal Bowling Action Detection (36 labelled "
                                "clips, 30 fps phone video)", "rows": rows}, indent=1),
                    encoding="utf-8")  # fmt: skip
    print(f"wrote {dest}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("outputs", type=Path, help="folder of per-clip analysis outputs")
    p.add_argument("labels", type=Path, help="labels CSV (video,class) or .ods")
    p.add_argument("--save", type=Path, help="write the check fitted on all clips here")
    p.add_argument("--write-eval", type=Path,
                   help="write per-clip label/verdict rows here (data/eval/legality_labelled.json, "
                   "read by train.eval_suite for the real legality confusion matrix)")  # fmt: skip
    args = p.parse_args()
    labels = read_labels(args.labels)
    if args.write_eval is not None:
        write_eval_rows(args.outputs, labels, args.write_eval)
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
    if args.save is not None:
        full = make_pipeline(StandardScaler(),
                             LogisticRegression(C=0.5, class_weight="balanced"))  # fmt: skip
        full.fit(xa, ya)
        scaler, logreg = full[0], full[1]
        args.save.write_text(json.dumps({
            "features": list(FEATURES), "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(), "coef": logreg.coef_[0].tolist(),
            "intercept": float(logreg.intercept_[0]), "threshold": 0.5, "n": len(ya),
            "loo_accuracy": float(np.mean(pred == ya)),
            "loo": {"illegal_caught": tp, "illegal": tp + fn, "legal_flagged": fp,
                    "legal": fp + tn},
            "data": str(args.labels.name),
        }, indent=2), encoding="utf-8")  # fmt: skip
        print(f"saved {args.save}")


if __name__ == "__main__":
    main()
