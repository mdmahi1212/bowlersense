"""Learned legality check for footage where the ICC angle rule can't see the elbow straighten.

From in front, from behind, or at 30 fps, the elbow's straightening falls between frames or
out of the image plane, so the measured extension reads near 0 deg even for illegal actions
(seen on 36 labelled real clips). There, a small logistic regression on 2D elbow features over
the last 0.25 s before release decides instead. It was trained on those 36 clips (30 fps phone
video, 11 bowlers): 72% correct leave-one-out against 47% for the angle on the same footage.

It learned the shape of illegal arms in that dataset (more bent, wider swing), not the ICC
measurement itself, and the same bowlers appear in its training data, so its verdicts are
always low confidence and say which method made them. Weights live in
``models/legality_check.json`` (written by ``train.eval_legality_labelled --save``); without
the file the check is off.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from bowlsense.geometry.angles import FloatArray
from bowlsense.schemas import LegalityResult, PoseSequence

WINDOW_S = 0.25  # features come from this long before release (as in training)
FEATURES = ("straightening", "range", "most_bent", "at_release", "spread")


def elbow_window_features(angles: FloatArray, release: int, fps: float) -> list[float] | None:
    """The check's features from per-frame elbow angles (hyperextension removed): over the
    last ``WINDOW_S`` before release, the straightening from the most-bent frame to the
    straightest one after it, the range, the most-bent angle, the angle at release and the
    spread. None when fewer than two frames show the elbow."""
    seg = angles[max(0, release - max(2, round(WINDOW_S * fps))) : release + 2]
    ok = seg[np.isfinite(seg)]
    if ok.size < 2:
        return None
    k = int(np.nanargmax(seg))
    return [
        float(np.nanmax(seg) - np.nanmin(seg[: k + 1])),
        float(ok.max() - ok.min()),
        float(ok.min()),
        float(ok[-1]),
        float(ok.std()),
    ]


class LegalityCheck:
    """Standardised logistic regression (no scikit-learn needed at run time)."""

    def __init__(self, meta: dict[str, object]) -> None:
        """From the saved weights: mean, scale, coef, intercept, threshold, metrics."""
        self.mean = np.asarray(meta["mean"], dtype=np.float64)
        self.scale = np.asarray(meta["scale"], dtype=np.float64)
        self.coef = np.asarray(meta["coef"], dtype=np.float64)
        self.intercept = float(meta["intercept"])  # type: ignore[arg-type]
        self.threshold = float(meta.get("threshold", 0.5))  # type: ignore[arg-type]
        self.loo_accuracy = float(meta.get("loo_accuracy", 0.0))  # type: ignore[arg-type]
        self.n = int(meta.get("n", 0))  # type: ignore[call-overload]
        # it only knows footage like its training clips (30 fps phone video): faster or
        # slowed-down clips change what its features mean (pros on slow-motion broadcast
        # clips were called illegal), so it isn't used there
        self.max_fps = float(meta.get("max_fps", 45.0))  # type: ignore[arg-type]

    def p_illegal(self, features: list[float]) -> float:
        """Probability the action is illegal."""
        z = (np.asarray(features) - self.mean) / np.where(self.scale > 0, self.scale, 1.0)
        return float(1.0 / (1.0 + np.exp(-(float(z @ self.coef) + self.intercept))))


@lru_cache(maxsize=2)
def load_check(path: Path) -> LegalityCheck | None:
    """The saved check, or None when it hasn't been trained on this machine."""
    if not path.is_file():
        return None
    return LegalityCheck(json.loads(path.read_text(encoding="utf-8")))


def seq_angles(seq: PoseSequence, flexion_side_min_deg: float) -> FloatArray:
    """2D bowling-elbow angles with hyperextension removed (the check's input)."""
    from bowlsense.analysis.legality import elbow_angles, without_hyperextension

    return without_hyperextension(seq, elbow_angles(seq), flexion_side_min_deg)


def hybrid_legality(
    legality: LegalityResult,
    raw: PoseSequence,
    release: int,
    check: LegalityCheck | None,
    flexion_side_min_deg: float,
) -> LegalityResult:
    """The final verdict: the ICC angle rule where the footage supports it, the learned check
    where it doesn't.

    * measured on footage that supports it (side-on, 60+ fps): the angle rule decides;
    * measured over the limit on weaker footage: illegal (a straightening that large is
      seen even there);
    * measured within the limit on weaker footage, or not measurable: the learned check
      decides, at low confidence, and says so;
    * no elbow visible around release, no trained check, or footage unlike its training
      clips (faster than ``max_fps``, e.g. slow motion): the angle rule's result stands.
    """
    if check is None or (legality.measured and legality.screened) or raw.fps > check.max_fps:
        return legality
    if legality.measured and legality.flagged:
        return legality
    feats = elbow_window_features(seq_angles(raw, flexion_side_min_deg), release, raw.fps)
    if feats is None:
        return legality
    p = check.p_illegal(feats)
    illegal = p >= check.threshold
    how = (
        f" Decided by the learned check (this footage can't show the straightening "
        f"directly): {p:.0%} likely illegal, from the arm's shape before release. The check "
        f"was {check.loo_accuracy:.0%} correct on {check.n} labelled clips it hadn't seen. "
        "Low confidence: re-film side-on at 120+ fps to measure the angle."
    )
    angle = (
        f" The angle rule measured {legality.elbow_extension_deg:.1f} deg."
        if legality.measured
        else ""
    )
    word = "Illegal" if illegal else "Legal"
    return legality.model_copy(
        update={
            "verdict": "not_legal" if illegal else "legal",
            "flagged": illegal,
            "confidence": "low",
            "method": "learned",
            "learned_p_illegal": round(p, 3),
            "verdict_text": f"{word} (learned check).{angle}{how}",
        }
    )
