# BowlSense model evaluation

Generated 2026-11-29 16:28.

## Classification

| Task | Data | n | Accuracy | Balanced acc. | Macro P | Macro R | Macro F1 | Weighted F1 | Baseline | Coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| Pace vs spin | real | 84 | 63.1% | 62.6% | 0.628 | 0.626 | 0.627 | 0.630 | 53.6% | 100% |
| Bowling arm (elbow at learned release) | real | 84 | 94.0% | 72.2% | 0.969 | 0.722 | 0.792 | 0.930 | 89.3% | 100% |
| Bowling arm (peak wrist speed) | real | 84 | 61.9% | 54.2% | 0.517 | 0.542 | 0.475 | 0.691 | 89.3% | 100% |
| Camera view | real | 278 | 93.2% | 76.5% | 0.953 | 0.765 | 0.803 | 0.920 | 46.8% | 100% |
| Legality on real labelled clips | real | 36 | 91.7% | 91.0% | 0.919 | 0.910 | 0.913 | 0.916 | 58.3% | 100% |
| Legality (elbow extension) | synthetic | 82 | 92.7% | 92.7% | 0.931 | 0.927 | 0.927 | 0.927 | 50.0% | 100% |
| Faults (all 10 pooled) | synthetic | 156 | 93.6% | 93.7% | 0.935 | 0.937 | 0.935 | 0.936 | 55.1% | 100% |
| Fault: Front knee collapse | synthetic | 16 | 75.0% | 75.0% | 0.833 | 0.750 | 0.733 | 0.733 | 50.0% | 100% |
| Fault: Over-long delivery stride | synthetic | 16 | 100.0% | 100.0% | 1.000 | 1.000 | 1.000 | 1.000 | 50.0% | 100% |
| Fault: Short delivery stride | synthetic | 16 | 100.0% | 100.0% | 1.000 | 1.000 | 1.000 | 1.000 | 62.5% | 100% |
| Fault: Slowing down in the run-up | synthetic | 16 | 100.0% | 100.0% | 1.000 | 1.000 | 1.000 | 1.000 | 50.0% | 100% |
| Fault: Low release point | synthetic | 12 | 100.0% | 100.0% | 1.000 | 1.000 | 1.000 | 1.000 | 66.7% | 100% |
| Fault: Cut-off follow-through | synthetic | 16 | 87.5% | 87.5% | 0.900 | 0.875 | 0.873 | 0.873 | 50.0% | 100% |
| Fault: Weak front arm | synthetic | 16 | 87.5% | 90.0% | 0.875 | 0.900 | 0.873 | 0.877 | 62.5% | 100% |
| Fault: Out-of-sequence rotation | synthetic | 16 | 87.5% | 90.0% | 0.875 | 0.900 | 0.873 | 0.877 | 62.5% | 100% |
| Fault: Excessive side bend | synthetic | 16 | 100.0% | 100.0% | 1.000 | 1.000 | 1.000 | 1.000 | 50.0% | 100% |
| Fault: Head falling away | synthetic | 16 | 100.0% | 100.0% | 1.000 | 1.000 | 1.000 | 1.000 | 50.0% | 100% |

### Confusion matrices (rows = true, columns = predicted)

**Pace vs spin**

| true \ predicted | fast | spin |
|---|---|---|
| fast | 31 | 14 |
| spin | 17 | 22 |

**Bowling arm (elbow at learned release)**

| true \ predicted | right | left |
|---|---|---|
| right | 75 | 0 |
| left | 5 | 4 |

**Bowling arm (peak wrist speed)**

| true \ predicted | right | left |
|---|---|---|
| right | 48 | 27 |
| left | 5 | 4 |

**Camera view**

| true \ predicted | side | front | behind |
|---|---|---|---|
| side | 7 | 7 | 7 |
| front | 0 | 126 | 1 |
| behind | 0 | 4 | 126 |

**Legality on real labelled clips**

| true \ predicted | legal | not_legal |
|---|---|---|
| legal | 20 | 1 |
| not_legal | 2 | 13 |

**Legality (elbow extension)**

| true \ predicted | legal | not_legal |
|---|---|---|
| legal | 40 | 1 |
| not_legal | 5 | 36 |

**Faults (all 10 pooled)**

| true \ predicted | absent | present |
|---|---|---|
| absent | 80 | 6 |
| present | 4 | 66 |

**Fault: Front knee collapse**

| true \ predicted | absent | present |
|---|---|---|
| absent | 8 | 0 |
| present | 4 | 4 |

**Fault: Over-long delivery stride**

| true \ predicted | absent | present |
|---|---|---|
| absent | 8 | 0 |
| present | 0 | 8 |

**Fault: Short delivery stride**

| true \ predicted | absent | present |
|---|---|---|
| absent | 10 | 0 |
| present | 0 | 6 |

**Fault: Slowing down in the run-up**

| true \ predicted | absent | present |
|---|---|---|
| absent | 8 | 0 |
| present | 0 | 8 |

**Fault: Low release point**

| true \ predicted | absent | present |
|---|---|---|
| absent | 8 | 0 |
| present | 0 | 4 |

**Fault: Cut-off follow-through**

| true \ predicted | absent | present |
|---|---|---|
| absent | 6 | 2 |
| present | 0 | 8 |

**Fault: Weak front arm**

| true \ predicted | absent | present |
|---|---|---|
| absent | 8 | 2 |
| present | 0 | 6 |

**Fault: Out-of-sequence rotation**

| true \ predicted | absent | present |
|---|---|---|
| absent | 8 | 2 |
| present | 0 | 6 |

**Fault: Excessive side bend**

| true \ predicted | absent | present |
|---|---|---|
| absent | 8 | 0 |
| present | 0 | 8 |

**Fault: Head falling away**

| true \ predicted | absent | present |
|---|---|---|
| absent | 8 | 0 |
| present | 0 | 8 |

## Measurement accuracy

| Measurement | Data | n | MAE | RMSE | R² | Bias | Max error | Unit |
|---|---|---|---|---|---|---|---|---|
| Elbow extension | synthetic | 30 | 2.64 | 3.38 | 0.825 | -1.05 | 10.90 | deg |
| Front-knee flexion from FFC to release | synthetic | 30 | 5.02 | 8.48 | 0.396 | +0.12 | 34.16 | deg |
| Delivery stride length | synthetic | 30 | 0.52 | 0.69 | 0.996 | +0.40 | 1.71 | % of height |
| Release height | synthetic | 30 | 6.87 | 18.65 | -10.851 | -6.85 | 61.49 | % of height |
| Run-up speed loss | synthetic | 30 | 1.89 | 2.13 | 0.936 | +1.84 | 5.09 | % |
| Follow-through | synthetic | 30 | 13.54 | 22.45 | -0.332 | -13.54 | 74.80 | % of stride |
| Front-arm height at FFC | synthetic | 30 | 2.45 | 5.89 | 0.883 | -1.76 | 22.58 | % of height |
| Shoulder counter-rotation | synthetic | 30 | 1.69 | 2.01 | 0.969 | -1.11 | 4.11 | deg |
| Hip-shoulder separation at FFC | synthetic | 30 | 10.61 | 11.85 | -0.931 | -9.56 | 20.54 | deg |
| Shoulder alignment at BFC | synthetic | 30 | 1.72 | 1.94 | -109.536 | -1.58 | 3.83 | deg |
| Hip alignment at BFC | synthetic | 30 | 2.89 | 3.33 | -5801.242 | -2.76 | 5.87 | deg |
| Trunk side-bend at release | synthetic | 30 | 4.19 | 5.62 | 0.664 | -1.41 | 15.45 | deg |
| Head offset from front foot | synthetic | 30 | 3.35 | 4.55 | 0.426 | -1.03 | 12.51 | % of height |

## Other scores

| Task | Metric | Value | n | Data |
|---|---|---|---|---|
| Release timing (learned BiLSTM) | within +-1 frame | 75.3% | 255 | real |
| Release timing (learned BiLSTM) | within +-2 frame | 85.9% | 255 | real |
| Release timing (learned BiLSTM) | within +-5 frame | 96.5% | 255 | real |
| Release timing (learned BiLSTM) | MAE (ms) | 42.7 | 255 | real |
| Release timing (rules) | within +-1 frame | 48.2% | 255 | real |
| Release timing (rules) | within +-2 frame | 51.8% | 255 | real |
| Release timing (rules) | within +-5 frame | 55.3% | 255 | real |
| Release timing (rules) | MAE (ms) | 162.2 | 255 | real |
| Bowler picked correctly | learned selector | 88.2% | 85 | real |
| Bowler picked correctly | old rule | 71.8% | 85 | real |
| Bowler picked correctly | tracker ceiling | 95.3% | 85 | real |

## Notes

- Synthetic = bowlers from the built-in generator with exactly known answers (no real labels exist for faults or joint angles). Real = the labelled match-footage dataset's held-out test videos, and for legality the 36 expert-labelled clips of the Illegal Bowling Action dataset.
- Legality is 2D video screening, not the ICC 3D test; injury risk is a rule-based estimate, not medical advice.
