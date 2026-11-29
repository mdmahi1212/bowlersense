"""Real-footage robustness: overlapping duplicate tracks, finding a picked person again,
the ball leaving the hand, cut-off deliveries and impossible elbow readings."""

from __future__ import annotations

from bowlsense.analysis.legality import assess_legality
from bowlsense.config import load_settings
from bowlsense.detect.person import PersonTrack, match_anchor, stitch_tracks, track_at
from bowlsense.phases.ball_release import release_from_distances
from bowlsense.pipeline import cut_off_warnings
from bowlsense.pose.smoothing import clean_sequence
from synth.skeleton_gen import SynthParams, generate


def _track(tid: int, frames: range, x0: float, width: float) -> PersonTrack:
    boxes = [(x0 + f, 100.0, x0 + f + width, 500.0) for f in frames]
    return PersonTrack(track_id=tid, frames=list(frames), boxes=boxes, confs=[0.9] * len(frames))


def test_overlapping_duplicate_track_is_joined() -> None:
    """The tracker gave the bowler a second, wider box (limbs spread) for a few frames."""
    a = _track(1, range(0, 100), 100, 95)
    b = _track(2, range(94, 300), 100, 190)  # same spot, wider; 6 shared frames
    out = stitch_tracks([a, b], max_gap_frames=25, max_overlap_frames=12)
    assert len(out) == 1 and out[0].frames == list(range(0, 300))


def test_two_people_side_by_side_are_not_joined() -> None:
    a = _track(1, range(0, 100), 100, 95)
    b = _track(2, range(94, 300), 600, 95)  # overlapping in time, elsewhere in the frame
    assert len(stitch_tracks([a, b], max_gap_frames=25, max_overlap_frames=12)) == 2


def test_picked_person_found_again_after_retracking() -> None:
    tracks = [_track(7, range(0, 200), 100, 95), _track(9, range(0, 200), 700, 95)]
    assert track_at(tracks, 50, (150, 100, 245, 500)) == 7
    assert track_at(tracks, 50, (750, 100, 845, 500)) == 9
    assert track_at(tracks, 50, (1200, 100, 1295, 500)) is None


def test_release_is_the_last_frame_the_ball_is_in_the_hand() -> None:
    s = load_settings().phases
    h = 500.0
    dist = {10: 8.0, 11: 9.0, 12: 10.0, 13: 70.0, 14: 130.0, 15: 190.0}  # leaves after 12
    assert release_from_distances(dist, h, s) == 12
    assert release_from_distances({10: 8.0, 11: 9.0}, h, s) is None  # never seen leaving


def test_cut_off_delivery_is_warned() -> None:
    s = load_settings()
    seq = clean_sequence(generate(SynthParams(fps=120)).sequence, s.pose)
    from bowlsense.pipeline import analyze_delivery, delivery_metrics
    from bowlsense.render.clipping import ClipWindow

    d = analyze_delivery(seq, s)
    w = ClipWindow(start=0, stop=d.phases.release + 1, release=d.phases.release)
    cut = delivery_metrics(0, d, seq, w, {}, s)
    assert cut_off_warnings([cut], 120.0)
    ok = delivery_metrics(0, d, seq, ClipWindow(start=0, stop=len(seq.frames), release=0), {}, s)
    assert not cut_off_warnings([ok], 120.0)


def test_impossible_elbow_reading_is_low_confidence() -> None:
    s = load_settings()
    r = generate(SynthParams(elbow_extension_deg=22.0, fps=120.0))
    seq = clean_sequence(r.sequence, s.pose)
    leg = s.legality.model_copy(update={"screen_max_plausible_deg": 10.0})
    res = assess_legality(seq, r.phases, leg)
    assert res.measured and res.verdict == "not_legal" and res.confidence == "low"
    assert "beyond what an elbow can straighten" in res.verdict_text


def test_hidden_shoulders_in_runup_do_not_abort_the_analysis() -> None:
    """A clip where the shoulders are never seen in the run-up still analyses: alignment and
    the rotation driver are "not measured" instead of failing the whole delivery."""
    from bowlsense.pipeline import analyze_delivery

    s = load_settings()
    r = generate(SynthParams(fps=120, view="front"))
    cut = r.phases.bfc
    frames = [
        f.model_copy(update={"keypoints": {
            k: (None if i < cut and k.endswith("shoulder") else v) for k, v in f.keypoints.items()
        }})
        for i, f in enumerate(r.sequence.frames)
    ]  # fmt: skip
    seq = r.sequence.model_copy(update={"frames": frames})
    d = analyze_delivery(seq, s)  # must not raise
    assert (d.injury.overall is None or d.injury.overall >= 0) and d.legality.verdict in (
        "legal",
        "not_legal",
        "cannot_judge",
    )


def test_unmeasurable_technique_is_none_not_an_error() -> None:
    from bowlsense.analysis.faults import assess_faults

    s = load_settings()
    r = generate(SynthParams(fps=120))
    seq = clean_sequence(r.sequence, s.pose)
    empty = seq.model_copy(update={"frames": [
        f.model_copy(update={"keypoints": dict.fromkeys(f.keypoints)}) for f in seq.frames
    ]})  # fmt: skip
    rep = assess_faults(empty, r.phases, 300.0, s)
    assert rep.technique_score is None and rep.faults == [] and rep.not_measured


def test_match_anchor_survives_one_bad_frame() -> None:
    """A pick matched over several sampled frames: one missed anchor must not drop it."""
    tracks = [_track(7, range(0, 200), 100, 95), _track(9, range(0, 200), 700, 95)]
    # person 9's box overlaps nothing: no match at all
    assert match_anchor(tracks, [(f, (1200, 100, 1295, 500)) for f in (0, 50, 100)]) is None
    # mostly-good anchors with one off-frame still resolve to track 7
    good = [(f, (150, 100, 245, 500)) for f in (0, 50, 100, 150)]
    assert match_anchor(tracks, good) == 7
    # a mixed bag: three anchors on 7 and one that only overlaps 9 wins on votes
    mixed = [*good, (50, (750, 100, 845, 500))]
    assert match_anchor(tracks, mixed) == 7


def test_release_gate_falls_back_to_highest_wrist() -> None:
    import numpy as np

    from bowlsense.phases.heuristic import release_gate

    shoulder = np.tile([0.0, 100.0], (20, 1))
    wrist = np.stack([np.zeros(20), 110.0 + np.abs(np.arange(20) - 10) * 5], axis=1)  # never above
    gate, fallback = release_gate(wrist, shoulder)
    assert fallback and gate[10] and not gate[0]
    wrist[10, 1] = 80.0  # now above the shoulder once
    gate, fallback = release_gate(wrist, shoulder)
    assert not fallback and gate.sum() == 1


def test_close_up_height_from_upper_body() -> None:
    from bowlsense.geometry.body import estimate_height_px

    s = load_settings()
    seq = generate(SynthParams(fps=120, height_px=300.0)).sequence
    no_legs = seq.model_copy(update={"frames": [
        f.model_copy(update={"keypoints": {
            k: (None if any(p in k for p in ("ankle", "knee", "heel", "toe")) else v)
            for k, v in f.keypoints.items()}})
        for f in seq.frames
    ]})  # fmt: skip
    est = estimate_height_px(no_legs, s.body)
    assert est.method in ("torso", "arm") and abs(est.height_px - 300.0) / 300.0 < 0.25
