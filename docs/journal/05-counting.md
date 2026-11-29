# 05 Line-crossing counter

## Goal

Count people going in and out across a virtual line, without double counting someone who stands on the line, and with output that contains counts only. Maps to the job: "understand people flow in real time, without identifying anyone".

## What I did

- `src/counting/line.py`: pure logic. The line, the signed distance of a point to it, a hysteresis band, and a `LineCounter` that keeps one decided side per track and turns side changes into crossings. Also per-minute aggregation and the box anchor point (centre for a top-down camera, feet for a street-level one).
- `config/line.yaml` and `src/counting/config.py`: the line in fractions of the image, checked before a run.
- `src/count_video.py`: YOLO26n + ByteTrack through Ultralytics (`model.track`), each track's anchor point into the counter, JSON out. `--save-video` writes a demo with people pixelated and refuses to run without `--blur`.
- `src/counting/gt_crossings.py`: the same counter fed with MOT17's labelled tracks, as ground truth.
- `src/evaluate_counting.py`: both on each test sequence, with `config/lines/MOT17-04.yaml` and `MOT17-09.yaml`.
- Tests first for the logic: `tests/unit/test_line.py` (30 cases), then `tests/unit/test_gt_crossings.py`, `tests/privacy/test_privacy.py` and the end-to-end clip test.

## Why this way

- **Logic separate from the model.** Every rule (jitter, touch without crossing, lost and found tracks, the segment's ends) is tested with exact numbers in milliseconds. With the model in the loop, a failing count could be the detector, the tracker or the rule.
- **Ground truth from MOT17 track ids, through the same counter.** Then the comparison holds the line and the rule equal, and the difference is detection plus tracking.
- **Alternatives considered:** Ultralytics' own `ObjectCounter` solution counts crossings too, but it has no hysteresis band and mixes drawing with counting; a small own counter is easier to test and to explain. Counting by zone occupancy (people inside a polygon) answers a different question, "how full", which per-frame count MAE already covers.

## Result

- On a made-up clip (one person cut from a sample image walking down across the middle line, `src/sample_clip.py`): `{"in": 1, "out": 0, "net": 1}`, crossing at frame 26 of 50, with YOLO26n on CPU. This is a smoke test, not a quality number.
- The unit test without hysteresis: the same jitter that is one crossing with the band is 3 "in" and 2 "out" without it.
- MOT17 test sequences against ground-truth crossings (Colab T4, `results/counting_{baseline,finetuned}_yolo26n_gpu/counting.json`): labelled tracks give 8 in / 7 out on MOT17-04 and 1 in / 10 out on MOT17-09, 26 crossings. The baseline counts 8/5 and 1/8 (|error| 4 of 26), the run-1 fine-tune 7/5 and 1/8 (5 of 26). Every miss is a crossing not counted, never an extra one: lost tracks in the crowd, not double counts.
- Overhead test videos (`results/counting_overhead_*`): only 13 labelled crossings, 12 of them in one video, and no model counted more than 2. Too few crossings to judge; the line in the middle of the room is not where people cross.

## What surprised me / what went wrong

- My own first expectation in the no-band test was wrong (I wrote 4 in and 3 out; the sides `- - + - + - + +` give 3 in and 2 out). The code was right; I fixed the test after counting the sides one by one. A test with a wrong expected value is a bug too.
- Ultralytics' `track()` lowers the detection threshold to 0.1 by default, because ByteTrack needs the low-score boxes for its second matching round. The counter's `--conf` default follows that.

## Concepts to understand

Tracking by detection, ByteTrack, id switches, per-frame vs line counting, hysteresis: `docs/concepts.md` sections 6, 7 and 10.

## Questions a CTO might ask

- **What breaks line counts most?** Id switches on the line: neither id sees both sides. Then crowds, where people hide each other and tracks are lost. Hysteresis does not help with either; a better detector and tracker do.
- **How would you set the band on a real site?** Measure the jitter of tracks of people standing still near the line, and set the band above it, then check that short crossings near the line's ends are still counted.
- **Why the centre of the box from above and the feet from the side?** From above the centre is roughly where the person stands. From the side the centre is at waist height and moves with perspective, while the feet touch the floor where the line is.
