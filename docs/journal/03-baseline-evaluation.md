# 03 Evaluation and the baseline

## Goal

One command that turns weights and a test set into numbers that can be trusted and compared: mAP50, mAP50-95, precision, recall and per-frame count error, overall and per sequence. Then the first numbers: the COCO-pretrained YOLO26n, unchanged. Maps to the job: "evaluation pipelines" and "measure before improving".

## What I did

- `src/evaluate.py`: runs the Ultralytics validator for mAP (confidence 0.001, NMS IoU 0.7, class person only) and its own per-frame counting at confidence 0.25, overall and per sequence. Writes `metrics.json` (with weights hash, versions, machine and git commit), `per_frame.csv` and the config it used.
- `config/eval.yaml`: every setting written out, so two runs differ only where I say.
- Baseline on Colab (Tesla T4): `python -m src.evaluate --weights weights/yolo26n.pt --name baseline_yolo26n_gpu --set device=0`.

## Why this way

- **Two confidence thresholds.** mAP needs every box down to 0.001, because it averages precision over all recall levels; a count needs one decision per box, so it uses one threshold (0.25, the Ultralytics default, not tuned).
- **Per-sequence numbers next to the overall one.** Two test sequences with 1,050 and 525 frames: the mean is mostly MOT17-04. Each one shown separately keeps that visible.
- **Alternatives considered:** pycocotools (the reference mAP, but another conversion step and another place for a bug); writing mAP myself (more to explain, more to test, no gain).

## Result

COCO YOLO26n on MOT17-04 + 09, 1,575 frames (`results/baseline_yolo26n_gpu/metrics.json`):

| | mAP50 | mAP50-95 | Precision | Recall | Count MAE (mean people) |
|---|---|---|---|---|---|
| All | 0.683 | 0.414 | 0.76 | 0.56 | 19.0 (29.9) |
| MOT17-04 | 0.718 | | | | 27.6 |
| MOT17-09 | 0.840 | | | | 1.8 |

Overall mAP50 (0.683) is lower than both sequences' (0.718, 0.840): pooling ranks all boxes of both sequences together, so it is not the mean of the two.

## What surprised me / what went wrong

- **The first version reported mAP 0 and did not fail.** The converter links images instead of copying them; I wrote the image list with resolved paths, which point into the raw MOT17 folder. The validator finds labels by replacing `images/` with `labels/` in the path, found none, warned, and scored every box as a false positive. I caught it in a local check with one image whose labels I knew, before the Colab run. The fix is one word (`absolute()` instead of `resolve()`); the test that guards it fails on the old code (`tests/model/test_smoke.py`).
- **A strong baseline.** I expected COCO weights to do worse on MOT17. Its recall is the weak part (0.56): it misses far, small and hidden people, which MOT17 labels when at least 25 % is visible.

## Concepts to understand

IoU, precision, recall, mAP50 vs mAP50-95, confidence threshold, NMS: `docs/concepts.md` section 2.

## Questions a CTO might ask

- **Why is your count threshold 0.25?** It is the default, not a choice. Every model undercounts, so it is probably too high; the right one is chosen on the validation sequence, never on test.
- **mAP 0.68 sounds good. Is the count good?** No: 19 people per frame off with 30 there. mAP rewards ranking, the count needs one decision per box; they answer different questions.
- **How would you know the evaluation itself is right?** A case with a known answer: one image, labels from the model's own boxes, mAP must be near 1. That test exists because the first version was wrong.
