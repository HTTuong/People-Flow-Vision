# Plan

Written on 2026-11-28, before any code. It is updated when the plan changes; the log of changes is at the bottom.

## Goal

A small, finished project that shows the full path of a people-flow vision system: data, labels, training, evaluation, tracking and line counting, edge speed, and the tests and CI around all of it. Every number in the docs comes from a run and points to its file in `results/`.

## Environment (checked 2026-11-28)

| Item | Value |
|---|---|
| Work machine | Cloud Linux container: Ubuntu 24.04.5, Python 3.13.18, 2 CPU cores (Intel Xeon @ 2.10GHz), 7.8 GiB RAM, about 30 GB free disk |
| GPU | None (`nvidia-smi` not found) |
| Second machine | Linux VM on the owner's MacBook (arm64): Python 3.10.12, 4 cores, 33 GB free |
| Network | PyPI and GitHub release files can be downloaded. `motchallenge.net`, `images.cocodataset.org`, Hugging Face and `download.pytorch.org` are blocked from both machines |
| Library versions on PyPI that day | ultralytics 8.4.220, torch 2.15.0, torchvision 0.29.2, onnxruntime 1.32.0, onnx 1.23.2, lap 0.5.14, opencv-python-headless 5.1.0.95 |
| GitHub Actions | actions/checkout@v7, actions/setup-python@v7, actions/upload-artifact@v7 (latest majors in their READMEs) |

What this means:

- **Training runs on a free GPU in Google Colab** (`notebooks/train.ipynb`). Colab has open internet, so it downloads MOT17 itself.
- **Evaluation, counting, export and speed tests run on CPU** in the container or on the MacBook VM, which is also the honest setting for an edge device.
- **MOT17 must be downloaded by hand once** in a browser for the local runs (5.5 GB).

## Dataset

**MOT17** (MOTChallenge), the 7 training sequences, which are the only ones with public ground truth.

- Licence: "Creative Commons Attribution-NonCommercial-ShareAlike 3.0" (motchallenge.net, checked 2026-11-28). Non-commercial portfolio use is allowed with attribution. The data is never committed; `src/data/download.py` fetches it.
- Why MOT17 and not COCO: it is video, so it has track IDs. That makes line-crossing ground truth possible, and the split by sequence is natural. It also has a visibility value for each box, which gives a clear, documented filter rule.
- Fallback: a person-only subset of COCO, if MOT17 cannot be obtained at all.
- Split by sequence (decided in `docs/decisions.md`):
  - test: MOT17-04 (elevated static camera, crowded, night) and MOT17-09 (static camera, medium crowd)
  - validation: MOT17-02
  - train: MOT17-05, 10, 11, 13
  - The test sequences have static cameras, which line counting needs, and they cover low to high crowd density.
- Own data: 1 to 3 minutes of top-down video recorded by the owner (only the owner and people who agreed). Raw video is never committed.

## Model

**YOLO26n**, the smallest model of the newest Ultralytics family (released January 2026, 2.4M parameters per docs.ultralytics.com). Baseline is the COCO-pretrained weights as they are. Fine-tuned is about 30 epochs at imgsz 640 on the train sequences. Fallback: YOLO11n, if YOLO26 export or tracking fails.

## Order of work

MUST first, then SHOULD, then COULD, as in the brief. Docs are written with each step.

1. Repo skeleton, licence (AGPL-3.0, because Ultralytics is AGPL-3.0), CI with ruff and pytest.
2. Data pipeline: download, convert to YOLO format with the visibility rule, split by sequence, data tests.
3. `src/evaluate.py` and the baseline: mAP50, mAP50-95, precision, recall, per-frame count MAE.
4. `src/train.py`, the training config and the Colab notebook. The owner runs it; results come back as files.
5. Line-crossing counter with hysteresis (pure logic, unit tested first), ByteTrack via Ultralytics, the CLI with `--blur`, comparison with ground-truth crossings computed from MOT17 track IDs.
6. Own top-down data: frame extraction, Label Studio setup, labelling guide, importer, domain-gap evaluation, small fine-tune.
7. Model smoke, golden-output and privacy tests.
8. SHOULD: ONNX at imgsz 320 and 640 with CPU speed, error by crowd density, quality gate workflow, CPU Docker image.
9. COULD: tracking metrics, INT8, model card.

## Risks

| Risk | Effect | What I do |
|---|---|---|
| No GPU here | Cannot train locally | Colab notebook; the owner runs it and brings back `results/` and `best.pt` |
| MOT17 blocked here | Local evaluation waits for a manual download | Everything is built and tested on a small synthetic MOT-like set first |
| Owner's recordings come late | Domain-gap step waits | Tools and guide are ready first; the step is marked "not done" in the README if it misses the deadline |
| MOT17 is street level, not top-down | Results on MOT17 do not show the target setting | That is the point of the domain-gap step; said plainly in the README |
| Ultralytics versions change behaviour | Results differ between runs | All versions pinned in `pyproject.toml`; every result folder keeps its config and versions |
| Small test set, one or two sequences | Numbers have wide uncertainty | Said in the limitations; per-sequence numbers are reported, not only the total |
| CPU in a cloud VM is not an edge device | Speed numbers are only indicative | The CPU model is written next to every speed number |

## Out of scope (from the brief)

No web service, no web UI, no lidar, no large models, no synthetic rendering.

## Changes to this plan

- 2026-11-28: first version.
- 2026-11-28: step 6, own top-down data: recording and labelling own clips was replaced by a public overhead fisheye dataset with person boxes and track ids (WEPDTOF, non-commercial), because labelled data from many rooms was available now and own clips would have been one room, a few hundred frames, labelled by me (D-12). The Label Studio tools and guide stay for site data.
- 2026-11-29: run 1 fine-tune overfitted and is worse than the baseline; experiment 2 added (D-14). Colab's free GPU limit was reached, so experiment 2 waits for a GPU; the README reports run 1.

