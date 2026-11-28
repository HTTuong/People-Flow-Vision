# 02 Data pipeline: MOT17 to YOLO, split by sequence

## Goal

Turn MOT17's ground truth into labels a YOLO model can train and be tested on, with a documented rule for which boxes count as a person, and a split that cannot leak. Maps to the job: "collect and label ground-truth data", "build data pipelines".

## What I did

- `src/data/download.py`: downloads `MOT17.zip` (5.5 GB) with resume, and unpacks only the FRCNN copy of the 7 training sequences (the zip has each sequence three times with the same images).
- `src/data/convert.py`: reads `gt/gt.txt`, keeps people (classes 1, 2, 7) with visibility at least 0.25, clips boxes to the image, converts 1-based pixel boxes to normalised YOLO lines, writes one label file per frame (empty when nobody is there), and a `conversion_summary.json` that counts every dropped box by reason.
- `src/data/checks.py`: checks a converted dataset: 5 values per line, class 0, values in [0, 1], no degenerate box, box inside the image, every image has a label and the other way round, no image and no sequence in two splits, each sequence in the split the config says.
- `config/data_mot17.yaml`: the rule and the split in one file.
- Tests: `tests/unit/test_convert.py` (box math, the filter rule, which zip entries are unpacked) and `tests/data/` (the whole pipeline on a small fake MOT17 built in a temp folder, and each check catching the mistake it is for).

Commands:

```
python -m src.data.download --zip <MOT17.zip>   # or without --zip to download
python -m src.data.convert --config config/data_mot17.yaml
python -m src.data.checks --data data/mot17_yolo --config config/data_mot17.yaml
```

## Why this way

- **A fake MOT17 for tests.** The real one is 5.5 GB and cannot be in CI. A fake with the same file layout and the same `gt.txt` columns tests every branch of the converter in under a second, including the cases the real data might not show clearly (a box completely outside the image).
- **Checks as a module, not only as tests.** The same function runs in the tests, in the Colab notebook before training, and by hand. Training on a broken dataset wastes a GPU session and gives numbers that look real.
- **Alternatives considered:** Ultralytics has no MOT17 converter; writing labels by hand from a notebook would leave no tests. Using MOT's own "consider" flag instead of classes was rejected because it drops static people (D-03).

## Result

The conversion of the real MOT17 runs in the Colab notebook (step 4) and on a local copy; its `conversion_summary.json` (boxes kept and dropped per sequence) is added here when it exists. Not measured yet.

## What surprised me / what went wrong

- MOT17 coordinates start at 1, not 0. A box with `left = 1` starts at the first pixel. Converting without subtracting 1 shifts every box by one pixel: small, silent, and wrong. A test pins it (`test_a_box_inside_the_image_is_normalised`).
- Static people (class 7) all have flag 0 in MOT17's ground truth, because the benchmark ignores them. Using the flag to filter would have removed every standing person from a dataset meant to count people.
- See journal 01 for the `.gitignore` rule that kept this code out of the first commits.

## Concepts to understand

YOLO label format, visibility and occlusion, data leakage and split by sequence, dataset licences: `docs/concepts.md` sections 1 and 4.

## Questions a CTO might ask

- **Why drop boxes under 25 % visibility?** A mostly hidden person's box is mostly someone else; training on it teaches the model to put boxes on backs. The cost: the model is not asked to find people who are almost hidden, and the per-frame count ground truth excludes them too. The threshold is in the config, and the summary counts what it drops.
- **How do you know the split does not leak?** Whole sequences per split, refused by the config if a sequence appears twice, and checked again on the files. There is a test that moves one frame of a test sequence into validation and expects the check to fail.
- **What would change with your own site data?** The labelling guide replaces the visibility number; the split becomes per site and per day.
