# 01 Environment and project skeleton

## Goal

Know what the machines can and cannot do before planning, and set up a repo where every later step is tested from the start. Maps to the job: "build and automate data, evaluation and testing pipelines".

## What I did

- Checked the work machine: `uname -a`, `python3 --version`, `nproc`, `free -h`, `df -h`, `nvidia-smi`, and which websites can be reached (`curl -I` to PyPI, GitHub, motchallenge.net, COCO, Hugging Face, the PyTorch wheel index). Results in `docs/PLAN.md`.
- Read the current versions from PyPI and the GitHub Actions READMEs on 2026-11-28.
- Installed the pinned stack in a virtual environment and ran YOLO26n once on a sample image.
- Created the repo: `pyproject.toml` (pinned versions, ruff, pytest markers), `.gitignore`, `LICENSE` (AGPL-3.0), `config/`, `src/`, `tests/`.

## Why this way

- **A plan from facts.** There is no GPU and the dataset site is blocked from both machines I can use. That decided the plan: training on a free Colab GPU, evaluation and speed tests on CPU (the realistic setting for an edge device anyway), and a manual download of MOT17. Alternative: a paid cloud GPU; not needed for a 30-epoch fine-tune of a 2.4M-parameter model.
- **Pinned versions.** A result is only reproducible with the same library versions; Ultralytics changes defaults between versions.
- **Tests from the first commit.** The data converter and the line counter were written with their tests, before any model ran, because their mistakes are silent: a wrong box conversion still trains, it just trains on wrong boxes.

## Result

| Measured | Value | Source |
|---|---|---|
| CPU | Intel Xeon @ 2.10GHz, 2 cores, 7.8 GiB RAM, no GPU | `docs/PLAN.md` |
| YOLO26n on one 810x1080 image, CPU, after warm-up | about 49 ms inference (first call 15.7 s, which loads and prepares the model) | this journal, run of 2026-11-28 |
| Tests at the end of this step | 115 passed | `pytest` |

The 49 ms is one image, two runs; it is not a benchmark. The real speed table comes from `src/benchmark.py` (step 08).

## What surprised me / what went wrong

- **YOLO26 has no DFL loss.** The brief asks to read box, cls and dfl loss curves. YOLO26 removed Distribution Focal Loss; its training log has `box_loss`, `cls_loss` and `l1_loss` instead (seen in `results.csv` of a one-epoch test run). The concepts guide explains both.
- **The first warm-up call is slow** (15.7 s against 49 ms). A speed benchmark must skip the first calls, or it measures loading, not inference.
- **`.gitignore` hid code.** The line `data/` (meant for the downloaded datasets) also matched `src/data/` and `tests/data/`. The converter, the dataset checks and their tests were not in the first commits, and the tests still passed on my machine because the files were there. Found when a `git add` of a new file in `src/data/` was refused. Fixed with `/data/` (top-level only); the first commits were rebuilt before anything was pushed, and every commit was then checked in a clean checkout (`git worktree`), where all of them pass. Lesson: "tests pass on my machine" does not prove the repo contains what the tests need; a clean checkout does.

## Concepts to understand

- Edge vs cloud inference, and why CPU speed matters here: `docs/concepts.md`, "Edge deployment".
- Why results need pinned versions and a stored config: `docs/concepts.md`, "ML testing".

## Questions a CTO might ask

- **Why not train on CPU, since you test on CPU?** One epoch over 3141 images at 640 px would take hours on 2 cores. Training is a one-off cost on a GPU; inference is the cost paid on every device, every second, so that is where CPU numbers matter.
- **How do you know a result can be reproduced?** Each result folder stores the config, the weights hash, the library versions, the CPU and the git commit (`src/runinfo.py`). Seeds are fixed. GPU training is still not bit-exact, so a rerun gives close, not identical, numbers.
- **What did the `.gitignore` bug teach you?** That a green test run is only as good as the checkout it ran on. CI on a fresh clone is the check that would have caught it; that is why CI exists in this repo from the start.
