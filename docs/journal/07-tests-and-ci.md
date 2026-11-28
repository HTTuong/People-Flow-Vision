# 07 Tests and CI

## Goal

Every part that can be wrong silently has a test, and every push runs them on a clean machine. Maps to the job: "build and automate data, evaluation and testing pipelines", my main strength coming into this project.

## What I did

- Four groups of tests (README, "Testing and CI"): unit, data, model, privacy. Pytest markers separate what needs model weights (`model`), what takes longer (`slow`) and what needs MOT17 on disk (`realdata`, skipped when it is missing).
- `.github/workflows/ci.yml`, two jobs:
  - `test`: CPU-only PyTorch, the pinned project, ruff (lint and format), fast tests, slower model tests, JUnit reports kept as an artifact, model weights cached between runs.
  - `docker`: builds the CPU image, runs it on the made-up sample clip, checks the JSON says one person in, and checks the container does not run as root.
- `.github/workflows/quality_gate.yml`: nightly and on demand, evaluates on the held-out MOT17 sequences and fails against `config/quality_gates.yaml` (step 09 sets the thresholds).

## Why this way

- **Tolerances in model tests.** The golden test allows IoU 0.95 and a score difference of 0.02; the ONNX parity test IoU 0.98 and 0.01. Equality would fail on another CPU or library build for no real reason, and a test that fails for no reason gets ignored.
- **The MOT17 evaluation is not in the per-push CI.** It needs 5.5 GB of data and minutes of compute; it runs nightly instead. Per-push CI must be fast enough that nobody waits for it.
- **Alternatives considered:** a GPU runner (paid, and not what an edge device has); running every test in one job (a Docker problem would hide test results).

## Result

- Tests in the repo after this step: 178 passed locally (Intel Xeon, Python 3.13), 1 skipped (`realdata`, no MOT17 on disk).
- First CI run on GitHub (run 46156502489, commit `ecd4ef4`): `test` passed; `docker` failed. Second run (commit with the fix): both jobs passed.

## What surprised me / what went wrong

- **The Docker image built, then could not find its own sample clip.** In the Dockerfile, `cd weights && <download> && python -m src.sample_clip sample/walk.mp4` kept the `cd` for the second command, so the clip was written to `weights/sample/`. The build log even printed `sample/walk.mp4`, which looked right. Fixed with a subshell `(cd weights && ...)`, an absolute path, and a `test -s` in the build so a missing file fails the build instead of the run. I could not run Docker in my work environment (no daemon), so CI was the first place the image ran: the job that builds and runs it is what caught this.
- Earlier in the project (journal 01): the `.gitignore` rule that hid `src/data` from git and from ruff, and (journal 08) a commit that went in with a failing test because a pipe hid pytest's exit code. Both are reasons CI exists: it runs on a fresh clone, and it uses the exit code of each command.

## Concepts to understand

Unit vs data vs model tests, golden outputs, quality gates, why small fixtures are not quality metrics, flaky ML tests and tolerances: `docs/concepts.md` section 11.

## Questions a CTO might ask

- **Your golden test passes. Does that mean the model is good?** No. It means the model gives the same output as when the golden file was recorded. Quality comes only from held-out data; that is the quality gate's job.
- **How do you stop a flaky model test?** Choose the tolerance from the noise you see between machines, not from a wish; keep the input fixed; set seeds; and when it fails, look at the size of the change before widening the tolerance.
- **What does CI not catch here?** A model that gets slightly worse on real data (the nightly gate does), speed on the real device, and anything about a new site.
