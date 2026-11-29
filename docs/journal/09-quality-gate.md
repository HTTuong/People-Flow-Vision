# 09 Quality gate and the model in use

## Goal

A nightly check that fails when the model in use gets worse on held-out data, with thresholds from a real run. Maps to the job: "automate evaluation and testing pipelines".

## What I did

- `src/quality_gate.py` (journal 07) reads `metrics.json` and `config/quality_gates.yaml`; a threshold left empty fails the gate.
- Set the thresholds from the baseline run on a T4: mAP50 at least 0.66 (0.683 minus 0.02), count MAE at most 20.0 (19.0 plus 1 person per frame).
- The weights come from a public URL with their SHA-256 in the config; the workflow checks the hash before evaluating.
- A test: the committed thresholds pass the run they came from and fail run 1's fine-tune (`tests/unit/test_quality_gate.py`).

## Why this way

- **The baseline is the model in use.** Run 1's fine-tune is worse on the test sequences (journal 04), so protecting it would protect the wrong model. When a fine-tune beats the baseline, its weights go to a release and the config changes with them.
- **Margins from noise, not from wishes.** The nightly runs on a CPU, the thresholds come from a GPU; 0.02 mAP50 and 1 person per frame leave room for that and for library updates, and still fail a regression like run 1's (0.519).
- **Hash check.** A URL can start serving different bytes; a gate on unknown weights checks nothing.

## Result

- `python -m src.quality_gate --run results/baseline_yolo26n_gpu`: passed (mAP50 0.6834, count MAE 19.0102).
- `python -m src.quality_gate --run results/finetuned_yolo26n_gpu`: failed, mAP50 0.5190 below 0.66.
- Before this step the nightly workflow failed every night by design (no weights configured); its first run with real thresholds is the next nightly. Not observed yet.

## What surprised me / what went wrong

- The gate was written for "the fine-tuned model". The data said that model should not ship; the gate had to follow the data, not the plan.

## Questions a CTO might ask

- **Why not gate every push?** It downloads 5.5 GB and takes minutes; per-push CI must stay fast. Nightly catches a library or data change within a day.
- **What does the gate not catch?** A new site that looks different from MOT17. That needs site data in the test set, then a gate per site.
