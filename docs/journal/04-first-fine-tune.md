# 04 First full run: the fine-tuned model is worse than the baseline

## Goal

Measure three models on two test sets: YOLO26n with COCO weights (baseline), fine-tuned on MOT17, and fine-tuned on MOT17 plus overhead fisheye videos. Maps to the job: "train, evaluate and improve models", and "analyse model failures and improve them".

## What I did

Colab notebook, Tesla T4, commit `b9c5a9a` (baseline: `f0c5433`; both after the evaluation fix below). Each model was evaluated on the held-out MOT17 sequences (04, 09) and on 4 held-out WEPDTOF overhead videos (call_center, exhibition_setup, kindergarten, repair_store; every 5th frame).

## Result

mAP at confidence 0.001; count MAE is people per frame at confidence 0.25.

| Model | MOT17 mAP50 | MOT17 mAP50-95 | MOT17 count MAE | Overhead mAP50 | Overhead mAP50-95 | Overhead count MAE |
|---|---|---|---|---|---|---|
| Baseline (COCO) | **0.683** | **0.414** | 19.0 | **0.283** | 0.082 | 10.6 |
| Fine-tuned on MOT17 (run 1) | 0.519 | 0.285 | 17.3 | 0.017 | 0.008 | 10.5 |
| + overhead videos (run 1) | 0.438 | 0.219 | **16.4** | 0.243 | **0.092** | **4.1** |

Files: `results/{baseline,finetuned,finetuned_overhead}_yolo26n_gpu/metrics.json`, `results/overhead_*_yolo26n_gpu/metrics.json`, training curves in `results/train/*/results.png`.

Line crossings on MOT17 (labelled tracks vs model, in/out): MOT17-04 8/7 vs baseline 8/5 and fine-tuned 7/5; MOT17-09 1/10 vs 1/8 for both (`results/counting_*_yolo26n_gpu/counting.json`). On the overhead test videos only 13 labelled crossings happened, 12 of them in exhibition_setup, where every model counted 0 or 1: the line through the middle of the room is crossed rarely, so these counts say little (`results/counting_overhead_*`).

## What surprised me / what went wrong

- **Fine-tuning made detection worse.** MOT17 mAP50 fell from 0.683 to 0.519. The training curves show why: training loss fell every epoch (box loss 1.74 to 1.14), validation loss rose after about epoch 12, and validation mAP50 moved between 0.40 and 0.56 without a trend. The model learned the 4 training scenes (about 3,100 frames, neighbouring frames almost the same) instead of people in general. Ultralytics' `optimizer: auto` chose AdamW at learning rate 0.002 and trained all layers, a big step away from COCO weights for this little variety of data.
- **It also forgot the overhead view.** On the overhead videos the MOT17 model fell from 0.283 to 0.017 mAP50: what it learned from street-level scenes replaced what COCO gave it.
- **Overhead data helped counting more than mAP.** Adding the overhead videos cut overhead count MAE from 10.6 to 4.1 people per frame, while mAP50 stayed below the baseline (0.243). Precision fell (0.48 to 0.33) and recall rose (0.24 to 0.32): it finds more people with less confident, less exact boxes. Count error depends on the number of boxes above 0.25, mAP on their ranking and position, so the two can move in opposite directions.
- **Count MAE on crowded MOT17-04 stays high for every model** (24 to 28 of 41 people per frame missed): people far from the camera are only a few pixels tall at imgsz 640.
- **Two pipeline bugs found on the way, both now with a test that fails on the old code:** evaluation silently reported mAP 0 for symlinked images (the image list held resolved paths, so no labels were found), and training wrote `best.pt` under Ultralytics' own `runs/` folder, so the first full run had no fine-tuned model at all. The notebook also kept going after failed `!` commands; every step now stops the run on failure.

## What I do next

Experiment 2 (`config/train_yolo26n_v2.yaml`): freeze the backbone (layers 0-9 keep COCO weights) and a 10x smaller learning rate, fewer epochs. Plus the baseline on the validation sequence, which run 1 lacked: without it I cannot tell from the curves alone whether epoch 1 was already below the starting point.

## Concepts to understand

Overfitting, catastrophic forgetting, freezing layers, why mAP and count error can disagree: `docs/concepts.md` section 3.

## Questions a CTO might ask

- **Your fine-tuned model is worse than the pretrained one. Why ship the pipeline?** The pipeline is what found it: a split by video and a held-out test set showed the drop that training metrics hid. Without the held-out set I would have reported a lower training loss as progress.
- **How would you know you overfit before the test set?** Validation loss rising while training loss falls, from the first run's curves; the patience setting stopped training at epoch 28, but the best checkpoint was still worse than the baseline on test.
- **Why did counting get better while mAP got worse on the overhead data?** Different things are measured: mAP rewards confident, well-placed boxes; per-frame count only needs the right number of boxes above the threshold. For a counting product, count error is closer to what matters; mAP still tells whether the model sees people or guesses.
