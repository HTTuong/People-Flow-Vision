# Error analysis: where the count goes wrong

Run 1, three models, count at confidence 0.25. Numbers: `results/analysis/density_compare.json`, made from each run's `per_frame.csv` by

```
python -m src.analysis.density --compare docs/images/density_compare.png \
  --names "Baseline (COCO)" "Fine-tuned MOT17 (run 1)" "+ overhead (run 1)" \
  --panel "MOT17 test (04, 09)" results/baseline_yolo26n_gpu results/finetuned_yolo26n_gpu results/finetuned_overhead_yolo26n_gpu \
  --panel "Overhead test (4 WEPDTOF videos)" results/overhead_baseline_yolo26n_gpu results/overhead_finetuned_yolo26n_gpu results/overhead_finetuned_overhead_yolo26n_gpu
```

![Count error by crowd density](images/density_compare.png)

| Test set | People in frame | Frames | Baseline MAE | Fine-tuned MAE | + overhead MAE |
|---|---|---|---|---|---|
| MOT17 | 0-5 | 48 | 3.0 | 0.7 | 1.1 |
| MOT17 | 6-15 | 477 | 1.7 | 1.2 | 1.6 |
| MOT17 | 16+ | 1050 | 27.6 | 25.4 | 23.8 |
| Overhead | 0-5 | 92 | 4.6 | 3.4 | 0.9 |
| Overhead | 6-15 | 458 | 6.3 | 6.2 | 1.6 |
| Overhead | 16+ | 232 | 21.4 | 21.8 | 10.4 |

## What it shows

1. **The count error is almost all in crowds, and it is always too few.** In every 16+ bin the mean signed error equals minus the MAE: no frame is overcounted. On MOT17 the 16+ frames are all of MOT17-04, a crowded square filmed from a high viewpoint, where far people are small at imgsz 640. Density and scene are the same thing here, so this cannot tell "many people" apart from "small people"; a test set with a close-up crowd would.
2. **Below 16 people, the MOT17 fine-tune counts better than the baseline** (0.7 against 3.0 people with 0-5 in frame), even though its mAP is lower. The baseline overcounts sparse MOT17-09 frames (+3.0 mean error): probably reflections and people on posters; I have not looked at those frames yet, so this is a guess to check, not a finding.
3. **From above, only the overhead-trained model works,** in every density bin. COCO and MOT17 have few people seen from straight above; the fisheye distortion at the edge of the image makes it worse.

## What I would try next, cheapest first

- Choose the count threshold on the validation sequence instead of the fixed 0.25: every model undercounts, so a lower threshold would likely lower MAE; it must be chosen on validation, never on test.
- Larger input (imgsz 960 or 1280) or tiling for far, small people, timed on the target device first (journal 08: 640 is already 15 FPS on 2 CPU cores).
- More crowded training scenes (MOT20, CrowdHuman), after checking their licences.
- Look at the worst frames of each bin before changing anything: a number says where it fails, only the frames say why.
