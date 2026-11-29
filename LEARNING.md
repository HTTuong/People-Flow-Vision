# What I built and what I learned

Two pages for a reader with five minutes. Details: [journal](docs/journal/), [decisions](docs/decisions.md), [concepts](docs/concepts.md).

## The system

```mermaid
flowchart LR
  subgraph Data
    A[MOT17<br/>street level] --> C[convert + checks<br/>split by video]
    B[WEPDTOF<br/>overhead fisheye] --> C
  end
  C --> T[train<br/>Colab T4]
  C --> E[evaluate<br/>mAP, count MAE,<br/>by density]
  T --> E
  E --> G[nightly quality gate]
  V[video] --> D[YOLO26n] --> K[ByteTrack] --> L[line counter<br/>hysteresis] --> J[JSON: counts and<br/>anonymous track ids]
  D -. optional demo .-> P[pixelated video]
```

## Key results (run 1, Colab T4; files in `results/`)

| Model | MOT17 test mAP50 | MOT17 count MAE | Overhead mAP50 | Overhead count MAE |
|---|---|---|---|---|
| YOLO26n, COCO weights | **0.683** | 19.0 | **0.283** | 10.6 |
| Fine-tuned on MOT17 | 0.519 | 17.3 | 0.017 | 10.5 |
| Fine-tuned on MOT17 + overhead | 0.438 | **16.4** | 0.243 | **4.1** |

- The first fine-tune **overfitted** (training loss down, validation loss up after epoch 12) and is worse than the COCO model on held-out MOT17; it also **forgot** the overhead view.
- **Overhead training data is what helps counting from above:** 10.6 to 4.1 people per frame off.
- The count error is **almost all in crowds** (16+ people) and always too few.
- CPU speed (2 cores, batch 1): 15 FPS at imgsz 640, 52 FPS with ONNX at 320.
- Three pipeline bugs were caught by checks and tests before they reached a result: mAP silently 0 on linked images, weights saved where nothing looked for them, and a notebook that went on after a failed step.

## Top 5 decisions

1. **Split by video, never by frame** (D-02). Neighbouring frames are near copies; a frame split would have hidden the overfitting that the video split showed.
2. **Measure counting, not only detection** (journal 03, error analysis). mAP and count error moved in opposite directions on the overhead data; the product sells counts.
3. **Ground-truth crossings from labelled tracks through the same counter** (journal 05). The comparison holds the line and the rule fixed, so the difference is detection plus tracking.
4. **Public overhead data instead of my own clips** (D-12). 16 real rooms with labels now, instead of one room labelled by me; rotated boxes became upright ones, at a known cost.
5. **The quality gate protects the baseline, not the fine-tune** (journal 09). The plan said fine-tune; the held-out numbers said no.

## Limitations

- One run per model, one seed; 2 MOT17 test sequences and 4 overhead test videos: wide uncertainty.
- The count threshold (0.25) is not tuned; the fine-tune has not beaten COCO yet (experiment 2, frozen backbone and smaller learning rate, is ready and waits for a GPU).
- Speed on a cloud CPU, not on an edge device; no tracking metrics, no INT8.
- WEPDTOF and MOT17 are non-commercial: this is an evaluation, not a product.

## First month with site data

1. **Week 1:** record 2-3 days at one site with consent and a privacy notice; label 500 frames across hours, light and crowd levels by the labelling guide; agree what "in" means at each door.
2. **Week 2:** baseline on that data, by density and by hour; choose the count threshold on a validation day; check where the line really is crossed.
3. **Week 3:** fine-tune with site frames mixed with MOT17 and WEPDTOF (to avoid forgetting); test on a day and a camera never seen in training.
4. **Week 4:** INT8 export and timing on the real device; a quality gate per site; a weekly check of counts against a manual tally at one door.
