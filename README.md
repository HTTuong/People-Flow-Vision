# People Flow Vision

[![CI](https://github.com/HTTuong/People-Flow-Vision/actions/workflows/ci.yml/badge.svg)](https://github.com/HTTuong/People-Flow-Vision/actions/workflows/ci.yml)

Privacy-first people detection, tracking and line counting with a small YOLO model, and the data, evaluation and test pipelines around it. A COCO-pretrained YOLO26n is evaluated and fine-tuned on MOT17 with a split by video, then tested on overhead fisheye video, where street-level training data stops working: the honest result so far is that the first fine-tune overfitted, and that overhead training data is what improves counting from above. Output is counts and anonymous track ids only; any saved demo video has people pixelated.

<img src="docs/images/demo.gif" width="320" alt="A pixelated person walks down across a yellow line; the counter changes from in 0 to in 1">

*The counter on the sample clip that CI and the Docker image run: one person (cut from the Ultralytics sample image `bus.jpg` and moved across a plain background), pixelated before the frame is saved, crosses the line once. Made with `python -m src.count_video --video walk.mp4 --line config/line.yaml --blur --save-video demo.mp4`. No dataset video is shown here.*

> Every number below comes from a file in `results/` (Colab, Tesla T4, commits `f0c5433` and `b9c5a9a`); anything not measured says so. Status (2026-11-29): run 1 is complete; experiment 2 (a gentler fine-tune, [D-14](docs/decisions.md)) is prepared and waits for a GPU.

## Results

Three models, two held-out test sets that no model trained on: MOT17-04 and MOT17-09 (street level, 1,575 frames), and 4 WEPDTOF overhead fisheye videos (782 frames, every 5th). mAP at confidence 0.001; count MAE = people per frame missed or added, at confidence 0.25; line error = |in error| + |out error| against crossings of the labelled tracks.

| Model | Test data | mAP50 | mAP50-95 | Count MAE (people/frame) | Line in/out error |
|---|---|---|---|---|---|
| YOLO26n, COCO weights (baseline) | MOT17-04 + 09 | **0.683** | **0.414** | 19.0 (of 29.9) | **4** of 26 crossings |
| Fine-tuned on MOT17 (run 1) | MOT17-04 + 09 | 0.519 | 0.285 | 17.3 | 5 of 26 |
| Fine-tuned on MOT17 + overhead (run 1) | MOT17-04 + 09 | 0.438 | 0.219 | **16.4** | not run |
| Baseline | overhead test videos | **0.283** | 0.082 | 10.6 (of 11.9) | 13 of 13 |
| Fine-tuned on MOT17 (run 1) | overhead test videos | 0.017 | 0.008 | 10.5 | 13 of 13 |
| Fine-tuned on MOT17 + overhead (run 1) | overhead test videos | 0.243 | **0.092** | **4.1** | **11** of 13 |

What this shows ([journal 04](docs/journal/04-first-fine-tune.md)):

- **The first fine-tune overfitted and is worse than the baseline on detection.** Training loss fell every epoch while validation loss rose after about epoch 12; the model learned 4 street scenes, not people. The nightly quality gate protects the baseline for this reason, and fails the run-1 fine-tune.
- **It also forgot the overhead view** (mAP50 0.283 to 0.017): street-level fine-tuning replaced what the COCO weights knew.
- **Adding overhead training videos is what helps counting from above:** count MAE 10.6 to 4.1 people per frame. The baseline finds about 1 of the 12 people in an overhead frame at confidence 0.25; the overhead-trained model about 9.
- **Every model undercounts the crowded MOT17-04** (24 to 28 of 41 people per frame missed): far people are a few pixels tall at imgsz 640.
- **The overhead line counts are too few to judge** (13 labelled crossings, 12 in one video); a site's real doorway line would be crossed far more often.

![Count error by crowd density, three models, two test sets](docs/images/density_compare.png)

By crowd density ([error analysis](docs/error_analysis.md)): the count error is almost all in frames with 16 or more people, and always too few.

Data and splits: MOT17 train MOT17-05, 10, 11, 13; validation MOT17-02; test MOT17-04 and 09 ([D-02](docs/decisions.md#d-02-split-by-sequence-not-by-frame)). WEPDTOF: split by video, 4 test, 1 validation, the rest train; rotated boxes become upright ones ([D-12](docs/decisions.md)), so mAP50-95 is low for every model there. Training: [notebook](notebooks/train.ipynb), configs in `config/`, curves in `results/train/*/results.png`.

### Speed (CPU, batch 1)

Intel Xeon @ 2.10GHz, 2 cores, 100 timed frames after 10 warm-up frames, baseline weights ([results](results/speed_yolo26n_sample_images/speed.json), [journal](docs/journal/08-speed.md)). Timed on the two Ultralytics sample images; accuracy at 320 was not measured.

| imgsz | Format | ms per frame | FPS | File size |
|---|---|---|---|---|
| 320 | PyTorch | 23.5 | 42.5 | 5.5 MB |
| 320 | ONNX Runtime | 19.3 | 51.8 | 9.8 MB |
| 640 | PyTorch | 66.3 | 15.1 | 5.5 MB |
| 640 | ONNX Runtime | 67.3 | 14.9 | 9.9 MB |

## How it works

```mermaid
flowchart LR
  A[MOT17 / own clips] --> B[convert + checks<br/>split by video]
  B --> C[train<br/>Colab GPU]
  B --> D[evaluate<br/>mAP, count MAE]
  C --> D
  D --> E[quality gate]
  F[video] --> G[YOLO26n + ByteTrack] --> H[line counter<br/>hysteresis] --> I[JSON counts only]
```

- **Data:** MOT17 boxes become YOLO labels; people are classes 1, 2 and 7, kept when at least 25 % visible ([D-03](docs/decisions.md)); `src/data/checks.py` refuses a dataset with a frame or a video in two splits. Own clips are labelled in Label Studio by a [labelling guide](docs/labelling_guide.md) ([steps](docs/own_data.md)).
- **Training and evaluation:** `src/train.py` and `src/evaluate.py`, each driven by a config stored next to its results with the weights hash, versions and machine.
- **Tracking and counting:** ByteTrack (motion and overlap, no appearance features) gives track ids; a line with a hysteresis band turns side changes into in and out ([D-08, D-09](docs/decisions.md)). On MOT17 the counts are compared with crossings of the labelled tracks.
- **Privacy by design:** the JSON holds counts, crossing times and per-run track ids, no images or boxes; `--save-video` refuses to run without `--blur`. Blurring hides people from a casual viewer; it is not legal anonymisation, and this project makes no compliance claim ([concepts](docs/concepts.md#10-privacy-by-design)).

Why each choice was made: [decisions](docs/decisions.md). What happened at each step, including what went wrong: [journal](docs/journal/).

## Testing and CI

| Tests | What they protect against |
|---|---|
| Unit (`tests/unit`) | wrong box math, the visibility rule, line crossing (both directions, jitter, touch without crossing, track lost and found, id switch), configs that make no sense |
| Data (`tests/data`) | labels outside [0, 1], degenerate boxes, an image or a video in two splits, skipped frames in an own-data import |
| Model (`tests/model`) | the model not loading, wrong output shapes, outputs drifting from a recorded golden run, ONNX disagreeing with PyTorch |
| Privacy (`tests/privacy`) | image data in the output, blur missing inside boxes or changing pixels outside them |

GitHub Actions runs ruff and all tests that need no dataset on every push, keeps the JUnit reports, and builds and runs the CPU Docker image. A nightly [quality gate](.github/workflows/quality_gate.yml) evaluates the model in use (the baseline, checked by hash) on the held-out MOT17 sequences and fails if mAP50 is below 0.66 or count MAE above 20.0 ([config/quality_gates.yaml](config/quality_gates.yaml), from the real run plus a margin). Small fixtures only show that nothing broke; quality is measured on held-out data.

## Limitations and next steps

- Two MOT17 test sequences and four overhead test videos: the numbers carry wide uncertainty; one run per model, one seed.
- The fine-tune has not beaten the baseline yet; experiment 2 (frozen backbone, smaller learning rate) is prepared ([D-14](docs/decisions.md)).
- The count threshold (0.25) was not tuned; every model undercounts, so a threshold chosen on the validation sequence would likely lower count MAE.
- Overhead boxes are upright envelopes of rotated labels; a rotated-box model would fit fisheye images better.
- Speed is measured on a cloud CPU, not on an edge device; accuracy at imgsz 320 is not measured.
- Not done: tracking metrics (IDF1, id switches), INT8, a model card.

## How to run

```
pip install -e ".[dev]"
pytest -m "not realdata"                                       # everything that needs no dataset
python -m src.data.download                                     # MOT17, 5.5 GB (or --zip <file>)
python -m src.data.convert --config config/data_mot17.yaml
python -m src.evaluate --weights weights/yolo26n.pt --name baseline_yolo26n
python -m src.count_video --video clip.mp4 --line config/line.yaml [--blur --save-video demo.mp4]
python -m src.benchmark --sizes 320 640 --name speed
docker build -t people-flow-vision . && docker run --rm people-flow-vision
```

Training: open [notebooks/train.ipynb](notebooks/train.ipynb) in Google Colab, choose a T4 GPU, Run all.

## Licences

- Code: **AGPL-3.0**. The project uses Ultralytics, which is AGPL-3.0; software that uses an AGPL library and is shared must be shared under the AGPL too, so this repo is.
- MOT17: CC BY-NC-SA 3.0 (MOTChallenge), non-commercial; not included, downloaded by script.
- WEPDTOF (Boston University VIP lab): non-commercial use; not included. Cite: Tezcan et al., "WEPDTOF: A Dataset and Benchmark Algorithms for In-the-Wild People Detection and Tracking from Overhead Fisheye Cameras", WACV 2022.
- YOLO26n weights: Ultralytics, AGPL-3.0; downloaded, not included.
- Built with Claude Code as a pair programmer; every result was run and checked, and the journal records what went wrong.
