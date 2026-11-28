# People Flow Vision

[![CI](https://github.com/HTTuong/People-Flow-Vision/actions/workflows/ci.yml/badge.svg)](https://github.com/HTTuong/People-Flow-Vision/actions/workflows/ci.yml)

Privacy-first people detection, tracking and line counting with a small YOLO model, and the data, evaluation and test pipelines around it. A COCO-pretrained YOLO26n is evaluated and fine-tuned on MOT17 with a split by video, then tested on a camera looking down, where street-level training data stops working well. Output is counts and anonymous track ids only; any saved demo video has people pixelated.

> Status (2026-11-28): code, tests and CI are done; the MOT17 and own-data results are being produced. Every number below comes from a file in `results/`; anything not measured says so.

## Results

| Model | Test data | mAP50 | mAP50-95 | Count MAE (people per frame) | Line in/out error |
|---|---|---|---|---|---|
| YOLO26n, COCO weights (baseline) | MOT17-04 + 09 | not measured yet | | | |
| YOLO26n fine-tuned on MOT17 | MOT17-04 + 09 | not measured yet | | | |
| Baseline | own top-down test clip | not measured yet | | | |
| Fine-tuned | own top-down test clip | not measured yet | | | |
| Fine-tuned + own data | own top-down test clip | not measured yet | | | |

Data: MOT17 training sequences, split by sequence: train MOT17-05, 10, 11, 13; validation MOT17-02; test MOT17-04 and 09 ([D-02](docs/decisions.md#d-02-split-by-sequence-not-by-frame)). Fine-tuning: 30 epochs, imgsz 640, seed 0, on a free Colab GPU ([notebook](notebooks/train.ipynb)).

### Accuracy vs speed (CPU, batch 1)

Speed on Intel Xeon @ 2.10GHz, 2 cores, 100 timed frames after 10 warm-up frames ([results](results/speed_yolo26n_sample_images/speed.json), [journal](docs/journal/08-speed.md)). This first table is timed on the two Ultralytics sample images; it will be redone on MOT17 frames with mAP50 and count MAE per size.

| imgsz | Format | ms per frame | FPS | File size | mAP50 | Count MAE |
|---|---|---|---|---|---|---|
| 320 | PyTorch | 23.5 | 42.5 | 5.5 MB | not measured yet | |
| 320 | ONNX Runtime | 19.3 | 51.8 | 9.8 MB | not measured yet | |
| 640 | PyTorch | 66.3 | 15.1 | 5.5 MB | not measured yet | |
| 640 | ONNX Runtime | 67.3 | 14.9 | 9.9 MB | not measured yet | |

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

GitHub Actions runs ruff and all tests that need no dataset on every push, keeps the JUnit reports, and builds and runs the CPU Docker image. A nightly [quality gate](.github/workflows/quality_gate.yml) evaluates the fine-tuned model on the held-out MOT17 sequences and fails if mAP50 or count MAE is worse than [config/quality_gates.yaml](config/quality_gates.yaml). Small fixtures only show that nothing broke; quality is measured on held-out data.

## Limitations and next steps

- Two test sequences from one dataset: the numbers carry wide uncertainty.
- MOT17 is street level; the own top-down set is small and from one building.
- Speed is measured on a cloud CPU, not on an edge device.
- Not done yet: tracking metrics (IDF1, id switches), INT8, a model card.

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
- YOLO26n weights: Ultralytics, AGPL-3.0; downloaded, not included.
- Built with Claude Code as a pair programmer; every result was run and checked, and the journal records what went wrong.
