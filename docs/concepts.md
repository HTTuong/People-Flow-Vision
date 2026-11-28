# Concepts: the study book

Each concept in plain words, with an example from this project. Numbers come from files in `results/` or from a journal entry; anything not measured says so.

Contents: [Detection](#1-object-detection-basics) · [Metrics](#2-iou-precision-recall-map-nms) · [Training](#3-training) · [Data](#4-data) · [Domain gap](#5-domain-gap) · [Tracking](#6-tracking) · [Counting](#7-counting) · [Edge](#8-edge-deployment) · [Synthetic data](#9-synthetic-data) · [Privacy](#10-privacy-by-design) · [ML testing](#11-ml-testing)

---

## 1. Object detection basics

**A bounding box** is the smallest rectangle around an object. Two common ways to write it:

- corners: `x1, y1, x2, y2` in pixels (what the model returns: `result.boxes.xyxy`);
- MOT17: `left, top, width, height` in pixels, counted from 1 (the first pixel is 1, not 0).

**YOLO label format** is one text file per image, one line per object: `class cx cy w h`, where `cx, cy` is the centre and every value is divided by the image width or height, so it is between 0 and 1. Example from `src/data/convert.py`: a MOT17 box `left=101, top=201, width=50, height=100` in a 1000 x 500 image becomes `0 0.125 0.5 0.05 0.2`. Normalised values make the label independent of the image size. A frame with nobody in it gets an empty file, which is a label too: "nobody here".

**What the model outputs.** For each image, a list of candidate boxes, each with 4 coordinates and a score per class. The score says how sure the model is that the box holds an object of that class. YOLO26n was trained on COCO, which has 80 classes; person is class 0. This project keeps only class 0 (`classes=[0]`).

**Anchors vs anchor-free.** Older YOLO versions (v2 to v5) started from a fixed set of box shapes ("anchors") at each position and predicted small corrections to them; the anchors had to be tuned to the dataset. Newer ones (v8, 11, 26) are anchor-free: at each position of a grid the model predicts the distances from that point to the four box edges directly. Fewer settings to tune, and it works for shapes the anchors did not expect, such as a person seen from above (a round blob, not a tall rectangle).

**Box loss in YOLO26.** YOLOv8 and YOLO11 learn box edges with Distribution Focal Loss (DFL): each edge is predicted as a small probability distribution. YOLO26 dropped DFL, which makes the model simpler to export to edge formats. That is why the training log of this project has `box_loss`, `cls_loss` and `l1_loss` and no `dfl_loss` (seen in `results.csv` of a one-epoch test run; journal 01).

## 2. IoU, precision, recall, mAP, NMS

**IoU (intersection over union)** compares two boxes: the area where they overlap divided by the area they cover together. 1 is the same box, 0 is no overlap. A predicted box "finds" a labelled person when its IoU with that person's box is at or above a threshold, often 0.5. The golden-output test (`tests/model/test_smoke.py`) uses IoU 0.95 to say "the same box as last time".

**Precision and recall**, for one confidence threshold:

- precision = correct boxes / all predicted boxes ("when it says person, how often is it right");
- recall = found people / all labelled people ("how many people did it find").

A lower threshold finds more people (recall up) and also more false ones (precision down).

**PR curve and AP.** Sort all boxes by confidence and walk down the list: at each step precision and recall change. Plotting precision against recall gives the PR curve; the area under it is the average precision (AP), one number for all thresholds at once. With one class, mAP (mean AP over classes) equals AP.

**mAP50 vs mAP50-95.** mAP50 counts a box as correct when IoU >= 0.5: "did it find the person, roughly". mAP50-95 averages AP over IoU thresholds 0.5, 0.55, ... 0.95: "did it find the person and draw the box tightly". For counting, mAP50 matters more: a loose box still counts the person once. For measuring where a person stands, tight boxes matter.

**Confidence threshold.** The score at or above which a box is kept. This project uses two (docs/decisions.md D-07): 0.001 to compute mAP (the curve needs every box) and 0.25 to count (one yes or no per box).

**NMS (non-maximum suppression).** A detector proposes several overlapping boxes for one person. NMS keeps the box with the highest score and removes the others that overlap it by more than an IoU threshold (0.7 here, `config/eval.yaml`). In a crowd, two people standing close can overlap more than that, and NMS removes one of them: one reason counts fall short in crowds. YOLO26 also has an optional NMS-free head; this project uses the default head with NMS (the model's `end2end` flag is False in Ultralytics 8.4.220, journal 01).

## 3. Training

**Transfer learning and fine-tuning.** Start from weights that already learned to see (COCO: 118k images, 80 classes) and continue training on your own data. The early layers already detect edges and shapes; fine-tuning mostly adapts the later layers to the new data. It needs far less data and time than training from zero.

**Epoch, batch size, learning rate.**

- One epoch = the model has seen every training image once. Here: 30 epochs over 3141 frames (`config/train_yolo26n.yaml`).
- Batch size = images per update step (16). Bigger batches give smoother updates and need more GPU memory.
- Learning rate = how big a step each update takes. Too high and training jumps around; too low and it barely moves. Ultralytics picks the optimizer and starting rate (`optimizer: auto`) and lowers the rate over the epochs.

**Freezing layers.** Frozen layers keep their weights; only the rest learns. It protects what the model already knows when the new data is small, and it is faster. Here nothing is frozen (D-05): the new data looks quite different from COCO.

**Augmentations** change training images at random, so the model sees more variety than the data has:

- mosaic: four images in one, cut and joined; many people at many scales in one picture;
- horizontal flip: a person walking left is also a person walking right;
- HSV: colour, saturation and brightness changes; MOT17-04 and 10 are at night;
- scale and translate: people at other sizes and positions.

Mosaic is switched off for the last 10 epochs (`close_mosaic`), so the model finishes on whole images like the ones it will see. No vertical flip: street-level people are never upside down (D-06).

**Overfitting** is when the model learns the training images instead of the task: training loss keeps going down while validation results stop improving or get worse. The validation sequence (MOT17-02, a scene not in training) shows it; early stopping (`patience: 10`) stops training after 10 epochs without improvement.

**Reading the curves** (`results/train/yolo26n_mot17/results.csv` and `results.png`, after the Colab run):

- `box_loss`: how far predicted boxes are from labelled ones;
- `cls_loss`: how wrong the class scores are (here: person or background);
- `l1_loss`: a plain distance between predicted and labelled box coordinates (YOLO26);
- train losses should go down; validation losses should go down and then level off. Validation going up while training goes down is overfitting;
- `metrics/mAP50(B)` on validation should rise and level off. The best epoch is saved as `best.pt`.

**Catastrophic forgetting.** Fine-tuning moves the weights towards the new data; what the old weights knew and the new data does not show can be lost. Here: after fine-tuning on four street scenes, overhead mAP50 fell from 0.283 to 0.017 (journal 04). Freezing layers, a small learning rate, or mixing old-type data into training reduce it.

**Why count error and mAP can disagree.** mAP ranks every box by confidence and asks whether it lands on a person; the per-frame count only asks how many boxes are above one threshold. A model can find more people with less exact boxes (count better, mAP worse), or rank well but put the threshold in the wrong place (mAP fine, count off).

## 4. Data

**Ground truth** is the answer the model is measured against: the labelled boxes. It is only as good as the labelling. A missed person in the labels makes a correct detection look like a false alarm.

**Class definition.** "Person" has to be defined before labelling: is a person on a bicycle a person (yes, MOT17 class 2), a reflection (no, MOT17 class 8)? This project's definition is in `config/data_mot17.yaml` and `docs/labelling_guide.md`.

**Visibility and occlusion.** MOT17 gives each box a visibility from 0 to 1: how much of the person is not hidden. This project drops boxes below 0.25 (D-03): a box that is 10 % visible is mostly the person in front, and training on it teaches the model to box other people's backs.

**Data leakage and split by sequence.** Neighbouring frames of a video are nearly the same picture. With random frames in train and test, the test asks about pictures the model has almost seen, and the score says nothing about a new place. So whole videos go into one split (D-02), and two checks enforce it: the config refuses a sequence in two splits, and `src/data/checks.py` checks the files (test: `test_one_sequence_split_across_two_splits_is_caught`).

**Labelling quality.** Missed people are the most common error. A guideline (`docs/labelling_guide.md`) and a second pass looking only for missed people reduce it. With two labellers, measure how often they agree (for example the IoU of their boxes).

**Dataset licences.** MOT17 is CC BY-NC-SA 3.0: non-commercial use, give credit, share what you build from it under the same licence. COCO images come from Flickr with their own licences. A company needs data it may use commercially, which is one reason to collect its own.

## 5. Domain gap

**What it is.** A model trained on one kind of image (the source domain) does worse on another kind (the target domain). MOT17 is filmed at street level: people are tall rectangles, seen from the side. From a camera looking down a person is a head and shoulders, round, smaller, and their shape changes as they walk under the camera.

**How to measure it.** Evaluate the same model, with the same metrics, on both: MOT17 test sequences and the own top-down test clip. The drop is the gap (journal entry for the own data, once the recordings are labelled).

**How to close it:**

1. own data from the target setting, labelled and added to training (this project, small scale);
2. augmentations that match the target: rotations and vertical flips are valid from above;
3. synthetic data for rare cases (section 9);
4. active learning: run the model on unlabelled site video, label the frames where it is least sure or where the count disagrees with a hand count, retrain. Labelling time goes where the model is weakest.

## 6. Tracking

**Tracking by detection.** Detect people in every frame, then link the boxes of one frame to the boxes of the next, so each person keeps one id across frames.

**ByteTrack** (`config/bytetrack.yaml`):

- A **Kalman filter** predicts where each track's box will be in the next frame from its recent motion (position and speed), and corrects the prediction with the box that is matched to it.
- **Matching** pairs predicted track boxes with new detections by overlap (IoU).
- The idea of ByteTrack is **two rounds**: first match tracks with confident boxes (score at or above 0.25); then try to match the tracks left over with low-score boxes (0.1 to 0.25). A partly hidden person often gets a low score; the second round keeps their track alive instead of dropping it.
- A track not matched is kept for `track_buffer` frames (30), so a person hidden for a moment comes back with the same id.
- ByteTrack uses no appearance: it never computes a description of what a person looks like. That fits a system that must not identify people (D-08).

**ID switch:** the tracker gives one person a new id, or swaps ids between two people who cross. **MOTA** sums misses, false boxes and id switches against the number of labelled boxes. **IDF1** measures how long each person keeps the right id. Not measured in this project yet (COULD 11).

## 7. Counting

**Per-frame counting** = the number of people in each frame. Error: mean absolute error (MAE) per frame, `|predicted - labelled|`, averaged (`src/evaluate.py`). It needs no tracking. It answers "how full is the space".

**Line crossing** = how many people went in and out across a line. It needs a track for each person: a side change of one track is one crossing. It answers "how many people came in".

**Hysteresis** (`src/counting/line.py`): a band around the line where nothing is decided. A track must be clearly on one side, then clearly on the other. Without it, a box jittering on the line is counted many times: in `tests/unit/test_line.py`, the same jitter gives 3 "in" and 2 "out" without the band and exactly 1 "in" with it.

**Why id switches break line counts:** a crossing needs the same id on both sides. If the tracker switches the id while the person is on the line, neither id saw both sides, and the crossing is lost (`test_an_id_switch_on_the_line_loses_the_crossing`).

**Crowds.** People hide each other, NMS merges close people, and tracks switch ids more. Counts usually fall short in crowds; `src/analysis/density.py` reports the error per density group (0-5, 6-15, 16+ people per frame).

## 8. Edge deployment

**Edge** means the model runs next to the camera, on a small computer, instead of sending video to a server. Less network, faster answers, and the video does not have to leave the building.

**ONNX** is a file format for neural networks that many runtimes understand. **ONNX Runtime** is a fast engine that runs ONNX files on CPU, GPU or accelerators. The export happens once (`src/benchmark.py`); the parity test checks the exported model finds the same people (`tests/model/test_onnx_parity.py`).

A finding from that test: a PyTorch model in Ultralytics gets the smallest padded rectangle (320 x 256 for a tall photo at size 320), while an ONNX model with a fixed input shape always gets the full square. The boxes then differ (IoU 0.92 on one box). On a device the input shape is a real choice: a fixed shape is simpler and faster to compile, a rectangle wastes fewer pixels.

**Image size vs speed vs accuracy.** The model looks at the frame resized to `imgsz`. A smaller size means fewer pixels and faster inference, and small (far away) people get even smaller and are missed. Measured on this project's work machine (Intel Xeon @ 2.10GHz, 2 cores, batch 1, two sample images; `results/speed_yolo26n_sample_images/speed.json`):

| imgsz | PyTorch | ONNX Runtime |
|---|---|---|
| 320 | 23.5 ms/frame (42.5 FPS) | 19.3 ms (51.8 FPS) |
| 640 | 66.3 ms (15.1 FPS) | 67.3 ms (14.9 FPS) |

The accuracy at each size on MOT17 is in the README speed table once measured.

**FP32 vs INT8.** Weights and activations are normally 32-bit floats. INT8 quantisation stores them as 8-bit integers: about 4 times smaller and often 2 to 4 times faster on hardware made for it, with some accuracy loss, which must be measured. A side note: the `.pt` file here is 5.5 MB because it stores 16-bit weights; the ONNX file is 9.8 MB because it stores 32-bit ones (checked with `onnx`, journal 08).

**Latency vs throughput.** Latency is the time for one frame (what a live camera feels). Throughput is frames per second when frames are batched together, which is higher but adds waiting. Batch 1 here measures latency.

**What a real edge device changes.** An ARM CPU or an NPU instead of a Xeon; a compiled runtime (TensorRT, OpenVINO, a vendor SDK) instead of ONNX Runtime on CPU; power and heat limits that slow the chip down after minutes; several cameras sharing one device. Speed must be measured on the device, over time, not taken from a laptop.

## 9. Synthetic data

Tools like **NVIDIA Omniverse** (Replicator) render 3D scenes with people, cameras and lights, and produce perfect labels for free: every box, every id, even hidden people. Useful for **rare cases** that are hard to film: a very dense crowd, a fall, unusual lighting, a new camera height. **Domain randomisation** changes textures, lights and poses at random, so the model learns what stays the same.

The **sim-to-real gap**: rendered people do not look exactly like real ones. Synthetic data usually helps most mixed with real data, or for pre-training followed by fine-tuning on real data, and the result must be measured on real test data. Not built in this project (theory only, as the brief asks).

## 10. Privacy by design

- **Data minimisation:** keep only what the purpose needs. Here the output is counts, crossing times and track ids that only live for one run (`src/count_video.py`); no images, no crops, no box coordinates.
- **On-device processing:** frames are processed where they are captured and thrown away; only counts leave the device.
- **No identification:** the tracker (ByteTrack) uses motion and overlap, not appearance; nothing that describes a person is computed or stored.
- **Blur and its limits:** the demo video pixelates people (`src/privacy.py`, `--blur`; `--save-video` refuses to run without it). Blur hides who someone is from a casual viewer; it is not anonymisation in a legal sense: body shape, clothes and context can still identify someone, and a person the detector misses is not blurred at all.
- This project does not claim GDPR or EU AI Act compliance; compliance is a legal assessment of a whole system and its use.

Tests: `tests/privacy/test_privacy.py` checks that blurring changes the pixels inside each box and none outside, and that the JSON holds counts and ids only.

## 11. ML testing

| Kind | What it checks | Example here |
|---|---|---|
| Unit | Logic with known answers | box conversion, line crossing, config checks (`tests/unit/`) |
| Data | The dataset before training on it | labels in [0, 1], no image in two splits, split by sequence (`src/data/checks.py`) |
| Model smoke | The model loads and gives outputs of the right shape | `tests/model/test_smoke.py` |
| Golden output | The same input gives the same output as a recorded run, within a tolerance | 4 boxes on `bus.jpg`, IoU >= 0.95, score within 0.02 |
| Parity | Two formats of one model agree | ONNX vs PyTorch, IoU >= 0.98 |
| Quality gate | Metrics on held-out data are not worse than agreed | `src/quality_gate.py`, nightly |

**Why small fixtures are not quality metrics.** One image or a made-up clip says "nothing broke", never "the model is good". Quality is only measured on a held-out test set large enough to mean something, and even 2 sequences is small.

**Flaky ML tests and tolerances.** Another CPU, BLAS library or torch version changes the last digits of a result. A test that demands equality fails for no reason, and people learn to ignore failing tests. So model tests compare within a tolerance (IoU, score difference) chosen from what is normal noise and what is a real change.

**Reproducibility.** Fixed seeds, pinned versions, and the config, weights hash, versions and machine saved next to every result (`src/runinfo.py`).
