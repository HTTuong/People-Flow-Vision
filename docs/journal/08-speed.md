# 08 Speed on CPU: PyTorch vs ONNX, imgsz 320 vs 640

## Goal

Know what the model costs on a CPU, the realistic setting for an edge device without an accelerator, and check that the exported model still finds the same people. Maps to the job: "train, evaluate and improve models that run on edge computers".

## What I did

- `src/benchmark.py`: exports ONNX at each size, then times the whole `predict` call (resize, inference, box decoding) at batch 1, after 10 warm-up frames that are not timed, over 100 frames.
- `tests/model/test_onnx_parity.py`: the ONNX model must find the same boxes as the PyTorch model (IoU at least 0.98, score within 0.01).

```
python -m src.benchmark --weights weights/yolo26n.pt --sizes 320 640 --runs 100 --warmup 10 --name speed_yolo26n_sample_images
```

## Why this way

- **Batch 1:** a live camera gives one frame at a time; batching raises frames per second but adds waiting, so it measures throughput, not latency.
- **Warm-up:** the first call took 15.7 s against about 50 ms later (journal 01): it loads and prepares the model.
- **The whole call, not only inference:** on a device, resizing and box decoding cost time too.
- **Alternatives considered:** OpenVINO would likely be faster on an Intel CPU; ONNX Runtime was chosen because it runs on any CPU and on ARM devices, which edge computers often are.

## Result

Intel Xeon @ 2.10GHz, 2 cores, batch 1, 100 timed frames cycling over the 2 Ultralytics sample images (`results/speed_yolo26n_sample_images/speed.json`):

| imgsz | Format | ms per frame (mean) | median | 90th percentile | FPS | File size |
|---|---|---|---|---|---|---|
| 320 | PyTorch | 23.5 | 23.3 | 29.7 | 42.5 | 5.54 MB |
| 320 | ONNX | 19.3 | 18.3 | 24.7 | 51.8 | 9.76 MB |
| 640 | PyTorch | 66.3 | 65.3 | 83.4 | 15.1 | 5.54 MB |
| 640 | ONNX | 67.3 | 64.1 | 80.7 | 14.9 | 9.88 MB |

The accuracy at each size on MOT17 (mAP50, count MAE) is added when the evaluation runs exist, and the table is redone on MOT17 frames. Not measured yet.

## What surprised me / what went wrong

- **ONNX is not faster at 640 here.** At 320 it is about 18 % faster (19.3 against 23.5 ms); at 640 the two are about equal. A likely reason, not measured: at 640 the time is dominated by the convolutions, which both run with optimised CPU kernels, while the per-call overhead that ONNX Runtime saves weighs more at the smaller size. A profile of where the time goes would confirm or refute it.
- **The ONNX file is bigger than the `.pt` file** (9.8 MB against 5.5 MB). The `.pt` stores 16-bit weights; the export stores 32-bit ones (checked: the ONNX initialisers are `FLOAT`, the checkpoint's parameters `float16`).
- **The first parity test failed, and the export was not the cause.** On the tall `bus.jpg` at 320, one box moved to IoU 0.92. The PyTorch path pads the image to the smallest rectangle (320 x 256); the ONNX model has a fixed square input (320 x 320). Different inputs give different boxes. The parity test now uses a square image; a second test records the rectangle-vs-square difference, so it stays visible. On a device, the choice of input shape changes both speed and boxes.
- **A commit went in with this test failing.** My command piped pytest into `tail`, and the pipe returned `tail`'s exit code, not pytest's. Since then every commit command runs with `set -o pipefail`. The commit was corrected before it was pushed.

## Concepts to understand

ONNX, ONNX Runtime, image size vs speed vs accuracy, FP32 vs INT8, latency vs throughput: `docs/concepts.md` section 8.

## Questions a CTO might ask

- **320 or 640 for a ceiling camera?** It depends on how small people are in the frame. From a low ceiling a person fills much of the image and 320 may be enough; from a high one, 640 keeps far people visible. Measure count error per size on site clips, then pick the smallest size that meets the error target at the device's frame rate.
- **Why is this not an edge benchmark?** A cloud Xeon is not an ARM board or an NPU; there is no heat or power limit here. These numbers compare options on one machine; the decision needs the same script on the target device.
- **What would you try next for speed?** INT8 quantisation with calibration on site frames, then the vendor runtime of the device (TensorRT, OpenVINO, an NPU SDK), each with its accuracy measured, not assumed.
