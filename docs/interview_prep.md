# Interview preparation

Every number here is in `results/`; say where it comes from when asked.

## The 2-minute version

> I built People Flow Vision to show how I would work on privacy-first people counting: not only a model, but the data, evaluation and test pipelines around it.
>
> It takes a small detector, YOLO26n, tracks people with ByteTrack and counts them crossing a line. The counter has a hysteresis band so someone standing on the line is not counted twice. The output is counts and anonymous track ids only; a demo video is saved only with people pixelated.
>
> I evaluated three models on two held-out test sets: street-level MOT17, split by video, and overhead fisheye video from a public dataset, because that is the view a ceiling sensor has. The COCO model scored mAP50 0.68 on MOT17. My first fine-tune on MOT17 scored 0.52: it overfitted four training scenes, which I could see in the training curves, and it forgot the overhead view entirely. Adding overhead training videos cut the overhead count error from 10.6 to 4.1 people per frame.
>
> The part I am proudest of is not a number: the checks. Tests and a known-answer check caught an evaluation that silently reported mAP 0, and the held-out split caught the fine-tune that looked better on training loss. CI runs about 200 tests and a Docker build on every push, and a nightly gate fails if the model in use gets worse.
>
> What I would do first with site data: label a few hundred frames from a real door, tune the count threshold on a validation day, and fine-tune with mixed data so the model does not forget.

## 20 questions a CTO might ask

**Data and evaluation**

1. **Why split by video?** Frames next to each other are near copies. A frame split puts copies in train and test and measures memory, not generalisation. The video split is what showed run 1 overfitting.
2. **Why is the fine-tuned model worse than the pretrained one?** Four training scenes, about 3,100 very similar frames, all layers trained at learning rate 0.002: it learned those scenes. Training loss fell every epoch; validation loss rose after epoch 12. Experiment 2 freezes the backbone and lowers the learning rate tenfold.
3. **Why do mAP and count MAE disagree?** mAP ranks all boxes by confidence; the count uses one threshold. The overhead model finds more people with less exact boxes: count better (10.6 to 4.1), mAP50 lower (0.283 to 0.243).
4. **Is 0.25 the right count threshold?** It is the default, not tuned. Every model undercounts, so it is probably too high. Choose it on the validation set, never on test.
5. **Where does the count fail?** In crowds: frames with 16+ people hold almost all the error, always too few. On MOT17 that is one scene, so crowd size and distance cannot be separated yet.
6. **How do you trust your evaluation code?** A known answer: one image whose labels are the model's own boxes must score mAP near 1. That test exists because the first version scored 0 on linked images.
7. **Why public overhead data and not your own?** 16 real rooms with authors' labels, now, versus one room labelled by me. For a site I would label site data with the labelling guide.
8. **What does mAP50-95 mean for your overhead results?** Little: labels are upright boxes around rotated people, loose at the image edge. mAP50 and the count are fairer there.

**Model, tracking, counting**

9. **Why YOLO26n?** The smallest current Ultralytics model: runs on 2 CPU cores at 15 FPS at imgsz 640. Small enough for an edge device, good enough to measure the pipeline.
10. **Why ByteTrack, not an appearance tracker?** No appearance features means nothing that could re-identify a person, it is fast, and it keeps low-confidence boxes for occluded people. Cost: identity switches in crowds.
11. **How does the line counter avoid double counts?** Each track has a decided side; it changes only after the anchor leaves a band around the line, so jitter on the line is one crossing, not five.
12. **What does an id switch do to the count?** A new id on the far side has no decided side, so it is not counted; a switch exactly at the line can lose a crossing. Every MOT17 miss was a crossing not counted, never an extra one.
13. **Centre or feet as the anchor?** Feet for a street camera (where the person stands), centre from above (the feet are under the person).

**Edge and production**

14. **320 or 640?** 320 is 52 FPS with ONNX on 2 CPU cores, 640 is 15. Accuracy at 320 is not measured yet: measure count error per size on site clips, pick the smallest that meets the target.
15. **Why is the ONNX file bigger than the .pt file?** The checkpoint stores 16-bit weights, the export 32-bit.
16. **What would you do for speed next?** INT8 with calibration on site frames, then the device's own runtime; measure accuracy after each step.
17. **What does CI not catch?** A model slightly worse on real data (the nightly gate does), the speed on the real device, and a new site.

**Privacy and honesty**

18. **Is this GDPR-compliant?** I make no compliance claim. The design stores counts and per-run track ids only, no images, no appearance features; a saved demo must be pixelated. Compliance is a legal assessment of a whole deployment.
19. **What would you not trust in your results?** One seed, one run per model, two MOT17 test sequences, four overhead videos, and 13 labelled overhead crossings. Directions, not decimals.
20. **What did you get wrong?** Three pipeline bugs (silent mAP 0, weights in the wrong folder, a notebook that kept going after failures) and a fine-tune that made the model worse. Each bug has a test that fails on the old code.

## 5 whiteboard topics

1. **IoU, precision, recall, mAP:** draw two boxes, the PR curve, why mAP50-95 punishes loose boxes.
2. **Line crossing with hysteresis:** the signed distance, the band, one track's sides over time.
3. **Train/validation/test by video:** why frames leak, what the curves of run 1 looked like.
4. **The detection-tracking-counting pipeline:** where each error enters and which metric sees it.
5. **Edge trade-offs:** input size vs latency vs small people; FP32, FP16, INT8; batch 1 latency vs throughput.

## Honest gaps

- I have not trained a fine-tune that beats the COCO model yet; experiment 2 is set up, not run.
- No tracking metrics (IDF1, MOTA, id switches) measured.
- No real edge device, no INT8, no TensorRT/OpenVINO experience on hardware.
- Fisheye geometry: I used upright envelopes; I have not trained a rotated-box model.
- Built with an AI pair programmer; I can explain and reproduce each step, and the journal says what went wrong.

## 3 take-home tasks I could be given (and how I would start)

1. **"Tune the count threshold and report the gain."** Sweep confidence on the validation set from `per_frame` predictions, pick the MAE minimum, report test MAE once with that threshold, by density.
2. **"Add tracking metrics."** MOT17 ground-truth tracks are already parsed; add IDF1 and id switches with the `motmetrics` package, per sequence, and show whether id switches explain missed crossings.
3. **"Make it run at 10 FPS on a Raspberry Pi 5."** Export ONNX at 320 and 416, INT8 with calibration frames, time on the device with the same benchmark script, report count MAE at each setting, pick the smallest that meets the target.
