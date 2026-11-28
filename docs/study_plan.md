# Study plan

An ordered checklist for after the build. Do the steps yourself: running a command and explaining its output in your own words is what makes it yours in an interview.

## Week 1: read the code in the order the data flows

1. [ ] `docs/PLAN.md`, then `docs/decisions.md`. For each decision, say out loud the option that was not chosen and why.
2. [ ] `src/data/convert.py` with `tests/unit/test_convert.py`. Explain the 1-based MOT coordinates and the clipping, then check your explanation against the tests.
3. [ ] `src/data/checks.py` with `tests/data/test_pipeline.py`. Explain how one frame moved to another split is caught.
4. [ ] `src/evaluate.py`. Explain why there are two confidence thresholds (D-07).
5. [ ] `src/counting/line.py` with `tests/unit/test_line.py`. Draw the line, the band and a jittering track on paper.
6. [ ] `src/count_video.py` and `config/bytetrack.yaml`. Explain each ByteTrack setting in one sentence.
7. [ ] `src/benchmark.py` and `tests/model/test_onnx_parity.py`. Explain why a square input changes the boxes.

## Week 1: re-run the commands yourself

```
pip install -e ".[dev]"
pytest -m "not realdata"                                   # all tests that need no MOT17
python -m src.data.download --zip <your MOT17.zip>
python -m src.data.convert --config config/data_mot17.yaml
python -m src.data.checks --data data/mot17_yolo --config config/data_mot17.yaml
python -m src.evaluate --weights weights/yolo26n.pt --name my_baseline
python -m src.analysis.density --run results/my_baseline
python -m src.evaluate_counting --weights weights/yolo26n.pt --name my_counting
python -m src.benchmark --sizes 320 640 --images data/mot17_yolo/images/test --runs 100 --name my_speed
```

Compare your numbers with the ones in `results/`. Small differences in speed are normal (another CPU); differences in mAP or counts mean something changed: find out what.

## Week 2: small exercises

1. [ ] **Confidence threshold.** Run the evaluation with `--set count_conf=0.1` and `--set count_conf=0.5`. Write down count MAE and mean error for each. Explain why the mean error changes sign as the threshold goes up (too many people counted, then too few).
2. [ ] **NMS threshold.** Run with `--set iou=0.5` and `--set iou=0.9` on the crowded MOT17-04. Explain the change in recall with NMS merging close people.
3. [ ] **Hysteresis.** Set `band: 0.0` in a copy of `config/lines/MOT17-09.yaml` and run the counting comparison. Count the extra crossings and find one in the `crossings` list.
4. [ ] **Visibility rule.** Convert with `min_visibility: 0.0` into another folder and evaluate the baseline on it. Explain the drop in recall: the model is now asked to find people who are 90 % hidden.
5. [ ] **Leakage on purpose.** Make a split where MOT17-09 frames are in both train and test, train 5 epochs, and compare with the honest split. Explain the difference to a non-technical person in two sentences.
6. [ ] **Image size.** Evaluate at `--set imgsz=320`. Which density group loses the most?
7. [ ] **Tracker memory.** Set `track_buffer: 5` and then `90`, and compare line counts. Explain the trade-off between lost tracks and wrong matches.

## Week 3: go one level deeper

- [ ] Read how mAP is computed in the Ultralytics validator (`ultralytics/utils/metrics.py`, `ap_per_class`), and compute the AP of one small example by hand.
- [ ] Read the ByteTrack paper's method section and find each idea in `ultralytics/trackers/byte_tracker.py`.
- [ ] Export INT8 with ONNX Runtime quantisation and add a row to the speed table, with its mAP50 (COULD 12).
- [ ] Compute IDF1 and id switches on a test sequence with TrackEval (COULD 11).

## References (trustworthy, read these first)

1. Ultralytics docs: YOLO26 model page, predict, track, val and export modes. https://docs.ultralytics.com
2. Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box", ECCV 2022. https://arxiv.org/abs/2110.06864
3. MOTChallenge: MOT17 data, the label format and the benchmark rules. https://motchallenge.net
4. ONNX Runtime docs: performance tuning and quantisation. https://onnxruntime.ai/docs/
5. Padilla et al., "A Comparative Analysis of Object Detection Metrics with a Companion Open-Source Toolkit", Electronics 2021: a clear walk through IoU, precision, recall and AP.
