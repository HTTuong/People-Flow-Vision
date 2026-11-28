# Decisions

One entry per important choice: the context, the options, what was decided, what it costs, and how I would revisit it with real site data. Entries are added when the decision is made, and changed (with a date) when it changes.

---

## D-01 Dataset: MOT17

- **Context:** the project needs labelled people in video, to train a detector and to check line counting. It must be free for non-commercial use and downloadable by script.
- **Options:** MOT17 (7 labelled videos, street level, track ids); COCO person subset (many single images, no tracks); CrowdHuman (crowds, no tracks, larger); MOT20 (very dense crowds, 4 labelled videos).
- **Decision:** MOT17, with a COCO person subset as fallback. Licence CC BY-NC-SA 3.0.
- **Trade-off:** few scenes (7), all street level, none from above. A model fine-tuned on it learns those 7 scenes, not "people seen from above". The track ids are what makes the line-crossing ground truth possible (D-09), and that outweighs the small number of scenes.
- **With real site data:** the site videos replace MOT17 as the main data; MOT17 or CrowdHuman stays as extra training data for variety.

## D-02 Split by sequence, not by frame

- **Context:** frames next to each other in a video are nearly the same picture. If frame 100 of a video is in training and frame 101 is in the test, the test asks the model about a picture it has almost seen. The score goes up, and it says nothing about a new place.
- **Options:** random frames into train/val/test; whole sequences into each split.
- **Decision:** whole sequences. test = MOT17-04 and MOT17-09; val = MOT17-02; train = MOT17-05, 10, 11, 13. The config refuses a sequence in two splits (`src/config.py`), and `src/data/checks.py` checks the files themselves.
- **Why these:** the test sequences have a static camera, which line counting needs, and together they cover few to many people per frame. MOT17-04 is filmed from an elevated position, the closest MOT17 has to a camera looking down.
- **Trade-off:** 4 training videos (3141 frames) is little; the test is 2 scenes, so numbers have wide uncertainty. Per-sequence numbers are reported, not only the total.
- **With real site data:** split by site and by day, not only by video. A new site is the real test.

## D-03 Which MOT17 boxes are people: classes 1, 2, 7, visibility at least 0.25

- **Context:** MOT17 labels pedestrians (1), people on vehicles (2), static people (7), and also cars, occluders, reflections. Each box has a visibility from 0 to 1.
- **Options:** pedestrians only, with the "consider" flag (the MOT benchmark's own rule); all three person classes; any visibility or a threshold.
- **Decision:** classes 1, 2 and 7 are all "person"; boxes below 25 % visibility are dropped; the flag is not used.
- **Why:** a people counter must count a person standing still (class 7) and a cyclist (class 2). Static people all have flag 0, so the flag would drop them. A box that is 10 % visible is mostly the person in front: training on it teaches the model to put boxes on other people's backs. 25 % is a round value that keeps clearly partial people and drops the hidden ones; it is the same rule for training and testing.
- **Trade-off:** the model is not asked to find people who are mostly hidden, so it will miss some of them, and the counting ground truth (people per frame) excludes them too. A different threshold gives different numbers; the conversion summary records how many boxes each rule dropped.
- **With real site data:** define the rule in the labelling guide instead (docs/labelling_guide.md), and measure how often two labellers agree on partly hidden people.

## D-04 Model: YOLO26n

- **Context:** the model must run on an edge computer, on CPU or a small accelerator, in real time.
- **Options:** YOLO26n (newest, smallest, 2.4M parameters); YOLO11n (previous generation); larger s or m models.
- **Decision:** YOLO26n. Baseline = the COCO-pretrained weights as they are.
- **Trade-off:** the smallest model is the least accurate. On an edge device, speed and power are fixed constraints and accuracy is what is left to improve, so the experiment starts there.
- **With real site data:** measure on the actual device (D-11 is CPU only), and try the s model if n misses too many people at the device's frame rate.

## D-05 Training length and freezing: 30 epochs, nothing frozen

- **Context:** a short fine-tune on a free GPU, from COCO weights.
- **Options:** freeze the backbone (only the head learns); freeze nothing; 10, 30 or 100 epochs.
- **Decision:** 30 epochs, nothing frozen, early stop after 10 epochs without improvement on the validation sequence.
- **Why:** the model is small and the new data differs from COCO in viewpoint, scale and crowd density, so the early layers may need to change too. 30 epochs is enough to see the curves level off on 3141 frames, and short enough for one Colab session.
- **Trade-off:** fine-tuning everything on 4 videos can over-fit them; the validation sequence (another scene) is what shows it.
- **With real site data:** compare frozen and not frozen on the site validation set; with little site data, freezing often wins.

## D-06 Augmentations: Ultralytics defaults, no vertical flip

- **Decision:** mosaic, horizontal flip, colour (HSV), scale and translation at their defaults; mosaic off for the last 10 epochs; no vertical flip, no rotation.
- **Why:** street-level people are never upside down, so a vertical flip teaches nothing true about MOT17. For a camera looking straight down, rotation and vertical flips become valid (a person seen from above has no "up"), so this is the first setting to change for top-down data.

## D-07 Two confidence thresholds: 0.001 for mAP, 0.25 for counting

- **Context:** mAP summarises precision and recall over every threshold; a count needs one yes-or-no per box.
- **Decision:** validation keeps boxes down to 0.001 (as the Ultralytics validator expects); counting uses 0.25, the common default.
- **Trade-off:** 0.25 is not tuned. A higher threshold counts fewer false people and misses more real ones.
- **With real site data:** choose the counting threshold on the site validation set, by the count error it gives, not by mAP.

## D-08 Tracker: ByteTrack with the Ultralytics defaults

- **Context:** line counting needs the same id for the same person from frame to frame.
- **Options:** ByteTrack (motion and box overlap only); BoT-SORT (adds appearance features, a re-identification model).
- **Decision:** ByteTrack, defaults written out in `config/bytetrack.yaml`. Boxes down to 0.1 reach the tracker.
- **Why:** ByteTrack uses no appearance features: it never computes anything that describes what a person looks like, which suits a system that must not identify people, and it is cheaper on an edge device. Its trick is a second matching round for low-confidence boxes (0.1 to 0.25), which keeps tracks alive when a person is partly hidden.
- **Trade-off:** without appearance, two people crossing paths can swap ids, and a person hidden for longer than `track_buffer` (30 frames) comes back with a new id.
- **With real site data:** tune `track_buffer` and `match_thresh` on site clips by the line-count error.

## D-09 Line counting with a hysteresis band

- **Context:** a box jitters by a few pixels from frame to frame, and people stop in doorways. A line test that only looks at which side of the line a point is on counts every jitter.
- **Decision:** a band of 3 % of the shorter image side on each side of the line. A side change is counted only from clearly one side to clearly the other side; inside the band nothing is decided. The crossing must happen within the segment, not on its extension. Tested in `tests/unit/test_line.py`, including a test that shows the same jitter counted 3 times without the band.
- **Trade-off:** a person who appears inside the band and leaves is not counted (there is no "before"); a band that is too wide misses short crossings near the line's ends.
- **With real site data:** set the band from the jitter measured on site clips, and the line from the floor plan.

## D-10 The point of a box that is compared with the line

- **Decision:** the centre of the box for a camera looking down (`anchor: center`); the bottom middle (the feet) for a street-level camera (`anchor: bottom`), where the centre is at waist height and moves with perspective.
- **With real site data:** for a camera at an angle, the feet are where the person really is on the floor plan.

## D-11 Quality gate thresholds: a real run plus a small margin

- **Context:** a nightly job should fail when the model gets worse, for example after a library update or a change in preprocessing.
- **Options:** fixed "good enough" targets (mAP50 0.8); the numbers of the current model with a margin; a statistical test against the last run.
- **Decision:** the numbers of the real fine-tuned run, with a margin for run-to-run noise, written in `config/quality_gates.yaml` together with the file they came from. A threshold that is not set fails the gate; it never passes by default.
- **Trade-off:** the gate guards against regression, not against a model that was weak from the start. Too small a margin makes a flaky gate; too large a margin lets real regressions through.
- **With real site data:** one gate per site and per density group, because an average over all frames can stay flat while crowded frames get worse.

## D-12 Top-down test data: a public overhead fisheye dataset, rotated boxes made upright

- **Context:** the brief asks for a test on a camera looking down. Recording and labelling my own clips in a few days gives a small set from one room; public overhead data with person boxes and track ids exists (Boston University VIP lab: CEPDOF, WEPDTOF).
- **Options:** record my own clips; CEPDOF or WEPDTOF (labelled, fisheye, non-commercial); LOAF (licence unclear); unlabelled overhead videos (nothing to measure against); a Roboflow dataset (unclear where the images come from).
- **Decision:** the BU overhead fisheye data, split by video. Its boxes are turned (`[cx, cy, w, h, angle]`), YOLO's are upright, so each becomes the smallest upright box around it (`src/data/convert_overhead.py`, tested on every corner).
- **Trade-off:** near the edge of a fisheye image people lie at up to 45 degrees and the upright box holds a lot of floor: the label is looser than the person, so mAP50-95 understates the model and mAP50 is the fairer number here. The model is trained and tested on the same loose boxes, so the comparison between models stays fair. The data is non-commercial: used for this portfolio evaluation only, never committed.
- **With real site data:** a rotated-box model (YOLO OBB) or a model trained on the site's own lens would avoid the loose boxes; whether that is worth it depends on whether counting, not box tightness, gets better.

## D-13 "Fine-tuned + own data": train further on MOT17 and the overhead training videos together

- **Context:** the third model in the results table adds data from the target view. Training on the overhead videos alone would likely make the model forget the street-level view.
- **Options:** fine-tune on the overhead videos only; train again from COCO on both; continue from the MOT17 model on both.
- **Decision:** continue from the MOT17 model on MOT17 train plus the overhead training videos, 15 epochs, with vertical flips on (from above, "up" in the image means nothing). The model is evaluated on both test sets, so forgetting would show as a lower MOT17 number.
- **Trade-off:** vertical flips also turn some MOT17 street images upside down, which never happens on a street camera; the overhead frames are taken every 5th frame, so neighbouring frames that are almost the same do not dominate the training set.
- **With real site data:** the same recipe with the site's own clips, and a test set from days and rooms the training data never saw.

## D-14 Experiment 2 after an overfitted first fine-tune

- **Context:** run 1 (D-05: all layers trained, `optimizer: auto`, which chose AdamW at 0.002) overfitted the 4 training scenes and ended below the COCO baseline on the MOT17 test sequences (mAP50 0.519 against 0.683), and lost the overhead view (journal 04).
- **Options:** more data (MOT20, CrowdHuman: more time, other licences); stronger augmentation; a gentler fine-tune; keep the COCO model.
- **Decision:** a gentler fine-tune first, because it is one run: backbone frozen (layers 0-9), learning rate 0.0002 (10x smaller, same optimizer), 15 epochs, patience 5. The baseline is also evaluated on the validation sequence, so the training curves have a reference.
- **Trade-off:** two changes at once (freezing and learning rate) cannot be told apart; acceptable for a deadline, said in the journal. If v2 is still below the baseline, the honest result is that 4 street scenes are too little data to beat COCO on people, and the baseline stays the model.
- **With real site data:** the same check first: does the site-tuned model beat the pretrained one on held-out days and rooms, not only on training-like frames.
