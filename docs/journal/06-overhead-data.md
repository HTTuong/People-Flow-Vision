# 06 Top-down data: a public overhead fisheye dataset

## Goal

Test on a camera looking down, the view the product uses, and train with it. The brief planned my own recorded clips; I used a public labelled dataset instead (PLAN, changes; D-12). Maps to the job: "data pipelines" and "domain gap".

## What I did

- Looked for labelled top-down person data with a clear licence. Chosen: WEPDTOF (Boston University VIP lab, 16 videos in real indoor spaces, person boxes with track ids; non-commercial use). Rejected: LOAF (licence unclear), unlabelled videos, a Roboflow set (unclear where the images come from).
- `src/data/convert_overhead.py`: COCO-like JSON per video to YOLO labels, split by video. Each rotated box `[cx, cy, w, h, angle]` becomes the smallest upright box around it; tested on all four corners of turned boxes.
- `src/counting/overhead_crossings.py`: line crossings from the labelled `person_id` tracks through the same counter as the model, on the same frames.
- Notebook steps 8-12: download from my Drive link (pasted in the session, never committed), unpack, split (every 4th sorted video is test, one is validation, the rest train), every 5th frame, check, evaluate, train, count.

## Why this way

- **Public labelled data over my own clips.** Own clips: one room, a few hundred frames, labelled by me, ready in days. WEPDTOF: many rooms, labels from the authors, ready now. Own data still matters for a real site; the Label Studio tools and guide stay for that.
- **Upright envelopes, not a rotated-box model.** The rest of the pipeline, the metrics and the comparison with MOT17 all use upright boxes. The cost is looser labels at the image edge, so mAP50-95 is low for every model.
- **Every 5th frame.** Neighbouring frames are almost the same; more of them adds training time, not variety.

## Result

4 test videos (call_center, exhibition_setup, kindergarten, repair_store), 782 frames, 11.9 people per frame on average (`results/overhead_*_yolo26n_gpu/metrics.json`):

| Model | mAP50 | mAP50-95 | Count MAE |
|---|---|---|---|
| Baseline (COCO) | 0.283 | 0.082 | 10.6 |
| Fine-tuned on MOT17 (run 1) | 0.017 | 0.008 | 10.5 |
| + overhead training videos (run 1) | 0.243 | 0.092 | 4.1 |

At confidence 0.25 the baseline finds about 1.3 of the 11.9 people per frame; the overhead-trained model about 9.1 (mean signed error -10.6 and -2.8).

## What surprised me / what went wrong

- **The zip was made on a Mac.** It held `._call_center.json` files next to the real ones; my converter took them for videos and failed on the first real run. Now `._*` and `__MACOSX` are skipped, with a test.
- **The container could not reach Google Drive**, so all of this runs in Colab; the link stays out of the public repo.
- **Line counts from above are too few to judge:** 13 labelled crossings in 4 videos, 12 in exhibition_setup. A line through the middle of the room is not where people cross; a real deployment draws it at a door.
- **exhibition_setup is the hardest video** (baseline mAP50 0.06): I have not looked at why yet.

## Concepts to understand

Domain gap, fisheye distortion, rotated vs upright boxes: `docs/concepts.md` sections 4 and 5.

## Questions a CTO might ask

- **Why not label your own data?** For a site I would, by the labelling guide in `docs/labelling_guide.md`. For a portfolio test, labelled data from 16 real rooms beats a few hundred frames from one.
- **Your mAP50-95 is 0.09 from above. Is the model bad?** Partly the labels: the upright box around a person lying at 45 degrees in the fisheye image holds a lot of floor, so a tight prediction scores low IoU. mAP50 and the count are fairer here; a rotated-box model would remove the question.
- **Can you use this dataset commercially?** No. It is for this evaluation only; a product needs site data with consent, or a dataset with a commercial licence.
