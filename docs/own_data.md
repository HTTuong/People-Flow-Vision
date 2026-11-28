# Own top-down data: recording, labelling, importing

This is the domain-gap step (MUST 3). MOT17 is filmed at street level; the target setting is a camera looking down at a doorway or hallway. A small set of own frames measures how much worse the model is there, and whether a little own data helps.

## 1. Record (about 10 minutes of work)

- **Who:** only you and people who agreed to be filmed for this project. Tell them the raw video stays on your computer and only blurred frames are ever shared.
- **Where:** above a doorway or along a hallway. Hold the phone as high as you can, looking down at about 45 to 90 degrees (a shelf, the top of a door frame with tape, a tripod on a table). Landscape, 1080p, 30 fps.
- **What:** 3 or 4 clips of about 1 minute each, from the same or slightly different places. In each clip walk in and out across the doorway several times; sometimes 2 or 3 people together, sometimes someone stopping in the doorway, carrying a bag, walking fast.
- **Name the files** `clip1.mp4`, `clip2.mp4`, ... and put them in `data/own/videos/`. This folder is ignored by git: raw video is never committed.

## 2. Count your crossings by hand

Fill in `config/own_crossings.csv` (copy `config/own_crossings_template.csv`). Watch each clip once and write how many people went **in** (into the room) and **out**. This is the ground truth for the line counter on your clips. Also decide where the line is: open one frame and write the line in `config/lines/<clip>.yaml` as fractions of the image (see `config/line.yaml`).

## 3. Take frames for labelling

```
python -m src.data.extract_frames --video data/own/videos/clip1.mp4 --every 10 --max 40
```

Run it for each clip. 40 frames per clip from 3 or 4 clips gives 120 to 160 frames, in the 80 to 150 range the brief asks for. Frames go to `data/own/frames/<clip>/`.

## 4. Label with Label Studio (local, in Docker)

Start it (PowerShell on Windows; in bash use `$(pwd)` instead of `${PWD}`):

```
docker run -it -p 8080:8080 -v ${PWD}/data/labelstudio:/label-studio/data heartexlabs/label-studio:latest
```

1. Open http://localhost:8080 and create an account (it is local only).
2. **Create Project** > name it `people-flow-vision`.
3. **Data Import**: drag in all frames from `data/own/frames/` (all clips).
4. **Labeling Setup** > Custom template > paste:
   ```xml
   <View>
     <Image name="image" value="$image" zoom="true"/>
     <RectangleLabels name="label" toName="image">
       <Label value="person" background="red"/>
     </RectangleLabels>
   </View>
   ```
5. Label every frame by the rules in `docs/labelling_guide.md`. A frame with nobody in it is still submitted (with no boxes): "nobody here" is a label too.
6. **Export** > **YOLO** > unzip into `data/own/labelstudio_export/` (it has `classes.txt`, `labels/`, `images/`).

## 5. Import and check

```
python -m src.data.import_labels --export data/own/labelstudio_export --frames data/own/frames --out data/own_yolo --train clip1 clip2 --val clip3 --test clip4
```

The split is by clip, never by frame. With only 3 clips use `--train clip1 --val clip2 --test clip3`. The importer stops if a frame has no label, a label has no frame, the export has another class than `person`, or a box fails the dataset checks.

## 6. What happens next (automated)

- Baseline and fine-tuned models are evaluated on `data/own_yolo` test frames: the drop against MOT17 is the domain gap.
- A small fine-tune adds the own training clips to MOT17 and is evaluated again on the own test clip.
- The line counter runs on each clip and is compared with your hand counts.
- 5 to 10 frames are blurred and committed as test fixtures (`tests/fixtures/own/`), so the model smoke tests run on the real setting.
