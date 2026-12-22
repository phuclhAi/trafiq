# trafiq

Auto-labeling and data engine for 2D + 3D traffic scenes, built Vietnam-first.

It takes camera frames and LiDAR sweeps, produces boxes, masks, oriented 3D
boxes and track ids, ranks everything by how likely it is to be wrong, and hands
the result to CVAT for a human to fix.

**It runs with numpy and pillow.** No GPU, no model weights, no training data
required — the default 3D labeler is geometry, not a network. Detectors,
segmenters and open-vocabulary models plug in when you have them, through the
same pipeline.

```bash
pip install -e .

trafiq demo  demo_dataset          # synthetic scene with exact 2D+3D ground truth
trafiq label demo_dataset          # auto-label it
trafiq evaluate demo_dataset/labels.npz demo_dataset/ground_truth.npz --kind bev
trafiq triage demo_dataset/labels.npz  # rank what a human should look at
trafiq convert demo_dataset/labels.npz task.xml --to cvat --dataset demo_dataset
```

---

## Why this exists

Public datasets and the detectors trained on them were collected in Europe, the
US and China. Vietnamese traffic breaks three of their assumptions at once:

1. **Motorbikes are the majority, not a rare class.** COCO and nuScenes treat
   `motorcycle` as a long-tail category. Here it is 60–80% of instances, at
   headways where boxes genuinely overlap — the regime where hard NMS deletes
   true positives and trackers fragment ids.
2. **Some vehicles have no label anywhere.** `xe ba gác`, `xích lô`, street
   vendor carts appear in no public class vocabulary. A closed-set detector
   cannot label them; the taxonomy here carries open-vocabulary prompts so an
   open-vocab model can.
3. **Occlusion is the default state.** A labeling tool that assumes clean,
   separated objects produces guidelines a human cannot follow.

The taxonomy, the size priors, the NMS defaults and the domain rules all encode
these facts rather than working around them.

---

## What it actually does

```
                  ┌── camera ──► detector2d ──► segmenter ──┐
   dataset ──────►│                                          ├──► fuse ──► track ──► triage ──► export
                  └── LiDAR  ──► ground removal ──► cluster ─┘
                                 ──► oriented box fit
```

Every box is a stage with its own timing. `trafiq label` prints where the time
went, so a job that takes twelve hours instead of one tells you which stage owns
it instead of leaving you to guess.

### The parts that work with nothing installed

| Capability | How |
| --- | --- |
| 3D boxes from LiDAR | ground removal → spherical clustering → oriented box fit |
| 2D boxes from LiDAR | project the 3D boxes through the calibration |
| Tracking + class voting | IoU + centre-proximity association, Hungarian assignment |
| Uncertainty ranking | score margin, crowding, geometry, temporal instability |
| Guideline rule checks | 12 rules over boxes, attributes and 3D plausibility |
| CVAT / COCO / YOLO / KITTI | read and write, all round-trip verified |
| Synthetic data with exact GT | painter's-algorithm renderer + ray-cast LiDAR |

### The parts that need a backend

`trafiq info` tells you what is installed and what each one needs:

```
backend         role         status                description
lidar_cluster   detector3d   ready                 geometric LiDAR clustering; no weights required
onnx            detector2d   needs onnxruntime     YOLO-family ONNX graph
owl             detector2d   needs transformers    OWLv2 open-vocabulary detector driven by taxonomy prompts
sam             segmenter    needs segment_anything Segment Anything box-prompted masks
torchvision     detector2d   needs torchvision     COCO-pretrained torchvision detector
yolo            detector2d   needs ultralytics     Ultralytics YOLO detection/segmentation
```

Adding one is a config change, not a code change:

```bash
trafiq label data/ --detector2d yolo --weights yolo11x.pt --segmenter sam \
                   --sam-checkpoint sam_vit_h.pth
```

### Pipelines as config

```bash
trafiq label data/ --config configs/lidar_only.yaml   # geometry only, no deps
trafiq label data/ --config configs/yolo_sam.yaml     # detector + SAM + frustum lift
trafiq label data/ --config configs/openvocab.yaml    # OWLv2 on taxonomy prompts
```

CLI flags override the file, so a config is a starting point rather than
something to edit for a one-off run. Unknown keys are a hard error — a silently
dropped typo would let the job run and produce different labels than intended
with nothing to say so.

### What it looks like

Ground truth (left/top) against geometry-only auto-labels (right/bottom):

![ground truth vs auto-labels](docs/images/gt_vs_auto.jpg)

Bird's-eye view — LiDAR returns with fitted 3D boxes. Note the shadows behind
each vehicle: occlusion is simulated, not faked.

![bird's eye view](docs/images/bev.jpg)

---

## Measured results

All numbers below are from this repository, on CPU (16 cores, no GPU), on the
synthetic dataset where ground truth is exact by construction. Reproduce with
`trafiq bench` and `trafiq evaluate`.

### Auto-labeling quality — geometry only, no model

60 frames, 30 actors, 64-beam LiDAR, 1044 ground-truth instances,
`lidar_cluster` backend (`trafiq demo out --frames 60 --vehicles 30`):

| Metric | Value |
| --- | --- |
| 2D localization, class-agnostic (AP50 / mAP) | 0.50 / 0.30 |
| BEV localization, class-agnostic (AP50 / mAP) | 0.43 / 0.27 |
| 3D localization, class-agnostic (AP50) | 0.39 |
| Per-class mAP (2D, with classification) | 0.13 |
| Throughput, whole `trafiq label` run | ~33 frames/s |

Per-class mAP averages every class that has ground truth, including classes
the labeler never predicts (COCO rule). Rare classes therefore weigh as much as
motorbikes, which are more than half of all instances.

**Read this honestly.** Geometry is decent at *finding and localizing* objects
and weak at *naming* them. The size classifier treats a LiDAR box as a partial
view (extents are lower bounds, a lone face may be the vehicle's end, height is
unobservable between beams) and breaks ties with a class-frequency prior. That
gets the common classes right, motorbikes above all, but the rare Vietnamese
classes lose: a cyclo and a xe ba gác differ by under 20% in every dimension,
a minibus seen from behind is a small truck, and the prior settles each tie
for the commoner class. That is the correct division of labour: use geometry
for the boxes, and an open-vocabulary model or a human for the rare classes.
`trafiq evaluate --class-agnostic` exists precisely so these two failure modes
cannot hide each other.

This is a **pre-labeling** quality level: it saves an annotator from drawing
roughly two thirds of the boxes from scratch. It is not a substitute for a
trained detector, and the README does not pretend otherwise.

### On real data: KITTI raw

Synthetic scenes have no buildings, trees or kiosks, so they flatter a
geometric labeler. On a real drive the picture is different, and these are
the numbers to quote. Drive `2011_09_26_drive_0005` (154 frames, HDL-64E,
703 human 3D boxes in camera view), never used for training or tuning:

```bash
trafiq kitti-raw <kitti>/2011_09_26/2011_09_26_drive_0005_sync data/kitti_0005
trafiq label data/kitti_0005 --config configs/kitti_fusion.yaml
```

| Pipeline | BEV AP50, class-agnostic | Centre AP @1 m | Vehicle AP50 | Two-wheeler AP50 |
| --- | --- | --- | --- | --- |
| LiDAR geometry only (`kitti_raw.yaml` without objectness) | 0.13 | 0.17 | 0.11 | 0.16 |
| + learned objectness | 0.14 | 0.22 | 0.15 | 0.13 |
| + camera confirmation, 3D NMS, rider tracks | 0.31 | 0.50 | 0.28 | 0.54 |
| + class-checked refits, ego-pose tracking, heading resolution (`kitti_fusion.yaml`) | **0.49** | **0.58**\* | **0.50** | **0.63** |

\* re-measured: the row above scores 0.46 on the script that gives 0.58 here.
See [Getting the 3D boxes right](#getting-the-3d-boxes-right) for what changed.

Vehicle and two-wheeler AP are measured at a coarse grain (vehicle / two-wheeler /
pedestrian) because KITTI's classes do not line up with the taxonomy: COCO
detectors have no `van`, which is 40% of this drive, and KITTI's `Cyclist` is
rider plus bicycle in one box. The two-wheeler column rests on a single
cyclist track. Pedestrian AP is 0 and not meaningful: the drive labels 22
pedestrian boxes while most people on the pavement are unlabeled.

What moved the numbers, in order:

* **Learned objectness** (`trafiq train-objectness`, 17 KB numpy MLP shipped as
  `objectness: builtin`). On real scans most clusters are walls, hedges and
  poles: the top beam cuts a facade at truck height, so size cannot reject
  them. Trained on five other drives, it scores 0.97 AUROC across held-out
  drives and 0.89 on drive 0005, removing 45% of proposals while keeping
  recall.
* **Camera confirmation** (`fusion: confirm`). A LiDAR cluster that a camera
  detection covers takes the camera's class; unconfirmed clusters are kept but
  ranked lower; camera boxes with no cluster are lifted through their
  frustum. The detector here is the YOLO26n already deployed in CVAT, called
  through the `nuclio` backend - no deep-learning install next to trafiq.
* **Rider tracks.** From behind, a camera sees the cyclist and rarely the
  bicycle, so per frame a cyclist reads as a pedestrian. Seeing a two-wheeler
  under the person in a tenth of a track's frames makes the track a rider.

The objectness model was trained on KITTI (CC BY-NC-SA 3.0) and on one sensor;
retrain it with `trafiq train-objectness` on your own reviewed data before
trusting it on another LiDAR.

### All around the vehicle: six cameras (nuScenes)

A spinning LiDAR sees 360 degrees; KITTI's cameras only look ahead, so beside
and behind the vehicle a label's class is a guess from its size. A surround
rig removes the guess. trafiq treats a frame as one LiDAR sweep plus any number
of cameras (`Frame.cameras`, `camera_id` on every 2D box): the detector runs on
every image, a LiDAR cluster is confirmed by whichever camera sees it, a 2D box
is lifted through the frustum of its own camera, and tracking runs on 3D boxes
in the world frame (ego poses), where a vehicle crossing from one camera into
the next keeps its id.

```bash
trafiq nuscenes <nuscenes-root> data/nus_mini          # 6 cameras + LiDAR + 360-degree labels
trafiq label data/nus_mini --config configs/nuscenes_fusion.yaml
trafiq cvat-push data/nus_mini --scene scene-0916 --kind 3d   # every frame carries all 6 images
```

nuScenes v1.0-mini (10 scenes, 404 keyframes, 32-beam LiDAR, 12.5k labeled
objects within 50 m), nuScenes-style centre-distance mAP (0.5/1/2/4 m) over
vehicle / two-wheeler / pedestrian / barrier+cone:

| Cameras used | Front | Sides | Rear | All 360 |
| --- | --- | --- | --- | --- |
| none (LiDAR only) | 0.045 | 0.053 | 0.052 | 0.050 |
| CAM_FRONT only | 0.092 | 0.057 | 0.053 | 0.061 |
| all six | 0.131 | **0.146** | **0.112** | **0.127** |

One forward camera helps only ahead - the rear sector is no better than
LiDAR alone. Six cameras double the rear and lift the whole circle 2.5x;
per group, pedestrians go from 0.009 to 0.138 and two-wheelers from 0.008 to
0.045. Absolute numbers stay low: a COCO YOLO26n has no barrier or cone class,
and geometry plus a generic detector is a pre-labeler, not a nuScenes-trained
3D detector.

### Getting the 3D boxes right

Detection is half of a 3D pre-label; the other half is whether the cuboid
fits, carries the right class and points the right way - the things a
reviewer otherwise fixes by hand on every box. Scored the nuScenes way on
centre-matched pairs (ASE = 1 - IoU after aligning position and heading, so
size error alone; AOE = heading error in radians, where a box facing
backwards scores pi; flip = share of boxes facing backwards):

| | ASE | AOE | Flipped | Recall |
| --- | --- | --- | --- | --- |
| KITTI vehicles, before | 0.430 | 1.42 | 45% | 85% |
| KITTI vehicles, now | **0.262** | **0.32** | **8%** | **91%** |
| KITTI two-wheelers, before | 0.345 | 1.86 | 59% | 94% |
| KITTI two-wheelers, now | 0.357 | **0.14** | **1%** | **99%** |
| nuScenes vehicles, before | 0.292 | 1.08 | 34% | 51% |
| nuScenes vehicles, now | **0.260** | **0.85** | **26%** | **54%** |
| nuScenes two-wheelers, before | 0.457 | 1.36 | 44% | 29% |
| nuScenes two-wheelers, now | **0.433** | **1.24** | **36%** | **33%** |

nuScenes pedestrian recall went from 24% to 33% and six-camera centre mAP
from 0.149 to 0.169. The nuScenes rows now include the far and half-hidden
objects the lower detector threshold below finds, whose headings are the
hardest; at the old threshold the same pipeline scores vehicles at ASE
0.264, AOE 0.79 and 24% flipped. What changed:

* **A camera class must fit the cluster.** A detection only confirms a LiDAR
  cluster when its class can explain the measured extent (partial-view size
  cost within 3 sigma of the best class): a car box drawn behind a cyclist no
  longer turns the cyclist's 0.7 m wide cluster into a car. A pedestrian over
  a narrow, bicycle-long cluster the size model already called a two-wheeler
  is a rider - the camera saw the person and missed the bike.
* **Refit to the camera's class, without a growth cap.** A confirmed box is
  rebuilt from what LiDAR measured, grown away from the sensor to the camera
  class's full size (a car seen from behind, 0.9 m deep, used to stop at
  2.25 m), and when the two footprint readings differ, the one whose
  projection lands on the camera box wins. Camera boxes lifted through their
  frustum grow the same way; that alone took KITTI vehicles from ASE 0.273
  to 0.251 and from 9% to 7% flipped.
* **KITTI drives carry ego poses** (OXTS, `trafiq kitti-raw`), so tracking runs
  in the world frame there too: one size per track, short gaps filled, and
  headings from motion.
* **Headings, in order of evidence:** motion (a vehicle drives where its nose
  points; fast, straight motion across a box's axis turns the axis); the
  track's moving rows for its stops; the roof line of a parked car (the cabin
  sits behind the middle); for a parked object, the axis most of its frames
  agree on, near views weighted up. What is left gets the way traffic on
  that side of the road faces - with the ego in its own lane and on its own
  side; toward the ego on the oncoming side, but only where vehicles were seen
  driving that way - and keeps `heading_unsure` for the reviewer. The side
  comes from the importer (nuScenes: Singapore left, Boston right; KITTI
  right) or `trafiq label --traffic right|left` (Vietnam: right).
* **Track votes trust cameras.** A person track becomes a rider track only on
  camera evidence; a LiDAR size guess of "rider" (two people walking side by
  side are as long as a bicycle) no longer converts it.
* **A confirmed track vouches for its unconfirmed frames.** A parked car hidden
  behind a van for a few frames keeps its LiDAR cluster but loses its camera
  detection, and fell under the push threshold. A track a camera confirmed in
  at least half its frames now lifts its other frames to 0.6 of its confirmed
  score: KITTI vehicle recall at the push filter goes from 78% to 85%.
* **A lower detector threshold where LiDAR is sparse.** `nuscenes_fusion.yaml`
  runs YOLO26n at 0.10 instead of 0.25 - a LiDAR cluster still has to confirm
  each box - for centre mAP 0.168 instead of 0.158 and vehicle recall 57%
  instead of 51%. KITTI keeps 0.25: with 64 beams its recall is already 90%
  and the extra boxes are noise.
* **A LiDAR return belongs to one object.** Lifting a camera box takes the
  nearest cluster in its frustum, and for a car parked behind another car
  that is the car in front: the far car was missed and the near one labeled
  twice. Returns inside the box of a camera-backed row are no longer offered
  to the next detection, and detections are lifted surest first.
* **Two cars cannot overlap.** 3D NMS keeps camera-backed rows that overlap
  by up to 0.5 IoU (people side by side, motorbikes parked handlebar to
  handlebar), but between four-wheelers, one of them lifted from a camera
  box, the plain 0.1 holds. A track's skipped frame is no longer filled
  where a camera-backed box already stands.

  Together these cut the vehicle boxes a nuScenes push hands the reviewer
  from 5,240 to 4,479 for under a point of recall, raising their precision
  from 51% to 59%; on KITTI precision goes from 60% to 67% for 1 point of
  recall. The
  price is KITTI vehicle BEV AP50, 0.54 to 0.50: where a lifted box and a
  confirmed cluster overlap, the cluster is kept even when the lifted box
  fit better.

Tried and dropped, for the record: taking a track's size from the spans its
returns measured in frames that saw a whole side (noisier than the prior
median on both datasets: nuScenes vehicle ASE 0.37 against 0.26); front/back
from the image crop with HOG features, taught by the moving vehicles (64%
right on unresolved vehicles, against 66% for the traffic-side prior); and
discounting clusters a camera saw clearly but did not detect (+0.002 mAP,
more flipped headings).

In CVAT a cuboid's red axis is the object's front, green its left and blue
up; every 3D label has a `heading_unsure` checkbox, ticked where nothing
observed the front, so a reviewer can filter for exactly the boxes whose
arrow may need turning around. `cvat-push` leaves out labels scored under
`--min-score 0.3` - in practice the LiDAR clusters no camera confirmed, 1-5%
of which are real outside a confirmed track - but keeps camera-backed ones
down to `--camera-min-score 0.1`: deleting a wrong cuboid is a click, drawing
a missed one is not. At those defaults the nuScenes push keeps 47% of
vehicles at 59% precision and 25% of pedestrians at 74%; KITTI keeps 84% of
vehicles at 67%.

### Detector ensembles and panoptic segmentation

`detectors2d` runs several 2D models and fuses their boxes per image (weighted
box fusion: a box two models agree on outranks one either found alone). With
a panoptic model in the ensemble - here EoMT-DINOv3 (COCO panoptic, ViT-L)
deployed in CVAT - every instance keeps its own mask and the amorphous classes
(road, sidewalk, building, sky, vegetation, terrain, fence, water) come out as
one region per class per image, written to `<labels>_stuff.npz`:

```bash
trafiq label data/nus_mini --config configs/nuscenes_panoptic.yaml --scenes scene-0916 --limit 12
trafiq cvat-push data/nus_mini --labels data/nus_mini/labels.npz --scene scene-0916 --limit 12 \
    --kind 2d --camera all --masks       # one task, every camera, panoptic masks
```

On nuScenes CAM_FRONT (51 frames, 408 boxes projected from the human 3D labels,
occluded ones ignored):

| 2D detector | AP50 | Vehicle | Pedestrian | Crowded pedestrians found |
| --- | --- | --- | --- | --- |
| YOLO26n alone | 0.279 | 0.555 | 0.281 | 8 / 24 |
| EoMT-DINOv3 alone | 0.311 | 0.566 | 0.266 | 12 / 24 |
| YOLO26n + EoMT (`detectors2d`) | **0.338** | **0.634** | **0.285** | **12 / 24** |
| ... + LiDAR fusion, `confirm_score: camera` | 0.338 | 0.634 | 0.285 | 12 / 24 |
| ... + LiDAR fusion, `confirm_score: combine` | 0.325 | 0.600 | 0.250 | 12 / 24 |

`combine` ranks camera detections LiDAR confirmed above the rest, which costs a
little in 2D and gains in 3D (nuScenes six-camera centre mAP 0.129 vs 0.115),
so it is the default for 3D-first configs. People standing close together
stay separate: a LiDAR cluster that holds several camera detections is dropped
and each detection is lifted through its own frustum (by its mask when there
is one), and 3D NMS never merges two rows a camera saw as separate.

### Throughput

`trafiq bench`, 960×540 frames, 12 threads:

| Stage | Rate |
| --- | --- |
| Image decode, 1 thread | 28 img/s |
| Image decode, 12 threads | **127 img/s** (4.6×) |
| Ground removal | 3.3 M points/s |
| Clustering (ground + spherical) | 1.2 M points/s |
| Full 3D proposals | 3.4 frames/s |
| Box IoU | 8.3 M pairs/s |
| Rotated BEV IoU | 97 k pairs/s |
| Mask IoU (bit-packed) | 6.0 k pairs/s |
| RLE encode / decode 960×540 | 350 / 2600 masks/s |

### On sharding — a result that did not go the way I expected

The `.tfq` shard format exists because reading 100 k small files on Windows is
dominated by per-file syscall overhead. Measuring it properly:

| | Loose files | Shard | Speedup |
| --- | --- | --- | --- |
| 3000 × 7 KB, read only | 2 004 img/s | **11 405 img/s** | **5.7×** |
| 3000 × 7 KB, read + decode | 774 img/s | 1 045 img/s | 1.35× |
| 60 × 70 KB, read + decode | 127 img/s | 99 img/s | **0.8× (slower)** |

Per-file overhead is real and large — 5.7× on the IO alone. But once images are
big enough that JPEG decode dominates, that win disappears, and on a small warm
dataset the mmap page faults make shards *slower*. So: **pack when you have many
small files or cold/network storage; do not bother otherwise.** `trafiq bench
--shards` measures it on your data rather than asking you to trust a table.

---

## Working with CVAT

CVAT is where human correction happens, so it is a first-class format in both
directions. Verified on a real CVAT export (111 instances, 4 frames): reading
and rewriting reproduces every box, class and attribute exactly.

```bash
# auto-label, then hand a pre-annotated task to an annotator
trafiq label data/
trafiq convert data/labels.npz task.xml --to cvat --dataset data/ --tracks

# pull corrected work back and score the auto-labels against it
trafiq evaluate data/labels.npz reviewed.xml --confusion
```

### Straight into a running CVAT server

`trafiq cvat-push` skips the file step: it creates the task, uploads the data
and writes the pre-labels over CVAT's REST API (`pip install -e .[cvat]`).

```bash
export CVAT_URL=http://localhost:8080 CVAT_ACCESS_TOKEN=<token>  # Profile > Security
trafiq cvat-push data/ --kind both      # an image task and a point-cloud task
trafiq cvat-push data/ --task-id 33     # re-label an existing task in place
trafiq cvat-push data/ --kind 3d --min-score 0.5   # only the surest cuboids
trafiq cvat-push data/ --classes car,motorbike=xe_may --shape box      # 2 labels, boxes
trafiq cvat-push data/ --classes "@vehicle,@vru,@stuff" --shape polygon --camera all
trafiq cvat-pull 33 --against data/labels.npz   # how much did review change?
```

* The **2D task** gets one CVAT track per trafiq track. Gaps in a track are
  closed with an `outside` keyframe, so CVAT never interpolates a box the
  labeler did not produce.
* The **3D task** uses the KITTI-raw layout CVAT accepts (the `.bin` cloud plus
  the camera frame as its related image) with one cuboid per instance.
* `--classes car,motorbike,pedestrian` creates only those labels and pushes only
  those objects; `motorbike=xe_may` renames a class to match an existing CVAT
  project, `taxi=car` merges two into one label, `@stuff` (or `@vehicle`,
  `@vru`, ...) adds a whole taxonomy group.
* `--shape` decides how 2D objects are drawn, from the same labels: `box`
  (rectangles, tracked across frames), `mask` (brush masks), `polygon`
  (editable outlines; an object seen in several pieces stays one grouped
  object) or `auto` (a mask where one exists, a box otherwise). The CVAT label
  type follows, so annotators get the matching tool. Segmentation modes add
  the panoptic stuff regions; detections without a mask are left out of a
  `mask`/`polygon` task and counted in the summary.
* Every label has a `review_score` (uncertainty, 0-100) and a `needs_review`
  flag on the most uncertain 20% (`--review-fraction`). Filter on
  `needs_review` in the job view to start where the labels are worst.

Verified against CVAT 2.75.1: pushing 541 boxes and cuboids and pulling them
back returns all 541, 2D IoU ≥ 0.998, 3D IoU 1.0, every class unchanged.
A geometry-only labeler cannot be a CVAT "model" (a serverless function sees
one image and no point cloud), which is why this is a push rather than an
entry in the Models page.

The three attributes from the Day-2 annotation guideline — `visibility`,
`boundary`, `review_state` — round-trip through flag bits on the instance table.
YOLO export cannot carry them, which is exactly why the guideline asks for a
second export in CVAT format; `write_yolo` therefore also drops an
`attributes.json` sidecar so nothing is silently lost.

`--classes car,truck,bus,van` emits the exact 4-class indexing the guideline
fixes (`0 car, 1 truck, 2 bus, 3 van`).

### Rule checking finds real mistakes

Run against a real hand-annotated CVAT export, `trafiq check` flagged two boxes
marked `inside` whose edges sat at y=1.2 px and x=0.0 px — both genuinely
truncated, both mislabelled by hand. That is the point of the rules: they check
labels against what is geometrically possible, which AP never does.

```
trafiq check annotations.xml
3 rule(s) triggered over 111 instances:
  [warning] truncated_consistency      2 rows  truncated attribute disagrees with the box's contact with the image edge
  [warning] contained_box              1 rows  small box fully contained in a larger box of the same class
```

---

## Design notes

**Columnar annotations.** `InstanceTable` is struct-of-arrays, not a list of
objects. A 100 k-instance dataset is nine contiguous numpy arrays, so filtering,
NMS, IoU and class remapping are single vectorized calls. Per-instance `Instance`
objects are views materialized on demand.

**Clustering in spherical coordinates, not Cartesian voxels.** LiDAR beam
spacing grows with range: at 20 m the vertical gap between adjacent beams is
~0.3 m, so a 0.25 m Cartesian voxel shatters one vehicle into horizontal slices
and each slice becomes a bogus object. Binning by *angle* makes the cell grow
exactly as the beam pattern does. This single change took mean BEV IoU from
0.199 to 0.360 on the same data.

**Detection confidence ≠ class confidence.** A cluster of 800 returns is a
confident *detection* even when the size prior cannot decide between a van and a
minibus. Collapsing the two is not academic: it made the tracker discard every
LiDAR proposal, because a class confidence of 0.25 read as a weak detection.
Fixing it took the sequence from 3 tracks to 11, with median track length 8 of 8
frames.

**Association needs more than IoU.** Median box width in these scenes is 19 px,
and one frame of motion at 10 fps moves an object further than its own width —
so consecutive detections of the *same* object barely overlap. Blending IoU with
normalized centre distance cut id fragmentation from 2.70 to 1.75 per
ground-truth track and halved class error after voting (13.3% → 4.3%).

**Box bottoms belong on the road.** Ground removal cuts at ~0.2 m above the
tarmac, so a cluster's lowest *return* is already off the ground. Using it as
the box bottom floated every vehicle; `remove_ground(return_height=True)` feeds
the real road height to the fit. This removed 20 of 21 rule violations on a
sample run.

---

## Repository layout

```
src/trafiq/
├── core/           types.py (columnar store), geometry.py, rle.py
├── io/             shards.py, readers.py, dataset.py, synthetic.py
├── engine/         pipeline.py — stage protocol, timing, error policy
├── models/         base.py (protocols + lazy registry), backends.py
├── labeling/       pointcloud.py, lift.py, track.py, stages.py
├── quality/        uncertainty.py (triage), rules.py (12 domain rules)
├── export/         cvat.py, coco.py, yolo.py, kitti.py
├── review/         server.py — stdlib-only local review UI
├── taxonomy.py     29 classes (21 things + 8 panoptic stuff), Vietnamese names, size priors
├── evaluate.py     AP for boxes / masks / BEV / 3D, confusion, agreement
├── benchmarks.py   what `trafiq bench` runs
└── viz.py          overlays, 3D wireframes, bird's-eye view
```

`pytest` — 106 tests, covering geometry against brute force (Hungarian assignment
verified against exhaustive search over 300 random cost matrices), every format
roundtrip, and the failure modes described above as regressions.

---

## Known limitations

* **Size-prior classification cannot separate rare classes** from common
  classes of similar size (cyclo vs xe ba gác, minibus vs truck, bicycle vs
  motorbike). It needs a 2D detector for class labels or a learned classifier
  over cluster features. The class-frequency prior in `taxonomy.py` is a rough
  estimate, not a measured distribution; replace it with counts from your own
  data.
* **Geometry alone does not survive a real street.** Without the learned
  objectness and a camera detector, most LiDAR proposals on a real drive are
  background (see the KITTI table). Use `configs/kitti_fusion.yaml` or an
  equivalent camera+LiDAR config on real data.
* **The synthetic renderer is geometrically correct, not photorealistic.**
  Vehicles are shaded cuboids. It is a correctness oracle and a smoke test, not
  training data.
* **Parked vehicles' fronts are mostly a prior.** Motion and the roof line
  orient about half of all vehicle boxes; the rest take the traffic-side
  prior and stay flagged `heading_unsure`. Box positions are still fitted per
  frame (sizes and headings are per track); a motion model over track state
  would steady them further.
* **A COCO detector has no barrier or cone class**, so those come from LiDAR
  geometry alone and are rarely right (nuScenes recall about 1%).
* **The review UI is single-user and local.** It is for triaging your own output
  before handing it to CVAT, not a replacement for CVAT.
* **Real-data numbers come from KITTI and nuScenes**, German, American and
  Singaporean streets. Vietnamese traffic - dense motorbikes, xe ba gác,
  cyclos - has not been measured; calibrate the size priors
  (`trafiq calibrate-priors`) and retrain objectness on reviewed local data
  first.

## License

Apache-2.0
