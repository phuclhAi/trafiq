"""Multi-object tracking for label consistency.

Tracking is not an end in itself here. It exists so that the same vehicle keeps
the same id and the same class across a sequence, which is what turns per-frame
detections into reviewable labels:

* **Class voting.** A detector that calls one motorbike `motorbike` in 18 frames
  and `bicycle` in 2 is fixed by majority vote along the track.
* **Interpolation.** A detection lost for three frames behind a bus gets filled
  in instead of leaving a hole a reviewer has to draw by hand.
* **Review budgeting.** A reviewer corrects a track once, not sixty times.

The matcher is a two-stage association in the style of ByteTrack: high-score
detections first, then a second pass that recovers low-score ones against the
still-unmatched tracks. That second pass is what keeps heavily occluded
motorbikes alive in dense traffic instead of fragmenting their ids.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from trafiq.core.geometry import box_iou, xyxy_to_cxcywh
from trafiq.core.types import InstanceTable

# ---------------------------------------------------------------------------
# Assignment
# ---------------------------------------------------------------------------


def hungarian(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Optimal assignment (Jonker-Volgenant shortest augmenting path).

    scipy.optimize.linear_sum_assignment is the usual answer, but scipy is a
    heavy dependency to add for one function, and greedy matching visibly
    fragments ids when two motorbikes cross. This is O(n^2 m), which is
    irrelevant at the tens-of-objects scale of one frame.
    """
    cost = np.asarray(cost, dtype=np.float64)
    if cost.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    n, m = cost.shape
    transposed = n > m
    if transposed:
        cost = cost.T
        n, m = m, n

    INF = np.inf
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=np.int64)   # p[j] = row assigned to column j
    way = np.zeros(m + 1, dtype=np.int64)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, INF)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = -1
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            if j1 < 0:
                break
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

    rows = []
    cols = []
    for j in range(1, m + 1):
        if p[j] > 0:
            rows.append(p[j] - 1)
            cols.append(j - 1)
    r = np.array(rows, dtype=np.int64)
    c = np.array(cols, dtype=np.int64)
    order = np.argsort(r)
    r, c = r[order], c[order]
    return (c, r) if transposed else (r, c)


# ---------------------------------------------------------------------------
# Tracks
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Track:
    track_id: int
    box: np.ndarray                 # xyxy
    velocity: np.ndarray            # d(cx,cy,w,h)/frame
    class_id: int
    score: float
    frame_idx: int
    age: int = 0
    hits: int = 1
    misses: int = 0
    class_votes: dict[int, float] = field(default_factory=dict)
    history: list[tuple[int, np.ndarray]] = field(default_factory=list)
    box3d: np.ndarray | None = None
    confirmed: bool = False

    def predict(self, frames_ahead: int = 1) -> np.ndarray:
        """Constant-velocity extrapolation in centre/size space.

        A full Kalman filter buys little here: labeling runs offline over the
        whole sequence, and gaps get repaired by interpolation afterwards, so
        the predictor only has to be good enough to keep association stable for
        a few frames.
        """
        cx, cy, w, h = xyxy_to_cxcywh(self.box[None, :])[0]
        cx += self.velocity[0] * frames_ahead
        cy += self.velocity[1] * frames_ahead
        w = max(2.0, w + self.velocity[2] * frames_ahead)
        h = max(2.0, h + self.velocity[3] * frames_ahead)
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)

    def update(self, box: np.ndarray, score: float, class_id: int, frame_idx: int,
               box3d: np.ndarray | None = None, smooth: float = 0.5) -> None:
        old = xyxy_to_cxcywh(self.box[None, :])[0]
        new = xyxy_to_cxcywh(np.asarray(box, dtype=np.float32)[None, :])[0]
        dt = max(1, frame_idx - self.frame_idx)
        inst_v = (new - old) / dt
        self.velocity = smooth * self.velocity + (1 - smooth) * inst_v
        self.box = np.asarray(box, dtype=np.float32)
        self.score = float(score)
        self.frame_idx = frame_idx
        self.hits += 1
        self.misses = 0
        self.class_votes[class_id] = self.class_votes.get(class_id, 0.0) + float(score)
        self.history.append((frame_idx, self.box.copy()))
        if box3d is not None:
            self.box3d = np.asarray(box3d, dtype=np.float64)

    @property
    def voted_class(self) -> int:
        if not self.class_votes:
            return self.class_id
        return max(self.class_votes.items(), key=lambda kv: kv[1])[0]


@dataclass(slots=True)
class TrackerConfig:
    high_thresh: float = 0.5
    low_thresh: float = 0.1
    # Thresholds are on the blended affinity (IoU + centre proximity), not on
    # IoU alone - see ByteTracker._affinity for why.
    match_affinity: float = 0.30
    second_match_affinity: float = 0.40
    iou_weight: float = 0.3
    proximity_scale: float = 1.5
    max_center_dist: float = 4.0
    class_penalty: float = 0.7
    max_misses: int = 12
    min_hits: int = 2
    use_class: bool = True
    velocity_smooth: float = 0.5


class ByteTracker:
    """Two-stage tracker: high-score pass, then a low-score recovery pass.

    Association uses a blend of IoU and normalized centre distance rather than
    IoU alone, which is what makes it hold ids on the small, fast objects that
    dominate these scenes.
    """

    def __init__(self, cfg: TrackerConfig | None = None) -> None:
        self.cfg = cfg or TrackerConfig()
        self.tracks: list[Track] = []
        self.finished: list[Track] = []
        self._next_id = 0

    def _new_track(self, box, score, class_id, frame_idx, box3d) -> Track:
        t = Track(
            track_id=self._next_id,
            box=np.asarray(box, dtype=np.float32),
            velocity=np.zeros(4, dtype=np.float32),
            class_id=int(class_id),
            score=float(score),
            frame_idx=frame_idx,
            class_votes={int(class_id): float(score)},
            history=[(frame_idx, np.asarray(box, dtype=np.float32))],
            box3d=None if box3d is None else np.asarray(box3d, dtype=np.float64),
        )
        self._next_id += 1
        return t

    def update(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        class_ids: np.ndarray,
        frame_idx: int,
        boxes3d: np.ndarray | None = None,
    ) -> np.ndarray:
        """Associate detections to tracks. Returns a track id per detection."""
        cfg = self.cfg
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        class_ids = np.asarray(class_ids).reshape(-1).astype(np.int64)
        n = len(boxes)
        assigned = np.full(n, -1, dtype=np.int64)
        if n == 0:
            self._age_out(frame_idx)
            return assigned

        high = np.flatnonzero(scores >= cfg.high_thresh)
        low = np.flatnonzero((scores < cfg.high_thresh) & (scores >= cfg.low_thresh))

        pool = list(range(len(self.tracks)))
        pool = self._associate(high, pool, boxes, scores, class_ids, frame_idx,
                               boxes3d, assigned, cfg.match_affinity)
        # second pass recovers low-confidence detections of occluded objects
        pool = self._associate(low, pool, boxes, scores, class_ids, frame_idx,
                               boxes3d, assigned, cfg.second_match_affinity)

        for di in high:
            if assigned[di] < 0:
                t = self._new_track(boxes[di], scores[di], class_ids[di], frame_idx,
                                    None if boxes3d is None else boxes3d[di])
                self.tracks.append(t)
                assigned[di] = t.track_id

        self._age_out(frame_idx)
        return assigned

    def _associate(self, det_idx, pool, boxes, scores, class_ids, frame_idx,
                   boxes3d, assigned, affinity_thr) -> list[int]:
        if len(det_idx) == 0 or not pool:
            return pool
        preds = np.stack([self.tracks[ti].predict(frame_idx - self.tracks[ti].frame_idx)
                          for ti in pool])
        dets = boxes[det_idx]
        affinity = self._affinity(preds, dets)
        if self.cfg.use_class:
            track_cls = np.array([self.tracks[ti].voted_class for ti in pool])
            same = track_cls[:, None] == class_ids[det_idx][None, :]
            # soft gate: a class change is allowed but must overcome a penalty,
            # since detectors legitimately flip van/minibus between frames
            affinity = np.where(same, affinity, affinity * self.cfg.class_penalty)
        cost = 1.0 - affinity
        cost[affinity < affinity_thr] = 1e6
        rows, cols = hungarian(cost)
        still_free = set(pool)
        for r, c in zip(rows, cols):
            if cost[r, c] >= 1e6:
                continue
            ti = pool[r]
            di = det_idx[c]
            t = self.tracks[ti]
            t.update(boxes[di], scores[di], int(class_ids[di]), frame_idx,
                     None if boxes3d is None else boxes3d[di],
                     smooth=self.cfg.velocity_smooth)
            if t.hits >= self.cfg.min_hits:
                t.confirmed = True
            assigned[di] = t.track_id
            still_free.discard(ti)
        return [ti for ti in pool if ti in still_free]

    def _affinity(self, preds: np.ndarray, dets: np.ndarray) -> np.ndarray:
        """Blend IoU with normalized centre proximity.

        Pure IoU is the standard association cue and it fails badly here. A
        motorbike 40 m down the road is ~19 px wide; one frame of motion at
        10 fps moves it further than its own width, so consecutive detections of
        the *same* object overlap by almost nothing and the tracker splits the
        id. Centre distance measured in units of box size stays informative at
        that scale, so the two cues together track small fast objects that
        neither handles alone.
        """
        iou = box_iou(preds, dets)
        pc = xyxy_to_cxcywh(preds)
        dc = xyxy_to_cxcywh(dets)
        scale = np.sqrt(np.maximum(pc[:, 2] * pc[:, 3], 1.0))[:, None]
        dist = np.hypot(
            pc[:, None, 0] - dc[None, :, 0], pc[:, None, 1] - dc[None, :, 1]
        ) / scale
        prox = np.exp(-dist / self.cfg.proximity_scale)
        w = self.cfg.iou_weight
        affinity = w * iou + (1.0 - w) * prox
        # hard gate on absurd jumps, so a distant object cannot steal an id
        affinity[dist > self.cfg.max_center_dist] = 0.0
        return affinity

    def _age_out(self, frame_idx: int) -> None:
        alive: list[Track] = []
        for t in self.tracks:
            t.age += 1
            if t.frame_idx != frame_idx:
                t.misses += 1
            if t.misses > self.cfg.max_misses:
                self.finished.append(t)
            else:
                alive.append(t)
        self.tracks = alive

    def all_tracks(self) -> list[Track]:
        return self.finished + self.tracks


# ---------------------------------------------------------------------------
# Sequence-level operations on a finished table
# ---------------------------------------------------------------------------


def track_table(
    table: InstanceTable, cfg: TrackerConfig | None = None, in_place: bool = True
) -> InstanceTable:
    """Assign track ids across the frames present in a table."""
    out = table if in_place else table.take(np.arange(len(table)))
    tracker = ByteTracker(cfg)
    groups = out.frame_slices()
    for fi in sorted(groups):
        rows = groups[fi]
        b3 = out.box3d[rows]
        has3d = ~np.isnan(b3[:, 0])
        ids = tracker.update(
            out.box[rows],
            out.score[rows],
            out.class_id[rows],
            fi,
            b3 if has3d.all() else None,
        )
        out.track_id[rows] = ids
    return out


_MAX_SPEED = {  # m/s, used to gate a track's first association
    "vehicle": 20.0, "two_wheeler": 12.0, "person": 3.0, "static": 0.5,
}


def _speed_group(name: str) -> str:
    if name in ("pedestrian", "motorbike_rider", "animal"):
        return "person"
    if name in ("motorbike", "bicycle", "cyclo", "street_vendor_cart"):
        return "two_wheeler"
    if name in ("barrier", "traffic_cone", "traffic_sign", "traffic_light"):
        return "static"
    return "vehicle"


def track_table_3d(
    table: InstanceTable,
    poses: dict[int, np.ndarray],
    times: dict[int, float] | None = None,
    *,
    taxonomy=None,
    base_gate: float = 1.5,
    max_misses: int = 3,
    class_penalty: float = 0.3,
    in_place: bool = True,
) -> InstanceTable:
    """Assign track ids by following 3D box centres in the world frame.

    For a surround rig the 2D tracker does not apply: one vehicle crosses from
    CAM_FRONT_LEFT into CAM_FRONT and its pixel box jumps across two images.
    In 3D nothing jumps, but the ego frame moves - at 2 Hz a parked car slides
    four metres backwards between keyframes - so boxes are tracked in world
    coordinates via each frame's ego pose (vehicle -> world).

    Association is Hungarian on predicted-centre distance. A new track has no
    velocity yet, so its gate is the class group's top speed times the frame
    gap; after that the gate tightens around the constant-velocity prediction.
    A class change costs `class_penalty` of the gate, not a veto: per-frame
    class guesses flip, the object does not.
    """
    from trafiq.taxonomy import default_taxonomy

    tax = taxonomy or default_taxonomy()
    out = table if in_place else table.take(np.arange(len(table)))
    out.track_id[:] = -1
    groups = {c.id: _speed_group(c.name) for c in tax}
    frames = sorted(f for f in out.frame_slices() if f in poses)
    tracks: list[dict] = []
    next_id = 0
    by_frame = out.frame_slices()
    for fi in frames:
        rows = by_frame[fi]
        rows = rows[~np.isnan(out.box3d[rows, 0])]
        b = out.box3d[rows].astype(np.float64)
        centre = np.c_[b[:, 0], b[:, 1], b[:, 2] + b[:, 5] / 2.0, np.ones(len(b))]
        world = (centre @ np.asarray(poses[fi]).T)[:, :2]
        t_now = float(times[fi]) if times and fi in times else float(fi)
        live = [k for k, tr in enumerate(tracks) if tr["misses"] <= max_misses]
        cost = np.full((len(live), len(rows)), 1e6)
        for a, k in enumerate(live):
            tr = tracks[k]
            dt = max(t_now - tr["t"], 1e-3)
            pred = tr["pos"] + tr["vel"] * dt
            vmax = _MAX_SPEED[groups.get(tr["cls"], "vehicle")]
            # unknown velocity: anything the class can reach; known velocity:
            # the prediction, give or take 3 m/s of change in speed
            gate = base_gate + (vmax * dt if tr["hits"] < 2 else 3.0 * dt)
            d = np.linalg.norm(world - pred, axis=1) / gate
            d = d + class_penalty * (out.class_id[rows] != tr["cls"])
            cost[a] = np.where(d <= 1.0, d, 1e6)
        assigned = np.full(len(rows), -1)
        if len(live) and len(rows):
            ri, ci = hungarian(cost)
            for a, c in zip(ri, ci):
                if cost[a, c] >= 1e6:
                    continue
                tr = tracks[live[a]]
                dt = max(t_now - tr["t"], 1e-3)
                v = (world[c] - tr["pos"]) / dt
                tr["vel"] = v if tr["hits"] < 2 else 0.5 * tr["vel"] + 0.5 * v
                tr.update(pos=world[c], t=t_now, misses=0, hits=tr["hits"] + 1)
                assigned[c] = tr["id"]
        for k in live:
            if tracks[k]["t"] != t_now:
                tracks[k]["misses"] += 1
        for c in np.flatnonzero(assigned < 0):
            tracks.append({"id": next_id, "pos": world[c], "vel": np.zeros(2), "t": t_now,
                           "hits": 1, "misses": 0, "cls": int(out.class_id[rows[c]])})
            assigned[c] = next_id
            next_id += 1
        out.track_id[rows] = assigned
    return out


# objects with no front and back: their yaw is only an axis
_SYMMETRIC = ("barrier", "traffic_cone", "traffic_sign", "traffic_light")
_MIN_SPEED = {"vehicle": 2.5, "two_wheeler": 2.0, "person": 0.6, "static": 1e9}  # m/s
# distance a track must cover within the window before its motion counts: a
# parked car's fitted box drifts a metre or two as the ego drives past and the
# visible faces change, which is motion of the box, not of the car
_MIN_TRAVEL = {"vehicle": 5.0, "two_wheeler": 4.0, "person": 1.5, "static": 1e9}  # m
# vehicles move along their body axis; "motion" more than this far off it is
# the box drifting, not the object driving
_MAX_SLIP = np.radians(30.0)
_MAX_RESIDUAL = 0.6  # m, RMS distance of a window's positions from its velocity line
# a row whose motion is this clean overrules its box axis (see resolve_headings)
_AXIS_SPEED_FACTOR = 1.5
_AXIS_RESIDUAL = 0.3
_AXIS_RANGE = 15.0     # m; an axis read at this range counts half as much as one read close by
_PARKED_SPREAD = 3.0   # m; a track whose world positions all stay this close to their median


def _axis_outliers(heading: np.ndarray, weight: np.ndarray, window: int = 3,
                   min_share: float = 0.6, tol: float = np.radians(20.0),
                   max_off: float = np.radians(60.0)) -> np.ndarray:
    """Rows whose box axis is about 90 degrees off the one their track settled on.

    A car does not turn by a right angle between neighbouring frames, but its
    fitted box does when a sparse or end-on view lets the long side be read
    as the short one - often in a third of a parked car's frames. Axes are
    compared modulo 180 degrees. Within `window` rows on each side, every
    row's axis is a candidate and gathers the weight of the rows within
    `tol` of it; the best-supported axis wins when it holds at least
    `min_share` of the weight, and rows more than `max_off` from it are
    outliers. (A mean of doubled angles would not do: two frames at 0 and
    one at 90 degrees average to an axis nobody measured.)
    """
    n = len(heading)
    out = np.zeros(n, dtype=bool)
    if n < 3:
        return out
    w = np.maximum(np.asarray(weight, dtype=np.float64), 1e-6)
    # pairwise axis differences, 0..pi/2
    diff = np.abs(np.angle(np.exp(2j * (heading[:, None] - heading[None, :])))) / 2.0
    for k in range(n):
        nb = np.arange(max(0, k - window), min(n, k + window + 1))
        if len(nb) < 3:
            continue
        support = (diff[np.ix_(nb, nb)] <= tol) @ w[nb]
        best = nb[int(np.argmax(support))]
        if support.max() < min_share * w[nb].sum():
            continue
        out[k] = diff[k, best] > max_off
    return out


_SIDE_ALIGN = np.radians(30.0)  # a box this close to the ego's axis lies along its road
_SIDE_LANE = 1.5                # m; nearer the ego's line than this is its own lane
_ONCOMING_WINDOW = 10           # frames either side in which oncoming traffic counts
_ONCOMING_MIN = 3               # moving rows needed to call that side of the road two-way


def _side_prior(table: InstanceTable, rows: np.ndarray, ego_yaw: np.ndarray,
                traffic: dict[int, str], two_way: np.ndarray | None = None) -> float | None:
    """World heading traffic would most likely have at these rows, or None.

    Only rows lying along the ego's road vote: in its own lane or on its own
    side, a vehicle most likely faces the way the ego goes; on the oncoming
    side (left of the ego where traffic keeps right, right of it where it
    keeps left) it faces the ego - but only around frames where vehicles
    were seen *driving* toward the ego on that side (`two_way`, sorted frame
    indices): parked cars on a quiet one-lane street face either way. On
    nuScenes the rules set the front right for 72% of otherwise unresolvable
    oncoming-side vehicles (60% before), 80% on the ego's side (64%) and 95%
    in its lane (75%). Crossing traffic has no vote.
    """
    votes = []
    for k, r in enumerate(rows):
        side = traffic.get(int(table.frame_idx[r]))
        if side not in ("left", "right"):
            continue
        yaw = float(table.box3d[r, 6])
        if abs(np.cos(yaw)) < np.cos(_SIDE_ALIGN):
            continue
        y = float(table.box3d[r, 1])
        oncoming = y > _SIDE_LANE if side == "right" else y < -_SIDE_LANE
        if oncoming and not _near_count(two_way, int(table.frame_idx[r])) >= _ONCOMING_MIN:
            continue
        votes.append(ego_yaw[k] + (np.pi if oncoming else 0.0))
    if not votes:
        return None
    v = np.asarray(votes)
    return float(np.arctan2(np.sin(v).sum(), np.cos(v).sum()))


def _near_count(frames: np.ndarray | None, f: int) -> int:
    """How many of the sorted `frames` lie within _ONCOMING_WINDOW of f."""
    if frames is None or len(frames) == 0:
        return 0
    return int(np.searchsorted(frames, f + _ONCOMING_WINDOW, side="right")
               - np.searchsorted(frames, f - _ONCOMING_WINDOW, side="left"))


def _turn_axis(table: InstanceTable, rows: np.ndarray) -> None:
    """Turn the footprint of `rows` by 90 degrees about its centre, sizes kept.

    The size model already put the long side on the length; what was wrong
    is which way that length runs on the ground.
    """
    b = table.box3d
    b[rows, 6] = _wrap(b[rows, 6].astype(np.float64) + np.pi / 2)


def _yaw_of(pose: np.ndarray) -> float:
    return float(np.arctan2(pose[1, 0], pose[0, 0]))


def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def resolve_headings(
    table: InstanceTable,
    poses: dict[int, np.ndarray],
    times: dict[int, float],
    *,
    taxonomy=None,
    window: int = 3,
    traffic: dict[int, str] | None = None,
) -> dict[str, int]:
    """Point every 3D box's heading at the object's front, where that is knowable.

    A box fitted to LiDAR returns has a reliable *axis* (a vehicle's long side
    is clear in the points) but no front: a rectangle looks the same both
    ways, so half of all fitted headings point backwards. Motion fixes it -
    a vehicle drives where its nose points - so each 3D track is followed in
    the world frame (ego poses) and

    * a vehicle's box whose axis is a right angle off its track neighbours'
      is turned to match them (see _axis_outliers);
    * rows moving faster than the class can drift by noise take the motion
      direction: vehicles and two-wheelers flip their axis to agree with it,
      pedestrians (whose box axis is arbitrary) take it outright; a vehicle
      moving fast along a clean straight line whose box axis is across its
      motion has its axis turned too - cars do not drive sideways;
    * slow rows of a track that moved coherently (three or more moving rows
      agreeing on one direction) take that direction - a car waiting at a
      light faces the way it was driving;
    * a car track that never moved takes the direction its roof line
      voted for (see pointcloud.roof_front_hint) when those votes agree;
    * anything else cannot be resolved - parked vehicles face either way
      about equally often - so it is made consistent along its length and
      flagged FLAG_HEADING_UNSURE for a reviewer. Where the side of the road
      traffic keeps to is known (`traffic`, frame index -> "right" or
      "left"), a vehicle lying along the ego's road is still turned the
      likelier way first: toward the ego on the oncoming side, with it
      otherwise (see _side_prior) - flagged all the same.

    Symmetric objects (barriers, cones, signs) keep their axis unflagged.
    Returns counts of resolved, propagated and unsure rows.
    """
    from trafiq.core.types import FLAG_HEADING_SHAPE, FLAG_HEADING_UNSURE
    from trafiq.taxonomy import default_taxonomy

    tax = taxonomy or default_taxonomy()
    names = {c.id: c.name for c in tax}
    counts = {"moving": 0, "propagated": 0, "shape": 0, "unsure": 0, "axis": 0, "side": 0}
    traffic = traffic or {}
    oncoming_seen: list[int] = []   # frames where a vehicle drove toward the ego on its oncoming side
    deferred = []                   # (rows, world headings, ego yaws) of tracks nothing oriented
    has3d = ~np.isnan(table.box3d[:, 0])
    tids = table.track_id
    for tid in np.unique(tids[(tids >= 0) & has3d]):
        rows = np.flatnonzero((tids == tid) & has3d)
        rows = rows[[int(table.frame_idx[r]) in poses for r in rows]]
        if len(rows) == 0:
            continue
        rows = rows[np.argsort([times.get(int(table.frame_idx[r]), 0.0) for r in rows], kind="stable")]
        cls = np.bincount(table.class_id[rows].astype(np.int64) - table.class_id[rows].min())
        name = names.get(int(table.class_id[rows].min() + np.argmax(cls)), "")
        if name in _SYMMETRIC or (name in tax and tax[name].group == "stuff"):
            continue
        group = _speed_group(name)
        ego = np.array([_yaw_of(poses[int(table.frame_idx[r])]) for r in rows])
        if group in ("vehicle", "two_wheeler"):
            bb = table.box3d[rows].astype(np.float64)
            # near views see the L-shape; far ones are a few scan lines
            quality = table.score[rows] / (1.0 + (np.hypot(bb[:, 0], bb[:, 1]) / _AXIS_RANGE) ** 2)
            pos = np.array([(poses[int(table.frame_idx[r])] @ np.r_[bb[k, 0], bb[k, 1], 0.0, 1.0])[:2]
                            for k, r in enumerate(rows)])
            parked = np.linalg.norm(pos - np.median(pos, axis=0), axis=1).max() < _PARKED_SPREAD
            # a parked object has one axis for the whole track; a moving one
            # may turn, so it is only held to its neighbours
            odd = _axis_outliers(bb[:, 6] + ego, quality, window=len(rows) if parked else 3)
            if odd.any():
                _turn_axis(table, rows[odd])
                counts["axis"] += int(odd.sum())
        t = np.array([times[int(table.frame_idx[r])] for r in rows], dtype=np.float64)
        b = table.box3d[rows].astype(np.float64)
        world = np.array([(poses[int(table.frame_idx[r])] @ np.r_[b[k, 0], b[k, 1], 0.0, 1.0])[:2]
                          for k, r in enumerate(rows)])
        n = len(rows)
        heading_w = b[:, 6] + ego  # current box heading in the world frame
        motion = np.full(n, np.nan)
        for k in range(n):
            a, z = max(0, k - window), min(n - 1, k + window)
            if z - a < 2:
                continue
            tt = t[a:z + 1] - t[a:z + 1].mean()
            if np.dot(tt, tt) < 1e-6:
                continue
            # least-squares velocity over the window: robust to one bad fit
            centred = world[a:z + 1] - world[a:z + 1].mean(axis=0)
            v = (tt[:, None] * centred).sum(axis=0) / np.dot(tt, tt)
            speed = float(np.linalg.norm(v))
            if speed < _MIN_SPEED[group] or speed * (t[z] - t[a]) < _MIN_TRAVEL[group]:
                continue
            # a driving object follows a straight line; a track that hops between
            # two parked cars (an id switch) leaves a jump the line cannot fit
            residual = np.sqrt(np.mean(np.sum((centred - tt[:, None] * v) ** 2, axis=1)))
            if residual > _MAX_RESIDUAL:
                continue
            direction = float(np.arctan2(v[1], v[0]))
            if group != "person" and abs(np.cos(direction - heading_w[k])) < np.cos(_MAX_SLIP):
                across = abs(np.sin(direction - heading_w[k])) > np.cos(_MAX_SLIP)
                if not (across and speed >= _AXIS_SPEED_FACTOR * _MIN_SPEED[group]
                        and residual <= _AXIS_RESIDUAL):
                    continue
                # fast, straight and sideways to its box: the box axis is wrong
                _turn_axis(table, rows[k:k + 1])
                heading_w[k] += np.pi / 2
                counts["axis"] += 1
            motion[k] = direction
        moving = ~np.isnan(motion)
        # the track's own direction, trusted for its slow rows only when several
        # moving rows agree on it
        coherent = False
        if moving.sum() >= 3:
            c, s_ = np.cos(motion[moving]).mean(), np.sin(motion[moving]).mean()
            coherent = np.hypot(c, s_) >= 0.9
        if moving.any():
            ref = float(np.arctan2(np.sin(motion[moving]).mean(), np.cos(motion[moving]).mean()))
            target = np.where(moving, motion, ref)
            if group == "person":
                new_w = np.where(moving | coherent, target, heading_w)
            else:
                flip = (np.cos(heading_w - target) < 0) & (moving | coherent)
                new_w = heading_w + np.where(flip, np.pi, 0.0)
            unsure = ~moving & ~coherent
            table.add_flags(rows[unsure], FLAG_HEADING_UNSURE)
            if group in ("vehicle", "two_wheeler"):
                for k in np.flatnonzero(moving):
                    side = traffic.get(int(table.frame_idx[rows[k]]))
                    y = float(b[k, 1])
                    if side in ("left", "right") and np.cos(motion[k] - ego[k]) < -np.cos(_SIDE_ALIGN) \
                            and (y > _SIDE_LANE if side == "right" else y < -_SIDE_LANE):
                        oncoming_seen.append(int(table.frame_idx[rows[k]]))
            counts["moving"] += int(moving.sum())
            counts["propagated"] += int((~moving & coherent).sum())
            counts["unsure"] += int(unsure.sum())
        else:
            # no motion: the roof line of a car, where it was read, votes
            shaped = (table.flags[rows] & FLAG_HEADING_SHAPE) != 0
            vote = 0.0
            if shaped.any() and name in ("car", "taxi"):
                c_, s_ = np.cos(heading_w[shaped]).sum(), np.sin(heading_w[shaped]).sum()
                vote = np.hypot(c_, s_) / shaped.sum()
            if vote >= 0.6:
                ref = float(np.arctan2(np.sin(heading_w[shaped]).sum(), np.cos(heading_w[shaped]).sum()))
                counts["shape"] = counts.get("shape", 0) + n
            else:
                # unobservable direction: settled below, once the whole scene's
                # traffic has been seen
                table.add_flags(rows, FLAG_HEADING_UNSURE)
                counts["unsure"] += n
                deferred.append((rows, heading_w, ego, group))
                continue
            flip = np.cos(heading_w - ref) < 0
            new_w = heading_w + np.where(flip, np.pi, 0.0)
        table.box3d[rows, 6] = _wrap(new_w - ego)
    two_way = np.sort(np.asarray(oncoming_seen, dtype=np.int64))
    for rows, heading_w, ego, group in deferred:
        # at least keep it from flipping along the track, turned the way
        # traffic on that side of the road would face
        ref = _side_prior(table, rows, ego, traffic, two_way) if group in ("vehicle", "two_wheeler") else None
        if ref is None:
            ref = heading_w[int(np.argmax(table.score[rows]))]
        else:
            counts["side"] += len(rows)
        flip = np.cos(heading_w - ref) < 0
        table.box3d[rows, 6] = _wrap(heading_w + np.where(flip, np.pi, 0.0) - ego)
    # untracked rows: nothing to learn the direction from
    lone = np.flatnonzero(has3d & (tids < 0) & ((table.flags & FLAG_HEADING_SHAPE) == 0))
    lone = lone[[names.get(int(table.class_id[r]), "") not in _SYMMETRIC for r in lone]]
    if len(lone):
        table.add_flags(lone, FLAG_HEADING_UNSURE)
        counts["unsure"] += len(lone)
        for r in lone:
            f = int(table.frame_idx[r])
            if f not in poses or _speed_group(names.get(int(table.class_id[r]), "")) not in ("vehicle", "two_wheeler"):
                continue
            ref = _side_prior(table, np.array([r]), np.array([_yaw_of(poses[f])]), traffic, two_way)
            if ref is not None:
                counts["side"] += 1
                if np.cos(float(table.box3d[r, 6]) + _yaw_of(poses[f]) - ref) < 0:
                    table.box3d[r, 6] = _wrap(float(table.box3d[r, 6]) + np.pi)
    return counts


def resize_keeping_near_faces(box3d: np.ndarray, dims: np.ndarray,
                              sensor_xy: np.ndarray) -> np.ndarray:
    """Change a box's size while its sensor-facing faces stay where they are.

    Those faces are what the returns measured; the far faces are a guess. So
    the far side moves, along each horizontal axis, and the bottom stays on
    the road.
    """
    b = np.array(box3d, dtype=np.float64)
    yaw = b[6]
    axes = (np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)]))
    to_sensor = np.asarray(sensor_xy, dtype=np.float64) - b[:2]
    for k, axis in enumerate(axes):
        side = np.sign(float(axis @ to_sensor)) or 1.0
        b[:2] -= axis * side * (dims[k] - b[3 + k]) / 2.0
    b[3:6] = dims
    return b


def refine_tracks_3d(
    table: InstanceTable,
    poses: dict[int, np.ndarray],
    times: dict[int, float],
    *,
    taxonomy=None,
    sensor_origin: tuple[float, float, float] = (0.0, 0.0, 1.8),
    max_gap: int = 2,
) -> tuple[InstanceTable, dict[str, int]]:
    """One size per rigid object, and the frames a track skipped filled in.

    A car does not change size between frames, but its fitted box does: each
    frame sees different faces and completes the rest from a prior. Vehicles
    and two-wheelers take their track's median size in every frame (people
    keep theirs - their footprint really does change as they walk). The spans
    the returns measured in the frames that saw a whole side or end are no
    better: tried on nuScenes and KITTI, sparse scans and merges with a
    neighbour make them noisier than the median they would replace. A track
    a camera confirmed at least twice, missing for up to `max_gap` frames
    between two sightings - occluded for a
    moment, or a frame where clustering failed - gets those frames
    interpolated in the world frame and mapped back through each frame's ego
    pose, unless a box a camera vouched for already stands there (most often
    the same object under another track id); interpolated rows carry a lower
    score and an uncertainty of 0.5.

    Returns (table, counts).
    """
    from trafiq.core.geometry import bev_iou
    from trafiq.core.types import FLAG_AUTO, FLAG_CAMERA
    from trafiq.taxonomy import default_taxonomy

    tax = taxonomy or default_taxonomy()
    names = {c.id: c.name for c in tax}
    sensor_xy = np.asarray(sensor_origin[:2], dtype=np.float64)
    counts = {"resized": 0, "filled": 0}
    has3d = ~np.isnan(table.box3d[:, 0])
    tids = table.track_id
    fill = InstanceTable()
    # boxes a camera vouched for block a fill; an unconfirmed fragment of
    # clutter standing in the gap must not
    seen = (table.flags & FLAG_CAMERA) != 0
    by_frame = {f: r[has3d[r] & seen[r]] for f, r in table.frame_slices().items()}
    filled: dict[int, list[np.ndarray]] = {}
    for tid in np.unique(tids[(tids >= 0) & has3d]):
        rows = np.flatnonzero((tids == tid) & has3d)
        rows = rows[[int(table.frame_idx[r]) in poses for r in rows]]
        if len(rows) == 0:
            continue
        rows = rows[np.argsort([times.get(int(table.frame_idx[r]), 0.0) for r in rows], kind="stable")]
        cls = np.bincount(table.class_id[rows].astype(np.int64) - table.class_id[rows].min())
        cid = int(table.class_id[rows].min() + np.argmax(cls))
        group = _speed_group(names.get(cid, ""))
        if group not in ("vehicle", "two_wheeler"):
            continue
        dims = np.median(table.box3d[rows, 3:6].astype(np.float64), axis=0)
        for r in rows:
            table.box3d[r] = resize_keeping_near_faces(table.box3d[r], dims, sensor_xy)
        counts["resized"] += len(rows)
        # fill short gaps between consecutive sightings - of objects a camera
        # confirmed more than once; a track of hedge clusters has no frames
        # worth inventing
        if ((table.flags[rows] & FLAG_CAMERA) != 0).sum() < 2:
            continue
        frames = table.frame_idx[rows].astype(np.int64)
        for a, b in zip(range(len(rows) - 1), range(1, len(rows))):
            gap = int(frames[b] - frames[a]) - 1
            if gap < 1 or gap > max_gap:
                continue
            ra, rb = rows[a], rows[b]
            pa, pb = poses[int(frames[a])], poses[int(frames[b])]
            wa = pa @ np.r_[table.box3d[ra, :3].astype(np.float64), 1.0]
            wb = pb @ np.r_[table.box3d[rb, :3].astype(np.float64), 1.0]
            ya = float(table.box3d[ra, 6]) + _yaw_of(pa)
            yb = float(table.box3d[rb, 6]) + _yaw_of(pb)
            for k in range(1, gap + 1):
                f = int(frames[a]) + k
                if f not in poses:
                    continue
                u = k / (gap + 1)
                w = (1 - u) * wa + u * wb
                yaw_w = ya + u * float(_wrap(yb - ya))
                local = np.linalg.inv(poses[f]) @ w
                box = np.r_[local[:3], dims, _wrap(yaw_w - _yaw_of(poses[f]))]
                taken = [table.box3d[r].astype(np.float64) for r in by_frame.get(f, [])] + filled.get(f, [])
                if taken and (bev_iou(box[None], np.array(taken))[0] > 0.1).any():
                    # something already stands there: most often this very
                    # object, picked up under another track id
                    continue
                filled.setdefault(f, []).append(box)
                fill.append(frame_idx=f, class_id=cid, box=np.zeros(4, np.float32),
                            score=0.8 * float(min(table.score[ra], table.score[rb])),
                            track_id=int(tid), flags=FLAG_AUTO | int(table.flags[ra] & table.flags[rb]),
                            box3d=box, source_id=int(table.source_id[ra]), uncertainty=0.5)
                fill.camera_id[len(fill) - 1] = -1
                counts["filled"] += 1
    if len(fill):
        table = InstanceTable.concat_many([table, fill])
    return table, counts


def vouch_for_tracks(table: InstanceTable, *, min_camera: int = 2, min_share: float = 0.5,
                     weight: float = 0.6) -> int:
    """Let a track a camera confirmed vouch for the frames it was not confirmed in.

    A parked car hidden behind a van for a few frames, or sitting in the gap
    between two cameras, keeps its LiDAR cluster but loses its camera
    detection, so those rows carry the low score of an unconfirmed cluster
    and fall under the push threshold - the reviewer then draws the missing
    cuboids by hand. When a track has at least `min_camera` camera-confirmed
    rows making up at least `min_share` of it, its other rows are raised to
    `weight` times the median score of the confirmed ones (never lowered).
    Measured at the CVAT push filter, the rows this adds are real objects
    40% of the time on KITTI and 20-50% on nuScenes - against 1-5% for
    unconfirmed clusters outside such tracks - lifting vehicle recall there
    from 78% to 85% (KITTI) and 44% to 47% (nuScenes).

    Returns how many rows were raised.
    """
    from trafiq.core.types import FLAG_CAMERA

    cam = (table.flags & FLAG_CAMERA) != 0
    tids = table.track_id
    raised = 0
    for tid in np.unique(tids[tids >= 0]):
        rows = np.flatnonzero(tids == tid)
        confirmed = rows[cam[rows]]
        if len(confirmed) < min_camera or len(confirmed) < min_share * len(rows):
            continue
        floor = weight * float(np.median(table.score[confirmed]))
        low = rows[~cam[rows] & (table.score[rows] < floor)]
        table.score[low] = floor
        raised += len(low)
    return raised


def vote_classes(table: InstanceTable, min_track_len: int = 3) -> int:
    """Replace per-detection classes with the score-weighted majority per track.

    Returns how many rows changed. This is one of the highest-value cleanups
    available: a single frame where a van reads as a minibus produces a label
    the reviewer has to catch by eye, while the track as a whole is unambiguous.

    Each vote is weighted by detection score times class confidence
    (`class_score`, where the labeler provides one). For LiDAR proposals the
    two differ: a truck 50 m out is a certain detection with an ambiguous
    class, and it should not outvote the frames where the same truck was close
    enough to measure.
    """
    tids = table.track_id
    valid = tids >= 0
    if not valid.any():
        return 0
    changed = 0
    order = np.argsort(tids, kind="stable")
    sorted_ids = tids[order]
    boundaries = np.flatnonzero(np.diff(sorted_ids)) + 1
    groups = np.split(order, boundaries)
    for g in groups:
        if len(g) < min_track_len or tids[g[0]] < 0:
            continue
        cls = table.class_id[g]
        cs = np.nan_to_num(table.class_score[g], nan=1.0)
        sc = table.score[g] * np.clip(cs, 0.05, 1.0)
        uniq = np.unique(cls)
        if len(uniq) == 1:
            continue
        weights = np.array([sc[cls == c].sum() for c in uniq])
        best = int(uniq[int(np.argmax(weights))])
        changed += int((cls != best).sum())
        table.class_id[g] = best
    return changed


def resolve_rider_tracks(table: InstanceTable, taxonomy=None, min_share: float = 0.1) -> int:
    """Make a person track a rider when any real share of it was seen riding.

    A camera sees the person on a bicycle clearly and the bicycle itself only
    sometimes - from behind it is a sliver. Per-frame role assignment therefore
    calls a cyclist a pedestrian most of the time, and a plain majority vote
    keeps that. The evidence is asymmetric: a two-wheeler under someone is
    strong evidence they ride it, not seeing one is weak evidence they walk.
    So a track whose person rows are riders in at least `min_share` of frames,
    or that also carries two-wheeler rows, becomes a rider track.

    Only rows a camera saw count as evidence when the table has any: the
    class of a LiDAR-only row is a guess from its size, and two people
    walking side by side make a cluster as long as a bicycle.

    Returns how many rows changed.
    """
    from trafiq.core.types import FLAG_CAMERA
    from trafiq.taxonomy import default_taxonomy

    tax = taxonomy or default_taxonomy()
    rider, walker = tax.get("motorbike_rider"), tax.get("pedestrian")
    if rider is None or walker is None:
        return 0
    wheels = [tax[n].id for n in ("motorbike", "bicycle", "cyclo") if n in tax]
    seen = (table.flags & FLAG_CAMERA) != 0
    if not seen.any():
        seen = np.ones(len(table), dtype=bool)
    tids = table.track_id
    changed = 0
    for tid in np.unique(tids[tids >= 0]):
        g = np.flatnonzero(tids == tid)
        cls = table.class_id[g]
        people = np.isin(cls, [rider.id, walker.id])
        if not (cls[people] == walker.id).any():
            continue
        riding = ((cls == rider.id) & seen[g]).sum() + (np.isin(cls, wheels) & seen[g]).sum()
        if riding >= max(1, min_share * len(g)):
            flip = g[cls == walker.id]
            table.class_id[flip] = rider.id
            changed += len(flip)
    return changed


def interpolate_gaps(table: InstanceTable, max_gap: int = 6) -> InstanceTable:
    """Fill missing frames inside each track by linear box interpolation.

    Only interior gaps are filled - never extrapolated past a track's first or
    last observation, because an object that has left the frame must not be
    invented back into it.
    """
    from trafiq.core.types import FLAG_AUTO, FLAG_NEEDS_REVIEW

    tids = table.track_id
    if not (tids >= 0).any():
        return table
    extra = InstanceTable()
    order = np.argsort(tids, kind="stable")
    sorted_ids = tids[order]
    boundaries = np.flatnonzero(np.diff(sorted_ids)) + 1
    for g in np.split(order, boundaries):
        if tids[g[0]] < 0 or len(g) < 2:
            continue
        frames = table.frame_idx[g]
        srt = np.argsort(frames)
        g = g[srt]
        frames = frames[srt]
        for a, b in zip(g[:-1], g[1:]):
            fa, fb = int(table.frame_idx[a]), int(table.frame_idx[b])
            gap = fb - fa
            if gap <= 1 or gap - 1 > max_gap:
                continue
            for k in range(1, gap):
                t = k / gap
                box = (1 - t) * table.box[a] + t * table.box[b]
                b3a, b3b = table.box3d[a], table.box3d[b]
                box3d = None
                if not (np.isnan(b3a[0]) or np.isnan(b3b[0])):
                    box3d = (1 - t) * b3a + t * b3b
                extra.append(
                    frame_idx=fa + k,
                    class_id=int(table.class_id[a]),
                    box=box,
                    score=float(min(table.score[a], table.score[b]) * 0.9),
                    track_id=int(tids[a]),
                    # interpolated rows are guesses about frames nobody looked
                    # at, so they always land in the review queue
                    flags=FLAG_AUTO | FLAG_NEEDS_REVIEW,
                    box3d=box3d,
                    uncertainty=0.5,
                )
    if len(extra) == 0:
        return table
    return table.concat(extra)


def track_lengths(table: InstanceTable) -> dict[int, int]:
    tids = table.track_id
    valid = tids[tids >= 0]
    if len(valid) == 0:
        return {}
    uniq, counts = np.unique(valid, return_counts=True)
    return {int(k): int(v) for k, v in zip(uniq, counts)}


def drop_short_tracks(table: InstanceTable, min_len: int = 2) -> InstanceTable:
    """Remove tracks seen in fewer than `min_len` frames.

    A detection that appears once and never again is almost always a false
    positive - reflections off wet asphalt and shop signage are the usual
    sources in Vietnamese night footage.
    """
    lengths = track_lengths(table)
    if not lengths:
        return table
    keep_ids = {k for k, v in lengths.items() if v >= min_len}
    tids = table.track_id
    keep = np.array([(int(t) in keep_ids) or int(t) < 0 for t in tids])
    return table.where(keep)
