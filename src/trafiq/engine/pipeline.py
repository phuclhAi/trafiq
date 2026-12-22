"""Stage pipeline: the execution spine of auto-labeling.

A labeling job is a sequence of transforms over a frame - detect, segment,
track, lift to 3D, score uncertainty, validate. Modelling that as an explicit
list of stages rather than one long function buys three things that matter in
practice:

* **Per-stage timing for free.** When a job that should take an hour takes
  twelve, the profiler says which stage owns it instead of leaving you to guess.
* **Resumability.** Stages declare what they produce; a rerun can skip work
  whose output is already on disk.
* **Swappability.** "SAM2 instead of the classical segmenter" is a config edit,
  not a code change, so comparing two label sources is cheap enough to bother
  doing.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from trafiq.core.types import Calibration, CameraView, Frame, InstanceTable


@dataclass(slots=True)
class FrameContext:
    """Mutable per-frame state threaded through the stages."""

    frame: Frame
    image: np.ndarray | None = None
    points: np.ndarray | None = None
    table: InstanceTable = field(default_factory=InstanceTable)
    scratch: dict[str, Any] = field(default_factory=dict)
    # images of Frame.cameras, in order; empty for a single-camera frame
    extra_images: list[np.ndarray | None] = field(default_factory=list)

    @property
    def calib(self) -> Calibration | None:
        return self.frame.calib

    @property
    def width(self) -> int:
        if self.image is not None:
            return int(self.image.shape[1])
        return self.frame.width

    @property
    def height(self) -> int:
        if self.image is not None:
            return int(self.image.shape[0])
        return self.frame.height

    def rows(self) -> np.ndarray:
        return np.arange(len(self.table), dtype=np.int64)

    def views(self) -> list[tuple[int, CameraView, np.ndarray | None]]:
        """(camera_id, view, image) for every camera, primary first.

        Width and height come from the decoded image when there is one, so a
        frame whose metadata lacks sizes still projects correctly. The primary
        view exists whenever there is a primary image, with or without a path.
        """
        f = self.frame
        out: list[tuple[int, CameraView, np.ndarray | None]] = []
        if self.image is not None or f.image_path is not None:
            w = int(self.image.shape[1]) if self.image is not None else f.width
            h = int(self.image.shape[0]) if self.image is not None else f.height
            calib = f.calib if f.calib is not None else (
                Calibration.pinhole(w, h) if w and h else None)
            out.append((0, CameraView(str(f.tags.get("camera", "primary")), f.image_path or "",
                                      calib, w, h), self.image))
        for k, c in enumerate(f.cameras):
            img = self.extra_images[k] if k < len(self.extra_images) else None
            w = int(img.shape[1]) if img is not None else c.width
            h = int(img.shape[0]) if img is not None else c.height
            out.append((k + 1, CameraView(c.name, c.image_path, c.calib, w, h), img))
        return out


@runtime_checkable
class Stage(Protocol):
    """Anything callable on a FrameContext can be a stage."""

    name: str

    def __call__(self, ctx: FrameContext) -> None: ...


class FnStage:
    """Adapt a plain function into a named stage."""

    __slots__ = ("name", "fn", "requires")

    def __init__(self, fn: Callable[[FrameContext], None], name: str | None = None,
                 requires: Sequence[str] = ()) -> None:
        self.fn = fn
        self.name = name or getattr(fn, "__name__", "stage")
        self.requires = tuple(requires)

    def __call__(self, ctx: FrameContext) -> None:
        self.fn(ctx)


@dataclass
class StageStats:
    calls: int = 0
    seconds: float = 0.0
    instances_in: int = 0
    instances_out: int = 0
    errors: int = 0

    @property
    def ms_per_call(self) -> float:
        return 1000.0 * self.seconds / max(self.calls, 1)

    @property
    def delta(self) -> int:
        return self.instances_out - self.instances_in


class Pipeline:
    """An ordered list of stages, run per frame, with timing and error policy."""

    def __init__(
        self,
        stages: Sequence[Stage],
        *,
        name: str = "pipeline",
        on_error: str = "raise",  # raise | skip | warn
    ) -> None:
        if on_error not in ("raise", "skip", "warn"):
            raise ValueError(f"on_error must be raise/skip/warn, got {on_error!r}")
        self.stages = list(stages)
        self.name = name
        self.on_error = on_error
        self.stats: dict[str, StageStats] = defaultdict(StageStats)
        self.frames_done = 0
        self._wall = 0.0

    def __len__(self) -> int:
        return len(self.stages)

    def __repr__(self) -> str:
        names = " -> ".join(s.name for s in self.stages)
        return f"<Pipeline {self.name}: {names}>"

    def run_frame(self, ctx: FrameContext) -> FrameContext:
        for stage in self.stages:
            st = self.stats[stage.name]
            before = len(ctx.table)
            t0 = time.perf_counter()
            try:
                stage(ctx)
            except Exception:
                st.errors += 1
                st.seconds += time.perf_counter() - t0
                if self.on_error == "raise":
                    raise
                if self.on_error == "warn":
                    import traceback

                    traceback.print_exc()
                break
            st.seconds += time.perf_counter() - t0
            st.calls += 1
            st.instances_in += before
            st.instances_out += len(ctx.table)
        self.frames_done += 1
        return ctx

    def run(self, contexts: Iterable[FrameContext]) -> Iterator[FrameContext]:
        t0 = time.perf_counter()
        for ctx in contexts:
            yield self.run_frame(ctx)
        self._wall += time.perf_counter() - t0

    def collect(self, contexts: Iterable[FrameContext]) -> InstanceTable:
        """Run and merge every frame's annotations into one table.

        Merging by concatenating per-frame tables at the end, rather than
        appending row by row into a shared table, keeps the column buffers from
        being reallocated once per detection on long jobs.
        """
        parts: list[InstanceTable] = []
        stuff = InstanceTable()
        for ctx in self.run(contexts):
            if len(ctx.table):
                parts.append(ctx.table)
            for cam, class_id, mask, score in ctx.scratch.get("stuff", ()):
                from trafiq.core import rle

                r = stuff.append(frame_idx=ctx.frame.index, class_id=int(class_id),
                                 box=rle.bbox(mask), score=float(score), mask=mask)
                stuff.camera_id[r] = cam
        # panoptic stuff regions (one per class per image), kept apart from the
        # instances; empty unless a 2D backend produces them
        self.stuff = stuff
        return concat_tables(parts)

    # -- reporting ----------------------------------------------------------

    def report(self) -> dict[str, Any]:
        total = sum(s.seconds for s in self.stats.values())
        return {
            "pipeline": self.name,
            "frames": self.frames_done,
            "wall_seconds": round(self._wall, 3),
            "stage_seconds": round(total, 3),
            "fps": round(self.frames_done / self._wall, 2) if self._wall > 0 else None,
            "stages": [
                {
                    "name": name,
                    "calls": s.calls,
                    "seconds": round(s.seconds, 3),
                    "ms_per_call": round(s.ms_per_call, 2),
                    "share": round(s.seconds / total, 3) if total else 0.0,
                    "instances_delta": s.delta,
                    "errors": s.errors,
                }
                for name, s in sorted(self.stats.items(), key=lambda kv: -kv[1].seconds)
            ],
        }

    def format_report(self) -> str:
        r = self.report()
        lines = [
            f"{r['pipeline']}: {r['frames']} frames in {r['wall_seconds']}s"
            + (f" ({r['fps']} fps)" if r["fps"] else ""),
            f"{'stage':<24}{'calls':>7}{'sec':>9}{'ms/call':>10}{'share':>8}{'+inst':>8}{'err':>5}",
        ]
        for s in r["stages"]:
            lines.append(
                f"{s['name']:<24}{s['calls']:>7}{s['seconds']:>9.3f}"
                f"{s['ms_per_call']:>10.2f}{s['share']:>8.1%}{s['instances_delta']:>8}{s['errors']:>5}"
            )
        return "\n".join(lines)

    def reset_stats(self) -> None:
        self.stats.clear()
        self.frames_done = 0
        self._wall = 0.0


def concat_tables(parts: Sequence[InstanceTable]) -> InstanceTable:
    return InstanceTable.concat_many(parts)
