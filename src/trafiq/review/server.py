"""A local review UI, on the standard library only.

Deliberately not FastAPI. The point of this server is to be runnable the moment
the tool is installed, on a machine with nothing but numpy and pillow - adding a
web framework to look at your own labels would undo that. `http.server` with a
handful of routes is enough for one reviewer on localhost, which is the actual
use case; anything multi-user belongs in CVAT, and `trafiq convert --to cvat`
is how you get there.

Routes:
    GET  /                      the page
    GET  /api/queue             review queue, worst first
    GET  /api/frame/<i>         one frame's instances as JSON
    GET  /img/<i>               rendered frame with overlays
    POST /api/verdict           record accept / reject / edit-class
    POST /api/save              write decisions back to the .npz
"""

from __future__ import annotations

import io
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from trafiq.core.types import (
    FLAG_CONFIDENT,
    FLAG_HUMAN,
    FLAG_NEEDS_REVIEW,
    InstanceTable,
)
from trafiq.taxonomy import Taxonomy, default_taxonomy

_STATIC = Path(__file__).parent / "static"


class ReviewState:
    """Everything the handler needs, guarded by one lock."""

    def __init__(self, dataset_dir, labels_path, taxonomy: Taxonomy) -> None:
        from trafiq.io.dataset import Dataset
        from trafiq.quality import review_queue, score_uncertainty

        self.lock = threading.Lock()
        self.tax = taxonomy
        self.ds = Dataset.from_directory(dataset_dir)
        self.labels_path = Path(labels_path) if labels_path else None
        if self.labels_path and self.labels_path.exists():
            self.table = InstanceTable.from_npz(self.labels_path)
        elif self.ds.ground_truth is not None:
            self.table = self.ds.ground_truth
            self.labels_path = Path(dataset_dir) / "reviewed.npz"
        else:
            raise FileNotFoundError("no labels found; pass --labels")
        score_uncertainty(self.table, self.tax)
        self.queue = review_queue(self.table, fraction=1.0, by_track=True)
        self.groups = self.table.frame_slices()
        self.decisions: dict[int, str] = {}
        self._img_cache: dict[int, bytes] = {}

    def class_name(self, row: int) -> str:
        cdef = self.tax.get(int(self.table.class_id[row]))
        return cdef.name if cdef else str(int(self.table.class_id[row]))

    def queue_item(self, row: int) -> dict:
        return {
            "row": row,
            "frame": int(self.table.frame_idx[row]),
            "cls": self.class_name(row),
            "uncertainty": float(self.table.uncertainty[row]),
            "verdict": self.decisions.get(row, ""),
        }

    def frame_payload(self, frame_idx: int) -> dict:
        rows = self.groups.get(frame_idx, np.empty(0, dtype=np.int64))
        items = []
        for r in rows:
            cdef = self.tax.get(int(self.table.class_id[r]))
            items.append(
                {
                    "row": int(r),
                    "cls": cdef.name if cdef else str(int(self.table.class_id[r])),
                    "cls_vi": cdef.vi if cdef else "",
                    "box": [float(v) for v in self.table.box[r]],
                    "score": float(self.table.score[r]),
                    "uncertainty": float(self.table.uncertainty[r]),
                    "track": int(self.table.track_id[r]),
                    "needs_review": bool(self.table.flags[r] & FLAG_NEEDS_REVIEW),
                    "verdict": self.decisions.get(int(r), ""),
                }
            )
        f = next((x for x in self.ds if x.index == frame_idx), None)
        return {
            "frame": frame_idx,
            "width": f.width if f else 0,
            "height": f.height if f else 0,
            "image": f.image_path if f else None,
            "instances": items,
        }

    def render(self, frame_idx: int) -> bytes:
        if frame_idx in self._img_cache:
            return self._img_cache[frame_idx]
        from PIL import Image

        from trafiq import viz

        f = next((x for x in self.ds if x.index == frame_idx), None)
        if f is None:
            return b""
        img = self.ds.load_image(f)
        if img is None:
            return b""
        rows = self.groups.get(frame_idx, np.empty(0, dtype=np.int64))
        vis = viz.draw_instances(img, self.table, self.tax, rows=rows, show_track=True)
        buf = io.BytesIO()
        Image.fromarray(vis).save(buf, format="JPEG", quality=85)
        data = buf.getvalue()
        # bounded cache: a long session should not accumulate every frame
        if len(self._img_cache) > 48:
            self._img_cache.clear()
        self._img_cache[frame_idx] = data
        return data

    def apply_verdict(self, row: int, verdict: str, new_class: str | None) -> None:
        self.decisions[row] = verdict
        rows = np.array([row])
        if verdict == "accept":
            self.table.clear_flags(rows, FLAG_NEEDS_REVIEW)
            self.table.add_flags(rows, FLAG_CONFIDENT | FLAG_HUMAN)
        elif verdict == "reject":
            self.table.add_flags(rows, FLAG_NEEDS_REVIEW)
            self.table.score[row] = 0.0
        elif verdict == "reclass" and new_class:
            cdef = self.tax.get(new_class)
            if cdef is not None:
                self.table.class_id[row] = cdef.id
                self.table.add_flags(rows, FLAG_HUMAN | FLAG_CONFIDENT)
                self.table.clear_flags(rows, FLAG_NEEDS_REVIEW)
        self._img_cache.pop(int(self.table.frame_idx[row]), None)

    def save(self) -> str:
        # rejected instances are dropped rather than kept at score 0, so the
        # saved file is directly usable as a label set
        keep = np.array(
            [self.decisions.get(i) != "reject" for i in range(len(self.table))]
        )
        out = self.table.where(keep)
        out.meta["reviewed"] = True
        out.to_npz(self.labels_path)
        return str(self.labels_path)

    def stats(self) -> dict:
        counts: dict[str, int] = {}
        for v in self.decisions.values():
            counts[v] = counts.get(v, 0) + 1
        return {
            "total": len(self.table),
            "queued": int(len(self.queue)),
            "decided": len(self.decisions),
            **counts,
        }


def _make_handler(state: ReviewState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:  # quiet by default
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                html = (_STATIC / "review.html").read_bytes()
                self._send(200, html, "text/html; charset=utf-8")
                return
            if path == "/api/meta":
                with state.lock:
                    frames = sorted(state.groups)
                    self._json(
                        {
                            "frames": frames,
                            "classes": [
                                {"name": c.name, "vi": c.vi, "color": list(c.color)}
                                for c in state.tax
                            ],
                            "stats": state.stats(),
                        }
                    )
                return
            if path == "/api/queue":
                q = parse_qs(parsed.query)
                limit = int(q.get("limit", ["200"])[0])
                with state.lock:
                    items = [state.queue_item(int(r)) for r in state.queue[:limit]]
                self._json({"items": items})
                return
            if path.startswith("/api/frame/"):
                idx = int(path.rsplit("/", 1)[1])
                with state.lock:
                    self._json(state.frame_payload(idx))
                return
            if path.startswith("/img/"):
                idx = int(path.rsplit("/", 1)[1])
                with state.lock:
                    data = state.render(idx)
                if not data:
                    self._send(404, b"no image", "text/plain")
                else:
                    self._send(200, data, "image/jpeg")
                return
            self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length) if length else b"{}"
            try:
                payload = json.loads(body.decode("utf-8"))
            except json.JSONDecodeError:
                self._json({"error": "bad json"}, 400)
                return
            path = urlparse(self.path).path
            if path == "/api/verdict":
                with state.lock:
                    state.apply_verdict(
                        int(payload["row"]), payload.get("verdict", "accept"),
                        payload.get("class"),
                    )
                    self._json({"ok": True, "stats": state.stats()})
                return
            if path == "/api/save":
                with state.lock:
                    dest = state.save()
                self._json({"ok": True, "path": dest})
                return
            self._json({"error": "unknown endpoint"}, 404)

    return Handler


def serve(
    dataset_dir,
    labels_path=None,
    *,
    host: str = "127.0.0.1",
    port: int = 8777,
    taxonomy: Taxonomy | None = None,
    open_browser: bool = True,
) -> None:
    state = ReviewState(dataset_dir, labels_path, taxonomy or default_taxonomy())
    server = ThreadingHTTPServer((host, port), _make_handler(state))
    url = f"http://{host}:{port}/"
    print(f"trafiq review  ->  {url}")
    print(f"  {len(state.table)} instances, {len(state.queue)} queued, "
          f"{len(state.groups)} frames")
    print("  ctrl-c to stop (remember to press Save in the UI first)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        server.server_close()
