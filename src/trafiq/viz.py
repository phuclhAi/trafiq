"""Overlay rendering for inspection and QA.

Uses PIL rather than OpenCV so visualization works in the base install. Mask
compositing goes through numpy because PIL's per-polygon alpha blending is far
too slow at 60 instances per frame.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from trafiq.core import rle
from trafiq.core.geometry import box3d_corners
from trafiq.core.types import (
    FLAG_NEEDS_REVIEW,
    FLAG_OCCLUDED,
    FLAG_TRUNCATED,
    Calibration,
    InstanceTable,
)
from trafiq.taxonomy import Taxonomy, default_taxonomy

_FONT: ImageFont.ImageFont | None = None


def _font(size: int = 12) -> ImageFont.ImageFont:
    global _FONT
    if _FONT is None:
        try:
            _FONT = ImageFont.truetype("arial.ttf", size)
        except OSError:
            _FONT = ImageFont.load_default()
    return _FONT


def draw_instances(
    image: np.ndarray,
    table: InstanceTable,
    taxonomy: Taxonomy | None = None,
    *,
    rows: np.ndarray | None = None,
    show_masks: bool = True,
    show_labels: bool = True,
    show_track: bool = False,
    show_score: bool = True,
    mask_alpha: float = 0.45,
    box_width: int = 2,
    vietnamese: bool = False,
) -> np.ndarray:
    """Composite boxes, masks and labels over an RGB image."""
    tax = taxonomy or default_taxonomy()
    out = image.copy()
    if rows is None:
        rows = np.arange(len(table))
    rows = np.asarray(rows, dtype=np.int64)
    if len(rows) == 0:
        return out

    if show_masks:
        out = _composite_masks(out, table, rows, tax, mask_alpha)

    pil = Image.fromarray(out)
    draw = ImageDraw.Draw(pil)
    font = _font()
    for r in rows:
        cid = int(table.class_id[r])
        cdef = tax.get(cid)
        color = cdef.color if cdef else (230, 230, 230)
        x1, y1, x2, y2 = (float(v) for v in table.box[r])
        flags = int(table.flags[r])
        # dashed for anything flagged for human attention
        if flags & FLAG_NEEDS_REVIEW:
            _dashed_rect(draw, (x1, y1, x2, y2), (255, 64, 64), box_width + 1)
        else:
            draw.rectangle([x1, y1, x2, y2], outline=color, width=box_width)

        if not show_labels:
            continue
        name = (cdef.vi or cdef.name) if (vietnamese and cdef) else (cdef.name if cdef else str(cid))
        parts = [name]
        if show_score:
            parts.append(f"{float(table.score[r]):.2f}")
        if show_track and int(table.track_id[r]) >= 0:
            parts.append(f"#{int(table.track_id[r])}")
        if flags & FLAG_OCCLUDED:
            parts.append("occ")
        if flags & FLAG_TRUNCATED:
            parts.append("trunc")
        text = " ".join(parts)
        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0.0, y1 - th - 3)
        draw.rectangle([x1, ty, x1 + tw + 4, ty + th + 3], fill=color)
        draw.text((x1 + 2, ty + 1), text, fill=_contrast_text(color), font=font)
    return np.asarray(pil)


def _composite_masks(
    image: np.ndarray, table: InstanceTable, rows: np.ndarray, tax: Taxonomy, alpha: float
) -> np.ndarray:
    """Blend every instance mask in one pass.

    Building a single colour layer plus a coverage mask and blending once keeps
    this O(pixels) rather than O(instances x pixels), which matters when a frame
    carries 60 overlapping motorbikes.
    """
    h, w = image.shape[:2]
    layer = np.zeros((h, w, 3), dtype=np.float32)
    covered = np.zeros((h, w), dtype=bool)
    any_mask = False
    for r in rows:
        m = table.masks[r]
        if m is None:
            continue
        if list(m["size"]) != [h, w]:
            continue
        dec = rle.decode(m)
        cdef = tax.get(int(table.class_id[r]))
        color = np.array(cdef.color if cdef else (220, 220, 220), dtype=np.float32)
        layer[dec] = color
        covered |= dec
        any_mask = True
    if not any_mask:
        return image
    out = image.astype(np.float32)
    out[covered] = out[covered] * (1 - alpha) + layer[covered] * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def _dashed_rect(draw: ImageDraw.ImageDraw, box, color, width: int, dash: int = 6) -> None:
    x1, y1, x2, y2 = box
    for x in range(int(x1), int(x2), dash * 2):
        draw.line([x, y1, min(x + dash, x2), y1], fill=color, width=width)
        draw.line([x, y2, min(x + dash, x2), y2], fill=color, width=width)
    for y in range(int(y1), int(y2), dash * 2):
        draw.line([x1, y, x1, min(y + dash, y2)], fill=color, width=width)
        draw.line([x2, y, x2, min(y + dash, y2)], fill=color, width=width)


def _contrast_text(color) -> tuple[int, int, int]:
    lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
    return (0, 0, 0) if lum > 150 else (255, 255, 255)


def draw_boxes3d(
    image: np.ndarray,
    boxes3d: np.ndarray,
    calib: Calibration,
    colors: list[tuple[int, int, int]] | None = None,
    width: int = 2,
) -> np.ndarray:
    """Project 3D boxes as wireframes. The front face is drawn with a cross so
    heading is readable at a glance - without it a yaw error of pi looks fine."""
    boxes3d = np.asarray(boxes3d, dtype=np.float64).reshape(-1, 7)
    if len(boxes3d) == 0:
        return image
    pil = Image.fromarray(image.copy())
    draw = ImageDraw.Draw(pil)
    corners = box3d_corners(boxes3d)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]
    for i, c in enumerate(corners):
        hom = np.concatenate([c, np.ones((8, 1))], axis=1)
        cam = hom @ calib.lidar2cam.T
        if (cam[:, 2] <= 0.2).any():
            continue
        uv = cam[:, :3] @ calib.K.T
        uv = uv[:, :2] / uv[:, 2:3]
        col = colors[i] if colors else (0, 255, 128)
        for a, b in edges:
            draw.line([tuple(uv[a]), tuple(uv[b])], fill=col, width=width)
        # heading cross on the +X (front) face: corners 1,2,6,5
        draw.line([tuple(uv[1]), tuple(uv[6])], fill=col, width=1)
        draw.line([tuple(uv[2]), tuple(uv[5])], fill=col, width=1)
    return np.asarray(pil)


def draw_points(
    image: np.ndarray,
    points: np.ndarray,
    calib: Calibration,
    max_depth: float = 70.0,
    radius: int = 0,
) -> np.ndarray:
    """Overlay projected LiDAR returns, coloured by range."""
    from trafiq.core.geometry import points_in_image, project_points

    h, w = image.shape[:2]
    uv, depth = project_points(points[:, :3], calib.P)
    keep = points_in_image(uv, depth, w, h)
    uv, depth = uv[keep], depth[keep]
    if len(uv) == 0:
        return image
    out = image.copy()
    t = np.clip(depth / max_depth, 0, 1)
    col = np.stack([255 * (1 - t), 90 + 120 * t, 255 * t], axis=1).astype(np.uint8)
    xs = uv[:, 0].astype(np.int32)
    ys = uv[:, 1].astype(np.int32)
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            x = np.clip(xs + dx, 0, w - 1)
            y = np.clip(ys + dy, 0, h - 1)
            out[y, x] = col
    return out


def render_bev(
    table: InstanceTable,
    points: np.ndarray | None = None,
    taxonomy: Taxonomy | None = None,
    *,
    rows: np.ndarray | None = None,
    x_range: tuple[float, float] = (0.0, 70.0),
    y_range: tuple[float, float] = (-25.0, 25.0),
    resolution: float = 0.1,
) -> np.ndarray:
    """Bird's-eye view of 3D boxes over a point-cloud density map.

    This is the view that makes 3D label errors obvious: a box that looks
    plausible in the image is visibly floating off the road here.
    """
    tax = taxonomy or default_taxonomy()
    w = int((x_range[1] - x_range[0]) / resolution)
    h = int((y_range[1] - y_range[0]) / resolution)
    canvas = np.full((h, w, 3), 18, dtype=np.uint8)

    def to_px(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        px = ((x - x_range[0]) / resolution).astype(np.int32)
        py = ((y_range[1] - y) / resolution).astype(np.int32)
        return px, py

    if points is not None and len(points):
        px, py = to_px(points[:, 0], points[:, 1])
        ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        px, py = px[ok], py[ok]
        z = points[ok, 2]
        shade = np.clip(80 + (z + 2.0) * 45, 40, 255).astype(np.uint8)
        canvas[py, px] = np.stack([shade, shade, shade], axis=1)

    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil)
    if rows is None:
        rows = np.arange(len(table))
    for r in np.asarray(rows, dtype=np.int64):
        b = table.box3d[r]
        if np.isnan(b[0]):
            continue
        poly = box3d_corners(b[None, :].astype(np.float64))[0][:4, :2]
        px, py = to_px(poly[:, 0], poly[:, 1])
        cdef = tax.get(int(table.class_id[r]))
        color = cdef.color if cdef else (220, 220, 220)
        pts = [(int(a), int(bb)) for a, bb in zip(px, py)]
        draw.polygon(pts, outline=color)
        # heading tick on the front edge
        draw.line([pts[1], pts[2]], fill=(255, 255, 255), width=2)
    # ego marker
    ex, ey = to_px(np.array([0.0]), np.array([0.0]))
    draw.ellipse([int(ex[0]) - 4, int(ey[0]) - 4, int(ex[0]) + 4, int(ey[0]) + 4],
                 outline=(255, 80, 80), width=2)
    return np.asarray(pil)


def save_image(arr: np.ndarray, path: str | Path, quality: int = 92) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(arr)
    if p.suffix.lower() in (".jpg", ".jpeg"):
        img.save(p, quality=quality)
    else:
        img.save(p)


def make_contact_sheet(images: list[np.ndarray], cols: int = 3, pad: int = 4) -> np.ndarray:
    """Tile images into a single grid for quick side-by-side review."""
    if not images:
        raise ValueError("no images given")
    h = max(im.shape[0] for im in images)
    w = max(im.shape[1] for im in images)
    rows = (len(images) + cols - 1) // cols
    sheet = np.full((rows * (h + pad) + pad, cols * (w + pad) + pad, 3), 30, dtype=np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        y = pad + r * (h + pad)
        x = pad + c * (w + pad)
        sheet[y : y + im.shape[0], x : x + im.shape[1]] = im
    return sheet
