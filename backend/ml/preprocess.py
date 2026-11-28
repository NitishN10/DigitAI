"""Canonical single-digit preprocessing & input validation for DigitAI.

Both canvas drawings and uploaded images flow through this exact pipeline
so inference receives inputs formatted consistently with MNIST training data.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter, ImageOps


@dataclass
class PreprocessResult:
    status: str  # "ok" | "blank" | "invalid"
    message: str
    grid_28x28: Optional[np.ndarray] = None
    diagnostics: Optional[dict] = None


def _otsu_threshold(values: np.ndarray) -> float:
    """Compute Otsu threshold for float values in [0, 255]."""
    hist, bin_edges = np.histogram(values.ravel(), bins=256, range=(0.0, 255.0))
    total = values.size
    if total == 0:
        return 0.0
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) * 0.5
    weight1 = np.cumsum(hist)
    weight2 = total - weight1
    sum_total = np.sum(hist * bin_centers)
    mean1 = np.cumsum(hist * bin_centers) / np.maximum(weight1, 1e-8)
    mean2 = (sum_total - np.cumsum(hist * bin_centers)) / np.maximum(weight2, 1e-8)
    between_var = weight1 * weight2 * (mean1 - mean2) ** 2
    idx = int(np.argmax(between_var))
    return float(bin_centers[idx])


def _count_connected_components(binary: np.ndarray, min_area: int = 4) -> Tuple[int, list[int]]:
    """Count 8-connected components in a 2D boolean mask using pure NumPy."""
    h, w = binary.shape
    visited = np.zeros((h, w), dtype=bool)
    areas: list[int] = []

    for y in range(h):
        for x in range(w):
            if not binary[y, x] or visited[y, x]:
                continue
            stack = [(y, x)]
            visited[y, x] = True
            area = 0
            while stack:
                cy, cx = stack.pop()
                area += 1
                for dy in (-1, 0, 1):
                    ny = cy + dy
                    if ny < 0 or ny >= h:
                        continue
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        nx = cx + dx
                        if 0 <= nx < w and binary[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            stack.append((ny, nx))
            if area >= min_area:
                areas.append(area)

    return len(areas), areas


def _shift_bilinear(grid: np.ndarray, shift_x: float, shift_y: float) -> np.ndarray:
    """Shift a 28x28 float32 image by (shift_x, shift_y) using bilinear sampling."""
    h, w = grid.shape
    yy, xx = np.mgrid[0:h, 0:w].astype("float32")
    src_x = xx - shift_x
    src_y = yy - shift_y

    x0 = np.floor(src_x).astype(int)
    y0 = np.floor(src_y).astype(int)
    x1 = x0 + 1
    y1 = y0 + 1

    wx = src_x - x0
    wy = src_y - y0

    def sample(iy: np.ndarray, ix: np.ndarray) -> np.ndarray:
        valid = (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
        cy = np.clip(iy, 0, h - 1)
        cx = np.clip(ix, 0, w - 1)
        return np.where(valid, grid[cy, cx], 0.0)

    v00 = sample(y0, x0)
    v01 = sample(y0, x1)
    v10 = sample(y1, x0)
    v11 = sample(y1, x1)

    out = (
        v00 * (1.0 - wx) * (1.0 - wy)
        + v01 * wx * (1.0 - wy)
        + v10 * (1.0 - wx) * wy
        + v11 * wx * wy
    )
    return np.clip(out, 0.0, 1.0).astype("float32")


def _image_to_grayscale_array(img: Image.Image) -> np.ndarray:
    """Handle EXIF orientation and alpha transparency cleanly before grayscale conversion."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        arr = np.array(rgba, dtype="float32")
        alpha = arr[:, :, 3] / 255.0
        rgb_lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

        opaque_mask = alpha > 0.2
        if np.any(opaque_mask):
            mean_opaque_lum = float(np.mean(rgb_lum[opaque_mask]))
            # Dark strokes on transparent background -> composite over white
            # Bright strokes on transparent background -> composite over black
            bg_val = 255.0 if mean_opaque_lum < 128.0 else 0.0
        else:
            bg_val = 0.0

        gray = rgb_lum * alpha + bg_val * (1.0 - alpha)
        return np.clip(gray, 0.0, 255.0).astype("float32")

    return np.array(img.convert("L"), dtype="float32")


def decode_base64_image(data_url_or_b64: str) -> bytes:
    """Decode a data URL or raw base64 string into image bytes."""
    payload = data_url_or_b64.split(",", 1)[1] if "," in data_url_or_b64 else data_url_or_b64
    return base64.b64decode(payload, validate=True)


def preprocess_image_bytes(image_bytes: bytes, source_kind: str = "upload") -> PreprocessResult:
    """Decode raw image bytes and run canonical MNIST preprocessing + validation."""
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.load()
    except Exception:
        return PreprocessResult(
            status="invalid",
            message="Invalid image. Please upload a handwritten digit.",
        )

    gray = _image_to_grayscale_array(img)
    return preprocess_grayscale_array(gray, source_kind=source_kind)


def preprocess_grayscale_array(gray: np.ndarray, source_kind: str = "canvas") -> PreprocessResult:
    """Normalize a 2D grayscale array (0..255) into a validated 28x28 MNIST tensor."""
    h, w = gray.shape
    if h < 14 or w < 14:
        return PreprocessResult(
            status="invalid",
            message="Invalid image. Please upload a handwritten digit.",
        )

    # Cap huge uploads for fast, consistent processing while keeping crisp detail
    max_dim = max(h, w)
    if max_dim > 512:
        scale = 512.0 / max_dim
        pil_tmp = Image.fromarray(np.clip(gray, 0, 255).astype("uint8"), mode="L")
        pil_tmp = pil_tmp.resize((max(28, int(w * scale)), max(28, int(h * scale))), Image.Resampling.LANCZOS)
        gray = np.array(pil_tmp, dtype="float32")
        h, w = gray.shape

    # Contrast check before inversion
    p_low, p_high = np.percentile(gray, [2, 99.5])
    if (p_high - p_low) < 18.0:
        msg = (
            "No digit detected. Please draw a digit."
            if source_kind == "canvas"
            else "Invalid image. Please upload a handwritten digit."
        )
        return PreprocessResult(status="blank", message=msg, diagnostics={"reason": "low_contrast"})

    # Border ring polarity detection (outer 5% frame)
    bw = max(1, int(round(w * 0.05)))
    bh = max(1, int(round(h * 0.05)))
    border_pixels = np.concatenate([
        gray[:bh, :].ravel(),
        gray[-bh:, :].ravel(),
        gray[:, :bw].ravel(),
        gray[:, -bw:].ravel(),
    ])
    border_med = float(np.median(border_pixels))
    overall_med = float(np.median(gray))

    # Light background -> invert so foreground digit is bright on black
    if border_med > 127.0 or (border_med > 90.0 and overall_med > 140.0):
        fg = 255.0 - gray
    else:
        fg = gray.copy()

    # Background floor removal using low percentile of the border
    fg_border = np.concatenate([
        fg[:bh, :].ravel(),
        fg[-bh:, :].ravel(),
        fg[:, :bw].ravel(),
        fg[:, -bw:].ravel(),
    ])
    bg_floor = float(np.percentile(fg_border, 70))
    fg = np.clip(fg - bg_floor, 0.0, 255.0)

    peak = float(np.max(fg))
    if peak < 20.0:
        msg = (
            "No digit detected. Please draw a digit."
            if source_kind == "canvas"
            else "Invalid image. Please upload a handwritten digit."
        )
        return PreprocessResult(status="blank", message=msg, diagnostics={"reason": "no_foreground"})

    # Contrast normalize to [0, 255]
    fg = (fg / peak) * 255.0

    # Adaptive foreground segmentation via Otsu threshold
    otsu = _otsu_threshold(fg)
    soft_floor = max(18.0, otsu * 0.42)
    fg = np.where(fg >= soft_floor, fg, 0.0)

    mask = fg >= max(24.0, otsu * 0.52)
    fg_count = int(np.sum(mask))
    fg_ratio = fg_count / float(h * w)

    # Check blank / nearly-blank / solid filled images
    min_pixels = max(8, int(0.0012 * h * w))
    if fg_count < min_pixels:
        msg = (
            "No digit detected. Please draw a digit."
            if source_kind == "canvas"
            else "Invalid image. Please upload a handwritten digit."
        )
        return PreprocessResult(
            status="blank",
            message=msg,
            diagnostics={"reason": "too_few_pixels", "fg_count": fg_count},
        )

    if fg_ratio > 0.72:
        return PreprocessResult(
            status="invalid",
            message="Invalid image. Please upload a handwritten digit.",
            diagnostics={"reason": "solid_fill", "fg_ratio": round(fg_ratio, 3)},
        )

    # Remove isolated 1-2px speckles via neighbor count before bounding box crop
    padded_mask = np.pad(mask.astype("uint8"), 1, mode="constant")
    neighbor_sum = (
        padded_mask[:-2, :-2] + padded_mask[:-2, 1:-1] + padded_mask[:-2, 2:]
        + padded_mask[1:-1, :-2] + padded_mask[1:-1, 2:]
        + padded_mask[2:, :-2] + padded_mask[2:, 1:-1] + padded_mask[2:, 2:]
    )
    clean_mask = mask & (neighbor_sum >= 2)
    if np.sum(clean_mask) < min_pixels:
        clean_mask = mask

    ys, xs = np.where(clean_mask)
    if len(ys) == 0:
        return PreprocessResult(
            status="blank",
            message="No digit detected. Please draw a digit.",
        )

    y_min, y_max = int(ys.min()), int(ys.max()) + 1
    x_min, x_max = int(xs.min()), int(xs.max()) + 1
    box_h = y_max - y_min
    box_w = x_max - x_min

    # Reject tiny accidental dots
    if max(box_w, box_h) < max(4, int(0.04 * min(h, w))):
        msg = (
            "No digit detected. Please draw a digit."
            if source_kind == "canvas"
            else "Invalid image. Please upload a handwritten digit."
        )
        return PreprocessResult(
            status="blank",
            message=msg,
            diagnostics={"reason": "tiny_box", "box": [box_w, box_h]},
        )

    # Reject extreme flat horizontal lines before squashing
    raw_aspect = box_w / float(max(1, box_h))
    if raw_aspect > 3.2:
        return PreprocessResult(
            status="invalid",
            message="Unable to recognize this input. Please try again.",
            diagnostics={"reason": "flat_line", "aspect_ratio": round(raw_aspect, 2)},
        )

    crop = fg[y_min:y_max, x_min:x_max]
    crop_mask = clean_mask[y_min:y_max, x_min:x_max]

    # Compensate for ultra-thin strokes on large images so 20x20 resize doesn't vanish
    crop_max = max(box_w, box_h)
    crop_fill = float(np.mean(crop_mask))
    crop_img = Image.fromarray(np.clip(crop, 0, 255).astype("uint8"), mode="L")
    if crop_max >= 56 and crop_fill < 0.14:
        k_size = 5 if crop_max >= 160 else 3
        crop_img = crop_img.filter(ImageFilter.MaxFilter(size=k_size))

    # Preserve aspect ratio inside 20x20 MNIST bounding box
    scale = 20.0 / float(crop_max)
    scaled_w = max(1, int(round(box_w * scale)))
    scaled_h = max(1, int(round(box_h * scale)))
    resized = crop_img.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)
    resized_arr = np.array(resized, dtype="float32") / 255.0

    # Place geometrically inside 28x28
    canvas_28 = np.zeros((28, 28), dtype="float32")
    ox = (28 - scaled_w) // 2
    oy = (28 - scaled_h) // 2
    canvas_28[oy : oy + scaled_h, ox : ox + scaled_w] = resized_arr

    # Center by center-of-mass toward (13.5, 13.5) with edge clamping
    mass = float(np.sum(canvas_28))
    if mass <= 1e-4:
        return PreprocessResult(
            status="blank",
            message="No digit detected. Please draw a digit.",
        )

    yy, xx = np.mgrid[0:28, 0:28].astype("float32")
    cx = float(np.sum(xx * canvas_28) / mass)
    cy = float(np.sum(yy * canvas_28) / mass)
    shift_x = float(np.clip(13.5 - cx, -4.0, 4.0))
    shift_y = float(np.clip(13.5 - cy, -4.0, 4.0))
    centered_28 = _shift_bilinear(canvas_28, shift_x, shift_y)

    # Normalize peak ink intensity to MNIST range [0, 1]
    peak_28 = float(np.max(centered_28))
    if peak_28 > 0.0:
        centered_28 = np.clip(centered_28 / peak_28, 0.0, 1.0)

    # Structural validation on the final 28x28 grid
    bin_28 = centered_28 > 0.18
    ys28, xs28 = np.where(bin_28)
    if len(ys28) < 6:
        return PreprocessResult(
            status="blank",
            message="No digit detected. Please draw a digit.",
        )

    w28 = int(xs28.max() - xs28.min() + 1)
    h28 = int(ys28.max() - ys28.min() + 1)
    fill_28 = float(np.sum(bin_28)) / float(max(1, w28 * h28))
    n_comp, comp_areas = _count_connected_components(bin_28, min_area=4)

    # Reject dense random scribbles / fragmented multi-blob patterns
    if n_comp >= 5:
        return PreprocessResult(
            status="invalid",
            message="Unable to recognize this input. Please try again.",
            diagnostics={"reason": "fragmented_components", "components": n_comp},
        )

    if w28 >= 14 and h28 >= 14 and fill_28 > 0.86:
        return PreprocessResult(
            status="invalid",
            message="Unable to recognize this input. Please try again.",
            diagnostics={"reason": "dense_scribble", "fill_28": round(fill_28, 3)},
        )

    return PreprocessResult(
        status="ok",
        message="Preprocessed successfully.",
        grid_28x28=centered_28.astype("float32"),
        diagnostics={
            "aspect_ratio": round(raw_aspect, 2),
            "w28": w28,
            "h28": h28,
            "fill_28": round(fill_28, 3),
            "components": n_comp,
            "comp_areas": comp_areas,
        },
    )


def preprocess_flat_pixels(pixels: list[float]) -> PreprocessResult:
    """Validate and normalize an already-28x28 pixel list (legacy/API clients)."""
    arr = np.clip(np.array(pixels, dtype="float32"), 0.0, 1.0).reshape(28, 28)
    # Invert if white background was passed directly
    border_vals = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if float(np.median(border_vals)) > 0.5:
        arr = 1.0 - arr

    fg_pixels = int(np.sum(arr > 0.18))
    if fg_pixels < 6 or float(np.sum(arr)) < 2.0:
        return PreprocessResult(
            status="blank",
            message="No digit detected. Please draw a digit.",
        )

    return preprocess_grayscale_array((arr * 255.0).astype("float32"), source_kind="canvas")
