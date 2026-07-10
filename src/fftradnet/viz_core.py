from __future__ import annotations

from typing import Any
import numpy as np
import cv2


# ----------------------------
# Image helpers
# ----------------------------
def to_bgr_uint8(img: np.ndarray, *, assume_rgb: bool = True) -> np.ndarray:
    """
    Convert an image-like array to contiguous BGR uint8.

    Supports:
      - HxW, HxWx1, HxWx3, CHW (1/3,H,W)
      - float/uint16/etc (robust normalization)
      - RGB->BGR conversion when 3 channels (assume_rgb=True)

    Note: if your input is already BGR, call to_bgr_uint8(..., assume_rgb=False).
    """
    x = np.asarray(img)

    # CHW -> HWC
    if x.ndim == 3 and x.shape[0] in (1, 3) and x.shape[-1] not in (1, 3):
        x = np.transpose(x, (1, 2, 0))

    # HxW -> HxWx1
    if x.ndim == 2:
        x = x[..., None]

    if x.ndim != 3:
        # last-resort reshape
        x = x.reshape((-1, 1, 1))

    # Normalize to uint8 if needed
    if x.dtype != np.uint8:
        xf = x.astype(np.float32, copy=False)

        # robust scaling
        lo = float(np.percentile(xf, 1))
        hi = float(np.percentile(xf, 99))
        if not np.isfinite(lo):
            lo = float(np.min(xf))
        if not np.isfinite(hi):
            hi = float(np.max(xf))
        if hi <= lo:
            hi = lo + 1e-6

        xf = (xf - lo) / (hi - lo)
        x = (xf * 255.0).clip(0, 255).astype(np.uint8)

    # Channels
    if x.shape[2] == 1:
        x = cv2.cvtColor(x, cv2.COLOR_GRAY2BGR)
    else:
        x = x[:, :, :3]
        if assume_rgb:
            x = cv2.cvtColor(x, cv2.COLOR_RGB2BGR)

    return np.ascontiguousarray(x)


def _interp_for_resize(src_hw: tuple[int, int], dst_hw: tuple[int, int]) -> int:
    sh, sw = src_hw
    dh, dw = dst_hw
    if dh >= sh and dw >= sw:
        return cv2.INTER_LINEAR
    return cv2.INTER_AREA


def resize_keep_aspect(
    img_bgr: np.ndarray,
    target_hw: tuple[int, int],
    *,
    pad_color: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """
    Letterbox resize: keeps aspect ratio inside (target_h,target_w) and pads.
    """
    th, tw = target_hw
    h, w = img_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return np.full((th, tw, 3), pad_color, dtype=np.uint8)

    s = min(tw / w, th / h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    interp = _interp_for_resize((h, w), (nh, nw))
    r = cv2.resize(img_bgr, (nw, nh), interpolation=interp)

    out = np.full((th, tw, 3), pad_color, dtype=np.uint8)
    y0, x0 = (th - nh) // 2, (tw - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    return out


def tile_2x2(p1, p2, p3, p4, cell_hw=(540, 960), gap=10, pad_color=(0, 0, 0)):
    """
    Simple 2x2 tiling with padding + gap.
    """
    th, tw = cell_hw
    a = resize_keep_aspect(to_bgr_uint8(p1), (th, tw), pad_color=pad_color)
    b = resize_keep_aspect(to_bgr_uint8(p2), (th, tw), pad_color=pad_color)
    c = resize_keep_aspect(to_bgr_uint8(p3), (th, tw), pad_color=pad_color)
    d = resize_keep_aspect(to_bgr_uint8(p4), (th, tw), pad_color=pad_color)

    gcol = np.full((th, gap, 3), pad_color, np.uint8)
    grow = np.full((gap, tw * 2 + gap, 3), pad_color, np.uint8)

    return np.vstack([np.hstack([a, gcol, b]),
                      grow,
                      np.hstack([c, gcol, d])])


# ----------------------------
# Text rendering (sharper + scalable)
# ----------------------------
def _auto_text_scale(img_h: int, *, base_h: int = 540, base_scale: float = 0.55) -> float:
    """
    Scale text relative to image height (prevents tiny/low-res text).
    """
    s = (img_h / float(base_h)) * base_scale
    return float(np.clip(s, 0.35, 1.10))


def draw_text_bg(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    *,
    color: tuple[int, int, int] = (255, 255, 255),
    bg: tuple[int, int, int] = (0, 0, 0),
    scale: float | None = None,
    thickness: int | None = None,
    pad: int = 5,
) -> None:
    """
    Draw text with a solid background rectangle for readability.
    org is baseline-left (OpenCV convention).
    """
    if img is None or img.size == 0:
        return

    h = img.shape[0]
    if scale is None:
        scale = _auto_text_scale(h)
    if thickness is None:
        thickness = 2 if h >= 400 else 1

    x, y = int(org[0]), int(org[1])
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)

    x0 = max(0, x - pad)
    y0 = max(0, y - th - pad)
    x1 = min(img.shape[1] - 1, x + tw + pad)
    y1 = min(img.shape[0] - 1, y + baseline + pad)

    cv2.rectangle(img, (x0, y0), (x1, y1), bg, -1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def _draw_title(img: np.ndarray, title: str) -> None:
    if not title:
        return
    h, w = img.shape[:2]
    scale = _auto_text_scale(h, base_h=540, base_scale=0.75)
    thickness = 2 if h >= 420 else 1
    draw_text_bg(
        img,
        title,
        (12, int(28 * (h / 540.0) + 10)),
        color=(245, 245, 245),
        bg=(20, 20, 20),
        scale=scale,
        thickness=thickness,
        pad=7,
    )


# ----------------------------
# Radar utilities
# ----------------------------
def _to_radar_2d(radar: np.ndarray) -> np.ndarray:
    """
    Convert radar tensor/array to 2D magnitude image.

    Expected output orientation:
      rows = range bins
      cols = doppler/angle bins

    We enforce that by collapsing channels to the last axis.
    """
    r = np.asarray(radar)

    # If batch dims exist, squeeze them
    while r.ndim > 3:
        r = r[0]

    # Common case from torch: (C,H,W) or (H,W,C)
    if r.ndim == 3:
        # If it looks like CHW (C small)
        if r.shape[0] in (1, 2, 3, 4, 8, 16, 32) and r.shape[0] < r.shape[1]:
            r = np.transpose(r, (1, 2, 0))  # -> HWC

    r = np.abs(r.astype(np.float32, copy=False))

    if r.ndim == 3:
        r = r.mean(axis=-1)

    if r.ndim != 2:
        r = r.reshape(r.shape[0], -1)

    return r


def _draw_colorbar(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    bar_w = max(14, int(round(w * 0.03)))
    bar = np.zeros((h, bar_w, 3), dtype=np.uint8)

    # vertical gradient
    for i in range(h):
        v = 255 - int(255 * i / max(1, h - 1))
        bar[i, :] = cv2.applyColorMap(np.array([[v]], dtype=np.uint8), cv2.COLORMAP_TURBO)[0, 0]

    out = np.hstack([img, bar])

    # labels
    draw_text_bg(out, "High", (w + 3, 18), color=(240, 240, 240), bg=(30, 30, 30), scale=0.45, thickness=1, pad=2)
    draw_text_bg(out, "Low", (w + 3, h - 6), color=(240, 240, 240), bg=(30, 30, 30), scale=0.45, thickness=1, pad=2)
    return out


def _rangebin_to_y(rb: int, *, h0: int, h1: int) -> int:
    """
    Map original range-bin index (0..h0-1) to y pixel (0..h1-1).
    """
    if h0 <= 1:
        return 0
    y = int(round((rb / float(h0 - 1)) * (h1 - 1)))
    return int(np.clip(y, 0, h1 - 1))


def _maybe_angle_to_x(d: dict[str, Any], *, w1: int) -> int:
    """
    Optional x placement.
    If you later add angle_bin or doppler_bin to detections, we will use it.
    Otherwise, center.
    """
    if "angle_bin" in d:
        try:
            ab = int(d["angle_bin"])
            # assume angle bins span width
            x = int(round((ab / max(1, w1 - 1)) * (w1 - 1)))
            return int(np.clip(x, 0, w1 - 1))
        except Exception:
            pass

    if "doppler_bin" in d:
        try:
            db = int(d["doppler_bin"])
            x = int(round((db / max(1, w1 - 1)) * (w1 - 1)))
            return int(np.clip(x, 0, w1 - 1))
        except Exception:
            pass

    return int(w1 * 0.5)


def radar_heatmap(
    radar: np.ndarray,
    *,
    peaks: np.ndarray | None = None,
    detections: list[dict[str, Any]] | None = None,
    min_height: int = 260,
    draw_peaks: bool = True,
    draw_colorbar: bool = True,
    draw_detections: bool = True,
    title: str | None = None,
) -> np.ndarray:
    """
    Create a colored radar heatmap with overlays.

    peaks:
      - 1D array of range-bin indices (drawn as thin white horizontal lines)

    detections:
      - list of dicts (recommended fields):
          - track_id (int)
          - range_m (float) optional (for label)
          - angle_deg (float) optional (for label)
          - range_bin (int) REQUIRED for correct overlay
          - color_bgr (tuple[int,int,int]) optional, defaults to red

      drawn as:
        - thick colored horizontal line at range_bin
        - target marker (circle + crosshair)
        - readable label
    """
    r = _to_radar_2d(radar)

    # log compress
    r = np.log1p(r)

    # robust normalization
    lo, hi = np.percentile(r, 5), np.percentile(r, 99.5)
    if not np.isfinite(lo):
        lo = float(np.min(r))
    if not np.isfinite(hi):
        hi = float(np.max(r))
    if hi <= lo:
        hi = lo + 1e-6
    r = (r - lo) / (hi - lo)

    u8 = (r * 255.0).clip(0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)

    # Original size (for bin mapping)
    h0, w0 = heat.shape[:2]

    # ensure minimum height (nearest keeps crisp bin lines/markers)
    if h0 < min_height:
        s = min_height / max(1, h0)
        new_w = max(1, int(round(w0 * s)))
        heat = cv2.resize(heat, (new_w, min_height), interpolation=cv2.INTER_NEAREST)

    h1, w1 = heat.shape[:2]

    # global peaks
    if draw_peaks and peaks is not None:
        peaks = np.asarray(peaks, dtype=int)
        for rb in peaks:
            if rb < 0 or rb >= h0:
                continue
            y = _rangebin_to_y(int(rb), h0=h0, h1=h1)
            cv2.line(heat, (0, y), (w1 - 1, y), (255, 255, 255), 1, cv2.LINE_AA)

    # detections overlay
    if draw_detections and detections:
        for d in detections:
            try:
                rb = int(d.get("range_bin", -1))
            except Exception:
                rb = -1
            if rb < 0 or rb >= h0:
                continue

            y = _rangebin_to_y(rb, h0=h0, h1=h1)
            x = _maybe_angle_to_x(d, w1=w1)

            bgr = d.get("color_bgr", (0, 0, 255))
            try:
                bgr = tuple(int(v) for v in bgr)
            except Exception:
                bgr = (0, 0, 255)

            # thick line at detection range
            cv2.line(heat, (0, y), (w1 - 1, y), bgr, 2, cv2.LINE_AA)

            # target marker: circle + crosshair
            cv2.circle(heat, (x, y), 6, bgr, -1, cv2.LINE_AA)
            cv2.circle(heat, (x, y), 7, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.line(heat, (x - 10, y), (x + 10, y), bgr, 2, cv2.LINE_AA)
            cv2.line(heat, (x, y - 10), (x, y + 10), bgr, 2, cv2.LINE_AA)

            tid = d.get("track_id", d.get("id", "?"))
            rm = d.get("range_m", None)
            ad = d.get("angle_deg", None)

            if rm is not None and ad is not None:
                text = f"ID {tid} | R={float(rm):.1f}m A={float(ad):.1f}°"
            elif rm is not None:
                text = f"ID {tid} | R={float(rm):.1f}m"
            else:
                text = f"ID {tid}"

            # label placement: stay inside, avoid title zone
            tx = 12
            ty = max(24, y - 10)
            if ty < 44:
                ty = 44

            # if marker is near left edge, push label right a bit
            if x < int(w1 * 0.35):
                tx = min(w1 - 10, x + 18)
            else:
                tx = 12

            draw_text_bg(
                heat,
                text,
                (int(tx), int(ty)),
                color=bgr,
                bg=(0, 0, 0),
                scale=_auto_text_scale(h1, base_h=540, base_scale=0.55),
                thickness=2 if h1 >= 420 else 1,
                pad=4
            )

    if title:
        _draw_title(heat, title)

    if draw_colorbar:
        heat = _draw_colorbar(heat)

    return heat


# ----------------------------
# Segmentation / overlays
# ----------------------------
def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-x))


def mask_to_overlay(mask_hw: np.ndarray, base_img: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    """
    Overlay a (H,W) float mask onto base image. Uses JET colormap.
    """
    base = to_bgr_uint8(base_img)

    if mask_hw is None:
        return base

    h, w = base.shape[:2]
    m = np.asarray(mask_hw, dtype=np.float32).squeeze()
    if m.ndim != 2:
        return base

    mn, mx = float(np.min(m)), float(np.max(m))
    if mx > mn:
        m = (m - mn) / (mx - mn)
    else:
        m = m * 0.0

    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    m_u8 = (m * 255.0).clip(0, 255).astype(np.uint8)
    m_col = cv2.applyColorMap(m_u8, cv2.COLORMAP_JET)

    return cv2.addWeighted(base, 1.0, m_col, float(alpha), 0.0)


# ----------------------------
# Spike profile (range bins)
# ----------------------------
def radar_spike_profile(radar_fft: np.ndarray) -> np.ndarray:
    """
    Build a 1D range profile used for CFAR spikes (log magnitude).

    Output length equals number of range bins.
    """
    x = np.asarray(radar_fft)

    # If real/imag packed in last dim
    if x.ndim == 3 and x.shape[-1] % 2 == 0 and x.shape[-1] >= 2:
        h = x.shape[-1] // 2
        mag = np.sqrt(
            x[..., :h].astype(np.float32) ** 2 +
            x[..., h:].astype(np.float32) ** 2
        )
    else:
        mag = np.abs(x.astype(np.float32, copy=False))

    while mag.ndim > 3:
        mag = mag.mean(axis=0)

    # Average over doppler/angle channels to get range profile
    if mag.ndim == 3:
        # expected shape: (range, doppler, ch) or (range, doppler, angle)
        prof = mag.mean(axis=(1, 2))
    elif mag.ndim == 2:
        prof = mag.mean(axis=1)
    else:
        prof = mag.reshape(-1)

    prof = np.asarray(prof, dtype=np.float32)
    prof = np.maximum(prof, 1e-8)
    return np.log1p(prof)
