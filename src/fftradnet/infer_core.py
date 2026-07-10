from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from datetime import datetime
import time
from typing import Any

import numpy as np
import torch
import cv2

from .io_core import load_json, save_json, safe_torch_load, load_state_dict_into_model
from .viz_core import (
    to_bgr_uint8,
    tile_2x2,
    radar_heatmap,
    sigmoid_np,
    radar_spike_profile,
)
from .cfar import cfar_1d
from .dataset.dataset import RADIal
from .dataset.dataloader import CreateDataLoaders
from .dataset.encoder import ra_encoder
from .model.FFTRadNet_ViT import FFTRadNet_ViT, FFTRadNet_ViT_ADC


# ----------------------------
# Camera calibration defaults
# ----------------------------
_DEFAULT_CAMERA_MATRIX = np.array(
    [[1.84541929e3, 0.0, 8.55802458e2],
     [0.0, 1.78869210e3, 6.07342667e2],
     [0.0, 0.0, 1.0]],
    dtype=np.float32,
)
_DEFAULT_DIST_COEFFS = np.array(
    [2.51771602e-01, -1.32561698e+01, 4.33607564e-03, -6.94637533e-03, 5.95513933e+01],
    dtype=np.float32,
)
_DEFAULT_RVECS = np.array([1.61803058, 0.03365624, -0.04003127], dtype=np.float32)
_DEFAULT_TVECS = np.array([0.09138029, 1.38369885, 1.43674736], dtype=np.float32)
_DEFAULT_IMAGE_W = 1920
_DEFAULT_IMAGE_H = 1080


# ----------------------------
# Stable palette for linked visuals (BGR tuples for OpenCV)
# ----------------------------
_PALETTE_BGR: list[tuple[int, int, int]] = [
    (0, 0, 255),      # red
    (0, 255, 0),      # green
    (0, 255, 255),    # yellow
    (255, 255, 0),    # cyan
    (255, 0, 255),    # magenta
    (255, 128, 0),    # orange-ish
    (0, 128, 255),    # light orange
    (255, 0, 0),      # blue
]


def _bgr_to_hex(bgr: tuple[int, int, int]) -> str:
    b, g, r = bgr
    return f"#{r:02X}{g:02X}{b:02X}"


def build_model(config: dict):
    model_cfg = config["model"]
    data_mode = config.get("data_mode", "Default")
    cls = FFTRadNet_ViT_ADC if data_mode == "ADC" else FFTRadNet_ViT
    return cls(
        patch_size=model_cfg["patch_size"],
        channels=model_cfg["channels"],
        in_chans=model_cfg["in_chans"],
        embed_dim=model_cfg["embed_dim"],
        depths=model_cfg["depths"],
        num_heads=model_cfg["num_heads"],
        drop_rates=model_cfg["drop_rates"],
        regression_layer=2,
        detection_head=model_cfg["DetectionHead"],
        segmentation_head=model_cfg["SegmentationHead"],
    )


@dataclass
class SessionPaths:
    root: Path
    frames: Path
    logs: Path
    snapshots: Path


def create_session(out_root: str, title: str = "AI_Radar_Detection") -> SessionPaths:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path(out_root).resolve() / f"{title}_{ts}"
    frames = root / "frames"
    logs = root / "logs"
    snapshots = root / "snapshots"
    frames.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    snapshots.mkdir(parents=True, exist_ok=True)
    return SessionPaths(root=root, frames=frames, logs=logs, snapshots=snapshots)


# ----------------------------
# Tracker (simple & stable)
# ----------------------------
@dataclass
class _Track:
    tid: int
    range_m: float
    angle_deg: float
    last_index: int
    hits: int = 1


class _SimpleTracker:
    """
    Nearest-neighbor tracker in (range, angle). Keeps IDs stable.
    """
    def __init__(
        self,
        max_range_jump_m: float = 6.0,
        max_angle_jump_deg: float = 8.0,
        max_age: int = 40,   # improved stability vs 25
    ):
        self.max_range_jump_m = float(max_range_jump_m)
        self.max_angle_jump_deg = float(max_angle_jump_deg)
        self.max_age = int(max_age)
        self._next_id = 0
        self._tracks: dict[int, _Track] = {}

    def reset(self):
        self._next_id = 0
        self._tracks.clear()

    def update(self, dets_ra: list[dict[str, Any]], frame_index: int) -> list[dict[str, Any]]:
        # prune old tracks
        dead = [tid for tid, tr in self._tracks.items() if (frame_index - tr.last_index) > self.max_age]
        for tid in dead:
            del self._tracks[tid]

        # no detections: do nothing (keep tracks alive until max_age)
        if not dets_ra:
            return dets_ra

        # no tracks yet: assign new IDs
        if not self._tracks:
            for d in dets_ra:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = _Track(
                    tid=tid,
                    range_m=float(d["range_m"]),
                    angle_deg=float(d["angle_deg"]),
                    last_index=frame_index,
                )
                d["track_id"] = tid
            return dets_ra

        track_ids = list(self._tracks.keys())
        T = len(track_ids)
        D = len(dets_ra)
        cost = np.full((T, D), 1e9, dtype=np.float32)

        for ti, tid in enumerate(track_ids):
            tr = self._tracks[tid]
            for di, d in enumerate(dets_ra):
                dr = abs(float(d["range_m"]) - tr.range_m)
                da = abs(float(d["angle_deg"]) - tr.angle_deg)
                if dr <= self.max_range_jump_m and da <= self.max_angle_jump_deg:
                    cost[ti, di] = (dr / self.max_range_jump_m) + (da / self.max_angle_jump_deg)

        assigned_tracks = set()
        assigned_dets = set()

        flat = [(cost[ti, di], ti, di) for ti in range(T) for di in range(D)]
        flat.sort(key=lambda x: x[0])

        for c, ti, di in flat:
            if c >= 1e8:
                break
            if ti in assigned_tracks or di in assigned_dets:
                continue

            assigned_tracks.add(ti)
            assigned_dets.add(di)

            tid = track_ids[ti]
            dets_ra[di]["track_id"] = tid

            tr = self._tracks[tid]
            tr.range_m = float(dets_ra[di]["range_m"])
            tr.angle_deg = float(dets_ra[di]["angle_deg"])
            tr.last_index = frame_index
            tr.hits += 1

        # unassigned detections -> new tracks
        for di in range(D):
            if di in assigned_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = _Track(
                tid=tid,
                range_m=float(dets_ra[di]["range_m"]),
                angle_deg=float(dets_ra[di]["angle_deg"]),
                last_index=frame_index,
            )
            dets_ra[di]["track_id"] = tid

        return dets_ra


# ----------------------------
# Helper: old-style radar PowerSpectrum
# ----------------------------
def _radar_powerspectrum_bgr(radar_fft: np.ndarray, data_mode: str) -> np.ndarray:
    arr = np.asarray(radar_fft)

    if data_mode != "ADC":
        if arr.ndim == 3 and arr.shape[2] >= 32:
            real = arr[:, :, :16]
            imag = arr[:, :, 16:32]
            fft_mag = np.abs(real + 1j * imag).mean(axis=2)
        elif arr.ndim == 2:
            fft_mag = np.abs(arr)
        else:
            fft_mag = np.abs(arr[..., 0]) if arr.ndim >= 3 else np.abs(arr)
    else:
        if np.iscomplexobj(arr):
            fft_mag = np.abs(arr).mean(axis=2) if arr.ndim == 3 else np.abs(arr)
        else:
            if arr.ndim == 3 and arr.shape[2] >= 2:
                fft_mag = np.abs(arr).mean(axis=2)
            else:
                fft_mag = np.abs(arr)

    fft_mag = np.asarray(fft_mag, dtype=np.float32)
    fft_mag = np.maximum(fft_mag, 1e-8)

    ps = np.log10(fft_mag)
    mn, mx = float(ps.min()), float(ps.max())
    if mx > mn:
        ps_u8 = ((ps - mn) / (mx - mn) * 255.0).clip(0, 255).astype(np.uint8)
    else:
        ps_u8 = np.zeros_like(ps, dtype=np.uint8)

    return cv2.cvtColor(ps_u8, cv2.COLOR_GRAY2BGR)


# ----------------------------
# Helper: world->image projection
# ----------------------------
def _world_to_image(
    x: float,
    y: float,
    z: float,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    rvecs: np.ndarray,
    tvecs: np.ndarray,
    img_w: int,
    img_h: int,
) -> tuple[int, int]:
    world_points = np.array([[x, y, z]], dtype=np.float32)
    rotation_matrix = cv2.Rodrigues(rvecs)[0]
    imgpts, _ = cv2.projectPoints(world_points, rotation_matrix, tvecs, camera_matrix, dist_coeffs)
    u = int(min(max(0, imgpts[0][0][0]), img_w - 1))
    v = int(min(max(0, imgpts[0][0][1]), img_h - 1))
    return u, v


# ----------------------------
# Detection postprocess: RA->cart box + NMS
# ----------------------------
def _ra_to_cartesian_boxes(pred_ra: np.ndarray, *, L: float = 4.0, W: float = 1.8) -> np.ndarray:
    pred_ra = np.asarray(pred_ra, dtype=np.float32)
    if pred_ra.size == 0:
        return np.zeros((0, 10), dtype=np.float32)

    boxes = []
    for i in range(pred_ra.shape[0]):
        r = float(pred_ra[i, 0])
        a = float(pred_ra[i, 1])
        x = np.sin(np.radians(a)) * r
        y = np.cos(np.radians(a)) * r
        boxes.append([x - W / 2, y,
                      x + W / 2, y,
                      x + W / 2, y + L,
                      x - W / 2, y + L,
                      r, a])
    return np.asarray(boxes, dtype=np.float32)


def _bbox_iou_polygon(box1_8: np.ndarray, boxes_8: np.ndarray) -> np.ndarray:
    b1 = box1_8.reshape(4, 2)
    b2 = boxes_8.reshape(-1, 4, 2)

    b1_min = b1.min(axis=0)
    b1_max = b1.max(axis=0)

    b2_min = b2.min(axis=1)
    b2_max = b2.max(axis=1)

    inter_min = np.maximum(b1_min, b2_min)
    inter_max = np.minimum(b1_max, b2_max)
    inter_wh = np.maximum(0.0, inter_max - inter_min)
    inter_area = inter_wh[:, 0] * inter_wh[:, 1]

    b1_area = float((b1_max[0] - b1_min[0]) * (b1_max[1] - b1_min[1]))
    b2_area = (b2_max[:, 0] - b2_min[:, 0]) * (b2_max[:, 1] - b2_min[:, 1])

    union = np.maximum(1e-8, b1_area + b2_area - inter_area)
    return (inter_area / union).astype(np.float32)


def _perform_nms(scores: np.ndarray, boxes: np.ndarray, nms_thr: float) -> tuple[np.ndarray, np.ndarray]:
    scores = np.asarray(scores, dtype=np.float32)
    boxes = np.asarray(boxes, dtype=np.float32)
    if scores.size == 0 or boxes.size == 0:
        return (
            np.zeros((0,), dtype=np.float32),
            np.zeros((0, boxes.shape[1] if boxes.ndim == 2 else 10), dtype=np.float32),
        )

    order = np.argsort(scores)[::-1]
    boxes = boxes[order]
    scores = scores[order]

    keep_scores = []
    keep_boxes = []

    i = 0
    while i < boxes.shape[0]:
        keep_scores.append(scores[i])
        keep_boxes.append(boxes[i])

        if i == boxes.shape[0] - 1:
            break

        ious = _bbox_iou_polygon(boxes[i, :8], boxes[i + 1:, :8])
        mask = ious < float(nms_thr)

        boxes = np.concatenate([boxes[:i + 1], boxes[i + 1:][mask]], axis=0)
        scores = np.concatenate([scores[:i + 1], scores[i + 1:][mask]], axis=0)
        i += 1

    return np.asarray(keep_scores, dtype=np.float32), np.asarray(keep_boxes, dtype=np.float32)


def _process_predictions_fft(pred_ra: np.ndarray, conf_thr: float = 0.2, nms_thr: float = 0.05) -> np.ndarray:
    pred_ra = np.asarray(pred_ra, dtype=np.float32)
    if pred_ra.size == 0:
        return np.zeros((0, 11), dtype=np.float32)

    scores = pred_ra[:, -1]
    pred_ra = pred_ra[scores > float(conf_thr)]
    if pred_ra.size == 0:
        return np.zeros((0, 11), dtype=np.float32)

    boxes10 = _ra_to_cartesian_boxes(pred_ra)
    scores = pred_ra[:, -1]

    final_scores, final_boxes10 = _perform_nms(scores, boxes10, float(nms_thr))
    if final_scores.size == 0:
        return np.zeros((0, 11), dtype=np.float32)

    return np.hstack([final_scores[:, None], final_boxes10]).astype(np.float32)


# ----------------------------
# Helper: segmentation polar->cartesian view
# ----------------------------
def _seg_to_cartesian_view(seg_prob: np.ndarray, out_w: int = 400, out_h: int = 512) -> np.ndarray | None:
    if seg_prob is None:
        return None
    m = np.asarray(seg_prob, dtype=np.float32)
    if m.ndim != 2 or m.size == 0:
        return None
    m = np.clip(m, 0.0, 1.0)

    R, A = m.shape
    theta = np.linspace(0.0, np.pi, out_w, dtype=np.float32)
    r = np.linspace(0.0, R - 1, out_h, dtype=np.float32)
    tt, rr = np.meshgrid(theta, r)

    a_idx = (tt / np.pi) * (A - 1)
    r_idx = rr

    a0 = np.floor(a_idx).astype(np.int32)
    a1 = np.clip(a0 + 1, 0, A - 1)
    r0 = np.floor(r_idx).astype(np.int32)
    r1 = np.clip(r0 + 1, 0, R - 1)

    wa = (a_idx - a0).astype(np.float32)
    wr = (r_idx - r0).astype(np.float32)

    v00 = m[r0, a0]
    v01 = m[r0, a1]
    v10 = m[r1, a0]
    v11 = m[r1, a1]

    v0 = v00 * (1 - wa) + v01 * wa
    v1 = v10 * (1 - wa) + v11 * wa
    out = v0 * (1 - wr) + v1 * wr

    out_u8 = (out * 255.0).clip(0, 255).astype(np.uint8)
    col = cv2.applyColorMap(out_u8, cv2.COLORMAP_JET)
    col = cv2.flip(col, -1)
    return col


def _fallback_peaks_from_profile(y: np.ndarray, top_k: int = 8) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if y.size < 5:
        return np.array([], dtype=int)

    m = (y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])
    idx = np.where(m)[0] + 1
    if idx.size == 0:
        return np.array([], dtype=int)

    thr = np.percentile(y, 90)
    idx = idx[y[idx] >= thr]
    if idx.size == 0:
        return np.array([], dtype=int)

    order = np.argsort(-y[idx])
    return idx[order[:top_k]].astype(int)


def _draw_label_with_bg(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    bgr: tuple[int, int, int],
    scale: float = 0.6,
):
    x, y = org
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad = 4
    x0 = max(0, x - pad)
    y0 = max(0, y - th - pad)
    x1 = min(img.shape[1] - 1, x + tw + pad)
    y1 = min(img.shape[0] - 1, y + baseline + pad)
    cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 0), -1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, bgr, thickness, cv2.LINE_AA)


class InferenceEngine:
    def __init__(self):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.net = None
        self.config = None
        self.dataset = None
        self.test_loader = None
        self.data_mode = "Default"
        self.session: SessionPaths | None = None

        self._enc = None
        self._tracker = _SimpleTracker()

        # range mapping params (computed after first frame)
        self._range_max_m: float | None = None

        try:
            torch.set_num_threads(1)
        except Exception:
            pass

    def _infer_range_max_m(self, spikes_len: int) -> float | None:
        if not self.config:
            return None
        geom = self.config.get("dataset", {}).get("geometry", {}) or {}

        for k in ("range_max", "max_range"):
            if k in geom:
                try:
                    return float(geom[k])
                except Exception:
                    pass

        for k in ("range_resolution", "range_res"):
            if k in geom:
                try:
                    res = float(geom[k])
                    return float(res * max(1, spikes_len - 1))
                except Exception:
                    pass

        # fallback
        return 50.0

    def _range_m_to_bin(self, r_m: float, spikes_len: int) -> int:
        mx = self._range_max_m if self._range_max_m is not None else 50.0
        r_m = float(np.clip(r_m, 0.0, mx))
        b = int(round((r_m / mx) * (spikes_len - 1)))
        return int(np.clip(b, 0, spikes_len - 1))

    def load(self, config_path: str, checkpoint_path: str, data_root: str, out_root: str, difficult: bool):
        self.config = load_json(config_path)
        self.config["dataset"]["root_dir"] = str(Path(data_root).resolve())
        self.data_mode = self.config.get("data_mode", "Default")

        self.session = create_session(out_root, title="AI_Radar_Detection")
        self._tracker.reset()
        self._range_max_m = None

        snapshot = {
            "config_path": str(Path(config_path).resolve()),
            "checkpoint_path": str(Path(checkpoint_path).resolve()),
            "data_root": str(Path(data_root).resolve()),
            "device": str(self.device),
            "data_mode": self.data_mode,
            "created": datetime.now().isoformat(),
        }
        save_json(self.config, str(self.session.snapshots / "config_snapshot.json"))
        save_json(snapshot, str(self.session.snapshots / "session_info.json"))

        self._enc = ra_encoder(
            geometry=self.config["dataset"]["geometry"],
            statistics=self.config["dataset"]["statistics"],
            regression_layer=2,
        )

        self.dataset = RADIal(
            root_dir=self.config["dataset"]["root_dir"],
            statistics=self.config["dataset"]["statistics"],
            encoder=self._enc.encode,
            difficult=difficult,
            perform_FFT=("ADC" if self.data_mode == "ADC" else self.data_mode),
        )

        _, _, self.test_loader = CreateDataLoaders(
            self.dataset,
            self.config["dataloader"],
            seed=int(self.config.get("seed", 0)),
        )

        self.net = build_model(self.config).to(self.device).eval()
        ckpt = safe_torch_load(checkpoint_path, self.device)
        load_state_dict_into_model(self.net, ckpt)

    def num_frames(self) -> int:
        return len(self.dataset) if self.dataset is not None else 0

    def run_frame(self, index: int, *, save: bool = False) -> dict:
        if self.dataset is None or self.net is None or self.session is None or self._enc is None:
            raise RuntimeError("Engine not loaded.")

        radar_fft, _, _, _, image = self.dataset[index]

        x = torch.tensor(radar_fft).permute(2, 0, 1).unsqueeze(0)
        if self.data_mode == "ADC":
            x = x.to(self.device).type(torch.complex64)
        else:
            x = x.to(self.device).float()

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = self.net(x)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        # ----------------------------
        # Segmentation
        # ----------------------------
        seg_sig = None
        seg = outputs.get("Segmentation", None)
        if seg is not None:
            seg_np = seg.detach().cpu().numpy()
            if seg_np.ndim == 4:
                seg_np = seg_np[0, 0]
            seg_sig = sigmoid_np(seg_np)

        # ----------------------------
        # Detection head
        # ----------------------------
        det_map = outputs.get("Detection", None)
        det_raw = np.zeros((0, 3), dtype=np.float32)
        det_final = np.zeros((0, 11), dtype=np.float32)

        if det_map is not None:
            det_np = det_map.detach().cpu().numpy().copy()
            if det_np.ndim == 4:
                det_np = det_np[0]
            decoded = self._enc.decode(det_np, 0.05) or []
            det_raw = np.asarray(decoded, dtype=np.float32)
            if det_raw.size > 0:
                det_final = _process_predictions_fft(det_raw, conf_thr=0.2, nms_thr=0.05)

        # ----------------------------
        # Spike profile + CFAR
        # ----------------------------
        spikes = radar_spike_profile(radar_fft)

        if self._range_max_m is None:
            self._range_max_m = self._infer_range_max_m(spikes_len=int(len(spikes)))

        spikes_thresh, spikes_peaks = cfar_1d(spikes)
        spikes_peaks = np.asarray(spikes_peaks, dtype=int) if spikes_peaks is not None else np.array([], dtype=int)
        if spikes_peaks.size == 0:
            spikes_peaks = _fallback_peaks_from_profile(spikes, top_k=8)

        spikes_arr = np.asarray(spikes, dtype=np.float32)

        # ----------------------------
        # Build detections (pre-tracking)
        # ----------------------------
        detections: list[dict[str, Any]] = []
        for row in det_final:
            conf = float(row[0])
            x1, y1, x2, y2, x3, y3, x4, y4 = map(float, row[1:9])
            r = float(row[9])
            a = float(row[10])

            lane_side = "center"
            if a < -6:
                lane_side = "right"
            elif a > 6:
                lane_side = "left"

            risk_level = "low"
            if r < 10:
                risk_level = "high"
            elif r < 25:
                risk_level = "medium"

            distance_band = "far"
            if r < 10:
                distance_band = "near"
            elif r < 25:
                distance_band = "mid"

            detections.append({
                "confidence": conf,
                "range_m": r,
                "angle_deg": a,
                "bbox_world": [x1, y1, x2, y2, x3, y3, x4, y4],
                "lane_side": lane_side,
                "risk_level": risk_level,
                "distance_band": distance_band,
                "label": "vehicle",
            })

        # ----------------------------
        # Tracking
        # ----------------------------
        detections = self._tracker.update(detections, frame_index=int(index))

        # ----------------------------
        # Radar raw tensor for overlays (return + bin alignment)
        # ----------------------------
        rad_np = x[0].detach().cpu().numpy()

        # Determine heatmap range bins (IMPORTANT: correct bin mapping)
        # We emulate the core conversion used by viz_core._to_radar_2d()
        _r = np.asarray(rad_np)
        if _r.ndim == 3 and _r.shape[0] < _r.shape[-1]:
            _r = np.transpose(_r, (1, 2, 0))
        _r = np.abs(_r.astype(np.float32, copy=False))
        if _r.ndim == 3:
            _r = _r.mean(axis=-1)
        while _r.ndim > 2:
            _r = _r.mean(axis=0)
        heat_range_bins = int(_r.shape[0]) if _r.ndim == 2 else int(len(spikes_arr))

        # ----------------------------
        # Assign colors + bins + CFAR match
        # ----------------------------
        peak_set = set(int(p) for p in np.asarray(spikes_peaks, dtype=int).tolist())

        for d in detections:
            tid = int(d["track_id"])
            color_id = tid % len(_PALETTE_BGR)
            color_bgr = _PALETTE_BGR[color_id]

            r_m = float(d["range_m"])
            # map against *heatmap* range dimension (not spike length)
            range_bin = self._range_m_to_bin(r_m, spikes_len=heat_range_bins)

            # link to nearest CFAR peak in spike space (still useful for 1D plot)
            if spikes_peaks.size > 0:
                nearest = int(spikes_peaks[np.argmin(np.abs(spikes_peaks - self._range_m_to_bin(r_m, spikes_len=len(spikes_arr))))])
            else:
                nearest = int(self._range_m_to_bin(r_m, spikes_len=len(spikes_arr)))

            d["color_id"] = int(color_id)
            d["color_bgr"] = tuple(int(x) for x in color_bgr)
            d["color_hex"] = _bgr_to_hex(color_bgr)

            d["range_bin"] = int(range_bin)  # for heatmap overlay
            d["peak_bin"] = int(nearest)      # for spike plot linking
            d["peak_score"] = float(spikes_arr[nearest]) if 0 <= nearest < len(spikes_arr) else 0.0
            d["is_cfar_peak"] = bool(nearest in peak_set)

        # ----------------------------
        # Render images
        # ----------------------------
        cam_bgr = to_bgr_uint8(image)
        cam_det = cam_bgr.copy()

        cam_h, cam_w = cam_det.shape[:2]
        su = cam_w / float(_DEFAULT_IMAGE_W)
        sv = cam_h / float(_DEFAULT_IMAGE_H)

        for d in detections:
            bw = d["bbox_world"]
            x_min = float(min(bw[0], bw[2], bw[4], bw[6]))
            x_max = float(max(bw[0], bw[2], bw[4], bw[6]))
            y_base = float(min(bw[1], bw[3], bw[5], bw[7]))

            u1, v1 = _world_to_image(
                -x_max, y_base, 0.0,
                _DEFAULT_CAMERA_MATRIX, _DEFAULT_DIST_COEFFS,
                _DEFAULT_RVECS, _DEFAULT_TVECS,
                _DEFAULT_IMAGE_W, _DEFAULT_IMAGE_H,
            )
            u2, v2 = _world_to_image(
                -x_min, y_base, 1.6,
                _DEFAULT_CAMERA_MATRIX, _DEFAULT_DIST_COEFFS,
                _DEFAULT_RVECS, _DEFAULT_TVECS,
                _DEFAULT_IMAGE_W, _DEFAULT_IMAGE_H,
            )

            u1 = int(round(u1 * su))
            v1 = int(round(v1 * sv))
            u2 = int(round(u2 * su))
            v2 = int(round(v2 * sv))

            xA, yA = min(u1, u2), min(v1, v2)
            xB, yB = max(u1, u2), max(v1, v2)

            xA = int(np.clip(xA, 0, cam_w - 1))
            xB = int(np.clip(xB, 0, cam_w - 1))
            yA = int(np.clip(yA, 0, cam_h - 1))
            yB = int(np.clip(yB, 0, cam_h - 1))

            bgr = tuple(int(x) for x in d["color_bgr"])
            cv2.rectangle(cam_det, (xA, yA), (xB, yB), bgr, 3, cv2.LINE_AA)

            label = (
                f"ID {int(d['track_id'])} | {d.get('label','obj')} | "
                f"R={float(d['range_m']):.1f}m A={float(d['angle_deg']):.1f}° | "
                f"{d.get('risk_level','')}"
            )
            _draw_label_with_bg(cam_det, label, (xA, max(22, yA - 6)), bgr, scale=0.55)

            d["bbox_image"] = (xA, yA, xB, yB)

        # radar views
        rad_ps = _radar_powerspectrum_bgr(radar_fft, self.data_mode)

        # IMPORTANT: draw detections directly (even if GUI doesn't rebuild)
        rad_heat = radar_heatmap(
            rad_np,
            peaks=spikes_peaks,
            detections=detections,
            draw_peaks=True,
            draw_detections=True,
            draw_colorbar=True,
            title="Radar Heatmap",
        )

        # segmentation views
        seg_cart = _seg_to_cartesian_view(seg_sig, out_w=400, out_h=512)
        if seg_cart is None:
            seg_cart = np.zeros_like(cam_bgr)

        if seg_sig is not None:
            seg_u8 = (seg_sig * 255.0).clip(0, 255).astype(np.uint8)
            seg_col = cv2.applyColorMap(seg_u8, cv2.COLORMAP_JET)
        else:
            seg_col = np.zeros_like(cam_bgr)

        grid = tile_2x2(cam_det, rad_ps, rad_heat, seg_cart)

        # optional saving
        if save:
            frame_id = int(index)
            cv2.imwrite(str(self.session.frames / f"grid_{frame_id:06d}.png"), grid)
            cv2.imwrite(str(self.session.frames / f"camera_{frame_id:06d}.png"), cam_bgr)
            cv2.imwrite(str(self.session.frames / f"camera_det_{frame_id:06d}.png"), cam_det)
            cv2.imwrite(str(self.session.frames / f"radar_ps_{frame_id:06d}.png"), rad_ps)
            cv2.imwrite(str(self.session.frames / f"radar_heat_{frame_id:06d}.png"), rad_heat)
            cv2.imwrite(str(self.session.frames / f"seg_cart_{frame_id:06d}.png"), seg_cart)
            cv2.imwrite(str(self.session.frames / f"seg_raw_{frame_id:06d}.png"), seg_col)

            try:
                save_json(
                    {"index": frame_id, "detections": detections},
                    str(self.session.logs / f"detections_{frame_id:06d}.json"),
                )
            except Exception:
                pass

        return {
            "index": int(index),
            "session_root": str(self.session.root),
            "infer_ms": float(infer_ms),
            "device": str(self.device),

            "camera_raw": image,
            "camera_bgr": cam_bgr,
            "camera_det_bgr": cam_det,

            "radar_ps_bgr": rad_ps,
            "radar_bgr": rad_heat,

            # ✅ raw radar tensor for GUI rebuild overlays
            "radar_np": rad_np,

            "seg_prob": seg_sig,
            "seg_bgr": seg_col,
            "seg_cart_bgr": seg_cart,

            "grid_bgr": grid,

            "spikes": spikes_arr,
            "spikes_thresh": spikes_thresh,
            "spikes_peaks": np.asarray(spikes_peaks, dtype=int),

            "detections": detections,
            "det_count": int(len(detections)),

            "range_max_m": float(self._range_max_m if self._range_max_m is not None else 50.0),
        }
