from __future__ import annotations

from pathlib import Path
import time
import numpy as np

from PyQt6.QtCore import Qt, QTimer, QSettings, QUrl
from PyQt6.QtGui import QImage, QPixmap, QDesktopServices, QColor, QBrush
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QFileDialog, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QLineEdit, QTabWidget, QSlider, QMessageBox,
    QCheckBox, QSpinBox, QGroupBox, QFormLayout, QSizePolicy,
    QTableWidget, QTableWidgetItem
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from .worker import InferWorker

# IMPORTANT: we rebuild radar view with detection overlays here
from src.fftradnet.viz_core import radar_heatmap


def bgr_to_qpixmap(img_bgr: np.ndarray) -> QPixmap:
    if img_bgr is None:
        return QPixmap()
    h, w = img_bgr.shape[:2]
    rgb = img_bgr[:, :, ::-1].copy()
    qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg)


def _bgr_to_qcolor(bgr: tuple[int, int, int]) -> QColor:
    b, g, r = (int(bgr[0]), int(bgr[1]), int(bgr[2]))
    return QColor(r, g, b)


class SpikePlotCanvas(FigureCanvas):
    """
    Matplotlib canvas that properly participates in Qt layouts (autosize).
    """
    def __init__(self, parent=None):
        # constrained_layout makes the plot adapt cleanly to resizing
        fig = Figure(figsize=(6, 3), dpi=110, constrained_layout=True)
        self.ax = fig.add_subplot(111)
        super().__init__(fig)
        self.setParent(parent)

        # CRITICAL: make canvas expandable
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.updateGeometry()

        # avoid getting squashed too small
        self.setMinimumHeight(220)

        self._selected_peak = None
        self._selected_color = (1.0, 0.0, 0.0)  # matplotlib RGB

    def set_selected_peak(self, peak_bin: int | None, bgr: tuple[int, int, int] | None):
        self._selected_peak = peak_bin
        if bgr is None:
            self._selected_color = (1.0, 0.0, 0.0)
        else:
            bb, gg, rr = [int(x) for x in bgr]
            self._selected_color = (rr / 255.0, gg / 255.0, bb / 255.0)

    def update_plot(self, y: np.ndarray, thresh: np.ndarray | None, peaks: np.ndarray | None):
        self.ax.clear()
        y = np.asarray(y, dtype=np.float32)
        x = np.arange(len(y), dtype=np.int32)

        self.ax.plot(x, y, lw=1.5, label="Range profile")

        if thresh is not None and len(thresh) == len(y):
            self.ax.plot(x, np.asarray(thresh, dtype=np.float32), "--", lw=1.2, label="CFAR threshold")

        if peaks is not None and len(peaks) > 0:
            p = np.asarray(peaks, dtype=int)
            p = p[(p >= 0) & (p < len(y))]
            if len(p) > 0:
                self.ax.scatter(p, y[p], s=28, c="red", label="CFAR peaks")

        # selected detection marker (colored)
        if self._selected_peak is not None and 0 <= int(self._selected_peak) < len(y):
            sp = int(self._selected_peak)
            self.ax.scatter(
                [sp], [float(y[sp])],
                s=80,
                c=[self._selected_color],
                edgecolors="black",
                linewidths=0.8,
                zorder=5,
                label="Selected"
            )

        self.ax.set_title("Radar Range Profile")
        self.ax.set_xlabel("Range bin")
        self.ax.set_ylabel("Amplitude (log)")
        self.ax.grid(True, alpha=0.3)
        self.ax.legend(fontsize=8, loc="upper right")

        # draw_idle avoids blocking and works better during resize
        self.draw_idle()


class MainWindow(QMainWindow):
    ORG_NAME = "AI_Radar_Detection"
    APP_NAME = "RadarGUI"

    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI Based Radar Detection")

        self.worker = InferWorker()

        self.num_frames = 0
        self.current_index = 0
        self.session_root = ""

        self._last_res: dict | None = None
        self._last_frame_t = None
        self._fps_hist = []

        self._selected_track_id: int | None = None

        self._resize_debounce = QTimer(self)
        self._resize_debounce.setSingleShot(True)
        self._resize_debounce.timeout.connect(self._repaint_last_frame)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._auto_next)

        self.settings = QSettings(self.ORG_NAME, self.APP_NAME)

        self._build_ui()
        self._wire_signals()
        self._load_settings_or_autofill()

    # ----------------------------
    # UI
    # ----------------------------
    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        main = QHBoxLayout(root)

        # LEFT
        left = QVBoxLayout()
        main.addLayout(left, 1)

        cfg_box = QGroupBox("Model & Data")
        form = QFormLayout(cfg_box)
        left.addWidget(cfg_box)

        self.cfg_edit = QLineEdit()
        self.ckpt_edit = QLineEdit()
        self.data_edit = QLineEdit()
        self.out_edit = QLineEdit(str((Path.cwd() / "runs").resolve()))
        self.difficult_chk = QCheckBox("Use difficult samples")
        self.difficult_chk.setChecked(True)

        def _row(le, cb):
            w = QWidget()
            h = QHBoxLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            h.addWidget(le)
            h.addWidget(cb)
            return w

        b_cfg = QPushButton("Browse…")
        b_cfg.clicked.connect(self._pick_config)
        b_ckpt = QPushButton("Browse…")
        b_ckpt.clicked.connect(self._pick_ckpt)
        b_data = QPushButton("Browse…")
        b_data.clicked.connect(self._pick_data)

        form.addRow("Config:", _row(self.cfg_edit, b_cfg))
        form.addRow("Checkpoint:", _row(self.ckpt_edit, b_ckpt))
        form.addRow("Dataset:", _row(self.data_edit, b_data))
        form.addRow("Runs folder:", self.out_edit)
        form.addRow("", self.difficult_chk)

        # session controls
        self.start_btn = QPushButton("Start Session")
        self.stop_btn = QPushButton("Stop")
        self.prev_btn = QPushButton("Prev")
        self.next_btn = QPushButton("Next")

        self.start_btn.clicked.connect(self._start_session)
        self.stop_btn.clicked.connect(self._stop)
        self.prev_btn.clicked.connect(lambda: self._run_index(self.current_index - 1))
        self.next_btn.clicked.connect(lambda: self._run_index(self.current_index + 1))

        left.addWidget(self.start_btn)
        left.addWidget(self.stop_btn)

        nav = QHBoxLayout()
        nav.addWidget(self.prev_btn)
        nav.addWidget(self.next_btn)
        wnav = QWidget()
        wnav.setLayout(nav)
        left.addWidget(wnav)

        # autoplay
        self.autoplay_chk = QCheckBox("Auto-play")
        self.speed_spin = QSpinBox()
        self.speed_spin.setRange(1, 60)
        self.speed_spin.setValue(10)
        self.speed_spin.setSuffix(" FPS")
        self.autoplay_chk.stateChanged.connect(self._toggle_autoplay)

        auto = QHBoxLayout()
        auto.addWidget(self.autoplay_chk)
        auto.addWidget(self.speed_spin)
        wauto = QWidget()
        wauto.setLayout(auto)
        left.addWidget(wauto)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self._slider_changed)
        left.addWidget(QLabel("Frame"))
        left.addWidget(self.slider)

        # detections
        det_box = QGroupBox("Detections (model)")
        dlay = QVBoxLayout(det_box)
        left.addWidget(det_box)

        self.det_count = QLabel("Objects: -")
        dlay.addWidget(self.det_count)

        self.det_table = QTableWidget(0, 7)
        self.det_table.setHorizontalHeaderLabels(
            ["ID", "Label", "Risk", "Range (m)", "Angle (°)", "Conf", "Peak bin"]
        )
        self.det_table.horizontalHeader().setStretchLastSection(True)
        self.det_table.setMinimumHeight(200)
        self.det_table.setSelectionBehavior(self.det_table.SelectionBehavior.SelectRows)
        self.det_table.setSelectionMode(self.det_table.SelectionMode.SingleSelection)
        self.det_table.itemSelectionChanged.connect(self._on_table_selection_changed)
        dlay.addWidget(self.det_table)

        # status
        self.frame_label = QLabel("Frame: -")
        self.perf_label = QLabel("Perf: -")
        self.status_label = QLabel("Status: Idle")
        self.session_label = QLabel("Session: -")
        self.session_label.setWordWrap(True)

        self.open_session_btn = QPushButton("Open Session Folder")
        self.open_session_btn.clicked.connect(self._open_session_folder)
        self.open_session_btn.setEnabled(False)

        left.addWidget(self.frame_label)
        left.addWidget(self.perf_label)
        left.addWidget(self.status_label)
        left.addWidget(self.session_label)
        left.addWidget(self.open_session_btn)
        left.addStretch(1)

        # RIGHT TABS
        self.tabs = QTabWidget()
        self.tabs.currentChanged.connect(lambda _: self._force_layout_refresh())
        main.addWidget(self.tabs, 3)

        dash = QWidget()
        dlay2 = QVBoxLayout(dash)
        self.grid_view = QLabel("No output yet")
        self.grid_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.grid_view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        dlay2.addWidget(self.grid_view, 1)
        self.tabs.addTab(dash, "Dashboard")

        radar_tab = QWidget()
        rlay = QVBoxLayout(radar_tab)

        self.radar_view = QLabel()
        self.radar_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.radar_view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        # Make radar view greedy but still leave enough room for plot
        rlay.addWidget(self.radar_view, stretch=3)

        self.spike_canvas = SpikePlotCanvas()
        # Make plot expand and consume leftover space smoothly
        rlay.addWidget(self.spike_canvas, stretch=2)

        self.tabs.addTab(radar_tab, "Radar")

        cam_tab = QWidget()
        clay = QVBoxLayout(cam_tab)
        self.cam_view = QLabel()
        self.cam_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cam_view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        clay.addWidget(self.cam_view, 1)
        self.tabs.addTab(cam_tab, "Camera")

        self.resize(1500, 850)

    def _wire_signals(self):
        self.worker.loaded.connect(self._on_loaded)
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.error.connect(self._on_error)
        self.worker.finished.connect(self._on_finished)
        if hasattr(self.worker, "status"):
            try:
                self.worker.status.connect(lambda s: self.status_label.setText(f"Status: {s}"))
            except Exception:
                pass

    # ----------------------------
    # Pickers
    # ----------------------------
    def _pick_config(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select config JSON", "", "JSON (*.json)")
        if p:
            self.cfg_edit.setText(p)

    def _pick_ckpt(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select checkpoint", "", "PyTorch (*.pth *.pt)")
        if p:
            self.ckpt_edit.setText(p)

    def _pick_data(self):
        p = QFileDialog.getExistingDirectory(self, "Select dataset root folder")
        if p:
            self.data_edit.setText(p)

    # ----------------------------
    # Settings
    # ----------------------------
    def _load_settings_or_autofill(self):
        root = Path.cwd().resolve()

        cfg = self.settings.value("paths/config", "", type=str)
        ckpt = self.settings.value("paths/ckpt", "", type=str)
        data = self.settings.value("paths/data", "", type=str)
        runs = self.settings.value("paths/runs", "", type=str)

        if cfg and Path(cfg).exists():
            self.cfg_edit.setText(cfg)
        if ckpt and Path(ckpt).exists():
            self.ckpt_edit.setText(ckpt)
        if data and Path(data).exists():
            self.data_edit.setText(data)
        if runs:
            self.out_edit.setText(runs)

        # smart defaults
        if not self.cfg_edit.text():
            p = root / "configs" / "RD_config.json"
            if p.exists():
                self.cfg_edit.setText(str(p))

        if not self.ckpt_edit.text():
            tm = root / "trained_models"
            if tm.exists():
                pts = sorted(tm.glob("*.pth"))
                if pts:
                    self.ckpt_edit.setText(str(pts[0]))

        if not self.data_edit.text():
            p = root / "data" / "RADIal"
            if p.exists():
                self.data_edit.setText(str(p))

        if not self.out_edit.text():
            self.out_edit.setText(str((root / "runs").resolve()))

    def _save_settings(self):
        self.settings.setValue("paths/config", self.cfg_edit.text())
        self.settings.setValue("paths/ckpt", self.ckpt_edit.text())
        self.settings.setValue("paths/data", self.data_edit.text())
        self.settings.setValue("paths/runs", self.out_edit.text())

    # ----------------------------
    # Actions
    # ----------------------------
    def _basic_validate(self, cfg: str, ckpt: str, data: str, out: str) -> bool:
        if not Path(cfg).exists():
            QMessageBox.critical(self, "Invalid config", "Config JSON does not exist.")
            return False
        if not Path(ckpt).exists():
            QMessageBox.critical(self, "Invalid checkpoint", "Checkpoint does not exist.")
            return False
        if not Path(data).exists():
            QMessageBox.critical(self, "Invalid dataset", "Dataset root does not exist.")
            return False
        Path(out).mkdir(parents=True, exist_ok=True)
        return True

    def _start_session(self):
        cfg = self.cfg_edit.text().strip()
        ckpt = self.ckpt_edit.text().strip()
        data = self.data_edit.text().strip()
        out = self.out_edit.text().strip()
        difficult = self.difficult_chk.isChecked()

        if not (cfg and ckpt and data and out):
            QMessageBox.warning(self, "Missing inputs", "Please select config, checkpoint, dataset and runs folder.")
            return
        if not self._basic_validate(cfg, ckpt, data, out):
            return

        self._save_settings()
        self._selected_track_id = None
        self.status_label.setText("Status: Loading…")
        self.worker.load_async(cfg, ckpt, data, out, difficult)

        QTimer.singleShot(0, self._force_layout_refresh)

    def _run_index(self, idx: int):
        if self.num_frames <= 0:
            return
        idx = max(0, min(idx, self.num_frames - 1))
        self.current_index = idx
        self.slider.blockSignals(True)
        self.slider.setValue(idx)
        self.slider.blockSignals(False)
        self.worker.run_one_async(idx)

        # fix the "needs minimize/maximize" after Next/Prev
        QTimer.singleShot(0, self._force_layout_refresh)

    def _slider_changed(self, v: int):
        self._run_index(v)

    def _toggle_autoplay(self):
        if self.autoplay_chk.isChecked():
            self.timer.start(int(1000 / max(1, self.speed_spin.value())))
        else:
            self.timer.stop()

    def _auto_next(self):
        if self.num_frames <= 0:
            return
        self._run_index((self.current_index + 1) % self.num_frames)

    def _open_session_folder(self):
        if self.session_root:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.session_root))

    def _force_layout_refresh(self):
        """
        Proper relayout + repaint. This fixes:
        - layout distortion after Start/Next
        - widgets not resizing until minimize/maximize
        """
        cw = self.centralWidget()
        if cw is None:
            return
        lay = cw.layout()
        if lay is not None:
            lay.activate()
        cw.updateGeometry()
        self.updateGeometry()
        self.repaint()
        self._repaint_last_frame()

    # ----------------------------
    # Selection / linking
    # ----------------------------
    def _on_table_selection_changed(self):
        if not self._last_res:
            return
        items = self.det_table.selectedItems()
        if not items:
            self._selected_track_id = None
            self._render_all_views(self._last_res)
            return

        row = self.det_table.currentRow()
        if row < 0:
            return

        try:
            tid = int(self.det_table.item(row, 0).text())
        except Exception:
            tid = None

        self._selected_track_id = tid
        self._render_all_views(self._last_res)

    # ----------------------------
    # Worker callbacks
    # ----------------------------
    def _on_loaded(self, n: int, session_root: str):
        self.num_frames = int(n)
        self.slider.setMaximum(max(0, self.num_frames - 1))
        self.session_root = session_root
        self.session_label.setText(f"Session: {session_root}")
        self.open_session_btn.setEnabled(bool(session_root))

        if self.num_frames > 0:
            QTimer.singleShot(0, lambda: self._run_index(0))

        QTimer.singleShot(0, self._force_layout_refresh)

    def _on_frame(self, res: dict):
        self._last_res = res

        idx = int(res.get("index", 0))
        self.frame_label.setText(f"Frame: {idx}/{max(0, self.num_frames - 1)}")

        now = time.perf_counter()
        if self._last_frame_t is not None:
            dt = now - self._last_frame_t
            fps = 1.0 / max(1e-6, dt)
            self._fps_hist.append(fps)
            self._fps_hist = self._fps_hist[-20:]
            avg_fps = sum(self._fps_hist) / len(self._fps_hist)
        else:
            avg_fps = 0.0
        self._last_frame_t = now

        infer_ms = float(res.get("infer_ms", 0.0))
        dev = str(res.get("device", ""))
        self.perf_label.setText(f"Perf: {infer_ms:.1f} ms | FPS: {avg_fps:.1f} | {dev}")

        self._populate_table(res.get("detections", []))
        self._render_all_views(res)

        # Keep layout stable after new images/plot
        QTimer.singleShot(0, self._force_layout_refresh)

    def _populate_table(self, dets: list[dict]):
        self.det_count.setText(f"Objects: {len(dets)}")
        self.det_table.setRowCount(len(dets))

        if self._selected_track_id is not None:
            if not any(int(d.get("track_id", -1)) == int(self._selected_track_id) for d in dets):
                self._selected_track_id = None
                self.det_table.clearSelection()

        for i, d in enumerate(dets):
            tid = int(d.get("track_id", i))
            label = str(d.get("label", "object"))
            risk = str(d.get("risk_level", ""))
            r = float(d.get("range_m", 0.0))
            a = float(d.get("angle_deg", 0.0))
            c = float(d.get("confidence", 0.0))
            pb = int(d.get("peak_bin", d.get("range_bin", -1)))

            items = [
                QTableWidgetItem(str(tid)),
                QTableWidgetItem(label),
                QTableWidgetItem(risk),
                QTableWidgetItem(f"{r:.2f}"),
                QTableWidgetItem(f"{a:.2f}"),
                QTableWidgetItem(f"{c:.2f}"),
                QTableWidgetItem(str(pb)),
            ]

            bgr = d.get("color_bgr", (0, 0, 255))
            qcol = _bgr_to_qcolor(bgr)
            for it in items:
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                it.setForeground(QBrush(qcol))
            for j, it in enumerate(items):
                self.det_table.setItem(i, j, it)

            if self._selected_track_id is not None and tid == int(self._selected_track_id):
                self.det_table.selectRow(i)

    def _render_all_views(self, res: dict):
        dets = res.get("detections", [])

        sel_det = None
        if self._selected_track_id is not None:
            for d in dets:
                if int(d.get("track_id", -1)) == int(self._selected_track_id):
                    sel_det = d
                    break

        if "grid_bgr" in res:
            self._set_pixmap(self.grid_view, res["grid_bgr"])

        if "camera_det_bgr" in res:
            self._set_pixmap(self.cam_view, res["camera_det_bgr"])

        if "radar_np" in res:
            radar_img = radar_heatmap(
                res["radar_np"],
                peaks=res.get("spikes_peaks"),
                detections=dets,
                draw_peaks=True,
                draw_detections=True,
                draw_colorbar=True,
                title="Radar Heatmap (detections)",
            )
            self._set_pixmap(self.radar_view, radar_img)
        elif "radar_bgr" in res:
            self._set_pixmap(self.radar_view, res["radar_bgr"])

        if "spikes" in res:
            if sel_det is not None:
                self.spike_canvas.set_selected_peak(sel_det.get("peak_bin", None), sel_det.get("color_bgr", None))
            else:
                self.spike_canvas.set_selected_peak(None, None)

            self.spike_canvas.update_plot(
                np.asarray(res["spikes"]),
                res.get("spikes_thresh"),
                res.get("spikes_peaks"),
            )

    def _set_pixmap(self, label: QLabel, img: np.ndarray):
        if label.width() <= 2 or label.height() <= 2:
            QTimer.singleShot(0, lambda: self._set_pixmap(label, img))
            return

        pm = bgr_to_qpixmap(img).scaled(
            label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        label.setPixmap(pm)

    def _repaint_last_frame(self):
        if not self._last_res:
            return
        self._render_all_views(self._last_res)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._resize_debounce.start(80)

    def _on_error(self, msg: str):
        QMessageBox.critical(self, "Error", msg)

    def _on_finished(self):
        self.timer.stop()
        self.autoplay_chk.setChecked(False)

    def _stop(self):
        self.worker.stop()
        self.timer.stop()
        self.autoplay_chk.setChecked(False)

    def closeEvent(self, event):
        try:
            self._save_settings()
        except Exception:
            pass
        try:
            self.worker.shutdown()
        except Exception:
            pass
        super().closeEvent(event)
