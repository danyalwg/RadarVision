from __future__ import annotations

import time
import traceback
from collections import deque
from dataclasses import dataclass

from PyQt6.QtCore import QObject, pyqtSignal, QThread, QMutex, QWaitCondition

from src.fftradnet.infer_core import InferenceEngine


@dataclass
class _Job:
    kind: str           # "load" | "run_one"
    payload: dict


class InferWorker(QObject):
    # -------- signals --------
    loaded = pyqtSignal(int, str)     # num_frames, session_root
    frame_ready = pyqtSignal(dict)    # inference result
    error = pyqtSignal(str)
    finished = pyqtSignal()
    status = pyqtSignal(str)

    def __init__(self):
        super().__init__()

        self.engine = InferenceEngine()

        self._thread: QThread | None = None
        self._queue = deque()
        self._mutex = QMutex()
        self._cond = QWaitCondition()

        self._stop = False
        self._loaded_ok = False
        self._busy = False

        # runtime options
        self.save_outputs = False
        self.save_every_n = 1

    # ------------------------------------------------------------------
    # Thread lifecycle
    # ------------------------------------------------------------------
    def start_thread(self):
        if self._thread is not None:
            return
        self._thread = QThread()
        self.moveToThread(self._thread)
        self._thread.started.connect(self._loop)
        self._thread.start()

    def stop(self):
        self._mutex.lock()
        try:
            self._stop = True
            self._queue.clear()
            self._cond.wakeAll()
        finally:
            self._mutex.unlock()

    def shutdown(self):
        self.stop()
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(2000)
            self._thread = None

    # ------------------------------------------------------------------
    # Public API (called from GUI thread)
    # ------------------------------------------------------------------
    def load_async(
        self,
        config_path: str,
        checkpoint_path: str,
        data_root: str,
        out_root: str,
        difficult: bool,
        *,
        save_outputs: bool = False,
        save_every_n: int = 1,
    ):
        self.start_thread()
        self._enqueue(_Job("load", {
            "config_path": config_path,
            "checkpoint_path": checkpoint_path,
            "data_root": data_root,
            "out_root": out_root,
            "difficult": difficult,
            "save_outputs": bool(save_outputs),
            "save_every_n": max(1, int(save_every_n)),
        }))

    def run_one_async(self, index: int):
        self.start_thread()
        self._enqueue(_Job("run_one", {"index": int(index)}))

    # ------------------------------------------------------------------
    # Internal queue handling
    # ------------------------------------------------------------------
    def _enqueue(self, job: _Job):
        self._mutex.lock()
        try:
            # keep only the most recent frame request
            if job.kind == "run_one":
                self._queue = deque(j for j in self._queue if j.kind != "run_one")
            self._queue.append(job)
            self._cond.wakeOne()
        finally:
            self._mutex.unlock()

    def _pop_job(self) -> _Job | None:
        self._mutex.lock()
        try:
            while not self._queue and not self._stop:
                self._cond.wait(self._mutex, 250)
            if self._stop:
                return None
            return self._queue.popleft() if self._queue else None
        finally:
            self._mutex.unlock()

    # ------------------------------------------------------------------
    # Worker loop (runs in background thread)
    # ------------------------------------------------------------------
    def _loop(self):
        self.status.emit("Worker started")
        try:
            while True:
                job = self._pop_job()
                if job is None:
                    break

                if job.kind == "load":
                    self._do_load(**job.payload)
                elif job.kind == "run_one":
                    self._do_run_one(**job.payload)

        except Exception:
            self.error.emit(traceback.format_exc())
        finally:
            self.status.emit("Worker stopped")
            self.finished.emit()

    # ------------------------------------------------------------------
    # Job handlers
    # ------------------------------------------------------------------
    def _do_load(
        self,
        config_path: str,
        checkpoint_path: str,
        data_root: str,
        out_root: str,
        difficult: bool,
        save_outputs: bool,
        save_every_n: int,
    ):
        try:
            self.status.emit("Loading model and dataset...")

            # ✅ IMPORTANT: reset stop flag on new load
            self._mutex.lock()
            try:
                self._stop = False
                self._loaded_ok = False
                self._busy = True
                self._queue.clear()  # ✅ thread-safe now
            finally:
                self._mutex.unlock()

            self.save_outputs = save_outputs
            self.save_every_n = save_every_n

            self.engine.load(
                config_path=config_path,
                checkpoint_path=checkpoint_path,
                data_root=data_root,
                out_root=out_root,
                difficult=difficult,
            )

            n = self.engine.num_frames()
            session_root = self.engine.session.root.as_posix() if self.engine.session else ""

            self._loaded_ok = True
            self.status.emit("Loaded and ready")
            self.loaded.emit(int(n), session_root)

        except Exception:
            self._loaded_ok = False
            self.error.emit(traceback.format_exc())
        finally:
            self._busy = False

    def _do_run_one(self, index: int):
        if self._stop or not self._loaded_ok or self._busy:
            return
        try:
            self._busy = True
            self.status.emit(f"Running frame {index}")

            t0 = time.perf_counter()
            res = self.engine.run_frame(
                int(index),
                save=(self.save_outputs and (index % self.save_every_n == 0)),
            )
            t1 = time.perf_counter()

            res["worker_ms"] = (t1 - t0) * 1000.0

            # ✅ guarantee key consistency for GUI overlays
            # If infer_core ever adds raw radar in future, GUI can use it.
            if "radar_np" not in res:
                # safe placeholder; GUI will fall back to radar_bgr
                res["radar_np"] = None

            self.frame_ready.emit(res)
            self.status.emit("Ready")

        except Exception:
            self.error.emit(traceback.format_exc())
        finally:
            self._busy = False
