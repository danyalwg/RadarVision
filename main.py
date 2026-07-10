import os
import sys

# ------------------------------------------------------------------
# PERMANENT OpenMP / MKL / BLAS conflict mitigation (Windows)
# MUST be set before importing numpy / torch / cv2 / timm
# ------------------------------------------------------------------
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# Optional: silence Intel OpenMP duplicate warning completely
# (safe because we already force single runtime usage)
# os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ------------------------------------------------------------------
# PyTorch must be imported before PyQt on this Windows environment.
# If Qt loads first, torch can fail while initializing CUDA DLLs with:
# OSError [WinError 1114] DLL initialization routine failed.
# ------------------------------------------------------------------
import torch  # noqa: F401

# ------------------------------------------------------------------
# Qt imports (after env vars)
# ------------------------------------------------------------------
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import Qt

from src.gui.app import MainWindow


def main():
    # --------------------------------------------------------------
    # High-DPI configuration (fixes blurry UI & scaling issues)
    # --------------------------------------------------------------
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(sys.argv)

    # Application metadata (important for QSettings)
    app.setOrganizationName("AI_Radar_Detection")
    app.setApplicationName("RadarGUI")

    w = MainWindow()
    w.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
