# RadarVision FFTRadNet GUI

## PyQt6 Desktop App for RADIal Automotive Radar Object Detection and Visualization

**RadarVision FFTRadNet GUI** is a desktop radar-perception application built around FFTRadNet-style inference on the RADIal dataset. It provides a PyQt6 interface for selecting RADIal samples, loading trained radar object-detection models, running inference, applying CFAR-style post-processing, and visualizing radar heatmaps with detection overlays.

This repository is the GitHub-ready version of the latest local project folder:

```text
D:\personal projects\sir sammak ai radar\project_v1
```

The repository includes the application source code, configs, label metadata, model-loading logic, visualization pipeline, GUI screenshot, and the trained model file through Git LFS. The full RADIal dataset is intentionally not committed because the local processed copy is about 142 GB.

![RadarVision FFTRadNet GUI](assets/screenshots/main_window.png)

---

## Install First: New Windows PC

Use Python 3.10 or 3.11. The project was verified locally with Python 3.10.11, PyTorch `2.10.0+cu126`, and an NVIDIA GPU.

### 1. Install System Tools

```bat
winget install -e --id Git.Git
winget install -e --id GitHub.GitLFS
winget install -e --id Microsoft.VCRedist.2015+.x64
```

Restart Command Prompt after installing Git or Git LFS.

### 2. Clone the Repository

```bat
cd /d "%USERPROFILE%\Desktop"
git clone https://github.com/danyalwg/RadarVision-FFTRadNet-GUI.git
cd RadarVision-FFTRadNet-GUI
git lfs pull
```

`git lfs pull` downloads the trained `.pth` model that is tracked with Git LFS.

### 3. Install Python Dependencies

```bat
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

If PyTorch needs to be reinstalled manually for CUDA, use the official PyTorch selector for your GPU/driver. The local machine used a CUDA-enabled PyTorch build and verified:

```bat
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 4. Download the Dataset

This project uses the **RADIal** dataset from Valeo AI.

- Official code/project page: https://github.com/valeoai/RADIal
- Official download instructions: https://github.com/valeoai/RADIal#download-instructions
- Official dataset download folder, hosted online by the RADIal maintainers: https://drive.google.com/drive/folders/1R0mIejMU37e_KfJcO3PDH5WCc24UmBol

Download the ready-to-use dataset and place it at:

```text
data/RADIal/
```

Expected structure:

```text
data/RADIal/
|-- labels.csv
|-- labels_CVPR.csv
|-- camera/
|-- laser_PCL/
|-- radar_FFT/
|-- radar_Freespace/
`-- radar_PCL/
```

The small label CSV files are included in this repository for reference. The large camera/radar/laser folders must be restored from the dataset download.

### 5. Run the App

```bat
python main.py
```

---

## What This Project Is

This project is a GUI application for demonstrating radar object detection on the RADIal dataset. It wraps the FFTRadNet-style model and RADIal data loader in a desktop interface so a user can load samples, run inference, inspect detections, and visualize radar outputs without manually running scripts.

It is not just the upstream FFTRadNet repository. The latest local version adds:

- a PyQt6 desktop GUI
- a dedicated `main.py` launcher
- import-order handling for Windows PyTorch/CUDA DLL initialization
- inference worker wiring for responsive GUI execution
- visualization helpers for heatmaps and linked detection overlays
- CFAR helper logic
- local configs for ADC/RD/RD-shift modes
- a packaged trained model in `Trained_Models/`

---

## Key Capabilities

- Load RADIal labels and dataset samples.
- Load trained FFTRadNet/SwinTransformer model checkpoints.
- Run radar object-detection inference from the GUI.
- Generate radar heatmap visualizations.
- Overlay detections with stable colors.
- Display radar spike/range profiles.
- Use CFAR-style post-processing helpers.
- Keep GUI inference work off the main UI thread.
- Run on Windows with CUDA-enabled PyTorch.

---

## Dataset

RADIal stands for "Radar, Lidar et al." It is a synchronized autonomous-driving dataset with camera, LiDAR, high-definition radar, GPS, and CAN traces. The official RADIal repository describes it as roughly two hours of data across city, highway, and countryside driving, with about 25,000 synchronized frames and 8,252 labelled frames.

The dataset is too large for normal GitHub storage, so this repository follows the standard code-plus-dataset-link pattern:

1. Clone this repository.
2. Download RADIal from the official link.
3. Restore the dataset under `data/RADIal/`.
4. Run `python main.py`.

---

## Model File

The trained checkpoint is stored under:

```text
Trained_Models/
```

The model file is larger than GitHub's normal 100 MB file limit, so it is tracked with Git LFS. After cloning, run:

```bat
git lfs pull
```

---

## Technology Stack

| Area | Tools |
|---|---|
| GUI | PyQt6 |
| Deep learning | PyTorch, TorchVision, timm |
| Radar model | FFTRadNet / SwinTransformer-style modules |
| Numeric processing | NumPy, SciPy, pandas |
| Vision and image processing | OpenCV, Pillow |
| Visualization | Matplotlib |
| Dataset utilities | RADIal-style loaders and encoders |
| Tracking / filtering utilities | FilterPy |

---

## Project Structure

```text
RadarVision-FFTRadNet-GUI/
|-- main.py
|-- ReadMe.md
|-- requirements.txt
|-- configs/
|   |-- ADC_config.json
|   |-- RD_config.json
|   `-- RD_Shift_config.json
|-- src/
|   |-- gui/
|   |   |-- app.py
|   |   `-- worker.py
|   `-- fftradnet/
|       |-- cfar.py
|       |-- infer_core.py
|       |-- io_core.py
|       |-- viz_core.py
|       |-- dataset/
|       `-- model/
|-- Trained_Models/
|   `-- *.pth
|-- data/
|   `-- RADIal/
|       |-- README.md
|       |-- labels.csv
|       `-- labels_CVPR.csv
`-- assets/
    `-- screenshots/
        `-- main_window.png
```

---

## Important Local Fix

On this Windows environment, importing PyQt6 before PyTorch caused:

```text
OSError: [WinError 1114] A dynamic link library (DLL) initialization routine failed
```

`main.py` now imports `torch` before Qt so CUDA/PyTorch DLLs initialize correctly before the GUI stack loads.

---

## Validation Performed

The following checks were run locally:

```bat
python -c "import main; print('main import ok')"
python -c "import torch; from src.gui.app import MainWindow; from src.fftradnet.infer_core import InferenceEngine; print('project imports ok', torch.__version__, torch.cuda.is_available())"
```

The GUI launcher was also smoke-tested by starting `python main.py` and confirming that it stayed running without crashing.

---

## Known Limitations

- The full RADIal dataset is not included because it is about 142 GB locally.
- GitHub clone alone is not enough to run inference; the dataset must be downloaded separately.
- The GUI screenshot generated in a headless/offscreen environment may not render fonts exactly like a normal Windows desktop session.
- The project depends on a CUDA/PyTorch installation that must match the local GPU driver.

---

## Recommended Future Improvements

- Add a small public demo sample that can run without the full RADIal dataset.
- Add a dataset path selector and clearer missing-dataset warnings.
- Add a packaged Windows launcher script.
- Add automated model-checkpoint validation.
- Export inference screenshots from a representative RADIal sample.
- Add GitHub Actions for import-only smoke tests on CPU.
