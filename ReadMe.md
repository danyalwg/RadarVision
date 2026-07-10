# RadarVision FFTRadNet GUI

## PyQt6 Desktop Application for RADIal Radar Object Detection, Visualization, and CUDA Inference

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20Inference-ee4c2c?style=flat-square&logo=pytorch)
![PyQt6](https://img.shields.io/badge/PyQt6-Desktop%20GUI-41cd52?style=flat-square)
![Dataset](https://img.shields.io/badge/Dataset-RADIal-2f80ed?style=flat-square)
![Model](https://img.shields.io/badge/Model-FFTRadNet%20%2F%20SwinTransformer-6f42c1?style=flat-square)
![Git LFS](https://img.shields.io/badge/Git%20LFS-Model%20Checkpoint-orange?style=flat-square)

**RadarVision FFTRadNet GUI** is a Windows-focused desktop radar-perception application built around a trained FFTRadNet-style model for the RADIal autonomous-driving dataset. It provides a PyQt6 interface for loading model configs, checkpoints, and dataset folders, then running frame-by-frame radar inference with camera overlays, radar heatmaps, CFAR range-profile peaks, detection tables, tracking IDs, and saved run outputs.

This repository is the cleaned and GitHub-ready version of the latest local project folder:

```text
D:\personal projects\sir sammak ai radar\project_v1
```

The repository includes the application source code, model/config loading logic, dataset reader, visualization helpers, PyQt6 GUI, label metadata, project documentation, screenshot preview, and the trained checkpoint through Git LFS. The full RADIal dataset is not committed because the local processed dataset copy is approximately 142 GB and belongs in external dataset storage, not normal GitHub history.

![RadarVision FFTRadNet GUI](assets/screenshots/main_window.png)

---

## Table of Contents

- [Project Summary](#project-summary)
- [Why This Project Exists](#why-this-project-exists)
- [Main Features](#main-features)
- [Application Preview](#application-preview)
- [How the Application Works](#how-the-application-works)
- [Pipeline Architecture](#pipeline-architecture)
- [Repository Contents](#repository-contents)
- [Dataset Download](#dataset-download)
- [Dataset Folder Structure](#dataset-folder-structure)
- [Model Checkpoint](#model-checkpoint)
- [Installation on a New Windows PC](#installation-on-a-new-windows-pc)
- [Running the GUI](#running-the-gui)
- [Using the App](#using-the-app)
- [Session Outputs](#session-outputs)
- [Configuration Files](#configuration-files)
- [Source Code Guide](#source-code-guide)
- [Inference Details](#inference-details)
- [Visualization Details](#visualization-details)
- [Tracking and Detection Metadata](#tracking-and-detection-metadata)
- [Validation Performed](#validation-performed)
- [Troubleshooting](#troubleshooting)
- [Important Notes Before Deleting the Local Folder](#important-notes-before-deleting-the-local-folder)
- [Known Limitations](#known-limitations)
- [Future Improvements](#future-improvements)
- [Credits and References](#credits-and-references)

---

## Project Summary

RadarVision FFTRadNet GUI turns the RADIal radar-perception pipeline into a usable desktop application. Instead of running separate scripts for model loading, data loading, inference, radar visualization, camera visualization, and output saving, this project brings the important pieces into one GUI.

At a high level, the application does the following:

1. Loads a selected model configuration JSON.
2. Loads a trained `.pth` radar checkpoint.
3. Loads the RADIal dataset from `data/RADIal/`.
4. Initializes the FFTRadNet/SwinTransformer-style PyTorch model.
5. Runs inference on selected dataset frames.
6. Decodes model detections from range-angle predictions.
7. Applies confidence filtering and non-maximum suppression.
8. Generates linked radar, camera, segmentation, and range-profile views.
9. Assigns stable track IDs using a lightweight nearest-neighbor tracker.
10. Displays detections in a GUI table with range, angle, confidence, and peak-bin data.
11. Saves run metadata and optional frame outputs under `runs/`.

This makes the project easier to demonstrate, debug, and hand over than a script-only inference repository.

---

## Why This Project Exists

Automotive radar perception projects are often difficult to demonstrate because the useful output is spread across several technical artifacts:

- raw radar tensors
- FFT/range-Doppler arrays
- camera frames
- segmentation masks
- model detection heads
- post-processing logic
- calibration projection logic
- plots and saved outputs

This project was built to make those parts visible in one place. It is especially useful for:

- presenting radar object detection work to supervisors or reviewers
- testing whether a trained checkpoint loads correctly
- checking whether a RADIal dataset folder is structured correctly
- stepping through frames without writing custom scripts every time
- comparing radar detections with camera overlays
- visualizing CFAR peaks and range-profile behavior
- creating output folders for experiment screenshots and logs

The GUI is not just decorative. It is a thin operational layer over the real inference engine in `src/fftradnet/infer_core.py`.

---

## Main Features

- PyQt6 desktop interface for radar inference.
- Config path selector for JSON model settings.
- Checkpoint selector for trained `.pth` model files.
- Dataset folder selector for RADIal data.
- Runs folder selector for generated session outputs.
- Start, stop, previous frame, next frame, frame slider, and autoplay controls.
- Background inference worker so the GUI does not freeze during model loading and frame processing.
- Dashboard tab for combined output visualization.
- Radar tab for radar heatmap and CFAR range-profile view.
- Camera tab for camera-frame detection overlays.
- Detection table with object ID, label, risk, range, angle, confidence, and peak bin.
- Stable color assignment for detection IDs.
- Simple nearest-neighbor tracking across frames.
- CFAR-style 1D range-profile peak detection.
- Radar heatmap overlay with detected range bins.
- Camera projection overlay using calibration defaults.
- Session snapshot saving for config and run metadata.
- Git LFS support for large trained model checkpoints.
- README-level dataset instructions so the project can be restored after deleting the local dataset.

---

## Application Preview

The README image shows the intended application workflow:

- left panel for model, checkpoint, dataset, and run folder selection
- control buttons for starting and navigating inference sessions
- detections table showing tracked radar objects
- dashboard panel combining camera, radar, CFAR, and run-output information

The preview image is included at:

```text
assets/screenshots/main_window.png
```

The original automated Qt screenshot rendered missing-font boxes in the GitHub README capture environment, so the project now uses a clean readable preview graphic for documentation. The actual GUI source still uses normal English labels in `src/gui/app.py`.

---

## How the Application Works

The app is launched from:

```text
main.py
```

`main.py` imports PyTorch before importing the Qt GUI. That import order matters on this Windows machine because PyTorch/CUDA DLL initialization failed when PyQt6 was imported first.

The GUI is implemented in:

```text
src/gui/app.py
```

The GUI delegates long-running model and dataset work to:

```text
src/gui/worker.py
```

The worker wraps the inference engine:

```text
src/fftradnet/infer_core.py
```

The inference engine owns the actual radar-perception logic:

- load config
- create output session folder
- load RADIal dataset
- construct the FFTRadNet/SwinTransformer model
- load checkpoint weights
- run frame inference
- decode detection outputs
- create radar/camera/segmentation visualizations
- return a result dictionary to the GUI

---

## Pipeline Architecture

```text
User
 |
 | selects config, checkpoint, dataset, and output folder
 v
PyQt6 MainWindow
 |
 | sends load/run jobs without blocking the UI
 v
InferWorker
 |
 | owns a background QThread and job queue
 v
InferenceEngine
 |
 | loads config, dataset, model, checkpoint
 v
RADIal Dataset Loader
 |
 | returns radar FFT tensor, segmentation map, labels, camera image
 v
PyTorch FFTRadNet / SwinTransformer Model
 |
 | produces detection and segmentation outputs
 v
Post-processing
 |
 | decode predictions, confidence filtering, NMS, CFAR, simple tracking
 v
Visualization
 |
 | camera overlay, radar heatmap, segmentation view, range profile
 v
GUI Dashboard and Optional Saved Run Outputs
```

---

## Repository Contents

```text
RadarVision-FFTRadNet-GUI/
|-- main.py
|-- ReadMe.md
|-- requirements.txt
|-- .gitattributes
|-- .gitignore
|
|-- assets/
|   `-- screenshots/
|       `-- main_window.png
|
|-- configs/
|   |-- ADC_config.json
|   |-- RD_config.json
|   `-- RD_Shift_config.json
|
|-- data/
|   `-- RADIal/
|       |-- README.md
|       |-- labels.csv
|       `-- labels_CVPR.csv
|
|-- src/
|   |-- gui/
|   |   |-- app.py
|   |   `-- worker.py
|   |
|   `-- fftradnet/
|       |-- __init__.py
|       |-- cfar.py
|       |-- infer_core.py
|       |-- io_core.py
|       |-- viz_core.py
|       |
|       |-- dataset/
|       |   |-- __init__.py
|       |   |-- dataloader.py
|       |   |-- dataset.py
|       |   |-- encoder.py
|       |   `-- print_dataset_statistics.py
|       |
|       `-- model/
|           |-- FFTRadNet_ViT.py
|           |-- Swin.py
|           `-- fourier_net.py
|
`-- Trained_Models/
    `-- RADIal_SwinTransformer_RD.pth
```

---

## Dataset Download

This project uses the **RADIal** dataset from Valeo AI.

Use the official online sources below:

- Official RADIal GitHub repository: https://github.com/valeoai/RADIal
- Official download instructions: https://github.com/valeoai/RADIal#download-instructions
- Official dataset download folder hosted online by the RADIal maintainers: https://drive.google.com/drive/folders/1R0mIejMU37e_KfJcO3PDH5WCc24UmBol

Important clarification:

The Google Drive folder above is the public dataset download folder provided by the RADIal maintainers. It is not this repository owner's personal Drive, and this project does not upload the dataset to any personal cloud account.

The RADIal project describes the dataset as synchronized camera, LiDAR, high-definition radar, GPS, and CAN data for autonomous-driving perception. It contains approximately two hours of driving sequences with around 25,000 synchronized frames and 8,252 labelled frames.

---

## Dataset Folder Structure

After downloading and extracting the ready-to-use RADIal dataset, place it here:

```text
data/RADIal/
```

Expected structure:

```text
data/RADIal/
|-- labels.csv
|-- labels_CVPR.csv
|-- camera/
|   |-- image_000001.jpg
|   |-- image_000002.jpg
|   `-- ...
|
|-- radar_FFT/
|   |-- fft_000001.npy
|   |-- fft_000002.npy
|   `-- ...
|
|-- radar_Freespace/
|   |-- freespace_000001.png
|   |-- freespace_000002.png
|   `-- ...
|
|-- radar_PCL/
|-- laser_PCL/
`-- other downloaded RADIal files
```

This GitHub repository includes only the small label CSV files and a dataset placement README. The large camera, radar, LiDAR, and generated tensor folders are intentionally not committed.

---

## Model Checkpoint

The trained model file is stored under:

```text
Trained_Models/RADIal_SwinTransformer_RD.pth
```

The checkpoint is larger than GitHub's normal 100 MB file limit, so it is tracked with Git LFS.

After cloning the repository, run:

```bat
git lfs pull
```

If Git LFS is not installed, the checkpoint file may appear as a small pointer file instead of the real model. Install Git LFS, then run `git lfs pull` again.

---

## Installation on a New Windows PC

The project was verified locally with:

- Windows
- Python 3.10.11
- CUDA-enabled PyTorch
- PyTorch `2.10.0+cu126`
- NVIDIA GPU available

Python 3.10 or 3.11 is recommended.

### 1. Install System Tools

```bat
winget install -e --id Git.Git
winget install -e --id GitHub.GitLFS
winget install -e --id Microsoft.VCRedist.2015+.x64
```

Restart Command Prompt or PowerShell after installing Git or Git LFS.

### 2. Clone the Repository

```bat
cd /d "%USERPROFILE%\Desktop"
git clone https://github.com/danyalwg/RadarVision-FFTRadNet-GUI.git
cd RadarVision-FFTRadNet-GUI
git lfs pull
```

### 3. Create a Virtual Environment

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
```

### 4. Install Python Dependencies

```bat
python -m pip install -r requirements.txt
```

### 5. Verify PyTorch

```bat
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Expected result on a CUDA machine:

```text
2.x.x+cuXXX True
```

If CUDA is not available, install the correct PyTorch build from the official PyTorch selector:

```text
https://pytorch.org/get-started/locally/
```

---

## Running the GUI

From the repository root:

```bat
python main.py
```

The GUI should open with these fields:

- Config
- Checkpoint
- Dataset
- Runs folder
- Use difficult samples
- Start Session
- Stop
- Prev
- Next
- Auto-play
- Frame slider
- Detections table
- Dashboard, Radar, and Camera tabs

Recommended first run:

1. Select `configs/RD_config.json`.
2. Select `Trained_Models/RADIal_SwinTransformer_RD.pth`.
3. Select the downloaded dataset folder `data/RADIal`.
4. Keep the runs folder as `runs/`.
5. Click `Start Session`.
6. Use `Next`, `Prev`, the slider, or autoplay to move through frames.

---

## Using the App

### Config Field

The config controls model shape, input mode, dataset geometry, statistics, dataloader settings, and training metadata. The default recommended file is:

```text
configs/RD_config.json
```

### Checkpoint Field

The checkpoint field should point to the trained `.pth` model:

```text
Trained_Models/RADIal_SwinTransformer_RD.pth
```

### Dataset Field

The dataset field should point to the RADIal root folder:

```text
data/RADIal
```

That folder must contain the downloaded `camera`, `radar_FFT`, and `radar_Freespace` folders.

### Runs Folder

The runs folder is where session outputs are created. The default is:

```text
runs/
```

Each run creates a timestamped folder.

### Difficult Samples

The checkbox controls whether difficult-labelled samples are included. If disabled, the dataset loader filters out difficult samples using the label metadata.

### Frame Navigation

The GUI supports:

- previous frame
- next frame
- slider navigation
- autoplay with FPS control

### Detection Table

The detection table includes:

- track ID
- label
- risk level
- range in meters
- angle in degrees
- confidence
- peak bin

Selecting a table row links the chosen detection with the radar heatmap and range-profile plot.

---

## Session Outputs

When a session is created, the inference engine builds a timestamped output directory:

```text
runs/AI_Radar_Detection_YYYYMMDD_HHMMSS/
|-- frames/
|-- logs/
`-- snapshots/
```

### Snapshots

The `snapshots/` folder stores run metadata:

```text
snapshots/
|-- config_snapshot.json
`-- session_info.json
```

These files record the config path, checkpoint path, dataset path, device, data mode, and session creation time.

### Frames

If output saving is enabled in the worker, the app can save rendered frames such as:

```text
frames/
|-- grid_000001.png
|-- camera_000001.png
|-- camera_det_000001.png
|-- radar_ps_000001.png
|-- radar_heat_000001.png
|-- seg_cart_000001.png
`-- seg_raw_000001.png
```

### Logs

Detection logs can be saved as JSON:

```text
logs/
`-- detections_000001.json
```

---

## Configuration Files

The project includes three configuration files:

```text
configs/ADC_config.json
configs/RD_config.json
configs/RD_Shift_config.json
```

### RD_config.json

This is the main default config for precomputed radar FFT data. It uses:

- `data_mode`: `Default`
- `in_chans`: `32`
- `embed_dim`: `48`
- Swin/ViT-style depths: `[2, 2, 6, 2]`
- detection head enabled
- segmentation head enabled
- test batch size of `1`

### ADC_config.json

This config is intended for raw ADC-style input. The dataset loader reads ADC files and passes complex input when the selected data mode is ADC.

### RD_Shift_config.json

This config is intended for range-Doppler processing with shifted Doppler frequency behavior.

---

## Source Code Guide

### main.py

Application entry point.

Important behavior:

- imports `torch` before importing the Qt GUI
- creates the `QApplication`
- opens `MainWindow`

This import order is intentional because this Windows environment previously raised a PyTorch DLL initialization error when Qt was imported first.

### src/gui/app.py

Main PyQt6 window.

Responsibilities:

- builds the GUI layout
- handles file pickers
- stores and restores selected paths through `QSettings`
- starts/stops inference sessions
- updates frame labels, status labels, and performance metrics
- renders camera, radar, dashboard, and CFAR views
- populates the detections table
- links table selection with radar visualization

### src/gui/worker.py

Background worker for long-running operations.

Responsibilities:

- owns a `QThread`
- maintains a job queue
- loads model/dataset asynchronously
- runs frame inference asynchronously
- emits Qt signals back to the GUI
- keeps the UI responsive

### src/fftradnet/infer_core.py

Core inference pipeline.

Responsibilities:

- creates output session folders
- loads JSON config
- initializes RADIal dataset
- builds model
- loads checkpoint weights
- runs PyTorch inference
- decodes detection output
- filters predictions
- computes CFAR range-profile peaks
- assigns tracking IDs
- creates camera and radar overlays
- returns a structured result dictionary

### src/fftradnet/viz_core.py

Visualization helper module.

Responsibilities:

- converts arrays to BGR uint8 images
- creates 2x2 dashboard grids
- creates radar heatmaps
- overlays peaks and detections
- renders segmentation masks
- creates radar spike profiles

### src/fftradnet/cfar.py

1D CFAR peak detection.

Responsibilities:

- local maxima detection
- median/mean/order-statistics noise estimation
- per-bin threshold creation
- peak filtering
- minimum-separation non-max suppression

### src/fftradnet/dataset/

RADIal dataset loading and encoding.

Responsibilities:

- read labels
- load radar FFT or ADC data
- load freespace segmentation masks
- load camera frames
- encode labels for model-compatible outputs
- create train/validation/test loaders

### src/fftradnet/model/

Model architecture components.

Important files:

- `FFTRadNet_ViT.py`
- `Swin.py`
- `fourier_net.py`

These implement the model blocks used by the trained checkpoint.

---

## Inference Details

The inference engine uses the following flow for each frame:

1. Retrieve sample from the RADIal dataset.
2. Convert radar FFT data into a PyTorch tensor.
3. Move tensor to CUDA if available.
4. Run the model in `torch.no_grad()` mode.
5. Read segmentation output if available.
6. Read detection output if available.
7. Decode range-angle predictions through the dataset encoder.
8. Filter low-confidence detections.
9. Convert range-angle detections to cartesian boxes.
10. Apply NMS to reduce duplicated detections.
11. Generate a 1D radar spike profile.
12. Run CFAR over the spike profile.
13. Assign stable track IDs.
14. Map detections to radar bins and nearest CFAR peaks.
15. Build camera and radar visual outputs.
16. Return a dictionary to the GUI.

The returned dictionary can include:

```text
index
session_root
infer_ms
device
camera_raw
camera_bgr
camera_det_bgr
radar_ps_bgr
radar_bgr
radar_np
seg_prob
seg_bgr
seg_cart_bgr
grid_bgr
spikes
spikes_thresh
spikes_peaks
detections
det_count
range_max_m
```

---

## Visualization Details

The GUI can show three main tabs.

### Dashboard Tab

The dashboard is the combined view. It displays a grid generated from:

- camera detection overlay
- radar power spectrum
- radar heatmap
- segmentation/cartesian view

### Radar Tab

The radar tab contains:

- radar heatmap
- CFAR peak overlay
- detection range-bin overlay
- selected target marker
- Matplotlib range-profile plot

### Camera Tab

The camera tab shows:

- original camera image converted to BGR
- projected detection boxes
- object labels
- track IDs
- range and angle metadata

---

## Tracking and Detection Metadata

Each detection can contain:

```text
track_id
label
risk_level
distance_band
confidence
range_m
angle_deg
bbox_world
bbox_image
lane_side
range_bin
peak_bin
peak_score
is_cfar_peak
color_id
color_bgr
color_hex
```

Risk levels are assigned from range:

```text
range < 10 m      -> high
range < 25 m      -> medium
otherwise         -> low
```

Lane side is estimated from angle:

```text
angle < -6 deg    -> right
angle > 6 deg     -> left
otherwise         -> center
```

Tracking is intentionally simple and readable. It uses nearest-neighbor matching in range-angle space with maximum jump limits and a maximum track age.

---

## Validation Performed

The following checks were run locally after fixing the PyTorch/Qt import order:

```bat
python -c "import main; print('main import ok')"
```

```bat
python -c "import torch; from src.gui.app import MainWindow; from src.fftradnet.infer_core import InferenceEngine; print('project imports ok', torch.__version__, torch.cuda.is_available())"
```

The GUI launcher was also smoke-tested:

```bat
python main.py
```

The app stayed running without crashing during startup.

The repository was also verified for GitHub upload:

- large raw dataset files are ignored
- model checkpoint is tracked through Git LFS
- README renders from GitHub
- remote `main` branch matches the local commit

---

## Troubleshooting

### Error: A dynamic link library initialization routine failed

Example:

```text
OSError: [WinError 1114] A dynamic link library (DLL) initialization routine failed
```

This happened locally when PyQt6 was imported before PyTorch. The launcher now imports `torch` before loading the Qt GUI.

If the error returns:

1. Confirm that `main.py` imports PyTorch first.
2. Confirm that the CUDA-enabled PyTorch build matches the installed NVIDIA driver.
3. Restart the terminal after installing Visual C++ Redistributable.
4. Try importing PyTorch alone:

```bat
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### Error: checkpoint does not exist

Run:

```bat
git lfs pull
```

Then confirm this file exists:

```text
Trained_Models/RADIal_SwinTransformer_RD.pth
```

### Error: dataset root does not exist

Download the RADIal dataset and place it at:

```text
data/RADIal/
```

The folder must contain the large downloaded data folders. The GitHub repository only includes label CSV files.

### Error: missing `radar_FFT`

The GUI uses precomputed FFT files for the default RD config. Confirm this folder exists:

```text
data/RADIal/radar_FFT/
```

### Error: missing `camera`

Confirm this folder exists:

```text
data/RADIal/camera/
```

### Error: missing `radar_Freespace`

Confirm this folder exists:

```text
data/RADIal/radar_Freespace/
```

### PyTorch says CUDA is false

Possible causes:

- CPU-only PyTorch build installed
- NVIDIA driver missing or too old
- CUDA build does not match local driver support
- running inside an environment without GPU access

Check:

```bat
nvidia-smi
python -c "import torch; print(torch.version.cuda, torch.cuda.is_available())"
```

### GUI opens but nothing runs

Check:

1. Config path exists.
2. Checkpoint path exists.
3. Dataset folder exists.
4. Dataset folder contains downloaded camera/radar folders.
5. Python environment has all dependencies installed.
6. Terminal output does not show a model state-dict mismatch.

### GitHub clone is small and dataset is missing

That is expected. The dataset is not stored in this repository. Download it from the official RADIal dataset link.

### GitHub clone has a tiny `.pth` file

That means Git LFS did not download the real checkpoint. Run:

```bat
git lfs install
git lfs pull
```

---

## Important Notes Before Deleting the Local Folder

The GitHub repository now stores:

- source code
- configs
- requirements
- README documentation
- label CSV files
- screenshot preview
- trained model checkpoint through Git LFS

The GitHub repository does **not** store:

- full `camera/` folder
- full `radar_FFT/` folder
- full `radar_Freespace/` folder
- full `radar_PCL/` folder
- full `laser_PCL/` folder
- any other 142 GB local dataset payload

If you delete the local project folder, the code and model can be restored from GitHub, but the full RADIal dataset must be downloaded again from the official maintainer link.

Recommended before deleting:

1. Open the GitHub repository page.
2. Confirm the README renders correctly.
3. Confirm the screenshot preview is visible.
4. Confirm Git LFS model download works on a fresh clone.
5. Keep a backup of the 142 GB dataset if downloading it again would be difficult.

---

## Known Limitations

- The full RADIal dataset is not included because it is too large for normal GitHub storage.
- A GitHub clone alone is not enough to run inference; the dataset must be downloaded separately.
- The README image is a clean documentation preview because the automated headless Qt capture produced missing-font boxes.
- The app is focused on Windows desktop usage.
- CUDA behavior depends on the installed PyTorch build and NVIDIA driver.
- The tracking logic is lightweight nearest-neighbor matching, not a full multi-object tracking system.
- The camera projection uses calibration defaults from the current inference engine.
- There is no packaged `.exe` installer yet.
- There is no GitHub Actions workflow yet because full inference requires the large external dataset and checkpoint.
- There is no small demo dataset committed yet.

---

## Future Improvements

- Add a small public demo sample that can run without downloading the full RADIal dataset.
- Add a dataset path validator that checks for `camera`, `radar_FFT`, and `radar_Freespace`.
- Add clearer GUI warnings when the dataset is incomplete.
- Add a model checkpoint validator before starting inference.
- Add an export button for selected dashboard screenshots.
- Add a packaged Windows launcher script.
- Add a PyInstaller build for a standalone Windows executable.
- Add a settings page for confidence threshold and NMS threshold.
- Add adjustable CFAR guard/train/scale parameters in the GUI.
- Add CPU fallback warnings and estimated inference slowdown messages.
- Add a proper sample-selection browser.
- Add keyboard shortcuts for previous/next/autoplay.
- Add optional output saving controls directly in the GUI.
- Add run comparison view for multiple sessions.
- Add richer tracking, such as Kalman filtering or SORT-style association.
- Add a README section with real inference examples once a small redistributable sample is available.

---

## Credits and References

This project builds on the RADIal/FFTRadNet research direction and uses the public RADIal dataset resources.

Useful links:

- RADIal GitHub repository: https://github.com/valeoai/RADIal
- RADIal download instructions: https://github.com/valeoai/RADIal#download-instructions
- Official RADIal dataset folder: https://drive.google.com/drive/folders/1R0mIejMU37e_KfJcO3PDH5WCc24UmBol
- PyTorch installation selector: https://pytorch.org/get-started/locally/
- Git LFS documentation: https://git-lfs.com/

---

## Repository Status

Current GitHub repository:

```text
https://github.com/danyalwg/RadarVision-FFTRadNet-GUI
```

Recommended restore command:

```bat
git clone https://github.com/danyalwg/RadarVision-FFTRadNet-GUI.git
cd RadarVision-FFTRadNet-GUI
git lfs pull
python -m pip install -r requirements.txt
python main.py
```
