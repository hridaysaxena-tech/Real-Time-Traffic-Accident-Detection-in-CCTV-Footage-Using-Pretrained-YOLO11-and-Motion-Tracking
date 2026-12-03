# Hybrid YOLO CCTV Traffic Accident Detection

A beginner-friendly computer vision project that monitors CCTV footage (video files, webcam, or RTSP streams) in real time using **pretrained YOLO (`yolo11n.pt`) + ByteTrack vehicle tracking**, with optional **fine-tuned weights** trained on your Kaggle accident dataset.

## How It Works (Two-Stream Hybrid Architecture)
1. **Vehicle Tracking & Motion Physics (Zero Training Needed):**
   - Uses pretrained `yolo11n.pt` (COCO) + `ByteTrack` to detect and track cars, motorcycles, buses, and trucks across frames.
   - Measures bounding-box overlap/proximity (`IoU`) combined with **sudden deceleration** to catch collisions while avoiding false alarms from normal traffic jams.
2. **Fine-Tuned Accident Model (Optional, Auto-Loaded):**
   - Drop your trained weights at `weights/accident_best.pt`.
   - Automatically supports **both** YOLO object-detection models (`train/images` + `train/labels`) and YOLO image-classification models (`train/Accident` + `train/Non Accident`).
3. **Temporal Confirmation + Evidence Recording:**
   - Requires multiple consecutive/windowed hits (`confirm_min_hits` out of `confirm_window`) before triggering an alert.
   - Automatically saves annotated **snapshots** (`alerts/snapshots/`) and **pre/post-accident `.mp4` clips** (`alerts/clips/`).

## Quick Start

### 0. Install Dependencies (First Time)
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### 1. Run the CCTV Web Dashboard
```powershell
.\.venv\Scripts\python.exe app.py
```
Then open `http://127.0.0.1:5000` in your browser to upload a CCTV video, connect a webcam, or stream an RTSP camera URL.

### 2. Run from Command Line (Headless / Save Annotated Video)
```powershell
.\.venv\Scripts\python.exe run_cli.py --source path\to\cctv.mp4 --output annotated.mp4 --preset balanced
```

### 3. Inspect & Fine-Tune on Your Kaggle Dataset
Since your Kaggle dataset is small, `train_accident_model.py` uses **transfer learning** (freezing early backbone layers + strong augmentations + early stopping) so it learns without overfitting:

```powershell
# Step A: Inspect your dataset layout and counts
.\.venv\Scripts\python.exe train_accident_model.py --data "path\to\kaggle_dataset" --inspect-only

# Step B: Train locally (or upload notebooks/train_on_colab.ipynb to Google Colab for free T4 GPU)
.\.venv\Scripts\python.exe train_accident_model.py --data "path\to\kaggle_dataset" --epochs 40
```
The script automatically copies the best checkpoint to `weights/accident_best.pt` and evaluates on your `test` split.
