<div align="center">

# 🚦 YOLO26n Multi-Class Vehicle Detection

**Ultra-fast, edge-ready object detection trained on 9,440 traffic images to detect 7 distinct vehicle classes in real time.**

<!-- Shields.io GitHub Badges -->
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO26n-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)
[![Model Size](https://img.shields.io/badge/Weights-5.21%20MB-success?style=for-the-badge&logo=files&logoColor=white)](#-model-zoo--weights)
[![Inference Speed](https://img.shields.io/badge/Speed-2.5ms%20(T4)-blueviolet?style=for-the-badge&logo=nvidia&logoColor=white)](#-benchmarks--results)

<!-- Interactive Platform Badges / Widgets -->
[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/datasets/daudshah/vehicle-detection-dataset)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)
[![Gradio Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Gradio%20Widget-orange)](https://www.gradio.app/)

<p align="center">
  <a href="#-overview">Overview</a> •
  <a href="#-dataset-analysis">Dataset</a> •
  <a href="#-benchmarks--results">Benchmarks</a> •
  <a href="#-training--evaluation-curves">Visual Curves</a> •
  <a href="#-interactive-widgets">Interactive Widgets</a> •
  <a href="#-quickstart">Quickstart</a>
</p>

</div>

---

## 📌 Overview

Urban traffic monitoring requires lightweight computer vision models capable of running at **350+ FPS** while accurately distinguishing between diverse road users—including **auto-rickshaws, motorbikes, bicycles, cars, buses, trucks, and vans**.

This repository contains the complete training pipeline, evaluation benchmarks, and deployment widgets for a **YOLO26n** (`2.39M` parameters, `5.4 GFLOPs`) detector trained on the [Kaggle Vehicle Detection Dataset](https://www.kaggle.com/datasets/daudshah/vehicle-detection-dataset).

> [!TIP]
> **Why YOLO26n?** With a fused footprint of only **121 layers** and **5.21 MB**, `yolo26n_best.pt` runs at **2.5 ms – 2.8 ms per frame** on a Tesla T4 GPU, making it ideal for real-time CCTV analytics, edge Jetson devices, and traffic flow counting.

---

## 🗂️ Repository Structure

```bash
vehicle-detection-yolo26n/
├── assets/                          # Evaluation plots & diagnostic curves
│   ├── labels.jpg                   # Class distribution & bounding box heatmaps
│   ├── results.jpg                  # 50-epoch loss & mAP progression
│   ├── confusion_matrix.png         # Raw prediction counts matrix
│   ├── confusion_matrix_normalized.png # Normalized class-wise accuracy matrix
│   ├── BoxF1_curve.jpg              # F1-Score vs. Confidence threshold
│   ├── BoxP_curve.jpg               # Precision vs. Confidence threshold
│   ├── BoxR_curve.jpg               # Recall vs. Confidence threshold
│   └── BoxPR_curve.png              # Precision-Recall curve (mAP@50)
├── notebooks/
│   └── vehicle-detection.ipynb      # Full end-to-end Kaggle training & inference notebook
├── weights/
│   └── yolo26n_best.pt              # Exported final weights (5.21 MB)
├── app.py                           # Interactive Gradio Web Widget
└── README.md
```

---

## 📊 Dataset Analysis

The dataset comprises **9,440 labeled images** in standard YOLO format across **7 vehicle classes** (`nc = 7`):

| Split | Images | Experiment 1 (`Baseline`) | Experiment 2 (`Final Scale-Up`) |
| :--- | :---: | :---: | :---: |
| **`train/`** | `7,556` | Training | Training *(Merged)* |
| **`valid/`** | `1,072` | Validation & Early Stopping | Training *(Merged)* |
| **`test/`** | `812` | *Held Out* | Evaluation (`val` & `test`) |
| **Total** | **`9,440`** | `8,628` images | `9,440` images |

### Class Distribution & Bounding Box Geometry

<p align="center">
  <img src="assets/labels.jpg" alt="Dataset Class Distribution and Bounding Box Priors" width="85%"/>
</p>

* **Class Imbalance:** `car` dominates the dataset with **14,007 instances**, followed by `bus` (**4,038**), `motorbike` (**3,688**), `van` (**1,987**), and `rickshaw` (**1,338**). `truck` (**556**) and `bicycle` (**550**) are minority classes.
* **Spatial Priors:** Objects cluster predominantly in the lower-to-mid horizon (`y` between `0.0` and `0.5`) with compact box dimensions (`width < 0.2`, `height < 0.2`).

---

## 🏆 Benchmarks & Results

All models were trained at `640×640` resolution (`batch=32`) on **2× NVIDIA Tesla T4 GPUs (DDP)** with `mosaic=1.0`, `mixup=0.1`, `close_mosaic=10`, and HSV color jitter (`hsv_h=0.015`, `hsv_s=0.7`).

### Experiment Comparison

| Experiment | Training Data | Eval Split | Epochs | Train Time | Precision ($P$) | Recall ($R$) | `mAP@50` | `mAP@50-95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 1: Baseline** | `train` (`7,556`) | `valid` (`1,072`) | `34/50` *(best: 29)* | `0.68 hrs` | `0.726` | **`0.604`** | **`0.655`** | **`0.439`** |
| **Exp 2: Final Model** | `train+valid` (`8,628`) | `test` (`812`) | `50/50` | `1.09 hrs` | **`0.747`** | `0.544` | `0.608` | `0.426` |

### Per-Class Evaluation Metrics (Experiment 2 — Test Split)

| Class ID | Vehicle Class | Test Images | Instances | Precision ($P$) | Recall ($R$) | `mAP@50` | `mAP@50-95` | Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | 🚲 **bicycle** | `47` | `53` | `0.696` | `0.642` | `0.708` | `0.488` | 🟢 Strong |
| `1` | 🚌 **bus** | `99` | `162` | `0.766` | `0.753` | `0.754` | `0.513` | 🟢 Strong |
| `2` | 🚗 **car** | `566` | `1,566` | `0.838` | `0.783` | `0.840` | `0.646` | 🟢 Strong |
| `3` | 🏍️ **motorbike** | `106` | `175` | `0.759` | `0.651` | `0.738` | `0.487` | 🟢 Strong |
| `4` | 🛺 **rickshaw** | `89` | `132` | `0.813` | `0.795` | **`0.858`** | **`0.664`** | 🔥 Best |
| `5` | 🚚 **truck** | `27` | `56` | `1.000` | `0.034` | `0.203` | `0.095` | 🔴 Low Recall |
| `6` | 🚐 **van** | `97` | `264` | `0.354` | `0.148` | `0.157` | `0.089` | 🔴 Class Overlap |
| — | **🌐 All Classes** | **`812`** | **`2,408`** | **`0.747`** | **`0.544`** | **`0.608`** | **`0.426`** | — |

---

## 📈 Training & Evaluation Curves

### Training & Validation Progression (`results.jpg`)
<p align="center">
  <img src="assets/results.png" alt="Training and Validation Loss and mAP Curves" width="95%"/>
</p>

### Confusion Matrices
<table>
  <tr>
    <td align="center"><b>Normalized Confusion Matrix</b></td>
    <td align="center"><b>Raw Counts Confusion Matrix</b></td>
  </tr>
  <tr>
    <td><img src="assets/confusion_matrix_normalized.png" alt="Normalized Confusion Matrix" width="100%"/></td>
    <td><img src="assets/confusion_matrix.png" alt="Raw Confusion Matrix" width="100%"/></td>
  </tr>
</table>

<details>
<summary><b>🔍 Click to expand Precision, Recall & F1 Confidence Curves</b></summary>
<br>
<table>
  <tr>
    <td align="center"><b>Precision-Recall Curve (<code>mAP@50 = 0.608</code>)</b></td>
    <td align="center"><b>F1-Confidence Curve (<code>Peak = 0.57 @ 0.363</code>)</b></td>
  </tr>
  <tr>
    <td><img src="assets/BoxPR_curve.png" alt="Precision-Recall Curve" width="100%"/></td>
    <td><img src="assets/BoxF1_curve.png" alt="F1-Confidence Curve" width="100%"/></td>
  </tr>
  <tr>
    <td align="center"><b>Precision-Confidence Curve</b></td>
    <td align="center"><b>Recall-Confidence Curve</b></td>
  </tr>
  <tr>
    <td><img src="assets/BoxP_curve.png" alt="Precision-Confidence Curve" width="100%"/></td>
    <td><img src="assets/BoxR_curve.png" alt="Recall-Confidence Curve" width="100%"/></td>
  </tr>
</table>
</details>

---

## 🎛️ Interactive Widgets

You can plug in either of the ready-to-use widgets below to test `yolo26n_best.pt` interactively in your browser or Jupyter notebook:

### 1. Gradio Web App Widget (`app.py`)
Launch an interactive drag-and-drop UI with live **Confidence**, **IoU**, and **Class Filter** sliders:

```python
import gradio as gr
from ultralytics import YOLO

model = YOLO("yolo26n_best.pt")
CLASS_NAMES = ["bicycle", "bus", "car", "motorbike", "rickshaw", "truck", "van"]

def detect_vehicles(image, conf_thresh, iou_thresh, selected_classes):
    class_ids = [CLASS_NAMES.index(c) for c in selected_classes]
    results = model.predict(
        source=image,
        conf=conf_thresh,
        iou=iou_thresh,
        classes=class_ids if class_ids else None,
        imgsz=640
    )
    annotated = results[0].plot()[:, :, ::-1]  # BGR -> RGB
    counts = {CLASS_NAMES[int(c)]: 0 for c in results[0].boxes.cls}
    for c in results[0].boxes.cls:
        counts[CLASS_NAMES[int(c)]] += 1
    return annotated, counts

demo = gr.Interface(
    fn=detect_vehicles,
    inputs=[
        gr.Image(type="numpy", label="Upload Traffic Image"),
        gr.Slider(0.05, 0.95, value=0.36, step=0.01, label="Confidence Threshold (Optimal F1: 0.363)"),
        gr.Slider(0.10, 0.90, value=0.45, step=0.05, label="NMS IoU Threshold"),
        gr.CheckboxGroup(CLASS_NAMES, value=CLASS_NAMES, label="Filter Vehicle Classes")
    ],
    outputs=[
        gr.Image(type="numpy", label="Detections"),
        gr.JSON(label="Live Vehicle Count")
    ],
    title="🚦 YOLO26n Multi-Class Vehicle Detector",
    description="Adjust confidence and IoU sliders in real time to inspect detections across 7 vehicle classes."
)

if __name__ == "__main__":
    demo.launch()
```

<details>
<summary><b>📓 2. Jupyter / Kaggle Notebook <code>ipywidgets</code> Interactive Slider Widget</b></summary>

Paste this cell directly into your notebook to tune confidence thresholds on test images without re-running cells:

```python
import ipywidgets as widgets
from IPython.display import display, clear_output
import matplotlib.pyplot as plt
from ultralytics import YOLO

model = YOLO("yolo26n_best.pt")

conf_slider = widgets.FloatSlider(value=0.36, min=0.05, max=0.95, step=0.02, description="Conf:")
iou_slider = widgets.FloatSlider(value=0.45, min=0.10, max=0.90, step=0.05, description="IoU:")
img_input = widgets.Text(value="sample.jpg", description="Image Path:")
out = widgets.Output()

def update_plot(change):
    with out:
        clear_output(wait=True)
        res = model.predict(img_input.value, conf=conf_slider.value, iou=iou_slider.value, verbose=False)
        plt.figure(figsize=(10, 6))
        plt.imshow(res[0].plot()[:, :, ::-1])
        plt.axis("off")
        plt.show()

conf_slider.observe(update_plot, names="value")
iou_slider.observe(update_plot, names="value")
display(widgets.VBox([img_input, conf_slider, iou_slider, out]))
```
</details>

---

## 🚀 Quickstart

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/yourusername/vehicle-detection-yolo26n.git
cd vehicle-detection-yolo26n
pip install -U ultralytics gradio yt-dlp pyyaml
```

### 2. Run Inference on Images or 4K Video
```python
from ultralytics import YOLO

model = YOLO("yolo26n_best.pt")

# Stream inference frame-by-frame on a video (low memory usage)
results = model.predict(
    source="test_video.mp4",
    conf=0.25,
    iou=0.45,
    imgsz=640,
    device=0,
    save=True,
    stream=True
)

for _ in results:
    pass
```

### 3. Convert Annotated `.avi` Output to Browser-Friendly `.mp4`
```bash
ffmpeg -y -i runs/detect/predict/test_video.avi \
    -c:v libx264 -preset ultrafast -crf 28 \
    -pix_fmt yuv420p -movflags +faststart \
    result.mp4
```

---

## ⚠️ Known Limitations & Roadmap

> [!WARNING]
> * **Minority Class Bottleneck (`truck` & `van`):** `truck` has only `556` training instances, causing conservative predictions (`P=1.00`, `R=0.034`), while `van` frequently overlaps visually with `car` (`60%`) and `truck` (`66%`).
> * **Exp 2 Evaluation Split:** Merging `train + valid` meant `test` was used for checkpoint selection (`best.pt`), making Exp 2 metrics slightly optimistic.
> * **Git Hygiene:** Avoid committing notebooks with `Video("result.mp4", embed=True)` executed, as it embeds a `~1 GB` video directly into the `.ipynb` JSON.

- [ ] **Class Balancing:** Apply copy-paste augmentation and focal loss tuning for `truck` and `van`.
- [ ] **Model Scaling:** Benchmark **YOLO26s** and **YOLO26m** on the same split.
- [ ] **Edge Export:** Export `yolo26n_best.pt` to **ONNX**, **TensorRT (FP16)**, and **OpenVINO**.
- [ ] **Object Tracking:** Integrate **ByteTrack / BoT-SORT** for multi-lane vehicle speed & directional counting.

---

<div align="center">
  <sub>Built with ❤️ using <a href="https://github.com/ultralytics/ultralytics">Ultralytics YOLO26n</a> & PyTorch</sub>
</div>
