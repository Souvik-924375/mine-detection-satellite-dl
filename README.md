# 🛰️ Mine & Tailings Dam Detection Using Deep Learning on Satellite Imagery

<p align="center">
  <img src="https://img.shields.io/badge/Domain-Mining%20Engineering-brown?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Framework-TensorFlow%202-orange?style=for-the-badge&logo=tensorflow"/>
  <img src="https://img.shields.io/badge/Data-Sentinel--2%20Satellite-blue?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Platform-Google%20Colab-yellow?style=for-the-badge&logo=googlecolab"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

> **Automated country-wide detection of unregistered surface mines and high-risk tailings dams using Fully Convolutional Neural Networks on multispectral Sentinel-2 satellite imagery.**

---

## 👤 Author

**Souvik Adikari**  
Mining Engineering, Part III  
Indian Institute of Technology (BHU), Varanasi

---

## 🎯 Problem Statement

Illegal and unregistered mining operations, along with poorly maintained tailings dams, pose critical environmental and safety risks — particularly in resource-rich developing regions. Manual satellite image inspection is infeasible at national scale. This project demonstrates that freely available satellite imagery, cloud computing, and deep learning can be combined to detect these hazards automatically, at country-wide scale, with high accuracy.

**The pipeline is capable of identifying surface mines and tailings dams operating without official registration — a direct, real-world application of deep learning to mining safety and environmental compliance.**

---

## 📁 Repository Structure

```
mining-discovery-with-deep-learning/
│
├── loadSentinelDams.ipynb        # Step 1: Acquire Sentinel-2 image patches via Google Earth Engine
├── minetailingsdams.ipynb        # Step 2: Train FCN models + run large-area mine/dam discovery
└── README.md
```

---

## 🏗️ Architecture & Methodology

The pipeline is divided into two stages:

### Stage 1 — Data Acquisition (`loadSentinelDams.ipynb`)
- Authenticates with **Google Earth Engine (GEE)** to access the **Sentinel-2** multispectral satellite collection
- Applies cloud masking via the `maskS2clouds` function (using QA60 band bitmask)
- Builds a cloud-free **median composite** over a user-defined time window (e.g., 2018–2020)
- Extracts **12-band image patches** (B1–B12) centred on GPS coordinates from government CSV databases
- Exports GeoTIFF patches directly to Google Drive for training

### Stage 2 — Modelling & Discovery (`minetailingsdams.ipynb`)

Two CNN models are trained in sequence:

#### Model 1 — Discovery FCN (Mine/Dam vs. Non-Mine Classification)
A **Fully Convolutional Network (FCN)** designed to scan large GeoTIFF tiles and output a spatial probability map:

```
Input (None × None × 12 bands)
  → Conv2D(32, 3×3, ReLU) → MaxPool(3×3)
  → Conv2D(64, 3×3, ReLU) → MaxPool(3×3)
  → Conv2D(64, 3×3, ReLU) → MaxPool(3×3)
  → Conv2D(64, kx×ky, ReLU)   ← adaptive kernel
  → Dropout(0.5)
  → Conv2D(n_classes, 1×1, Softmax)    ← pixel-wise classification
```

Because the model is **fully convolutional** (no dense layers), it can be applied to arbitrarily large satellite images at inference time — the input tile is processed in sliced patches to fit GPU memory.

#### Model 2 — Ore Type Classifier (Environmental Impact Assessment)
A standard CNN that classifies mine type from a small 21×21 patch centred on each detected mine location:

```
Input (21 × 21 × 12) → Conv2D(32) → MaxPool → Conv2D(64) → MaxPool
  → Flatten → Dense(1024, ReLU) → Dropout(0.5) → Dense(n_classes, Softmax)
```

#### Training Pipeline
- **Balanced sampling** across classes (equal images per folder)
- **Band-wise z-score normalisation** (mean and std saved for inference reuse)
- **K-Fold cross-validation** with per-fold confusion matrices and F1 scores
- **Model checkpointing** with selection of best-performing fold
- All results saved as `.npz` arrays and accuracy curves as `.pdf`

#### Inference & Output
- Applies the FCN with a **60% probability threshold** to accept positive detections
- Converts pixel positions to real-world GPS coordinates via `rasterio`
- Exports results as:
  - **CSV** (lon, lat, confidence, ore type) per image and aggregated
  - **KML** files (directly openable in Google Earth for visual inspection)

---

## ⚙️ Setup & Usage

### Prerequisites

| Requirement | Details |
|---|---|
| Google Account | For Google Colab + Google Earth Engine |
| GEE Access | Sign up free at [earthengine.google.com](https://earthengine.google.com/) |
| Google Drive | ~5–10 GB free space for image patches and models |
| GPU Runtime | Enable via `Runtime → Change runtime type → GPU` in Colab |

### Step-by-step

**1. Acquire Image Patches**

Open `loadSentinelDams.ipynb` in Google Colab:
- Run `ee.Authenticate()` and mount your Google Drive
- Set the `filterDate` range and `CLOUDY_PIXEL_PERCENTAGE` threshold
- Point the script to a CSV of mine/dam coordinates (lat, lon)
- The script exports georeferenced 201×201 GeoTIFF patches to your Drive

**2. Organise Training Data**

On your Google Drive, create the folder structure:
```
DataForTailingDamDetection/
  Data/
    SentinelMinesDams/
      mine/         ← place mine image patches here
      dam/          ← place tailings dam patches here
      none/         ← place non-mine background patches here
    SentinelOreType/
      type_A/
      type_B/
  Experiments/
  Results/
```

**3. Train & Discover**

Open `minetailingsdams.ipynb` in Google Colab:
- Mount Drive and configure `experiment_name` and paths in Cell 6
- Run Cell 9 to define all model and utility functions
- Run Cell 11 to enter the interactive training workflow:
  - Choose to train or load a saved model
  - Select 80/20 split, full training, or K-Fold cross-validation
  - Drop large-area GeoTIFF tiles into the `predict/` folder
  - Results (CSV + KML) are saved to `Results/`

---

## 📊 Project Highlights

| Metric | Value |
|---|---|
| Satellite Data | Sentinel-2, 12 spectral bands, 10m/pixel resolution |
| Image Patch Size | 201×201 pixels (discovery) / 21×21 pixels (ore type) |
| Detection Threshold | 60% softmax confidence |
| Output Format | GPS coordinates + KML (Google Earth compatible) + CSV |
| Cost | **$0** — 100% free tools (GEE + Colab + open-source libraries) |

---

## 🧰 Tech Stack

| Component | Technology |
|---|---|
| Satellite Data | Sentinel-2 via Google Earth Engine |
| Deep Learning | TensorFlow 2 / Keras |
| Geospatial I/O | GDAL, Rasterio, GeoPandas |
| Output | SimpleKML (Google Earth), NumPy `.npz`, CSV |
| Compute | Google Colab (free GPU) |
| Evaluation | scikit-learn (F1, confusion matrix, K-Fold) |

---

## 🌍 Domain Relevance — Why This Matters for Mining Engineering

This project sits at the intersection of:
- **Remote Sensing** — standard tool in modern mine planning and environmental monitoring
- **Tailings Dam Safety** — dam failures (e.g., Brumadinho 2019, Mariana 2015) are among the most catastrophic mining disasters; automated monitoring is an active research frontier
- **Illegal Mining Detection** — artisanal illegal mining causes severe environmental degradation; scalable satellite-based detection is a pressing global problem
- **Environmental Compliance** — regulators increasingly require satellite-based monitoring of mine footprints and waste storage facilities

---

## 🔗 Links

- 🌐 [Google Earth Engine](https://earthengine.google.com/)
- 🛰️ [Sentinel-2 Data (ESA)](https://sentinel.esa.int/web/sentinel/missions/sentinel-2)
- 💻 [Run on Google Colab](https://colab.research.google.com/)

---

<p align="center"><i>Built with ☁️ free compute, 🛰️ open satellite data, and 🧠 deep learning — zero cost, real-world impact.</i></p># mine-detection-satellite-dl
