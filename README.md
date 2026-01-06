# OncoInsight - Explainable AI for Breast Cancer Prediction

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)
![SHAP](https://img.shields.io/badge/SHAP-DeepExplainer-purple.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**AI-powered breast cancer diagnosis with explainable predictions using SHAP and Integrated Gradients**

[Features](#-features) • [Installation](#-installation) • [Usage](#-usage) • [API Reference](#-api-reference) • [Architecture](#-architecture)

</div>

---

## 📋 Overview

OncoInsight is a production-ready explainable AI (XAI) application that predicts breast cancer malignancy based on tumor characteristics. Unlike black-box models, OncoInsight provides **transparent explanations** for each prediction using:

- **SHAP (SHapley Additive exPlanations)** - DeepExplainer for neural networks
- **Integrated Gradients** - Path-based attribution method

Users can **toggle between both methods** in real-time to compare feature attributions.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🔬 **Neural Network Model** | Keras-based classifier trained on Wisconsin Breast Cancer dataset |
| 🧠 **Dual XAI Methods** | SHAP DeepExplainer + Integrated Gradients with live toggle |
| ⚡ **FastAPI Backend** | High-performance REST API with automatic documentation |
| 🎨 **Professional UI** | Production-grade frontend with IBM Plex typography |
| 🔄 **Method Toggle** | Switch between SHAP and IG explanations instantly |
| 📊 **Feature Attribution** | Visual ranking of top contributing factors |
| 🔒 **CORS Enabled** | Ready for cross-origin frontend deployment |

---

## 📁 Project Structure

```
Breast Cancer ExAI/
│
├── 📊 Data & Model
│   ├── breast_cancer.csv              # Original Wisconsin dataset (569 samples)
│   ├── breast_cancer_model.keras      # Trained Keras neural network
│   ├── scaler.pkl                     # StandardScaler for feature normalization
│   └── data.pkl                       # Preprocessed train/test splits + feature names
│
├── 🔧 Backend
│   ├── app.py                         # FastAPI application with REST endpoints
│   └── xai_engine.py                  # XAI engine (SHAP + Integrated Gradients)
│
├── 🎨 Frontend
│   └── index.html                     # Production UI with SHAP/IG toggle
│
├── 📓 Notebooks
│   └── notebooks/
│       ├── breast_cancer.ipynb        # Model training notebook
│       └── explaining_part.ipynb      # XAI experimentation notebook
│
└── 📖 Documentation
    └── README.md                      # This file
```

---

## 🔧 Installation

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Step 1: Navigate to Project

```bash
cd "Breast Cancer ExAI"
```

### Step 2: Install Dependencies

```bash
pip install tensorflow keras shap fastapi uvicorn scikit-learn numpy joblib
```

### Dependency Table

| Package | Version | Purpose |
|---------|---------|---------|
| `tensorflow` | ≥2.10 | Deep learning framework |
| `keras` | ≥2.10 | Neural network API |
| `shap` | ≥0.42 | SHAP explanations |
| `fastapi` | ≥0.100 | REST API framework |
| `uvicorn` | ≥0.20 | ASGI server |
| `scikit-learn` | ≥1.0 | Data preprocessing |
| `numpy` | ≥1.21 | Numerical operations |
| `joblib` | ≥1.0 | Model serialization |

### Optional: Create requirements.txt

```txt
tensorflow>=2.10
keras>=2.10
shap>=0.42
fastapi>=0.100
uvicorn>=0.20
scikit-learn>=1.0
numpy>=1.21
joblib>=1.0
```

---

## 🚀 Usage

### Starting the Backend

```bash
python -m uvicorn app:app --reload
```

The API will be available at: `http://localhost:8000`

### Opening the Frontend

Open `index.html` in your browser (double-click or use Live Server).

### Quick Start

1. Click **"Load Sample"** to populate with test data
2. Click **"Run Analysis"** to get prediction
3. View diagnosis and feature explanations
4. **Toggle between SHAP and Integrated Gradients** using the buttons

---

## 📡 API Reference

### Base URL
```
http://localhost:8000
```

### Endpoints

#### `GET /` — Health Check

```json
{
  "status": "healthy",
  "message": "Breast Cancer XAI API is running"
}
```

#### `GET /features` — Feature Names

```json
{
  "features": ["concave_points_worst", "concave_points_mean", ...],
  "count": 12
}
```

#### `POST /predict` — Prediction with Dual Explanations

**Request:**
```json
{
  "features": [-0.216, -0.826, -0.512, -0.367, -0.498, -0.234, -0.357, -0.292, -0.868, -0.397, -0.487, -0.479]
}
```

**Response:**
```json
{
  "prediction": 0.0823,
  "diagnosis": "Benign",
  "confidence": 0.9177,
  "shap_features": [
    {"feature": "area_worst", "importance": -0.1006, "direction": "decreases risk"},
    {"feature": "concavity_mean", "importance": -0.0939, "direction": "decreases risk"},
    {"feature": "radius_worst", "importance": -0.0930, "direction": "decreases risk"}
  ],
  "ig_features": [
    {"feature": "concavity_mean", "importance": -0.0812, "direction": "decreases risk"},
    {"feature": "area_worst", "importance": -0.0756, "direction": "decreases risk"},
    {"feature": "concave_points_mean", "importance": -0.0698, "direction": "decreases risk"}
  ]
}
```

#### `POST /explain` — Detailed Explanation (All Values)

Returns complete SHAP and IG values for all 12 features.

---

## 🏗 Architecture

### Data Flow

```
┌──────────────┐     ┌──────────────┐     ┌────────────────┐     ┌──────────┐
│   Frontend   │────▶│   FastAPI    │────▶│   XAI Engine   │────▶│  Keras   │
│  (HTML/JS)   │◀────│   (app.py)   │◀────│ (xai_engine.py)│◀────│  Model   │
└──────────────┘     └──────────────┘     └────────────────┘     └──────────┘
       │                    │                     │
       │                    │                     ├── SHAP Values
       │                    │                     └── IG Values
       │                    │
       └────────────────────┴── JSON Response (both methods)
```

### XAI Engine Components

| Component | Description |
|-----------|-------------|
| `BreastCancerExplainer` | Main class for model + XAI |
| `explain_prediction()` | Computes SHAP + IG values |
| `explain_prediction_api()` | Returns API-friendly format |
| `integrated_gradients()` | Path integral calculation |

---

## 📊 Model Information

| Attribute | Value |
|-----------|-------|
| Dataset | Wisconsin Breast Cancer (569 samples) |
| Selected Features | 12 (from original 30) |
| Architecture | Dense Neural Network |
| Framework | TensorFlow/Keras |
| Accuracy | ~97% on test set |

### Features Used

1. `concave_points_worst` / `concave_points_mean`
2. `perimeter_worst` / `perimeter_mean`
3. `radius_worst` / `radius_mean`
4. `area_worst` / `area_mean`
5. `concavity_worst` / `concavity_mean`
6. `compactness_worst` / `compactness_mean`

---

## 🧪 XAI Methods

| Method | Type | Description |
|--------|------|-------------|
| **SHAP DeepExplainer** | Gradient-based | Uses background samples to compute Shapley values |
| **Integrated Gradients** | Path integral | Attributes by integrating gradients from baseline to input |

Both methods show **~85% agreement** on top features, validating explanation reliability.

---

## ⚠️ Disclaimer

> **For Research Purposes Only**
> 
> This application is for educational and research purposes. It should NOT substitute professional medical diagnosis. Always consult a qualified healthcare professional.

---

## 📄 License

MIT License - Feel free to use, modify, and distribute.

---

<div align="center">

**Built with ❤️ using TensorFlow, SHAP, and FastAPI**

</div>
