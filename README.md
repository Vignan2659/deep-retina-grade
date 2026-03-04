# Deep Retina Grade

### AI-Powered Diabetic Retinopathy Grading with Explainable AI

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Description

Deep Retina Grade is a deep learning-based system for automated grading of **Diabetic Retinopathy (DR)** from retinal fundus images. The system classifies fundus images into five severity grades (No DR, Mild, Moderate, Severe, Proliferative) using an EfficientNet-B0 backbone with clinical-grade preprocessing. It incorporates **Explainable AI (XAI)** methods (Grad-CAM, Integrated Gradients, LIME) so that predictions are interpretable, and includes **fairness auditing** across skin pigmentation groups and **uncertainty estimation** via Monte Carlo Dropout to flag borderline cases for human review.

---

## Features

- **5-Class DR Grading** using EfficientNet-B0 (transfer learning from ImageNet)
- **Ben Graham + CLAHE Preprocessing** for age/ethnicity-invariant image normalization
- **Triple XAI Pipeline**: Grad-CAM, Integrated Gradients, and LIME explanations
- **Monte Carlo Dropout** for prediction uncertainty estimation
- **Test-Time Augmentation (TTA)** for improved inference stability
- **Fairness Audit** stratified by skin pigmentation (passes 80% rule)
- **Safety Decision Flags**: OK / REVIEW / RETAKE / OOD per prediction
- **FastAPI REST API** with interactive Swagger documentation
- **React Frontend** (Vite + TailwindCSS) for image upload and visualization
- **Docker Compose** deployment for backend + frontend
- **PDF Clinical Report** generation per patient scan

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Deep Learning | PyTorch, timm (EfficientNet-B0) |
| Preprocessing | OpenCV, Albumentations, PIL |
| Explainability | Captum, LIME, Grad-CAM |
| API Backend | FastAPI, Uvicorn |
| Frontend | React, Vite, TailwindCSS |
| Deployment | Docker, Docker Compose, Nginx |
| Data & Metrics | NumPy, Pandas, scikit-learn, SciPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Testing | pytest, httpx |

---

## Project Architecture / Workflow

`
Fundus Image
     |
     v
+---------------------+
| Preprocessing        |
| (Ben Graham + CLAHE) |
+---------------------+
     |
     v
+---------------------+
| EfficientNet-B0      |
| Classification       |
+---------------------+
     |
     +--------+--------+-----------+
     |        |        |           |
     v        v        v           v
  Grade    GradCAM   MC Dropout  Quality
  (0-4)   + IG +    Uncertainty  Check
           LIME
     |        |        |           |
     v        v        v           v
+------------------------------------------+
| Safety Decision Engine                    |
| (OK / REVIEW / RETAKE / OOD)             |
+------------------------------------------+
     |
     v
+------------------------------------------+
| FastAPI Backend  <-->  React Frontend     |
| PDF Report Generation                    |
+------------------------------------------+
`

**Data Flow:**
1. Fundus image is uploaded via API or frontend
2. Image is preprocessed (cropping, Ben Graham normalization, CLAHE)
3. EfficientNet-B0 produces class logits for grades 0-4
4. XAI modules generate visual explanations (heatmaps)
5. MC Dropout estimates prediction uncertainty
6. Safety engine assigns a decision flag (OK/REVIEW/RETAKE/OOD)
7. Results returned as JSON or rendered in the React UI

---

## Installation & Setup

### Prerequisites
- Python 3.10+
- pip
- (Optional) Docker & Docker Compose

### Local Setup

`ash
# Clone the repository
git clone https://github.com/Vignan2659/deep-retina-grade.git
cd deep-retina-grade

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (macOS/Linux)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Setup environment config
python setup_env.py
`

### Docker Setup

`ash
docker-compose up --build
# Backend: http://localhost:8000
# Frontend: http://localhost:5173
`

---

## How to Run

### 1. Start the API Server

`ash
cd app
uvicorn main:app --reload --port 8000
`

API documentation is available at `http://localhost:8000/docs`

### 2. Run Inference (Python)

`python
import torch
from src.models.efficientnet import RetinaModel
from src.preprocessing.preprocess import preprocess_image

model = RetinaModel(num_classes=5, pretrained=False)
checkpoint = torch.load("models/efficientnet_b0_combined.pth", map_location="cpu")
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

image = preprocess_image("path/to/fundus_image.jpg", size=224)
image_tensor = torch.from_numpy(image).unsqueeze(0).permute(0, 3, 1, 2).float()

with torch.no_grad():
    logits = model(image_tensor)
    grade = logits.argmax(dim=1).item()

grade_names = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
print(f"Predicted: {grade_names[grade]}")
`

### 3. Run Tests

`ash
pytest tests/ -v
`

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/predict` | POST | Grade prediction with safety flags |
| `/predict-with-tta` | POST | TTA-enhanced prediction |
| `/predict-with-uncertainty` | POST | Prediction + MC Dropout uncertainty |
| `/explain` | POST | Grad-CAM visual explanation |
| `/predict-ensemble` | POST | Multi-model ensemble prediction |
| `/generate-report` | POST | Generate PDF clinical report |
| `/health` | GET | Health check |
| `/metrics` | GET | Model performance metrics |

---

## Sample Output / Results

### Internal Validation (APTOS Test Set - 605 samples)

| Metric | Value |
|--------|-------|
| Quadratic Weighted Kappa | 0.864 |
| Overall Accuracy | 79.8% |
| Severe DR Recall | 77.8% |

### External Validation (IDRiD - 516 samples)

| Metric | Value |
|--------|-------|
| QWK | 0.490 |
| Accuracy | 45.5% |

> **Note:** Performance drops on external data due to domain shift (different camera equipment and demographics). See `docs/GENERALIZATION.md` for analysis.

### Fairness Audit (80% Rule)

| Group | Accuracy | QWK |
|-------|----------|-----|
| Light | 72.8% | 0.830 |
| Medium | 60.8% | 0.792 |
| Dark | 61.5% | 0.800 |

Status: **PASS** (ratio > 0.8 for all metrics)

### Artifacts

The `artifacts/` folder contains generated visualizations including confusion matrices, Grad-CAM heatmaps, training curves, fairness reports, and preprocessing proof images.

---

## Repository Structure

`
deep-retina-grade/
|-- src/                        # Core source code
|   |-- models/                 # EfficientNet-B0 model and ensemble logic
|   |-- preprocessing/          # Ben Graham + CLAHE preprocessing pipeline
|   |-- training/               # Loss functions, augmentations, TTA, calibration
|   |-- xai/                    # Grad-CAM, Integrated Gradients, LIME
|   |-- uncertainty/            # Monte Carlo Dropout
|   |-- fairness/               # Bias auditing module
|   |-- reporting/              # PDF report generation
|   +-- utils/                  # Utility functions
|
|-- app/                        # API and frontend
|   |-- main.py                 # FastAPI application with all endpoints
|   |-- middleware.py            # Rate limiting, logging, security headers
|   +-- frontend/               # React + Vite + TailwindCSS frontend
|
|-- notebooks/                  # Jupyter notebooks for exploration
|   |-- 01_data_preparation     # Dataset loading and splitting
|   |-- 02_preprocessing        # Preprocessing pipeline development
|   |-- 03_model_training       # Model training experiments
|   |-- 04_evaluation_gradcam   # Evaluation and Grad-CAM visualization
|   |-- 05_xai_advanced         # Advanced XAI (IG + LIME)
|   |-- 06_fairness_audit       # Fairness analysis
|   +-- 07_external_validation  # Cross-dataset validation
|
|-- scripts/                    # Standalone training and evaluation scripts
|-- splits/                     # Train/val/test CSV splits
|-- results/                    # Evaluation metrics (JSON)
|-- artifacts/                  # Generated plots and model metadata
|-- models/                     # Trained model weights (not committed)
|-- tests/                      # pytest test suite
|-- docs/                       # Project documentation
|-- docker-compose.yml          # Multi-service Docker deployment
|-- Dockerfile                  # Backend container definition
|-- requirements.txt            # Python dependencies
+-- ARCHITECTURE.md             # Technical architecture document
`

---

## Limitations

- **Domain Shift:** Performance drops significantly on external datasets (QWK 0.87 -> 0.49 on IDRiD). Fine-tuning is required for new populations.
- **Grade 3 Recall:** Severe DR recall is lower than ideal due to adjacent-class confusion with Moderate DR.
- **Single Dataset Training:** Primarily trained on APTOS 2019 (Kaggle) data.
- **Compute Constraints:** Trained on consumer hardware; production use would benefit from larger models and higher resolution.

---

## Contributors

- **Vignan Karthikeya** - [GitHub](https://github.com/Vignan2659)
- **Contributor 2** - Project collaborator

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- **APTOS 2019 Blindness Detection Challenge** (Kaggle) - Primary training dataset
- **IDRiD Dataset** - External validation dataset
- **PyTorch**, **timm**, **FastAPI**, **Captum**, **LIME** - Core libraries
- Ben Graham's preprocessing technique for fundus images
