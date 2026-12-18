# Student Performance Analysis & Prediction System

Winter Internship AI/ML Project built with Python, Scikit-learn, Pandas, Plotly, and Streamlit.

## Project Overview

This application analyzes student academic, behavioral, and demographic factors to uncover key drivers of exam performance and predicts final exam scores (`0–100`) alongside performance tiers (`At Risk`, `Average`, `Good`, `Excellent`).

### Key Features
- **Exploratory Data Analysis (EDA):** Interactive distributions, correlation heatmap, trend inspection, and demographic breakdowns across 1,200 student records.
- **Leakage-Free ML Pipeline:** Train/test split prior to imputation, ordinal/one-hot encoding, and standard scaling inside Scikit-learn `ColumnTransformer` pipelines.
- **Multi-Model Benchmarking:** Compares Naive Baseline, Linear Regression, Ridge Regression, Random Forest, and Gradient Boosting using 5-fold cross-validation and held-out test metrics with 95% bootstrap confidence intervals.
- **Diagnostics & Fairness Checks:** Actual vs. Predicted scatter, residual analysis, permutation feature importance, and subgroup error analysis.
- **Live & Batch Predictions:** Interactive score predictor with what-if simulation and actionable study recommendations, plus batch CSV upload/export.

## Repository Contents

| File | Description |
| :--- | :--- |
| `app.py` | Main Streamlit web application |
| `train_model.py` | ML preprocessing, cross-validation, evaluation, and model export script |
| `generate_dataset.py` | Reproducible dataset generation script |
| `student_performance_dataset.csv` | Student performance dataset (1,200 records) |
| `requirements.txt` | Required Python libraries |
| `Student_Performance_Project_Report.pdf` | Project report PDF with overview and live UI screenshots |

## Setup & Usage

```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install -r requirements.txt

# 3. Generate dataset & train ML model (already pre-generated, re-runnable anytime)
python generate_dataset.py
python train_model.py

# 4. Launch Streamlit application
streamlit run app.py
```
