# 🏦 Bank Customer Churn Predictor

A machine learning application that predicts whether a bank customer is likely to leave (churn) based on their demographic and financial profile.

## 📊 Project Highlights
- **Model:** LightGBM Classifier (Optimized via Hyperparameter Tuning)
- **Performance:** ~0.86 ROC-AUC Score
- **Techniques:** SMOTE for class imbalance and Scikit-learn Pipelines for robust preprocessing.
- **Tracking:** MLflow integration for logging model parameters and metrics.

## 📁 Project Structure
```text
.
├── data/               # Raw dataset (Churn_Modelling.csv)
├── 01_EDA.ipynb        # Exploratory Data Analysis
├── 02_Experiment.ipynb # Model tuning and selection
├── app.py              # Streamlit Web Interface
├── train.py            # Unified production training script
├── churn_model.pkl     # Final serialized model pipeline
├── pyproject.toml      # UV dependency configuration
└── requirements.txt    # Standard dependency list
```

## Getting Started

This project uses **uv** for fast, reliable Python package management.

### 1. Setup & Installation
Clone the repository and synchronize the virtual environment:
```bash
uv sync
```

### 2. Train the Model
Run the training script to process data, log to MLflow, and generate the model artifact:
```bash
uv run python train.py
```

### 3. Launch the Web App
Start the Streamlit dashboard to perform real-time predictions:
```bash
uv run streamlit run app.py
```

## 🛠 Tech Stack

Environment: uv

Modeling: Scikit-Learn, LightGBM, Imbalanced-Learn (SMOTE)

Tracking: MLflow

Web UI: Streamlit

## 📝 License
Educational project. Dataset sourced from public banking records.