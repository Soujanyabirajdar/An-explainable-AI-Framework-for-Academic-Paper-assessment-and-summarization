"""
train_model.py
---------------
Trains the paper-quality RandomForestRegressor on the synthetic dataset
and persists the model + a fitted SHAP TreeExplainer to disk.

Run this once (`python train_model.py`) before starting the Streamlit app.
To retrain on a real labeled dataset later: replace the call to
`generate_synthetic_dataset()` with a loader that returns
(X: DataFrame[FEATURE_NAMES], y: Series) built from real papers, and rerun
this script -- nothing else in the app needs to change.
"""

from pathlib import Path

from synthetic_data import generate_synthetic_dataset
from feature_extractor import FEATURE_NAMES
from model_utils import train_and_save_model

MODEL_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "rf_quality_model.joblib"
EXPLAINER_PATH = MODEL_DIR / "shap_explainer.joblib"


def train_and_save():
    X, y = generate_synthetic_dataset(n=4000)
    train_and_save_model(X, y, FEATURE_NAMES, MODEL_PATH, EXPLAINER_PATH)


if __name__ == "__main__":
    train_and_save()
