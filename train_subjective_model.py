"""
train_subjective_model.py
---------------------------
Trains the RandomForestRegressor used to grade subjective/descriptive
student answers, and saves it alongside its SHAP explainer.

Run once (`python train_subjective_model.py`) before using subjective
grading in the app. To retrain on real teacher-graded answers later,
swap `generate_subjective_dataset()` for a real data loader.
"""

from pathlib import Path

from subjective_synthetic import generate_subjective_dataset
from subjective_features import FEATURE_NAMES
from model_utils import train_and_save_model

MODEL_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "subjective_quality_model.joblib"
EXPLAINER_PATH = MODEL_DIR / "subjective_shap_explainer.joblib"


def train_and_save():
    X, y = generate_subjective_dataset(n=4000)
    train_and_save_model(X, y, FEATURE_NAMES, MODEL_PATH, EXPLAINER_PATH,
                          n_estimators=250, max_depth=8, min_samples_leaf=5)


if __name__ == "__main__":
    train_and_save()
