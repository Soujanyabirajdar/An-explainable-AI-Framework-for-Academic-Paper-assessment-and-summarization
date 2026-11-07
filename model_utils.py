"""
model_utils.py
---------------
Shared training routine: fit a RandomForestRegressor + SHAP TreeExplainer
on a (X, y) dataset and persist both to disk. Used identically by
train_model.py (research papers) and train_subjective_model.py (subjective
answer grading) so both assessment types get the exact same explainability
guarantees from one tested code path.
"""

import joblib
import shap
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score


def train_and_save_model(X, y, feature_names, model_path: Path, explainer_path: Path,
                          n_estimators: int = 300, max_depth: int = 10, min_samples_leaf: int = 4):
    model_path.parent.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_leaf=min_samples_leaf, random_state=42, n_jobs=-1,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"Validation MAE: {mae:.2f}  |  R^2: {r2:.3f}")

    explainer = shap.TreeExplainer(model)

    joblib.dump({"model": model, "feature_names": feature_names}, model_path)
    joblib.dump(explainer, explainer_path)
    print(f"Saved model to {model_path}")
    print(f"Saved SHAP explainer to {explainer_path}")

    return model, explainer, {"mae": mae, "r2": r2}
