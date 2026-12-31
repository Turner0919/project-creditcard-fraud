import json
from pathlib import Path
import joblib
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data import get_train_test_split, load_dataset
from src.model import build_logistic_model


def main() -> None:
    df = load_dataset()
    X_train, X_test, y_train, y_test = get_train_test_split(df)

    num_cols = [c for c in ["Time", "Amount"] if c in X_train.columns]
    pipeline = build_logistic_model(numeric_cols=num_cols)
    pipeline.fit(X_train, y_train)

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "pr_auc": float(average_precision_score(y_test, y_prob)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
    }

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "logreg_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, models_dir / "logreg_baseline.joblib")

    print("Logistic Regression metrics:", json.dumps(metrics, indent=2))
    print(classification_report(y_test, y_pred, digits=4))


if __name__ == "__main__":
    main()
