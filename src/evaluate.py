import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

CV_METRICS = {
    # zero_division=0: nếu mô hình không đoán ca gian lận nào thì Precision tính là 0.
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
    "average_precision": "average_precision",
    "roc_auc": "roc_auc",
}


def evaluate(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Tính các chỉ số từ xác suất gian lận và một threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),  # chỉ để tham khảo
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _folds(seed: int) -> StratifiedKFold:
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)


def cross_validation_summary(model, X, y, seed: int = 42) -> dict:
    """5-fold CV trên Train: mean và std của từng chỉ số, ở threshold 0.5."""
    scores = cross_validate(model, X, y, cv=_folds(seed), scoring=CV_METRICS)
    return {
        name: {
            "mean": float(scores[f"test_{name}"].mean()),
            "std": float(scores[f"test_{name}"].std()),
        }
        for name in CV_METRICS
    }


def best_f1_threshold(model, X, y, seed: int = 42) -> float:
    """Chọn threshold cho F1 cao nhất, chỉ dùng Train (dự đoán out-of-fold)."""
    y_prob = cross_val_predict(model, X, y, cv=_folds(seed), method="predict_proba")[:, 1]
    return threshold_for_f1(y, y_prob)


def threshold_for_f1(y_true, y_prob) -> float:
    """Threshold cho F1 cao nhất trên đúng các dự đoán được đưa vào."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])  # điểm cuối không có threshold
