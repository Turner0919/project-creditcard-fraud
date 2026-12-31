"""Tìm tham số và tỷ lệ hybrid bằng 5-fold CV. CHỈ dùng Train, không đụng Validation và Test.

Chạy từ thư mục gốc (lâu, khoảng nửa giờ trở lên):  python -m src.tune

Chọn cấu hình theo PR-AUC vì chỉ số này không phụ thuộc threshold; threshold chỉnh sau.
Không thử undersampling và SMOTE 1:1: CV mốc cho thấy chúng không tốt hơn mà SMOTE rất chậm.
"""
import json
import time

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.data import ROOT, SEED, get_train_val_test_split, load_dataset
from src.evaluate import CV_METRICS
from src.model import build_models, build_pipeline

# (cách xử lý, tỷ lệ gian lận trong Train). Bài báo thấy tốt nhất quanh 1% đến 2,5%.
SAMPLINGS = [("none", None), ("hybrid", 0.01), ("hybrid", 0.02), ("hybrid", 0.05)]

GRIDS = {
    "logreg": {"C": [0.01, 0.1, 1, 10]},
    "decision_tree": {"max_depth": [3, 5, 7, 10], "min_samples_leaf": [1, 10, 50]},
    "random_forest": {"max_depth": [None, 12], "min_samples_leaf": [1, 3]},
    "xgboost": {"n_estimators": [200, 500], "max_depth": [3, 6], "learning_rate": [0.05, 0.1]},
    "lightgbm": {"n_estimators": [200, 500], "num_leaves": [15, 31], "learning_rate": [0.01, 0.05]},
}


def main() -> None:
    X_train, _, _, y_train, _, _ = get_train_val_test_split(load_dataset())
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results_dir = ROOT / "results"
    rows = []

    for name, grid in GRIDS.items():
        for strategy, ratio in SAMPLINGS:
            model = build_models(SEED)[name]
            if "n_jobs" in model.get_params() and name != "logreg":
                model.set_params(n_jobs=1)  # song song ở GridSearchCV, không song song hai lần
            pipeline = build_pipeline(model, strategy, SEED, ratio or 0.02)

            start = time.time()
            search = GridSearchCV(
                pipeline,
                {f"model__{key}": values for key, values in grid.items()},
                scoring=CV_METRICS,
                cv=cv,
                refit=False,
                n_jobs=8,
            )
            search.fit(X_train, y_train)
            found = search.cv_results_

            for i, params in enumerate(found["params"]):
                row = {
                    "model": name,
                    "strategy": strategy,
                    "ratio": ratio,
                    "params": {key.removeprefix("model__"): value for key, value in params.items()},
                }
                for metric, key in [("pr_auc", "average_precision"), ("f1", "f1"), ("recall", "recall"), ("precision", "precision")]:
                    row[f"{metric}_mean"] = round(float(found[f"mean_test_{key}"][i]), 4)
                    row[f"{metric}_std"] = round(float(found[f"std_test_{key}"][i]), 4)
                rows.append(row)

            # Ghi sau mỗi bước để dừng giữa chừng vẫn còn kết quả.
            table = pd.DataFrame(rows)
            table.assign(params=table.params.map(json.dumps)).to_csv(results_dir / "tune_results.csv", index=False)
            best = max((r for r in rows if r["model"] == name), key=lambda r: r["pr_auc_mean"])
            print(
                f"{name:14s} {strategy:6s} {ratio or '':<5} xong {time.time() - start:6.0f}s | "
                f"tốt nhất: PR-AUC={best['pr_auc_mean']:.3f} F1={best['f1_mean']:.3f}",
                flush=True,
            )

    best_params = {
        name: max((r for r in rows if r["model"] == name), key=lambda r: r["pr_auc_mean"]) for name in GRIDS
    }
    (results_dir / "best_params.json").write_text(json.dumps(best_params, indent=2), encoding="utf-8")
    print("Đã ghi results/tune_results.csv và results/best_params.json")


if __name__ == "__main__":
    main()
