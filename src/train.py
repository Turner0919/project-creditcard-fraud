"""Train 5 mô hình x 4 cách xử lý mất cân bằng, so sánh trên Validation. KHÔNG đụng đến Test.

Chạy từ thư mục gốc:
    python -m src.train                      # tất cả
    python -m src.train --strategy none      # chỉ một cách xử lý
    python -m src.train --cv                 # thêm 5-fold CV (chậm hơn nhiều)
"""
import argparse
import json
import platform
import time

import joblib
import pandas as pd

from src.data import ROOT, SEED, get_train_val_test_split, load_dataset
from src.evaluate import best_f1_threshold, cross_validation_summary, evaluate
from src.model import build_models, build_pipeline
from src.preprocess import STRATEGIES


def run(strategies=STRATEGIES, cv: bool = False) -> pd.DataFrame:
    df = load_dataset()
    X_train, X_val, _, y_train, y_val, _ = get_train_val_test_split(df)

    models_dir = ROOT / "models"
    results_dir = ROOT / "results"
    models_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    runs, rows = [], []
    for strategy in strategies:
        for name, model in build_models(SEED).items():
            pipeline = build_pipeline(model, strategy, SEED)

            start = time.time()
            pipeline.fit(X_train, y_train)
            seconds = round(time.time() - start, 1)

            val = evaluate(y_val, pipeline.predict_proba(X_val)[:, 1])
            train = evaluate(y_train, pipeline.predict_proba(X_train)[:, 1])
            joblib.dump(pipeline, models_dir / f"{name}_{strategy}.joblib", compress=3)

            entry = {"model": name, "strategy": strategy, "seconds": seconds, "train": train, "val": val}
            if cv:
                entry["cv_train"] = cross_validation_summary(pipeline, X_train, y_train, SEED)
                threshold = best_f1_threshold(pipeline, X_train, y_train, SEED)
                entry["val_tuned_threshold"] = evaluate(y_val, pipeline.predict_proba(X_val)[:, 1], threshold)
            runs.append(entry)

            cm = val["confusion_matrix"]
            row = {
                "model": name,
                "strategy": strategy,
                "precision": val["precision"],
                "recall": val["recall"],
                "f1": val["f1"],
                "pr_auc": val["pr_auc"],
                "train_f1": train["f1"],  # lớn hơn f1 nhiều = overfitting
                "fp": cm["fp"],
                "fn": cm["fn"],
                "seconds": seconds,
            }
            rows.append(row)
            print(
                f"{strategy:7s} {name:14s} P={val['precision']:.3f} R={val['recall']:.3f} "
                f"F1={val['f1']:.3f} PR-AUC={val['pr_auc']:.3f} ({seconds}s)",
                flush=True,
            )

    table = pd.DataFrame(rows)
    # Chạy riêng một cách thì ghi ra file khác, để không đè bảng đầy đủ.
    suffix = "" if len(strategies) == len(STRATEGIES) else "_" + "_".join(strategies)
    report = {"seed": SEED, "python": platform.python_version(), "machine": platform.processor(), "runs": runs}
    (results_dir / f"val_metrics{suffix}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    table.round(4).to_csv(results_dir / f"val_table{suffix}.csv", index=False)
    print(f"Đã ghi results/val_metrics{suffix}.json và results/val_table{suffix}.csv")
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", choices=STRATEGIES)
    parser.add_argument("--cv", action="store_true")
    args = parser.parse_args()
    run([args.strategy] if args.strategy else STRATEGIES, args.cv)


if __name__ == "__main__":
    main()
