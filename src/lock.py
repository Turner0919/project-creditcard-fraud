"""Bước 5a: chốt ngưỡng và mô hình cuối, đo tốc độ. KHÔNG đụng đến Test.

Chạy từ thư mục gốc, nên đóng bớt ứng dụng để số đo tốc độ đỡ nhiễu:
    python -m src.lock

- Tham số và cách cân bằng lớp lấy từ results/best_params.json (bước 4).
- Ngưỡng: mỗi cách chia 5 fold trên Train cho một ngưỡng F1 tốt nhất, lấy trung vị của 3 cách chia.
- Mô hình cuối: LightGBM, vì train và dự đoán nhanh hơn Random Forest, F1 trên CV và Validation ngang nhau.
- Mô hình cuối chỉ train trên Train. Validation chỉ để xem lại, không dùng để đổi gì.

Ghi ra: results/final_config.json (những gì đã chốt), results/final_val.csv, results/speed.csv
và models/final_<tên>.joblib (mô hình kèm ngưỡng, dùng cho final_test.py và demo).
"""
import json
import os
import platform
import time

import imblearn
import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
import xgboost

from src.data import ROOT, SEED, get_train_val_test_split, load_dataset
from src.evaluate import best_f1_threshold, evaluate
from src.model import build_models, build_pipeline

FINAL_MODEL = "lightgbm"
THRESHOLD_SEEDS = [42, 43, 44]
REPEATS = 5  # số lần đo tốc độ
SINGLE_ROWS = 20  # số giao dịch chấm lẻ từng cái ở mỗi lần đo


def make_pipeline(name: str, config: dict):
    model = build_models(SEED)[name].set_params(**config["params"])
    return build_pipeline(model, config["strategy"], SEED, config["ratio"] or 0.02)


def seconds(function, *args) -> float:
    start = time.perf_counter()
    function(*args)
    return time.perf_counter() - start


def main() -> None:
    X_train, X_val, _, y_train, y_val, _ = get_train_val_test_split(load_dataset())
    results_dir, models_dir = ROOT / "results", ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    best = json.loads((results_dir / "best_params.json").read_text(encoding="utf-8"))
    configs = {name: {key: best[name][key] for key in ["strategy", "ratio", "params"]} for name in best}

    # 1. Ngưỡng, chỉ dùng Train
    for name, config in configs.items():
        found = [best_f1_threshold(make_pipeline(name, config), X_train, y_train, s) for s in THRESHOLD_SEEDS]
        config["thresholds_by_seed"] = [round(t, 4) for t in found]
        config["threshold"] = float(np.median(found))
        print(f"{name:14s} ngưỡng {config['thresholds_by_seed']} => {config['threshold']:.4f}", flush=True)

    # 2. Tốc độ: xen kẽ 5 mô hình trong mỗi lượt để máy chậm/nhanh lúc nào thì ảnh hưởng đều
    fitted, times = {}, []
    for repeat in range(1, REPEATS + 1):
        for name, config in configs.items():
            pipeline = make_pipeline(name, config)
            train_s = seconds(pipeline.fit, X_train, y_train)
            batch_s = seconds(pipeline.predict_proba, X_val)
            single_s = [seconds(pipeline.predict_proba, X_val.iloc[[i]]) for i in range(SINGLE_ROWS)]
            fitted[name] = pipeline
            times.append(
                {
                    "model": name,
                    "train_s": train_s,
                    "batch_us_per_row": batch_s / len(X_val) * 1e6,  # chấm cả loạt, chia đều
                    "single_ms": float(np.mean(single_s)) * 1e3,  # chấm một giao dịch một lần
                }
            )
        print(f"đo tốc độ: xong lượt {repeat}/{REPEATS}", flush=True)
    speed = pd.DataFrame(times).groupby("model", sort=False).agg(["mean", "std"])
    speed.columns = ["_".join(c) for c in speed.columns]
    speed.round(3).to_csv(results_dir / "speed.csv")

    # 3. Lưu mô hình kèm ngưỡng, xem lại trên Validation
    rows = []
    for name, pipeline in fitted.items():
        threshold = configs[name]["threshold"]
        joblib.dump({"pipeline": pipeline, "threshold": threshold}, models_dir / f"final_{name}.joblib", compress=3)
        val = evaluate(y_val, pipeline.predict_proba(X_val)[:, 1], threshold)
        train = evaluate(y_train, pipeline.predict_proba(X_train)[:, 1], threshold)
        cm = val.pop("confusion_matrix")
        rows.append({"model": name, **val, **cm, "train_f1": train["f1"]})
    table = pd.DataFrame(rows)
    table.round(4).to_csv(results_dir / "final_val.csv", index=False)

    locked = {
        "final_model": FINAL_MODEL,
        "seed": SEED,
        "threshold_seeds": THRESHOLD_SEEDS,
        "train_rows": len(X_train),
        "train_frauds": int(y_train.sum()),
        "models": configs,
        "machine": {"cpu": platform.processor(), "threads": os.cpu_count(), "os": platform.platform()},
        "versions": {
            "python": platform.python_version(),
            **{m.__name__: m.__version__ for m in [sklearn, imblearn, xgboost, lightgbm, np, pd, joblib]},
        },
    }
    (results_dir / "final_config.json").write_text(json.dumps(locked, indent=2), encoding="utf-8")

    print(table[["model", "threshold", "precision", "recall", "f1", "pr_auc", "tp", "fp", "fn", "train_f1"]].round(3).to_string(index=False))
    print(speed.round(3).to_string())


if __name__ == "__main__":
    main()
