"""Bước 5b: chấm 5 mô hình đã chốt trên Test, MỘT lần duy nhất.

Chạy từ thư mục gốc, sau khi đã chạy src.lock và đã commit results/final_config.json:
    python -m src.final_test

Không chỉnh gì theo kết quả. Đã có results/test_metrics.json thì file này từ chối chạy lại.
"""
import json

import joblib
import pandas as pd

from src.data import ROOT, get_train_val_test_split, load_dataset
from src.evaluate import evaluate


def main() -> None:
    results_dir = ROOT / "results"
    output = results_dir / "test_metrics.json"
    if output.exists():
        raise SystemExit("Test đã được chấm rồi, xem results/test_metrics.json. Không chấm lại.")

    config = json.loads((results_dir / "final_config.json").read_text(encoding="utf-8"))
    # Nạp đủ 5 mô hình trước, thiếu file nào thì dừng khi Test chưa bị đụng tới.
    bundles = {name: joblib.load(ROOT / "models" / f"final_{name}.joblib") for name in config["models"]}
    for name, bundle in bundles.items():
        if bundle["threshold"] != config["models"][name]["threshold"]:
            raise SystemExit(f"Ngưỡng của {name} khác final_config.json, chạy lại src.lock.")

    _, _, X_test, _, _, y_test = get_train_val_test_split(load_dataset())
    metrics, rows = {}, []
    for name, bundle in bundles.items():
        result = evaluate(y_test, bundle["pipeline"].predict_proba(X_test)[:, 1], bundle["threshold"])
        metrics[name] = result
        cm = result["confusion_matrix"]
        rows.append({"model": name, **{k: v for k, v in result.items() if k != "confusion_matrix"}, **cm})

    output.write_text(json.dumps({"final_model": config["final_model"], "models": metrics}, indent=2), encoding="utf-8")
    table = pd.DataFrame(rows)
    table.round(4).to_csv(results_dir / "test_table.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
