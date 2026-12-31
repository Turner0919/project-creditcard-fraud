"""5-fold CV trên Train cho 5 mô hình x 4 cách xử lý mất cân bằng (bước 3).

Chạy từ thư mục gốc (khoảng 30 phút):  python -m src.cv_table

Ghi ra:
    results/cv_folds.csv          điểm từng fold, kèm F1 trên phần học để theo dõi overfitting
    results/cv_table.csv          trung bình và độ lệch chuẩn của 15 fold
    results/cv_default_check.csv  XGBoost, LightGBM để mặc định, để thấy vì sao phải chỉnh
3 cách chia fold x 5 fold; mọi mô hình dùng đúng các fold đó nên so được từng cặp.
Chỉ dùng Train, ngưỡng 0,5. Các mô hình lấy từ src/model.py, trong đó base_score (XGBoost)
và reg_lambda (LightGBM) đã được chỉnh so với mặc định của thư viện để khỏi lỗi.
"""
import time

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from xgboost import XGBClassifier

from src.data import ROOT, SEED, get_train_val_test_split, load_dataset
from src.evaluate import CV_METRICS
from src.model import build_models, build_pipeline
from src.preprocess import STRATEGIES

# tên trong sklearn -> tên cột trong bảng
NAMES = {"precision": "precision", "recall": "recall", "f1": "f1", "average_precision": "pr_auc"}


def default_models() -> dict:
    """Mặc định của thư viện, chỉ để đối chiếu với base_score và reg_lambda trong src/model.py."""
    return {
        "xgboost_macdinh": XGBClassifier(random_state=SEED),
        "lightgbm_macdinh": LGBMClassifier(random_state=SEED, verbose=-1),
    }


def cross_validate_folds(model_names=None, strategies=STRATEGIES, models=None) -> pd.DataFrame:
    """Trả về bảng mỗi dòng là một fold của một (mô hình, cách xử lý)."""
    X_train, _, _, y_train, _, _ = get_train_val_test_split(load_dataset())
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    frames = []
    for strategy in strategies:
        for name, model in (models or build_models(SEED)).items():
            if model_names and name not in model_names:
                continue
            if "n_jobs" in model.get_params() and name != "logreg":
                model.set_params(n_jobs=1)  # các fold chạy song song, mỗi mô hình một luồng
            start = time.time()
            scores = cross_validate(
                build_pipeline(model, strategy, SEED),
                X_train,
                y_train,
                cv=cv,
                scoring=CV_METRICS,
                return_train_score=True,
                n_jobs=8,
            )
            frame = pd.DataFrame({new: scores[f"test_{old}"] for old, new in NAMES.items()})
            frame["train_f1"] = scores["train_f1"]
            frame.insert(0, "fold", [i % 5 + 1 for i in range(15)])
            frame.insert(0, "repeat", [i // 5 + 1 for i in range(15)])
            frame.insert(0, "strategy", strategy)
            frame.insert(0, "model", name)
            frames.append(frame)
            print(
                f"{strategy:7s} {name:14s} F1={frame.f1.mean():.3f}±{frame.f1.std(ddof=0):.3f} "
                f"PR-AUC={frame.pr_auc.mean():.3f} F1 phần học={frame.train_f1.mean():.3f} "
                f"({time.time() - start:.0f}s)",
                flush=True,
            )
    return pd.concat(frames, ignore_index=True)


def summarize(folds: pd.DataFrame) -> pd.DataFrame:
    groups = folds.groupby(["model", "strategy"], sort=False)
    table = pd.DataFrame(index=groups.size().index)
    for metric in NAMES.values():
        table[f"{metric}_mean"] = groups[metric].mean()
        table[f"{metric}_std"] = groups[metric].std(ddof=0)
    table["train_f1_mean"] = groups["train_f1"].mean()
    return table.round(4).reset_index()


def main() -> None:
    folds = cross_validate_folds()
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    folds.round(4).to_csv(results_dir / "cv_folds.csv", index=False)
    summarize(folds).to_csv(results_dir / "cv_table.csv", index=False)
    check = cross_validate_folds(strategies=["none", "hybrid"], models=default_models())
    summarize(check).to_csv(results_dir / "cv_default_check.csv", index=False)
    print("Đã ghi results/cv_folds.csv, cv_table.csv và cv_default_check.csv")


if __name__ == "__main__":
    main()
