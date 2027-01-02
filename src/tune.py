"""Bước 4: tìm tham số và cách cân bằng lớp. CHỈ dùng Train, không đụng Validation và Test.

Chạy từ thư mục gốc (khoảng 1,5 đến 2 giờ):  python -m src.tune

Vòng 1 (tìm): thử mọi bộ bằng 5-fold CV. Bộ có F1 cao nhất được đem sang vòng 2.
Vòng 2 (kiểm): so bộ đó với bộ KHÔNG chỉnh trên 3 cách chia fold mới (15 fold, so từng cặp).

Luật chọn, đặt trước khi xem kết quả: chỉ nhận bộ đã chỉnh khi F1 trung bình cao hơn,
thắng ít nhất 10/15 fold và PR-AUC không kém quá 0,005. Không đạt thì giữ bộ không chỉnh.

F1 ở đây tính với threshold chọn trên 4 fold còn lại, vì mỗi cách cân bằng lớp làm xác suất
lệch một kiểu, so ở threshold 0,5 sẽ không công bằng.

Ghi ra results/: tune_results.csv (trung bình), tune_folds.csv (từng fold),
tune_compare.csv (vòng 2), best_params.json (bộ được chọn).
"""
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import ParameterGrid, RepeatedStratifiedKFold, StratifiedKFold

from src.data import ROOT, SEED, get_train_val_test_split, load_dataset
from src.evaluate import threshold_for_f1
from src.model import build_models, build_pipeline

# (cách xử lý, tỷ lệ gian lận trong Train). "weight" = không lấy mẫu lại, tăng trọng số lớp gian lận.
# Không thử undersampling và SMOTE 1:1: bước 3 cho thấy chúng không tốt hơn mà SMOTE rất chậm.
SAMPLINGS = [("none", None), ("hybrid", 0.01), ("hybrid", 0.02), ("hybrid", 0.05), ("weight", None)]

GRIDS = {
    "logreg": {"C": [0.01, 0.1, 1, 10]},
    "decision_tree": {"max_depth": [3, 5, 7, 10], "min_samples_leaf": [1, 10, 50]},
    "random_forest": {"max_depth": [None, 12], "min_samples_leaf": [1, 3]},
    "xgboost": {"n_estimators": [200, 500], "max_depth": [3, 6], "learning_rate": [0.05, 0.1], "reg_lambda": [1, 10]},
    "lightgbm": {"n_estimators": [200, 500], "num_leaves": [15, 31], "learning_rate": [0.01, 0.05], "reg_lambda": [1, 10]},
}

# Bộ "không chỉnh" của từng mô hình, đúng như src/model.py.
DEFAULTS = {
    "logreg": {"C": 1},
    "decision_tree": {"max_depth": 5, "min_samples_leaf": 1},
    "random_forest": {"max_depth": None, "min_samples_leaf": 1},
    "xgboost": {},
    "lightgbm": {},
}
METRICS = ["pr_auc", "f1", "recall", "precision", "threshold", "train_f1", "f1_05"]


def make_pipeline(name: str, strategy: str, ratio, params: dict, y):
    model = build_models(SEED)[name].set_params(**params)
    if name != "logreg" and "n_jobs" in model.get_params():
        model.set_params(n_jobs=1)  # các lần fit chạy song song, mỗi mô hình một luồng
    if strategy == "weight":
        if name == "xgboost":
            model.set_params(scale_pos_weight=float((y == 0).sum() / (y == 1).sum()))
        else:
            model.set_params(class_weight="balanced")
        return build_pipeline(model, "none", SEED)
    return build_pipeline(model, strategy, SEED, ratio or 0.02)


def fit_fold(pipeline, X, y, train, test):
    fitted = clone(pipeline).fit(X.iloc[train], y.iloc[train])
    # Giữ nguyên float64: làm tròn về float32 thì nhiều xác suất gần 1 thành bằng nhau, PR-AUC bị tính thấp.
    return (
        fitted.predict_proba(X.iloc[train])[:, 1],
        fitted.predict_proba(X.iloc[test])[:, 1],
    )


def score_folds(y, splits, probs) -> list[dict]:
    """probs[i] = (xác suất trên phần học, xác suất trên fold chấm) của fold i; 5 fold liền nhau là một lượt."""
    rows = []
    for i, (train, test) in enumerate(splits):
        start = i - i % 5
        others = [j for j in range(start, start + 5) if j != i]
        threshold = threshold_for_f1(
            np.concatenate([y.iloc[splits[j][1]] for j in others]),
            np.concatenate([probs[j][1] for j in others]),
        )
        train_prob, test_prob = probs[i]
        y_test, pred = y.iloc[test], test_prob >= threshold
        rows.append(
            {
                "repeat": i // 5 + 1,
                "fold": i % 5 + 1,
                "pr_auc": average_precision_score(y_test, test_prob),
                "f1": f1_score(y_test, pred, zero_division=0),
                "recall": recall_score(y_test, pred, zero_division=0),
                "precision": precision_score(y_test, pred, zero_division=0),
                "threshold": threshold,
                "train_f1": f1_score(y.iloc[train], train_prob >= threshold, zero_division=0),
                "f1_05": f1_score(y_test, test_prob >= 0.5, zero_division=0),
            }
        )
    return rows


def run_candidates(candidates, X, y, splits, parallel):
    """Mỗi candidate là (name, strategy, ratio, params). Trả về (bảng từng fold, bảng trung bình)."""
    pipelines = [make_pipeline(*candidate, y) for candidate in candidates]
    probs = parallel(delayed(fit_fold)(p, X, y, train, test) for p in pipelines for train, test in splits)
    folds, means = [], []
    for c, (name, strategy, ratio, params) in enumerate(candidates):
        info = {"model": name, "strategy": strategy, "ratio": ratio, "params": json.dumps(params)}
        scores = pd.DataFrame(score_folds(y, splits, probs[c * len(splits) : (c + 1) * len(splits)]))
        folds.append(scores.assign(**info))
        row = dict(info)
        for metric in METRICS:
            row[f"{metric}_mean"] = round(float(scores[metric].mean()), 4)
            row[f"{metric}_std"] = round(float(scores[metric].std(ddof=0)), 4)
        means.append(row)
    return pd.concat(folds, ignore_index=True), means


def save(frames, path) -> None:
    table = pd.concat(frames, ignore_index=True)
    columns = ["model", "strategy", "ratio", "params"]
    table[columns + [c for c in table.columns if c not in columns]].round(4).to_csv(path, index=False)


def main(grids=GRIDS, samplings=SAMPLINGS, results_dir=ROOT / "results") -> None:
    X, _, _, y, _, _ = get_train_val_test_split(load_dataset())
    parallel = Parallel(n_jobs=8)
    search_splits = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
    check_splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=2027).split(X, y))

    # Vòng 1: tìm
    folds, means = [], []
    for name, grid in grids.items():
        params_list = list(ParameterGrid(grid))
        if DEFAULTS[name] not in params_list:
            params_list.append(DEFAULTS[name])
        for strategy, ratio in samplings:
            start = time.time()
            new_folds, new_means = run_candidates(
                [(name, strategy, ratio, p) for p in params_list], X, y, search_splits, parallel
            )
            folds.append(new_folds)
            means += new_means
            # Ghi sau mỗi bước để dừng giữa chừng vẫn còn kết quả.
            save(folds, results_dir / "tune_folds.csv")
            save([pd.DataFrame(means)], results_dir / "tune_results.csv")
            best = max((m for m in means if m["model"] == name), key=lambda m: m["f1_mean"])
            print(
                f"{name:14s} {strategy:6s} {ratio or '':<5} xong {time.time() - start:5.0f}s | "
                f"tốt nhất: F1={best['f1_mean']:.3f} PR-AUC={best['pr_auc_mean']:.3f}",
                flush=True,
            )

    # Vòng 2: kiểm lại trên fold mới
    compare, chosen = [], {}
    for name in grids:
        mine = [m for m in means if m["model"] == name]
        untouched = [
            m for m in mine
            if json.loads(m["params"]) == DEFAULTS[name] and (m["strategy"] == "none" or m["ratio"] == 0.02)
        ]
        best = {key: max(group, key=lambda m: m["f1_mean"]) for key, group in [("goc", untouched), ("chinh", mine)]}
        pick = {key: (name, m["strategy"], m["ratio"], json.loads(m["params"])) for key, m in best.items()}
        if name == "random_forest":  # số cây chỉ thử ở vòng này vì mỗi lần dựng rất lâu
            _, strategy, ratio, params = pick["chinh"]
            pick["chinh_300_cay"] = (name, strategy, ratio, {**params, "n_estimators": 300})

        new_folds, new_means = run_candidates(list(pick.values()), X, y, check_splits, parallel)
        labels = [label for label in pick for _ in check_splits]
        compare.append(new_folds.assign(label=labels))
        save(compare, results_dir / "tune_compare.csv")

        by_label = {label: new_folds[[l == label for l in labels]].reset_index(drop=True) for label in pick}
        base, winner = by_label["goc"], "goc"
        for label in pick:
            if label == "goc":
                continue
            diff = by_label[label].f1 - base.f1
            wins = int((diff > 0).sum())
            pr_diff = by_label[label].pr_auc.mean() - base.pr_auc.mean()
            print(f"{name:14s} {label:14s} F1 {diff.mean():+.3f}, thắng {wins}/15, PR-AUC {pr_diff:+.3f}", flush=True)
            passed = diff.mean() > 0 and wins >= 10 and pr_diff >= -0.005
            if passed and by_label[label].f1.mean() > by_label[winner].f1.mean():
                winner = label

        result = new_means[list(pick).index(winner)]
        chosen[name] = {"chon": winner, **result, "params": pick[winner][3]}
        print(f"{name:14s} => chọn '{winner}': F1={result['f1_mean']:.3f} PR-AUC={result['pr_auc_mean']:.3f}", flush=True)
        (results_dir / "best_params.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")

    print("Đã ghi tune_results.csv, tune_folds.csv, tune_compare.csv và best_params.json")


if __name__ == "__main__":
    main()
