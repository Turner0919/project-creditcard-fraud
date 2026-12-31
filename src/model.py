"""5 mô hình của đồ án."""
from imblearn.pipeline import Pipeline  # khác sklearn: cho phép đặt sampler trong Pipeline
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.preprocess import HYBRID_FRAUD_RATIO, build_samplers, build_scaler


def build_models(seed: int = 42) -> dict:
    return {
        "logreg": LogisticRegression(max_iter=1000, random_state=seed),
        "decision_tree": DecisionTreeClassifier(criterion="entropy", max_depth=5, random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed),
        # base_score=0.5: để XGBoost tự ước lượng (gần 0,0017) thì 3/5 fold CV hỏng hẳn
        # (PR-AUC trung bình 0,29, so với 0,84 khi đặt 0,5).
        "xgboost": XGBClassifier(base_score=0.5, n_jobs=-1, random_state=seed),
        # reg_lambda=1 (giống mặc định của XGBoost): để 0 thì LightGBM hỏng khi không cân bằng lớp
        # (F1 0,25 trên Validation, so với 0,89 khi có reg_lambda).
        "lightgbm": LGBMClassifier(reg_lambda=1.0, n_jobs=-1, random_state=seed, verbose=-1),
    }


def build_pipeline(model, strategy: str = "none", seed: int = 42, ratio: float = HYBRID_FRAUD_RATIO) -> Pipeline:
    return Pipeline([("scale", build_scaler()), *build_samplers(strategy, seed, ratio), ("model", model)])
