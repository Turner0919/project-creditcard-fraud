"""Tiền xử lý dùng chung cho cả 5 mô hình.

Mọi bước ở đây nằm trong Pipeline nên chỉ fit trên Train. Sampler chỉ chạy lúc fit,
Validation và Test giữ nguyên phân phối gốc.
"""
from functools import partial

from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

# 4 cách xử lý mất cân bằng theo bài báo gốc (Popova và Gardi, 2025).
STRATEGIES = ["none", "under", "smote", "hybrid"]
HYBRID_FRAUD_RATIO = 0.02  # tỷ lệ gian lận trong Train sau khi lai


def build_scaler() -> ColumnTransformer:
    """Chuẩn hóa Time và Amount; V1..V28 giữ nguyên."""
    scaler = ColumnTransformer(
        [("scale", StandardScaler(), ["Time", "Amount"])],
        remainder="passthrough",
        verbose_feature_names_out=False,  # giữ tên cột gốc
    )
    # Trả về DataFrame để LightGBM không cảnh báo thiếu tên cột.
    return scaler.set_output(transform="pandas")


def _fraud_target(y, ratio: float) -> dict:
    """Số dòng gian lận cần có sau SMOTE. Viết thành hàm để joblib lưu được model."""
    return {1: int(ratio * len(y))}


def build_samplers(strategy: str, seed: int, ratio: float = HYBRID_FRAUD_RATIO) -> list:
    if strategy == "none":
        return []
    if strategy == "under":
        return [("under", RandomUnderSampler(random_state=seed))]
    if strategy == "smote":
        return [("smote", SMOTE(random_state=seed))]
    if strategy == "hybrid":
        return [
            ("smote", SMOTE(sampling_strategy=partial(_fraud_target, ratio=ratio), random_state=seed)),
            ("under", RandomUnderSampler(sampling_strategy=ratio / (1 - ratio), random_state=seed)),
        ]
    raise ValueError(f"Không có cách xử lý '{strategy}'. Chọn một trong {STRATEGIES}.")
