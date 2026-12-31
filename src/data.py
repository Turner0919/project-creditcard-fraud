"""Đọc dữ liệu và chia tập."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]  # thư mục gốc của repo
DATA_PATH = ROOT / "data" / "raw" / "creditcard.csv"
SEED = 42


def load_dataset(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu: {path}")

    df = pd.read_csv(path).drop_duplicates().reset_index(drop=True)
    if "Class" not in df.columns:
        raise ValueError("Thiếu cột nhãn 'Class'.")
    return df


def get_train_val_test_split(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = SEED,
):
    """Chia stratified 70/15/15. Trả về X_train, X_val, X_test, y_train, y_val, y_test."""
    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)

    # Bước 1: tách Test ra trước. Bước 2: chia phần còn lại thành Train và Validation.
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest,
        y_rest,
        test_size=val_size / (1 - test_size),  # 15% của toàn bộ dữ liệu
        random_state=random_state,
        stratify=y_rest,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
