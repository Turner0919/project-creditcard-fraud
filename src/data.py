from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


def load_dataset(csv_path: str = "data/raw/creditcard.csv") -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu: {path}")

    df = pd.read_csv(path).drop_duplicates().reset_index(drop=True)
    if "Class" not in df.columns:
        raise ValueError("Thiếu cột nhãn 'Class'.")
    return df


def get_train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
):
    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
