"""Tải creditcard.csv từ Kaggle vào data/raw/.

Chạy từ thư mục gốc:  python data/download.py
Nếu Kaggle đòi đăng nhập thì tải tay theo README.
"""
import shutil
from pathlib import Path

import kagglehub

target = Path(__file__).resolve().parent / "raw" / "creditcard.csv"

if target.exists():
    print(f"Đã có {target}")
else:
    folder = Path(kagglehub.dataset_download("mlg-ulb/creditcardfraud"))
    target.parent.mkdir(exist_ok=True)
    shutil.copy(folder / "creditcard.csv", target)
    print(f"Đã tải về {target}")
