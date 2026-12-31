# project-creditcard-fraud

Đồ án nhóm môn Trí tuệ Nhân tạo (CMP169): **Phát hiện gian lận thẻ tín dụng**. Nhóm: Hào, Khánh, Tùng.

Bài toán phân lớp nhị phân trên dữ liệu rất mất cân bằng: từ một giao dịch thẻ, dự đoán gian lận hay không.
So sánh 5 mô hình: Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM.

- Sơ đồ tổng quan: [`docs/so-do-do-an.html`](docs/so-do-do-an.html) (tải về, mở bằng trình duyệt).
- Bài báo gốc: [`docs/bai-bao-goc.md`](docs/bai-bao-goc.md).

## 1. Cài đặt môi trường (mỗi máy)

Cần Python 3.12 (bản đã thử). Mở Terminal (PowerShell) tại thư mục gốc của repo:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Ai đã có `.venv` thì chạy lại dòng cuối, vì có thư viện mới (`lightgbm`, `ipykernel`).

## 2. Tải dữ liệu (KHÔNG đẩy lên GitHub)

Bộ **Credit Card Fraud Detection** (`mlg-ulb/creditcardfraud`, file `creditcard.csv` ~150.83 MB, 31 cột gồm `Time`, `V1`–`V28`, `Amount`, `Class`).

Cách tải tay:

1. Truy cập: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Đăng nhập Kaggle, bấm **Download** để tải `archive.zip`.
3. Giải nén và chép `creditcard.csv` vào `data/raw/creditcard.csv`.

Hoặc chạy script (chưa thử trên máy nào):

```powershell
.\.venv\Scripts\python.exe data\download.py
```

## 3. Cách chạy

Chạy từ thư mục gốc của repo (không chạy `python src/train.py`, sẽ lỗi import):

```powershell
.\.venv\Scripts\python.exe -m src.train
```

Lệnh này train 5 mô hình x 4 cách xử lý mất cân bằng (khoảng 3 phút) và ghi:

- `results/val_metrics.json`, `results/val_table.csv`: chỉ số trên Train và Validation.
- `models/<mô hình>_<cách>.joblib`: model kèm pipeline (không commit).

Tùy chọn: `--strategy none|under|smote|hybrid` để chạy một cách (ghi ra file có thêm đuôi, ví dụ `val_table_none.csv`); `--cv` để thêm 5-fold CV và chỉnh threshold (chậm hơn nhiều).

Bảng CV trên Train của 5 mô hình x 4 cách xử lý, 3 cách chia x 5 fold (khoảng 30 phút), ghi `results/cv_table.csv` và điểm từng fold ở `results/cv_folds.csv`:

```powershell
.\.venv\Scripts\python.exe -m src.cv_table
```

Tìm tham số và tỷ lệ hybrid bằng 5-fold CV trên Train (chạy lâu, gần 50 phút trên laptop i5-11400H):

```powershell
.\.venv\Scripts\python.exe -m src.tune
```

Kết quả ở `results/tune_results.csv` (mọi bộ đã thử) và `results/best_params.json` (bộ tốt nhất mỗi mô hình).

## 4. Chạy notebook trong Antigravity

1. **File → Open Folder**, chọn đúng thư mục `project-creditcard-fraud`.
2. Mở `notebooks/02_train.ipynb`.
3. Bấm **Select Kernel** (góc trên bên phải), chọn `.venv`.
4. Bấm **Run All**.

Nếu không thấy **Select Kernel** hoặc không chạy được ô: mở Extensions (`Ctrl+Shift+X`), cài **Jupyter** (nhà phát hành Microsoft), rồi mở lại notebook.
Nếu không thấy `.venv`: `Ctrl+Shift+P` → **Python: Select Interpreter** → `.venv\Scripts\python.exe`.

## 5. Quy trình đánh giá

- Bỏ dòng trùng hoàn toàn, rồi chia stratified Train/Validation/Test = 70/15/15, seed 42.
- Scaler và sampler nằm trong Pipeline của imblearn: chỉ fit trên Train, Validation giữ nguyên phân phối.
- 5 mô hình hiện tại chưa được chấm trên Test. Chỉ đánh giá một lần, sau khi đã chốt mô hình và threshold.
- `base_score=0.5` (XGBoost) và `reg_lambda=1` (LightGBM) được đặt sau khi thấy mô hình lỗi trên CV và Validation, nên các mốc này không phải mặc định của thư viện.

## 6. Kết quả đầu tiên (F1 trên Validation, 71 gian lận, tham số gần mặc định)

| Mô hình | none | under | smote | hybrid |
| --- | --- | --- | --- | --- |
| Logistic Regression | 0,746 | 0,088 | 0,106 | **0,784** |
| Decision Tree | **0,853** | 0,050 | 0,144 | 0,789 |
| Random Forest | 0,868 | 0,082 | **0,889** | 0,874 |
| XGBoost | **0,899** | 0,080 | 0,831 | 0,879 |
| LightGBM | **0,894** | 0,086 | 0,713 | 0,881 |

Chênh lệch vài phần trăm chưa đủ để kết luận. CV 3 cách chia x 5 fold trên Train (`results/cv_table.csv`): XGBoost (none), Random Forest (hybrid) và LightGBM (none) ngang nhau ở F1 khoảng 0,85; Decision Tree 0,82 và Logistic Regression 0,77 thấp hơn.

`results/logreg_metrics.json` là số cũ trên Test (chia 80/20), không còn dùng để so sánh.

## 7. Nguồn

- Dữ liệu: MLG ULB, "Credit Card Fraud Detection", Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- Bài báo gốc: I. Popova và H. A. A. Gardi, "Credit Card Fraud Detection," arXiv:2509.15044, 2025.
- Công cụ AI: Claude được dùng để dựng khung code, chạy thử và tóm tắt bài báo.
