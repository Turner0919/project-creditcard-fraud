# Bài báo gốc (đã chốt)

I. Popova và H. A. A. Gardi, "Credit Card Fraud Detection," arXiv:2509.15044, 2025. https://arxiv.org/pdf/2509.15044

Đây là preprint, chưa qua bình duyệt. Bản tóm tắt này do Claude viết sau khi đọc toàn văn; cả nhóm cần đọc bài gốc.

## 1. Bài toán
- Input: một giao dịch thẻ (`Time`, `V1`..`V28`, `Amount`). Output: gian lận hay không.
- Phân lớp nhị phân. Khó vì gian lận chỉ chiếm 0,173% và giống giao dịch thường.

## 2. Dữ liệu
- Bộ ULB trên Kaggle: 284.807 giao dịch trong 2 ngày tháng 9/2013, 492 gian lận. `V1`..`V28` là thành phần PCA.
- Chia stratified Train/Test 75/25; MLP lấy thêm 15% của Train làm Validation.
- Chuẩn hóa `Time` và `Amount`.

## 3. Phương pháp
- 5 mô hình: Logistic Regression, Random Forest, XGBoost, KNN, MLP.
- 4 cách xử lý mất cân bằng: để nguyên, undersampling 1:1, SMOTE, hybrid (SMOTE rồi undersampling; thử tỷ lệ gian lận từ 1% đến 50%, tốt nhất quanh 1% đến 2,5%).
- Resampling chỉ áp dụng trên Train.

## 4. Kết quả trên test giữ nguyên phân phối (123 gian lận)

| Mô hình | Để nguyên: P / R / F1 | Hybrid: P / R / F1 |
| --- | --- | --- |
| Logistic Regression | 0,848 / 0,634 / 0,726 | 0,744 / 0,781 / 0,762 |
| Random Forest | 0,942 / 0,789 / 0,858 | 0,888 / 0,837 / 0,862 |
| XGBoost | 0,940 / 0,764 / 0,843 | 0,894 / 0,821 / 0,856 |

## 5. Giới hạn
Phần này là nhận xét của nhóm, không phải tác giả tự nêu:
- Chọn tỷ lệ hybrid theo kết quả trên tập test. Nhóm chọn bằng CV trên Train: đã thử 1%, 2%, 5% (`src/tune.py`) nhưng chưa chốt, các bảng mốc dùng 2%.
- Không nêu siêu tham số của Random Forest và XGBoost.
- Không báo cáo PR-AUC, không nêu việc bỏ dòng trùng.

## Nhóm làm khác bài báo

| Điểm | Bài báo | Nhóm |
| --- | --- | --- |
| Mô hình | LR, RF, XGBoost, KNN, MLP | LR, Decision Tree, RF, XGBoost, LightGBM |
| Dòng trùng | Không nêu | Bỏ 1.081 dòng |
| Chia tập | 75/25 | 70/15/15 |

Ba mô hình chung (LR, RF, XGBoost) là phần tái hiện. Decision Tree và LightGBM là phần nhóm mở rộng.
Vì cách chia khác nhau nên **không so trực tiếp** số của nhóm với số của bài báo.

Một chỗ chênh đáng chú ý: với SMOTE, bài báo có Precision của Random Forest là 0,40 và XGBoost là 0,16, còn nhóm đo được 0,94 và 0,83 trên Validation. Chưa rõ vì sao.
