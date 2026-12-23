# project-creditcard-fraud

Đồ án nhóm môn Trí tuệ Nhân tạo: **Phát hiện gian lận thẻ tín dụng**.

## 1. Cài đặt môi trường (làm 1 lần trên mỗi máy)
Mở Terminal (PowerShell) tại thư mục gốc dự án `Project_CreditCard`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

## 2. Tải dữ liệu (KHÔNG đẩy lên GitHub)

Dự án dùng bộ dữ liệu **Credit Card Fraud Detection** (`mlg-ulb/creditcardfraud`, file `creditcard.csv` ~150.83 MB, 31 cột gồm `Time`, `V1`–`V28`, `Amount`, `Class`).

### Cách 1: Tải thủ công trên web Kaggle (khuyên dùng cho thành viên mới)
1. Truy cập: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Đăng nhập tài khoản Kaggle → bấm nút **Download** góc trên bên phải để tải `archive.zip`.
3. Giải nén `archive.zip` để lấy file `creditcard.csv`.
4. Chép file `creditcard.csv` vào đúng đường dẫn trong thư mục dự án:
   ```text
   data/raw/creditcard.csv