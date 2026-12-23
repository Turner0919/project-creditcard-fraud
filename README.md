Git (mẫu cho thành viên)
1. Về `main` và lấy bản mới: `git checkout main && git pull origin main`
2. Tạo nhánh riêng: `git checkout -b feat/<ten-tinh-nang>`
3. Sửa code, kiểm tra `git status` (không commit `.venv/`, `*.csv`, model nặng, `kaggle.json`)
4. Commit & đẩy nhánh: `git push -u origin feat/<ten-tinh-nang>`
5. Mở Pull Request vào `main` để đại diện nhóm duyệt & merge.

## Môi trường
- Tạo `.venv` trong thư mục dự án và cài gói: `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`