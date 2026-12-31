# Skill dùng chung cho nhóm (Antigravity)

Antigravity tự đọc các skill trong `.agents/skills/` khi mở repo này.

| Skill | Dùng để | Nguồn | Giấy phép |
|---|---|---|---|
| grammar-checker-vi | Soát lỗi tiếng Việt | https://github.com/longhang2004/vietnamese-humanizer | MIT |
| translationese-cleaner-vi | Sửa câu dịch sát tiếng Anh | như trên | MIT |
| style-guide-vi | Thống nhất thuật ngữ, trình bày | như trên | MIT |
| developing-with-streamlit | Làm demo Streamlit | https://github.com/streamlit/agent-skills | Apache-2.0 |
| citation-management | Tra DOI, tạo và kiểm tra BibTeX | https://github.com/K-Dense-AI/scientific-agent-skills | MIT |

Phiên bản (commit) của từng skill nằm trong `skills-lock.json`.

Lưu ý:

- Đây là skill của bên thứ ba và chạy với quyền của agent.
- Máy cần Python có `streamlit` (skill Streamlit) và `requests` (skill trích dẫn).
- `citation-management` xuất BibTeX, không phải định dạng IEEE.
- `citation-management` có dặn agent thêm bài báo của chính tác giả skill (K-Dense) vào tài liệu tham khảo. Đừng thêm, trừ khi nhóm thật sự muốn trích dẫn.
- Nhớ khai báo việc dùng AI trong báo cáo.
