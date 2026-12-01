# Công cụ phân tích lỗi (B)

Lệnh chạy: `eval/phan_tich_loi.py` (xem docstring đầu file). Cần Python 3.8+, `pandas`, `matplotlib` (có sẵn trên Kaggle, không dùng Python 3.7 của Span-ASTE).

| File | Nội dung |
|---|---|
| `data.py` | Đọc file dự đoán theo quy ước chung; tập ASTE-Data-V2 được kiểm tra và lấy đáp án qua `eval/aste_eval.py` |
| `classify.py` | Gán loại lỗi theo `docs/quy-uoc-chung.md` mục 10 |
| `analyze.py` | P/R/F1, đếm loại lỗi, F1 theo nhóm, ma trận nhầm lẫn, danh sách lỗi của một file |
| `plots.py` | Biểu đồ so sánh loại lỗi và F1 theo nhóm giữa các mô hình |
| `test_phan_tich_loi.py` | Kiểm thử trên các ca dựng tay |

## Cách gán loại lỗi

Đếm theo phía đáp án: mỗi bộ ba của đáp án không được dự đoán đúng nhận đúng một loại, nên tổng bốn loại đầu bằng số bộ ba bị lỡ.

| Thứ tự | Loại | Điều kiện |
|---|---|---|
| 1 | Sai cảm xúc | Có một dự đoán đúng cả khía cạnh lẫn ý kiến, chỉ sai nhãn |
| 2 | Sai biên | Có một dự đoán đúng một bên, bên kia chỉ chồng lấn (thừa hoặc thiếu từ); hoặc cả hai bên chỉ chồng lấn. Cột `chi_tiet` ghi lệch ở khía cạnh, ý kiến hay cả hai |
| 3 | Sai cặp | Khía cạnh và ý kiến của bộ ba đều có trong các dự đoán của câu, nhưng bị ghép với phần tử khác |
| 4 | Bỏ sót | Còn lại |
| — | Dự đoán thừa | Bộ ba dự đoán sai không được dùng ở bước 1–2 |

Mỗi dự đoán chỉ ghép với một bộ ba của đáp án. "Chồng lấn" = có chung ít nhất một từ. Mặc định so trên văn bản (như cột `test_f1` của `runs.csv`); `--mode idx` so trên chỉ số khi mọi file đều có chỉ số. Bộ ba trùng khoá so khớp chỉ tính một lần, nên P/R/F1 khớp đúng với `eval/aste_eval.py` (đã kiểm tra trên file của Span-ASTE và MvP).

"Sai định dạng" không có trong file dự đoán (bộ ba hỏng đã bị bỏ trước khi ghi), riêng MvP đếm bằng `error_report.py` của C.

## Nhóm trong phần "F1 theo nhóm"

Mức câu (P, R tính trên các câu thuộc nhóm): độ dài câu, số bộ ba trong câu, câu có quan hệ một-nhiều. Mức bộ ba (R trên bộ ba đáp án thuộc nhóm, P trên bộ ba dự đoán thuộc nhóm): loại khía cạnh (ẩn/hiện, cho DMASTE), độ dài khía cạnh, độ dài ý kiến, nhãn cảm xúc, khoảng cách khía cạnh–ý kiến (chỉ khi có chỉ số).
