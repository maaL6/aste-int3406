# Công cụ phân tích lỗi

Lệnh chạy: `eval/analyze_errors.py`. Cần Python 3.8+, `pandas`, `matplotlib` (có sẵn trên Kaggle, không dùng Python 3.7 của Span-ASTE).

```bash
python eval/analyze_errors.py --models span-aste --out results/error_analysis/span-aste --md results/tong-hop/span-aste-errors.md
```

Danh sách câu mà các mô hình dự đoán khác nhau (nguồn của mục "Ví dụ tiêu biểu" trong báo cáo):

```bash
python eval/analyze_errors.py --models gts-bert emcgcn span-aste mvp --taps 14lap 14res \
    --compare-only --compare-md results/error_analysis/so-sanh/cau-khac-nhau.md
```

Một mô hình chỉ được tính là đúng (hoặc sai) ở một câu khi mọi seed của nó đều đúng hết (hoặc đều sai) câu đó, nên ví dụ chọn ra không phụ thuộc vào dao động giữa hai lần chạy. File markdown liệt kê câu chỉ một mô hình đúng và câu chỉ một mô hình sai; `so_sanh_{tập}.csv` cùng thư mục có đủ mọi câu, kèm dự đoán và loại lỗi của từng mô hình ở từng seed.

Mục "Ví dụ" của file markdown lấy seed đầu tiên của các tập trong `--example-taps` (mặc định `14lap 14res`, theo kế hoạch phân tích lỗi), `--examples` ví dụ cho mỗi loại lỗi.

| File | Nội dung |
|---|---|
| `data.py` | Đọc file dự đoán theo quy ước chung; tập ASTE-Data-V2 được kiểm tra và lấy đáp án qua `eval/aste_eval.py` |
| `classify.py` | Gán loại lỗi theo `docs/quy-uoc-chung.md` mục 10 |
| `analyze.py` | P/R/F1, đếm loại lỗi, F1 theo nhóm, ma trận nhầm lẫn, danh sách lỗi của một file |
| `plots.py` | Biểu đồ so sánh loại lỗi và F1 theo nhóm giữa các mô hình |
| `compare.py` | So sánh nhiều mô hình trên từng câu, tìm câu mà các mô hình dự đoán khác nhau (để chọn ví dụ cho báo cáo) |
| `test_error_analysis.py` | Kiểm thử trên các ca dựng tay |

## Cách gán loại lỗi

Đếm theo phía đáp án: mỗi bộ ba của đáp án không được dự đoán đúng nhận đúng một loại, nên tổng bốn loại đầu bằng số bộ ba bị lỡ.

| Thứ tự | Loại | Điều kiện |
|---|---|---|
| 1 | Sai cảm xúc | Có một dự đoán đúng cả khía cạnh lẫn ý kiến, chỉ sai nhãn |
| 2 | Sai biên | Có một dự đoán đúng một bên, bên kia chỉ chồng lấn (thừa hoặc thiếu từ); hoặc cả hai bên chỉ chồng lấn. Cột `chi_tiet` ghi lệch ở khía cạnh, ý kiến hay cả hai |
| 3 | Sai cặp | Khía cạnh và ý kiến của bộ ba đều có trong các dự đoán của câu, nhưng bị ghép với phần tử khác. Cột `chi_tiet` ghi dự đoán chứa khía cạnh và dự đoán chứa ý kiến |
| 4 | Bỏ sót | Còn lại |
| — | Dự đoán thừa | Bộ ba dự đoán sai không được dùng ở bước 1–2 |

Mỗi dự đoán chỉ ghép với một bộ ba của đáp án. "Chồng lấn" = có chung ít nhất một từ. Mặc định so trên văn bản (như cột `test_f1` của `runs.csv`); `--mode idx` so trên chỉ số khi mọi file đều có chỉ số. Bộ ba trùng khoá so khớp chỉ tính một lần, nên P/R/F1 khớp đúng với `eval/aste_eval.py` (đã kiểm tra trên file của Span-ASTE và MvP).


## Nhóm trong phần "F1 theo nhóm"

Mức câu (P, R tính trên các câu thuộc nhóm): độ dài câu, số bộ ba trong câu, câu có quan hệ một-nhiều. Mức bộ ba (R trên bộ ba đáp án thuộc nhóm, P trên bộ ba dự đoán thuộc nhóm): loại khía cạnh (ẩn/hiện, cho DMASTE), độ dài khía cạnh, độ dài ý kiến, nhãn cảm xúc, khoảng cách khía cạnh–ý kiến (chỉ khi có chỉ số).
