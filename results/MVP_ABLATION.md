# Thí nghiệm số góc nhìn K của MvP

Sinh bởi `models/multi-view-prompting/ablation_table.py`; F1 chấm bằng `eval/aste_eval.py` (so trên văn bản), seed 0, dùng lại checkpoint đã train nên chỉ tốn thời gian suy luận.

| Tập | K=1 | K=2 | K=3 | K=5 |
|---|---:|---:|---:|---:|
| 14lap | 63.30 | 61.58 | 63.36 | 63.00 |
| 14res | 73.83 | 72.99 | 74.50 | 74.75 |
| 15res | 64.89 | 63.56 | 65.93 | 66.33 |
| 16res | 73.62 | 73.65 | 74.41 | 74.90 |
| **Trung bình** | **68.91** | **67.94** | **69.55** | **69.75** |

## Đọc bảng

Ngưỡng bỏ phiếu trong `main.py` là `count >= K/2`, nên K quyết định cơ chế lọc có tác dụng hay không:

- **K=1**: chỉ một góc nhìn, không bỏ phiếu. Precision thấp hơn K=5 vì không có gì loại bộ ba chỉ một góc nhìn nghĩ ra.
- **K=2**: ngưỡng thành `>= 1`, tức **một góc nhìn nói gì cũng được giữ**. Bước bỏ phiếu mất hoàn toàn tác dụng lọc, nên đây là điểm xấu nhất — tệ hơn cả K=1 dù dùng gấp đôi thời gian sinh. Đây là lỗi thiết kế ngưỡng của repo gốc, không phải mô hình yếu đi.
- **K=3 trở lên**: ngưỡng `>= 1.5` (làm tròn lên 2), bỏ phiếu có tác dụng thật; F1 tăng đơn điệu tới K=5.
- **14lap** là tập duy nhất K=1 và K=3 nhỉnh hơn K=5, nhưng chênh chỉ 0.3-0.36 điểm trên 328 câu test nên không kết luận được.

Chi phí: mỗi góc nhìn là một lượt sinh, nên thời gian suy luận tăng tuyến tính theo K (K=5 tốn gấp 5 lần K=1). Bảng F1 ở trên vì vậy phải đọc kèm cột thời gian trong `results/runs.csv` (`ms_moi_cau`).
