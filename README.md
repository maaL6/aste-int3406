# So sánh các phương pháp ASTE

Bài tập lớn môn Xử lý ngôn ngữ tự nhiên: so sánh các phương pháp trích xuất bộ ba khía cạnh – ý kiến – cảm xúc (Aspect Sentiment Triplet Extraction) trên ASTE-Data-V2. Bối cảnh, kế hoạch và phân công nằm trong `docs/`.

Mọi mô hình được fine-tune từ backbone pretrained (`bert-base-uncased`, `t5-base`) trên cùng dữ liệu và cùng cách chia train/dev/test. Trọng số backbone không nằm trong repo, code tự tải từ Hugging Face khi chạy.

## Cấu trúc

```
docs/       bối cảnh đề bài, kế hoạch triển khai, phân công, quy ước chung
data/       ASTE-Data-V2 gốc và script kiểm tra dữ liệu
models/     mã nguồn của tác giả (mỗi mô hình một thư mục)
baselines/  baseline không dùng học sâu do nhóm tự viết (luật, CRF)
notebooks/  notebook huấn luyện trên Kaggle
eval/       script đánh giá chung, phân tích lỗi
results/    log, file dự đoán (results/preds/{mô hình}/{tập}/seed{n}.jsonl), runs.csv
demo/       ứng dụng Gradio
```

Các file chính đã có:

| Đường dẫn | Nội dung |
|---|---|
| `docs/quy-uoc-chung.md` | Tên gọi, format file dự đoán, cách chấm, cách đo chi phí |
| `eval/aste_eval.py` | Script đánh giá chung, hàm ghi file dự đoán và hàm tra `id`; test ở `eval/test_aste_eval.py` |
| `models/GTS/run.sh` | Huấn luyện hoặc dự đoán GTS-BERT, GTS-BiLSTM trên một tập với một seed |
| `models/GTS/predict.py` | Dự đoán bộ ba cho câu tự nhập bằng checkpoint GTS (đặt ở `checkpoints/{mô hình}/{tập}-seed{n}.pt`) |
| `baselines/rule.py`, `baselines/crf.py` | Hai baseline, cách chạy ghi trong `baselines/README.md` |
| `notebooks/gts-bert.ipynb`, `notebooks/gts-bilstm.ipynb` | Notebook huấn luyện GTS trên Kaggle |
| `notebooks/mvp.ipynb` | Notebook huấn luyện MvP trên Kaggle (train + ablation + DMASTE, gọi `scripts/run_main.sh`) |
| `models/multi-view-prompting/README.md` | Phần nhóm sửa trong MvP, kết quả, ablation, DMASTE |
| `results/MVP_ERRORS.md` | Phân tích lỗi MvP (nhãn theo quy ước mục 10) |
| `results/MVP_ABLATION.md` | Bảng F1 theo số góc nhìn K |
| `notebooks/gts-test-t4.py` | Script Kaggle chạy checkpoint GTS đã lưu trên tập test để đo thời gian suy luận trên T4 |
| `notebooks/span-aste.ipynb` | Notebook Span-ASTE trên Kaggle: train (hoặc dùng lại lần train cũ), DMASTE zero-shot và trong miền, ghi runs.csv, phân tích lỗi |
| `models/Span-ASTE/README.md` | Phần nhóm sửa trong Span-ASTE, kết quả, DMASTE, lỗi điển hình |
| `eval/analyze_errors.py` | Công cụ phân tích lỗi dùng chung (B), cách gán loại lỗi ở `eval/error_analysis/README.md` |
| `results/SPANASTE_ERRORS.md`, `results/SPANASTE_DMASTE.csv` | Phân tích lỗi Span-ASTE; Span-ASTE trên DMASTE (zero-shot) |
| `results/runs.csv` | Nhật ký mọi lần chạy |
| `results/so-trich-tu-paper.md` | Số của các baseline trích từ paper |
| `demo/app.py` | Demo Gradio: 2 mô hình MvP chạy trực tiếp (ASTE-Data-V2 và DMASTE zero-shot), 5 mô hình còn lại hiện dự đoán lưu sẵn |

## Nguồn mã

Mã trong `models/` được copy nguyên trạng từ repo của tác giả trong commit "Vendor upstream model repos (unmodified)". Mọi chỉnh sửa của nhóm nằm ở các commit sau đó; xem bằng `git log -- models/<tên>` hoặc `git diff <commit vendor> -- models/<tên>`.

| Thư mục | Paper | Repo gốc | Commit |
|---|---|---|---|
| `models/EMCGCN-ASTE` | EMC-GCN (ACL 2022) | [CCChenhao997/EMCGCN-ASTE](https://github.com/CCChenhao997/EMCGCN-ASTE) | `4af2ca6` |
| `models/GTS` | GTS (Findings of EMNLP 2020) | [NJUNLP/GTS](https://github.com/NJUNLP/GTS) | `bbb5a6c` |
| `models/Span-ASTE` | Span-ASTE (ACL 2021) | [chiayewken/Span-ASTE](https://github.com/chiayewken/Span-ASTE) | `b252f8b` |
| `models/multi-view-prompting` | MvP (ACL 2023) | [ZubinGou/multi-view-prompting](https://github.com/ZubinGou/multi-view-prompting) | `549a2b7` |
## Dữ liệu

Nguồn gốc: `data/ASTE-Data-V2/`, lấy từ thư mục `ASTE-Data-V2-EMNLP2020` của [xuuuluuu/SemEval-Triplet-data](https://github.com/xuuuluuu/SemEval-Triplet-data) (commit `d0df660`).

Mỗi repo mô hình đã kèm sẵn bản V2 ở định dạng riêng, nên không cần chuyển format. Mỗi mô hình đọc đúng thư mục sau:

| Mô hình | Dữ liệu dùng | Không dùng |
|---|---|---|
| EMC-GCN | `models/EMCGCN-ASTE/data/D2/{lap14,res14,res15,res16}` | `data/D1` (bản V1) |
| GTS | `models/EMCGCN-ASTE/data/D2/...` (bản `data/ASTE_DATA_V2` của GTS thiếu trường `id` mà code cần) | `models/GTS/data/{lap14,...}` (bản V1) |
| Span-ASTE | giải nén `models/Span-ASTE/data.zip` → `data/triplet_data/{14lap,...}` | |
| MvP | `models/multi-view-prompting/data/aste/{laptop14,rest14,rest15,rest16}` | |

Kiểm tra mọi bản đi kèm trùng với bản gốc (cùng câu, cùng bộ ba):

```bash
python data/check_data.py
```

| Tập | Train (câu / bộ ba) | Dev | Test |
|---|---|---|---|
| 14lap | 906 / 1460 | 219 / 346 | 328 / 543 |
| 14res | 1266 / 2338 | 310 / 577 | 492 / 994 |
| 15res | 605 / 1013 | 148 / 249 | 322 / 485 |
| 16res | 857 / 1394 | 210 / 339 | 326 / 514 |
