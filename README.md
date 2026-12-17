# So sánh các phương pháp ASTE

Bài tập lớn môn Xử lý ngôn ngữ tự nhiên: so sánh các phương pháp trích xuất bộ ba khía cạnh – ý kiến – cảm xúc (Aspect Sentiment Triplet Extraction) trên ASTE-Data-V2. Bối cảnh, kế hoạch và phân công nằm trong `docs/`.

Mọi mô hình được fine-tune từ backbone pretrained (`bert-base-uncased`, `t5-base`) trên cùng dữ liệu và cùng cách chia train/dev/test. Trọng số backbone không nằm trong repo, code tự tải từ Hugging Face khi chạy.

## Cấu trúc

```
docs/       bối cảnh đề bài, kế hoạch triển khai, phân công, quy ước chung
data/       ASTE-Data-V2 gốc và script kiểm tra dữ liệu
models/     mã nguồn của tác giả (mỗi mô hình một thư mục) và script riêng của từng mô hình
baselines/  baseline không dùng học sâu do nhóm tự viết (luật, CRF)
eval/       script đánh giá chung, phân tích lỗi, báo cáo benchmark
notebooks/  notebook và script chạy trên Kaggle
results/    runs.csv, bảng tổng hợp (tong-hop/), file dự đoán (preds/{mô hình}/{tập}/seed{n}.jsonl), log, benchmark
demo/       ứng dụng Gradio và notebook mở demo trên Colab
report/     báo cáo và slide (LaTeX, PDF)
```

`checkpoints/` (trọng số đã fine-tune) chỉ có ở máy cục bộ, không đưa vào git.

Các file chính, theo thứ tự làm việc:

| Đường dẫn | Nội dung |
|---|---|
| **Quy ước và dữ liệu** | |
| `docs/quy-uoc-chung.md` | Tên gọi, format file dự đoán, cách chấm, cách đo chi phí |
| `data/check_data.py` | Kiểm tra các bản dữ liệu đi kèm mô hình trùng với bản gốc |
| **Đánh giá** | |
| `eval/aste_eval.py` | Script đánh giá chung, hàm ghi file dự đoán và hàm tra `id`; test ở `eval/test_aste_eval.py` |
| `eval/analyze_errors.py` | Công cụ phân tích lỗi dùng chung (B), cách gán loại lỗi ở `eval/error_analysis/README.md` |
| `eval/benchmark_report.py` | Tổng hợp các lượt benchmark thành `results/tong-hop/benchmark.md` |
| **Baseline và mô hình** | |
| `baselines/rule.py`, `baselines/crf.py` | Hai baseline, cách chạy ghi trong `baselines/README.md` |
| `models/GTS/run.sh` | Huấn luyện hoặc dự đoán GTS-BERT, GTS-BiLSTM trên một tập với một seed |
| `models/GTS/predict.py` | Dự đoán bộ ba cho câu tự nhập bằng checkpoint GTS (đặt ở `checkpoints/{mô hình}/{tập}-seed{n}.pt`) |
| `models/EMCGCN-ASTE/import_results.py`, `import_dmaste.py` | Nhập kết quả EMC-GCN tải từ Kaggle vào `results/` và kiểm tra lại điểm |
| `models/Span-ASTE/README.md` | Phần nhóm sửa trong Span-ASTE, kết quả, DMASTE, lỗi điển hình |
| `models/multi-view-prompting/README.md` | Phần nhóm sửa trong MvP, kết quả, ablation, DMASTE |
| **Notebook** | |
| `notebooks/gts-bert.ipynb`, `notebooks/gts-bilstm.ipynb` | Notebook huấn luyện GTS trên Kaggle |
| `notebooks/gts-test-t4.py` | Script Kaggle chạy checkpoint GTS đã lưu trên tập test để đo thời gian suy luận trên T4 |
| `notebooks/emcgcn-smoke.ipynb`, `notebooks/emcgcn.ipynb`, `notebooks/emcgcn-dmaste.ipynb` | EMC-GCN trên Kaggle: chạy thử một epoch, huấn luyện chính thức, DMASTE (đổi `SOURCE_SEED` cho từng seed); gói mã tạo bằng `notebooks/package_emcgcn.py` |
| `notebooks/span-aste.ipynb` | Notebook Span-ASTE trên Kaggle: train (hoặc dùng lại lần train cũ), DMASTE zero-shot và trong miền, ghi runs.csv, phân tích lỗi |
| `notebooks/mvp.ipynb` | Notebook huấn luyện MvP trên Kaggle (train + ablation + DMASTE, gọi `scripts/run_main.sh`) |
| `notebooks/benchmark-t4.py` | Script chạy lại mọi checkpoint để đo chi phí suy luận |
| **Kết quả** | |
| `results/runs.csv` | Nhật ký mọi lần chạy |
| `results/tong-hop/benchmark.md` | Bảng điểm và chi phí của các lượt benchmark |
| `results/tong-hop/mvp-errors.md`, `results/tong-hop/span-aste-errors.md` | Phân tích lỗi MvP và Span-ASTE (nhãn theo quy ước mục 10) |
| `results/tong-hop/mvp-ablation.md` | Bảng F1 theo số góc nhìn K |
| `results/tong-hop/mvp-dmaste.csv`, `results/tong-hop/span-aste-dmaste.csv` | MvP và Span-ASTE trên DMASTE (zero-shot) |
| `results/tong-hop/so-trich-tu-paper.md` | Số của các baseline trích từ paper |
| **Demo và báo cáo** | |
| `demo/app.py` | Demo Gradio cho 7 phương pháp: luật, CRF, GTS-BiLSTM, GTS-BERT, EMC-GCN và MvP chạy trực tiếp trên câu bất kỳ; Span-ASTE chỉ hiện dự đoán lưu sẵn cho câu của tập test |
| `demo/demo-colab.ipynb` | Notebook mở demo trên Google Colab (gọi `demo/colab_setup.sh` rồi `demo/app.py`) |
| `report/report.tex`, `report/slides/slides.tex` | Báo cáo (mẫu ACL) và slide |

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
