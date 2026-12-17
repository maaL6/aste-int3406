# Span-ASTE

Phần này do nhóm viết; README gốc của tác giả nằm ở cuối file. Mọi chỉnh sửa so với mã gốc (commit `b252f8b` của tác giả) nằm trong các commit `span-aste: ...`.

```bash
# trên Kaggle (GPU T4, Internet): mở notebooks/span-aste.ipynb rồi "Save & Run All". Các lệnh bên trong:
bash models/Span-ASTE/kaggle_setup.sh                                   # Python 3.7 ở /tmp/mc
/tmp/mc/bin/python models/Span-ASTE/run_aste.py --tap 14lap --seed 0     # train + ghi kết quả
/tmp/mc/bin/python models/Span-ASTE/run_aste.py --tap 14lap --seed 0 --from-dir <lần train cũ>   # không train lại
python models/Span-ASTE/prepare_dmaste.py --dmaste /tmp/DMASTE
/tmp/mc/bin/python models/Span-ASTE/run_dmaste.py zeroshot --tap 14lap --seed 0
/tmp/mc/bin/python models/Span-ASTE/run_dmaste.py indomain --domain beauty --seed 0
python models/Span-ASTE/fill_runs_csv.py --dmaste                       # thêm dòng vào results/runs.csv
python eval/analyze_errors.py --models span-aste --out results/error_analysis/span-aste --md results/tong-hop/span-aste-errors.md
```

## 1. Ý tưởng chính

Span-ASTE (Xu, Chia, Bing — ACL 2021) phân loại trực tiếp từng cặp span khía cạnh–ý kiến thay vì gán nhãn từng từ rồi ghép lại. BERT mã hoá câu; mọi span dài tối đa 8 từ được biểu diễn bằng vector từ đầu, từ cuối và độ rộng; *mention module* gán mỗi span là khía cạnh, ý kiến hay không phải; bước cắt tỉa hai kênh giữ top-k span khía cạnh và top-k span ý kiến (k = 0,5 × số từ); *triplet module* ghép từng cặp còn lại (thêm embedding khoảng cách) và phân loại POS/NEG/NEU/không phải. Hai module train đồng thời.

## 2. Thiết lập chạy và những chỗ nhóm đã sửa

Siêu tham số giữ nguyên `training_config/config.jsonnet`: `bert-base-uncased`, 10 epoch, batch 1, learning rate 5e-5 (BERT) và 1e-3 (phần còn lại), chọn epoch có F1 dev cao nhất. Dữ liệu: `data.zip` của repo, đã kiểm tra trùng từng câu và từng bộ ba với `data/ASTE-Data-V2` (cả 12 file). Một GPU T4 trên Kaggle, Python 3.7.10, torch 1.7.0, allennlp 1.2.2, transformers 3.4.0.

| Vấn đề trên Kaggle | Nguyên nhân | Cách xử lý (file) |
|---|---|---|
| `setup.sh` báo lỗi biên dịch, không cài được thư viện nào | Bản mới nhất của `cymem`, `murmurhash` không còn wheel cho Python 3.7 | Ghim phiên bản (`constraints.txt`) |
| `TypeError: Descriptors cannot not be created directly` | protobuf 4.x không tương thích transformers 3.4.0 | Ghim protobuf 3.20.3 (`constraints.txt`) |
| Xung đột botocore | `requirements.txt` ghim botocore nhưng không ghim boto3 | Thêm boto3 1.16.46 (`requirements.txt`) |
| jsonnet không cài được | Không có wheel cho Python 3.7 | Cài từ conda-forge (`kaggle_setup.sh`) |
| `Can't load weights for 'bert-base-uncased'` | transformers 3.4.0 tải trọng số từ `cdn.huggingface.co`, máy chủ đã ngừng | Tải từ huggingface.co và đặt đúng tên file cache; không sửa mã thư viện (`kaggle_setup.sh`) |
| Mã gốc không ghi file dự đoán theo format chung, không đo chi phí | — | `run_aste.py` ghi dự đoán bằng `write_preds`, log, `stats.json` theo mục 6 |

Cách đo chi phí trong `run_aste.py`: `phut_train` lấy `training_duration` trong `metrics.json` của allennlp (từ epoch đầu đến hết epoch cuối, gồm chấm dev); `ms_moi_cau` = (thời gian dự đoán cả tập test − thời gian dự đoán 1 câu) / (số câu − 1), để trừ phần nạp mô hình, batch 1 như mặc định của repo; trước hai lần đo có một lần dự đoán khởi động không tính giờ (lần gọi đầu tiên còn gồm khởi tạo GPU); số tham số đếm `model.parameters()` sau khi nạp `model.tar.gz`; bộ nhớ là `torch.cuda.max_memory_allocated()` khi train xong.

## 3. Kết quả so với paper và lý do chênh lệch

F1 trong bảng là cột `test_f1` của `results/runs.csv`, do `eval/aste_eval.py` chấm (so khớp theo văn bản, 14lap có 541 bộ ba khác nhau). Kaggle T4, các lần chạy ngày 30/11–01/12/2026.

| Tập | dev F1 (s0 / s1) | seed 0 | seed 1 | Nhóm (mean ± nửa khoảng) | Paper (5 seed) | Chênh |
|---|---:|---:|---:|---:|---:|---:|
| 14lap | 60.98 / 60.34 | 58.03 | 58.40 | 58.22 ± 0.18 | 59.38 | −1.16 |
| 14res | 66.12 / 66.37 | 72.69 | 72.32 | 72.51 ± 0.18 | 71.85 | +0.66 |
| 15res | 68.42 / 68.70 | 61.81 | 64.81 | 63.31 ± 1.50 | 63.27 | +0.04 |
| 16res | 71.57 / 72.08 | 68.54 | 69.95 | 69.25 ± 0.71 | 70.26 | −1.01 |

F1 do repo tự in (`test_f1_repo`, đếm theo chỉ số từ) lệch số trên tối đa 0,25 điểm, do khác cách so khớp (chỉ số từ so với văn bản) và repo đếm cả bộ ba trùng lặp còn script chung gộp lại.

Checkpoint do tác giả phát hành cho 14lap đạt 60.40 khi chấm bằng `eval/aste_eval.py` trong cùng môi trường, xác nhận môi trường chạy đúng. Chênh lệch với paper (−1,16 đến +0,66) chưa phân biệt được với dao động giữa các seed: nhóm chỉ chạy 2 seed (paper 5), riêng 15res hai seed lệch nhau 3 điểm; tập test nhỏ (mỗi bộ ba ở 14lap đổi F1 khoảng 0,2 điểm); epoch tốt nhất trên dev dao động 5–9; tính toán trên GPU không tất định hoàn toàn.

**Chi phí** (T4): 110,25 triệu tham số; bộ nhớ GPU tối đa khi train 1.874 MB; train 10 epoch mất 10,1 (15res) đến 20,8 phút (14res). Thời gian suy luận 31,26 ms/câu (batch 1; từ 29,50 đến 35,59 tùy checkpoint), đo lại trên T4 cho cả 8 checkpoint, mỗi checkpoint 3 lượt lấy trung vị (`results/tong-hop/benchmark.md`, các dòng ngày 2026-12-06 trong `results/runs.csv`); bộ nhớ GPU đỉnh khi suy luận 844 MB. Số `ms_moi_cau` ở các dòng train ngày 01/12 (8–18 ms/câu, 14lap seed 0 ra −8,58) bị nhiễu do lần dự đoán đầu tiên còn gồm khởi tạo GPU, không dùng.

## 4. DMASTE

**Zero-shot (theo kế hoạch nhóm, so được với `mvp-dmaste`).** Checkpoint `14lap/seed0` chạy thẳng lên book, pet, toy, grocery, không train lại; bỏ bộ ba có khía cạnh ẩn đúng như `prepare_dmaste.py` của MvP (cùng 260/253/297/299 câu và 663/580/818/765 bộ ba). Kết quả: `results/tong-hop/span-aste-dmaste.csv`, cùng cột với `results/tong-hop/mvp-dmaste.csv`.

| Miền | P | R | F1 |
|---|---:|---:|---:|
| book | 21.74 | 16.59 | 18.82 |
| pet | 18.17 | 19.48 | 18.80 |
| toy | 20.18 | 18.95 | 19.55 |
| grocery | 25.00 | 22.61 | 23.75 |
| Trung bình | | | 20.23 |

F1 giảm từ 58,03 trên test 14lap xuống 18,8–23,8: mô hình học từ vựng khía cạnh của laptop (battery, screen, keyboard) và câu ngắn của ASTE-Data-V2, trong khi câu DMASTE dài hơn nhiều (suy luận cũng chậm hơn: trung bình 48,6 ms/câu so với 31,3 ms/câu trên ASTE-Data-V2, cùng cách đo trong `results/tong-hop/benchmark.md`). Mục 5 cho thấy F1 trên ASTE đã giảm mạnh ở câu dài và ở cặp khía cạnh–ý kiến cách xa nhau, nên mức giảm này phù hợp với phân tích lỗi.

**Bảng trên khác số zero-shot trong báo cáo.** Bảng DMASTE của báo cáo (`report/report.tex`, mục "Kiểm tra khác miền trên DMASTE") lấy từ lần chạy lại checkpoint trong `results/tong-hop/benchmark.md`. Lần đó dùng cả 8 checkpoint (4 tập nguồn × 2 seed) và 8 miền đích, và chỉ chấm trên tập câu mà cả ba mô hình MvP, Span-ASTE, EMC-GCN đều có dự đoán (1.644/2.040 câu còn bộ ba tường minh, khoảng 81%, vì EMC-GCN bỏ các câu vượt 102 BERT token hoặc không căn chỉnh được WordPiece). Với nguồn 14lap, F1 trung bình 8 miền và 2 seed ở đó là 24,20. Bảng trên chỉ dùng checkpoint 14lap seed 0, 4 miền và mọi câu, nên hai bộ số không so trực tiếp được với nhau. Khi so Span-ASTE với các mô hình khác, dùng số trong báo cáo.

**Trong miền (mở rộng).** Cấu hình của paper DMASTE: train riêng từng miền electronics/beauty/fashion/home, giữ khía cạnh ẩn bằng token `[ia]` (bản `ia-dataset` của tác giả DMASTE), rồi đem mô hình dự đoán 4 miền đích. Kết quả: `results/tong-hop/span-aste-dmaste-indomain.csv`. F1 chấm theo văn bản bằng `run_dmaste.py`, trung bình 2 seed ± nửa khoảng:

| Train trên | Test cùng miền | → book | → pet | → toy | → grocery | phút train |
|---|---:|---:|---:|---:|---:|---:|
| beauty | 44.86 ± 1.62 | 36.46 ± 1.99 | 36.62 ± 0.06 | 41.25 ± 0.14 | 39.82 ± 0.58 | 11.0 |
| fashion | 50.48 ± 0.00 | 41.10 ± 1.10 | 41.23 ± 0.34 | 47.76 ± 1.04 | 44.00 ± 0.60 | 16.9 |
| home | 49.51 ± 0.62 | 40.56 ± 1.33 | 42.19 ± 0.18 | 47.19 ± 0.65 | 44.33 ± 0.35 | 21.1 |
| electronics | 48.16 ± 0.31 | 40.41 ± 0.15 | 41.03 ± 0.10 | 47.71 ± 1.06 | 46.11 ± 0.29 | 28.1 |

- F1 trong miền trung bình 48,25; sang miền mới trung bình 42,36, tức mất khoảng 6 điểm. Miền đích khó nhất là book và pet (36–42), dễ nhất là toy (41–48).
- beauty là miền nguồn kém nhất ở mọi miền đích; ba miền còn lại chênh nhau không quá 2 điểm ở hầu hết miền đích, nên dữ liệu train nhiều hơn (electronics) không giúp chuyển miền tốt hơn rõ rệt.
- Precision (43–62) luôn cao hơn recall (28–47): mô hình chủ yếu bỏ sót, giống kết luận ở mục 5.
- So với paper (F1 do repo in ra ở lần chạy đầu): beauty 45.77 so với 46.46, fashion 50.08 so với 50.38; 8 cặp liên miền của beauty và fashion lệch paper từ −0,26 đến +1,88. Số trong bảng thấp hơn F1 repo tối đa khoảng 1,6 điểm vì chấm theo văn bản.
- Không so bảng này với zero-shot: dữ liệu train khác, và ở đây giữ khía cạnh ẩn nên tập test đích có nhiều bộ ba hơn (book 1.067 so với 663).

## 5. Lỗi điển hình

Bảng đầy đủ: `results/tong-hop/span-aste-errors.md`, sinh bằng `eval/analyze_errors.py`; tên loại lỗi theo `eval/error_analysis/README.md`, số là trung bình 2 seed.

| Tập | F1 | Sai biên | Sai cặp | Sai cảm xúc | Bỏ sót | Dự đoán thừa |
|---|---:|---:|---:|---:|---:|---:|
| 14lap | 58.22 ± 0.18 | 24.5 (10.0%) | 5.5 (2.2%) | 60.0 (24.7%) | 155.0 (63.0%) | 95.5 |
| 14res | 72.51 ± 0.18 | 48.5 (16.5%) | 9.5 (3.2%) | 47.5 (16.2%) | 189.0 (64.1%) | 140.0 |
| 15res | 63.31 ± 1.50 | 35.0 (20.2%) | 1.5 (0.9%) | 35.5 (20.5%) | 101.0 (58.4%) | 118.5 |
| 16res | 69.25 ± 0.71 | 29.0 (19.8%) | 6.0 (4.1%) | 46.0 (31.4%) | 65.5 (44.7%) | 105.0 |

Phần trăm: tỉ lệ trên số bộ ba của đáp án bị lỡ.

- **Bỏ sót là lỗi lớn nhất** (45–64% số bộ ba bị lỡ), cộng thêm 95–140 dự đoán thừa mỗi lần chạy. Giới hạn span 8 từ gần như không góp phần (chỉ 4 bộ ba trong bốn tập test có span dài hơn); file dự đoán không cho biết phần còn lại mất ở bước cắt tỉa hay bước phân loại cặp. Sai cặp rất hiếm (1–4%) vì mỗi cặp span được phân loại trực tiếp, không ghép lại từ nhãn từng từ.
- **Sai cảm xúc đứng thứ hai** (16–31%), gần một nửa (46%) rơi vào bộ ba NEU: F1 nhãn NEU chỉ 7,5–23,2 (POS 66–77, NEG 55–63). Trong ma trận nhầm lẫn (seed 0), bộ ba NEU có cặp khía cạnh–ý kiến đúng hầu hết bị gán POS hoặc NEG (14lap 34/40, 15res 15/16, 16res 20/22). NEU chỉ chiếm 2,5–8,6% dữ liệu train và loss không đặt trọng số theo lớp.
- **Ý kiến nhiều từ là điểm yếu lớn nhất về biên**: F1 27,0–50,7, so với 62,3–74,3 khi ý kiến một từ. Span chỉ được biểu diễn qua hai từ đầu mút và độ rộng, nên mô hình hay chọn span ngắn nằm trong span đúng ("more" thay vì "much more", "well" thay vì "responds well"). Khía cạnh nhiều từ cũng thấp hơn (50,5–64,8 so với 63,2–76,5).
- **Khoảng cách và độ dài câu**: F1 giảm từ 67,8–78,2 khi khía cạnh và ý kiến cách nhau 0–1 từ xuống 33,6–51,6 khi cách từ 5 từ trở lên; câu 31–60 từ chỉ đạt 48,0–54,8 so với 68,6–79,7 ở câu tối đa 15 từ.
- **Quan hệ một-nhiều** không làm giảm F1 một cách nhất quán (14res, 15res, 16res thấp hơn tối đa 1,1 điểm hoặc còn cao hơn), trừ 14lap thấp hơn 5 điểm. Điều này khớp với nhận định của paper rằng phân loại theo cặp span xử lý được trường hợp một khía cạnh có nhiều ý kiến.
- 14lap khó nhất: F1 thấp nhất và tỉ lệ Sai cảm xúc cao nhất (24,7%), nhiều câu phủ định hoặc mỉa mai ("I can refute that OSX is FAST" bị gán POS).

---

# README gốc của tác giả

## Span-ASTE: Learning Span-Level Interactions for Aspect Sentiment Triplet Extraction

**\*\*\*\*\* New August 30th, 2022: Featured on YouTube video by Xiaoqing Wan [![YT](https://img.shields.io/youtube/views/rRTvsuGRnJ0?style=social)](https://www.youtube.com/watch?v=rRTvsuGRnJ0) \*\*\*\*\***

**\*\*\*\*\* New March 31th, 2022: Scikit-Style API for Easy Usage \*\*\*\*\***

[![PWC](https://img.shields.io/badge/PapersWithCode-Benchmark-%232cafb1)](https://paperswithcode.com/sota/aspect-sentiment-triplet-extraction-on-aste)
[![Colab](https://img.shields.io/badge/Colab-Code%20Demo-%23fe9f00)](https://colab.research.google.com/drive/1F9zW_nVkwfwIVXTOA_juFDrlPz5TLjpK?usp=sharing)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook%20Demo-important)](https://github.com/chiayewken/Span-ASTE/blob/main/demo.ipynb)

This repository implements our ACL 2021 research paper [Learning Span-Level Interactions for Aspect Sentiment Triplet Extraction](https://aclanthology.org/2021.acl-long.367/). 
Our goal is to extract sentiment triplets of the format `(aspect target, opinion expression and sentiment polarity)`, as shown in the diagram below. 

<img src="https://github.com/chiayewken/Span-ASTE/blob/13a851b166998210a7cd2def5fa4aff20819b54d/assets/task_image.png" width="450" height="150" alt="">

### Installation

- Tested on Python 3.7 (recommended to use a virtual environment such as [Conda](https://docs.conda.io/en/latest/miniconda.html))
- Install data and requirements: `bash setup.sh`
- Training config: [training_config/config.jsonnet](training_config/config.jsonnet)
- Modeling code: [span_model/models/span_model.py](span_model/models/span_model.py)

### Data Format

Our span-based model uses data files where the format for each line contains one input sentence and a list of output triplets.
The following data format is demonstrated in the [sample data file](sample_data.txt):

> sentence#### #### ####[triplet_0, ..., triplet_n]

Each triplet is a tuple that consists of `(span_a, span_b, label)`. Each span is a list. If the span covers a single word, the list will contain only the word index. If the span covers multiple words, the list will contain the index of the first word and last word. For example:

> It also has lots of other Korean dishes that are affordable and just as yummy .#### #### ####[([6, 7], [10], 'POS'), ([6, 7], [14], 'POS')]

For prediction, the data can contain the input sentence only, with an empty list for triplets:

> sentence#### #### ####[]

### Predict Using Model Weights

- First, download and extract [pre-trained weights](https://github.com/chiayewken/Span-ASTE/releases) to `pretrained_dir`
- The input data file `path_in` and output data file `path_out` have the same [data format](#data-format).

```
from wrapper import SpanModel

model = SpanModel(save_dir=pretrained_dir, random_seed=0)
model.predict(path_in, path_out)
```

### Model Training

- Configure the model with save directory and random seed.
- Start training based on the training and validation data which have the same [data format](#data-format).

```
model = SpanModel(save_dir=save_dir, random_seed=random_seed)
model.fit(path_train, path_dev)
```

- To train with multiple random seeds from the command-line, you can use the following command:
- Replace `14lap` for other datasets (eg `14res`, `15res`, `16res`)

```
python aste/wrapper.py run_train_many \
--save_dir_template "outputs/14lap/seed_{}" \
--random_seeds [0,1,2,3,4] \
--path_train data/triplet_data/14lap/train.txt \
--path_dev data/triplet_data/14lap/dev.txt
```

### Model Evaluation

- From the trained model, predict triplets from the test sentences and output into `path_pred`.
- The model includes a scoring function which will provide F1 metric scores for triplet extraction.

```
model.predict(path_in=path_test, path_out=path_pred)
results = model.score(path_pred, path_test)
```

- To evaluate with multiple random seeds from the command-line, you can use the following command:
- Replace `14lap` for other datasets (eg `14res`, `15res`, `16res`)

```
python aste/wrapper.py run_eval_many \
--save_dir_template "outputs/14lap/seed_{}" \
--random_seeds [0,1,2,3,4] \
--path_test data/triplet_data/14lap/test.txt
```

- To run scoring on your own prediction file from command-line, you can use the following command:
- Replace `14lap` for other datasets (eg `14res`, `15res`, `16res`)

```
python aste/wrapper.py run_score --path_pred your_file --path_gold data/triplet_data/14lap/test.txt
```

### Research Citation
If the code is useful for your research project, we appreciate if you cite the following paper:
```
@inproceedings{xu-etal-2021-learning,
    title = "Learning Span-Level Interactions for Aspect Sentiment Triplet Extraction",
    author = "Xu, Lu  and
      Chia, Yew Ken  and
      Bing, Lidong",
    booktitle = "Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)",
    month = aug,
    year = "2021",
    address = "Online",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2021.acl-long.367",
    doi = "10.18653/v1/2021.acl-long.367",
    pages = "4755--4766",
    abstract = "Aspect Sentiment Triplet Extraction (ASTE) is the most recent subtask of ABSA which outputs triplets of an aspect target, its associated sentiment, and the corresponding opinion term. Recent models perform the triplet extraction in an end-to-end manner but heavily rely on the interactions between each target word and opinion word. Thereby, they cannot perform well on targets and opinions which contain multiple words. Our proposed span-level approach explicitly considers the interaction between the whole spans of targets and opinions when predicting their sentiment relation. Thus, it can make predictions with the semantics of whole spans, ensuring better sentiment consistency. To ease the high computational cost caused by span enumeration, we propose a dual-channel span pruning strategy by incorporating supervision from the Aspect Term Extraction (ATE) and Opinion Term Extraction (OTE) tasks. This strategy not only improves computational efficiency but also distinguishes the opinion and target spans more properly. Our framework simultaneously achieves strong performance for the ASTE as well as ATE and OTE tasks. In particular, our analysis shows that our span-level approach achieves more significant improvements over the baselines on triplets with multi-word targets or opinions.",
}
```
