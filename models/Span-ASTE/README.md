# Span-ASTE trong repo nhóm (B)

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
python eval/phan_tich_loi.py --models span-aste --md results/SPANASTE_ERRORS.md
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

Cách đo chi phí trong `run_aste.py`: `phut_train` lấy `training_duration` trong `metrics.json` của allennlp (từ epoch đầu đến hết epoch cuối, gồm chấm dev); `ms_moi_cau` = (thời gian dự đoán cả tập test − thời gian dự đoán 1 câu) / (số câu − 1), để trừ phần nạp mô hình, batch 1 như mặc định của repo; số tham số đếm `model.parameters()` sau khi nạp `model.tar.gz`; bộ nhớ là `torch.cuda.max_memory_allocated()` khi train xong.

## 3. Kết quả so với paper và lý do chênh lệch

Số chính thức (từ `eval/aste_eval.py`) nằm trong `results/runs.csv` sau khi chạy notebook. Bảng dưới là F1 do repo in ra ở lần chạy đầu (Kaggle T4, 30/11/2026), dùng để đối chiếu:

| Tập | seed 0 | seed 1 | Nhóm (F1 repo, mean ± nửa khoảng) | Paper (5 seed) | Chênh |
|---|---:|---:|---:|---:|---:|
| 14lap | 58.19 | 58.43 | 58.31 ± 0.12 | 59.38 | −1.07 |
| 14res | 72.51 | 72.25 | 72.38 ± 0.13 | 71.85 | +0.53 |
| 15res | 61.81 | 64.81 | 63.31 ± 1.50 | 63.27 | +0.04 |
| 16res | 68.35 | 69.70 | 69.03 ± 0.68 | 70.26 | −1.23 |

Checkpoint do tác giả phát hành cho 14lap đạt 60.42 trong cùng môi trường, xác nhận môi trường chạy đúng. Chênh lệch (−1,23 đến +0,53) chưa phân biệt được với dao động giữa các seed: nhóm chỉ chạy 2 seed (paper 5), riêng 15res hai seed lệch nhau 3 điểm; tập test nhỏ (14lap 541 bộ ba khác nhau, mỗi bộ ba đổi F1 khoảng 0,2 điểm); epoch tốt nhất trên dev dao động 5–9; tính toán trên GPU không tất định hoàn toàn.

## 4. DMASTE

**Zero-shot (theo kế hoạch nhóm, so được với `mvp-dmaste`).** Checkpoint `14lap/seed0` chạy thẳng lên book, pet, toy, grocery; bỏ bộ ba có khía cạnh ẩn đúng như `prepare_dmaste.py` của MvP (cùng 260/253/297/299 câu và 663/580/818/765 bộ ba). Kết quả: `results/SPANASTE_DMASTE.csv`, cùng cột với `results/MVP_DMASTE.csv`.

**Trong miền (mở rộng).** Cấu hình của paper DMASTE: train riêng từng miền electronics/beauty/fashion/home, giữ khía cạnh ẩn bằng token `[ia]` (bản `ia-dataset` của tác giả DMASTE), rồi đem mô hình dự đoán 4 miền đích. Kết quả: `results/SPANASTE_DMASTE_INDOMAIN.csv`. Lần chạy đầu (F1 repo, 2 seed): beauty 45.77 ± 0.97 (paper 46.46), fashion 50.08 ± 0.69 (paper 50.38); 8 cặp liên miền lệch paper từ −0,26 đến +1,88. Không so số này với zero-shot vì khác cả dữ liệu train lẫn cách xử lý khía cạnh ẩn.

## 5. Lỗi điển hình

Bảng đầy đủ: `results/SPANASTE_ERRORS.md` (sinh bằng `eval/phan_tich_loi.py`). Các điểm chính từ lần phân tích đầu:

- Lỗi chủ yếu là không tìm ra bộ ba (bỏ sót, dự đoán thừa); ghép sai cặp hiếm, vì mỗi cặp span được phân loại trực tiếp.
- Ý kiến nhiều từ là điểm yếu lớn nhất (F1 27–51, so với 62–74 khi ý kiến một từ): span chỉ được biểu diễn qua hai đầu mút nên khó với cụm phủ định ("not fix"), và bước cắt tỉa chọn nhầm giữa span ngắn và dài chồng nhau ("more" thay vì "much more").
- Nhãn NEU gần như không học được (F1 7,5–23): NEU chỉ chiếm 2,5–8,6% dữ liệu train, loss không đặt trọng số theo lớp.
- F1 giảm mạnh khi khía cạnh cách ý kiến từ 5 từ trở lên (33–51) và khi câu dài, nên dự đoán F1 thấp trên DMASTE (câu dài trung bình khoảng 60 từ).
- Quan hệ một-nhiều không làm giảm F1, đúng như paper nêu.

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
