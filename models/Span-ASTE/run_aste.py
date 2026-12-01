"""Huấn luyện Span-ASTE cho một tập và một seed, rồi ghi kết quả theo quy ước nhóm.

Chạy từ thư mục gốc của repo nhóm bằng Python 3.7 đã dựng bởi kaggle_setup.sh:

    /tmp/mc/bin/python models/Span-ASTE/run_aste.py --tap 14lap --seed 0

Dùng lại một lần train cũ (không train lại; chỉ dự đoán lại tập test để đo thời gian suy luận
và kiểm tra dự đoán trùng với pred.txt cũ):

    /tmp/mc/bin/python models/Span-ASTE/run_aste.py --tap 14lap --seed 0 \
        --from-dir /kaggle/input/<output-cu>/Span-ASTE/outputs/14lap/seed_0 \
        --old-results /kaggle/input/<output-cu>/results_spanaste.jsonl

Ghi ra (docs/quy-uoc-chung.md, mục 3 và 6):
    results/preds/span-aste/{tap}/seed{n}.jsonl        dự đoán tập test, format chung
    results/logs/span-aste/{tap}/seed{n}.log           log huấn luyện của allennlp
    results/logs/span-aste/{tap}/seed{n}.stats.json    dev_f1, phut_train, ms_moi_cau, trieu_tham_so, mb_gpu, test_f1_repo
    outputs/span-aste/{tap}/seed_{n}/weights/model.tar.gz   checkpoint (không commit; đưa lên Kaggle Dataset aste-ckpt-span-aste)

Siêu tham số giữ nguyên training_config/config.jsonnet của tác giả (10 epoch, batch 1, chọn epoch có F1 dev cao nhất).
"""
import argparse
import datetime
import json
import os
import platform
import re
import shutil
import sys
import time
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
ROOT = MODEL_DIR.parent.parent
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(MODEL_DIR / "aste"))
sys.path.insert(0, str(MODEL_DIR))
os.chdir(str(MODEL_DIR))  # wrapper.py đọc training_config/ và span_model/ theo đường dẫn tương đối

import torch  # noqa: E402
from aste_eval import write_preds  # noqa: E402
from data_utils import Data  # noqa: E402
from wrapper import SpanModel  # noqa: E402

DATA_DIR = MODEL_DIR / "aste" / "data" / "triplet_data"


def read_pred_file(path):
    """pred.txt của Span-ASTE -> danh sách bộ ba (a_dau, a_cuoi, o_dau, o_cuoi, nhãn) theo từng câu."""
    data = Data.load_from_full_path(str(path))
    out = []
    for s in data.sentences:
        out.append([(t.t_start, t.t_end, t.o_start, t.o_end, getattr(t.label, "value", t.label)) for t in s.triples])
    return out


def parse_duration(text):
    """'0:15:23.123' hoặc '1 day, 0:01:02' -> phút."""
    if not text:
        return None
    days = 0
    m = re.match(r"(\d+) days?, (.*)", text)
    if m:
        days, text = int(m.group(1)), m.group(2)
    h, mi, se = text.split(":")
    return round(days * 1440 + int(h) * 60 + int(mi) + float(se) / 60, 2)


def count_params(archive):
    from allennlp.models.archival import load_archive
    import span_model.models.span_model  # noqa: F401  (đăng ký "span_model")
    import span_model.data.dataset_readers.span_model  # noqa: F401
    model = load_archive(str(archive), cuda_device=-1).model
    return round(sum(p.numel() for p in model.parameters()) / 1e6, 3)


def predict_and_time(model, path_test, path_pred, work):
    """Dự đoán tập test. Thời gian suy luận không gồm nạp mô hình: dự đoán trước 1 câu (nạp mô hình + 1 câu),
    rồi cả tập; ms/câu = (t_cả_tập - t_1_câu) / (số câu - 1). Batch 1 là mặc định của repo khi dự đoán."""
    lines = open(str(path_test), encoding="utf-8").readlines()
    one = work / "one_sentence.txt"
    one.write_text(lines[0], encoding="utf-8")
    t0 = time.time()
    model.predict(path_in=str(one), path_out=str(work / "one_pred.txt"))
    t_one = time.time() - t0
    t0 = time.time()
    model.predict(path_in=str(path_test), path_out=str(path_pred))
    t_full = time.time() - t0
    return round(1000 * (t_full - t_one) / max(len(lines) - 1, 1), 2)


def clean_log(src, dst):
    """Bỏ thanh tiến trình (tqdm) khỏi log của allennlp, giữ dòng cuối của mỗi thanh."""
    if not Path(src).exists():
        return False
    keep = []
    for line in open(str(src), encoding="utf-8", errors="replace"):
        line = line.rstrip("\n").split("\r")[-1]
        if line.strip():
            keep.append(line)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_text("\n".join(keep) + "\n", encoding="utf-8")
    return True


def main():
    ap = argparse.ArgumentParser(description="Span-ASTE: train + ghi kết quả theo quy ước nhóm")
    ap.add_argument("--tap", required=True, choices=["14lap", "14res", "15res", "16res"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--from-dir", help="thư mục một lần train cũ (chứa weights/model.tar.gz và pred.txt)")
    ap.add_argument("--old-results", help="results_spanaste.jsonl cũ, để lấy bộ nhớ GPU đã đo lúc train")
    ap.add_argument("--keep-th", action="store_true", help="giữ các file .th (mặc định xoá, chỉ giữ model.tar.gz)")
    args = ap.parse_args()

    tap, seed = args.tap, args.seed
    path_train, path_dev, path_test = (DATA_DIR / tap / "{}.txt".format(s) for s in ("train", "dev", "test"))
    out_pred = ROOT / "results" / "preds" / "span-aste" / tap / "seed{}.jsonl".format(seed)
    out_log = ROOT / "results" / "logs" / "span-aste" / tap / "seed{}.log".format(seed)
    out_stats = out_log.with_name("seed{}.stats.json".format(seed))
    notes = []

    if args.from_dir:
        # /kaggle/input chỉ đọc, mà SpanModel.predict ghi temp_data/ vào thư mục mô hình: chép sang outputs/
        save_dir = ROOT / "outputs" / "span-aste" / tap / "seed_{}".format(seed)
        if save_dir.exists():
            shutil.rmtree(str(save_dir))
        shutil.copytree(str(args.from_dir), str(save_dir), ignore=shutil.ignore_patterns("temp_data", "*.th"))
        mb_gpu = None
        if args.old_results:
            for line in open(args.old_results, encoding="utf-8"):
                r = json.loads(line)
                if r.get("dataset") == tap and r.get("seed") == seed and r.get("peak_gpu_gb") is not None:
                    mb_gpu = round(r["peak_gpu_gb"] * 1024, 1)
        notes.append("dùng lại lần train trước, dự đoán lại tập test để đo ms/câu")
    else:
        save_dir = ROOT / "outputs" / "span-aste" / tap / "seed_{}".format(seed)
        if save_dir.exists():
            shutil.rmtree(str(save_dir))  # wrapper.run_train bỏ qua thư mục đã có, nên xoá lần chạy dở
        torch.cuda.reset_peak_memory_stats()
        wall = time.time()
        SpanModel(save_dir=str(save_dir), random_seed=seed).fit(str(path_train), str(path_dev))
        wall = (time.time() - wall) / 60
        mb_gpu = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)

    weights = save_dir / "weights"
    metrics = json.load(open(str(weights / "metrics.json"), encoding="utf-8"))
    phut_train = parse_duration(metrics.get("training_duration"))
    if phut_train is None and not args.from_dir:
        phut_train = round(wall, 2)
        notes.append("phut_train đo bằng đồng hồ quanh fit(), gồm cả nạp dữ liệu")

    model = SpanModel(save_dir=str(save_dir), random_seed=seed)
    work = ROOT / "outputs" / "span-aste" / "tmp_predict"
    work.mkdir(parents=True, exist_ok=True)
    new_pred = work / "{}_seed{}_pred.txt".format(tap, seed)
    ms = predict_and_time(model, path_test, new_pred, work)
    preds = read_pred_file(new_pred)
    if args.from_dir and (save_dir / "pred.txt").exists():
        old = read_pred_file(save_dir / "pred.txt")
        same = [sorted(a) == sorted(b) for a, b in zip(old, preds)]
        if not all(same):
            notes.append("dự đoán lại khác pred.txt cũ ở {} câu; dùng bản cũ".format(same.count(False)))
            preds, new_pred = old, save_dir / "pred.txt"
        else:
            notes.append("dự đoán lại trùng khớp pred.txt cũ")
    test_f1_repo = round(100 * SpanModel.score(str(new_pred), str(path_test))["score"], 2)
    write_preds(str(out_pred), tap, preds)

    clean_log(weights / "out.log", out_log)
    stats = {
        "dev_f1": round(100 * metrics["best_validation_MEAN__relation_f1"], 2),
        "best_epoch": metrics.get("best_epoch"),
        "phut_train": phut_train,
        "ms_moi_cau": ms,
        "trieu_tham_so": count_params(weights / "model.tar.gz"),
        "mb_gpu": mb_gpu,
        "test_f1_repo": test_f1_repo,
        "n_test": len(preds),
        "ngay": datetime.date.today().isoformat(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "ghi_chu": "; ".join(notes),
    }
    out_stats.parent.mkdir(parents=True, exist_ok=True)
    out_stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.keep_th:
        for f in weights.glob("*.th"):
            f.unlink()
    print(json.dumps(dict(tap=tap, seed=seed, **stats), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
