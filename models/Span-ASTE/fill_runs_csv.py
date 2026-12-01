"""Thêm các lần chạy Span-ASTE vào results/runs.csv (docs/quy-uoc-chung.md, mục 7).

Số test lấy từ script đánh giá chung (eval/aste_eval.py), các số chi phí lấy từ
results/logs/{mô hình}/{tập}/seed{n}.stats.json do run_aste.py / run_dmaste.py ghi.
Chỉ dùng thư viện chuẩn. Chạy từ gốc repo:

    python models/Span-ASTE/fill_runs_csv.py                 # span-aste trên 4 tập ASTE-Data-V2
    python models/Span-ASTE/fill_runs_csv.py --dmaste        # thêm cả các dòng span-aste-dmaste (zero-shot)

Dòng đã có (cùng mô hình, tập, seed, người chạy) thì bỏ qua; muốn ghi thêm dòng chạy lại thì --append.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from aste_eval import DATASETS, evaluate_file  # noqa: E402

RUNS = ROOT / "results" / "runs.csv"
COLS = ["mo_hinh", "tap", "seed", "nguoi_chay", "ngay", "commit", "dev_f1", "test_p", "test_r", "test_f1",
        "test_f1_chi_so", "test_f1_repo", "phut_train", "ms_moi_cau", "trieu_tham_so", "mb_gpu", "ghi_chu"]
NOTE_ASTE = ("siêu tham số mặc định của tác giả (10 epoch, batch 1, chọn F1 dev cao nhất); Python 3.7.10 dựng bằng "
             "models/Span-ASTE/kaggle_setup.sh; ms_moi_cau: dự đoán 1 câu trước để trừ thời gian nạp mô hình, batch 1")
NOTE_DM = ("zero-shot: checkpoint {src} train trên ASTE-Data-V2 chạy thẳng lên DMASTE, không train lại; "
           "bỏ bộ ba có khía cạnh ẩn (giống mvp-dmaste); chấm trên văn bản bằng models/Span-ASTE/run_dmaste.py")


def git_commit():
    try:
        h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT)).decode().strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "models", "eval"], cwd=str(ROOT)).strip()
        return h + (" + thay đổi chưa commit" if dirty else "")
    except Exception:
        return ""


def fmt(x):
    return "" if x is None else ("{:.2f}".format(x) if isinstance(x, float) else str(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nguoi-chay", default="B")
    ap.add_argument("--dmaste", action="store_true")
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()

    with open(str(RUNS), encoding="utf-8") as f:
        existing = list(csv.DictReader(f))
    have = {(r["mo_hinh"], r["tap"], r["seed"], r["nguoi_chay"]) for r in existing}
    commit = git_commit()
    new = []

    models = ["span-aste"] + (["span-aste-dmaste"] if args.dmaste else [])
    for model in models:
        for stats_path in sorted((ROOT / "results" / "logs" / model).glob("*/seed*.stats.json")):
            tap, seed = stats_path.parent.name, stats_path.name.split(".")[0][4:]
            st = json.loads(stats_path.read_text(encoding="utf-8"))
            if (model, tap, seed, args.nguoi_chay) in have and not args.append:
                print("đã có, bỏ qua:", model, tap, seed)
                continue
            if model == "span-aste":
                if tap not in DATASETS:
                    continue
                ev = evaluate_file(ROOT / "results" / "preds" / model / tap / "seed{}.jsonl".format(seed), tap)
                p, r, f1, f1_idx = ev["test_p"], ev["test_r"], ev["test_f1"], ev["test_f1_chi_so"]
                note = NOTE_ASTE
            else:
                p, r, f1, f1_idx = st["test_p"], st["test_r"], st["test_f1"], None
                note = NOTE_DM.format(src=st.get("nguon", "?"))
            if st.get("ghi_chu"):
                note += "; " + st["ghi_chu"]
            new.append({"mo_hinh": model, "tap": tap, "seed": seed, "nguoi_chay": args.nguoi_chay,
                        "ngay": st.get("ngay", ""), "commit": commit, "dev_f1": fmt(st.get("dev_f1")),
                        "test_p": fmt(p), "test_r": fmt(r), "test_f1": fmt(f1), "test_f1_chi_so": fmt(f1_idx),
                        "test_f1_repo": fmt(st.get("test_f1_repo")), "phut_train": fmt(st.get("phut_train")),
                        "ms_moi_cau": fmt(st.get("ms_moi_cau")), "trieu_tham_so": fmt(st.get("trieu_tham_so")),
                        "mb_gpu": fmt(st.get("mb_gpu")), "ghi_chu": note})

    if new:
        with open(str(RUNS), "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            for row in new:
                w.writerow(row)
    for row in new:
        print("thêm:", row["mo_hinh"], row["tap"], row["seed"], "F1", row["test_f1"])
    print("Đã thêm {} dòng vào {}".format(len(new), RUNS.relative_to(ROOT)))


if __name__ == "__main__":
    main()
