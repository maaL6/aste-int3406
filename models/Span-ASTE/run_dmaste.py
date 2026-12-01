"""Span-ASTE trên DMASTE. Cần chạy prepare_dmaste.py trước. Chạy từ gốc repo bằng Python 3.7.

1. Zero-shot (kế hoạch nhóm, so được với mvp-dmaste): checkpoint train trên ASTE-Data-V2 chạy thẳng
   lên 4 miền đích, không train lại, bỏ bộ ba có khía cạnh ẩn.

    /tmp/mc/bin/python models/Span-ASTE/run_dmaste.py zeroshot --tap 14lap --seed 0
    # checkpoint nằm chỗ khác (vd. output Kaggle cũ, chỉ đọc):
    /tmp/mc/bin/python models/Span-ASTE/run_dmaste.py zeroshot --tap 14lap --seed 0 --model-dir /kaggle/input/.../outputs/14lap/seed_0

   Ghi: results/preds/span-aste-dmaste/{miền}/seed{n}.jsonl, results/logs/span-aste-dmaste/{miền}/seed{n}.stats.json,
        results/SPANASTE_DMASTE.csv (cùng cột với results/MVP_DMASTE.csv).

2. Trong miền (mở rộng, cấu hình của paper DMASTE: train riêng từng miền, giữ khía cạnh ẩn qua token [ia]),
   rồi đem mô hình đó dự đoán 4 miền đích (liên miền):

    /tmp/mc/bin/python models/Span-ASTE/run_dmaste.py indomain --domain beauty --seed 0
    # dùng lại lần chạy cũ (thư mục có pred.txt và pred_dm_{miền}.txt), không cần GPU:
    /tmp/mc/bin/python models/Span-ASTE/run_dmaste.py indomain --domain beauty --seed 0 --from-dir /kaggle/input/.../outputs/dm_beauty/seed_0

   Ghi: results/preds/span-aste-dmaste-ia/{miền}/seed{n}.jsonl, .../{nguồn}-to-{đích}/seed{n}.jsonl,
        một dòng mỗi cặp vào results/SPANASTE_DMASTE_INDOMAIN.csv.

Chấm như models/multi-view-prompting/eval_dmaste.py: so trên văn bản (chữ thường, gộp khoảng trắng),
trong một câu các bộ ba có cùng văn bản tính là một, P/R/F1 gộp trên cả tập. Khía cạnh ẩn mang văn bản "[ia]".
"""
import argparse
import ast
import csv
import datetime
import json
import shutil
import sys
import time
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
ROOT = MODEL_DIR.parent.parent
sys.path.insert(0, str(MODEL_DIR))
from run_aste import DATA_DIR, count_params, parse_duration, predict_and_time, read_pred_file  # noqa: E402  (đổi cwd)
from wrapper import SpanModel  # noqa: E402

import torch  # noqa: E402

TARGET = ["book", "pet", "toy", "grocery"]
IN_DOMAIN = ["electronics", "beauty", "fashion", "home"]
ZS = MODEL_DIR / "aste" / "data" / "dmaste_zs"
IA = MODEL_DIR / "aste" / "data" / "dmaste_ia"


def norm(t):
    return " ".join(t.lower().split())


def read_gold(path):
    out = []
    for line in open(str(path), encoding="utf-8"):
        if line.strip():
            sent, trip = line.rstrip("\n").split("#### #### ####")
            out.append((sent.split(" "), [(a[0], a[-1], o[0], o[-1], s) for a, o, s in ast.literal_eval(trip)]))
    return out


def as_text(tokens, t):
    a0, a1, o0, o1, s = t
    return (norm(" ".join(tokens[a0:a1 + 1])), norm(" ".join(tokens[o0:o1 + 1])), s)


def score(gold, preds):
    tp = n_pred = n_gold = 0
    for (tokens, g), p in zip(gold, preds):
        gs, ps = {as_text(tokens, t) for t in g}, {as_text(tokens, t) for t in p}
        tp += len(gs & ps); n_pred += len(ps); n_gold += len(gs)
    pr = 100.0 * tp / n_pred if n_pred else 0.0
    rc = 100.0 * tp / n_gold if n_gold else 0.0
    return {"p": round(pr, 2), "r": round(rc, 2), "f1": round(2 * pr * rc / (pr + rc), 2) if pr + rc else 0.0,
            "gold": n_gold, "pred": n_pred, "so_cau": len(gold)}


def write_jsonl(path, prefix, gold, preds):
    """Cùng format với file dự đoán chung (mục 4), id = dmaste-{miền}-test-{dòng}."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path), "w", encoding="utf-8") as f:
        for i, ((tokens, _), p) in enumerate(zip(gold, preds)):
            rec = []
            for a0, a1, o0, o1, s in sorted(set(p)):
                rec.append({"aspect": [a0, a1], "opinion": [o0, o1], "sentiment": s,
                            "aspect_text": " ".join(tokens[a0:a1 + 1]), "opinion_text": " ".join(tokens[o0:o1 + 1])})
            f.write(json.dumps({"id": "{}-test-{}".format(prefix, i), "tokens": tokens, "pred": rec}, ensure_ascii=False) + "\n")


def writable_copy(src, dst):
    if Path(src).resolve() == Path(dst).resolve():
        return Path(dst)
    if Path(dst).exists():
        shutil.rmtree(str(dst))
    shutil.copytree(str(src), str(dst), ignore=shutil.ignore_patterns("temp_data", "*.th"))
    return Path(dst)


def zeroshot(args):
    src = "{}/seed{}".format(args.tap, args.seed)
    model_dir = Path(args.model_dir) if args.model_dir else ROOT / "outputs" / "span-aste" / args.tap / "seed_{}".format(args.seed)
    model_dir = writable_copy(model_dir, ROOT / "outputs" / "span-aste-dmaste" / "model_{}_seed{}".format(args.tap, args.seed))
    model = SpanModel(save_dir=str(model_dir), random_seed=args.seed)
    params = count_params(model_dir / "weights" / "model.tar.gz")
    work = ROOT / "outputs" / "span-aste-dmaste" / "tmp"
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in TARGET:
        test = ZS / d / "test.txt"
        gold = read_gold(test)
        torch.cuda.reset_peak_memory_stats()
        out = work / "{}_seed{}_pred.txt".format(d, args.seed)
        ms = predict_and_time(model, test, out, work)
        mb = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
        preds = read_pred_file(out)
        sc = score(gold, preds)
        repo = round(100 * SpanModel.score(str(out), str(test))["score"], 2)
        write_jsonl(ROOT / "results" / "preds" / "span-aste-dmaste" / d / "seed{}.jsonl".format(args.seed), "dmaste-" + d, gold, preds)
        st = {"nguon": src, "test_p": sc["p"], "test_r": sc["r"], "test_f1": sc["f1"], "test_f1_repo": repo,
              "ms_moi_cau": ms, "trieu_tham_so": params, "mb_gpu": mb, "so_cau": sc["so_cau"],
              "ngay": datetime.date.today().isoformat(), "ghi_chu": ""}
        p = ROOT / "results" / "logs" / "span-aste-dmaste" / d / "seed{}.stats.json".format(args.seed)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
        rows.append(dict(domain=d, **sc))
        print("{:<8} câu {:4d} gold {:4d} pred {:4d}  P {:6.2f} R {:6.2f} F1 {:6.2f}  ({} ms/câu)".format(
            d, sc["so_cau"], sc["gold"], sc["pred"], sc["p"], sc["r"], sc["f1"], ms))
    out_csv = ROOT / "results" / ("SPANASTE_DMASTE.csv" if args.seed == 0 else "SPANASTE_DMASTE_seed{}.csv".format(args.seed))
    with open(str(out_csv), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "so_cau", "gold", "p", "r", "f1", "pred"])
        for r in rows:
            w.writerow([r["domain"], r["so_cau"], r["gold"], "{:.2f}".format(r["p"]), "{:.2f}".format(r["r"]),
                        "{:.2f}".format(r["f1"]), r["pred"]])
    print("Đã ghi", out_csv.relative_to(ROOT), "(nguồn: checkpoint {})".format(src))


def indomain(args):
    dom, seed = args.domain, args.seed
    run_dir = ROOT / "outputs" / "span-aste-dmaste-ia" / dom / "seed_{}".format(seed)
    stats = {}
    if args.from_dir:
        run_dir = writable_copy(args.from_dir, run_dir)
        pairs = [(dom, run_dir / "pred.txt")] + [(t, run_dir / "pred_dm_{}.txt".format(t)) for t in TARGET]
        stats["mb_gpu"] = None
    else:
        if run_dir.exists():
            shutil.rmtree(str(run_dir))
        torch.cuda.reset_peak_memory_stats()
        SpanModel(save_dir=str(run_dir), random_seed=seed).fit(str(IA / dom / "train.txt"), str(IA / dom / "dev.txt"))
        stats["mb_gpu"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
        model = SpanModel(save_dir=str(run_dir), random_seed=seed)
        pairs = []
        for t in [dom] + TARGET:
            out = run_dir / ("pred.txt" if t == dom else "pred_dm_{}.txt".format(t))
            model.predict(path_in=str(IA / t / "test.txt"), path_out=str(out))
            pairs.append((t, out))
        for f in (run_dir / "weights").glob("*.th"):
            f.unlink()
    metrics = json.load(open(str(run_dir / "weights" / "metrics.json"), encoding="utf-8"))
    phut = parse_duration(metrics.get("training_duration"))
    out_csv = ROOT / "results" / "SPANASTE_DMASTE_INDOMAIN.csv"
    new_file = not out_csv.exists()
    with open(str(out_csv), "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["nguon", "dich", "seed", "so_cau", "gold", "p", "r", "f1", "pred", "dev_f1", "phut_train", "mb_gpu"])
        for t, path in pairs:
            if not path.exists():
                print("thiếu", path)
                continue
            gold = read_gold(IA / t / "test.txt")
            preds = read_pred_file(path)
            sc = score(gold, preds)
            name = dom if t == dom else "{}-to-{}".format(dom, t)
            write_jsonl(ROOT / "results" / "preds" / "span-aste-dmaste-ia" / name / "seed{}.jsonl".format(seed),
                        "dmaste-ia-" + t, gold, preds)
            w.writerow([dom, t, seed, sc["so_cau"], sc["gold"], sc["p"], sc["r"], sc["f1"], sc["pred"],
                        round(100 * metrics["best_validation_MEAN__relation_f1"], 2), phut, stats["mb_gpu"]])
            print("{:<12} -> {:<12} seed {}  P {:6.2f} R {:6.2f} F1 {:6.2f}".format(dom, t, seed, sc["p"], sc["r"], sc["f1"]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    z = sub.add_parser("zeroshot")
    z.add_argument("--tap", default="14lap", choices=["14lap", "14res", "15res", "16res"])
    z.add_argument("--seed", type=int, default=0)
    z.add_argument("--model-dir")
    i = sub.add_parser("indomain")
    i.add_argument("--domain", required=True, choices=IN_DOMAIN)
    i.add_argument("--seed", type=int, required=True)
    i.add_argument("--from-dir")
    args = ap.parse_args()
    if args.cmd == "zeroshot":
        zeroshot(args)
    elif args.cmd == "indomain":
        indomain(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
