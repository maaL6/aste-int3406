#!/usr/bin/env python3
"""Chấm và tổng hợp kết quả benchmark lại checkpoint trên GPU T4 (Kaggle hoặc Colab).

Đầu vào là output của notebooks/benchmark-t4.py, mỗi nhóm mô hình một thư mục:

    results/benchmark/{emcgcn,gts,mvp,span-aste}/benchmark.json
    results/benchmark/{...}/results/preds/{mô hình}/{tập}/seed{n}.jsonl
    results/benchmark/{...}/results/dmaste/...

Script này tính lại mọi điểm trên máy (không dùng số repo in ra):

* ASTE-Data-V2: chấm bằng eval/aste_eval.py, đối chiếu với file dự đoán đã commit ở results/preds/.
* DMASTE (zero-shot): đáp án lấy từ file test gốc, bỏ bộ ba có thành phần ẩn, giữ câu còn ít nhất
  một bộ ba. So trên văn bản (chữ thường, gộp khoảng trắng, gộp dấu nháy). Mỗi mô hình được chấm
  trên mọi câu nó dự đoán, và trên tập câu chung mà mọi mô hình đều dự đoán.
* Chi phí: trung vị ms/câu qua các lượt, đỉnh bộ nhớ GPU, mức dùng GPU.

    python3 eval/benchmark_report.py --dmaste-raw <thư mục chứa {miền}.txt> --md results/tong-hop/benchmark.md
"""
import argparse
import ast
import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from aste_eval import evaluate_file, prf, read_preds  # noqa: E402

TAPS = ["14lap", "14res", "15res", "16res"]
SEEDS = [0, 1]
DOMAINS = ["electronics", "beauty", "fashion", "home", "book", "pet", "toy", "grocery"]
ASTE_MODELS = [("mvp", "mvp"), ("span-aste", "span-aste"), ("emcgcn", "emcgcn"),
               ("gts-bert", "gts"), ("gts-bilstm", "gts")]      # (mô hình, thư mục nhóm)
DMASTE_MODELS = ["mvp", "span-aste", "emcgcn"]
BASELINES = ["rule", "crf"]
MVP_NAMES = {"14lap": "laptop14", "14res": "rest14", "15res": "rest15", "16res": "rest16"}
POLARITY = {"great": "POS", "bad": "NEG", "ok": "NEU", "POS": "POS", "NEG": "NEG", "NEU": "NEU"}
APOS = re.compile(r"\s+'")


def norm(text):
    """Như aste_eval.normalize, thêm gộp dấu nháy (MvP sinh "wasn't", câu gốc là "was n't")."""
    t = APOS.sub("'", " ".join(str(text).lower().split()))
    return t.replace("' s ", "'s ").replace(" 's", "'s")


def read_jsonl(path):
    with open(str(path), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def mean_half(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return sum(values) / len(values), (max(values) - min(values)) / 2


def cell(values, digits=2):
    m, h = mean_half(values)
    if m is None:
        return "–"
    return "{:.{d}f} ± {:.{d}f}".format(m, h, d=digits) if len(values) > 1 else "{:.{d}f}".format(m, d=digits)


# ------------------------------------------------------------------ ASTE-Data-V2
def pred_sets(path):
    _, preds = read_preds(str(path))
    out = {}
    for rec in preds:
        out[rec["id"]] = frozenset((norm(t["aspect_text"]), norm(t["opinion_text"]), t["sentiment"]) for t in rec["pred"])
    return out


def score_aste(bench):
    rows = []
    for model, group in ASTE_MODELS:
        for tap in TAPS:
            for seed in SEEDS:
                new = bench / group / "results" / "preds" / model / tap / "seed{}.jsonl".format(seed)
                old = ROOT / "results" / "preds" / model / tap / "seed{}.jsonl".format(seed)
                if not new.exists():
                    continue
                s = evaluate_file(str(new), tap)
                row = {"mo_hinh": model, "tap": tap, "seed": seed, "so_cau": s["so_cau"],
                       "p": s["test_p"], "r": s["test_r"], "f1": s["test_f1"], "f1_chi_so": s["test_f1_chi_so"],
                       "f1_cu": None, "lech_f1": None, "cau_khac": None}
                if old.exists():
                    row["f1_cu"] = evaluate_file(str(old), tap)["test_f1"]
                    row["lech_f1"] = row["f1"] - row["f1_cu"]
                    a, b = pred_sets(new), pred_sets(old)
                    row["cau_khac"] = sum(1 for k in a if a[k] != b.get(k))
                rows.append(row)
    return rows


# ------------------------------------------------------------------ DMASTE
def read_dmaste_gold(raw_dir, domain):
    """{số dòng trong file gốc: (tokens, tập bộ ba văn bản)} cho các câu còn bộ ba sau khi bỏ bộ ba ẩn."""
    gold, order = {}, []
    path = Path(raw_dir) / "{}.txt".format(domain)
    for row, line in enumerate(path.read_bytes().decode("utf-8-sig").splitlines()):
        if not line.strip():
            continue
        sentence, annotations = line.split("####")[:2]
        tokens = sentence.strip().split()
        triples = set()
        for aspect, opinion, sentiment in ast.literal_eval(annotations):
            if list(aspect) == [-1] or list(opinion) == [-1]:
                continue
            # chỉ số của DMASTE tính trên câu tách theo một dấu cách
            raw_tokens = sentence.split(" ")
            a = " ".join(raw_tokens[aspect[0]:aspect[-1] + 1])
            o = " ".join(raw_tokens[opinion[0]:opinion[-1] + 1])
            triples.add((norm(a), norm(o), sentiment))
        if triples:
            gold[row] = (tokens, triples)
            order.append(row)
    return gold, order


def dmaste_preds(bench, model, tap, seed, domain, gold, order):
    """{số dòng gốc: tập bộ ba dự đoán}; None nếu thiếu file."""
    base = bench / model / "results" / "dmaste" / model / "{}-seed{}".format(tap, seed)
    out = {}
    if model == "emcgcn":
        path = base / domain / "predictions.jsonl"
        if not path.exists():
            return None
        for rec in read_jsonl(path):
            row = int(rec["id"].rsplit("-", 1)[1])
            assert row in gold and [norm(t) for t in rec["tokens"]] == [norm(t) for t in gold[row][0]], rec["id"]
            out[row] = {(norm(t["aspect_text"]), norm(t["opinion_text"]), t["sentiment"]) for t in rec["pred"]}
        return out
    path = base / ("{}.jsonl".format(domain) if model == "span-aste" else "{}.raw.jsonl".format(domain))
    if not path.exists():
        return None
    recs = read_jsonl(path)
    assert len(recs) == len(order), "{} {} {}: {} câu, đáp án {} câu".format(model, tap, domain, len(recs), len(order))
    for row, rec in zip(order, recs):
        tokens = rec["tokens"] if model == "span-aste" else rec["sent"].split()
        assert norm(" ".join(tokens)) == norm(" ".join(gold[row][0])), "{} {} dòng {} lệch câu".format(model, domain, row)
        if model == "span-aste":
            out[row] = {(norm(t["aspect_text"]), norm(t["opinion_text"]), t["sentiment"]) for t in rec["pred"]}
        else:
            triples = set()
            for _, at, sp, ot in rec["pred"]:
                sp = POLARITY.get(sp)
                both_null = str(at).strip().lower() == "null" and str(ot).strip().lower() == "null"
                if sp is None or both_null:      # như export_preds.py của MvP: bỏ bộ ba rỗng
                    continue
                triples.add((norm(at), norm(ot), sp))
            out[row] = triples
    return out


def micro(gold, preds, rows):
    tp = n_pred = n_gold = 0
    for row in rows:
        g, p = gold[row][1], preds[row]
        tp += len(g & p)
        n_pred += len(p)
        n_gold += len(g)
    return prf(tp, n_pred, n_gold)


def score_dmaste(bench, raw_dir):
    rows, coverage = [], []
    for domain in DOMAINS:
        if not (Path(raw_dir) / "{}.txt".format(domain)).exists():
            continue
        gold, order = read_dmaste_gold(raw_dir, domain)
        loaded = {}
        for model in DMASTE_MODELS:
            for tap in TAPS:
                for seed in SEEDS:
                    preds = dmaste_preds(bench, model, tap, seed, domain, gold, order)
                    if preds is not None:
                        loaded[(model, tap, seed)] = preds
        if not loaded:
            continue
        common = set(order)
        for preds in loaded.values():
            common &= set(preds)
        common = sorted(common)
        coverage.append({"mien": domain, "cau_dap_an": len(order),
                         "bo_ba": sum(len(gold[r][1]) for r in order), "cau_chung": len(common),
                         **{"cau_" + m: max([len(p) for (mm, _, _), p in loaded.items() if mm == m] or [0])
                            for m in DMASTE_MODELS}})
        for (model, tap, seed), preds in sorted(loaded.items()):
            p, r, f1 = micro(gold, preds, sorted(preds))
            cp, cr, cf1 = micro(gold, preds, common)
            rows.append({"mo_hinh": model, "nguon": tap, "seed": seed, "mien": domain, "so_cau": len(preds),
                         "p": p, "r": r, "f1": f1, "so_cau_chung": len(common),
                         "p_chung": cp, "r_chung": cr, "f1_chung": cf1})
    return rows, coverage


# ------------------------------------------------------------------ chi phí
def load_records(bench):
    records = []
    for group in ("mvp", "span-aste", "emcgcn", "gts"):
        path = bench / group / "benchmark.json"
        if path.exists():
            records += json.loads(path.read_text(encoding="utf-8"))
    return records


def cost_table(records, kind):
    groups = defaultdict(list)
    for r in records:
        if r.get("loai") == kind:
            groups[r["mo_hinh"]].append(r)
    out = []
    for model, items in groups.items():
        runs = defaultdict(list)       # một checkpoint (và một miền): các lượt lặp
        for r in items:
            runs[(r["tap"], r["seed"], r.get("mien"))].append(r)
        ms = [statistics.median([x["ms_moi_cau"] for x in v if x.get("ms_moi_cau") is not None])
              for v in runs.values() if any(x.get("ms_moi_cau") is not None for x in v)]

        def col(name, fn=max):
            vals = [x[name] for x in items if x.get(name) is not None]
            return fn(vals) if vals else None
        out.append({
            "mo_hinh": model, "so_lan_chay": len(items), "so_checkpoint": len({k[:2] for k in runs}),
            "ms_moi_cau_tb": statistics.mean(ms) if ms else None,
            "ms_moi_cau_min": min(ms) if ms else None, "ms_moi_cau_max": max(ms) if ms else None,
            "mb_gpu_infer_dinh": col("mb_gpu_infer"), "smi_mb_dinh": col("smi_mb_dinh"),
            "smi_util_tb_khi_ban": col("smi_util_tb_khi_ban", statistics.mean), "smi_util_dinh": col("smi_util_dinh"),
            "trieu_tham_so": col("trieu_tham_so"),
        })
    return out


# ------------------------------------------------------------------ xuất
def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: ("{:.2f}".format(v) if isinstance(v, float) else v) for k, v in r.items()})


def num(v, d=2):
    return "–" if v is None else "{:.{d}f}".format(v, d=d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default=str(ROOT / "results" / "benchmark"))
    ap.add_argument("--dmaste-raw", help="thư mục chứa {miền}.txt (tập test gốc của DMASTE)")
    ap.add_argument("--md", help="ghi báo cáo Markdown ra file này")
    args = ap.parse_args()
    bench = Path(args.bench)
    L = []

    aste = score_aste(bench)
    write_csv(bench / "aste_scores.csv", aste)
    L += ["## 1. ASTE-Data-V2: F1 trên test (%)", "",
          "Trung bình 2 seed ± một nửa khoảng cách giữa hai seed. Chấm bằng `eval/aste_eval.py`, so trên văn bản.", "",
          "| Mô hình | " + " | ".join(TAPS) + " |", "|---|" + "---|" * len(TAPS)]
    for model, _ in ASTE_MODELS:
        vals = [[r["f1"] for r in aste if r["mo_hinh"] == model and r["tap"] == tap] for tap in TAPS]
        if any(vals):
            L.append("| {} | {} |".format(model, " | ".join(cell(v) for v in vals)))
    L += ["", "### Đối chiếu với file dự đoán đã commit", "",
          "| Mô hình | Số checkpoint | Trùng khớp hoàn toàn | Lệch F1 lớn nhất | Số câu khác (tổng) |", "|---|---|---|---|---|"]
    for model, _ in ASTE_MODELS:
        rs = [r for r in aste if r["mo_hinh"] == model and r["lech_f1"] is not None]
        if rs:
            L.append("| {} | {} | {} | {:.2f} | {} |".format(
                model, len(rs), sum(1 for r in rs if r["cau_khac"] == 0),
                max(abs(r["lech_f1"]) for r in rs), sum(r["cau_khac"] for r in rs)))

    records = load_records(bench)
    params = {}                        # số tham số không đổi theo lượt chạy: lấy từ runs.csv nếu lượt đo không ghi
    with open(str(ROOT / "results" / "runs.csv"), encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("trieu_tham_so"):
                params[row["mo_hinh"]] = float(row["trieu_tham_so"])
    gpus = sorted({g for f in bench.glob("*/benchmark-meta.json")
                   for g in json.loads(f.read_text(encoding="utf-8")).get("gpu", [])})
    gpu = ", ".join(gpus) or "không rõ GPU"
    for kind, title in (("aste", "## 2. Chi phí suy luận trên ASTE-Data-V2 ({})".format(gpu)),
                        ("dmaste", "## 4. Chi phí suy luận trên DMASTE ({})".format(gpu))):
        table = cost_table(records, kind)
        for t in table:
            if t["trieu_tham_so"] is None:
                t["trieu_tham_so"] = params.get(t["mo_hinh"])
        write_csv(bench / "cost_{}.csv".format(kind), table)
        block = [title, "",
                 "| Mô hình | ms/câu (TB) | ms/câu (min–max) | Bộ nhớ GPU đỉnh, torch (MB) | Bộ nhớ GPU đỉnh, nvidia-smi (MB) | % GPU khi bận (TB) | Triệu tham số |",
                 "|---|---|---|---|---|---|---|"]
        for t in table:
            block.append("| {} | {} | {}–{} | {} | {} | {} | {} |".format(
                t["mo_hinh"], num(t["ms_moi_cau_tb"]), num(t["ms_moi_cau_min"]), num(t["ms_moi_cau_max"]),
                num(t["mb_gpu_infer_dinh"], 0), num(t["smi_mb_dinh"], 0), num(t["smi_util_tb_khi_ban"], 0),
                num(t["trieu_tham_so"], 1)))
        if kind == "aste":
            L += [""] + block
        else:
            cost_dmaste = block

    if args.dmaste_raw:
        dm, coverage = score_dmaste(bench, args.dmaste_raw)
        write_csv(bench / "dmaste_scores.csv", dm)
        write_csv(bench / "dmaste_coverage.csv", coverage)
        if dm:
            L += ["", "## 3. DMASTE zero-shot: F1 (%) trên tập câu chung", "",
                  "Checkpoint huấn luyện trên ASTE-Data-V2, không huấn luyện thêm. Mỗi ô: trung bình 2 seed ± nửa khoảng cách.", ""]
            for tap in TAPS:
                sub = [r for r in dm if r["nguon"] == tap]
                if not sub:
                    continue
                doms = [d for d in DOMAINS if any(r["mien"] == d for r in sub)]
                L += ["**Nguồn: {}**".format(tap), "", "| Mô hình | " + " | ".join(doms) + " | Trung bình |",
                      "|---|" + "---|" * (len(doms) + 1)]
                for model in DMASTE_MODELS:
                    cols, means = [], []
                    for d in doms:
                        v = [r["f1_chung"] for r in sub if r["mo_hinh"] == model and r["mien"] == d]
                        cols.append(cell(v))
                        if v:
                            means.append(sum(v) / len(v))
                    if means:
                        L.append("| {} | {} | {:.2f} |".format(model, " | ".join(cols), sum(means) / len(means)))
                L.append("")
            L += ["### Số câu được chấm", "", "| Miền | Câu có đáp án | Bộ ba | " +
                  " | ".join(DMASTE_MODELS) + " | Câu chung |", "|---|---|---|" + "---|" * (len(DMASTE_MODELS) + 1)]
            for c in coverage:
                L.append("| {} | {} | {} | {} | {} |".format(
                    c["mien"], c["cau_dap_an"], c["bo_ba"],
                    " | ".join(str(c["cau_" + m]) for m in DMASTE_MODELS), c["cau_chung"]))
            L += [""] + cost_dmaste

    # baseline không học sâu: chạy trên CPU, không có checkpoint, chấm thẳng file ở results/preds/
    base = []
    runs = {}
    with open(str(ROOT / "results" / "runs.csv"), encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            runs[(row["mo_hinh"], row["tap"], row["seed"])] = row
    for model in BASELINES:
        for tap in TAPS:
            path = ROOT / "results" / "preds" / model / tap / "seed0.jsonl"
            if path.exists():
                s = evaluate_file(str(path), tap)
                run = runs.get((model, tap, "0"), {})
                base.append({"mo_hinh": model, "tap": tap, "p": s["test_p"], "r": s["test_r"], "f1": s["test_f1"],
                             "ms_moi_cau": float(run["ms_moi_cau"]) if run.get("ms_moi_cau") else None,
                             "trieu_tham_so": float(run["trieu_tham_so"]) if run.get("trieu_tham_so") else None})
    if base:
        write_csv(bench / "baseline_scores.csv", base)
        L += ["", "## 5. Baseline không học sâu trên ASTE-Data-V2 (CPU)", "",
              "`rule`: luật trên cây cú pháp + từ điển cảm xúc, không huấn luyện. `crf`: CRF + hồi quy logistic. "
              "Không có tính ngẫu nhiên nên chỉ có một lượt (seed 0). Chạy trên CPU; ms/câu lấy từ `runs.csv`, "
              "không gồm thời gian phân tích cú pháp, nên không so trực tiếp được với số đo trên GPU ở mục 2.", "",
              "| Mô hình | " + " | ".join("{} P / R / F1".format(t) for t in TAPS) + " | ms/câu (CPU) | Triệu tham số |",
              "|---|" + "---|" * (len(TAPS) + 2)]
        for model in BASELINES:
            rs = {r["tap"]: r for r in base if r["mo_hinh"] == model}
            if not rs:
                continue
            ms = [r["ms_moi_cau"] for r in rs.values() if r["ms_moi_cau"] is not None]
            pr = [r["trieu_tham_so"] for r in rs.values() if r["trieu_tham_so"] is not None]
            L.append("| {} | {} | {} | {} |".format(
                model,
                " | ".join("{:.2f} / {:.2f} / {:.2f}".format(rs[t]["p"], rs[t]["r"], rs[t]["f1"]) if t in rs else "–"
                           for t in TAPS),
                "{:.2f}–{:.2f}".format(min(ms), max(ms)) if ms else "–",
                "{:.3f}–{:.3f}".format(min(pr), max(pr)) if pr else "0 (không huấn luyện)"))

    text = "\n".join(L) + "\n"
    print(text)
    if args.md:
        Path(args.md).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
