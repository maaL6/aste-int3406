
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval" / "error_analysis"))
sys.path.insert(0, str(ROOT / "eval"))

import pandas as pd  # noqa: E402

from analyze import DIM_ORDER, analyze_file  # noqa: E402
from classify import ALL, GOLD_SIDE, SPURIOUS  # noqa: E402

TAPS = ["14lap", "14res", "15res", "16res"]
MAIN_DIMS = ["Độ dài ý kiến", "Độ dài khía cạnh", "Độ dài câu", "Khoảng cách khía cạnh–ý kiến",
             "Nhãn cảm xúc", "Câu có quan hệ một-nhiều"]


def mean_half(values):
    values = list(values)
    return sum(values) / len(values), (max(values) - min(values)) / 2


def pm(values, nd=2):
    m, h = mean_half(values)
    return "{:.{nd}f}".format(m, nd=nd) if len(values) == 1 else "{:.{nd}f} ± {:.{nd}f}".format(m, h, nd=nd)


def collect(models, taps, preds_dir):
    files = []
    for m in models:
        for t in taps:
            found = sorted((preds_dir / m / t).glob("seed*.jsonl"))
            if not found:
                print("  thiếu: {}/{}/{}".format(preds_dir, m, t))
            files += found
    return files


def run(args):
    preds_dir = ROOT / args.preds_dir
    files = collect(args.models, args.taps, preds_dir)
    if not files:
        sys.exit("Không có file dự đoán nào.")
    gold_for = (lambda tap: ROOT / args.gold.format(tap=tap)) if args.gold else (lambda tap: None)

    # cùng một cách so khớp cho mọi file; analyze_file báo lỗi nếu xin "idx" mà file không có chỉ số
    mode = args.mode
    analyses = [analyze_file(f, gold_for(f.parts[-2]), mode) for f in files]

    out = ROOT / args.out
    write_files = not args.compare_only
    if write_files:
        out.mkdir(parents=True, exist_ok=True)
    runs, errs, bds = [], [], []
    for a in analyses:
        s = a.summary
        if write_files:
            tag = "{}_{}_seed{}".format(s["model"], s["tap"], s["seed"])
            a.errors.to_csv(out / "{}_loi.csv".format(tag), index=False, encoding="utf-8-sig")
            a.breakdown.round(2).to_csv(out / "{}_nhom.csv".format(tag), index=False, encoding="utf-8-sig")
            a.confusion.to_csv(out / "{}_nham_lan.csv".format(tag), encoding="utf-8-sig")
        row = {k: s[k] for k in ("model", "tap", "seed", "so_cau", "gold", "pred", "dung", "p", "r", "f1")}
        row.update(s["loi"])
        runs.append(row)
        for c in ALL:
            errs.append({"model": s["model"], "tap": s["tap"], "seed": s["seed"], "loai_loi": c,
                         "so_luong": s["loi"][c]})
        b = a.breakdown.copy()
        b.insert(0, "seed", s["seed"]); b.insert(0, "tap", s["tap"]); b.insert(0, "model", s["model"])
        bds.append(b)
    runs = pd.DataFrame(runs)
    err = (pd.DataFrame(errs).groupby(["model", "tap", "loai_loi"], sort=False)["so_luong"].mean()
           .round(1).reset_index())
    bd = (pd.concat(bds).groupby(["model", "tap", "nhom", "muc"], sort=False)
          .agg(gold=("gold", "mean"), f1=("f1", "mean")).round(2).reset_index())
    if write_files:
        runs.round(2).to_csv(out / "tong_hop_tung_lan.csv", index=False, encoding="utf-8-sig")
        err.to_csv(out / "loai_loi.csv", index=False, encoding="utf-8-sig")
        bd.to_csv(out / "f1_theo_nhom.csv", index=False, encoding="utf-8-sig")

    if write_files and not args.no_charts:
        import plots
        for tap in dict.fromkeys(runs["tap"]):
            plots.compare_errors(err[err["tap"] == tap], tap, out / "loai_loi_{}.png".format(tap))
            b = bd[bd["tap"] == tap]
            dims = [d for d in MAIN_DIMS if d in set(b["nhom"])]
            plots.compare_breakdown(b, tap, out / "f1_theo_nhom_{}.png".format(tap), dims)

    print_console(runs, mode)
    if args.compare_md:
        write_compare(analyses, args)
    if args.md:
        write_md(ROOT / args.md, analyses, runs, bd, mode, args)
        print("Đã ghi", args.md)
    if write_files:
        print("Chi tiết:", out)


def write_compare(analyses, args):
    """So sánh các mô hình trên từng câu của các tập trong --example-taps, dùng mọi seed của mỗi mô hình.

    Ghi file markdown ở --compare-md và, cùng thư mục, một file so_sanh_{tập}.csv cho mỗi tập."""
    import compare
    models = list(dict.fromkeys(a.summary["model"] for a in analyses))
    if len(models) < 2:
        sys.exit("--compare-md cần ít nhất 2 mô hình.")
    md = ROOT / args.compare_md
    md.parent.mkdir(parents=True, exist_ok=True)
    taps = list(dict.fromkeys(a.summary["tap"] for a in analyses))
    tables = {}
    for tap in [t for t in taps if t in args.example_taps] or taps[:1]:
        runs = {m: [a for a in analyses if a.summary["model"] == m and a.summary["tap"] == tap] for m in models}
        if not all(runs.values()):
            print("  bỏ qua {}: không đủ mô hình".format(tap))
            continue
        seeds = sorted({a.summary["seed"] for fs in runs.values() for a in fs})
        df = compare.compare(runs)
        df.to_csv(md.parent / "so_sanh_{}.csv".format(tap), index=False, encoding="utf-8-sig")
        tables[(tap, ", ".join(map(str, seeds)))] = df
    compare.write_md(md, tables, models)
    print("Đã ghi", args.compare_md)


def print_console(runs, mode):
    print("\nSo khớp theo:", "chỉ số" if mode == "idx" else "văn bản")
    cols = ["model", "tap", "seed", "p", "r", "f1"] + ALL
    print(runs[cols].round(2).to_string(index=False))


def write_md(path, analyses, runs, bd, mode, args):
    models = list(dict.fromkeys(runs["model"]))
    taps = list(dict.fromkeys(runs["tap"]))
    L = []
    L.append("# {}\n".format(args.title or "Phân tích lỗi: " + ", ".join(models)))
    L.append("Sinh bởi `eval/analyze_errors.py` (công cụ chung của nhóm) từ file trong `{}`. "
             "Loại lỗi theo `eval/error_analysis/README.md`, so khớp theo **{}**; P/R/F1 khớp với "
             "`eval/aste_eval.py`. Số ghi là trung bình các seed ± một nửa khoảng cách giữa hai seed.\n".format(
                 args.preds_dir, "văn bản" if mode == "text" else "chỉ số"))
    L.append("Cách gán: mỗi bộ ba trong đáp án không được dự đoán đúng nhận đúng một loại trong "
             "{} (tổng = số bộ ba bị lỡ); bộ ba dự đoán sai không gắn với bộ ba nào của đáp án là "
             "*{}*. \"Sai định dạng\" chỉ có ở MvP, không đếm từ file dự đoán.\n".format(
                 ", ".join(GOLD_SIDE), SPURIOUS))

    L.append("## 1. Tổng hợp\n")
    L.append("| Mô hình | Tập | Số seed | P | R | F1 | " + " | ".join(ALL) + " |")
    L.append("|---|---|---|---:|---:|---:|" + "---:|" * len(ALL))
    for (m, t), g in runs.groupby(["model", "tap"], sort=False):
        lost = g[GOLD_SIDE].sum(axis=1)
        cells = []
        for c in ALL:
            v = g[c].mean()
            share = "" if c == SPURIOUS else " ({:.1f}%)".format(100 * (g[c] / lost.where(lost > 0, 1)).mean())
            cells.append("{:.1f}{}".format(v, share))
        L.append("| {} | {} | {} | {} | {} | **{}** | {} |".format(
            m, t, len(g), pm(g["p"]), pm(g["r"]), pm(g["f1"]), " | ".join(cells)))
    L.append("\nPhần trăm trong ngoặc: tỉ lệ trên số bộ ba của đáp án bị lỡ.\n")

    L.append("## 2. F1 theo nhóm\n")
    for t in taps:
        b = bd[bd["tap"] == t]
        L.append("### {}\n".format(t))
        L.append("| Nhóm | Mức | Gold | " + " | ".join(models) + " |")
        L.append("|---|---|---:|" + "---:|" * len(models))
        for dim, order in DIM_ORDER.items():
            for grp in order:
                rows = b[(b["nhom"] == dim) & (b["muc"] == grp)]
                if rows.empty:
                    continue
                vals = []
                for m in models:
                    r = rows[rows["model"] == m]
                    vals.append("{:.1f}".format(r["f1"].iloc[0]) if len(r) else "")
                L.append("| {} | {} | {:.0f} | {} |".format(dim, grp, rows["gold"].iloc[0], " | ".join(vals)))
        L.append("")

    L.append("## 3. Ma trận nhầm lẫn cảm xúc (seed 0, chỉ các cặp khía cạnh–ý kiến đúng)\n")
    for a in analyses:
        if a.summary["seed"] != min(r.summary["seed"] for r in analyses
                                    if r.summary["model"] == a.summary["model"] and r.summary["tap"] == a.summary["tap"]):
            continue
        c = a.confusion
        L.append("**{} · {}**\n".format(a.summary["model"], a.summary["tap"]))
        L.append("| Đáp án \\ Dự đoán | POS | NEG | NEU |\n|---|---:|---:|---:|")
        for s in c.index:
            L.append("| {} | {} |".format(s, " | ".join(str(int(v)) for v in c.loc[s])))
        L.append("")

    L.append("## 4. Ví dụ\n")
    # ví dụ lấy ở các tập trong --example-taps (mặc định 14lap, 14res); không có tập nào thì lấy tập đầu tiên
    ex_taps = [t for t in taps if t in args.example_taps] or taps[:1]
    for a in analyses:
        s = a.summary
        first_seed = min(r.summary["seed"] for r in analyses
                         if r.summary["model"] == s["model"] and r.summary["tap"] == s["tap"])
        if s["seed"] != first_seed or s["tap"] not in ex_taps:
            continue
        L.append("### {} · {} · seed {}\n".format(s["model"], s["tap"], s["seed"]))
        for c in ALL:
            ex = a.errors[a.errors["loai_loi"] == c].head(args.examples)
            if ex.empty:
                continue
            L.append("**{}** ({} trường hợp)\n".format(c, int((a.errors["loai_loi"] == c).sum())))
            for _, r in ex.iterrows():
                if r["du_doan"]:
                    tail = "dự đoán: `{}`{}".format(r["du_doan"], " — " + r["chi_tiet"] if r["chi_tiet"] else "")
                elif r["chi_tiet"]:   # Sai cặp: không có một dự đoán riêng, chi tiết ghi khía cạnh và ý kiến đã đi đâu
                    tail = r["chi_tiet"]
                else:
                    tail = "dự đoán: `—`"
                L.append("- `{}` — {}\n  - đáp án: `{}` · {}".format(r["id"], r["cau"], r["dap_an"] or "—", tail))
            L.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phân tích lỗi ASTE theo quy ước chung của nhóm.")
    ap.add_argument("--models", nargs="+", required=True, help="tên thư mục trong results/preds")
    ap.add_argument("--taps", nargs="+", default=TAPS)
    ap.add_argument("--preds-dir", default="results/preds")
    ap.add_argument("--gold", help="đáp án cho tập ngoài ASTE-Data-V2, có {tap}, đường dẫn tính từ gốc repo")
    ap.add_argument("--mode", choices=["idx", "text"], default="text",
                    help="cách so khớp: text (mặc định, như cột test_f1 của runs.csv) hoặc idx (mọi file phải có chỉ số)")
    ap.add_argument("--out", default="results/error_analysis")
    ap.add_argument("--md", help="ghi báo cáo markdown")
    ap.add_argument("--title")
    ap.add_argument("--examples", type=int, default=3, help="số ví dụ mỗi loại lỗi trong markdown")
    ap.add_argument("--example-taps", nargs="+", default=["14lap", "14res"],
                    help="các tập lấy ví dụ trong markdown (mặc định 14lap 14res)")
    ap.add_argument("--compare-md", help="ghi danh sách câu mà các mô hình dự đoán khác nhau (cần ≥ 2 mô hình); "
                                         "bảng so_sanh_{tập}.csv ghi cùng thư mục")
    ap.add_argument("--compare-only", action="store_true",
                    help="không ghi CSV và biểu đồ vào --out, chỉ ghi --md / --compare-md")
    ap.add_argument("--no-charts", action="store_true")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
