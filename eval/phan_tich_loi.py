"""Công cụ phân tích lỗi dùng chung (B). Loại lỗi theo docs/quy-uoc-chung.md mục 10.

Đọc file dự đoán đúng format chung ở results/preds/{mô hình}/{tập}/seed{n}.jsonl, nên P/R/F1 khớp
đúng với eval/aste_eval.py. Cách gán loại lỗi: xem eval/error_analysis/classify.py.

Chạy từ thư mục gốc của repo (Python 3.8+, cần pandas và matplotlib):

    # một mô hình, 4 tập, ghi báo cáo markdown
    python eval/phan_tich_loi.py --models span-aste --md results/SPANASTE_ERRORS.md

    # so sánh chéo trên 14lap và 14res (so trên văn bản, vì mvp không có chỉ số)
    python eval/phan_tich_loi.py --models span-aste emcgcn mvp gts-bert gts-bilstm rule crf \
        --taps 14lap 14res --md results/PHAN_TICH_LOI.md

    # tập ngoài ASTE-Data-V2 (DMASTE): chỉ rõ file đáp án, {tap} được thay bằng tên tập
    python eval/phan_tich_loi.py --models span-aste-dmaste --taps book pet toy grocery \
        --gold "models/Span-ASTE/aste/data/dmaste_zs/{tap}/test.txt" --md results/SPANASTE_DMASTE_ERRORS.md

Kết quả chi tiết (CSV, biểu đồ) ghi vào --out (mặc định results/error_analysis/).
"""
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

    # cách so khớp chung cho mọi file: chỉ số chỉ khi mọi file đều có chỉ số
    mode = args.mode
    analyses = []
    for f in files:
        tap = f.parts[-2]
        analyses.append(analyze_file(f, gold_for(tap), None))
    if mode is None:
        mode = "idx" if all(a.mode == "idx" for a in analyses) and not args.text else "text"
    analyses = [a if a.mode == mode else analyze_file(a.path, gold_for(a.meta["tap"]), mode) for a in analyses]

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    runs, errs, bds = [], [], []
    for a in analyses:
        s = a.summary
        tag = "{}_{}_seed{}".format(s["model"], s["tap"], s["seed"])
        a.errors.to_csv(out / "{}_loi.csv".format(tag), index=False, encoding="utf-8-sig")
        a.breakdown.to_csv(out / "{}_nhom.csv".format(tag), index=False, encoding="utf-8-sig")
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
    runs.to_csv(out / "tong_hop_tung_lan.csv", index=False, encoding="utf-8-sig")
    err = (pd.DataFrame(errs).groupby(["model", "tap", "loai_loi"], sort=False)["so_luong"].mean()
           .round(1).reset_index())
    bd = (pd.concat(bds).groupby(["model", "tap", "nhom", "muc"], sort=False)
          .agg(gold=("gold", "mean"), f1=("f1", "mean")).round(2).reset_index())
    err.to_csv(out / "loai_loi.csv", index=False, encoding="utf-8-sig")
    bd.to_csv(out / "f1_theo_nhom.csv", index=False, encoding="utf-8-sig")

    if not args.no_charts:
        import plots
        for tap in dict.fromkeys(runs["tap"]):
            plots.compare_errors(err[err["tap"] == tap], tap, out / "loai_loi_{}.png".format(tap))
            b = bd[bd["tap"] == tap]
            dims = [d for d in MAIN_DIMS if d in set(b["nhom"])]
            plots.compare_breakdown(b, tap, out / "f1_theo_nhom_{}.png".format(tap), dims)

    print_console(runs, mode)
    if args.md:
        write_md(ROOT / args.md, analyses, runs, bd, mode, args)
        print("Đã ghi", args.md)
    print("Chi tiết:", out)


def print_console(runs, mode):
    print("\nSo khớp theo:", "chỉ số" if mode == "idx" else "văn bản")
    cols = ["model", "tap", "seed", "p", "r", "f1"] + ALL
    print(runs[cols].to_string(index=False))


def write_md(path, analyses, runs, bd, mode, args):
    models = list(dict.fromkeys(runs["model"]))
    taps = list(dict.fromkeys(runs["tap"]))
    L = []
    L.append("# {}\n".format(args.title or "Phân tích lỗi: " + ", ".join(models)))
    L.append("Sinh bởi `eval/phan_tich_loi.py` (công cụ chung của nhóm) từ file trong `{}`. "
             "Loại lỗi theo `docs/quy-uoc-chung.md` mục 10, so khớp theo **{}**; P/R/F1 khớp với "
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
    for a in analyses:
        s = a.summary
        if s["seed"] != 0 or s["tap"] != taps[0]:
            continue
        L.append("### {} · {} · seed 0\n".format(s["model"], s["tap"]))
        for c in ALL:
            ex = a.errors[a.errors["loai_loi"] == c].head(args.examples)
            if ex.empty:
                continue
            L.append("**{}** ({} trường hợp)\n".format(c, int((a.errors["loai_loi"] == c).sum())))
            for _, r in ex.iterrows():
                extra = " — {}".format(r["chi_tiet"]) if r["chi_tiet"] else ""
                L.append("- `{}` — {}\n  - đáp án: `{}` · dự đoán: `{}`{}".format(
                    r["id"], r["cau"], r["dap_an"] or "—", r["du_doan"] or "—", extra))
            L.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phân tích lỗi ASTE theo quy ước chung của nhóm.")
    ap.add_argument("--models", nargs="+", required=True, help="tên thư mục trong results/preds")
    ap.add_argument("--taps", nargs="+", default=TAPS)
    ap.add_argument("--preds-dir", default="results/preds")
    ap.add_argument("--gold", help="đáp án cho tập ngoài ASTE-Data-V2, có {tap}, đường dẫn tính từ gốc repo")
    ap.add_argument("--mode", choices=["idx", "text"], help="ép cách so khớp (mặc định: văn bản)")
    ap.add_argument("--text", action="store_true", default=True, help=argparse.SUPPRESS)
    ap.add_argument("--out", default="results/error_analysis")
    ap.add_argument("--md", help="ghi báo cáo markdown")
    ap.add_argument("--title")
    ap.add_argument("--examples", type=int, default=3, help="số ví dụ mỗi loại lỗi trong markdown")
    ap.add_argument("--no-charts", action="store_true")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
