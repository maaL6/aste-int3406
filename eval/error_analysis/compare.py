"""So sánh nhiều mô hình trên cùng một câu, để chọn các ví dụ mà các mô hình dự đoán khác nhau.

Mỗi dòng của bảng là một câu của tập test: đáp án, dự đoán và loại lỗi của từng mô hình ở seed đầu tiên,
và trạng thái qua mọi seed. Một mô hình chỉ được tính là "đúng" (hoặc "sai") ở một câu khi mọi seed của nó
đều đúng hết (hoặc đều sai) câu đó; còn lại là "tùy seed". Nhờ vậy ví dụ chọn ra phản ánh mô hình, không
phải dao động giữa hai lần chạy.
"""
from typing import Dict, List

import pandas as pd

from analyze import FileAnalysis

DUNG, SAI, TUY = "đúng", "sai", "tùy seed"


def _errors(res):
    cats = [e.category for e in res.errors]
    return ", ".join("{} {}".format(c, cats.count(c)) for c in dict.fromkeys(cats))


def compare(runs: Dict[str, List[FileAnalysis]]) -> pd.DataFrame:
    """runs: {mô hình: các file của mô hình đó trên cùng một tập, mỗi seed một file}, cùng cách so khớp."""
    models = list(runs)
    runs = {m: sorted(fs, key=lambda a: a.summary["seed"]) for m, fs in runs.items()}
    by_id = {m: [{r.sentence.id: r for r in a.results} for a in fs] for m, fs in runs.items()}
    rows = []
    for first in runs[models[0]][0].results:
        sid = first.sentence.id
        if any(sid not in d for m in models for d in by_id[m]):
            continue
        row = {"id": sid, "cau": first.sentence.text, "so_tu": len(first.sentence.tokens),
               "so_bo_ba": len(first.gold), "dap_an": "; ".join(map(str, first.gold))}
        for m in models:
            rs = [d[sid] for d in by_id[m]]
            ok = [not r.errors for r in rs]
            row[m] = DUNG if all(ok) else SAI if not any(ok) else TUY
            row[m + "_du_doan"] = "; ".join(map(str, rs[0].pred))
            row[m + "_loi"] = _errors(rs[0])
            row[m + "_loi_cac_seed"] = " | ".join(_errors(r) or "đúng" for r in rs)
        rows.append(row)
    return pd.DataFrame(rows)


def write_md(path, tables, models, per_group=4, max_words=30):
    """Ghi danh sách ứng viên: câu chỉ một mô hình đúng, và câu chỉ một mô hình sai (ổn định qua mọi seed).

    tables: {(tập, mô tả seed): DataFrame của compare()}. Chỉ lấy câu có đáp án, không dài quá max_words từ;
    câu ngắn đứng trước cho dễ đọc.
    """
    L = ["# Câu mà các mô hình dự đoán khác nhau\n",
         "Sinh bởi `eval/analyze_errors.py --compare-md`. Mô hình: {}. So khớp theo văn bản. Một mô hình "
         "\"đúng\" ở một câu khi dự đoán trùng đáp án (không thiếu, không thừa) ở **mọi seed**, \"sai\" khi sai ở "
         "mọi seed; câu mà kết quả đổi theo seed không được xếp vào nhóm nào. Dự đoán in ra là của seed đầu "
         "tiên; cột `*_loi_cac_seed` trong file CSV đi kèm có loại lỗi của từng seed.\n".format(", ".join(models))]
    for (tap, seeds), df in tables.items():
        d = df[(df["so_bo_ba"] > 0) & (df["so_tu"] <= max_words)].sort_values(["so_tu", "id"])
        st = d[models]
        stable = st.isin([DUNG, SAI]).all(axis=1)
        differ = stable & st.eq(DUNG).any(axis=1) & st.eq(SAI).any(axis=1)
        L.append("## {} · seed {}\n".format(tap, seeds))
        L.append("{} câu ≤ {} từ có đáp án; {} câu có kết quả ổn định qua các seed và khác nhau giữa các "
                 "mô hình.\n".format(len(d), max_words, int(differ.sum())))
        groups = []
        for m in models:
            others = [x for x in models if x != m]
            groups.append(("Chỉ {} đúng".format(m), d[st[m].eq(DUNG) & st[others].eq(SAI).all(axis=1)]))
        for m in models:
            others = [x for x in models if x != m]
            groups.append(("Chỉ {} sai".format(m), d[st[m].eq(SAI) & st[others].eq(DUNG).all(axis=1)]))
        for title, g in groups:
            if g.empty:
                continue
            L.append("### {} ({} câu)\n".format(title, len(g)))
            for _, r in g.head(per_group).iterrows():
                L.append("- `{}` — {}\n  - đáp án: `{}`".format(r["id"], r["cau"], r["dap_an"]))
                for m in models:
                    loi = r[m + "_loi"]
                    L.append("  - {}: `{}`{}".format(m, r[m + "_du_doan"] or "—", " — " + loi if loi else " ✓"))
            L.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
