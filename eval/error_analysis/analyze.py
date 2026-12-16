"""Phân tích lỗi cho một file dự đoán: P/R/F1, đếm loại lỗi, F1 theo nhóm, ma trận nhầm lẫn, danh sách lỗi."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import List, Optional

import pandas as pd

from classify import ALL, GOLD_SIDE, SPURIOUS, Matcher, SentenceResult, analyze_sentence, prf
from data import Triplet, load

SENTS = ["POS", "NEG", "NEU"]
DIM_ORDER = {
    "Độ dài câu": ["≤15 từ", "16–30 từ", "31–60 từ", ">60 từ"],
    "Số bộ ba trong câu": ["0", "1", "2", "≥3"],
    "Câu có quan hệ một-nhiều": ["Không", "Có"],
    "Loại khía cạnh": ["Hiện", "Ẩn"],
    "Độ dài khía cạnh": ["1 từ", "≥2 từ"],
    "Độ dài ý kiến": ["1 từ", "≥2 từ"],
    "Độ dài ý kiến (chi tiết)": ["1 từ", "2–4 từ", "5–8 từ", ">8 từ"],
    "Nhãn cảm xúc": SENTS,
    "Khoảng cách khía cạnh–ý kiến": ["0–1 từ", "2–4 từ", "≥5 từ"],
}


def _len_bucket(n):
    return "≤15 từ" if n <= 15 else "16–30 từ" if n <= 30 else "31–60 từ" if n <= 60 else ">60 từ"


def _count_bucket(n):
    return str(n) if n <= 2 else "≥3"


def _words(text):
    return "1 từ" if len(text.split()) <= 1 else "≥2 từ"


def _op_detail(text):
    n = len(text.split())
    return "1 từ" if n <= 1 else "2–4 từ" if n <= 4 else "5–8 từ" if n <= 8 else ">8 từ"


def _gap(t: Triplet) -> Optional[str]:
    if t.a_span is None or t.o_span is None or t.implicit:
        return None
    (a0, a1), (o0, o1) = t.a_span, t.o_span
    gap = max(0, max(a0, o0) - min(a1, o1) - 1)
    return "0–1 từ" if gap <= 1 else "2–4 từ" if gap <= 4 else "≥5 từ"


def _triplet_groups(t: Triplet) -> dict:
    g = {"Loại khía cạnh": "Ẩn" if t.implicit else "Hiện",
         "Độ dài ý kiến": _words(t.opinion),
         "Độ dài ý kiến (chi tiết)": _op_detail(t.opinion),
         "Nhãn cảm xúc": t.sentiment}
    if not t.implicit:
        g["Độ dài khía cạnh"] = _words(t.aspect)
    gp = _gap(t)
    if gp:
        g["Khoảng cách khía cạnh–ý kiến"] = gp
    return g


def _sentence_groups(r: SentenceResult, m: Matcher) -> dict:
    ka = Counter(m.key(t)[0] for t in r.gold)
    ko = Counter(m.key(t)[1] for t in r.gold)
    one_many = any(v > 1 for v in ka.values()) or any(v > 1 for v in ko.values())
    return {"Độ dài câu": _len_bucket(len(r.sentence.tokens)),
            "Số bộ ba trong câu": _count_bucket(len(r.gold)),
            "Câu có quan hệ một-nhiều": "Có" if one_many else "Không"}


@dataclass
class FileAnalysis:
    path: str
    meta: dict
    mode: str
    results: List[SentenceResult]
    summary: dict
    breakdown: pd.DataFrame
    confusion: pd.DataFrame
    errors: pd.DataFrame


def analyze_file(path, gold_path=None, mode=None) -> FileAnalysis:
    meta, sentences, own_mode = load(path, gold_path)
    if mode == "idx" and own_mode == "text":
        raise ValueError("{}: file không có chỉ số, không so theo chỉ số được".format(path))
    mode = mode or own_mode
    m = Matcher(mode)
    results = [analyze_sentence(s, m) for s in sentences]

    n_gold = sum(len(r.gold) for r in results)
    n_pred = sum(len(r.pred) for r in results)
    tp = sum(r.tp for r in results)
    p, r_, f = prf(tp, n_pred, n_gold)
    counts = Counter(e.category for r in results for e in r.errors)
    assert sum(counts[c] for c in GOLD_SIDE) == n_gold - tp
    detail = Counter(e.detail for r in results for e in r.errors if e.category == "Sai biên")
    summary = dict(meta, file=str(path), so_khop=mode, so_cau=len(sentences), gold=n_gold, pred=n_pred,
                   # chưa làm tròn: trung bình và nửa khoảng cách giữa các seed phải tính từ số chính xác
                   # (như eval/aste_eval.py), chỉ làm tròn khi ghi ra
                   dung=tp, p=p, r=r_, f1=f,
                   loi={c: counts[c] for c in ALL}, sai_bien_chi_tiet=dict(detail))

    agg = defaultdict(lambda: [0, 0, 0, 0])  # gold, gold đúng, pred, pred đúng
    for res in results:
        for dim, grp in _sentence_groups(res, m).items():
            a = agg[(dim, grp)]
            a[0] += len(res.gold); a[1] += res.tp; a[2] += len(res.pred); a[3] += res.tp
        for t, ok in zip(res.gold, res.gold_ok):
            for dim, grp in _triplet_groups(t).items():
                agg[(dim, grp)][0] += 1; agg[(dim, grp)][1] += ok
        for t, ok in zip(res.pred, res.pred_ok):
            for dim, grp in _triplet_groups(t).items():
                agg[(dim, grp)][2] += 1; agg[(dim, grp)][3] += ok
    rows = []
    for dim, order in DIM_ORDER.items():
        for grp in order:
            if (dim, grp) in agg:
                ng, tg, npd, tpd = agg[(dim, grp)]
                pp = 100 * tpd / npd if npd else 0.0
                rr = 100 * tg / ng if ng else 0.0
                ff = 2 * pp * rr / (pp + rr) if pp + rr else 0.0
                rows.append({"nhom": dim, "muc": grp, "gold": ng, "pred": npd, "p": pp, "r": rr, "f1": ff})
    breakdown = pd.DataFrame(rows, columns=["nhom", "muc", "gold", "pred", "p", "r", "f1"])

    conf = pd.DataFrame(0, index=SENTS, columns=SENTS)
    for res in results:
        for t, ok in zip(res.gold, res.gold_ok):
            if ok:
                conf.loc[t.sentiment, t.sentiment] += 1
        for e in res.errors:
            if e.category == "Sai cảm xúc":
                conf.loc[e.gold.sentiment, e.pred.sentiment] += 1
    conf.index.name = "đáp án \\ dự đoán"

    err_rows = []
    for res in results:
        for e in res.errors:
            err_rows.append({"id": res.sentence.id, "loai_loi": e.category, "chi_tiet": e.detail,
                             "dap_an": str(e.gold) if e.gold else "", "du_doan": str(e.pred) if e.pred else "",
                             "cau": res.sentence.text,
                             "moi_dap_an": "; ".join(map(str, res.gold)),
                             "moi_du_doan": "; ".join(map(str, res.pred))})
    errors = pd.DataFrame(err_rows, columns=["id", "loai_loi", "chi_tiet", "dap_an", "du_doan", "cau",
                                             "moi_dap_an", "moi_du_doan"])
    return FileAnalysis(str(path), meta, mode, results, summary, breakdown, conf, errors)
