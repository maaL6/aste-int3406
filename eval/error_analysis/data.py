"""Đọc file dự đoán theo quy ước chung (docs/quy-uoc-chung.md, mục 4) cùng với đáp án.

- Tập ASTE-Data-V2 (14lap, 14res, 15res, 16res): file được kiểm tra bằng `aste_eval.read_preds`,
  đáp án lấy bằng `aste_eval.read_gold`, nên số liệu khớp đúng với script đánh giá chung.
- Tập khác (DMASTE): truyền thêm file đáp án dạng `câu####[([a], [o], 'POS'), ...]`
  (chấp nhận cả dấu phân cách `#### #### ####` của Span-ASTE).
"""
import ast
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

EVAL_DIR = Path(__file__).resolve().parent.parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))
import aste_eval  # noqa: E402

Span = Optional[Tuple[int, int]]
IMPLICIT = {"[ia]", "null", "implicit"}


def norm(text) -> str:
    return " ".join(str(text).lower().split())


@dataclass(frozen=True)
class Triplet:
    aspect: str          # văn bản đã chuẩn hoá (chữ thường, gộp khoảng trắng)
    opinion: str
    sentiment: str       # POS / NEG / NEU
    a_span: Span = None  # (đầu, cuối), gồm cả hai đầu; None nếu mô hình không có chỉ số
    o_span: Span = None

    @property
    def implicit(self) -> bool:
        return self.aspect in IMPLICIT

    def __str__(self):
        return "({} | {} | {})".format(self.aspect, self.opinion, self.sentiment)


@dataclass
class Sentence:
    id: str
    tokens: List[str]
    gold: List[Triplet]
    pred: List[Triplet] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(self.tokens)


def parse_name(path) -> dict:
    """results/preds/{mô hình}/{tập}/seed{n}.jsonl -> {model, tap, seed}."""
    p = Path(path)
    m = re.match(r"^seed(\d+)$", p.stem)
    return {"model": p.parts[-3] if len(p.parts) >= 3 else "?",
            "tap": p.parts[-2] if len(p.parts) >= 2 else "?",
            "seed": int(m.group(1)) if m else -1}


def _gold_triplet(tokens, a0, a1, o0, o1, s) -> Triplet:
    return Triplet(norm(" ".join(tokens[a0:a1 + 1])), norm(" ".join(tokens[o0:o1 + 1])), s, (a0, a1), (o0, o1))


def read_gold_file(path) -> List[dict]:
    """Đáp án dạng dòng của ASTE (dùng cho DMASTE). Trả về [{tokens, triplets}] theo thứ tự dòng."""
    out = []
    with open(str(path), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            sent, trip = line.rstrip("\n").rsplit("####", 1)
            sent = sent[:-len("#### ####")] if sent.endswith("#### ####") else sent
            tokens = [t for t in sent.split(" ") if t != ""]
            items = []
            for a, o, s in ast.literal_eval(trip):
                items.append((a[0], a[-1], o[0], o[-1], s))
            out.append({"tokens": tokens, "triplets": items})
    return out


def load(pred_path, gold_path=None) -> Tuple[dict, List[Sentence], str]:
    """Trả về (meta, danh sách câu, cách so khớp 'idx' hoặc 'text')."""
    meta = parse_name(pred_path)
    if gold_path is None:
        if meta["tap"] not in aste_eval.DATASETS:
            raise ValueError("{}: tập '{}' không thuộc ASTE-Data-V2, cần truyền file đáp án".format(
                pred_path, meta["tap"]))
        tap, records = aste_eval.read_preds(pred_path, meta["tap"])
        gold = aste_eval.read_gold(tap, "test")
    else:
        with open(str(pred_path), encoding="utf-8") as f:
            records = [json.loads(l) for l in f if l.strip()]
        gold = read_gold_file(gold_path)
        if len(records) != len(gold):
            raise ValueError("{}: {} câu dự đoán nhưng đáp án có {} câu".format(pred_path, len(records), len(gold)))

    sentences, has_idx = [], True
    for i, (g, rec) in enumerate(zip(gold, records)):
        tokens = g["tokens"]
        if [t for t in rec["tokens"] if t != ""] != tokens:
            raise ValueError("{}: câu {} khác với đáp án".format(pred_path, i))
        gold_t = [_gold_triplet(tokens, *t) for t in g["triplets"]]
        pred_t = []
        for t in rec["pred"]:
            if t.get("aspect") is None:
                has_idx = False
                pred_t.append(Triplet(norm(t["aspect_text"]), norm(t["opinion_text"]), t["sentiment"]))
            else:
                (a0, a1), (o0, o1) = t["aspect"], t["opinion"]
                pred_t.append(Triplet(norm(t["aspect_text"]), norm(t["opinion_text"]), t["sentiment"],
                                      (a0, a1), (o0, o1)))
        sentences.append(Sentence(str(rec.get("id", g.get("id", i))), tokens, gold_t, pred_t))
    return meta, sentences, ("idx" if has_idx else "text")
