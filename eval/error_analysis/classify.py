"""Gán loại lỗi cho từng bộ ba, theo docs/quy-uoc-chung.md mục 10.

Lỗi được đếm theo phía đáp án: mỗi bộ ba vàng không được dự đoán đúng nhận đúng một loại
trong bốn loại dưới đây, nên tổng bốn loại = số bộ ba vàng bị lỡ (FN). Bộ ba dự đoán sai mà
không gắn với bộ ba vàng nào là "Dự đoán thừa".

Trong mỗi câu:
  1. Ghép các bộ ba khớp hoàn toàn -> đúng.
  2. Ghép một-một các cặp (vàng, dự đoán) gần đúng, xét lần lượt:
       Sai cảm xúc   khía cạnh và ý kiến đều đúng, sai nhãn
       Sai biên      một bên đúng, bên kia chỉ chồng lấn một phần (thừa hoặc thiếu từ),
                     hoặc cả hai bên chỉ chồng lấn một phần
     Mỗi cặp như vậy dùng hết một bộ ba dự đoán, nên dự đoán đó không bị đếm là thừa nữa.
  3. Bộ ba vàng còn lại:
       Sai cặp       khía cạnh của nó và ý kiến của nó đều có trong các dự đoán của câu,
                     nhưng mô hình ghép chúng với phần tử khác
       Bỏ sót        còn lại
  4. Bộ ba dự đoán còn lại: Dự đoán thừa.
  "Sai định dạng" (đầu ra không đọc được thành bộ ba) không có trong file dự đoán: riêng MvP đếm.

"Đúng" / "chồng lấn" so theo chỉ số khi mọi mô hình trong lần chạy đều có chỉ số, ngược lại so
theo văn bản đã chuẩn hoá (chồng lấn = có chung ít nhất một từ). Bộ ba trùng khoá so khớp chỉ
tính một lần, giống `aste_eval.py`, nên P/R/F1 ở đây khớp đúng với script đánh giá chung.
"""
from dataclasses import dataclass, field
from typing import List, Optional

from data import Sentence, Triplet

GOLD_SIDE = ["Sai biên", "Sai cặp", "Sai cảm xúc", "Bỏ sót"]
SPURIOUS = "Dự đoán thừa"
FORMAT = "Sai định dạng"
ALL = GOLD_SIDE + [SPURIOUS]
# Chi tiết của "Sai biên", để biết lệch ở phía nào
BOUNDARY_DETAIL = {"a": "lệch biên khía cạnh", "o": "lệch biên ý kiến", "ao": "lệch biên cả hai"}


class Matcher:
    def __init__(self, mode: str):
        assert mode in ("idx", "text")
        self.mode = mode

    def key(self, t: Triplet):
        if self.mode == "idx":
            return (t.a_span, t.o_span, t.sentiment)
        return (t.aspect, t.opinion, t.sentiment)

    def same_a(self, p, g):
        return p.a_span == g.a_span if self.mode == "idx" else p.aspect == g.aspect

    def same_o(self, p, g):
        return p.o_span == g.o_span if self.mode == "idx" else p.opinion == g.opinion

    @staticmethod
    def _ov_span(x, y):
        return x is not None and y is not None and x[0] <= y[1] and y[0] <= x[1]

    @staticmethod
    def _ov_text(x, y):
        return bool(set(x.split()) & set(y.split()))

    def ov_a(self, p, g):
        return self._ov_span(p.a_span, g.a_span) if self.mode == "idx" else self._ov_text(p.aspect, g.aspect)

    def ov_o(self, p, g):
        return self._ov_span(p.o_span, g.o_span) if self.mode == "idx" else self._ov_text(p.opinion, g.opinion)


@dataclass
class ErrorRecord:
    category: str
    gold: Optional[Triplet] = None
    pred: Optional[Triplet] = None
    detail: str = ""


@dataclass
class SentenceResult:
    sentence: Sentence
    gold: List[Triplet]            # đã bỏ trùng theo khoá so khớp
    pred: List[Triplet]
    gold_ok: List[bool]
    pred_ok: List[bool]
    errors: List[ErrorRecord] = field(default_factory=list)

    @property
    def tp(self):
        return sum(self.gold_ok)


def _dedupe(items, m):
    seen, out = set(), []
    for t in items:
        k = m.key(t)
        if k not in seen:
            seen.add(k)
            out.append(t)
    return out


def _near(m: Matcher, p: Triplet, g: Triplet):
    """Trả về (loại, chi tiết) nếu p là bản gần đúng của g, ngược lại None."""
    sa, so = m.same_a(p, g), m.same_o(p, g)
    if sa and so:
        return ("Sai cảm xúc", "{} -> {}".format(g.sentiment, p.sentiment)) if p.sentiment != g.sentiment else None
    if so and m.ov_a(p, g):
        return "Sai biên", BOUNDARY_DETAIL["a"]
    if sa and m.ov_o(p, g):
        return "Sai biên", BOUNDARY_DETAIL["o"]
    if not sa and not so and m.ov_a(p, g) and m.ov_o(p, g):
        return "Sai biên", BOUNDARY_DETAIL["ao"]
    return None


def analyze_sentence(s: Sentence, m: Matcher) -> SentenceResult:
    gold, pred = _dedupe(s.gold, m), _dedupe(s.pred, m)
    gk = {m.key(t): i for i, t in enumerate(gold)}
    gold_ok, pred_ok = [False] * len(gold), [False] * len(pred)
    for j, p in enumerate(pred):
        i = gk.get(m.key(p))
        if i is not None:
            gold_ok[i] = pred_ok[j] = True

    errors = []
    g_left = [i for i, ok in enumerate(gold_ok) if not ok]
    p_left = [j for j, ok in enumerate(pred_ok) if not ok]
    # bước 2: Sai cảm xúc trước, rồi Sai biên
    for want in ("Sai cảm xúc", "Sai biên"):
        for i in list(g_left):
            for j in p_left:
                r = _near(m, pred[j], gold[i])
                if r and r[0] == want:
                    errors.append(ErrorRecord(r[0], gold[i], pred[j], r[1]))
                    g_left.remove(i)
                    p_left.remove(j)
                    break
    # bước 3: bộ ba vàng còn lại
    for i in g_left:
        g = gold[i]
        a_in = any(m.same_a(p, g) for p in pred)
        o_in = any(m.same_o(p, g) for p in pred)
        errors.append(ErrorRecord("Sai cặp" if a_in and o_in else "Bỏ sót", g, None))
    # bước 4: dự đoán còn lại
    for j in p_left:
        errors.append(ErrorRecord(SPURIOUS, None, pred[j]))
    return SentenceResult(s, gold, pred, gold_ok, pred_ok, errors)


def prf(tp, n_pred, n_gold):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return 100 * p, 100 * r, (200 * p * r / (p + r) if p + r else 0.0)
