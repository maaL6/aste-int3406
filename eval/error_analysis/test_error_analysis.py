
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classify import Matcher, analyze_sentence  # noqa: E402
from data import Sentence, Triplet  # noqa: E402

TOK = "the battery life is very good but the screen is dim".split()
#      0   1       2    3  4    5    6   7   8      9  10


def T(a, o, s, a_span=None, o_span=None):
    return Triplet(a, o, s, a_span, o_span)


BL, GOOD, SCR, DIM = ("battery life", (1, 2)), ("good", (5, 5)), ("screen", (8, 8)), ("dim", (10, 10))


def t(a, o, s):
    return T(a[0], o[0], s, a[1], o[1])


def run(gold, pred, mode="idx"):
    r = analyze_sentence(Sentence("x", TOK, gold, pred), Matcher(mode))
    return r.tp, sorted(e.category for e in r.errors)


def test_cases():
    g = [t(BL, GOOD, "POS"), t(SCR, DIM, "NEG")]
    assert run(g, list(g)) == (2, [])
    assert run(g, [t(BL, GOOD, "NEU"), t(SCR, DIM, "NEG")]) == (1, ["Sai cảm xúc"])
    assert run(g, [t(("life", (2, 2)), GOOD, "POS"), t(SCR, DIM, "NEG")]) == (1, ["Sai biên"])
    assert run(g, [t(BL, ("very good", (4, 5)), "POS"), t(SCR, DIM, "NEG")]) == (1, ["Sai biên"])
    assert run(g, [t(("life", (2, 2)), ("very good", (4, 5)), "POS")]) == (0, ["Bỏ sót", "Sai biên"])
    # battery life–dim và screen–good: cả hai phần tử của mỗi bộ ba vàng đều có trong dự đoán nhưng ghép sai
    assert run(g, [t(BL, DIM, "POS"), t(SCR, GOOD, "NEG")]) == (0, ["Dự đoán thừa", "Dự đoán thừa", "Sai cặp", "Sai cặp"])
    r = analyze_sentence(Sentence("x", TOK, g, [t(BL, DIM, "POS"), t(SCR, GOOD, "NEG")]), Matcher("idx"))
    pair = [e for e in r.errors if e.category == "Sai cặp" and e.gold.aspect == "battery life"][0]
    assert pair.detail == "khía cạnh nằm trong (battery life | dim | POS); ý kiến nằm trong (screen | good | NEG)"
    assert run(g, [t(("the", (0, 0)), ("is", (3, 3)), "POS")]) == (0, ["Bỏ sót", "Bỏ sót", "Dự đoán thừa"])
    assert run(g, []) == (0, ["Bỏ sót", "Bỏ sót"])
    # trùng khoá chỉ tính một lần (giống aste_eval)
    assert run([t(BL, GOOD, "POS"), t(BL, GOOD, "POS")], [t(BL, GOOD, "POS")]) == (1, [])
    # so theo văn bản
    gt = [T("battery life", "good", "POS")]
    assert run(gt, [T("battery life", "very good", "POS")], "text") == (0, ["Sai biên"])
    assert run(gt, [T("battery life", "good", "NEG")], "text") == (0, ["Sai cảm xúc"])


if __name__ == "__main__":
    test_cases()
    print("Tất cả kiểm thử đều đạt.")
