"""Chuyển DMASTE (Xu et al., Findings ACL 2023) sang format của Span-ASTE. Chỉ dùng thư viện chuẩn.

    git clone --depth 1 https://github.com/NJUNLP/DMASTE /tmp/DMASTE
    python models/Span-ASTE/prepare_dmaste.py --dmaste /tmp/DMASTE

Tạo hai bản trong models/Span-ASTE/aste/data/ (thư mục này đã bị .gitignore của repo tác giả bỏ qua):

1. dmaste_zs/{book,pet,toy,grocery}/{dev,test}.txt — cho phần zero-shot theo kế hoạch nhóm. Lấy từ
   dataset/ gốc, bỏ bộ ba có khía cạnh ẩn ([-1]) và bỏ câu không còn bộ ba nào: đúng quy tắc của
   models/multi-view-prompting/prepare_dmaste.py (C), nên Span-ASTE và MvP được chấm trên cùng dữ liệu
   (book 260 câu, pet 253, toy 297, grocery 299).
2. dmaste_ia/{8 miền}/{train,dev,test}.txt — cho phần train trong miền (mở rộng, giống paper DMASTE).
   Lấy từ ia-dataset/ của tác giả DMASTE: mỗi câu có token "[ia]" ở đầu, khía cạnh ẩn trỏ vào token này.
   Đây là cách chính tác giả DMASTE chạy Span-ASTE với khía cạnh ẩn. Tổng 28.233 bộ ba, khớp Bảng 1 của paper.

Cả hai: bỏ token rỗng (vài câu thừa dấu cách cuối câu) và dời chỉ số cho đúng.
"""
import argparse
import ast
import os
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / "aste" / "data"
TARGET = ["book", "pet", "toy", "grocery"]
ALL = ["electronics", "beauty", "fashion", "home"] + TARGET
EXPECT_ZS = {"book": 260, "pet": 253, "toy": 297, "grocery": 299}


def convert(src, dst, drop_implicit):
    out, n_trip, n_imp = [], 0, 0
    for line in open(str(src), encoding="utf-8"):
        if not line.strip():
            continue
        parts = line.rstrip("\n").split("####")
        sent, trip = parts[0], parts[1]
        toks = sent.split(" ")
        keep = [i for i, t in enumerate(toks) if t != ""]
        new = {old: k for k, old in enumerate(keep)}
        toks = [toks[i] for i in keep]
        triples = []
        for a, o, s in ast.literal_eval(trip):
            if a == [-1]:
                n_imp += 1
                if drop_implicit:
                    continue
            a = [new[a[0]], new[a[-1]]]
            o = [new[o[0]], new[o[-1]]]
            triples.append((a if a[0] != a[1] else [a[0]], o if o[0] != o[1] else [o[0]], s))
        if drop_implicit and not triples:
            continue
        n_trip += len(triples)
        out.append(" ".join(toks) + "#### #### ####" + str(triples) + "\n")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("".join(out), encoding="utf-8")
    return len(out), n_trip, n_imp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dmaste", required=True, help="thư mục clone của NJUNLP/DMASTE")
    args = ap.parse_args()
    root = Path(args.dmaste)

    print("1. Zero-shot (bỏ khía cạnh ẩn)")
    ok = True
    for d in TARGET:
        for split in ("dev", "test"):
            n, t, imp = convert(root / "dataset" / d / "{}.txt".format(split), OUT / "dmaste_zs" / d / "{}.txt".format(split), True)
            print("   {:<8} {:<5} {:4d} câu  {:5d} bộ ba  (bỏ {} bộ ba ẩn)".format(d, split, n, t, imp))
            if split == "test" and n != EXPECT_ZS[d]:
                ok = False
                print("   !! khác số câu của MvP ({})".format(EXPECT_ZS[d]))

    print("2. Trong miền, bản [ia] (giữ khía cạnh ẩn)")
    total = 0
    for d in ALL:
        for split in ("train", "dev", "test"):
            src = root / "ia-dataset" / d / "{}.txt".format(split)
            if not src.exists():
                continue
            n, t, imp = convert(src, OUT / "dmaste_ia" / d / "{}.txt".format(split), False)
            total += t
            print("   {:<12} {:<5} {:4d} câu  {:5d} bộ ba".format(d, split, n, t))
    print("   tổng bộ ba:", total, "(paper: 28233)")
    if not ok or total != 28233:
        sys.exit("Số liệu không khớp, kiểm tra lại bản DMASTE đã tải.")


if __name__ == "__main__":
    main()
