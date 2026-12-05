#!/usr/bin/env python
"""Chứng minh ``--fast-pad`` không đổi toán học, chỉ bớt tính thừa.

Repo MvP gốc tokenize với ``padding="max_length"`` nên **mọi** câu thành
``--max_seq_length`` token, dù câu ASTE thật chỉ ~15-19 từ. Patch fast-pad đổi
thành pad theo batch. Script này kiểm tra:

1. Cùng một batch (16 câu dev), loss khi pad-theo-batch và khi pad-lên-200 phải
   **trùng nhau** (pad bị mask, ``_step`` đặt pad thành -100 nên không vào loss).
2. In tỉ lệ token thật / token pad để thấy phần compute tiết kiệm được.

Chạy trên CPU, không cần GPU (đứng trong ``src/`` để import được ``data_utils``/``t5``)::

    cd models/multi-view-prompting/src && python ../check_fast_padding.py

Exit code 0 = PASS.
"""
from __future__ import annotations

import argparse
import os
import sys
from types import SimpleNamespace

import torch

# Chạy `python ../check_fast_padding.py` với cwd=src: Python đặt thư mục của
# SCRIPT lên sys.path[0], không phải cwd, nên phải tự thêm cwd để import được
# data_utils/t5 của repo.
sys.path.insert(0, os.getcwd())

from data_utils import ABSADataset, aste_collate       # noqa: E402
from t5 import MyT5ForConditionalGeneration            # noqa: E402
from transformers import T5Tokenizer                    # noqa: E402

PAIRS = (("source_ids", "source_mask"), ("target_ids", "target_mask"))


def pad_to(batch: dict, width: int) -> dict:
    """Pad một batch (đã pad theo batch) lên ``width`` — mô phỏng code gốc."""
    out = {}
    for ids_key, mask_key in PAIRS:
        ids = torch.zeros((batch[ids_key].size(0), width), dtype=batch[ids_key].dtype)
        mask = torch.zeros((batch[mask_key].size(0), width), dtype=batch[mask_key].dtype)
        w = min(width, batch[ids_key].size(1))
        ids[:, :w] = batch[ids_key][:, :w]
        mask[:, :w] = batch[mask_key][:, :w]
        out[ids_key] = ids
        out[mask_key] = mask
    return out


def loss_of(model, batch: dict, pad_id: int = 0) -> torch.Tensor:
    labels = batch["target_ids"].clone()
    labels[labels == pad_id] = -100
    with torch.no_grad():
        out = model(input_ids=batch["source_ids"],
                    attention_mask=batch["source_mask"],
                    labels=labels,
                    decoder_attention_mask=batch["target_mask"])
    return out[0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_path", default="../data")
    ap.add_argument("--dataset", default="laptop14")
    ap.add_argument("--split", default="train", choices=["train", "dev", "test"])
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_seq_length", type=int, default=200)
    ap.add_argument("--model", default="t5-base")
    ap.add_argument("--atol", type=float, default=1e-4)
    args_cli = ap.parse_args(argv)

    ns = SimpleNamespace(
        data_path=args_cli.data_path, task="aste", dataset=args_cli.dataset,
        lowercase=True, data_ratio=1.0, eval_data_split="test", multi_task=False,
        ctrl_token="post", sort_label=True, single_view_type="rank", seed=0,
        multi_path=True, constrained_decode=True, num_path=5,
        max_seq_length=args_cli.max_seq_length, top_k=5,
    )

    tok = T5Tokenizer.from_pretrained(args_cli.model)
    ds = ABSADataset(tokenizer=tok, task_name="aste", data_name=args_cli.dataset,
                     data_type=args_cli.split, top_k=5, args=ns,
                     max_len=args_cli.max_seq_length)
    bs = args_cli.batch_size
    if len(ds) < bs:
        raise SystemExit("%s co qua it mau: %d" % (args_cli.split, len(ds)))

    # lay mau rai deu ca split (train duoc nhan x5 view nen khong lay 16 mau dau)
    step = max(1, len(ds) // bs)
    items = [ds[i * step] for i in range(bs)]
    dyn = aste_collate(items)
    fixed = pad_to(dyn, args_cli.max_seq_length)

    src_len = dyn["source_ids"].size(1)
    tgt_len = dyn["target_ids"].size(1)
    real_src = int(dyn["source_mask"].sum())
    real_tgt = int(dyn["target_mask"].sum())
    print("batch %d cau %s | source: max %d token, trung binh %.1f | "
          "target: max %d token, trung binh %.1f"
          % (bs, args_cli.split, src_len, real_src / bs, tgt_len, real_tgt / bs))
    print("code goc : moi cau %d token source + %d token target"
          % (args_cli.max_seq_length, args_cli.max_seq_length))
    print("fast-pad : moi cau %d token source + %d token target"
          % (src_len, tgt_len))
    print("uoc luong it hon: encoder %.1fx, decoder %.1fx"
          % (args_cli.max_seq_length / max(src_len, 1),
             args_cli.max_seq_length / max(tgt_len, 1)))

    model = MyT5ForConditionalGeneration.from_pretrained(args_cli.model)
    model.eval()

    l_dyn = float(loss_of(model, dyn))
    l_fix = float(loss_of(model, fixed))
    diff = abs(l_dyn - l_fix)
    print("\nloss pad-theo-batch = %.8f" % l_dyn)
    print("loss pad-len-%d   = %.8f" % (args_cli.max_seq_length, l_fix))
    print("chenh lech        = %.3e  (nguong %.0e)" % (diff, args_cli.atol))

    ok = diff <= args_cli.atol
    print("\n%s fast padding %s toan hoc voi code goc"
          % ("PASS:" if ok else "FAIL:", "tuong duong" if ok else "KHONG"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
