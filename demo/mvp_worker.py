#!/usr/bin/env python
"""Tiến trình chạy MvP cho demo: nhận từng yêu cầu JSON trên stdin, trả một dòng JSON trên stdout.

Chạy bằng Python của môi trường MvP (Python 3.8, torch 1.12, transformers 4.14.1), tách khỏi
tiến trình Gradio vì các mô hình khác cần transformers đời mới:

    python demo/mvp_worker.py --ckpt 14res=checkpoints/mvp/rest14/seed0/final

Yêu cầu:  {"load": "14res"}
          {"tap": "14res", "sentence": "the food is great .", "views": 5, "constrained": true}
Trả lời:  {"triplets": [["food", "great", "POS"]], "raws": ["..."]}  hoặc  {"error": "..."}

Không import `src/main.py` (file đó kéo theo PyTorch Lightning). Hàm giải mã có ràng buộc chép
nguyên từ `src/main.py` nên kết quả trùng với lúc chấm điểm.
"""

from __future__ import print_function

import argparse
import json
import os
import pathlib
import sys
from collections import Counter
from functools import partial

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "models" / "multi-view-prompting" / "src"
MVP_NAME = {"14lap": "laptop14", "14res": "rest14", "15res": "rest15", "16res": "rest16"}
SENTIMENT = {"great": "POS", "bad": "NEG", "ok": "NEU"}
MAX_LENGTH = 200            # như lúc chấm điểm trên ASTE-Data-V2

# id token của t5-base, giống bảng trong src/main.py
TO_ID = {"OT": [667], "AT": [188], "SP": [134], "AC": [254], "SS": [4256],
         "EP": [8569], "[": [784], "]": [908], "it": [34], "null": [206, 195]}


def prefix_allowed_tokens(force_tokens, source_ids, batch_id, input_ids):
    """Giải mã có ràng buộc — chép từ `src/main.py` (nhánh ASTE)."""
    tip = TO_ID
    left = (input_ids == tip["["][0]).nonzero()
    right = (input_ids == tip["]"][0]).nonzero()
    n_left, n_right = len(left), len(right)
    last_right = right[-1][0] if right.nelement() > 0 else -1
    last_left = left[-1][0] if left.nelement() > 0 else -1
    cur_id = input_ids[-1]

    if cur_id in tip["["]:
        return force_tokens["special_tokens"]
    if cur_id in tip["AT"] + tip["OT"] + tip["EP"] + tip["SP"] + tip["AC"]:
        return tip["]"]
    if cur_id in tip["SS"]:
        return tip["EP"]
    if last_left == -1:
        return tip["["] + [1]
    if (last_left != -1 and last_right == -1) or last_left > last_right:
        return tip["]"]
    cur_term = input_ids[last_left + 1]

    if cur_term in tip["SP"]:
        ret = force_tokens["sentiment_tokens"]["aste"]
    elif cur_term in tip["AT"]:
        ret = source_ids[batch_id].tolist()
    elif cur_term in tip["SS"]:
        return [3] + tip["]"] + [1]
    elif cur_term in tip["AC"]:
        raise ValueError("AC không dùng cho ASTE")
    elif cur_term in tip["OT"]:
        ret = source_ids[batch_id].tolist()
    else:
        raise ValueError(cur_term)

    if n_left == n_right:
        ret = set(ret)
        ret.discard(tip["]"][0])
        for w in force_tokens["special_tokens"]:
            ret.discard(w)
        ret = list(ret)
    elif n_left > n_right:
        ret = ret + tip["]"]
    else:
        raise ValueError
    return ret + tip["["] + [1]


def ensure_force_tokens(tokenizer):
    """const.py mở force_tokens.json ngay khi import; tạo trước nếu thiếu."""
    path = SRC / "force_tokens.json"
    if path.exists():
        return
    sentiment, special = [], []
    for w in ["great", "ok", "bad"]:
        sentiment.extend(tokenizer(w, return_tensors="pt")["input_ids"].tolist()[0])
    for w in ["[O", "[A", "[S", "[C", "[SS"]:
        special.extend(tokenizer(w, return_tensors="pt")["input_ids"].tolist()[0])
    special = [t for t in special if t != 784]
    path.write_text(json.dumps({"cate_tokens": {}, "all_tokens": {},
                                "sentiment_tokens": {"aste": sentiment},
                                "special_tokens": special}, indent=4), encoding="utf-8")


class Worker(object):
    def __init__(self, checkpoints, device):
        import torch
        self.torch = torch
        self.checkpoints = checkpoints
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.models = {}
        self.force_tokens = None

    def load(self, tap):
        if tap in self.models:
            return self.models[tap]
        from transformers import T5Tokenizer
        from t5 import MyT5ForConditionalGeneration
        path = self.checkpoints[tap]
        if not os.path.isdir(path):
            raise IOError("chưa có checkpoint MvP ở " + path)
        tokenizer = T5Tokenizer.from_pretrained(path)
        model = MyT5ForConditionalGeneration.from_pretrained(path).to(self.device).eval()
        if self.force_tokens is None:
            ensure_force_tokens(tokenizer)
            from const import force_tokens
            self.force_tokens = force_tokens
        self.models[tap] = (model, tokenizer)
        return self.models[tap]

    def predict(self, tap, sentence, views=5, constrained=True):
        from const import optim_orders_all
        from eval_utils import extract_spans_para
        model, tokenizer = self.load(tap)
        tokens = sentence.lower().split()
        # thứ tự góc nhìn đã chọn cho đúng tập mà checkpoint được huấn luyện
        orders = optim_orders_all["aste"][MVP_NAME[tap]][:max(1, min(int(views), 6))]
        raws = []
        with self.torch.no_grad():
            for order in orders:
                prompt = " ".join(tokens + order.split())
                enc = tokenizer.batch_encode_plus([prompt], max_length=MAX_LENGTH, padding="longest",
                                                  truncation=True, return_tensors="pt")
                source_ids = enc["input_ids"].to(self.device)
                allowed = partial(prefix_allowed_tokens, self.force_tokens, source_ids) \
                    if constrained else None
                outs = model.generate(input_ids=source_ids,
                                      attention_mask=enc["attention_mask"].to(self.device),
                                      max_length=MAX_LENGTH, num_beams=1, early_stopping=True,
                                      return_dict_in_generate=True, output_scores=True,
                                      prefix_allowed_tokens_fn=allowed)
                raws.append(tokenizer.decode(outs.sequences[0], skip_special_tokens=True))
        quads = []
        for raw in raws:
            quads.extend(extract_spans_para(seq=raw, seq_type="pred"))
        kept = [quad for quad, count in Counter(quads).items() if count >= len(raws) / 2]
        triplets = set()
        for _category, aspect, sentiment, opinion in kept:
            if "null" in (aspect, sentiment, opinion):
                continue
            triplets.add((aspect, opinion, SENTIMENT.get(sentiment, sentiment)))
        return sorted(triplets), raws


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", action="append", default=[], metavar="TẬP=THƯ_MỤC")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    # stdout chỉ dành cho câu trả lời JSON; mọi thứ thư viện in ra đều chuyển sang stderr
    answers = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)

    def reply(payload):
        answers.write(json.dumps(payload) + "\n")
        answers.flush()

    try:
        sys.path.insert(0, str(SRC))
        worker = Worker(dict(item.split("=", 1) for item in args.ckpt), args.device)
        reply({"ready": True, "device": worker.device})
    except Exception as error:      # thiếu torch/transformers: báo cho tiến trình chính rồi dừng
        reply({"error": "{}: {}".format(type(error).__name__, error)})
        return 1

    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            if "load" in request:
                worker.load(request["load"])
                reply({"loaded": request["load"]})
            else:
                triplets, raws = worker.predict(request["tap"], request["sentence"],
                                                request.get("views", 5),
                                                request.get("constrained", True))
                reply({"triplets": triplets, "raws": raws})
        except Exception as error:
            reply({"error": "{}: {}".format(type(error).__name__, error)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
