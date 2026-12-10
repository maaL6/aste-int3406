#!/usr/bin/env python
"""Demo Gradio: nhập một câu tiếng Anh, xem bộ ba (khía cạnh, ý kiến, cảm xúc) của 7 phương pháp.

Sáu phương pháp chạy trực tiếp trên câu bất kỳ: luật, CRF, GTS-BiLSTM, GTS-BERT, EMC-GCN, MvP.
Span-ASTE cần Python 3.7 và allennlp nên chỉ hiện dự đoán đã lưu của các câu trong tập test.

    python demo/fetch_checkpoints.py 14res             # tải checkpoint seed 0 (khoảng 1,7 GB)
    python demo/app.py --share                         # mở trang demo, in đường link công khai
    python demo/app.py --self-test 30                  # so với dự đoán đã commit, không cần Gradio
    python demo/app.py --parser-check 100              # Stanza lệch bao nhiêu so với bản phân tích sẵn

MvP cần môi trường riêng (Python 3.8, transformers 4.14.1): chỉ đường dẫn tới Python đó bằng
`--mvp-python` hoặc biến `ASTE_MVP_PYTHON`. Trên Colab, `notebooks/demo-colab.ipynb` dựng sẵn.
"""

import argparse
import html
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import predictors                                                   # noqa: E402
from predictors import LABEL, MAX_TOKENS, MODELS, ROOT, TAPS, Hub, log, tokenize   # noqa: E402

SENTIMENT_NAME = {"POS": "tích cực", "NEG": "tiêu cực", "NEU": "trung tính"}
# nền của khía cạnh, màu gạch chân của ý kiến
COLORS = {"POS": ("#bbf7d0", "#16a34a"), "NEG": ("#fecaca", "#dc2626"), "NEU": ("#fef08a", "#ca8a04")}

# (câu, tập). Ba câu đầu mỗi miền lấy từ tập test nên Span-ASTE cũng có kết quả.
EXAMPLES = [
    ["Food is always fresh and hot ready to eat !", "14res"],
    ["Did I mention that the coffee is OUTSTANDING ?", "14res"],
    ["I have to say they have one of the fastest delivery times in the city .", "14res"],
    ["The pasta was delicious but the waiter was rude and the portions are tiny.", "14res"],
    ["The battery life is excellent , the display is excellent , and downloading apps is a breeze .",
     "14lap"],
    ["Boot time is super fast , around anywhere from 35 seconds to 1 minute .", "14lap"],
    ["The keyboard feels cheap and the fan is noisy, but the screen is gorgeous.", "14lap"],
]


# ----------------------------------------------------------------- chạy các mô hình

def run_models(hub, sentence, tap, models, views=5, constrained=True, use_known=True):
    """Trả về (parsed, danh sách kết quả); mỗi kết quả là dict model, triplets, ms, note, error."""
    tokens = hub.parser.tokens(sentence)
    if not tokens:
        raise ValueError("Hãy nhập một câu.")
    if len(tokens) > MAX_TOKENS:
        raise ValueError("Câu dài {} từ; demo nhận tối đa {} từ.".format(len(tokens), MAX_TOKENS))
    parsed = hub.parser.parse(tokens, use_known)
    results = []
    for model in models:
        result = {"model": model, "triplets": None, "ms": None, "note": "", "error": ""}
        try:
            predictor = hub.get(model, tap)
            if model == "mvp":
                predictor.views, predictor.constrained = int(views), bool(constrained)
            start = time.perf_counter()
            result["triplets"], result["note"] = hub.predict(model, tap, parsed)
            result["ms"] = (time.perf_counter() - start) * 1000
        except Exception as error:                 # một mô hình hỏng không làm hỏng cả trang
            result["error"] = "{}: {}".format(type(error).__name__, error)
            log("{} lỗi: {}".format(model, result["error"]))
        results.append(result)
    return parsed, results


# ----------------------------------------------------------------- hiển thị

def highlight(tokens, triplets):
    """Câu với khía cạnh tô nền, ý kiến gạch chân; màu theo cảm xúc."""
    aspect, opinion = {}, {}
    for t in triplets:
        for span, marks in ((t["a"], aspect), (t["o"], opinion)):
            if span:
                for i in range(span[0], span[1] + 1):
                    marks.setdefault(i, t["sentiment"])
    parts = []
    for i, token in enumerate(tokens):
        style = ""
        if i in aspect:
            style += "background:{};color:#111;font-weight:600;border-radius:4px;padding:1px 3px;".format(
                COLORS[aspect[i]][0])
        if i in opinion:
            style += "border-bottom:3px solid {};".format(COLORS[opinion[i]][1])
        text = html.escape(token)
        parts.append('<span style="{}">{}</span>'.format(style, text) if style else text)
    return " ".join(parts)


def card(tokens, result):
    label = html.escape(LABEL[result["model"]])
    if result["error"]:
        body = '<span style="opacity:.7">không chạy được: {}</span>'.format(html.escape(result["error"]))
        meta = ""
    elif result["triplets"] is None:
        body = '<span style="opacity:.7">{}</span>'.format(html.escape(result["note"]))
        meta = ""
    else:
        chips = []
        for t in result["triplets"]:
            chips.append(
                '<span style="background:{};color:#111;border-radius:10px;padding:1px 8px;'
                'display:inline-block;margin:2px 6px 2px 0;white-space:nowrap">{} → {} · {}</span>'.format(
                    COLORS[t["sentiment"]][0], html.escape(t["aspect"]), html.escape(t["opinion"]),
                    SENTIMENT_NAME[t["sentiment"]]))
        body = highlight(tokens, result["triplets"])
        body += '<div style="margin-top:6px;line-height:1.9">{}</div>'.format(
            " ".join(chips) or '<span style="opacity:.7">không tìm thấy bộ ba nào</span>')
        meta = "{:.0f} ms".format(result["ms"]) if result["ms"] >= 1 else "{:.2f} ms".format(result["ms"])
        if result["note"]:
            meta += " · " + result["note"]
    return ('<div style="border:1px solid rgba(128,128,128,.35);border-radius:8px;padding:8px 12px;'
            'margin-bottom:8px"><div><b>{}</b> <small style="opacity:.7">{}</small></div>'
            '<div style="margin-top:4px">{}</div></div>').format(label, html.escape(meta), body)


LEGEND = ('<div style="margin-bottom:8px"><small>Khía cạnh: <b>tô nền</b>. Ý kiến: gạch chân. Màu: '
          '<span style="background:#bbf7d0;color:#111;padding:0 5px;border-radius:4px">tích cực</span> '
          '<span style="background:#fecaca;color:#111;padding:0 5px;border-radius:4px">tiêu cực</span> '
          '<span style="background:#fef08a;color:#111;padding:0 5px;border-radius:4px">trung tính</span>'
          '</small></div>')


def build_demo(hub):
    import gradio as gr

    taps = hub.taps() or ["14res"]

    def run(sentence, tap, chosen, views, constrained):
        models = [m for m, _ in MODELS if LABEL[m] in chosen]
        try:
            parsed, results = run_models(hub, sentence or "", tap, models, views, constrained)
        except Exception as error:
            return "", str(error), []
        tokens = parsed["tokens"]
        cards = LEGEND + "".join(card(tokens, r) for r in results)
        rows = [[LABEL[r["model"]], t["aspect"], t["opinion"], SENTIMENT_NAME[t["sentiment"]]]
                for r in results for t in (r["triplets"] or [])]
        status = "Câu sau khi tách từ ({} từ): {}\nCây cú pháp: {}.".format(
            len(tokens), " ".join(tokens), parsed["source"])
        return cards, status, rows

    with gr.Blocks(title="ASTE — so sánh các phương pháp") as demo:
        gr.Markdown(
            "# Trích xuất bộ ba khía cạnh – ý kiến – cảm xúc\n"
            "Nhập một câu đánh giá bằng tiếng Anh. Luật, CRF, GTS-BiLSTM, GTS-BERT, EMC-GCN và MvP "
            "chạy trực tiếp trên câu bất kỳ. Span-ASTE chỉ có dự đoán lưu sẵn cho các câu của tập "
            "test. Mô hình học trên bình luận nhà hàng và laptop, nên câu thuộc miền khác sẽ kém hơn.")
        with gr.Row():
            with gr.Column(scale=4):
                sentence = gr.Textbox(label="Câu đánh giá", lines=3, value=EXAMPLES[0][0])
                tap = gr.Dropdown([(TAPS[t], t) for t in taps], value=taps[0],
                                  label="Mô hình huấn luyện trên tập")
                chosen = gr.CheckboxGroup([label for _, label in MODELS],
                                          value=[label for _, label in MODELS], label="Phương pháp")
                with gr.Row():
                    views = gr.Slider(1, 6, value=5, step=1, label="MvP: số góc nhìn")
                    constrained = gr.Checkbox(value=True, label="MvP: giải mã có ràng buộc")
                button = gr.Button("Trích xuất", variant="primary")
                gr.Examples(examples=[e for e in EXAMPLES if e[1] in taps], inputs=[sentence, tap],
                            label="Câu mẫu")
            with gr.Column(scale=6):
                cards = gr.HTML(label="Kết quả")
                status = gr.Textbox(label="Câu đã xử lý", interactive=False, lines=2)
                table = gr.Dataframe(headers=["Phương pháp", "Khía cạnh", "Ý kiến", "Cảm xúc"],
                                     datatype=["str"] * 4, interactive=False, label="Bộ ba dự đoán")
        inputs = [sentence, tap, chosen, views, constrained]
        button.click(run, inputs, [cards, status, table])
        sentence.submit(run, inputs, [cards, status, table])
    return demo


# ----------------------------------------------------------------- kiểm tra không cần Gradio

def text_set(triplets):
    return sorted((t["aspect"].lower(), t["opinion"].lower(), t["sentiment"]) for t in triplets)


def committed(model, tap):
    path = ROOT / "results" / "preds" / model / tap / "seed0.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def self_test(hub, taps, models, n):
    """Chạy n câu đầu của tập test qua từng mô hình, so với dự đoán seed 0 đã commit."""
    failed = False
    for tap in taps:
        for model in models:
            if model in predictors.SAVED_ONLY:
                continue
            records = committed(model, tap)[:n]
            same, total_ms, first_diff = 0, 0.0, None
            try:
                for record in records:
                    _, results = run_models(hub, " ".join(record["tokens"]), tap, [model])
                    result = results[0]
                    if result["error"]:
                        raise RuntimeError(result["error"])
                    total_ms += result["ms"]
                    got, want = text_set(result["triplets"]), text_set(predictors.saved_triplets(record))
                    same += got == want
                    if got != want and first_diff is None:
                        first_diff = (record["id"], got, want)
            except Exception as error:
                print("{:5} {:11} KHÔNG CHẠY ĐƯỢC: {}".format(tap, model, error), flush=True)
                failed = True
                continue
            print("{:5} {:11} trùng dự đoán đã commit {}/{} câu, {:.1f} ms/câu".format(
                tap, model, same, len(records), total_ms / max(1, len(records))), flush=True)
            if first_diff:
                failed = True
                print("      khác ở {}: demo {} | đã commit {}".format(*first_diff), flush=True)
    return 1 if failed else 0


def parser_check(hub, taps, models, n):
    """Phân tích lại n câu test bằng Stanza: lệch bao nhiêu so với bản có sẵn, và dự đoán của các
    mô hình dùng cây cú pháp đổi ở bao nhiêu câu."""
    models = [m for m in models if m in ("rule", "crf", "emcgcn")]
    for tap in taps:
        records = committed("rule", tap)[:n]
        words = pos_ok = head_ok = label_ok = 0
        changed = dict.fromkeys(models, 0)
        for record in records:
            tokens = record["tokens"]
            gold, auto = hub.parser.parse(tokens, True), hub.parser.parse(tokens, False)
            for i in range(len(tokens)):
                words += 1
                pos_ok += gold["pos"][i] == auto["pos"][i]
                same_head = gold["head"][i] == auto["head"][i]
                head_ok += same_head
                label_ok += same_head and gold["deprel"][i] == auto["deprel"][i]
            for model in models:
                a = hub.predict(model, tap, gold)[0]
                b = hub.predict(model, tap, auto)[0]
                changed[model] += text_set(a) != text_set(b)
        print("{}: {} câu, {} từ. Stanza trùng bản có sẵn: từ loại {:.1f}%, từ cha {:.1f}%, "
              "từ cha và nhãn quan hệ {:.1f}%".format(tap, len(records), words, 100.0 * pos_ok / words,
                                                    100.0 * head_ok / words, 100.0 * label_ok / words))
        for model in models:
            print("   {:7} dự đoán đổi ở {}/{} câu".format(model, changed[model], len(records)))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", default=str(predictors.CHECKPOINTS))
    parser.add_argument("--mvp-python", default=None,
                        help="Python của môi trường MvP (mặc định: biến ASTE_MVP_PYTHON, rồi Python này)")
    parser.add_argument("--device", default=None, help="cuda hoặc cpu (mặc định: tự chọn)")
    parser.add_argument("--fetch", action="store_true",
                        help="thiếu checkpoint thì tải từ GitHub Releases khi cần")
    parser.add_argument("--models", nargs="+", default=[m for m, _ in MODELS], choices=sorted(LABEL))
    parser.add_argument("--taps", nargs="+", default=None, choices=sorted(TAPS))
    parser.add_argument("--share", action="store_true", help="tạo đường link công khai *.gradio.live")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--self-test", type=int, metavar="N", default=0)
    parser.add_argument("--parser-check", type=int, metavar="N", default=0)
    parser.add_argument("--sentence", default=None, help="chạy một câu rồi in kết quả, không mở trang")
    args = parser.parse_args(argv)

    MODELS[:] = [(m, label) for m, label in MODELS if m in args.models]
    hub = Hub(args.checkpoints, args.mvp_python, args.device, args.fetch)
    taps = args.taps or hub.taps() or ["14res"]
    try:
        if args.self_test:
            return self_test(hub, taps, args.models, args.self_test)
        if args.parser_check:
            return parser_check(hub, taps, args.models, args.parser_check)
        if args.sentence:
            parsed, results = run_models(hub, args.sentence, taps[0], args.models)
            print(" ".join(parsed["tokens"]) + "   [" + parsed["source"] + "]")
            for r in results:
                print("{:11} {}".format(r["model"], r["error"] or r["note"] if r["triplets"] is None
                                        else text_set(r["triplets"])))
            return 0

        for model in args.models:               # nạp trước để lần bấm đầu tiên không phải chờ
            try:
                hub.get(model, taps[0])
            except Exception as error:
                log("{} chưa dùng được: {}".format(model, error))
        demo = build_demo(hub)
        demo.launch(share=args.share, server_name="0.0.0.0", server_port=args.port,
                    prevent_thread_lock=True)
        print("LOCAL URL: {}".format(demo.local_url), flush=True)
        print("PUBLIC URL: {}".format(getattr(demo, "share_url", None) or "không có (thiếu --share "
                                      "hoặc không tạo được đường hầm)"), flush=True)
        demo.block_thread()
        return 0
    finally:
        hub.close()


if __name__ == "__main__":
    sys.exit(main())
