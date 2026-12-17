"""Dự đoán bộ ba cho một câu tự nhập, cùng một giao diện cho mọi mô hình của demo.

Mỗi lớp có `predict(parsed) -> (danh sách bộ ba, ghi chú)`, trong đó `parsed` là kết quả của
`Parser.parse` (từ đã tách, từ loại, cây cú pháp) và mỗi bộ ba là một dict:

    {"aspect": "battery life", "opinion": "excellent", "sentiment": "POS",
     "a": (1, 2), "o": (4, 4)}          # "a", "o" là vị trí từ, None nếu mô hình chỉ trả về chữ

Luật, CRF, GTS-BiLSTM, GTS-BERT và EMC-GCN chạy ngay trong tiến trình này. MvP cần Python 3.8 và
transformers 4.14 nên chạy ở tiến trình riêng (`mvp_worker.py`). Span-ASTE cần Python 3.7 và
allennlp nên chỉ tra dự đoán đã lưu của tập test.
"""

import argparse
import contextlib
import json
import os
import pathlib
import pickle
import re
import subprocess
import sys
import threading

ROOT = pathlib.Path(__file__).resolve().parent.parent
CHECKPOINTS = ROOT / "checkpoints"
PARSED_DIR = ROOT / "models" / "EMCGCN-ASTE" / "data" / "D2"

TAPS = {"14res": "14res (nhà hàng)", "14lap": "14lap (laptop)",
        "15res": "15res (nhà hàng)", "16res": "16res (nhà hàng)"}
EMC_NAME = {"14lap": "lap14", "14res": "res14", "15res": "res15", "16res": "res16"}
MVP_NAME = {"14lap": "laptop14", "14res": "rest14", "15res": "rest15", "16res": "rest16"}

# thứ tự từ đơn giản đến phức tạp, như trong báo cáo
MODELS = [("rule", "Luật cú pháp + từ điển"),
          ("crf", "CRF + hồi quy logistic"),
          ("gts-bilstm", "GTS-BiLSTM"),
          ("gts-bert", "GTS-BERT"),
          ("emcgcn", "EMC-GCN"),
          ("span-aste", "Span-ASTE"),
          ("mvp", "MvP (T5-base)")]
LABEL = dict(MODELS)
SAVED_ONLY = {"span-aste"}          # không chạy trực tiếp, chỉ tra dự đoán lưu sẵn
NEEDS_CHECKPOINT = {"gts-bilstm", "gts-bert", "emcgcn", "mvp"}

MAX_TOKENS = 80                     # các mô hình lưới đệm câu tới 100 vị trí


def log(message):
    print("[demo] " + message, file=sys.stderr, flush=True)


# ----------------------------------------------------------------- tách từ và phân tích cú pháp

_PIECE = re.compile(r"\d+(?:[.,]\d+)+|\.{2,}|-{2,}|''|``|'(?:s|re|ve|ll|d|m)\b|\w+(?:[-']\w+)*|[^\w\s]", re.I)
_NOT = re.compile(r"^(.+)(n't)$", re.I)
_CLITIC = re.compile(r"^(.+)('(?:s|re|ve|ll|d|m))$", re.I)


def tokenize(text):
    """Tách từ kiểu Penn Treebank như dữ liệu huấn luyện: "don't" -> "do n't", "it's" -> "it 's",
    dấu câu đứng riêng. Câu đã tách sẵn thì giữ nguyên."""
    tokens = []
    for piece in _PIECE.findall(text.replace("’", "'").replace("‘", "'")):
        match = _NOT.match(piece) or _CLITIC.match(piece)
        if match:
            tokens.extend(match.groups())
        else:
            tokens.append(piece)
    return tokens


class Parser(object):
    """Từ loại và cây cú pháp phụ thuộc của một câu.

    Câu thuộc ASTE-Data-V2 dùng bản phân tích sẵn đi kèm dữ liệu EMC-GCN (đúng bản mà luật, CRF
    và EMC-GCN đã dùng khi chấm điểm). Câu khác được phân tích bằng Stanza lúc chạy."""

    def __init__(self, use_stanza=True):
        self.known = {}
        for name in EMC_NAME.values():
            for split in ("train", "dev", "test"):
                path = PARSED_DIR / name / (split + ".json")
                if not path.exists():
                    continue
                for pack in json.loads(path.read_text(encoding="utf-8")):
                    self.known[tuple(pack["sentence"].split())] = (
                        pack["postag"], [h - 1 for h in pack["head"]], pack["deprel"])
        self.use_stanza = use_stanza
        self.nlp = None

    def tokens(self, text):
        """Câu của dữ liệu (đã tách sẵn) giữ nguyên cách tách gốc; câu khác tách bằng `tokenize`."""
        as_given = text.split()
        return as_given if tuple(as_given) in self.known else tokenize(text)

    def stanza_parse(self, tokens):
        if self.nlp is None:
            import stanza
            log("nạp Stanza (lần đầu sẽ tải mô hình tiếng Anh)")
            processors = "tokenize,pos,lemma,depparse"
            stanza.download("en", processors=processors, verbose=False)
            self.nlp = stanza.Pipeline("en", processors=processors, tokenize_pretokenized=True,
                                       verbose=False)
        words = self.nlp([tokens]).sentences[0].words
        return [w.xpos for w in words], [w.head - 1 for w in words], [w.deprel for w in words]

    def parse(self, tokens, use_known=True):
        """{"tokens", "pos", "head", "deprel", "source"}; head[i] là vị trí từ cha (từ 0), -1 là gốc."""
        key = tuple(tokens)
        if use_known and key in self.known:
            pos, head, deprel = self.known[key]
            source = "bản phân tích sẵn của dữ liệu"
        elif self.use_stanza:
            pos, head, deprel = self.stanza_parse(tokens)
            source = "Stanza"
        else:
            raise RuntimeError("câu ngoài dữ liệu cần Stanza để phân tích cú pháp")
        return {"id": "demo", "tokens": list(tokens), "triplets": [], "pos": list(pos),
                "head": list(head), "deprel": list(deprel), "source": source}


def from_index(tokens, triplets):
    """(a_start, a_end, o_start, o_end, cảm xúc) -> dict bộ ba của demo."""
    out = []
    for a_start, a_end, o_start, o_end, sentiment in sorted(triplets):
        out.append({"aspect": " ".join(tokens[a_start:a_end + 1]),
                    "opinion": " ".join(tokens[o_start:o_end + 1]),
                    "sentiment": str(sentiment), "a": (a_start, a_end), "o": (o_start, o_end)})
    return out


# ----------------------------------------------------------------- baseline không học sâu

def _baselines():
    path = str(ROOT / "models" / "baselines")
    if path not in sys.path:
        sys.path.insert(0, path)
    import common
    return common


class RulePredictor(object):
    def __init__(self, tap):
        common = _baselines()
        import rule
        self.rule = rule
        self.lexicon = common.load_lexicon()
        self.train_sentiment = rule.train_sentiment_stats(common.load(tap, "train"))

    def predict(self, parsed):
        return from_index(parsed["tokens"],
                          self.rule.predict(parsed, self.lexicon, self.train_sentiment)), ""


class CrfPredictor(object):
    """Huấn luyện lại trên tập train lúc khởi động (vài giây trên CPU, không có yếu tố ngẫu nhiên)."""

    def __init__(self, tap):
        common = _baselines()
        import crf
        self.pipeline = crf.Pipeline(common.load_lexicon()).fit(common.load(tap, "train"))

    def predict(self, parsed):
        return from_index(parsed["tokens"], self.pipeline.predict(parsed)), ""


# ----------------------------------------------------------------- mô hình học sâu trong tiến trình

# GTS (hai bản) và EMC-GCN đều có module tên data, utils, model: nạp bản nào thì xoá khỏi
# sys.modules ngay sau đó để bản sau không lấy nhầm.
_SHARED_NAMES = ("data", "utils", "model", "attention_module", "prepare_vocab")


@contextlib.contextmanager
def code_dir(path):
    path = str(path)
    for name in _SHARED_NAMES:
        sys.modules.pop(name, None)
    sys.path.insert(0, path)
    try:
        yield
    finally:
        sys.path.remove(path)
        for name in _SHARED_NAMES:
            sys.modules.pop(name, None)


class GtsPredictor(object):
    SENTIMENT = {3: "NEG", 4: "NEU", 5: "POS"}

    def __init__(self, name, tap, checkpoint, device):
        import torch
        self.torch, self.name = torch, name
        folder = "BertModel" if name == "gts-bert" else "NNModel"
        with code_dir(ROOT / "models" / "GTS" / "code" / folder):
            import data
            import utils
            self.data, self.utils = data, utils
            # checkpoint lưu cả đối tượng mô hình nên phải nạp khi module của GTS đang import được
            self.model = torch.load(str(checkpoint), map_location=device, weights_only=False)
        self.model.eval()
        self.args = self.model.args
        self.args.device = device
        self.args.batch_size = 1
        if name == "gts-bilstm":
            path = ROOT / "models" / "GTS" / "data" / "doubleembedding" / "word_idx.json"
            self.word2index = json.loads(path.read_text(encoding="utf-8"))
        else:
            from transformers import BertTokenizer
            self.tokenizer = BertTokenizer.from_pretrained(self.args.bert_tokenizer_path)

    def predict(self, parsed):
        tokens, torch = parsed["tokens"], self.torch
        pack = {"id": "0", "sentence": " ".join(tokens), "triples": []}
        note = ""
        with torch.no_grad():
            if self.name == "gts-bilstm":
                unknown = [w for w in tokens if w not in self.word2index]
                if unknown:
                    note = "từ không có trong từ điển embedding: " + ", ".join(unknown)
                instance = self.data.Instance(pack, self.word2index, self.args)
                batch = self.data.DataIterator([instance], self.args).get_batch(0)
                _, sentence_tokens, lengths, masks, _, _, _ = batch
                grid = torch.argmax(self.model(sentence_tokens, lengths, masks)[-1], dim=3)
                size = self.args.max_sequence_len
                padded = torch.zeros(1, size, size)
                padded[:, :grid.shape[1], :grid.shape[1]] = grid
                found = self.utils.predicted_tuples(self.args, padded.tolist(), lengths.tolist())[0]
            else:
                instance = self.data.Instance(self.tokenizer, pack, self.args)
                batch = self.data.DataIterator([instance], self.args).get_batch(0)
                _, bert_tokens, lengths, masks, sens_lens, token_ranges, _, tags = batch
                grid = torch.argmax(self.model(bert_tokens, masks), dim=3)
                metric = self.utils.Metric(self.args, grid.tolist(), tags.tolist(), lengths.tolist(),
                                           sens_lens, token_ranges, ignore_index=-1)
                found = metric.predicted_tuples()[0]
        triplets = [(al, ar, pl, pr, self.SENTIMENT[s]) for al, ar, pl, pr, s in found]
        return from_index(tokens, triplets), note


class EmcgcnPredictor(object):
    SENTIMENT = {7: "NEG", 8: "NEU", 9: "POS"}

    def __init__(self, tap, checkpoint, device):
        import torch
        self.torch = torch
        with code_dir(ROOT / "models" / "EMCGCN-ASTE" / "code"):
            import data
            import utils
            from model import EMCGCN
            from prepare_vocab import VocabHelp
            from transformers import BertTokenizer
            self.data, self.utils = data, utils
            saved = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
            self.args = argparse.Namespace(**saved["model_args"])
            self.args.device = device
            self.args.batch_size = 1
            self.model = EMCGCN(self.args)
            self.model.load_state_dict(saved["model_state_dict"])
            self.model = self.model.to(device).eval()
            folder = PARSED_DIR / EMC_NAME[tap]

            class Unpickler(pickle.Unpickler):
                # file từ điển được lưu khi prepare_vocab.py chạy như chương trình chính
                def find_class(self, module, name):
                    if name == "VocabHelp":
                        return VocabHelp
                    return pickle.Unpickler.find_class(self, module, name)

            self.vocabs = []
            for kind in ("post", "deprel", "postag", "synpost"):
                with open(str(folder / "vocab_{}.vocab".format(kind)), "rb") as f:
                    self.vocabs.append(Unpickler(f).load())
            self.tokenizer = BertTokenizer.from_pretrained(self.args.bert_model_path)

    def predict(self, parsed):
        tokens, torch = parsed["tokens"], self.torch
        pack = {"id": "0", "sentence": " ".join(tokens), "triples": [], "postag": parsed["pos"],
                "head": [h + 1 for h in parsed["head"]], "deprel": parsed["deprel"]}
        with torch.no_grad():
            instance = self.data.Instance(self.tokenizer, pack, *self.vocabs, self.args)
            (_, _, bert_tokens, lengths, masks, sens_lens, token_ranges, _, tags, position, deprel,
             postag, synpost, _) = self.data.DataIterator([instance], self.args).get_batch(0)
            scores = self.model(bert_tokens, masks, position, deprel, postag, synpost)[-1]
            grid = torch.argmax(scores, dim=3)
        metric = self.utils.Metric(self.args, grid.cpu().tolist(), tags.cpu().tolist(),
                                   lengths.cpu().tolist(), sens_lens, token_ranges, ignore_index=-1)
        found = metric.score_uniontags_print()[4][0]
        triplets = [(al, ar, pl, pr, self.SENTIMENT[s]) for al, ar, pl, pr, s in found]
        return from_index(tokens, triplets), ""


# ----------------------------------------------------------------- MvP ở tiến trình riêng

class MvpClient(object):
    """Gửi từng câu cho `mvp_worker.py` qua stdin/stdout, mỗi dòng một JSON."""

    def __init__(self, python, checkpoints, device=None):
        command = [python, "-u", str(ROOT / "demo" / "mvp_worker.py")]
        if device:
            command += ["--device", device]
        for tap, path in sorted(checkpoints.items()):
            command += ["--ckpt", "{}={}".format(tap, path)]
        self.lock = threading.Lock()
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        universal_newlines=True, bufsize=1)
        ready = self._read()
        log("MvP sẵn sàng trên " + ready.get("device", "?"))

    def _read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("tiến trình MvP đã dừng (mã {})".format(self.process.poll()))
        answer = json.loads(line)
        if "error" in answer:
            raise RuntimeError("MvP: " + answer["error"])
        return answer

    def ask(self, request):
        with self.lock:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
            return self._read()

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()


class MvpPredictor(object):
    def __init__(self, client, tap):
        self.client, self.tap = client, tap
        self.views, self.constrained = 5, True
        client.ask({"load": tap})

    def predict(self, parsed):
        tokens = parsed["tokens"]
        answer = self.client.ask({"tap": self.tap, "sentence": " ".join(tokens),
                                  "views": self.views, "constrained": self.constrained})
        triplets = []
        for aspect, opinion, sentiment in answer["triplets"]:
            triplets.append({"aspect": aspect, "opinion": opinion, "sentiment": sentiment,
                             "a": find_span(tokens, aspect), "o": find_span(tokens, opinion)})
        return triplets, "{} góc nhìn, giữ bộ ba có từ {:g} phiếu".format(
            len(answer["raws"]), len(answer["raws"]) / 2)


def find_span(tokens, text):
    """Vị trí đầu tiên của cụm `text` trong câu, None nếu không thấy. Không phân biệt hoa thường
    và bỏ qua khoảng trắng, vì MvP sinh chữ nên "calf 's liver" có thể ra thành "calf's liver"."""
    target = "".join(text.lower().split())
    lowered = [t.lower() for t in tokens]
    if not target:
        return None
    for start in range(len(lowered)):
        joined = ""
        for end in range(start, len(lowered)):
            joined += lowered[end]
            if joined == target:
                return (start, end)
            if not target.startswith(joined):
                break
    return None


# ----------------------------------------------------------------- dự đoán lưu sẵn

class SavedPredictor(object):
    """Tra dự đoán đã commit trong results/preds; chỉ có các câu của tập test."""

    def __init__(self, model, tap, seed=0):
        self.by_tokens = {}
        path = ROOT / "results" / "preds" / model / tap / "seed{}.jsonl".format(seed)
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                self.by_tokens[tuple(t.lower() for t in record["tokens"])] = record

    def predict(self, parsed):
        record = self.by_tokens.get(tuple(t.lower() for t in parsed["tokens"]))
        if record is None:
            return None, "không chạy trực tiếp; câu này không có trong tập test nên không có dự đoán lưu sẵn"
        return saved_triplets(record), "dự đoán lưu sẵn của tập test"


def saved_triplets(record):
    """Bộ ba trong một dòng của file dự đoán (định dạng của eval/aste_eval.py)."""
    tokens, out = record["tokens"], []
    for t in record["pred"]:
        a = tuple(t["aspect"]) if t.get("aspect") else None
        o = tuple(t["opinion"]) if t.get("opinion") else None
        aspect = " ".join(tokens[a[0]:a[1] + 1]) if a else t.get("aspect_text", "")
        opinion = " ".join(tokens[o[0]:o[1] + 1]) if o else t.get("opinion_text", "")
        out.append({"aspect": aspect, "opinion": opinion, "sentiment": t["sentiment"],
                    "a": a or find_span(tokens, aspect), "o": o or find_span(tokens, opinion)})
    return out


# ----------------------------------------------------------------- nơi giữ các mô hình đã nạp

def checkpoint_path(root, model, tap, seed=0):
    root = pathlib.Path(root)
    if model == "mvp":
        return root / "mvp" / MVP_NAME[tap] / "seed{}".format(seed) / "final"
    return root / model / "{}-seed{}.pt".format(tap, seed)


class Hub(object):
    """Nạp mô hình khi cần và giữ lại; một khoá chung vì Gradio gọi từ nhiều luồng."""

    def __init__(self, checkpoints=CHECKPOINTS, mvp_python=None, device=None, fetch=False,
                 use_stanza=True):
        self.checkpoints = pathlib.Path(checkpoints)
        self.mvp_python = mvp_python or os.environ.get("ASTE_MVP_PYTHON") or sys.executable
        self.device = device
        self.fetch = fetch
        self.parser = Parser(use_stanza)
        self.loaded, self.failed = {}, {}
        self.mvp_client = None
        self.lock = threading.RLock()

    def pick_device(self):
        if self.device is None:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def has_checkpoint(self, model, tap):
        return checkpoint_path(self.checkpoints, model, tap).exists()

    def taps(self):
        """Các tập có ít nhất một checkpoint trên máy; nếu được phép tải thì là cả 4 tập."""
        if self.fetch:
            return list(TAPS)
        return [tap for tap in TAPS if any(self.has_checkpoint(m, tap) for m in NEEDS_CHECKPOINT)]

    def _build(self, model, tap):
        if model == "rule":
            return RulePredictor(tap)
        if model == "crf":
            return CrfPredictor(tap)
        if model in SAVED_ONLY:
            return SavedPredictor(model, tap)
        path = checkpoint_path(self.checkpoints, model, tap)
        if not path.exists() and self.fetch:
            import fetch_checkpoints
            fetch_checkpoints.fetch(model, tap, self.checkpoints)
        if not path.exists():
            raise FileNotFoundError("chưa có checkpoint {}".format(path))
        if model == "mvp":
            if self.mvp_client is None:
                self.mvp_client = MvpClient(self.mvp_python, self._mvp_checkpoints(), self.device)
            return MvpPredictor(self.mvp_client, tap)
        if model in ("gts-bilstm", "gts-bert"):
            return GtsPredictor(model, tap, path, self.pick_device())
        if model == "emcgcn":
            return EmcgcnPredictor(tap, path, self.pick_device())
        raise KeyError(model)

    def _mvp_checkpoints(self):
        return {tap: str(checkpoint_path(self.checkpoints, "mvp", tap)) for tap in TAPS}

    def get(self, model, tap):
        key = (model, tap)
        with self.lock:
            if key in self.failed:
                raise RuntimeError(self.failed[key])
            if key not in self.loaded:
                log("nạp {} cho tập {}".format(model, tap))
                try:
                    self.loaded[key] = self._build(model, tap)
                except Exception as error:
                    self.failed[key] = "{}: {}".format(type(error).__name__, error)
                    raise
            return self.loaded[key]

    def predict(self, model, tap, parsed):
        with self.lock:
            return self.get(model, tap).predict(parsed)

    def close(self):
        if self.mvp_client is not None:
            self.mvp_client.close()
