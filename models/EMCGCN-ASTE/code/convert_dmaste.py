"""Convert DMASTE into explicit-only EMC-GCN inputs without changing token indices."""

import argparse
import ast
from collections import Counter
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import tempfile


SENTIMENTS = {"POS": "positive", "NEG": "negative", "NEU": "neutral"}
DOMAINS = ("beauty", "book", "electronics", "fashion", "grocery", "home", "pet", "toy")
REASONS = (
    "malformed_record", "empty_sentence", "invalid_triplet", "invalid_sentiment",
    "invalid_span", "implicit", "too_long", "tokenization_mismatch",
)


class RejectedRecord(ValueError):
    def __init__(self, reason, detail, triplet_count=0):
        super().__init__(detail)
        self.reason = reason
        self.triplet_count = triplet_count


def parse_record(line, implicit_mode="reject"):
    """Return tokens and inclusive endpoint triplets; reject an entire invalid sentence.

    implicit_mode="reject" loại cả câu có thành phần ẩn (cách cũ). "drop" chỉ bỏ các bộ ba
    ẩn và giữ câu nếu còn ít nhất một bộ ba, giống cách lọc của MvP và Span-ASTE.
    """
    parts = line.rstrip("\r\n").split("####")
    if len(parts) != 3:
        raise RejectedRecord("malformed_record", "Expected sentence####triplets####subdomain")
    sentence, annotations, subdomain = parts
    try:
        triples = ast.literal_eval(annotations)
    except (ValueError, SyntaxError):
        raise RejectedRecord("malformed_record", "Triplets are not a valid Python literal")
    if not isinstance(triples, (list, tuple)):
        raise RejectedRecord("malformed_record", "Triplets must be a list or tuple")
    count = len(triples)
    tokens = sentence.strip().split()
    if not tokens:
        raise RejectedRecord("empty_sentence", "Sentence has no tokens", count)

    parsed = []
    implicit = False
    for triple in triples:
        if not isinstance(triple, (list, tuple)) or len(triple) != 3:
            raise RejectedRecord("invalid_triplet", "Expected aspect, opinion, sentiment", count)
        aspect, opinion, sentiment = triple
        if not isinstance(sentiment, str) or sentiment not in SENTIMENTS:
            raise RejectedRecord("invalid_sentiment", repr(sentiment), count)
        endpoints = []
        triple_implicit = False
        for span in (aspect, opinion):
            if not isinstance(span, (list, tuple)) or len(span) not in (1, 2):
                raise RejectedRecord("invalid_span", "Span must contain one index or two endpoints", count)
            if any(type(index) is not int for index in span):
                raise RejectedRecord("invalid_span", "Span indices must be integers", count)
            if list(span) == [-1]:
                implicit = True
                triple_implicit = True
                endpoints.extend([-1, -1])
                continue
            start, end = span[0], span[-1]
            if not 0 <= start <= end < len(tokens):
                raise RejectedRecord("invalid_span", f"Invalid endpoints {span} for {len(tokens)} tokens", count)
            endpoints.extend([start, end])
        if triple_implicit and implicit_mode == "drop":
            continue
        parsed.append(endpoints + [sentiment])
    if implicit and implicit_mode == "reject":
        raise RejectedRecord("implicit", "At least one aspect or opinion is implicit", count)
    if implicit and not parsed:
        raise RejectedRecord("implicit", "Every triplet has an implicit aspect or opinion", count)
    return {"sentence": sentence.strip(), "tokens": tokens, "triplets": parsed,
            "subdomain": subdomain.strip()}


def check_tokenization(record, tokenizer, max_sequence_len):
    """Apply exactly the length/alignment constraints used by EMC-GCN's data loader."""
    encoded = tokenizer.encode(record["sentence"])
    triplet_count = len(record["triplets"])
    if len(encoded) > max_sequence_len:
        raise RejectedRecord("too_long", f"{len(encoded)} BERT tokens exceed {max_sequence_len}", triplet_count)
    per_word = [tokenizer.encode(word, add_special_tokens=False) for word in record["tokens"]]
    # Also compare token IDs so equal lengths cannot hide a different word alignment.
    word_ids = [token for word in per_word for token in word]
    if any(not word for word in per_word) or encoded[1:-1] != word_ids or len(encoded) != len(word_ids) + 2:
        raise RejectedRecord("tokenization_mismatch", "Sentence and word tokenization differ", triplet_count)


def bio_tags(tokens, start, end):
    tags = ["O"] * len(tokens)
    tags[start] = "B"
    for index in range(start + 1, end + 1):
        tags[index] = "I"
    return " ".join(word + "\\" + tag for word, tag in zip(tokens, tags))


def make_records(record, sentence_id, parse_syntax):
    """Use parse_syntax(tokens) -> (postag, head, deprel) and return model/gold records."""
    tokens = record["tokens"]
    postag, head, deprel = parse_syntax(tokens)
    if not (len(postag) == len(head) == len(deprel) == len(tokens)):
        raise ValueError(f"Syntax parser changed token count for {sentence_id}")
    if any(not tag for tag in postag) or any(not relation for relation in deprel):
        raise ValueError(f"Missing syntactic annotation for {sentence_id}")
    if any(type(index) is not int or not 0 <= index <= len(tokens) for index in head):
        raise ValueError(f"Invalid dependency heads for {sentence_id}")
    triples = []
    for a_start, a_end, o_start, o_end, sentiment in record["triplets"]:
        triples.append({
            "target_tags": bio_tags(tokens, a_start, a_end),
            "opinion_tags": bio_tags(tokens, o_start, o_end),
            "sentiment": SENTIMENTS[sentiment],
        })
    model = {"id": sentence_id, "sentence": record["sentence"], "postag": postag,
             "head": head, "deprel": deprel, "triples": triples}
    gold = {"id": sentence_id, "tokens": tokens, "triplets": record["triplets"],
            "subdomain": record["subdomain"]}
    return model, gold


def convert_split(source_path, output_dir, domain, split, tokenizer, parse_syntax, max_sequence_len,
                  implicit_mode="reject"):
    models, golds, rejected = [], [], []
    counts = Counter()
    source_bytes = source_path.read_bytes()
    for row_index, line in enumerate(source_bytes.decode("utf-8-sig").splitlines()):
        if not line.strip():
            counts["blank_lines"] += 1
            continue
        sentence_id = f"dmaste-{domain}-{split}-{row_index}"
        counts["input_sentences"] += 1
        try:
            record = parse_record(line, implicit_mode)
            check_tokenization(record, tokenizer, max_sequence_len)
        except RejectedRecord as error:
            counts[error.reason] += 1
            counts["input_triplets"] += error.triplet_count
            rejected.append({"id": sentence_id, "source_line": row_index + 1,
                             "reason": error.reason, "detail": str(error)})
            continue
        counts["input_triplets"] += len(record["triplets"])
        model, gold = make_records(record, sentence_id, parse_syntax)
        models.append(model)
        golds.append(gold)
        counts["kept_triplets"] += len(record["triplets"])

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{split}.json").write_text(json.dumps(models, ensure_ascii=False, indent=2), encoding="utf-8")
    for suffix, records in (("gold", golds), ("rejected", rejected)):
        with (output_dir / f"{split}.{suffix}.jsonl").open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {
        "domain": domain, "split": split,
        "input_sentences": counts["input_sentences"], "kept_sentences": len(models),
        "rejected_sentences": len(rejected), "blank_lines": counts["blank_lines"],
        "input_triplets": counts["input_triplets"], "kept_triplets": counts["kept_triplets"],
        "coverage_percent": 100 * len(models) / counts["input_sentences"] if counts["input_sentences"] else 0,
        **{reason: counts[reason] for reason in REASONS},
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="DMASTE dataset directory")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=["beauty", "electronics"])
    parser.add_argument("--splits", nargs="+", choices=["train", "dev", "test"], default=["test"])
    parser.add_argument("--bert_model_path", default="bert-base-uncased")
    parser.add_argument("--max_sequence_len", type=int, default=102)
    parser.add_argument("--spacy_model", default="en_core_web_sm")
    parser.add_argument("--implicit", choices=["reject", "drop"], default="reject",
                        help="reject: loại cả câu có thành phần ẩn; drop: chỉ bỏ bộ ba ẩn")
    parser.add_argument("--source_ref", default=None, help="Optional upstream commit used to download source")
    args = parser.parse_args()
    if args.max_sequence_len < 3:
        parser.error("max_sequence_len must be at least 3")
    if len(set(args.domains)) != len(args.domains) or len(set(args.splits)) != len(args.splits):
        parser.error("Duplicate domains or splits")
    if args.output.exists():
        parser.error("Output already exists. Choose a new output directory to preserve prior preprocessing.")
    jobs = [(domain, split, args.source / domain / f"{split}.txt")
            for domain in args.domains for split in args.splits]
    for _, _, path in jobs:
        if not path.is_file():
            parser.error(f"Missing source file: {path}")

    import spacy
    from spacy.tokens import Doc
    from transformers import BertTokenizer

    tokenizer = BertTokenizer.from_pretrained(args.bert_model_path)
    nlp = spacy.load(args.spacy_model, disable=["ner"])
    if "parser" not in nlp.pipe_names or "tagger" not in nlp.pipe_names:
        parser.error("spaCy pipeline must contain parser and tagger")

    def parse_syntax(tokens):
        doc = nlp(Doc(nlp.vocab, words=tokens))
        if [token.text for token in doc] != tokens:
            raise ValueError("spaCy changed the input token sequence")
        return ([token.tag_ for token in doc],
                [0 if token.head.i == token.i else token.head.i + 1 for token in doc],
                [token.dep_ for token in doc])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dmaste-convert-", dir=args.output.parent) as staging:
        stage = Path(staging)
        rows = []
        for domain, split, source_path in jobs:
            row = convert_split(source_path, stage / domain, domain, split, tokenizer,
                                parse_syntax, args.max_sequence_len, args.implicit)
            rows.append(row)
            print(f"{domain}/{split}: {row['kept_sentences']}/{row['input_sentences']} sentences retained ({row['coverage_percent']:.2f}%)", flush=True)
        (stage / "coverage.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        with (stage / "coverage.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        provenance = {
            "source_ref": args.source_ref, "source_directory": str(args.source.resolve()),
            "domains": args.domains, "splits": args.splits,
            "bert_model_path": args.bert_model_path, "max_sequence_len": args.max_sequence_len,
            "spacy_model": args.spacy_model, "spacy_model_version": nlp.meta.get("version"),
            "spacy_version": spacy.__version__,
            "transformers_version": importlib.metadata.version("transformers"),
            "implicit_mode": args.implicit,
            "subset": "entire sentences with explicit aspect and opinion, valid spans and aligned BERT tokenization",
            "filter_order": list(REASONS),
            "triplet_count_note": "Malformed records whose annotations cannot be parsed have unknown triplet counts; inspect rejected records.",
        }
        (stage / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        stage.replace(args.output)
    print("Prepared data:", args.output)


if __name__ == "__main__":
    main()
