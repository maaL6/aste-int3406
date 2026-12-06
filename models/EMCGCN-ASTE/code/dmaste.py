"""Evaluate a saved SemEval EMC-GCN checkpoint on a converted DMASTE subset."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "eval"))
from aste_eval import count_index, count_text, make_record, prf


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def load_gold(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("The filtered evaluation subset is empty")
    ids = set()
    for row in rows:
        if row["id"] in ids:
            raise ValueError("Duplicate gold ID: " + row["id"])
        ids.add(row["id"])
        tokens = row["tokens"]
        if not tokens or not all(isinstance(token, str) for token in tokens):
            raise ValueError("Invalid tokens: " + row["id"])
        row["triplets"] = [tuple(triplet) for triplet in row["triplets"]]
        for a, b, c, d, sentiment in row["triplets"]:
            if not all(type(index) is int for index in (a, b, c, d)):
                raise ValueError("Span indices must be integers")
            if not (0 <= a <= b < len(tokens) and 0 <= c <= d < len(tokens)):
                raise ValueError("Invalid span: " + row["id"])
            if sentiment not in {"POS", "NEG", "NEU"}:
                raise ValueError("Invalid sentiment: " + row["id"])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input-json", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    options = parser.parse_args()
    if options.batch_size < 1:
        parser.error("batch-size must be positive")
    if options.output_dir.exists() and any(options.output_dir.iterdir()):
        parser.error("Use an empty output directory for this evaluation attempt")

    import torch
    from data import DataIterator, load_data_instances
    from model import EMCGCN
    # Upstream vocabulary pickles refer to __main__.VocabHelp.
    from prepare_vocab import VocabHelp
    import utils
    globals()["VocabHelp"] = VocabHelp

    checkpoint = torch.load(options.checkpoint, map_location="cpu", weights_only=True)
    model_args = argparse.Namespace(**checkpoint["model_args"])
    source_dataset = model_args.dataset
    if source_dataset not in {"res14", "lap14", "res15", "res16"}:
        raise ValueError("Expected a SemEval source checkpoint")
    model_args.device = options.device
    model_args.batch_size = options.batch_size
    vocab_dir = ROOT / "models/EMCGCN-ASTE/data/D2" / source_dataset
    vocabs = []
    vocab_hashes = {}
    for name in ("post", "deprel", "postag", "synpost"):
        path = vocab_dir / f"vocab_{name}.vocab"
        vocab = VocabHelp.load_vocab(str(path))
        if len(vocab) != getattr(model_args, f"{name}_size"):
            raise ValueError(f"Vocabulary size differs from checkpoint: {name}")
        vocabs.append(vocab)
        vocab_hashes[path.name] = digest(path)

    gold = load_gold(options.gold)
    packs = json.loads(options.input_json.read_text(encoding="utf-8"))
    if len(packs) != len(gold):
        raise ValueError("Converted input and gold have different sentence counts")
    for pack, row in zip(packs, gold):
        if pack["id"] != row["id"] or pack["sentence"].split() != row["tokens"]:
            raise ValueError("Converted input and gold alignment differs")
        # Model inference requires token/syntax features only.
        pack["triples"] = []

    unknown_dependencies = sum(label not in vocabs[1].stoi for pack in packs for label in pack["deprel"])
    dependency_count = sum(len(pack["deprel"]) for pack in packs)
    unknown_pos_pairs = sum(tuple(sorted((left, right))) not in vocabs[2].stoi
                            for pack in packs for left in pack["postag"] for right in pack["postag"])
    pos_pair_count = sum(len(pack["postag"]) ** 2 for pack in packs)
    instances = load_data_instances(packs, *vocabs, model_args)
    dataset = DataIterator(instances, model_args)
    model = EMCGCN(model_args)
    model.load_state_dict(checkpoint["model_state_dict"])
    del checkpoint
    model = model.to(options.device)
    model.eval()
    decoder = utils.Metric(model_args, [], [], [], [], [])
    sentiments = {7: "NEG", 8: "NEU", 9: "POS"}
    output = []
    model_seconds = 0.0
    cuda = str(options.device).startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats(options.device)
    with torch.inference_mode():
        for batch_index in range(dataset.batch_count):
            if cuda:
                torch.cuda.synchronize(options.device)
            start = time.perf_counter()
            batch = dataset.get_batch(batch_index)
            ids, sentences, tokens, lengths, masks, word_lengths, ranges = batch[:7]
            predictions = model(tokens, masks, *batch[9:13])[-1].argmax(dim=3).cpu().tolist()
            if cuda:
                torch.cuda.synchronize(options.device)
            model_seconds += time.perf_counter() - start
            for sentence_id, tags, word_length, token_ranges in zip(ids, predictions, word_lengths, ranges):
                aspects = utils.get_aspects(tags, word_length, token_ranges)
                opinions = utils.get_opinions(tags, word_length, token_ranges)
                decoded = decoder.find_triplet(tags, aspects, opinions, token_ranges)
                triplets = [(a, b, c, d, sentiments[s]) for a, b, c, d, s in decoded]
                row = gold[len(output)]
                if row["id"] != sentence_id:
                    raise ValueError("Batch iterator changed sentence order")
                output.append(make_record(row, triplets))

    if len(output) != len(gold):
        raise ValueError("Missing output sentences")
    precision, recall, f1 = prf(*count_text(gold, output))
    index_p, index_r, index_f1 = prf(*count_index(gold, output))
    metrics = {
        "evaluation": "zero-shot, DMASTE explicit-only filtered subset",
        "source_dataset": source_dataset, "source_seed": model_args.seed,
        "checkpoint_sha256": digest(options.checkpoint), "vocab_sha256": vocab_hashes,
        "input_sha256": digest(options.input_json), "gold_sha256": digest(options.gold),
        "so_cau": len(gold), "test_p": precision, "test_r": recall, "test_f1": f1,
        "test_p_chi_so": index_p, "test_r_chi_so": index_r, "test_f1_chi_so": index_f1,
        "batch_size": options.batch_size, "max_sequence_len": model_args.max_sequence_len,
        "ms_moi_cau": model_seconds * 1000 / len(gold),
        "mb_gpu_infer": torch.cuda.max_memory_allocated(options.device) / 1024**2 if cuda else 0,
        "latency_scope": "batch transfer, model, argmax, CPU transfer; excludes preprocessing/decoding",
        "unknown_dependencies": unknown_dependencies, "dependency_count": dependency_count,
        "unknown_pos_pairs": unknown_pos_pairs, "pos_pair_count": pos_pair_count,
    }
    options.output_dir.mkdir(parents=True, exist_ok=True)
    (options.output_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output), encoding="utf-8",
    )
    (options.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
