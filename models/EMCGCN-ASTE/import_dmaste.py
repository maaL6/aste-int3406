"""Validate/import EMC-GCN DMASTE output ZIPs; check the two source seeds.

python models/EMCGCN-ASTE/import_dmaste.py --dry-run path/to/run.zip
python models/EMCGCN-ASTE/import_dmaste.py path/to/run.zip
python models/EMCGCN-ASTE/import_dmaste.py --check --source 14res
"""

import argparse
import ast
from collections import Counter
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))

from aste_eval import count_index, count_text, make_record, prf  # noqa: E402


SOURCES = {"14lap": "lap14", "14res": "res14", "15res": "res15", "16res": "res16"}
DOMAINS = {"beauty", "book", "electronics", "fashion", "grocery", "home", "pet", "toy"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(content):
    return hashlib.sha256(content).hexdigest()


def close(actual, expected, message):
    require(math.isclose(float(actual), expected, rel_tol=1e-9, abs_tol=1e-8), message)


def safe_name(name):
    path = PurePosixPath(name)
    require(name and not path.is_absolute() and "\\" not in name and ":" not in name
            and all(part not in ("", ".", "..") for part in name.rstrip("/").split("/")),
            f"Đường dẫn ZIP không hợp lệ: {name}")


def records(content):
    return [json.loads(line) for line in content.decode("utf-8-sig").splitlines() if line.strip()]


def validate_files(files):
    """Validate the same flat file layout used for saved results and ZIP imports."""
    def document(name):
        return json.loads(files[name].decode("utf-8-sig"))

    done = document("metadata/completed.json")
    env = document("metadata/environment.json")
    provenance = document("converted/provenance.json")
    source, seed, domains = done["source_dataset"], done["source_seed"], done["domains"]
    require(source in SOURCES and type(seed) is int and seed in (0, 1), "Sai tập nguồn hoặc seed")
    require(isinstance(domains, list) and domains and len(set(domains)) == len(domains)
            and set(domains) <= DOMAINS, "Danh sách miền không hợp lệ")
    require(re.fullmatch(r"[A-Za-z0-9_+.-]{1,120}", done["run_id"]) is not None, "Run ID không hợp lệ")
    require(env["experiment"] == "zero-shot" and env["source_dataset"] == SOURCES[source]
            and env["source_seed"] == seed and env["domains"] == domains, "Metadata không khớp lượt chạy")
    require(env["scope"] == done["scope"], "Phạm vi đánh giá không khớp")
    require(provenance["source_ref"] == env["upstream_commit"] and provenance["domains"] == domains
            and provenance["splits"] == ["test"], "Nguồn dữ liệu không khớp")
    require(provenance["spacy_version"] == env["spacy"]
            and provenance["transformers_version"] == env["transformers"]
            and provenance["spacy_model"] == env["spacy_model"]
            and provenance["spacy_model_version"] == env["spacy_model_version"], "Phiên bản parser không khớp")
    require(sha(files["metadata/emcgcn-package.json"])[:12] == env["package_id"], "Package ID sai")
    package = document("metadata/emcgcn-package.json")

    coverage_rows = document("converted/coverage.json")
    coverage = {row["domain"]: row for row in coverage_rows}
    require(len(coverage_rows) == len(coverage) == len(domains) and set(coverage) == set(domains), "Coverage sai miền")
    csv_rows = list(csv.DictReader(io.StringIO(files["summary.csv"].decode("utf-8-sig"))))
    summary = {row["domain"]: row for row in csv_rows}
    require(len(csv_rows) == len(summary) == len(domains) and set(summary) == set(domains), "Summary sai miền")
    signatures, metrics_by_domain = {}, {}
    for domain in domains:
        cov, row = coverage[domain], summary[domain]
        raw_bytes = files[f"raw/{domain}/test.txt"]
        raw_lines = raw_bytes.decode("utf-8-sig").splitlines()
        raw_ids = {f"dmaste-{domain}-test-{i}" for i, line in enumerate(raw_lines) if line.strip()}
        input_bytes = files[f"converted/{domain}/test.json"]
        gold_bytes = files[f"converted/{domain}/test.gold.jsonl"]
        gold = records(gold_bytes)
        inputs = json.loads(input_bytes)
        predictions = records(files[f"{domain}/predictions.jsonl"])
        rejected = records(files[f"converted/{domain}/test.rejected.jsonl"])
        metrics = document(f"{domain}/metrics.json")
        gold_ids = [g["id"] for g in gold]
        rejected_ids = [r["id"] for r in rejected]
        require(gold and len(gold_ids) == len(set(gold_ids)) and len(rejected_ids) == len(set(rejected_ids)), "ID rỗng hoặc trùng")
        require(not set(gold_ids) & set(rejected_ids) and set(gold_ids) | set(rejected_ids) == raw_ids, "Thiếu/thừa ID so với dữ liệu gốc")
        require(len(inputs) == len(gold) == len(predictions) == metrics["so_cau"] == cov["kept_sentences"], "Số câu không khớp")
        require(cov["split"] == "test" and cov["input_sentences"] == len(raw_ids)
                and cov["rejected_sentences"] == len(rejected), "Coverage sai số câu")
        close(cov["coverage_percent"], 100 * len(gold) / len(raw_ids), "Coverage sai phần trăm")
        require(cov["source_sha256"] == sha(raw_bytes) and metrics["input_sha256"] == sha(input_bytes)
                and metrics["gold_sha256"] == sha(gold_bytes), "Checksum dữ liệu không khớp")
        for reason, count in Counter(r["reason"] for r in rejected).items():
            require(cov[reason] == count, "Số câu bị loại không khớp lý do")
        for g, pack, prediction in zip(gold, inputs, predictions):
            tokens = g["tokens"]
            require(isinstance(tokens, list) and tokens and all(isinstance(t, str) and t for t in tokens), "Gold tokens không hợp lệ")
            require(pack["id"] == prediction["id"] == g["id"] and pack["sentence"].split() == prediction["tokens"] == tokens, "Input/gold/prediction lệch thứ tự hoặc tokens")
            original_line = raw_lines[int(g["id"].rsplit("-", 1)[1])]
            sentence, annotations, _ = original_line.split("####")
            original_triplets = []
            for aspect, opinion, sentiment in ast.literal_eval(annotations):
                require(len(aspect) in (1, 2) and len(opinion) in (1, 2), "Span gốc sai định dạng")
                original_triplets.append([aspect[0], aspect[-1], opinion[0], opinion[-1], sentiment])
            require(sentence.split() == tokens and original_triplets == g["triplets"], "Gold khác dữ liệu gốc")
            for triplet in g["triplets"]:
                require(len(triplet) == 5, "Gold triplet sai định dạng")
                a, b, c, d, sentiment = triplet
                require(all(type(i) is int for i in (a, b, c, d)) and 0 <= a <= b < len(tokens)
                        and 0 <= c <= d < len(tokens) and sentiment in ("POS", "NEG", "NEU"), "Gold span/sentiment sai")
            g["triplets"] = [tuple(t) for t in g["triplets"]]
            require(isinstance(prediction["pred"], list), "Prediction phải là danh sách")
            predicted_triplets = []
            for t in prediction["pred"]:
                a, b = t["aspect"]
                c, d = t["opinion"]
                require(all(type(i) is int for i in (a, b, c, d)) and 0 <= a <= b < len(tokens)
                        and 0 <= c <= d < len(tokens) and t["sentiment"] in ("POS", "NEG", "NEU"), "Prediction span/sentiment sai")
                predicted_triplets.append((a, b, c, d, t["sentiment"]))
            require(prediction == make_record(g, predicted_triplets), "Prediction sai văn bản span, thứ tự hoặc có bộ ba trùng")
        require(cov["kept_triplets"] == sum(len(g["triplets"]) for g in gold), "Số bộ ba gold không khớp coverage")
        score_fields = ("test_p", "test_r", "test_f1", "test_p_chi_so", "test_r_chi_so", "test_f1_chi_so")
        scores = prf(*count_text(gold, predictions)) + prf(*count_index(gold, predictions))
        for field, score in zip(score_fields, scores):
            close(metrics[field], score, f"Điểm sai: {domain}/{field}")
        require(metrics["source_dataset"] == SOURCES[source] and metrics["source_seed"] == seed
                and metrics["checkpoint_sha256"] == env["checkpoint_sha256"]
                and metrics["batch_size"] == env["batch_size"]
                and metrics["max_sequence_len"] == provenance["max_sequence_len"], "Metrics sai cấu hình nguồn")
        require(row["source_dataset"] == source and row["source_seed"] == str(seed)
                and row["split"] == "test" and row["scope"] == done["scope"]
                and row["checkpoint_sha256"] == env["checkpoint_sha256"], "Summary sai cấu hình")
        for field, expected in (("input_sentences", len(raw_ids)), ("kept_sentences", len(gold)),
                                ("coverage_pct", round(cov["coverage_percent"], 2)),
                                ("precision", scores[0]), ("recall", scores[1]),
                                ("f1", scores[2]), ("f1_index", scores[5])):
            close(row[field], expected, f"Summary sai: {domain}/{field}")
        metrics_by_domain[domain] = metrics
        signatures[domain] = [sha(raw_bytes), sha(input_bytes), sha(gold_bytes)]
    config_fields = ("source_ref", "bert_model_path", "max_sequence_len", "spacy_model", "spacy_model_version",
                     "spacy_version", "transformers_version", "subset", "filter_order")
    vocab_hashes = metrics_by_domain[domains[0]]["vocab_sha256"]
    require(all(metrics["vocab_sha256"] == vocab_hashes for metrics in metrics_by_domain.values()),
            "Các miền dùng vocabulary nguồn khác nhau")
    inference_files = ["models/EMCGCN-ASTE/code/" + name for name in
                       ("data.py", "dmaste.py", "model.py", "utils.py")]
    inference_files.append("eval/aste_eval.py")
    signature = {
        "files": signatures, "preprocessing": {key: provenance[key] for key in config_fields},
        "vocab_sha256": vocab_hashes,
        "inference_code": {name: package["files"][name] for name in inference_files},
        "torch": env["torch"], "batch_size": env["batch_size"],
    }
    return {"source": source, "seed": seed, "domains": domains, "metrics": metrics_by_domain,
            "coverage": coverage, "signature": signature, "files": files}


def read_archive(path):
    with ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "ZIP có tên file trùng")
        for name in names:
            safe_name(name)
        done = json.loads(archive.read("metadata/completed.json"))
        source, seed = done["source_dataset"], done["source_seed"]
        require(source in SOURCES and type(seed) is int and seed in (0, 1), "Tập/seed ZIP sai")
        prefix = f"results/dmaste/emcgcn/{source}-seed{seed}/"
        files = {}
        for name in names:
            if name.endswith("/"):
                continue
            if name.startswith(prefix):
                target = name.removeprefix(prefix)
            elif name.startswith(("converted/", "raw/", "metadata/")) or name == "summary.csv":
                target = name
            else:
                raise ValueError(f"File ngoài cấu trúc DMASTE: {name}")
            require(target not in files, "Tên file đích bị trùng")
            files[target] = archive.read(name)
    return validate_files(files)


def destination(source, seed):
    return ROOT / "results/dmaste/emcgcn" / f"{source}-seed{seed}"


def read_saved(source, seed):
    directory = destination(source, seed)
    result = validate_files({path.relative_to(directory).as_posix(): path.read_bytes()
                             for path in directory.rglob("*") if path.is_file()})
    require(result["source"] == source and result["seed"] == seed, "Thư mục sai tập/seed")
    return result


def compare_pair(first, second):
    require(first["signature"] == second["signature"], "Hai seed khác dữ liệu, cấu hình tiền xử lý hoặc suy luận; cần dùng cùng tập con, parser, vocabulary và mã suy luận")


def import_archives(paths, dry_run=False):
    runs, planned = {}, {}
    for path in paths:
        run = read_archive(path)
        key = run["source"], run["seed"]
        if key in runs:
            require(runs[key]["files"] == run["files"], "Hai ZIP khác nhau cho cùng tập nguồn/seed")
        runs[key] = run
        base = destination(*key)
        require(base.resolve().is_relative_to(ROOT.resolve()), "Thư mục kết quả vượt workspace")
        for relative, content in run["files"].items():
            target = base / relative
            require(target.resolve().is_relative_to(base.resolve()), "File đích vượt thư mục kết quả")
            if target.exists():
                require(target.read_bytes() == content, f"File đã có nội dung khác: {target}")
            planned[target] = content
    for (source, seed), run in runs.items():
        other = runs.get((source, 1 - seed))
        if other is None and destination(source, 1 - seed).exists():
            other = read_saved(source, 1 - seed)
        if other:
            compare_pair(run, other)
    print(f"Đã kiểm chứng {len(runs)} lượt DMASTE; {len(planned)} file hợp lệ.")
    if dry_run:
        print("Dry run thành công; chưa ghi kết quả.")
        return runs
    for target, content in planned.items():
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
                temporary_path = Path(handle.name)
                handle.write(content)
            os.replace(temporary_path, target)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    print("Đã nhập vào results/dmaste/emcgcn. Dùng --check khi đủ seed 0 và 1.")
    return runs


def check_all(source):
    missing = [seed for seed in (0, 1) if not destination(source, seed).exists()]
    require(not missing, f"Thiếu kết quả {source}, seed {missing}; chưa thể tổng hợp hai seed")
    runs = [read_saved(source, seed) for seed in (0, 1)]
    compare_pair(*runs)
    print("Đủ hai seed, cùng dữ liệu/tiền xử lý; điểm khớp bộ chấm chung.")
    print("Miền          Câu giữ/tổng    Coverage   F1 seed0  F1 seed1   F1 TB ± nửa KC   F1 span TB ± nửa KC")
    for domain in sorted(runs[0]["domains"]):
        cov = runs[0]["coverage"][domain]
        values = [run["metrics"][domain]["test_f1"] for run in runs]
        indices = [run["metrics"][domain]["test_f1_chi_so"] for run in runs]
        print(f"{domain:<13} {cov['kept_sentences']:>3}/{cov['input_sentences']:<6} {cov['coverage_percent']:>8.2f}%"
              f" {values[0]:>9.2f} {values[1]:>9.2f}   {sum(values)/2:.2f} ± {abs(values[0]-values[1])/2:.2f}"
              f"       {sum(indices)/2:.2f} ± {abs(indices[0]-indices[1])/2:.2f}")
    print("Phạm vi: zero-shot trên tập con DMASTE tường minh; ± là nửa khoảng cách hai seed.")
    return runs


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="*", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source", choices=SOURCES, default="14res")
    args = parser.parse_args()
    if not args.archives and not args.check:
        parser.error("Cung cấp ZIP hoặc dùng --check")
    if args.dry_run and (not args.archives or args.check):
        parser.error("--dry-run cần ZIP và không dùng cùng --check")
    try:
        if args.archives:
            import_archives(args.archives, args.dry_run)
        if args.check:
            check_all(args.source)
    except (ValueError, TypeError, KeyError, IndexError, SyntaxError, OSError, csv.Error, BadZipFile) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
