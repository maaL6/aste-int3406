"""Import validated formal EMC-GCN Kaggle ZIPs and check all eight runs.

python models/EMCGCN-ASTE/import_results.py --dry-run path/to/run.zip
python models/EMCGCN-ASTE/import_results.py path/to/run.zip
python models/EMCGCN-ASTE/import_results.py --check
"""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))

from aste_eval import FormatError, evaluate_file, print_summary  # noqa: E402


DATASETS = {"14lap": "lap14", "14res": "res14", "15res": "res15", "16res": "res16"}
COUNTS = {"14lap": 328, "14res": 492, "15res": 322, "16res": 326}
COLUMNS = [
    "mo_hinh", "tap", "seed", "nguoi_chay", "ngay", "commit", "dev_f1",
    "test_p", "test_r", "test_f1", "test_f1_chi_so", "test_f1_repo",
    "phut_train", "ms_moi_cau", "trieu_tham_so", "mb_gpu", "ghi_chu",
]
SCORE_FIELDS = ("test_p", "test_r", "test_f1", "test_f1_chi_so")
COST_FIELDS = ("dev_f1", "test_f1_repo", "phut_train", "ms_moi_cau", "trieu_tham_so", "mb_gpu")


def stream_hash(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def content_hash(content):
    # Checkpoints stay in the ZIP until writing, keeping memory bounded.
    return content[2] if isinstance(content, tuple) else hashlib.sha256(content).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_stats(stats, dataset, seed, scores, training):
    require(stats.get("dataset") == DATASETS[dataset], "Dataset trong stats không khớp")
    require(stats.get("seed") == seed, "Seed trong stats không khớp")
    require(stats.get("test_completed") is True, "Test chưa hoàn thành")
    require(stats.get("mode") == ("train" if training else "test"), "Mode trong stats sai")
    require(stats.get("so_cau") == COUNTS[dataset], "Số câu trong stats sai")
    require(isinstance(stats.get("batch_size"), int) and stats["batch_size"] > 0, "Batch không hợp lệ")
    for field in SCORE_FIELDS:
        require(math.isclose(float(stats[field]), scores[field], abs_tol=1e-8), f"Điểm stats sai: {field}")
    if training:
        require(stats.get("training_completed") is True, "Train chưa hoàn thành")
        require(stats.get("completed_epochs") == stats.get("epochs") == 100, "Cần đủ 100 epoch")
        require(0 <= stats["best_epoch"] < 100, "Best epoch không hợp lệ")
        for field in COST_FIELDS:
            value = float(stats[field])
            require(math.isfinite(value) and value >= 0, f"Số đo không hợp lệ: {field}")


def evaluate_bytes(content, dataset):
    with tempfile.TemporaryDirectory(prefix="emcgcn-eval-") as directory:
        path = Path(directory) / "predictions.jsonl"
        path.write_bytes(content)
        return evaluate_file(path, dataset)


def read_journal():
    path = ROOT / "results/runs.csv"
    content = path.read_bytes() if path.exists() else b""
    if content:
        # The legacy journal contains mixed encodings in an old note. Read only
        # its ASCII header and preserve all existing data bytes when appending.
        header = content.splitlines()[0].decode("utf-8-sig")
        require(next(csv.reader([header])) == COLUMNS, "Header results/runs.csv khác quy ước")
    return content


def validate_archive(path):
    with ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), f"ZIP có tên file trùng: {path}")
        completed = json.loads(archive.read("metadata/completed.json"))
        dataset = completed.get("dataset")
        seed = completed.get("seed")
        run_id = completed.get("run_id", "")
        require(dataset in DATASETS and type(seed) is int and seed in (0, 1), "Dataset/seed không hợp lệ")
        require(re.fullmatch(r"[A-Za-z0-9_+.-]{1,120}", run_id) is not None and run_id not in (".", ".."), "Run ID không hợp lệ")
        require(completed.get("epochs") == 100, "ZIP chưa hoàn thành 100 epoch")
        require(completed.get("reload_predictions_equal") is True, "Chưa kiểm chứng tải lại checkpoint")

        prediction_name = f"results/preds/emcgcn/{dataset}/seed{seed}.jsonl"
        prediction_bytes = archive.read(prediction_name)
        scores = evaluate_bytes(prediction_bytes, dataset)
        records = [json.loads(line) for line in prediction_bytes.decode("utf-8").splitlines()]
        reloaded = [json.loads(line) for line in archive.read("metadata/test_predictions_reloaded.jsonl").decode("utf-8").splitlines()]
        require(records == reloaded, "Dự đoán sau tải lại khác lượt đầu")
        require(math.isclose(completed["test_f1"], scores["test_f1"], abs_tol=1e-8), "Điểm completed.json sai")

        log_prefix = f"results/logs/emcgcn/{dataset}/seed{seed}"
        stats = json.loads(archive.read(log_prefix + ".stats.json"))
        reload_stats = json.loads(archive.read(log_prefix + ".t4.stats.json"))
        validate_stats(stats, dataset, seed, scores, training=True)
        validate_stats(reload_stats, dataset, seed, scores, training=False)
        require(stats["batch_size"] == reload_stats["batch_size"], "Batch của lượt tải lại khác train")

        reader = csv.DictReader(io.StringIO(archive.read("results/runs.csv").decode("utf-8-sig")))
        require(reader.fieldnames == COLUMNS, "Header CSV trong ZIP sai")
        rows = list(reader)
        require(len(rows) == 1 and set(rows[0]) == set(COLUMNS), "CSV trong ZIP phải có một dòng hợp lệ")
        row = rows[0]
        require(row["mo_hinh"] == "emcgcn" and row["tap"] == dataset and row["seed"] == str(seed), "CSV sai mô hình/tập/seed")
        require(f"run={run_id}" in row["ghi_chu"].split(" | "), "CSV thiếu run ID")
        require(bool(row["nguoi_chay"].strip()) and bool(row["commit"].strip()), "CSV thiếu người chạy hoặc commit")
        for field in SCORE_FIELDS:
            require(row[field] == f"{scores[field]:.2f}", f"Điểm CSV sai: {field}")
        for field in COST_FIELDS:
            require(row[field] == f"{stats[field]:.2f}", f"Số đo CSV sai: {field}")

        environment = json.loads(archive.read("metadata/environment.json"))
        require(environment.get("purpose") == "formal training", "ZIP không phải lượt huấn luyện chính thức")
        require(environment.get("dataset") == DATASETS[dataset] and environment.get("seed") == seed, "Cấu hình sai tập/seed")
        require(environment.get("epochs") == 100 and environment.get("batch_size") == stats["batch_size"], "Cấu hình khác stats")
        require("T4" in environment.get("gpu", ""), "Lượt chạy không dùng T4 theo quy ước")

        files = {prediction_name: prediction_bytes}
        for suffix in (".log", ".stats.json", ".t4.log", ".t4.stats.json"):
            name = log_prefix + suffix
            files[name] = archive.read(name)
        metadata_prefix = f"results/metadata/emcgcn/{dataset}/seed{seed}/{run_id}"
        for name in names:
            if name.startswith("metadata/") and not name.endswith("/"):
                relative = name.removeprefix("metadata/")
                require(re.fullmatch(r"[A-Za-z0-9_.-]+", relative) is not None and relative not in (".", ".."), "Đường dẫn metadata không hợp lệ")
                files[f"{metadata_prefix}/{relative}"] = archive.read(name)
        files[f"{metadata_prefix}/runs.csv"] = archive.read("results/runs.csv")
        checkpoint_name = f"checkpoints/{dataset}-seed{seed}.pt"
        require(archive.getinfo(checkpoint_name).file_size > 0, "Checkpoint rỗng")
        with archive.open(checkpoint_name) as checkpoint:
            checkpoint_hash = stream_hash(checkpoint)
        files[f"outputs/emcgcn-checkpoints/{dataset}-seed{seed}.pt"] = (path.resolve(), checkpoint_name, checkpoint_hash)
    return files, row, run_id, stats["batch_size"]


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            if isinstance(content, tuple):
                archive_path, member, expected_hash = content
                digest = hashlib.sha256()
                with ZipFile(archive_path) as archive, archive.open(member) as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        temporary.write(chunk)
                        digest.update(chunk)
                require(digest.hexdigest() == expected_hash, "ZIP đã đổi trong lúc nhập")
            else:
                temporary.write(content)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def import_archives(paths, dry_run=False):
    journal = read_journal()
    planned = {}
    rows = {}
    batches = set()
    for path in paths:
        files, row, run_id, batch = validate_archive(path)
        batches.add(batch)
        if run_id in rows:
            require(rows[run_id] == row, "Hai ZIP cùng run ID có CSV khác nhau")
        rows[run_id] = row
        for relative_name, content in files.items():
            target = ROOT / relative_name
            if relative_name in planned:
                require(content_hash(planned[relative_name]) == content_hash(content), f"Các ZIP ghi khác nội dung: {relative_name}")
            if target.exists():
                with target.open("rb") as existing:
                    require(stream_hash(existing) == content_hash(content), f"File đích đã có nội dung khác: {relative_name}. Giữ riêng lượt chạy lại trước khi chọn bản để nhập.")
            planned[relative_name] = content
    require(len(batches) <= 1, "Các lượt nhập có batch khác nhau, cần đối chiếu quy ước nhóm")

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
    if not journal:
        writer.writeheader()
    added = 0
    for run_id, row in rows.items():
        run_pattern = rb"run=" + re.escape(run_id.encode("ascii")) + rb'(?= \| |["\r\n]|$)'
        if re.search(run_pattern, journal) is None:
            writer.writerow(row)
            added += 1
    appended = stream.getvalue().encode("utf-8")
    separator = b"\n" if journal and not journal.endswith((b"\n", b"\r")) and appended else b""
    print(f"Đã kiểm chứng {len(rows)} lượt; {added} dòng nhật ký mới; {len(planned)} file.")
    if dry_run:
        print("Dry run thành công. Chạy lại cùng lệnh bỏ --dry-run để nhập.")
        return
    # Validate everything before writing. Existing matching files are skipped.
    # If interrupted, repeating this command safely finishes the same import.
    for relative_name, content in planned.items():
        target = ROOT / relative_name
        if not target.exists():
            atomic_write(target, content)
    require(read_journal() == journal, "runs.csv đã đổi trong lúc nhập. Chạy lại lệnh để ghép với bản mới.")
    if appended:
        atomic_write(ROOT / "results/runs.csv", journal + separator + appended)
    print("Đã nhập. Checkpoint nằm trong outputs/emcgcn-checkpoints; dùng --check khi đủ tám lượt.")


def check_all():
    expected = {(dataset, seed) for dataset in DATASETS for seed in (0, 1)}
    found = {
        (path.parent.name, path.stem)
        for path in (ROOT / "results/preds/emcgcn").glob("*/seed*.jsonl")
    }
    require(found == {(dataset, f"seed{seed}") for dataset, seed in expected}, "Cần đúng tám file JSONL của bốn tập và seed 0/1")
    rows = []
    batches = set()
    for dataset, seed in sorted(expected):
        prediction = ROOT / f"results/preds/emcgcn/{dataset}/seed{seed}.jsonl"
        scores = evaluate_file(prediction, dataset)
        prefix = ROOT / f"results/logs/emcgcn/{dataset}/seed{seed}"
        stats = json.loads(prefix.with_suffix(".stats.json").read_text(encoding="utf-8"))
        reload_stats = json.loads(prefix.with_suffix(".t4.stats.json").read_text(encoding="utf-8"))
        validate_stats(stats, dataset, seed, scores, training=True)
        validate_stats(reload_stats, dataset, seed, scores, training=False)
        require(stats["batch_size"] == reload_stats["batch_size"], "Batch tải lại khác train")
        batches.add(stats["batch_size"])
        scores.update({"mo_hinh": "emcgcn", "seed": seed})
        rows.append(scores)
    require(len(batches) == 1, "Tám lượt dùng batch khác nhau, cần đối chiếu quy ước nhóm")
    print("Đủ tám lượt với 100 epoch, test hoàn thành và điểm khớp script chung.")
    print_summary(rows)
    checkpoints = [ROOT / f"outputs/emcgcn-checkpoints/{dataset}-seed{seed}.pt"
                   for dataset, seed in expected]
    checkpoints = [path for path in checkpoints if path.is_file() and path.stat().st_size > 0]
    print(f"Checkpoint được giữ cục bộ: {len(checkpoints)}/8. Lưu thêm trên Kaggle Dataset aste-ckpt-emcgcn.")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="*", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not args.archives and not args.check:
        parser.error("Cung cấp ZIP hoặc dùng --check")
    if args.dry_run and (not args.archives or args.check):
        parser.error("--dry-run cần ZIP và không dùng cùng --check")
    try:
        if args.archives:
            import_archives(args.archives, dry_run=args.dry_run)
        if args.check:
            check_all()
    except (FormatError, ValueError, TypeError, KeyError, OSError, csv.Error, BadZipFile) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
