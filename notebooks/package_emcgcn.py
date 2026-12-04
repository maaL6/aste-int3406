"""Package the current EMC-GCN source and data for upload to Kaggle."""

import argparse
import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]


def validate_source():
    main_path = ROOT / "models/EMCGCN-ASTE/code/main.py"
    tree = ast.parse(main_path.read_text(encoding="utf-8"), filename=str(main_path))
    functions = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    arguments = {
        argument.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_argument"
        for argument in node.args
        if isinstance(argument, ast.Constant) and isinstance(argument.value, str)
    }
    required_arguments = {"--pred_path", "--stats_path"}
    missing = required_arguments - arguments
    if missing:
        raise ValueError(f"main.py thiếu đối số: {sorted(missing)}")
    if "export_test_predictions" not in functions:
        raise ValueError("main.py thiếu hàm export_test_predictions")
    evaluation = functions.get("eval")
    if evaluation is None or "export_predictions" not in {
        argument.arg for argument in evaluation.args.args
    }:
        raise ValueError("eval() chưa có đối số export_predictions")
    if not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "export_test_predictions"
        for node in ast.walk(evaluation)
    ):
        raise ValueError("eval() chưa gọi hàm xuất dự đoán")
    test = functions.get("test")
    if test is None or not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "eval"
        and any(
            keyword.arg == "export_predictions"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is True
            for keyword in node.keywords
        )
        for node in ast.walk(test)
    ):
        raise ValueError("test() chưa bật export_predictions=True")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["train", "dmaste"], default="train")
    parser.add_argument(
        "--output", type=Path, default=None
    )
    args = parser.parse_args()
    if args.output is None:
        filename = "emcgcn-dmaste.zip" if args.task == "dmaste" else "emcgcn-kaggle.zip"
        args.output = ROOT / "outputs" / filename
    validate_source()

    paths = [
        ROOT / "eval/aste_eval.py",
        ROOT / "data/check_data.py",
        ROOT / "notebooks/emcgcn.ipynb",
        ROOT / "notebooks/package_emcgcn.py",
        ROOT / "models/EMCGCN-ASTE/LICENSE",
    ]
    if args.task == "dmaste":
        paths.append(ROOT / "notebooks/emcgcn-dmaste.ipynb")
    for directory in (
        "models/EMCGCN-ASTE/code",
        "models/EMCGCN-ASTE/data/D2",
        "data/ASTE-Data-V2",
    ):
        paths.extend(
            path for path in (ROOT / directory).rglob("*")
            if path.is_file()
            and "__pycache__" not in path.parts
            and path.suffix not in {".pyc", ".pyo"}
        )

    contents = {}
    for path in sorted(set(paths)):
        content = path.read_bytes()
        if path.suffix == ".py":
            compile(content, str(path), "exec")
        contents[path.relative_to(ROOT).as_posix()] = content

    for name, content in contents.items():
        if name.endswith(".ipynb"):
            notebook = json.loads(content)
            for index, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), f"{name} cell {index}", "exec")

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    dirty = bool(subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True
    ).strip())
    manifest = {
        "format_version": 1,
        "base_commit": commit,
        "working_tree_dirty": dirty,
        "source": "current working tree",
        "task": args.task,
        "files": {
            name: hashlib.sha256(content).hexdigest()
            for name, content in contents.items()
        },
    }
    manifest_bytes = json.dumps(
        manifest, ensure_ascii=False, indent=2, sort_keys=True
    ).encode("utf-8")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = args.output.with_suffix(".zip.tmp")
    with ZipFile(temporary_path, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in contents.items():
            archive.writestr(name, content)
        archive.writestr("emcgcn-package.json", manifest_bytes)
    with ZipFile(temporary_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP không vượt qua kiểm tra CRC")
        for name, digest in manifest["files"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError(f"Sai checksum trong ZIP: {name}")
    temporary_path.replace(args.output)

    print(f"ZIP: {args.output.resolve()}")
    print(f"Số file mã nguồn/dữ liệu: {len(contents)}")
    print(f"Commit nền: {commit}")
    print(f"Có thay đổi ngoài commit: {dirty}")
    print(f"Package SHA256: {hashlib.sha256(manifest_bytes).hexdigest()}")
    print("Đã kiểm tra cú pháp, phần xuất dự đoán và checksum ZIP.")


if __name__ == "__main__":
    main()
