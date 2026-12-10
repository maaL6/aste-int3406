#!/usr/bin/env python
"""Tải checkpoint của demo (seed 0) từ GitHub Releases về `checkpoints/`.

    python demo/fetch_checkpoints.py 14res            # 4 mô hình của tập 14res, khoảng 1,7 GB
    python demo/fetch_checkpoints.py 14res 14lap --models gts-bilstm emcgcn

File đã có thì bỏ qua. Sau khi tải, cây thư mục giống `checkpoints/` dùng lúc benchmark:
    checkpoints/{gts-bilstm,gts-bert,emcgcn}/{tập}-seed0.pt
    checkpoints/mvp/{rest14,laptop14,...}/seed0/final/
"""

import argparse
import pathlib
import shutil
import sys
import tarfile
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
RELEASE = "https://github.com/maaL6/aste-int3406/releases/download/demo-ckpt-v1/"
MODELS = ("gts-bilstm", "gts-bert", "emcgcn", "mvp")
MVP_NAME = {"14lap": "laptop14", "14res": "rest14", "15res": "rest15", "16res": "rest16"}


def asset_name(model, tap):
    return "{}-{}-seed0.{}".format(model, tap, "tar" if model == "mvp" else "pt")


def target(model, tap, root):
    root = pathlib.Path(root)
    if model == "mvp":
        return root / "mvp" / MVP_NAME[tap] / "seed0" / "final"
    return root / model / "{}-seed0.pt".format(tap)


def download(url, path):
    part = path.with_name(path.name + ".part")
    print("tải " + url, file=sys.stderr, flush=True)
    with urllib.request.urlopen(url) as response, open(str(part), "wb") as out:
        shutil.copyfileobj(response, out, 1 << 20)
    part.replace(path)


def fetch(model, tap, root=ROOT / "checkpoints"):
    """Tải một checkpoint nếu chưa có; trả về đường dẫn."""
    path = target(model, tap, root)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = RELEASE + asset_name(model, tap)
    if model != "mvp":
        download(url, path)
        return path
    archive = path.parent / asset_name(model, tap)
    download(url, archive)
    unpacked = path.parent / "final.part"
    shutil.rmtree(str(unpacked), ignore_errors=True)
    unpacked.mkdir()
    with tarfile.open(str(archive)) as tar:
        for member in tar.getmembers():      # chỉ nhận file thường nằm ngay trong gói
            name = member.name[2:] if member.name.startswith("./") else member.name
            if member.isfile() and name and "/" not in name and not name.startswith("."):
                with tar.extractfile(member) as source, open(str(unpacked / name), "wb") as out:
                    shutil.copyfileobj(source, out, 1 << 20)
    unpacked.replace(path)
    archive.unlink()
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("taps", nargs="+", choices=sorted(MVP_NAME))
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    parser.add_argument("--root", default=str(ROOT / "checkpoints"))
    args = parser.parse_args()
    for tap in args.taps:
        for model in args.models:
            print(fetch(model, tap, args.root))


if __name__ == "__main__":
    main()
