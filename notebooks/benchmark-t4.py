"""Benchmark lại các checkpoint đã fine-tune trên GPU T4 của Kaggle. Không huấn luyện lại.

Mỗi lần chạy chỉ làm một nhóm mô hình (biến MODEL). Với mỗi checkpoint (4 tập x 2 seed):
  1. Dự đoán tập test của ASTE-Data-V2, lặp REPEATS lượt để đo thời gian suy luận.
  2. Dự đoán zero-shot trên tập test của 8 miền DMASTE (trừ GTS).
Trong lúc dự đoán, nvidia-smi được lấy mẫu để có đỉnh bộ nhớ và mức dùng GPU.

Kết quả nằm ở /kaggle/working: results/ (file dự đoán, log, số đo) và benchmark.json
(mỗi lần dự đoán một bản ghi). Điểm P/R/F1 được tính lại trên máy bằng eval/.

Checkpoint lấy từ Kaggle Dataset `aste-ckpt-{mô hình}` gắn vào notebook.
"""
import glob
import json
import os
import shutil
import statistics
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request

MODEL = "mvp"        # emcgcn | span-aste | mvp | gts
SMOKE = False        # True: chạy thử 14lap seed 0, một lượt, một miền DMASTE
BRANCH = "main"
REPEATS = 3
RUN_DMASTE = True
# Chạy ngoài Kaggle (ví dụ Colab): đặt ASTE_MODEL, ASTE_SMOKE, ASTE_INPUT, ASTE_WORK.
MODEL = os.environ.get("ASTE_MODEL", MODEL)
SMOKE = os.environ.get("ASTE_SMOKE", str(SMOKE)) in ("1", "True", "true")
INPUT = os.environ.get("ASTE_INPUT", "/kaggle/input")

TAPS = ["14lap", "14res", "15res", "16res"]
SEEDS = [0, 1]
DOMAINS = ["electronics", "beauty", "fashion", "home", "book", "pet", "toy", "grocery"]
DMASTE_COMMIT = "1be462cd7dd1479b314cc85234a59e8bc7cdf89b"
if SMOKE:
    TAPS, SEEDS, REPEATS, DOMAINS = ["14lap"], [0], 1, ["beauty"]
if os.environ.get("ASTE_TAPS"):      # chia việc cho nhiều máy: mỗi máy một phần các tập
    TAPS = os.environ["ASTE_TAPS"].split(",")

WORK = os.environ.get("ASTE_WORK", "/kaggle/working")
TMP = "/tmp/aste-bench"
ROOT = TMP + "/aste"            # repo nhóm, để ngoài /kaggle/working cho output gọn
OUT = WORK + "/results"
RECORDS = []


def sh(cmd, check=True, env=None, cwd=None, log=None):
    """Chạy lệnh shell; trả về (mã thoát, số giây)."""
    print("$", cmd, flush=True)
    start = time.time()
    if log:
        os.makedirs(os.path.dirname(log), exist_ok=True)
        with open(log, "w") as f:
            rc = subprocess.run(cmd, shell=True, env=env, cwd=cwd, stdout=f, stderr=subprocess.STDOUT).returncode
    else:
        rc = subprocess.run(cmd, shell=True, env=env, cwd=cwd).returncode
    if rc != 0 and log:
        sh("tail -n 40 '{}'".format(log), check=False)
    if check and rc != 0:
        raise RuntimeError("lệnh lỗi ({}): {}".format(rc, cmd))
    return rc, time.time() - start


class GpuSampler:
    """Lấy mẫu nvidia-smi mỗi 0,5 giây cho một GPU trong lúc khối lệnh chạy."""

    def __init__(self, gpu=0):
        self.gpu = gpu
        self.path = "{}/smi-{}-{}.csv".format(TMP, gpu, threading.get_ident())
        self.result = {}

    def __enter__(self):
        self.file = open(self.path, "w")
        self.proc = subprocess.Popen(
            ["nvidia-smi", "-i", str(self.gpu), "--query-gpu=memory.used,utilization.gpu",
             "--format=csv,noheader,nounits", "-lms", "500"], stdout=self.file)
        return self

    def __exit__(self, *exc):
        self.proc.terminate()
        self.proc.wait()
        self.file.close()
        mem, util = [], []
        for line in open(self.path):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                mem.append(int(parts[0]))
                util.append(int(parts[1]))
        if mem:
            busy = [u for u in util if u > 0]
            self.result = {
                "smi_mb_dinh": max(mem), "smi_util_tb": round(statistics.mean(util), 1),
                "smi_util_tb_khi_ban": round(statistics.mean(busy), 1) if busy else 0.0,
                "smi_util_dinh": max(util), "smi_so_mau": len(mem),
            }
        return False


def record(**fields):
    fields["mo_hinh_nhom"] = MODEL
    RECORDS.append(fields)
    with open(WORK + "/benchmark.json", "w", encoding="utf-8") as f:
        json.dump(RECORDS, f, ensure_ascii=False, indent=1)
    print("##", json.dumps(fields, ensure_ascii=False), flush=True)


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def copy(src, dst):
    if os.path.exists(src):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        return True
    print("!! thiếu", src, flush=True)
    return False


def find_input(pattern):
    return sorted(glob.glob(INPUT + "/**/" + pattern, recursive=True))


def setup():
    os.makedirs(TMP, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    sh("nvidia-smi")
    sh("find {} -maxdepth 4 | head -80".format(INPUT), check=False)
    sh("df -h /tmp {} | cat".format(WORK), check=False)
    sh("rm -rf {0} && GIT_TERMINAL_PROMPT=0 git clone -q -b {1} https://github.com/maaL6/aste-int3406.git {0}".format(ROOT, BRANCH))
    commit = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True).strip()
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip().splitlines()
    meta = {"mo_hinh_nhom": MODEL, "commit": commit, "gpu": gpu, "smoke": SMOKE, "repeats": REPEATS,
            "taps": TAPS, "seeds": SEEDS, "domains": DOMAINS if RUN_DMASTE else [],
            "dmaste_commit": DMASTE_COMMIT, "ngay": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    with open(WORK + "/benchmark-meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False), flush=True)
    os.chdir(ROOT)


def download_dmaste_raw():
    """Tập test gốc của DMASTE, ghim theo commit -> TMP/dmaste_raw/{miền}/test.txt."""
    raw = TMP + "/dmaste_raw"
    for domain in DOMAINS:
        target = "{}/{}/test.txt".format(raw, domain)
        if os.path.exists(target):
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        url = "https://raw.githubusercontent.com/NJUNLP/DMASTE/{}/dataset/{}/test.txt".format(DMASTE_COMMIT, domain)
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read()
        with open(target, "wb") as f:
            f.write(content)
        copy(target, "{}/dmaste/raw/{}.txt".format(OUT, domain))
    return raw


# ----------------------------------------------------------------------------- EMC-GCN
def run_emcgcn():
    names = {"14lap": "lap14", "14res": "res14", "15res": "res15", "16res": "res16"}
    sh("{} -m pip install -q transformers==5.20.2 scikit-learn tqdm spacy".format(sys.executable))
    sh("{} -c \"import sys, torch, transformers; print('python', sys.version.split()[0], 'torch', torch.__version__, 'transformers', transformers.__version__)\"".format(sys.executable))
    hits = find_input("14lap-seed0.pt")
    assert hits, "không thấy checkpoint EMC-GCN trong /kaggle/input"
    src = os.path.dirname(hits[0])
    links = TMP + "/emcgcn-ckpt"      # main.py tìm file theo tên tập của repo: lap14-seed0.pt
    os.makedirs(links, exist_ok=True)
    for tap in TAPS:
        for seed in SEEDS:
            link = "{}/{}-seed{}.pt".format(links, names[tap], seed)
            if not os.path.lexists(link):
                os.symlink("{}/{}-seed{}.pt".format(src, tap, seed), link)
    code = ROOT + "/models/EMCGCN-ASTE/code"
    for tap in TAPS:
        for seed in SEEDS:
            for rep in range(REPEATS):
                base = OUT if rep == 0 else "{}/rep{}".format(TMP, rep)
                pred = "{}/preds/emcgcn/{}/seed{}.jsonl".format(base, tap, seed)
                stats = "{}/logs/emcgcn/{}/seed{}.t4.stats.json".format(base, tap, seed)
                os.makedirs(os.path.dirname(pred), exist_ok=True)
                cmd = ("{py} -u main.py --mode test --dataset {name} --prefix {root}/models/EMCGCN-ASTE/data/D2/ "
                       "--seed {seed} --batch_size 16 --pooling avg --device cuda --model_dir {links} "
                       "--pred_path {pred} --stats_path {stats}").format(
                    py=sys.executable, name=names[tap], root=ROOT, seed=seed, links=links, pred=pred, stats=stats)
                with GpuSampler() as smi:
                    _, wall = sh(cmd, cwd=code, log=stats.replace(".stats.json", ".log"))
                st = read_json(stats)
                record(loai="aste", mo_hinh="emcgcn", tap=tap, seed=seed, luot=rep, giay=round(wall, 2),
                       ms_moi_cau=st.get("ms_moi_cau"), mb_gpu_infer=st.get("mb_gpu_infer"),
                       trieu_tham_so=st.get("trieu_tham_so"), test_f1_repo=st.get("test_f1_repo"),
                       so_cau=st.get("so_cau"), **smi.result)
    if not RUN_DMASTE:
        return
    sh("{} -m spacy download en_core_web_sm".format(sys.executable))
    raw = download_dmaste_raw()
    converted = TMP + "/dmaste-emcgcn"
    sh("rm -rf " + converted)
    # --implicit drop: chỉ bỏ bộ ba có thành phần ẩn, giữ câu còn bộ ba (giống MvP và Span-ASTE)
    sh(("{} -u convert_dmaste.py --source {} --output {} --domains {} --splits test --implicit drop "
        "--bert_model_path bert-base-uncased --max_sequence_len 102 --spacy_model en_core_web_sm "
        "--source_ref {}").format(sys.executable, raw, converted, " ".join(DOMAINS), DMASTE_COMMIT), cwd=code)
    keep = OUT + "/dmaste/emcgcn/converted"
    for name in ("coverage.csv", "coverage.json", "provenance.json"):
        copy("{}/{}".format(converted, name), "{}/{}".format(keep, name))
    for domain in DOMAINS:
        for name in ("test.gold.jsonl", "test.rejected.jsonl"):
            copy("{}/{}/{}".format(converted, domain, name), "{}/{}/{}".format(keep, domain, name))
    for tap in TAPS:
        for seed in SEEDS:
            for domain in DOMAINS:
                out = "{}/dmaste/emcgcn/{}-seed{}/{}".format(OUT, tap, seed, domain)
                sh("rm -rf " + out)
                cmd = ("{py} -u dmaste.py --checkpoint {src}/{tap}-seed{seed}.pt --input-json {conv}/{d}/test.json "
                       "--gold {conv}/{d}/test.gold.jsonl --output-dir {out} --batch-size 16 --device cuda").format(
                    py=sys.executable, src=src, tap=tap, seed=seed, conv=converted, d=domain, out=out)
                with GpuSampler() as smi:
                    _, wall = sh(cmd, cwd=code, log="{}/logs/emcgcn-dmaste/{}-seed{}/{}.log".format(OUT, tap, seed, domain))
                st = read_json(out + "/metrics.json")
                record(loai="dmaste", mo_hinh="emcgcn", tap=tap, seed=seed, mien=domain, giay=round(wall, 2),
                       ms_moi_cau=st.get("ms_moi_cau"), mb_gpu_infer=st.get("mb_gpu_infer"),
                       so_cau=st.get("so_cau"), test_f1_repo=st.get("test_f1"), **smi.result)


# ----------------------------------------------------------------------------- GTS
def run_gts():
    sh("{} -m pip install -q transformers==5.23.0".format(sys.executable))

    def ckpt_dir(model):
        hits = find_input("aste-ckpt-{}/**/14lap-seed0.pt".format(model)) or [
            h for h in find_input("14lap-seed0.pt") if model in h]
        return os.path.dirname(hits[0]) if hits else None

    def one(model, tap, seed, rep):
        base = OUT if rep == 0 else "{}/rep{}".format(TMP, rep)
        env = dict(os.environ, OUT=base, CKPT_DIR=ckpt_dir(model), PYTHON=sys.executable)
        with GpuSampler() as smi:
            rc, wall = sh("bash models/GTS/run.sh {} {} {} test".format(model, tap, seed), check=False, env=env)
        if rc != 0:
            sh("tail -n 20 {}/logs/{}/{}/seed{}.log".format(base, model, tap, seed), check=False)
            return False
        st = read_json("{}/logs/{}/{}/seed{}.stats.json".format(base, model, tap, seed))
        record(loai="aste", mo_hinh=model, tap=tap, seed=seed, luot=rep, giay=round(wall, 2),
               ms_moi_cau=st.get("ms_moi_cau"), mb_gpu_infer=st.get("mb_gpu_infer"),
               test_f1_repo=st.get("test_f1_repo"), **smi.result)
        return True

    for model in ("gts-bert", "gts-bilstm"):
        if ckpt_dir(model) is None:
            print("!! không có checkpoint của", model, flush=True)
            continue
        # Checkpoint lưu cả đối tượng mô hình bằng torch 2.15; nếu torch có sẵn không nạp được thì cài đúng bản đó.
        if not one(model, TAPS[0], SEEDS[0], 0):
            sh("{} -m pip install -q torch==2.15.0".format(sys.executable))
            assert one(model, TAPS[0], SEEDS[0], 0), "không nạp được checkpoint " + model
        for tap in TAPS:
            for seed in SEEDS:
                for rep in range(REPEATS):
                    if (tap, seed, rep) != (TAPS[0], SEEDS[0], 0):
                        assert one(model, tap, seed, rep), "lỗi {} {} seed{}".format(model, tap, seed)
    sh("{} -c \"import sys, torch, transformers; print('python', sys.version.split()[0], 'torch', torch.__version__, 'transformers', transformers.__version__)\"".format(sys.executable))


# ----------------------------------------------------------------------------- MvP
def run_mvp():
    names = {"14lap": "laptop14", "14res": "rest14", "15res": "rest15", "16res": "rest16"}
    mvp = ROOT + "/models/multi-view-prompting"
    venv = TMP + "/mvpenv"
    py = venv + "/bin/python"
    sh("{} -m pip install -q uv".format(sys.executable))
    sh("uv venv --seed --python 3.8 " + venv)
    sh(py + " -m pip install -q torch==1.12.1+cu116 torchvision==0.13.1+cu116 torchaudio==0.12.1 "
            "--extra-index-url https://download.pytorch.org/whl/cu116")
    sh("{} -m pip install -q -r {}/requirements.txt".format(py, mvp))
    sh(py + " -c \"import sys, torch, transformers, pytorch_lightning as pl; print('python', sys.version.split()[0], "
            "'torch', torch.__version__, 'transformers', transformers.__version__, 'lightning', pl.__version__, "
            "'cuda', torch.cuda.is_available(), torch.cuda.device_count())\"")
    # force_tokens.json là file sinh ra lúc chạy; bản cũ thiếu miền DMASTE nên xoá để main.py sinh lại
    sh("rm -f {}/src/force_tokens.json".format(mvp))
    # bỏ file dự đoán đã commit trong bản clone để chỉ còn file của lần chạy này
    sh("rm -rf {0}/results/preds/mvp {0}/results/preds/mvp-dmaste".format(ROOT))

    def find_ckpt(data, seed):
        hits = [h for h in find_input("pytorch_model.bin") + glob.glob(TMP + "/mvp-ckpt/**/pytorch_model.bin", recursive=True)
                if "/{}/seed{}/final/".format(data, seed) in h]
        return os.path.dirname(hits[0]) if hits else None

    if find_ckpt(names[TAPS[0]], SEEDS[0]) is None:      # Kaggle giữ nguyên file .tar: tự giải nén
        for archive in find_input("*.tar"):
            print("giải nén", archive, flush=True)
            target = TMP + "/mvp-ckpt/" + os.path.basename(archive)[:-4]
            os.makedirs(target, exist_ok=True)
            with tarfile.open(archive) as tar:
                tar.extractall(target)
        sh("find {}/mvp-ckpt -maxdepth 4 | head -40".format(TMP), check=False)

    def call(arg, seed, ckpt, base, gpu=0, extra=None):
        env = dict(os.environ, PYTHON=py, MODE="infer", CKPT=ckpt, OUT=base, GPU_ID=str(gpu),
                   TOKENIZERS_PARALLELISM="false")
        env.update(extra or {})
        with GpuSampler(gpu) as smi:
            rc, wall = sh("bash {}/scripts/run_main.sh {} {}".format(mvp, arg, seed), check=False, env=env,
                          log="{}/console/{}-seed{}-gpu{}.log".format(base, arg, seed, gpu))
        return rc, wall, smi.result

    for tap in TAPS:
        for seed in SEEDS:
            ckpt = find_ckpt(names[tap], seed)
            assert ckpt, "không thấy checkpoint MvP {} seed{}".format(tap, seed)
            for rep in range(REPEATS):
                base = "{}/mvp-out/rep{}".format(TMP, rep)
                rc, wall, smi = call(tap, seed, ckpt, base)
                st = read_json("{}/logs/mvp/{}/seed{}.stats.json".format(base, tap, seed))
                dumps = glob.glob("{}/runs/mvp/{}/seed{}/predictions/*.jsonl".format(base, names[tap], seed))
                assert dumps, "MvP {} seed{} không ra file dự đoán (exit {})".format(tap, seed, rc)
                if rep == 0:
                    copy("{}/results/preds/mvp/{}/seed{}.jsonl".format(ROOT, tap, seed),
                         "{}/preds/mvp/{}/seed{}.jsonl".format(OUT, tap, seed))
                    copy(dumps[0], "{}/raw/mvp/{}/seed{}.jsonl".format(OUT, tap, seed))
                    copy("{}/logs/mvp/{}/seed{}.log".format(base, tap, seed),
                         "{}/logs/mvp/{}/seed{}.t4.log".format(OUT, tap, seed))
                    copy("{}/logs/mvp/{}/seed{}.stats.json".format(base, tap, seed),
                         "{}/logs/mvp/{}/seed{}.t4.stats.json".format(OUT, tap, seed))
                record(loai="aste", mo_hinh="mvp", tap=tap, seed=seed, luot=rep, giay=round(wall, 2),
                       ms_moi_cau=st.get("ms_moi_cau"), mb_gpu_infer=st.get("mb_gpu"),
                       trieu_tham_so=st.get("trieu_tham_so"), test_f1_repo=st.get("test_f1_repo"), **smi)
    if not RUN_DMASTE:
        return
    sh("{} {}/prepare_dmaste.py --repo {} --verify".format(py, mvp, mvp))
    for domain in DOMAINS:
        copy("{}/data/aste/dmaste_{}/test.txt".format(mvp, domain), "{}/dmaste/mvp/gold/{}.txt".format(OUT, domain))
    gpus = int(subprocess.check_output(["nvidia-smi", "--query-gpu=count", "--format=csv,noheader"], text=True).split()[0])
    errors = []

    def worker(gpu, jobs):
        for tap, seed in jobs:
            ckpt = find_ckpt(names[tap], seed)
            for domain in DOMAINS:
                data = "dmaste_" + domain
                base = "{}/mvp-out/dmaste/{}-seed{}".format(TMP, tap, seed)
                rc, wall, smi = call(data, seed, ckpt, base, gpu, {
                    "DATA_OVERRIDE": data, "MAX_SEQ_LENGTH": "256", "EVAL_BATCH_SIZE": "32", "SAVE_DIR_TAG": ""})
                dumps = glob.glob("{}/runs/mvp/{}/seed{}/predictions/*.jsonl".format(base, data, seed))
                if not dumps:
                    errors.append("MvP DMASTE {} seed{} {} (exit {})".format(tap, seed, domain, rc))
                    continue
                dst = "{}/dmaste/mvp/{}-seed{}".format(OUT, tap, seed)
                copy(dumps[0], "{}/{}.raw.jsonl".format(dst, domain))
                copy("{}/logs/mvp/{}/seed{}.stats.json".format(base, data, seed), "{}/{}.stats.json".format(dst, domain))
                copy("{}/logs/mvp/{}/seed{}.log".format(base, data, seed), "{}/{}.log".format(dst, domain))
                st = read_json("{}/logs/mvp/{}/seed{}.stats.json".format(base, data, seed))
                record(loai="dmaste", mo_hinh="mvp", tap=tap, seed=seed, mien=domain, giay=round(wall, 2),
                       ms_moi_cau=st.get("ms_moi_cau"), mb_gpu_infer=st.get("mb_gpu"),
                       test_f1_repo=st.get("test_f1_repo"), gpu=gpu, song_song=gpus > 1, **smi)

    jobs = [(tap, seed) for tap in TAPS for seed in SEEDS]
    threads = [threading.Thread(target=worker, args=(g, jobs[g::gpus])) for g in range(gpus)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, "; ".join(errors)


# ----------------------------------------------------------------------------- Span-ASTE
def run_span():
    span = ROOT + "/models/Span-ASTE"
    py = "/tmp/mc/bin/python"
    sh("bash models/Span-ASTE/kaggle_setup.sh", cwd=ROOT)
    if os.environ.get("ASTE_SPAN_TORCH"):
        # torch 1.7.0+cu102 không có kernel cho GPU đời mới (A100 = sm_80); ví dụ ASTE_SPAN_TORCH=1.7.1+cu110
        sh("{} -m pip install -q torch=={} -f https://download.pytorch.org/whl/torch_stable.html".format(
            py, os.environ["ASTE_SPAN_TORCH"]))
        sh(py + " -c \"import torch; print('torch', torch.__version__, torch.cuda.get_arch_list())\"", check=False)
    sh("rm -rf {0}/results/preds/span-aste-dmaste {0}/results/logs/span-aste-dmaste".format(ROOT))

    def find_ckpt(tap, seed):
        hits = find_input("{}-seed{}*".format(tap, seed))
        return hits[0] if hits else None

    for tap in TAPS:
        for seed in SEEDS:
            ckpt = find_ckpt(tap, seed)
            assert ckpt, "không thấy checkpoint Span-ASTE {} seed{}".format(tap, seed)
            for rep in range(REPEATS):
                log = "{}/logs/span-aste/{}/seed{}.t4.rep{}.log".format(OUT, tap, seed, rep)
                with GpuSampler() as smi:
                    _, wall = sh("{} {}/run_aste.py --tap {} --seed {} --ckpt '{}'".format(py, span, tap, seed, ckpt), log=log)
                stats = "{}/results/logs/span-aste/{}/seed{}.stats.json".format(ROOT, tap, seed)
                st = read_json(stats)
                if rep == 0:
                    copy("{}/results/preds/span-aste/{}/seed{}.jsonl".format(ROOT, tap, seed),
                         "{}/preds/span-aste/{}/seed{}.jsonl".format(OUT, tap, seed))
                    copy(stats, "{}/logs/span-aste/{}/seed{}.t4.stats.json".format(OUT, tap, seed))
                record(loai="aste", mo_hinh="span-aste", tap=tap, seed=seed, luot=rep, giay=round(wall, 2),
                       ms_moi_cau=st.get("ms_moi_cau"), mb_gpu_infer=st.get("mb_gpu_infer"),
                       trieu_tham_so=st.get("trieu_tham_so"), test_f1_repo=st.get("test_f1_repo"), **smi.result)
    if not RUN_DMASTE:
        return
    sh("rm -rf /tmp/DMASTE && git clone -q https://github.com/NJUNLP/DMASTE /tmp/DMASTE && git -C /tmp/DMASTE checkout -q " + DMASTE_COMMIT)
    # prepare_dmaste.py thoát mã khác 0 nếu số liệu lệch với paper; in ra nhưng vẫn chạy tiếp phần zero-shot
    sh("{} {}/prepare_dmaste.py --dmaste /tmp/DMASTE".format(sys.executable, span), check=False)
    for domain in DOMAINS:
        copy("{}/aste/data/dmaste_zs/{}/test.txt".format(span, domain), "{}/dmaste/span-aste/gold/{}.txt".format(OUT, domain))
    for tap in TAPS:
        for seed in SEEDS:
            # dùng lại outputs/span-aste/{tập}/seed_{n} mà run_aste.py vừa dựng từ checkpoint
            with GpuSampler() as smi:
                _, wall = sh("{} {}/run_dmaste.py zeroshot --tap {} --seed {} --domains {}".format(
                    py, span, tap, seed, " ".join(DOMAINS)),
                    log="{}/logs/span-aste-dmaste/{}-seed{}.log".format(OUT, tap, seed))
            for domain in DOMAINS:
                dst = "{}/dmaste/span-aste/{}-seed{}".format(OUT, tap, seed)
                stats = "{}/results/logs/span-aste-dmaste/{}/seed{}.stats.json".format(ROOT, domain, seed)
                copy("{}/results/preds/span-aste-dmaste/{}/seed{}.jsonl".format(ROOT, domain, seed),
                     "{}/{}.jsonl".format(dst, domain))
                copy(stats, "{}/{}.stats.json".format(dst, domain))
                st = read_json(stats)
                record(loai="dmaste", mo_hinh="span-aste", tap=tap, seed=seed, mien=domain,
                       giay_ca_8_mien=round(wall, 2), ms_moi_cau=st.get("ms_moi_cau"),
                       mb_gpu_infer=st.get("mb_gpu"), so_cau=st.get("so_cau"),
                       test_f1_repo=st.get("test_f1"), **smi.result)
            sh("rm -rf {0}/results/preds/span-aste-dmaste {0}/results/logs/span-aste-dmaste".format(ROOT))


setup()
{"emcgcn": run_emcgcn, "gts": run_gts, "mvp": run_mvp, "span-aste": run_span}[MODEL]()
sh("du -sh {0}; find {0} -type f | wc -l".format(WORK), check=False)
print("XONG", MODEL, len(RECORDS), "bản ghi", flush=True)
