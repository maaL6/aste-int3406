#!/usr/bin/env bash
# Dựng môi trường Python 3.7 cho Span-ASTE trên Kaggle (thay cho setup.sh của tác giả).
# Chạy từ thư mục gốc của repo nhóm:   bash models/Span-ASTE/kaggle_setup.sh
# Python 3.7 cài vào /tmp/mc (không lẫn với Python của Kaggle). Sau khi chạy, gọi mã bằng /tmp/mc/bin/python.
#
# Khác với setup.sh gốc (mỗi điểm là một lỗi đã gặp trên Kaggle, tháng 11/2026):
#   1. Ghim thư viện phụ thuộc của spaCy và protobuf (constraints.txt).
#   2. jsonnet: không có wheel cho Python 3.7, thử pip rồi chuyển sang conda-forge.
#   3. Tải sẵn trọng số bert-base-uncased vào cache: transformers 3.4.0 tải từ cdn.huggingface.co,
#      máy chủ này đã ngừng hoạt động. File được đặt đúng tên cache mà transformers tìm khi không
#      kết nối được CDN, nên không phải sửa mã thư viện.
set -euo pipefail

MODEL_DIR="models/Span-ASTE"
MC="${MC:-/tmp/mc}"
PY="$MC/bin/python"
LOG_DIR="${LOG_DIR:-/tmp/span-aste-setup}"
mkdir -p "$LOG_DIR"
[ -d "$MODEL_DIR" ] || { echo "Chạy từ thư mục gốc của repo nhóm (không thấy $MODEL_DIR)"; exit 1; }

echo "== 1. Miniconda Python 3.7 -> $MC"
if [ ! -x "$PY" ]; then
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-py37_4.12.0-Linux-x86_64.sh -O /tmp/mc.sh
  bash /tmp/mc.sh -b -p "$MC" > /dev/null
fi
"$PY" -m pip install -q "pip==24.0" 2>/dev/null

echo "== 2. jsonnet"
if ! "$PY" -c "import _jsonnet" 2>/dev/null; then
  "$PY" -m pip install -q jsonnet==0.17.0 > "$LOG_DIR/jsonnet.log" 2>&1 \
    || "$MC/bin/conda" install -y -q -c conda-forge python=3.7 jsonnet >> "$LOG_DIR/jsonnet.log" 2>&1
fi

echo "== 3. Thư viện (log: $LOG_DIR/pip.log)"
"$PY" -m pip install -r "$MODEL_DIR/requirements.txt" -c "$MODEL_DIR/constraints.txt" > "$LOG_DIR/pip.log" 2>&1 \
  || { tail -n 30 "$LOG_DIR/pip.log"; exit 1; }
"$PY" -m pip uninstall -y -q dataclasses || true   # như setup.sh gốc: dataclasses lỗi trên Python > 3.6

echo "== 4. Dữ liệu ASTE-Data-V2 của repo -> $MODEL_DIR/aste/data/triplet_data"
unzip -n -q "$MODEL_DIR/data.zip" -d "$MODEL_DIR/aste/"

echo "== 5. Trọng số BERT vào cache của transformers 3.4.0"
DST=$("$PY" - <<'EOF' 2>/dev/null
import hashlib, os
from transformers.file_utils import TRANSFORMERS_CACHE
url = "https://cdn.huggingface.co/bert-base-uncased-pytorch_model.bin"
os.makedirs(TRANSFORMERS_CACHE, exist_ok=True)
print(os.path.join(TRANSFORMERS_CACHE, hashlib.sha256(url.encode()).hexdigest() + ".manual"))
EOF
)
DST=$(echo "$DST" | tail -n 1)
[ -s "$DST" ] || wget -q -c https://huggingface.co/bert-base-uncased/resolve/main/pytorch_model.bin -O "$DST"
ls -la "$DST"

echo "== Kiểm tra"
"$PY" -c "import sys, torch, transformers, allennlp, google.protobuf as p, _jsonnet; print('python', sys.version.split()[0], '| torch', torch.__version__, '| transformers', transformers.__version__, '| allennlp', allennlp.__version__, '| protobuf', p.__version__, '| CUDA', torch.cuda.is_available(), '| GPU', torch.cuda.device_count())" 2>/dev/null
