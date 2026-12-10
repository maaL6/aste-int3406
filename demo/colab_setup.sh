#!/usr/bin/env bash
# Dựng môi trường cho demo trên Google Colab (GPU T4). Chạy từ thư mục gốc của repo:
#     bash demo/colab_setup.sh [tập ...]        # mặc định: 14res
# Sau đó:
#     python demo/app.py --share --fetch --mvp-python /content/mvpenv/bin/python
#
# Hai môi trường: Python sẵn có của Colab cho Gradio, luật, CRF, GTS và EMC-GCN;
# Python 3.8 ở $MVP_ENV cho MvP (transformers 4.14.1 không chạy được trên Python của Colab).
set -euo pipefail
cd "$(dirname "$0")/.."
MVP_ENV=${MVP_ENV:-/content/mvpenv}
[ $# -eq 0 ] && set -- 14res

echo "== thư viện cho tiến trình chính"
python -m pip install -q transformers==5.23.0 stanza gradio scikit-learn sklearn-crfsuite uv

echo "== môi trường Python 3.8 cho MvP ở $MVP_ENV"
if [ ! -x "$MVP_ENV/bin/python" ]; then
  uv venv --seed --python 3.8 "$MVP_ENV"
  "$MVP_ENV/bin/python" -m pip install -q torch==1.12.1+cu116 \
    --extra-index-url https://download.pytorch.org/whl/cu116
  "$MVP_ENV/bin/python" -m pip install -q transformers==4.14.1 sentencepiece==0.1.99 \
    numpy==1.24.3 protobuf==3.20.3
fi
"$MVP_ENV/bin/python" -c "import torch, transformers; print('MvP: torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"

echo "== checkpoint seed 0: $*"
python demo/fetch_checkpoints.py "$@"

echo "== mô hình Stanza tiếng Anh"
python -c "import stanza; stanza.download('en', processors='tokenize,pos,lemma,depparse', verbose=False)"
python -c "import torch, transformers; print('chính: torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"
echo "== xong"
