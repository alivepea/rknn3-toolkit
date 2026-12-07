#!/usr/bin/env bash
# Re-run the ONNX -> RKNN conversion with the Linux x86_64 rknn3-toolkit inside a
# linux/amd64 container (OrbStack/Docker on Apple Silicon via Rosetta).
#
# Why: the macOS arm64 rknn3-toolkit 1.2.0 wheel produced an LLM whose PagedAttention
# softmax reduce-axis constants were garbage ("int64 value 5103... overflows int32,
# truncated"), so the model only emitted token 0 ("!") on RK1828.
#
# Inputs : mung/export/{encoder.onnx(.data), llm.onnx(.data), llm.config.pkl}
# Outputs: mung/export/linux/{encoder,llm}.{rknn,weight}  (LLM: w4a16 group32, ctx 8k, KV Int4;
#          other variants: run scripts/export_llm_rknn.py in the same image, see README)
set -euo pipefail

MUNG="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$(cd "$MUNG/.." && pwd)"
IMG=mung-rknn3-x86:1.2.0

if ! docker image inspect "$IMG" >/dev/null 2>&1; then
  docker build --platform linux/amd64 -t "$IMG" -f - "$REPO/rknn3-toolkit/packages" <<'EOF'
FROM python:3.12
COPY requirements_cp312-1.2.0.txt rknn3_toolkit-1.2.0-cp312-cp312-manylinux2014_x86_64.whl /tmp/
ENV PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10
RUN pip install --no-cache-dir "torch==2.10.0+cpu" -f https://mirrors.aliyun.com/pytorch-wheels/cpu/ \
 && pip install --no-cache-dir -r /tmp/requirements_cp312-1.2.0.txt /tmp/rknn3_toolkit-1.2.0-cp312-cp312-manylinux2014_x86_64.whl \
 && pip uninstall -y opencv-python && pip install --no-cache-dir opencv-python-headless \
 && python -c "from rknn.api import RKNN; print('rknn ok')"
EOF
fi

mkdir -p "$MUNG/export/linux"
ZOO=/zoo/examples/Qwen3_ASR/python
docker run --rm --platform linux/amd64 \
  -v "$MUNG/rknn3-model-zoo:/zoo:ro" -v "$MUNG/scripts:/scripts:ro" -v "$MUNG/export:/export" -w /tmp "$IMG" bash -c "
set -e
python /scripts/export_llm_rknn.py --onnx_path /export/llm.onnx --config /export/llm.config.pkl \
  --rknn_path /export/linux/llm.rknn --platform rk1820 > /export/linux/llm_rknn.log 2>&1
echo 'llm done'; grep -c 'overflows int32' /export/linux/llm_rknn.log || true
python $ZOO/audio/offline/export_audio_rknn.py --onnx_path /export/encoder.onnx \
  --rknn_path /export/linux/encoder.rknn --platform rk1820 > /export/linux/encoder_rknn.log 2>&1
echo 'encoder done'; grep -c 'overflows int32' /export/linux/encoder_rknn.log || true
"
ls -la "$MUNG/export/linux"
