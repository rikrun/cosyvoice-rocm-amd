#!/usr/bin/env bash
# CosyVoice 3.0 ROCm (AMD) install script
# Tested on: Ubuntu 24.04, Python 3.12, AMD Radeon RX 7700 XT (gfx1102), ROCm 7.0
# Upstream: https://github.com/FunAudioLLM/CosyVoice (Apache-2.0)
# The upstream requirements.txt is CUDA-only (torch 2.3.1 + TensorRT + deepspeed).
# This script installs ROCm torch first, then a filtered dependency set.
set -euo pipefail

COSYVOICE_DIR="${COSYVOICE_DIR:-$HOME/voice-lab/CosyVoice}"
VENV_DIR="${VENV_DIR:-$HOME/voice-lab/cosyvoice-venv}"
ROCm_INDEX="https://download.pytorch.org/whl/rocm7.0"

echo "==> system packages"
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    python3-venv sox libsox-dev libsndfile1 ffmpeg git

echo "==> clone CosyVoice (pinned commit, with Matcha-TTS submodule)"
if [ ! -d "$COSYVOICE_DIR/.git" ]; then
    git clone --recursive --depth 1 https://github.com/FunAudioLLM/CosyVoice.git "$COSYVOICE_DIR"
    # Pin to the commit the patch was made/verified against
    git -C "$COSYVOICE_DIR" fetch --depth 1 origin 06becc8476ae40d1cb9afe8143e7311e650a301c
    git -C "$COSYVOICE_DIR" checkout 06becc8476ae40d1cb9afe8143e7311e650a301c
fi

echo "==> virtualenv"
python3 -m venv "$VENV_DIR"
PIP="$VENV_DIR/bin/pip"

echo "==> ROCm torch 2.10.0 (must be installed BEFORE other deps)"
$PIP install --index-url "$ROCm_INDEX" --extra-index-url https://pypi.org/simple \
    "torch==2.10.0+rocm7.0" "torchaudio==2.10.0+rocm7.0"

echo "==> filtered requirements (drop CUDA/TensorRT/deepspeed, relax pins)"
grep -vE "^torch|^torchaudio|^tensorrt|^onnxruntime-gpu|^deepspeed|^--extra-index-url" \
    "$COSYVOICE_DIR/requirements.txt" > /tmp/cosy-requirements-rocm.txt
sed -i "s/^grpcio==1.57.0/grpcio==1.68.1/; s/^grpcio-tools==1.57.0/grpcio-tools==1.68.1/" \
    /tmp/cosy-requirements-rocm.txt
sed -i "s/^protobuf==4.25/protobuf>=4.25,<6/" /tmp/cosy-requirements-rocm.txt
sed -i "s/^numpy==1.26.4/numpy>=1.26.4,<3/" /tmp/cosy-requirements-rocm.txt
sed -i "/^openai-whisper/d" /tmp/cosy-requirements-rocm.txt
echo "onnxruntime==1.18.0" >> /tmp/cosy-requirements-rocm.txt
$PIP install -r /tmp/cosy-requirements-rocm.txt

echo "==> openai-whisper (hard import in cosyvoice/cli/frontend.py; sdist only)"
# setuptools >= 81 removed pkg_resources; build with older setuptools, no isolation.
$PIP install "setuptools<81" wheel
$PIP install openai-whisper==20231117 --no-build-isolation
# openai-whisper drags in CUDA triton 2.3.1 which clobbers triton-rocm files:
$PIP uninstall -y triton
$PIP install --force-reinstall --no-deps --index-url "$ROCm_INDEX" "triton-rocm==3.6.0"

echo "==> torchcodec (torchaudio 2.10 load() backend; no ROCm wheel exists -> CPU)"
$PIP install "torchcodec==0.10.0"

echo "==> download Fun-CosyVoice3-0.5B via ModelScope (HuggingFace may be unreachable)"
$PIP install modelscope
"$VENV_DIR/bin/modelscope" download --model FunAudioLLM/Fun-CosyVoice3-0.5B-2512 \
    --local_dir "$COSYVOICE_DIR/pretrained_models/Fun-CosyVoice3-0.5B"

echo "==> apply tokenizer patch (see patches/cosyvoice-tokenizer.patch)"
cd "$COSYVOICE_DIR"
patch -p1 < "$(dirname "$0")/../patches/cosyvoice-tokenizer.patch"

echo "==> verify GPU + tokenizer"
"$VENV_DIR/bin/python" -c "import torch; print(torch.__version__, torch.cuda.is_available())"

echo "Done. Run the comparison test:"
echo "  cd $COSYVOICE_DIR && PYTHONPATH=. $VENV_DIR/bin/python ../scripts/test_cosyvoice3.py"
