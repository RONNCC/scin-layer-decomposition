#!/bin/bash
#SBATCH -J scin-layers -N1 -n1 --cpus-per-task=4 --mem=32G -t 00:30:00 --gres=gpu:1
#SBATCH -o scin-layers-%j.out
# Submit from the repo directory, adding your own account/partition flags.
set -euo pipefail
module load python/3.12.5
tmp=$(mktemp -d /tmp/scin.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
export HF_HOME="$tmp/hf" TORCH_HOME="$tmp/torch" TMPDIR="$tmp"
python -m venv "$tmp/venv"
pip() { "$tmp/venv/bin/pip" --no-cache-dir -q "$@"; }
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
# No LayerD extras: its optional OCR backend is never installed or called.
pip install "https://github.com/CyberAgentAILab/LayerD/archive/21aef937a0371614adb4d961f52d02409cb8ecc7.tar.gz" \
    "transformers>=4.56,<5" pandas scipy
"$tmp/venv/bin/pip" freeze
"$tmp/venv/bin/python" decompose.py results
sha256sum "$TORCH_HOME"/hub/checkpoints/big-lama.pt
