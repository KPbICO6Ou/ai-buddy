#!/usr/bin/env bash
set -euo pipefail

if [[ -f ".env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

usage() {
  echo "Usage:"
  echo "  $0 <repo_id> [--in <model_dir>] [--out <base_dir>] [--ollama]"
  echo
  echo "Defaults:"
  echo "  --in   = HF_HOME/<repo_name>"
  echo "  --out  = ./models"
  echo "Outputs:"
  echo "  <base_dir>/<repo_name>/build/*.gguf"
}

if [[ $# -lt 1 ]]; then
  usage
  exit 2
fi

REPO_ID="$1"
shift

IN_DIR=""
OUT_BASE="./models"
DO_OLLAMA="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --in)
      IN_DIR="${2:-}"; shift 2;;
    --out)
      OUT_BASE="${2:-}"; shift 2;;
    --ollama)
      DO_OLLAMA="1"; shift;;
    -h|--help)
      usage; exit 0;;
    *)
      echo "Unknown arg: $1" >&2
      usage
      exit 2;;
  esac
done

HF_HOME="${HF_HOME:-.cache/huggingface}"
HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-.cache/huggingface/hub}"
TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-.cache/huggingface/transformers}"

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-/opt/llama.cpp}"

OUTTYPE="${OUTTYPE:-f16}"
QUANT="${QUANT:-Q4_K_M}"
NUM_CTX="${NUM_CTX:-32768}"
NUM_GPU="${NUM_GPU:-99}"

PROMPT_FILE="${PROMPT_FILE:-PROMT.txt}"

mkdir -p "$HF_HOME" "$HUGGINGFACE_HUB_CACHE" "$TRANSFORMERS_CACHE" "$OUT_BASE"

if [[ ! -f "$PROMPT_FILE" ]]; then
  echo "ERROR: prompt file not found: $PROMPT_FILE" >&2
  echo "Create PROMT.txt рядом со скриптом или укажи PROMPT_FILE в .env" >&2
  exit 2
fi

REPO_NAME="$(echo "$REPO_ID" | awk -F/ '{print $NF}')"

if [[ -z "$IN_DIR" ]]; then
  IN_DIR="${HF_HOME}/${REPO_NAME}"
fi

MODEL_OUT_DIR="$(python3 - <<PY
from pathlib import Path
print(str((Path("$OUT_BASE").expanduser().resolve() / "$REPO_NAME").resolve()))
PY
)"
BUILD_DIR="${MODEL_OUT_DIR}/build"

mkdir -p "$BUILD_DIR"

if [[ ! -d "$IN_DIR" ]]; then
  echo "ERROR: model dir not found: $IN_DIR" >&2
  echo "Hint: скачай модель downloader-скриптом в HF_HOME/<repo_name> или передай --in <dir>" >&2
  exit 2
fi

echo "Install system deps"
sudo apt update
sudo apt install -y build-essential cmake ninja-build curl libcurl4-openssl-dev git python3-pip

echo "Install/Build llama.cpp"
if [[ ! -d "$LLAMA_CPP_DIR/.git" ]]; then
  sudo git clone https://github.com/ggerganov/llama.cpp "$LLAMA_CPP_DIR"
  sudo chown -R "${USER}:${USER}" "$LLAMA_CPP_DIR"
fi

if [[ ! -x "${LLAMA_CPP_DIR}/build/bin/llama-quantize" ]] || [[ ! -f "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" ]]; then
  cd "$LLAMA_CPP_DIR"
  cmake -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_NATIVE=ON \
    -DLLAMA_BUILD_EXAMPLES=ON \
    -DLLAMA_BUILD_SERVER=ON
  cmake --build build --config Release -j"$(nproc)"
fi

echo "Install python deps"
python3 -m pip install --upgrade pip
python3 -m pip install transformers torch sentencepiece

F16_GGUF="${BUILD_DIR}/${REPO_NAME}.gguf"
Q_TAG="$(echo "$QUANT" | tr '[:upper:]' '[:lower:]')"
Q_GGUF="${BUILD_DIR}/${REPO_NAME}-${Q_TAG}.gguf"

echo "Convert HF -> GGUF"
if [[ -f "$F16_GGUF" ]]; then
  echo "Exists: $F16_GGUF"
else
  python3 "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" "$IN_DIR" \
    --outfile "$F16_GGUF" \
    --outtype "$OUTTYPE"
fi

echo "Quantize"
if [[ -f "$Q_GGUF" ]]; then
  echo "Exists: $Q_GGUF"
else
  "${LLAMA_CPP_DIR}/build/bin/llama-quantize" "$F16_GGUF" "$Q_GGUF" "$QUANT"
fi

echo "Write Modelfile"
cd "$BUILD_DIR"

tee Modelfile <<EOF
FROM ./${REPO_NAME}-${Q_TAG}.gguf

TEMPLATE """<|begin_of_text|>{{ if .System }}<|start_header_id|>system<|end_header_id|>

{{ .System }}<|eot_id|>{{ end }}<|start_header_id|>user<|end_header_id|>

{{ .Prompt }}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

PARAMETER temperature 0.8
PARAMETER top_p 0.95
PARAMETER top_k 50
PARAMETER repeat_penalty 1.1
PARAMETER num_ctx ${NUM_CTX}
PARAMETER num_gpu ${NUM_GPU}
PARAMETER stop "<|eot_id|>"

SYSTEM """
EOF

cat "$PROMPT_FILE" >> Modelfile

tee -a Modelfile <<'EOF'
"""
EOF

echo "Done"
echo "Input : $IN_DIR"
echo "Build : $BUILD_DIR"
echo "GGUF  : $Q_GGUF"

if [[ "$DO_OLLAMA" == "1" ]]_]()]()
