#!/bin/bash
# Start a VLM server that can read pictures and call tools, on this or any other GPU machine with Docker.
#   scripts/vlm_server.sh [port] [container name]
# With VLM_API_KEY set, clients must send that key. The model (24 GB with its picture part) is downloaded once.
# Stop it with: docker stop <container name>
set -euo pipefail
port="${1:-8090}" name="${2:-spotdemo-vlm}"
if [ -n "$(docker ps -aq --filter "name=^${name}\$")" ]; then
  echo "vlm_server.sh: a container named $name exists already" >&2
  exit 1
fi
key=()
if [ -n "${VLM_API_KEY:-}" ]; then
  export LLAMA_API_KEY="$VLM_API_KEY"
  key=(-e LLAMA_API_KEY)   # by name only, so that the key does not show in the process list
fi
mkdir -p "$HOME/.cache/huggingface"
exec docker run -d --rm --gpus all --name "$name" -p "$port:8080" "${key[@]}" \
  -v "$HOME/.cache/huggingface:/hf" -e HF_HOME=/hf ghcr.io/ggml-org/llama.cpp:server-cuda13 \
  -hf unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M --alias qwen3.6-35b-a3b --host 0.0.0.0 --port 8080 \
  -ngl 999 -c 32768 --jinja --reasoning off
