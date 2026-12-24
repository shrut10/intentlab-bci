#!/usr/bin/env bash
# The process stays on the ephemeral runner. No external inference service or credentials.
set -euo pipefail
mkdir -p "${RUNNER_TEMP:?}/llm"
cd "$RUNNER_TEMP/llm"
curl --retry 2 --max-time 90 -fsSL https://github.com/ggml-org/llama.cpp/releases/download/b13689/llama-b13689-bin-ubuntu-x64.tar.gz -o llama.tar.gz
echo 'f84fd92b0566fde76df8951272fa713927506731fb66cfcd00d5c975467a668f  llama.tar.gz' | sha256sum -c -
tar xzf llama.tar.gz --strip-components=1
curl --retry 1 --max-time 130 -fsSL https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf -o qwen.gguf
echo '6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e  qwen.gguf' | sha256sum -c -
LD_LIBRARY_PATH="$PWD" ./llama-server -m qwen.gguf --host 127.0.0.1 --port 18742 -np 1 -c 4096 -ngl 0 > server.log 2>&1 </dev/null &
for n in {1..35}; do
  if curl -fs http://127.0.0.1:18742/health; then exit 0; fi
  sleep 1
done
tail -12 server.log
exit 1
