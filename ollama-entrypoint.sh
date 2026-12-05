#!/bin/bash
set -u

MODEL="${DEFAULT_MODEL:-qwen3.5:4b}"

ollama serve &
SERVER_PID=$!
trap 'kill -TERM "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID"; exit 0' TERM INT

echo "Waiting for Ollama server to start..."
until ollama list >/dev/null 2>&1; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "Ollama server exited unexpectedly."; exit 1; fi
  sleep 1
done
echo "Ollama server is up."

if ollama list | awk 'NR>1 {print $1}' | grep -Fxq "$MODEL" || ollama list | awk 'NR>1 {print $1}' | grep -Fxq "$MODEL:latest"; then
  echo "Default model already installed: $MODEL"
else
  echo "Downloading default model: $MODEL..."
  ollama pull "$MODEL" || echo "WARNING: could not download $MODEL (check internet). You can retry from the app sidebar."
fi

wait "$SERVER_PID"
