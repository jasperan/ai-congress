#!/usr/bin/env bash
# Installs the ai-congress command.
#   curl -fsSL https://raw.githubusercontent.com/jasperan/ai-congress/main/install.sh | bash
set -euo pipefail

SOURCE="git+https://github.com/jasperan/ai-congress"

if ! command -v uv >/dev/null; then
    echo "uv is required: https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
fi

uv tool install --force "$SOURCE"

echo
if ! command -v ollama >/dev/null; then
    echo "Next: install Ollama from https://ollama.com/download, then pull at least two models:"
else
    echo "Next: pull at least two models if you have none:"
fi
echo "  ollama pull llama3.2:3b && ollama pull qwen2.5:3b && ollama pull gemma3:4b"
echo "  ai-congress ask \"Should a five-person startup build its first product as microservices?\""
