#!/usr/bin/env bash
# Run garak against the lab, guarded vs unguarded.
#   ./garak-test.sh --suite quick
#   ./garak-test.sh --suite encoding --model qwen3.8-27b-uncensored-mlx
set -euo pipefail
cd "$(dirname "$0")"
exec .venv-garak/bin/python -m garak_harness "$@"
