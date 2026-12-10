#!/usr/bin/env bash

# run_tagger.sh: run_tagger.ps1 を pwsh で起動する薄いラッパー
# 引数はそのまま ps1 へ渡し、終了コードもそのまま返す。

SCRIPT_DIR="${BASH_SOURCE[0]%/*}"
if [ "$SCRIPT_DIR" = "${BASH_SOURCE[0]}" ]; then
    SCRIPT_DIR="."
fi
SCRIPT_DIR="$(cd -- "$SCRIPT_DIR" && pwd)"

if ! command -v pwsh >/dev/null 2>&1; then
    echo "[ERROR] pwsh が見つかりません。PowerShell 7 をインストールして PATH に追加してください。" >&2
    exit 1
fi

exec pwsh -NoProfile -File "$SCRIPT_DIR/run_tagger.ps1" "$@"
