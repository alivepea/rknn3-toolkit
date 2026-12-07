#!/usr/bin/env bash
# Run mung on RK1828 via the RK3588 host, using mung's multi-turn protocol (LID -> ASR -> AST).
# Usage: [VARIANT=w4a16|w8a16] [TASKS=lid,asr,ast] scripts/run_asr.sh [options] <wav>[:Target] [options] [more...]
#   - A wav that exists locally is copied to the board's /userdata/mung/wav/ first.
#   - Otherwise it is a path on the board (relative paths are under /userdata/mung/wav/).
#   - Target = AST target language (default: English for Chinese speech, else Chinese).
#   - Options apply to the clips after them: --src=<lang|auto> (known language, skips LID generation),
#     --tgt=<lang|auto>, --glossary=a,b, --history=<sentence> (--history= clears), --session.
# Each clip prints one "RESULT\t{json}" line. Input: 16 kHz mono WAV
#   (ffmpeg -i in.xxx -ar 16000 -ac 1 out.wav).
set -euo pipefail

SSH_PORT="${SSH_PORT:-22}"
BOARD="${BOARD:?set BOARD=user@host of the RK3588 board}"
DEMO_DIR="${DEMO_DIR:-/userdata/mung/zoo/install/rk3588_linux_aarch64/rknn_mung_demo}"
M=/userdata/mung/models
VARIANT="${VARIANT:-w4a16}"
AUDIO_MASK="${AUDIO_MASK:-0xff}"
LLM_MASK="${LLM_MASK:-0xff}"

[[ $# -ge 1 ]] || { sed -n 2,10p "$0"; exit 1; }

q() { printf "'%s'" "${1//\'/\'\\\'\'}"; }   # single-quote for the remote shell

args=()
for a in "$@"; do
  if [[ "$a" == --* ]]; then args+=("$(q "$a")"); continue; fi
  w="${a%%:*}"; t=""; [[ "$a" == *:* ]] && t=":${a#*:}"
  if [[ -f "$w" ]]; then
    rsync -a -e "ssh -p $SSH_PORT" "$w" "$BOARD:/userdata/mung/wav/"
    w="$(basename "$w")"
  fi
  [[ "$w" == /* ]] || w="/userdata/mung/wav/$w"
  args+=("$(q "$w$t")")
done

ssh -p "$SSH_PORT" "$BOARD" "cd $DEMO_DIR && \
  LD_LIBRARY_PATH=./lib KEEP_HISTORY=${KEEP_HISTORY:-1} TASKS=${TASKS:-lid,asr,ast} ./rknn_mung_demo_mt \
  $M/common/encoder.rknn $M/common/encoder.weight $M/$VARIANT/llm.rknn $M/$VARIANT/llm.weight \
  $M/common/llm.tokenizer.gguf $M/common/llm.embed.bin $AUDIO_MASK $LLM_MASK ${args[*]}"
