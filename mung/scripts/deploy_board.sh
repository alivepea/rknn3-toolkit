#!/usr/bin/env bash
# Push exported mung RKNN artifacts and test clips to the RK3588 board.
# Usage: scripts/deploy_board.sh
#
# Board layout (kept OUTSIDE the zoo install dir: build-linux.sh does `rm -rf install/<platform>`
# on every build, which would delete anything placed next to the demo binaries):
#   /userdata/mung/models/common/  encoder.rknn encoder.weight llm.tokenizer.gguf llm.embed.bin
#   /userdata/mung/models/w4a16/   llm.rknn llm.weight   (export/linux)
#   /userdata/mung/models/w8a16/   llm.rknn llm.weight   (export/linux_w8a16, if present)
#   /userdata/mung/wav/            test clips
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
SSH_PORT="${SSH_PORT:-22}"
BOARD="${BOARD:?set BOARD=user@host of the RK3588 board}"
M=/userdata/mung/models
EXPORT="$HERE/export"
RS=(rsync -a --progress -e "ssh -p $SSH_PORT")

ssh -p "$SSH_PORT" "$BOARD" "mkdir -p $M/common $M/w4a16 $M/w8a16 /userdata/mung/wav"
"${RS[@]}" "$EXPORT/linux/encoder.rknn" "$EXPORT/linux/encoder.weight" \
  "$EXPORT/llm.tokenizer.gguf" "$EXPORT/llm.embed.bin" "$BOARD:$M/common/"
"${RS[@]}" "$EXPORT/linux/llm.rknn" "$EXPORT/linux/llm.weight" "$BOARD:$M/w4a16/"
if [[ -f "$EXPORT/linux_w8a16/llm.rknn" ]]; then
  "${RS[@]}" "$EXPORT/linux_w8a16/llm.rknn" "$EXPORT/linux_w8a16/llm.weight" "$BOARD:$M/w8a16/"
fi

ZOO="$HERE/rknn3-model-zoo"
rsync -a -e "ssh -p $SSH_PORT" "$ZOO/examples/mung/data/audio/asr_en.wav" "$ZOO/datasets/ASR/"*.wav "$BOARD:/userdata/mung/wav/"
echo "deployed to $BOARD:$M"
