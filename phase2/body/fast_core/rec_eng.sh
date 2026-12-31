#!/bin/bash
# NOTE: model-facing strings in this file were Chinese in the original runs; they are translated here for the public repo.
# 12-30: offline-clock engine for rec_fast.py = longrun40i (rt40zc, tick5 sys, v5 tools) + sft10 reader + RT40_CLOCK=input + PUPPET=1.
# Usage: rec_eng.sh CARD DIR. Stop: touch DIR/stop.
cd ~/shutiao_b || exit 1; G=models/glimmer_gguf; C=${1:?card}; D=${2:?dir}
pgrep -u $USER -f "^rt/duo_rt40zc [^ ]* $D " > /dev/null && { echo "already running in $D"; exit 1; }
mkdir -p -m 700 $D; rm -f $D/stop; : > $D/inbox.txt; : > $D/events.jsonl; : > $D/played.txt; : > $D/percept.txt; : > $D/tool_calls.jsonl; : > $D/tool_results.jsonl
setsid nohup env CUDA_VISIBLE_DEVICES=$C OMP_NUM_THREADS=4 TZ=America/New_York BASE_LORA=$G/lora-uncensored-r1.gguf \
  READER_LORA=$G/lora-reader-sft10.gguf READER_LORA_SCALE=1 STAMP_RULE=1 CLAUSE=1 PLAYED=0 RT40_HEAD_SAMPLE=1 RT40_BODY_SAMPLE=1 PERCEPT=1 PERCEPT_WRAP=1 PERCEPT_TIER=1 PERCEPT_FULL_S=30 TOOL_WAIT=60 \
  TOOLS=1 TOOLS_SYS=$HOME/shutiao_b/harness/tools/tools_sys_tick_v5.txt SYS_FULL=$HOME/shutiao_b/rt/sys40_native_v2_tick5.txt \
  LIB=1 PERCEPT_PREFIX="(what I see)" HID_LAYER=26 RT40_CLOCK=input RT40_PUPPET=1 RT40_CLOCK_START=${CLOCK_START:-2026-12-30T14:00:00-05:00} \
  rt/duo_rt40zc $G/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf $D 32768 16384 4 0 0 0 1 1 0 0 > $D/engine.log 2>&1 < /dev/null &
echo "rec engine on card $C dir $D"
