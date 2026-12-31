<!-- In the original runs these model-facing strings were Chinese; they are translated here, so this file documents the architecture and is not byte-compatible with the trained adapters. -->

# Native stream engine

`duo_rt40.cpp` implements rt40zc. The [earlier engine](history/README.md) uses two branches.
See the [design history](EVOLUTION.md) and [control tests](SCAFFOLDS.md).

## CPU check

Use Bash, Python 3, g++, nm and matching headers from llama.cpp.
The mock uses a byte tokenizer and one-dimensional vectors.
It links without inference libraries. Unexpected backend calls trap.

```bash
inc=("$LLAMA_DIR/include" "$LLAMA_DIR/ggml/include" "$LLAMA_DIR/tools/mtmd" "$LLAMA_DIR/vendor")
g++ -std=c++17 "${inc[@]/#/-I}" -fsyntax-only duo_rt40.cpp history/duo_rt31.cpp
python3 -B rt40zc_selftest.py "${inc[@]}"
```

The test covers input ordering, timestamps, reset and 1,000 simulated ticks.
Each tick writes one hidden state. Timing measures mock I/O only.

## Integration

Link against llama.cpp, ggml and mtmd. Use a fresh run directory.

```bash
mkdir -m 700 "$RUN_DIR"
TICK_S=1 LIB=1 STAMP_RULE=1 CLAUSE=1 SYS_FILE="$PROMPT_FILE" \
  ./duo_rt40zc "$MODEL_DIR/model.gguf" "$RUN_DIR" 32768 16384
```

Plain input and records without a speaker default to `user`.
Set `who` to `coach` for attributed input.
Supply plain text with `SYS_FILE` or a full native message with `SYS_FULL`. For `TOOLS=1`, supply `TOOLS_SYS` and include those exact definitions in the full message. `READER_LORA` and `BASE_LORA` are external paths. Use `PLAYED=1` with a playback client that returns DONE and CUT. Append user lines to `inbox.txt`. Observe `events.jsonl` in a private run directory. Touch `stop` there to exit.

## Recording and replay

Wall time is the default. Enable the one-second loop explicitly. For offline collection set `RT40_CLOCK=input RT40_PUPPET=1 PERCEPT=1 HID_LAYER=26`. Input time ignores `TICK_S`. Set `TZ` and optionally `RT40_CLOCK_START` to an ISO timestamp with local time, Z or a numeric offset. With `STAMP_RULE=1`, day or zone changes and initial input get full stamps. After five minutes the short stamp is sufficient.

Append complete VEC or IMG records to `percept.txt`, then a literal tab-separated `TICK\t0\n`. Elapsed seconds must increase and stay nonnegative. Empty batches count. For inbox-only replay the delimiter can go in the inbox. Use one delimiter source. Wait for the corresponding `clock_tick` event or atomic `tick_done`, then copy `hidden.bin` before advancing. Both snapshots are overwritten.

Between clips append `{"who":"control","op":"reset"}` to the inbox. Wait for reset before restarting the elapsed clock. Leave files append-only. Reset retains the system message and clears pending work, KV, LIB, tools and hidden state. After a MEM handover it disables that worker for the process because segment names lack session IDs. Start a fresh process and directory for another MEM session.
