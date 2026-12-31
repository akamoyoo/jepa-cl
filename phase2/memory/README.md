<!-- In the original runs these model-facing strings were Chinese; they are translated here, so this file documents the architecture and is not byte-compatible with the trained adapters. -->

# Memory experiments

Use one backing mode at a time.

- `LIB=1` keeps evicted KV pages in a separate sequence. Attention ranks pages for temporary recall. The defaults allow 40,000 tokens, four pages per lookup and 1,024 restored tokens.
- `MEM` disables LIB. A worker compresses about 2,048 tokens into 512 slots. First tokens matched on 17 of 24 cross-runtime probes. Repeated merges reduced recall.

Read the [state proposal](memory-design.md) and the [KV protocol](engine3_design.md).

## External inputs

Use PyTorch, NumPy, bitsandbytes, safetensors and Transformers with Muse Glimmer support.
Supply model files, a checkpoint, prompts and episodes.
Set `THINK_PROMPT` for training. Set `TS_PROMPTS` for `MOMENTS=1`.
Generation and the worker import `judge.lenient_ok`. Optional value cues require `vals_big`.
Supply these external modules on `PYTHONPATH`.

## Compare readers

Build `inject_test.cpp` with matching llama.cpp and ggml headers and libraries.
Run from this directory. Set the path variables before use.

```bash
MERGE=1 python3 train_beacon.py "$MODEL_DIR" "$TRAIN" "$HELD" "$OUT" 600
LEVELS=0,2 DUMP="$DUMP_DIR" python3 gen_merged.py "$MODEL_DIR" "$CKPT" "$HELD"
python3 inject_prep.py "$DUMP_DIR"
./inject_test "$GGUF" "$DUMP_DIR" "$DUMP_DIR/rows.txt" > "$OUT/with.txt"
NOMEM=1 ./inject_test "$GGUF" "$DUMP_DIR" "$DUMP_DIR/rows.txt" > "$OUT/without.txt"
python3 inject_cmp.py "$DUMP_DIR" "$OUT/with.txt" "$OUT/without.txt" "$MODEL_DIR"
```

## Connect the worker

Set `SYS_FILE` to the complete serialized system message.
Use a fresh directory for `MEM`.
Run `python3 mem_side.py "$MODEL_DIR" "$CKPT" "$MEM"`.
Wait for `READY` before starting the engine with the same `MEM` path.
Create `STOP` there to exit.
Use only trusted code for `GM`. The worker executes the generation module up to its dump section.
