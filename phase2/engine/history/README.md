<!-- In the original runs these model-facing strings were Chinese; they are translated here, so this file documents the architecture and is not byte-compatible with the trained adapters. -->

# Two-branch engine

`duo_rt31.cpp` runs thinking and speech on separate branches.
Both read committed history. Playback receipts determine which speech survives interruption.
This version first connected the [external KV worker](../../memory/engine3_design.md).

Use the [engine build check](../README.md#cpu-check).
A live build needs compatible libraries, a model and a fresh run directory.
Pass the model path, directory and context budget in that order.
Set `THINK_MODE=cfirst` and supply THINK and SPEAK sections through `TS_PROMPTS`.
Set `MEM` after the worker signals `READY`.
