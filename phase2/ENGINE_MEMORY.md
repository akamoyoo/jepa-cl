<!-- In the original runs these model-facing strings were Chinese; they are translated here, so this file documents the architecture and is not byte-compatible with the trained adapters. -->

# Real-time inference and compressed memory

A frozen 30B model shares one context across perception, reasoning, speech and tool calls.
The engine records what was played and which calls returned evidence.
A separate memory experiment tests how much older context survives compression.

## Findings

- With 32,768 total tokens and 16,384 recent tokens, sft5 answered every question in 11 scenarios. No context eviction occurred. Identical reasoning blocks ran for at most two steps.
- sft10 improved game performance. Text responses regressed. The next training run stopped before completion.
- After key reordering, PyTorch and llama.cpp agreed on the first token in 17 of 24 probes. Recall fell from 7/8 to 1/8 after five merges.

These are historical measurements. The final rt40zc and v5 tool combination had no live run.
The [training and evaluation report](../docs/phase2_training_eval.md) gives the results and limitations.

## Components

- [Engine](engine/README.md) covers the CPU mock, playback receipts and timed replay.
- [Memory](memory/README.md) covers the writer, merge policy and KV injection.
- [System design](../docs/phase2_engine_harness.md) describes the original integration.

The harness, reader SFT pipeline, evaluation suite and all weights are unpublished.
The included memory experiments require external inputs.
Prompts, conversations and recordings are omitted.
English protocol text changes tokenization. Use the CPU mock to check scheduling without weights.
