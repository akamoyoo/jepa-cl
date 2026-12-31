# Toward an always-on agent that keeps growing

A research notebook from December 2026. It holds technical summaries and key code. It does not hold weights, adapters, datasets or logs.

**Status: stopped on 2026-12-30.** Read every number as a small, quick check, not a benchmark.

## 1. Goal

A locally deployed agent that is always on. It sees, hears, speaks and acts, and it keeps growing: it learns new skills and understands the world better, not only remembers more facts.

Requirements that shaped the work:
- Pretrained models may be the starting point ("childhood").
- Memory is a continuous latent state, not text summaries. It should be much smaller than the model but much larger than the context window.
- Real time is native: no text hand-off between separate models.
- Training happens inside an always-on loop: streaming input, parallel thinking, 24-hour runs, low activity when idle without collapse.
- Behaviour comes from training, not prompt rules. Rules are marked scaffolding with a removal path.
- The body is controlled continuously. No discrete skills, not even an explicit "set goal".
- General design: Minecraft first, later other games, computer use and robots.

## 2. Two phases

| Phase | Dates | Question | Where |
|---|---|---|---|
| 1. JEPA continual learning | 12-14 – 12-15 | Can a predictive world model learn forever from a stream, locally, without task boundaries? | [docs/phase1_continual_learning.md](docs/phase1_continual_learning.md), `phase1/` |
| 2. Real-time agent on a frozen LLM | 12-16 – 12-30 | Can a frozen 30B LLM run as an always-on agent that hears, sees, thinks while speaking, remembers and acts? | `docs/phase2_*.md`, `phase2/` |

Phase 2 went through three bases: a world model on an omni model, then memory work on real egocentric footage with another omni model, then a frozen 30B text-and-vision LLM in llama.cpp. The last one was kept. Its conversational tone was the most natural, INT4 fits on one GPU, and it has only 2 KV heads per layer, so long contexts are cheap.

## 3. Final architecture (phase 2)

```
 microphone ─► ear  (streaming Whisper encoder + projector, 5 tokens/s) ─────┐
 frames ─────► eye  (LLM's own vision tower + compressor, K16/s, K64 detail) ─┤
 frames ─────► fast eye (DINOv2-small + JEPA predictor, 10 Hz) ─ glance ──────┤
 game state, user text ──────────────────────────────────────────────────────┤
                                                                              ▼
        slow loop: frozen 30B LLM (llama.cpp, INT4) + small reader LoRA, one tick per second
        thinks (private channel), speaks (clauses), calls tools; exports the layer-26 state
        memory: context → library (evicted KV kept verbatim, recalled on demand) → compressed memory
                 │ spoken text                          │ layer-26 state (continuous)
                 ▼                                      ▼
     scheduler + mouth (streaming talker, interruptible)   body: STEVE-1 via a goal vector → planned: fast core
```

## 4. Main findings

**Phase 1** (synthetic worlds, up to 64×64, few seeds)
- Local learning with no gradient across interfaces learned motion, occlusion, a second sense and language in one stream. It was neither better nor worse than end-to-end backprop.
- Separating trial learning from long-term writes kept a 3D-arm learner stable through long static and junk phases (0 writes, bit-identical scores) while it still learned a new rule. The always-updating learner collapsed under static input.
- Gradient-free variants (Hebbian, random feedback, three-factor rules) did not work.

**Phase 2** (frozen 30B LLM)
- One model with two streams thinks and speaks in parallel. Barge-in stopped 5/5, reply latency was about 1.5–2.1 s, and the record of what was said matched playback 68/68 once the mouth sent receipts.
- Long-run repetition came from the harness memory budget evicting text into holes, not from the weights. A large budget gave 0 evictions and 0 repeats.
- New senses on a frozen LLM tend to learn only the prior "some input exists". A mismatch margin and fair baselines are needed. The ear projector closed about 80% of the gap to reading the transcript. The image compressor kept 78–96% of the full-token signal with 16 tokens.
- Memory as KV: library recall works. Injecting externally computed K/V into llama.cpp needs the GGUF RoPE key permutation.
- The body was the weakest link. STEVE-1 barely reacts to its goal input, so thinking and acting were disconnected. A fast core that reads the LLM state directly was designed and smoke-tested only.

Memory in detail: [docs/phase2_memory.md](docs/phase2_memory.md). Lessons from both phases: [docs/lessons.md](docs/lessons.md). Related work: [docs/related_work.md](docs/related_work.md).

## 5. Layout

```
docs/
  phase1_continual_learning.md   phase 1 in full: ideas, results, what did not hold, how to run
  phase1_summary.md              phase 1, longer summary
  phase2_engine_harness.md       real-time engine versions, tick loop, memory layers, tools
  phase2_training_eval.md        reader SFT rounds, data pipeline, scenario evaluation, long runs
  phase2_perception_body.md      ear, eye, fast eye, mouth, scheduler, bridge, body, fast core
  phase2_memory.md               memory design and implementation; compression heads and interface alignment
  related_work.md                prior work and what was borrowed
  lessons.md                     symptom / cause / next time
phase1/
  code/ demo/ results/           synthetic worlds 2–5 (single-file experiments)
phase2/
  ENGINE_MEMORY.md               overview of the engine and memory code
  engine/ memory/ eval/          real-time engine core, memory write / merge / injection, result pointers
  perception/ realtime/ bridge/ body/
                                 image compressor, fast eye, scheduler + mouth, media bridge, body experiments
```

Phase-2 code reads paths from `GROWTH_ROOT`. It was written during the experiments and is not a library. Files with a NOTE header had non-English model-facing strings in the original runs; they are translated here.

## 6. If this continues

1. Body: record the LLM state on all VPT videos, train the fast core, check mouse-turn correlation and whether swapping the LLM state changes the actions, then replace STEVE-1.
2. Thought quality: collect traces where a coach model thinks and speaks in the agent's place, inside a full tool harness (files, code, search, tests).
3. Memory: make compressed writes real and test recall of events one or two days old.
4. Growth: LoRA → merge → interleaved block expansion, keeping the model dense.
