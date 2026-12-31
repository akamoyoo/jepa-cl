# Phase 2: training and evaluation

Scope: SFT rounds of the reader adapter, the 11-scenario evaluation, long game runs, and the data pipeline.
Training and evaluation code is not included; this document records what was done and the numbers. See also [`phase2/eval/`](../phase2/eval/).

## 1. What is trained

- The 30B base stays frozen.
- Only a small LoRA "reader" is trained, about 190 M parameters.
- It teaches the model the native format:
  - think while speaking;
  - call tools;
  - follow the one-second beat.
- Trainer: `sft_single.py` (not included) (not included).
- Each sample is one whole native context: system prompt, heard speech, `self` (thinking), `user` (speech), tool calls and results.
- Images and audio enter as vectors through placeholder replacement.
- The trained adapter is exported to GGUF and loaded by the engine. Adapters are not published.

## 2. Data pipeline

1. **Teacher data.** Questions and answers are written by an external teacher model (a Codex-family model), coordinated by a coach model.
2. **Batches.** Main questions, bridging turns, continuous-progress `self` samples, retell chains and so on. Each batch is spot-read first, then fully checked.
3. **Beat data.**
   - Converter: `tick_mat_convert.py` (not included). Compiler: `compile_single.py` (data pipeline, not included) (not included).
   - Material: VPT gameplay segments, 300 episodes plus 17 recorded segments of the agent's own play.
   - Each beat carries a frame vector, glance vectors and a status line.
   - Heard speech: 279 voice clips, each checked against its text.
4. **Switches.**
   - `SPLIT_FRAC`: share of speech-only beats.
   - `COACH_MARK_P`: share of coach lines with a coach prefix.
   - `SELF_CLOSES`: a non-empty `self` carries end-of-turn itself.
   - `GLANCE_SUB`: learned glance. Code ready, never trained.

Direction:
- Use broad public text and real questions. Templates are only 10–20%, mainly for diagnosis.
- Coach hints are written into training as the agent's own thoughts.
- Later, puppet-mode recordings (the coach model playing the agent) are used directly as demonstrations.

## 3. The 11-scenario evaluation

- `run_scenario.py` (not included) with `run40e.sh` (evaluation code, not included) (not included).
- Measured:
  - maxrun: how many times the same `self` appears in a row;
  - first-sentence latency;
  - answer length;
  - whether each question was answered;
  - small-talk tone.
- Scenarios include:
  - held-out main questions;
  - short and long questions crossed with brief and detailed answers;
  - a long conversation;
  - several questions in a row.
- Principle: small, fast checks to find our own problems. No confidence intervals, no external judges. Read the wrong answers.

## 4. SFT rounds

| Round | Data | Held loss | 11 scenarios | Verdict |
|---|---|---|---|---|
| early reader | 750 steps of read/write training | — | used by chain v1 | — |
| sft1 | first native format | — | first sentence 0.09–0.9 s | too fast because it hardly thinks: 4 `self` in 35 turns |
| sft2 | main batch 1 | 2.121 → 1.255 | gap on short questions | probe: P(speak after user) 0.02 → 0.87 |
| sft3 | + batch 2 + old data | 1.155 | one `self` repeated 29 times, two answers empty | worse than sft2 |
| sft4 | batches 1–5, bridge, progress batches 1–4, 300 old | 1.254 | longest `self` run 1–3, small talk 56–75 chars, answers median ~70 chars | better |
| sft5 | 5225 samples (25 retell chains removed) | 1.253 | loops with the small budget; **with the large budget maxrun 1–2, all answered, answers 34–135 chars** | chosen as the text version |
| sft6 | + long-context data | ~0.2 worse on batch b | small talk shrank to 11–27 chars, loops remained | not used; loops were not a long-context problem ([phase2_engine_harness.md](phase2_engine_harness.md), 3.5) |
| sft7 | + beat data | — | small talk fine; same sentence 44/48 times in question scenarios | beat data broke text answers |
| sft8 | fixed beat data | — | maxrun 1/1/1, latency 0.33–0.63 s | good, but less thinking before speaking |
| sft9 | sft5 data + beat data with voice | — | maxrun 1/2/1, latency 0.30–0.45 s | text and beats both acceptable |
| sft10 | 300 rewritten episodes + 279 voice clips + 1 s vision | beat 0.965 | **regressed**: maxrun 29/3/63, first sentence ~7 s, several empty answers | better in the game (section 5) |
| sft11 | no set_goal, notes, multi-turn chat, own-play segments, SELF_CLOSES=1 | — | — | stopped at step 980/5623, **no result** |

Why sft10 regressed (inferred, not verified):
- In the data, 5209 non-empty `self` blocks were each followed by an empty `self` carrying end-of-turn.
- 80% of those empty blocks were masked from the loss.
- The model learned to say one short `self`, stop, and say another, in a loop.
- The fix is SELF_CLOSES=1. It went into sft11, which never finished.

## 5. Long game runs

Minecraft. Frames come from the game's own rendered view, not from a screen capture.

| Run | Engine + reader | Length | Result |
|---|---|---|---|
| sft8 run | rt40t + sft8 | 20 min | 69 set_goal calls; 169 silently rate-limited → re-sent repeatedly → rt40u |
| sft9 run | rt40u + sft9 | 20 min | 95 set_goal calls (one change every ~13 s), 92 `self` (50 distinct), 8 utterances, 2 danger reactions, 4 deaths; no crafting: the inventory was full and the policy dragged logs out of the GUI |
| sft10 run | rt40x + sft10 | ~35 min | segment 276–2000 s: 370 `self` (12.9 per minute, 104 distinct, longest repeat 2), 32 utterances (28 preceded by a thought within 3 s), 29 set_goal, 3 web_search, 21 coach injections |
| puppet run | rt40z puppet + sft10 | 735 s | coach model plays the agent: 56 thoughts, 4 utterances, none repeated; 35 lines lack punctuation because of a coach prompt error and are excluded from language data |

Problems seen in the sft10 run:
- Seven thoughts in a row were variants of "I keep walking along the grass / the shore".
- Health was 6/20 and food 8/20, a "Craft wooden planks" hint was on screen, and a tree stood ahead. None of it entered her thoughts.
- Causes:
  - the beat data's `self` lines were mostly short;
  - K = 16 frames could not show the health bar and the hint text;
  - there were no "status → judgement" samples.
- Planned fixes (sft12, not done):
  - use coach-played thoughts of 50+ characters as the main samples;
  - push empty observation lines down and forbid the same pattern within 8 beats;
  - follow status lines with on-the-spot reactions;
  - add K = 64 detail frames.

## 6. Ready but unused for sft12

- 35 note-tool samples: 30 reads, 24 updates.
- 3 speech edits from the sft10 run, and a review of that session.
- Learned glance (`GLANCE_SUB`): code and CPU tests pass; per-beat features were exported.

## 7. Where it stopped

- Best for text questions: sft5 with the large-budget engine.
- Best in the game: sft10, whose text answers regressed.
- sft11 tried to combine both and did not finish.
- The next steps would have been:
  1. finish sft11;
  2. run the 11 scenarios;
  3. train sft12 on puppet data, notes and detail frames.
