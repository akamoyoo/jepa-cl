# Phase 2: memory design and implementation

## 1. Requirements

- Memory is a continuous latent state, not text summaries.
- It is compact: much smaller than the model, much larger than the context window. Raw KV (about 13 KB per token) is only a short buffer of a day or two.
- Fixed-size state, incremental updates, far more information than the context window, combined with external retrieval through tools.
- Fuzzy memory and a rough sense of time first. Exact lookup is left to tools.
- The amount written follows thinking and speaking. When the agent neither thinks nor speaks, almost nothing is written except a tiny visual summary every few minutes.
- Images take memory by information content, not by token count.

## 2. Evolution

| Stage | Base | What memory was | Result | Why it changed |
|---|---|---|---|---|
| A | omni model (7B) | experience state + time module inside a world model | a wrong experience kept about 96% of the gain | memory was not really used |
| B | another omni model, 7B trunk | page library of raw layer-8 rows, retrieval head | stated facts recalled 60 → 99 of 140 after training | base change; not native real time |
| C | frozen 30B LLM in llama.cpp | the model's own KV, old text deleted over budget | budget 3000 enough; confabulates once facts are gone | deletion never yields "I don't remember" |
| D | same | library (evicted KV kept, recalled by attention) + compressed memory writer | injection works; more merges, more forgetting | main line moved to the real-time loop and games |
| E | same (final engine) | large context (32768) + library | repetition traced to eviction holes; 0 repeats with a large budget | stopped; compressed memory never ran in long tests |

## 3. Stages in detail

### 3.1 A: experience state in a world model
- An experience state and a time module trained on an omni model. Time questions repeatedly collapsed.
- Counterfactual check: replacing the experience with a mismatched segment of the same person and day kept about 96% of the total gain; the correct experience won on only 4 of 8 person-days.
- Lesson: report correct, mismatched and empty memory side by side.

### 3.2 B: page library + retrieval head (egocentric footage)
**Design**
- Data: real egocentric videos (EgoLife: six wearers recording the same conversations).
- One block every 2 s: 288 visual + 50 audio rows, raw layer-8 vectors.
- Write-time cap: when a block leaves the last 60 s, at most 96 rows per block by priority.
- Read-time compression: each page becomes 12 visual + 10 audio positions.
- A retrieval head picks 16 pages; together with the last 60 s they go to the frozen trunk.

**Numbers**
- Ceiling on natural questions: listening directly to the 30 s of original audio answered only 28 of 50, so memory could add at most 8. Natural questions were dropped as the main material.
- Main material instead: real footage as background with clearly inserted synthetic speech, asked minutes to hours later, answers guaranteed by construction.
  - 140 stated-fact questions: base 60 → first round 81 → second round (small encoder + replay LoRA) 99.
  - 92 never-stated questions: the second round admitted "not said" on 61, and wrongly denied 20 stated facts. Longer training answered more and invented more.
- Retrieval head on natural questions: in top 16 only 39%, top 1 15%. Further training on 330 questions only memorised them. Training while streaming raised top-16 from 47 to 60 of 118.
- Text upper bound (no training, BM25 on subtitles): top 1 59%, top 3 71%, top 10 80%. The model's own transcripts reached about half of that.
- Removal chain (remove one thing per step): direct listening 37 → join at layer 8: 31 → rows kept by the writer 32 → 22 rows per page 32 → only the 5 target pages 33 → full memory 20. The big drop is the last step: unrelated content in the last 60 s spoils the reading.
- "Recite, then answer" without training: 4 of 38. Pages were only partly read, and the model's own earlier answers were recited as "someone said".
- A small recurrent state carrying the past: loss 8.1 → 4.5, but a swapped state scored the same and 34 of 35 answers were unchanged. The state learned tone first; states from different conversations had cosine above 0.995 (write collapse).

### 3.3 C: the KV cache is the memory
- Engine: one frozen 30B LLM in llama.cpp with a trunk and two branches (think, speak). Over budget, old event bodies are removed with `seq_rm`: thoughts first, then own speech, then heard speech. System prompt, message headers, the first 4 tokens of each event and the recent tokens stay.
- The model has one global layer every 4 layers without positional encoding; the others are 2048-token sliding windows. Holes from deletion do not scramble order.
- Budget 3000, 32 turns: all three recall questions right. Budget 1200: heard speech was cut to its first tokens and answers went wrong.
- Merging old tokens into centroids (mean or k-means) made the model invent names, and first-token latency went from 0.08 s to 0.41 s.
- Delete-only was best, but once a fact was fully gone (512 turns, about 97 min) the model never said it did not remember; it invented numbers. A fixed "earlier details are unclear" marker did not help.
- Changed facts: the old value kept coming back. Retrieval matched wording, and the model's own earlier answers reinforced the old value.
- Text gists were rejected as the main memory.

### 3.4 D: library and compressed memory
**Library**
- Evicted KV is stored verbatim as pages (up to 40,000 tokens).
- On new speech, the model's own attention (query · page keys) picks 4 pages to restore, up to 1,024 tokens. No trained retrieval head.

**Compressed memory**
- Writer: frozen base + gated LoRA writes memory tokens (about 2,048 → 512) into the K/V of the 13 global layers. When full, the oldest are merged pairwise.
- Supervision decides what is stored:
  - QA supervision stored only the sentences that were asked. Unasked sentences of the same document stayed at the untrained level (0.207) after 300 steps.
  - Reconstruction (ICAE / Activation Beacon recipe): after 600 steps the retained share was 0.41 on 6 unseen documents and 0.42 on training documents. This is general writing, not memorisation.
- Values without owners: asking the reverse ("who is allergic to X?") scored 4/24 from memory vs 24/24 from the text. All training questions gave the owner and asked for the value.
- More merges, more forgetting: 0 / 3 / 4 / 5 merges → 7/8, 4/8, 3/8, 1/8 correct.
- Many blocks confuse reading: 43k memory tokens with merges 50–55%, 197k without merges 53%, only the last 50 segments 67%. Training saw at most 3 segments; deployment had hundreds. Fix: add distractor blocks from other sessions during training.
- Speed is not the problem: with 197k memory tokens first-token latency went from 0.020 to 0.027 s; writing a segment took 0.6–0.7 s.
- Injection into llama.cpp:
  - At first injected memory had no effect (first token matched PyTorch on 0/24). GGUF stores the K projection rows in RoPE-pair interleaved order; HF uses two halves.
  - After the permutation, K cosine was 0.997–0.999 and first tokens matched on 17/24. The rest were quantisation ties (NF4 vs Q4_K).
  - Questions must sit more than 2048 positions after the memory slots, beyond the sliding windows. A merged token with count c is copied into c slots, which equals adding log c.
- An early engine version connected an external memory worker through files (segment text → .kv) and ran.

### 3.5 E: final configuration
- Context budget 32768 (recent 16384) + library. The compressed-memory interface remained but was never enabled in long runs.
- Earlier repetition came from a small harness budget (6200 / 2048) that evicted text into holes, not from the weights. A large budget gave 0 evictions and 0 repeats.

## 4. Open problems

1. **Knowing what was forgotten.** After deletion or compression the model cannot tell "never said" from "said but gone".
2. **Owner binding.** Compressed memory stores values without owners; training needs reverse questions.
3. **Finding the right block among many.** Train with distractor blocks, block count sampled uniformly up to the limit.
4. **Changed facts.** New values must override old ones; retrieval cannot rely on wording alone.
5. **Retention around 0.4**, falling quickly with merges.
6. **Compressed memory never ran in the live loop.** Recall of events one or two days old was never tested.
7. **Write amount following thinking and speaking, images by information content**: designed only.

## 5. Lessons

- Always evaluate several columns: correct memory, wrong memory, empty memory, full text (or direct listening).
- Measure the ceiling before training.
- Locate the failing link with a removal chain instead of guessing.
- Training evidence must be reachable: in the last 60 s or retrievable.
- Memory-only training breaks small talk: run a fixed everyday set at every checkpoint; keep 15–18% samples where memory should not be used.
- Split held-out data by whole day or whole session.
- KV centroids look like real content to the model; merge only true duplicates.
- Before injecting externally computed K/V into llama.cpp, compare per-layer cosines on the same input.

## 6. Related: compression heads and interface alignment

The memory writer, the ear projector, the image compressor and the talker's semantic vector are the same problem: train a small module that compresses something into vectors a frozen model can read. They failed in similar ways.

### 6.1 The modules
| Module | Input → output | Training | Result | Pitfall |
|---|---|---|---|---|
| Ear projector | Whisper features → 1 token per 0.2 s | KL to the LLM reading the transcript, plus small acoustic heads | closed about 80% of the gap | a retrained v2 in deployment format got worse; it learned only "audio exists" |
| Image compressor | 299 native vision tokens → K = 2–64 | region pooling + zero-init residual queries; KL + mismatch margin | K16 keeps 78–96% | an earlier DINOv2 path resized to 224 and pooled to 16 tokens lost screen text at the input |
| Memory writer | 2,048 tokens → 512 memory tokens | reconstruction | 0.41 retained on unseen documents | QA supervision stores only what is asked; values without owners |
| Small recurrent state | history → a few vectors | answer loss | loss fell, a swapped state scored the same | learned tone first; write collapse (cosine > 0.995) |
| Soft-prompt memory | history → soft prompt | answer loss | became a fixed prefix | ignored content |
| Talker semantic vector | LLM layer 39 → 768-d | cosine to the talker's own vector | controls stopping and tone; content comes from text | calm-only training flattened emotion; few situations get memorised |

### 6.2 Shared rules
1. **Check that the teacher is sensitive to the input.** If the teacher's answer does not change with another image or audio clip, the student has nothing to learn.
2. **Training needs a term that separates right from wrong input.** Most answer tokens can be guessed without the input, so a uniform KL mostly teaches "how to talk when there is input". Use:
   - loss = KL + 0.2 · max(0, 0.3 + CE_right − CE_wrong), with mismatches chosen as "same question, different answer";
   - per-token weights by input dependence: d = teacher log p with the right input − with a mismatched input, weight = 1 + 2 · clip(d, 0, 1).
3. **Evaluate several columns:** right input, wrong input, no input, a mean baseline, full text. A baseline must not drop the message structure as a side effect.
4. **Strong content supervision before free dialogue.** Ear: 25% transcription and 15% digits / names alongside 60% dialogue KL; audio only in the current turn first, audio history later (the staged recipe of Freeze-Omni).
5. **Separate tone from content.** Let a few fixed input-independent vectors absorb tone first, then learn content.
6. **Check collapse before training.** At random init, measure centred cosine between vectors written from different inputs. Collapse at step 0 is not fixed by training. Picking raw frames beats averaging.
7. **Step 0 must equal the original model.** Zero-initialise the paths that write back into the frozen model (residuals, gates). Use zero init only there; a prediction head outside the trunk with zero init did not learn. Do not put RMSNorm on a zero-initialised projection used as a gate.
8. **What enters a frozen layer must look like what it has seen**, in position and distribution. Measure the ceiling with enough room and the right position before compressing. Too many readouts hurt (about 10k worse than about 1k). Give each modality its own budget, or vision drowns audio. Several time labels interfere; give one to the most relevant block only.
9. **An adapter applied to some positions must compute only on those positions.** A gated LoRA computed over the full sequence and then masked had length-dependent rounding that grew past 100% in deep layers.
10. **Compare layer by layer before switching runtimes.** PyTorch K/V injected into llama.cpp: V as is, K permuted to the GGUF RoPE-pair order. Computing the same input in both and comparing per-layer cosines found it at once.
11. **Train with a term that protects the original ability.** Watching a panel at validation is not enough: training a world-model head on its prediction target alone cost 1.3–1.5 on the original memory reading within 25 steps.

## 7. Code

- [`phase2/memory/`](../phase2/memory/): writer training, merging, external memory worker, injection test.
- [`phase2/engine/`](../phase2/engine/): library, eviction, memory interface.
