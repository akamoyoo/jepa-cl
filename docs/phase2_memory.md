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
| D | same | library (evicted KV kept, recalled by attention) + learned compressed memory with leveled merging | injection works; more merges, more forgetting | main line moved to the real-time loop and games |
| E | same (final engine) | large context (32768) + library | runs; compressed memory not enabled | stopped; no long-run results yet |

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
- The model has one global layer every 4 layers without positional encoding; the others are 2048-token sliding windows. Holes from deletion do not scramble order. A global-layer token costs about 13 KB.
- Small-window results: section 3.7.
- Changed facts: the old value kept coming back. Retrieval matched wording, and the model's own earlier answers reinforced the old value. This motivated the ORDER term below.
- Text gists were rejected as the main memory; a continuous, compact state was required. Hence the two tiers of stage D.

### 3.4 D: two kinds of compression, two memory tiers
In a broad sense both tiers are compressed memory, but they compress different things:
- **Library**: non-parametric latent retrieval memory. It stores raw KV and compresses how much takes part in each inference step.
- **Compressed memory**: learned, lossy latent compression. A writer turns text into fewer memory tokens; it compresses how much is stored.

| | Library | Compressed memory |
|---|---|---|
| Stores | raw KV evicted from the context, one page per event (private thoughts excluded) | memory tokens written by the writer, in the K/V of the 13 global layers |
| Write | stored as is, no training | frozen base + gated LoRA, about 2,048 → 512 (4:1) |
| Read | on each new utterance its queries are dotted with each page's keys; pages above a threshold, up to 4 pages and 1,024 tokens, return to the trunk, each with one neighbour page on either side (EM-LLM-style contiguity) | readers attend to the memory tokens directly |
| When full | thinning: the least-recalled page loses half its body; after 3 halvings it is dropped | merging: the oldest pairs are merged and promoted a level |
| Example | 40k tokens of raw KV → 1,024 tokens selected per step | 40k tokens of text → about 10k memory tokens |

By design the tiers form a hierarchy: the library is a raw buffer of a day or two, the compressed memory a long-term fixed-size state.

### 3.5 Memory-token compression designs
All in [`phase2/memory/beacon_lib.py`](../phase2/memory/beacon_lib.py) and `train_beacon.py`, switched by environment variables.

1. **Writer**: a gated LoRA acting only at memory-token (beacon) positions, plus a separate reader LoRA.
2. **Interleaved beacons**: as in Activation Beacon, one beacon after every 4 raw tokens rather than all beacons after the segment (their ablation found all-at-the-end as bad as no pretraining). Raw tokens never see beacons of their own segment; a beacon sees the raw tokens before it and earlier beacons. A beacon takes the position of the last raw token of its unit, so raw text keeps plain-text positions.
3. **Supervision**: QA supervision stores only what is asked. Reconstruction (ICAE / Activation Beacon recipe) reached 0.41 retained on unseen documents.
4. **Fixed-size state ("overwrite" arm)**: a reader sees only the beacons of the last M segments; older beacons vanish. Whatever is still needed must have been carried into newer beacons when they were written.
5. **Merging**: two actions only, write and merge. A merge joins two adjacent memory tokens in the same layer (a variant relaying upward through layers failed).
   - It starts as an exact average plus a zero-initialised MLP correction, so step 0 is averaging.
   - A merged token stands for `count` originals; readers add log(count), keeping attention mass. The engine copies it into `count` cells.
   - Learned keep weights per pair and KV head decide which of the two tokens dominates.
6. **Age**: after each write, every older beacon's K becomes K0 + b · log(1 + age), age = segments since writing. On global layers without positional encoding this adds (q · b) · log(1 + age) to the score. Training computes it per reader–memory pair.
7. **When and who (ORDER)**: two zero-initialised vectors per global layer, age_b (hours ago, log scale) and src_b (heard from the user vs said by the agent). Motivated by changed facts where both values were read and neither the newer one nor the speaker could be told.
8. **Knowing it is fuzzy (GIST)**: targets depend on merge depth. Depth ≤ 3 must be exact; at depth 4 one third and at depth ≥ 5 two thirds of the questions get an "Approximately …" answer with an "unclear details" tail, chosen by a fixed hash of the question. The aim is vague answers instead of invention when memory is deeply merged.
9. **Distractor blocks**: memory blocks from other sessions added during training, count log-uniform from 0 to the limit, half from similar sessions, some made to look merged and older. Aimed at "many blocks confuse reading".
10. **Gradient only through the last seconds**: the front of a long sequence is computed once without gradient and only read by the rest; a first step towards "live a day, back-propagate only the last seconds".

Numbers so far:
- Reconstruction supervision: 0.41 retained on unseen documents.
- More merges, more forgetting: 0 / 3 / 4 / 5 merges → 7/8, 4/8, 3/8, 1/8 correct (small 50-step test).
- Values without owners: reverse questions 4/24 from memory vs 24/24 from the text.
- Many blocks: only the last 50 segments 67%, everything unmerged 53%.
- Injection into llama.cpp: with keys permuted to the GGUF RoPE-pair order, first tokens matched PyTorch on 17/24.
- Speed: with 197k memory tokens first-token latency 0.020 → 0.027 s; 0.6–0.7 s to write a segment.
- The fixed-size state, ORDER, GIST, distractors and learned keep weights are implemented but have no complete controlled results.

### 3.6 Forgetting curves
Three were built.

**(1) Training-free replacement memory (omni phase).** A stream of 327 windows; completion gain for questions about events k windows back:

| windows back | 1 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|
| FIFO | 2.39 | 2.45 | 2.49 | 2.41 | 2.30 | −0.09 | 0.01 |
| replace one random slot every 2 s | 1.92 | 1.79 | 1.61 | 1.31 | 0.84 | 0.24 | −0.07 |
| replace finer groups | 0.77 | 0.69 | 0.58 | 0.37 | 0.15 | 0.00 | −0.06 |

- FIFO remembers everything within capacity and forgets everything right after.
- Random replacement (as in MemoryLLM) keeps recent events clear and older ones gradually fuzzier, still readable at twice the capacity, without partitions or explicit eviction of the oldest.
- The replacement unit must be at least 2 s; finer units could not be read by the encoder.

**(2) Library thinning.** When full, the page recalled least (then least recently) loses half of its body: punctuation first, then function words, content words, digits last; headers stay. After 3 halvings the page is dropped. A recall counts as use, as in MemoryBank's strength update. The kept tokens' KV still carries part of what the dropped ones said, so a thinned page is fuzzy rather than empty.

**(3) Leveled merging in compressed memory.** Level L holds up to CAP · 2^L blocks (CAP = 2). On overflow the oldest block's adjacent slots merge and the block moves up a level; past level 6 it expires. Older means more merged and vaguer, with capacity growing logarithmically. Combined with the log(1 + age) bias and GIST targets.

### 3.7 How far a small window goes (early engine)
Using only the model's own KV, deleting old bodies over budget:
- Budget 3000, 32 turns: all three recall questions right, including one that appeared only in the agent's own speech.
- Budget 1200: heard speech was cut to its first 4 tokens; head count and dietary restrictions went wrong.
- Delete-only was best: the turn-134 question fully right, 2 of the 4 final questions.
- Merging old tokens into centroids (mean or k-means) made the model invent names, and first-token latency went from 0.08 s to 0.41 s.
- Each deleted message still keeps a header, its first 4 tokens and an end token (about 10 cells). In long talks these stubs alone overflow the budget; a third level that removes the oldest stubs is needed.
- First-token latency stayed flat over 97 minutes (median 0.07–0.08 s).
- Once a fact was fully gone (512 turns, about 97 min) the model never said it did not remember; it invented numbers. A fixed "earlier details are unclear" marker did not help. This motivated GIST.
- The working budget was later raised from 8,000 to 32,768.

### 3.8 Final version
- The final engine used a large context (32,768) plus the library. The compressed-memory interface remained but was not enabled.
- No long-run results exist yet for both tiers together, so recall of events one or two days old is untested.

## 4. Open problems

1. **Knowing what was forgotten.** After deletion or compression the model cannot tell "never said" from "said but gone".
2. **Owner binding.** Compressed memory stores values without owners; training needs reverse questions.
3. **Finding the right block among many.** Train with distractor blocks, block count sampled uniformly up to the limit.
4. **Changed facts.** New values must override old ones; retrieval cannot rely on wording alone.
5. **Retention around 0.4**, falling quickly with merges.
6. **No long-run results for both tiers together.** The fixed-size state, ORDER, GIST and distractors are implemented but lack complete controls.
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
