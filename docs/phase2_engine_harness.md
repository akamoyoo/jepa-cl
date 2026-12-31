# Phase 2: real-time engine and harness

Scope: the real-time engine, the real-time loop, memory, tools and the evaluation harness.
Code: [`phase2/engine/`](../phase2/engine/) and [`phase2/memory/`](../phase2/memory/). Harness code is not included.

## 1. In one paragraph

A frozen 30B language model (Muse Glimmer 1.5, official INT4) runs continuously inside llama.cpp.
It listens, looks, thinks, speaks and calls tools on a one-second beat.
There is one engine source file, [`phase2/engine/duo_rt40.cpp`](../phase2/engine/duo_rt40.cpp).
Every version was layered onto that file, and comments carry the version tag (g34, r40a … r40zc).

## 2. Choosing the base model

| Tried | Result |
|---|---|
| MiniCPM-o 4.5, untrained | 12 turns of chat work; thinking mode loops |
| Glimmer 1.5 30B INT4 | most natural Chinese tone; medium and xhigh effort look alike |
| Qwen3-Omni 30B Thinking (GGUF) | usable, tone weaker than Glimmer |

We chose Glimmer for three reasons.
- Its Chinese tone was the best.
- INT4 fits on one card.
- Each layer has only 2 KV heads, so long context is cheap.

## 3. How the engine evolved

### 3.1 Two streams ("duo")
- Step 0: one model, two branches, thinking and speaking in parallel.
- v3 and v4 added a text-gist memory and clause-by-clause speech that can be interrupted.
- Lesson: text gists lose detail. The target became a continuous memory state (section 5).

### 3.2 duo_rt (llama.cpp)
- One model, two branches, plus a KV memory.
- Budgets of 1200, 1500, 3000, 4000 and 8000 tokens were tried. The smaller the budget, the more was lost.
- Later versions tried extra thoughts after every event, thinking inside the model, low-temperature speech and a repetition penalty.
- These were rule patches. Most were removed later.

### 3.3 Real-time chain v1 (frozen)
- Engine `duo_rt39.cpp` (not included) (not included), a reader adapter, and two tools: recall_search and web_search.
- What worked:
  - thinking while speaking;
  - barge-in: 5 interruptions, 5 stops, median stop 1.05 s;
  - reply latency 2.11 s;
  - native tool calls: say one line, call, then speak the result;
  - a real web search took about 25–30 s.
- What remained: four temporary rules inside the engine (a speech gate, stopping speech when a call starts, and two more). They are listed in [`phase2/engine/SCAFFOLDS.md`](../phase2/engine/SCAFFOLDS.md). Chat recall was still a fake service.

### 3.4 rt40: one native stream
Handing text from one model to another is a cascade, and we did not want one.
So rt40 uses a single native assistant stream.
Thinking (`self` channel), speaking (`user` channel) and tool calls are all native blocks of the same model.

| Version | Why | Result |
|---|---|---|
| r40a–c | one stream replaces two branches; generation resumes after an injection | thinking, speech and tools use the native template |
| r40g | any end-of-turn token hands the turn back | `self` + end-of-turn means "looked, stays silent" |
| r40k | visual lines queue and are inserted per beat | fixed order of percepts inside a beat |
| r40m | the cause of self-loops was eviction | see 3.5 |
| r40r | block a third identical `self` after two in a row | temporary guard; unused once the budget was large |
| rt40u | a silently rate-limited call was re-sent again and again | the limit is written into context ("too frequent, not run"); each tool has its own limit |
| rt40v / w / x | a coach model may inject thoughts, speech and tool calls | injected blocks are byte-identical to self-generated ones (web_search 227 B, note_write 266 B, diff 0) |
| rt40y | the agent answered the user before the coach could | optional hold: wait up to N s for the coach's reply |
| rt40z | puppet mode: the coach model thinks and speaks for the agent | the engine does not generate, still inserts all percepts and exports the layer-26 state after every insertion; can be switched back at run time |
| rt40za / zb | tell coach-made calls from the agent's own, and pair results with calls | every call logs `by` = puppet / self; tool_call, tool_progress and tool_result share one id, name, args and by |
| rt40zc | recording layer-26 states for 400 gameplay videos in real time would take 35 h | offline clock: one `TICK` line advances one beat, no sleeping; plus `reset`. CPU mock: 1000 beats in 0.29 s; real speed not measured |

### 3.5 The real cause of self-loops
- Symptom: the same `self` line repeated verbatim dozens of times.
- First guess was the model or long context. A long-context training round did not help.
- Real cause: the harness budget was too small (BUDGET 6200, RECENT 2048, thoughts dropped).
  - The live context held only 2.8–4.4k tokens.
  - Old text was evicted into holes, and old thoughts were all gone.
  - Loops started exactly when eviction started.
- With BUDGET 32768 and RECENT 16384:
  - 0 evictions across 11 scenarios;
  - longest repeat 1–2;
  - every question answered.

## 4. The real-time loop

- **Beat.** TICK_S = 1. Each beat inserts, in order:
  - the current frame (`VEC sight`);
  - the glance vectors from the fast loop;
  - heard speech;
  - a game status line.

  Then the model may think, speak, call a tool, or stay silent.
- **Timestamps.**
  - A full stamp on a new day or a new time zone.
  - A short [HH:MM] after 5 minutes or more.
  - Nothing otherwise.
  - The thinking branch is told the current time.
- **Frame tiers.**
  - The newest frame is kept at K = 16 tokens.
  - After 30 s it drops to K = 2.
  - A detailed K = 64 frame arrives every 12 s, and at once on damage or an inventory change.
  - The token count is read from each input line, not hard-coded.
- **Speech.** Split into clauses, played by a separate mouth process, with a playback receipt. The user can interrupt.
- **Sampling.** Head and body sampling at temperature 0.7. Under greedy decoding short answers collapsed and `self` repeated, so sampling stays on for now (temporary).
- **Puppet mode.** `RT40_PUPPET=1`. Switch back with `{"who":"control","op":"puppet","on":false}`.
- **Offline clock.** `RT40_CLOCK=input`, for recording data only.

## 5. Memory

Target: a fixed-size memory state, updated incrementally, holding far more than the context window, and combined with tool-based external retrieval.

There are three layers.
1. **Context.** A large budget (32768 / 16384). Recent raw text is all there.
2. **LIB.**
   - Evicted segments are stored as raw KV (up to 40000 tokens).
   - When new speech arrives, the most relevant pages (4) are found by attention and restored into the live context.
   - This is a 1–2 day raw buffer.
3. **MEM, the continuous memory state** (designed, partly built).
   - When a segment leaves the window, a writer turns it into a fixed number of memory tokens, stored as K/V in the 13 global layers.
   - When the store is full, the oldest entries are merged pairwise.
   - Design: [`phase2/memory/memory-design.md`](../phase2/memory/memory-design.md) and [`engine3_design.md`](../phase2/memory/engine3_design.md) (not included). The engine talks to an external MEM process through files (`mem/seg_<n>.txt` → `.kv`).
   - Check: KV written by PyTorch can be read by llama.cpp.
     - At first, injecting memory changed nothing. GGUF stores K in a RoPE-paired interleaved order.
     - After reordering, K cosine was 0.997–0.999, and the first token matched PyTorch on 17/24 questions.
   - Merging forgets.
     - Correct answers after 0 / 3 / 4 / 5 merges: 7/8, 4/8, 3/8, 1/8.
   - [`phase2/engine/history/duo_rt31.cpp`](../phase2/engine/history/duo_rt31.cpp) first wired MEM into the engine, and it ran.
   - rt40 keeps the MEM interface. MEM was never switched on in rt40 long runs; the main line moved to the real-time loop and the game.

Two further design decisions:
- Images take memory by information, not by token count.
- How much is written follows thinking and speaking.
  - When nothing is happening the agent half-sleeps and writes almost nothing.
  - Every few minutes it writes one tiny frame summary.

## 6. Tools and harness

### 6.1 Tool tables

| Version | Tools |
|---|---|
| v1 | recall_search, web_search |
| v2 | web_search, set_goal, look |
| v4 | web_search, note_write, note_update, note_read, note_delete |
| v5 | v4 + read_file, write_file, edit_file, list_dir, run |

set_goal and look were removed in v4. The body should be driven by continuous state, not by discrete skills.

The system prompt embeds the same function list (one JSON line per tool). Persona prompts are not included in this repository.

### 6.2 Execution
All tools run on a small always-on host. The code is in `harness/bridge/` (not included) (not included).
- `web_bridge.py` (not included)
  - Tails the engine's `tool_calls.jsonl` and dispatches by name.
  - Writes the results back to the engine.
  - web_search goes to an external search agent.
- `notes_store.py` (not included)
  - Cross-session notes, an append-only JSONL file shared by all sessions.
  - At most 300 characters per note.
  - At most 5 notes per query.
- `work_tools.py` (not included)
  - A bwrap sandbox with a 200 MB workspace.
  - No network, and no view of the host repository, keys or secrets.
  - 1 core, 1 GiB, 64 processes, at most 120 s per command.
  - Tested: write a function, the test fails, edit it, the test passes; a timeout returns exit 124; `../` paths are refused.

The sandbox runs on that host because the GPU server does not allow unprivileged user namespaces.

### 6.3 Evaluation harness
- `run_scenario.py` (not included) (not included) with the `run40e.sh` (not included) task list: 11 text scenarios.
- It records:
  - the longest repeat;
  - first-sentence latency;
  - answer length;
  - whether each question was answered.
- Long game runs: `longrun40i.sh` (not included) plus `longrun_keep.sh` (launch scripts, not included) (not included), which restarts the engine if it crashes.

## 7. Where it stopped

- All GPU jobs were stopped at the end of the project phase.
- Newest combination: the rt40zc engine, v5 tools and the matching system prompt. It was never run for real.
- Best reader for text questions: sft5, with the large-budget engine.
- Best reader in the game: sft10.
- Adapters and weights are not published.
