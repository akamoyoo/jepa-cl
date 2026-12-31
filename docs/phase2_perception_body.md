# Phase 2: perception and body

The slow loop is a frozen 30B LLM that ticks once per second. All senses and the body are attached outside it.

## 1. Ear

- Encoder: the streaming Whisper encoder of an open omni model (0.2 s chunks), frozen.
  - Compared with a causal readout of a larger audio encoder (AuT). Predicting speech onset 500 ms ahead: AUC 0.68 vs 0.63. Turn-complete: 0.85 vs 0.74–0.76. AuT was only better offline, when it could see the future.
  - Environmental sound is not worse (ESC-50 linear probe 0.89 vs 0.86).
- Projector: 5 encoder frames (0.2 s) → 1 LLM token (5 Hz), about 50 M parameters. The LLM stays frozen.
  - Teacher: the LLM reading the transcript. Student: audio tokens instead of the text. Loss: KL to the teacher's reply distribution, plus small acoustic heads (energy, F0, voicing, speaker).
  - First version closed about 80% of the gap. Reply CE on unseen speakers: no audio 3.26, ear 1.04, text 0.55.
  - Weak points: digits and proper names.
- End-of-utterance (backchannel vs take-over): layer 14 of an omni model reaches 28/32 on matched pairs. Duration- and word-count rules get 0/32.

## 2. Eye (slow-loop vision)

- The LLM's own vision costs 250–2700 tokens per frame. Reading screen text needs about 1000 tokens (896²). Too expensive every second.
- Compressor ([`phase2/perception/vision/comp.py`](../phase2/perception/vision/comp.py)):
  - Input: 299 native tokens of a 640×360 frame (13×23 grid).
  - Output: the first K of 64 ordered queries, K ∈ {2, 4, 8, 16, 32, 64}, one network.
  - Structure: region average pooling + a zero-initialised residual (3 layers of cross-attention, query self-attention, MLP), then RMSNorm × scale.
  - Teacher: the frozen LLM with all native tokens. Loss: top-64 KL at answer positions + a mismatch margin (the answer must be less likely with another frame).
- Held-out result (share of the full-token "wrong-image gap" kept): K16 78–96%, K64 82–95%, K2 17–56%.
- Live use: K16 every second; a K64 frame every 12 s or right after an event (health drop, inventory change, large fast-eye surprise).

## 3. Fast eye and glance

- DINOv2-small: 3.5 ms per frame. Best same-frame retrieval among DINOv2-small, SigLIP2-base and V-JEPA 2 ViT-L.
- A small JEPA predictor on DINO features could not beat "copy the last frame" on 20 minutes of video, so its surprise was mostly frame change.
- Glance: surprise every 0.1 s, the peak of each second goes to the slow loop as 4 tokens. This peak rule is scaffolding. The plan was a learned glance head trained from the slow loop's own loss.

## 4. Mouth and scheduler

- Mouth: an open omni model's streaming talker. A hand-written decode loop + CUDA graph made it faster than real time (first chunk median 0.28 s, real-time factor 0.48).
- "Spoken" text must be counted by playback time, not by text fed to the talker (2–3× more is fed than played).
- Tone: a vector projected from the LLM hidden state controls stopping and tone. Hundreds of distinct situations are needed or it memorises them.
- Scheduler, three skeleton versions:

| | v1 hard cut, energy pause | v2 duck → finish word → fade | v3 with the LLM engine |
|---|---|---|---|
| user stops → agent speaks (median) | 0.71 s | 0.88 s | 1.77 s |
| barge-ins per minute | 4.6 | 1.7 | 0.9 |
| false stops per minute | 0.5 | 0.1 | 0 |

- With playback receipts from the mouth, the engine's record of what was said matched playback 68/68.

## 5. Bridge

- One TCP connection with framed channels: microphone, text, H.264 video, game state (PC → server); voice, text events, goal vectors (server → PC).
- Every process only reads and writes files (video, events, inbox), so each part restarts on its own.
- User text is held until the next tick (≤ 1.2 s) so it shares a tick with that second's sight.

## 6. Body

### 6.1 STEVE-1 as the body
- Each second the LLM's layer-26 state is projected into MineCLIP's 512-d goal space and sent to STEVE-1. The projection runs continuously.
- STEVE-1 barely uses the goal. On 60 segments the action log-likelihood was −2.251 (zero goal), −2.257 (our projection), −2.269 (true MineCLIP goal), −2.262 (wrong goal). Camera predictions were almost identical.
- An adapter feeding layer-26 into STEVE-1's blocks: held-out −2.379 → −2.355 at best, then overfit. Not deployed.

### 6.2 Action head v1
- Trained on VPT contractor videos (human keyboard and mouse). Forward and attack were learned (about 0.8); mouse-turn correlation was 0.07.
- Input was 16 pooled DINO tokens at 1 Hz, which is too coarse.

### 6.3 Fast core v1 (smoke test only)
- Requirement: fast loop and slow loop are one whole; the fast loop always runs with the slow-loop state (no "empty" state token); the fast loop uses the general fast eye, not a game-specific CNN.
- Net ([`phase2/body/fast_core/train_fc.py`](../phase2/body/fast_core/train_fc.py), 29 M parameters): DINOv2 on 182×322 (299 patches) → learned attention pool (64 queries) → block-causal transformer over 3 s at 10 fps, reading the layer-26 state and its own previous action → 11 buttons + camera yaw/pitch in 11 mu-law bins each (VPT binning).
- Data: about 420 VPT contractor videos (35 h). The LLM state was recorded with an offline-clock version of the engine: puppet mode (no generation), one tick per video second, about 10× faster than real time (28 s per 5-minute video). Adjacent-second cosine of the recorded state 0.70–0.75, first-to-last about 0.3.
- Smoke test (14 videos, 100 steps): camera-bin accuracy 0.004 → 0.51, button F1 0.24 → 0.63. Swapping the LLM state changed the actions almost nothing (KL 0.0007). This only shows the pipeline works.
- Caution: at 10 fps, copying the previous action already gets 99% of button labels right. Useful measures are mouse-turn correlation and the effect of swapping the LLM state.

## 7. Game runs (Minecraft)

- The agent's own thoughts in game were empty ("I keep walking along the grass"). Causes: short game thoughts in training data, K16 sight cannot read health and inventory, and no "observation → judgement" samples.
- Later a coach model wrote the agent's thoughts and speech in its place (puppet mode) to collect better training traces.
