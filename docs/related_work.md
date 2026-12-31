# Related work and what was borrowed

Phase 1 references (local learning, Hebbian rules, JEPA, continual learning) are listed in [phase1_continual_learning.md](phase1_continual_learning.md), section 10. This file covers phase 2.

## Full duplex, thinking while speaking
- **Moshi**: one model listens and speaks at once; own voice, user voice and inner text share time steps. Borrowed: one native stream, no text hand-off between models.
- **Stitch**: interleaved thinking and talking. Borrowed: think a short chunk, then say a short chunk.
- **Listen-while-thinking (SHANKS)**: start thinking while the user still talks. Borrowed.
- **Freeze-Omni**: frozen backbone, small trained modules outside. Borrowed: frozen LLM, trained reader and sense projectors.
- **FlexDuo**: separate turn controller. Not used; turns are left to the model's own blocks and end-of-turn token.
- **VAP**: predicts who will be voicing over the next 2 s. Used for turn timing and the fast loop's "speaking" head.
- **Stable-prefix simultaneous translation**: emitted prefixes are never revised. Borrowed: clause-level streaming, no retraction.

## Memory
- **ICAE**: compress context into a few memory tokens. Borrowed for the writer: a segment leaving the window becomes memory tokens.
- **Activation Beacon**: compressed beacons kept in the KV cache. Borrowed: memory stays in KV, never decoded back to text.
- **Compressive Transformer**: a second, compressed memory tier. Borrowed: tiered merging of the oldest entries.
- **Titans**: test-time memory with learned forgetting. Target "fixed size, incremental update"; not reproduced.
- **ReKV**: keep all streaming-video KV, retrieve on demand. Borrowed for the library: evicted KV stored verbatim and recalled.
- **MemoryBank** (forgetting curve): older memories compressed harder.
- **EM-LLM, ReadAgent, MemEx, Memory-R1, Generative Agents**: surprise-based event segmentation, gist-then-reread, note tools. Text gists were rejected as the main memory.

## Attaching new parts to a frozen LLM
- **Flamingo**: gated cross-attention with zero init equals the original model. Borrowed: zero-initialised residuals and adapters.
- **LLaMA-Pro**: interleaved copied blocks with zero-init output, train only new blocks. Planned for dense incremental growth; not done.
- **LMFusion, Knowledge Insulation (π0.5)**: gradients from a new modality or action expert damage the backbone. Supports keeping the LLM frozen.
- **Cortex-style consolidation, sparse memory fine-tuning, self-synthesised rehearsal**: candidates for sleep-time consolidation into weights; not done.

## Perception
- **DINOv2**: fast-eye encoder.
- **V-JEPA 2, DINO-world, JEPA world-model design study**: predictors on frozen encoders. Borrowed for the fast-eye predictor. They also note that regression learns the conditional mean and blurs after about 1 s.
- **CPC, multi-head anticipation (Vondrick et al.)**: contrastive or multi-head prediction for multimodal futures. Not used in time.
- **Streaming Whisper encoder and talker of open omni models**: used directly as ear and mouth.
- **Q-Former / ICAE-style query compression**: basis of the image-token compressor.

## Games and the body
- **VPT**: contractor videos, inverse dynamics model, behaviour cloning. Used its videos, action format and camera binning. Inverse-dynamics labelling was not done.
- **STEVE-1**: a VPT policy conditioned on MineCLIP goals. Used as the body; it barely reacts to the goal.
- **MineCLIP**: the goal space for the layer-26 projection.
- **Figure Helix**: a slow VLM writes a continuous latent asynchronously; a fast policy reads the latest one; trained end to end. Direct model for fast core v1.
- **GR00T N1**: mid-layer VLM embeddings feed the action head; mid layers beat the last layer. Supports using layer 26.
- **π0**: block-causal masks, action expert reads the VLM KV. Borrowed the block-causal mask.
- **Dreamer 4, latent actions (LAPO / LAPA)**: few action labels plus many unlabelled videos. Direction for scaling data.
- **SIMA 2**: backbone emits text that is parsed into actions. The text hand-off route we avoided.
- **DAgger**: the teacher labels states the student actually reaches. Puppet and coaching follow this idea.
- **MFM (Minecraft file memory)**: raw experience in files, referenced by id. Reference for the note tools.

## Training recipes
- **Tulu 3**: data mixing and held-out practice.
- **Qwen3-Omni post-training**: distillation on student-generated prefixes; understanding and speech validated separately.
