# NOTE: model-facing strings in this file were Chinese in the original runs; they are translated here for the public repo.
# mouth (Qwen3-Omni talker), 2026-12-28. Streaming "mouth" process.
# Talker input is built exactly as in t12_q3talker.py / Qwen3OmniMoeForConditionalGeneration.generate:
#   prefill = user turn (text_projection of embed) + assistant [im_start, assistant, \n] + 4 tts_pad + tts_bos + first text
#   token, plus codec specials (nothink, think_bos, think_eos, speaker, codec_pad, codec_bos).
#   Each later step = sum of the 16 codec embeddings of the last frame (code predictor, as prepare_inputs_for_generation)
#   + one text item: next text token / tts_eos / tts_pad.
# Streaming policy "wait" (default): when the next text token has not arrived yet, the talker does NOT step (no pad is
#   fed mid-sentence), so the talker sees the same input sequence as the non-streaming path. Policy "pad" feeds tts_pad.
# Audio: Code2Wav is causal; every N new frames decode [left context 25 frames + N new] and keep the new part (as chunked_decode).
# Server: TCP JSON lines. Message formats at the bottom.
from voice import Voice
import os, sys, json, time, glob, base64, socket, threading, queue, random, argparse, re, wave
import numpy as np, torch
from safetensors import safe_open
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false"); torch.set_num_threads(4)
MD = os.getenv("Q3O_DIR","/root/work/models/q3o_talker"); SR = 24000; dev = "cuda"; dt = torch.bfloat16
USER = "Say something to me."
PROF = os.environ.get("PROF") == "1"  # placeholder user turn until Glimmer gives context
# chars actually heard ~= RATE * (played sec - OFFSET), capped by chars fed. Fitted 2026-12-28 on 10 cancels (Whisper on the
# played audio; played 0.94 s -> 4-6 chars, 1.26 s -> 6-7 chars). In-sample fit only, calm reading, Chelsie.
RATE, OFFSET = float(os.environ.get("RATE", "5.0")), float(os.environ.get("OFFSET", "-0.06"))
def chars_est(sec, fed): return int(min(fed, round(RATE * max(0.0, sec - OFFSET))))


def load():
    torch.cuda.set_per_process_memory_fraction(0.25)
    from transformers import AutoTokenizer
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeConfig
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeTalkerForConditionalGeneration, Qwen3OmniMoeCode2Wav
    cfg = Qwen3OmniMoeConfig.from_pretrained(MD); tok = AutoTokenizer.from_pretrained(MD)
    talker = Qwen3OmniMoeTalkerForConditionalGeneration._from_config(cfg.talker_config, torch_dtype=dt)
    c2w = Qwen3OmniMoeCode2Wav._from_config(cfg.code2wav_config, torch_dtype=dt)
    sd_t, sd_c, emb = {}, {}, None
    for f in sorted(glob.glob(MD + "/model-*.safetensors")):
        with safe_open(f, "pt") as g:
            for k in g.keys():
                if k.startswith("talker."): sd_t[k[7:]] = g.get_tensor(k)
                elif k.startswith("code2wav."): sd_c[k[9:]] = g.get_tensor(k)
                elif k == "thinker.model.embed_tokens.weight": emb = g.get_tensor(k)
    tp = dict(talker.named_parameters()); fused = {}
    for k in list(sd_t):  # per-expert weights -> fused gate_up_proj / down_proj (as t12)
        m = re.match(r"(.*\.mlp\.experts)\.(\d+)\.(gate|up|down)_proj\.weight$", k)
        if m: fused.setdefault(m.group(1), {}).setdefault(int(m.group(2)), {})[m.group(3)] = sd_t.pop(k)
    for pre, ex in fused.items():
        n = len(ex); gu = torch.stack([torch.cat([ex[i]["gate"], ex[i]["up"]], 0) for i in range(n)]); dn = torch.stack([ex[i]["down"] for i in range(n)])
        for name, t in [("gate_up_proj", gu), ("down_proj", dn)]:
            want = tp[pre + "." + name].shape
            if t.shape != want: t = t.transpose(1, 2)
            assert t.shape == want; sd_t[pre + "." + name] = t
    mt = talker.load_state_dict(sd_t, strict=False); c2w.load_state_dict(sd_c, strict=False)
    print("talker missing", len(mt.missing_keys), mt.missing_keys[:3], flush=True)
    print("experts impl was", getattr(talker.config.text_config, "_experts_implementation", None), flush=True)
    for mod in talker.modules():
        if hasattr(mod, "gate_up_proj") and hasattr(mod, "config"): mod.config._experts_implementation = os.environ.get("EXPERTS", "batched_mm")
    talker = talker.to(dev, dt).eval(); c2w = c2w.to(dev, dt).eval(); E = torch.nn.Embedding.from_pretrained(emb.to(dev, dt))
    return cfg, tok, talker, c2w, E


class FastCP:
    """Lean code predictor (5 layers, 15 steps, fixed shapes) with a static KV cache, optionally captured as one CUDA graph.
    Same math as Qwen3OmniMoeTalkerCodePredictorModelForConditionalGeneration + the sampling used in
    prepare_inputs_for_generation (top_k=50, top_p=0.8, temperature 1.0). Sampling via the exponential trick (graph-safe)."""
    def __init__(self, cp, graph=True):
        import torch.nn.functional as F
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import apply_rotary_pos_emb
        self.F, self.rope = F, apply_rotary_pos_emb
        self.cp = cp; m = cp.model; c = m.config; self.G = c.num_code_groups - 1
        self.L, self.H, self.KV, self.D, S = c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.num_code_groups + 1
        self.k = torch.zeros(self.L, 1, self.KV, S, self.D, device=dev, dtype=dt); self.v = torch.zeros_like(self.k)
        pos = torch.arange(S, device=dev)[None]; x0 = torch.zeros(1, S, c.hidden_size, device=dev, dtype=dt)
        self.cos, self.sin = m.rotary_emb(x0, pos)
        self.in_h = torch.zeros(1, 1, c.hidden_size, device=dev, dtype=dt); self.in_lid = torch.zeros_like(self.in_h)
        self.out_t = torch.zeros(1, self.G, dtype=torch.long, device=dev); self.out_sum = torch.zeros_like(self.in_h)
        self.graph = None
        if graph:
            try:
                s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3): self._run()
                torch.cuda.current_stream().wait_stream(s)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph): self._run()
                print("code predictor: CUDA graph captured", flush=True)
            except Exception as ex:
                print("code predictor: graph capture failed, eager", repr(ex), flush=True); self.graph = None

    def _layer(self, i, x, p0, n):
        ly = self.cp.model.layers[i]; a = ly.self_attn
        h = ly.input_layernorm(x)
        q = a.q_norm(a.q_proj(h).view(1, n, self.H, self.D)).transpose(1, 2)
        k = a.k_norm(a.k_proj(h).view(1, n, self.KV, self.D)).transpose(1, 2)
        v = a.v_proj(h).view(1, n, self.KV, self.D).transpose(1, 2)
        q, k = self.rope(q, k, self.cos[:, p0:p0 + n], self.sin[:, p0:p0 + n])
        self.k[i, :, :, p0:p0 + n] = k; self.v[i, :, :, p0:p0 + n] = v
        o = self.F.scaled_dot_product_attention(q, self.k[i, :, :, :p0 + n], self.v[i, :, :, :p0 + n], is_causal=n > 1,
                                                scale=a.scaling, enable_gqa=True)
        x = x + a.o_proj(o.transpose(1, 2).reshape(1, n, -1))
        return x + ly.mlp(ly.post_attention_layernorm(x))

    def _sample(self, logits, k=50, p=0.8):
        v, i = torch.topk(logits.float(), k, dim=-1); pr = torch.softmax(v, -1); cs = pr.cumsum(-1)
        pr = pr.masked_fill(cs - pr > p, 0.0)
        j = torch.argmax(pr / torch.empty_like(pr).exponential_(), dim=-1, keepdim=True)
        return i.gather(-1, j)

    def _run(self):
        m = self.cp.model; x = torch.cat([self.in_h, self.in_lid], 1); p0 = 0; acc = self.in_lid.clone()
        for g in range(self.G):
            n = x.shape[1]
            for i in range(self.L): x = self._layer(i, x, p0, n)
            p0 += n
            t = self._sample(self.cp.lm_head[g](m.norm(x)[:, -1]))
            self.out_t[:, g:g + 1].copy_(t)
            x = m.get_input_embeddings()[g](t); acc = acc + x
        self.out_sum.copy_(acc)

    def __call__(self, hidden, lid):
        self.in_h.copy_(hidden); self.in_lid.copy_(lid)
        if self.graph is not None: self.graph.replay()
        else: self._run()
        return self.out_t, self.out_sum


class Talker:
    """Holds the models; builds prefill; one talker step; incremental code2wav."""
    def __init__(self, policy="wait", chunk_frames=4, left_ctx=25):
        self.cfg, self.tok, self.talker, self.c2w, self.E = load()
        self.voice = Voice(self.talker, self.tok)
        import inspect
        self.cache_arg='past_key_values' if 'past_key_values' in inspect.signature(self.talker.forward).parameters else 'cache' 
        self.opt=None
        if os.environ.get("TG","0")=="1":
            from decode_graph import StaticTalk
            with torch.no_grad():self.opt=StaticTalk(self.talker)
            print("main talker graph ready",flush=True)
        self.TC = self.cfg.talker_config; self.SPK = self.TC.speaker_id["chelsie"]
        self.policy, self.N, self.L = policy, chunk_frames, left_ctx
        self.up = int(self.c2w.total_upsample)  # samples per frame (1920 = 80 ms)
        V = self.TC.text_config.vocab_size
        self.sup = torch.tensor([i for i in range(V - 1024, V) if i != self.TC.codec_eos_token_id], device=dev)
        from transformers.generation.logits_process import (RepetitionPenaltyLogitsProcessor, SuppressTokensLogitsProcessor,
                                                            TemperatureLogitsWarper, TopKLogitsWarper)
        self.procs = [RepetitionPenaltyLogitsProcessor(1.05), SuppressTokensLogitsProcessor(self.sup.tolist(), device=dev),
                      TemperatureLogitsWarper(0.9), TopKLogitsWarper(50)]  # top_p=1.0 is a no-op
        gc = self.talker.code_predictor.generation_config; self.cp_temp = float(gc.temperature or 1.0)
        print("code_predictor gen config: temp", gc.temperature, "top_k", gc.top_k, "top_p", gc.top_p, flush=True)
        self.fast = os.environ.get("FAST", "1") == "1"
        with torch.no_grad(): self.fcp = FastCP(self.talker.code_predictor, graph=os.environ.get("GRAPH", "1") == "1")
        with torch.no_grad():
            self.bos, self.eos, self.pad = self.proj([self.cfg.tts_bos_token_id, self.cfg.tts_eos_token_id, self.cfg.tts_pad_token_id]).chunk(3, dim=1)

    def proj(self, ids): return self.talker.text_projection(self.E(torch.tensor(ids, device=dev)[None]))

    @torch.no_grad()
    def prefill(self, first_tok, user_text=USER):
        u = self.tok(f"<|im_start|>user\n{user_text}<|im_end|>\n", add_special_tokens=False)["input_ids"]
        a = self.tok("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
        ue = self.proj(u); ah = self.proj(a + [first_tok])
        at = torch.cat([ah[:, :3], self.pad.expand(1, 4, -1), self.bos, ah[:, 3:4]], 1)
        TC = self.TC
        codec = torch.tensor([[TC.codec_nothink_id, TC.codec_think_bos_id, TC.codec_think_eos_id, self.SPK, TC.codec_pad_id, TC.codec_bos_id]], device=dev)
        ac = torch.cat([torch.zeros(1, 3, at.shape[-1], device=dev, dtype=dt), self.talker.get_input_embeddings()(codec)], 1)
        x = torch.cat([ue, at + ac], 1); ids = torch.tensor([u + [self.cfg.tts_pad_token_id] * at.shape[1]], device=dev)
        x = self.voice.prefill(x, first_tok)
        self.talker.rope_deltas = None
        o = self.talker(inputs_embeds=x, talker_input_ids=ids, attention_mask=torch.ones_like(ids),
                        use_cache=True, output_hidden_states=True)
        self.cache = getattr(o,self.cache_arg)
        self.graph_active=self.opt is not None and self.opt.start(self.cache)
        self.gen = torch.empty(1, 0, dtype=torch.long, device=dev)
        return self._sample(o)

    def _sample(self, o):
        logits = o.logits[:, -1].float()
        for p in self.procs: logits = p(self.gen, logits)
        # Never signal completion before the text stream is closed.
        if not self.text_closed:logits[:,self.TC.codec_eos_token_id]=float('-inf')
        nxt = torch.multinomial(torch.softmax(logits, -1), 1)  # [1,1]
        self.gen = torch.cat([self.gen, nxt], 1); self.last_hidden = o.hidden_states[0][-1][:, -1:]
        return nxt

    def _topk_topp(self, logits, k=50, p=0.8, temp=1.0):
        logits = logits.float() / temp
        v, i = torch.topk(logits, k, dim=-1)
        pr = torch.softmax(v, -1); cs = pr.cumsum(-1)
        pr = pr.masked_fill(cs - pr > p, 0.0)  # keep smallest set with mass >= p (HF TopP keeps the token crossing p)
        j = torch.multinomial(pr / pr.sum(-1, keepdim=True), 1)
        return i.gather(-1, j)

    @torch.no_grad()
    def step_fast(self, last_id, text_embed):
        """Same computation as step(), with the code predictor run as a plain loop (no HF generate overhead)."""
        if PROF: torch.cuda.synchronize(); self.prof = [time.time()]
        T = self.talker; cp = T.code_predictor; lid = T.get_input_embeddings()(last_id)
        from transformers import DynamicCache
        cache = DynamicCache(config=cp.model.config); x = torch.cat((self.last_hidden, lid), 1)
        toks, embs = [last_id], [lid]
        for g in range(self.TC.num_code_groups - 1):
            h = cp.model(inputs_embeds=x, cache=cache, use_cache=True).last_hidden_state
            t = self._topk_topp(cp.lm_head[g](h[:, -1]), temp=self.cp_temp)
            toks.append(t); x = cp.model.get_input_embeddings()[g](t); embs.append(x)
        frame = torch.cat(toks, -1)[0]
        if PROF: torch.cuda.synchronize(); self.prof.append(time.time())
        xin = torch.cat(embs, 1).sum(1, keepdim=True) + text_embed
        o = T(inputs_embeds=xin, **{self.cache_arg:self.cache}, use_cache=True, output_hidden_states=True, generation_step=0)
        self.cache = getattr(o,self.cache_arg)
        return frame, self._sample(o)

    @torch.no_grad()
    def step_graph(self, last_id, text_embed):
        """step_fast with the lean / CUDA-graph code predictor."""
        T = self.talker; lid = T.get_input_embeddings()(last_id)
        if PROF: torch.cuda.synchronize(); self.prof = [time.time()]
        toks, esum = self.fcp(self.last_hidden, lid)
        frame = torch.cat([last_id, toks], -1)[0].clone()
        if PROF: torch.cuda.synchronize(); self.prof.append(time.time())
        if self.graph_active:
            hidden,logits=self.opt.run(esum + text_embed)
            from types import SimpleNamespace
            return frame,self._sample(SimpleNamespace(logits=logits,hidden_states=((hidden,),)))
        o = T(inputs_embeds=esum + text_embed, **{self.cache_arg:self.cache}, use_cache=True, output_hidden_states=True, generation_step=0)
        self.cache = getattr(o,self.cache_arg)
        return frame, self._sample(o)

    @torch.no_grad()
    def step(self, last_id, text_embed):
        """Code predictor for the frame of last_id, then one talker step with frame embed + text item. Returns (frame codes [16], next id)."""
        T = self.talker; lid = T.get_input_embeddings()(last_id)
        r = T.code_predictor.generate(inputs_embeds=torch.cat((self.last_hidden, lid), 1), max_new_tokens=self.TC.num_code_groups - 1,
                                      output_hidden_states=True, return_dict_in_generate=True, do_sample=True, top_k=50, top_p=0.8)
        frame = torch.cat((last_id, r.sequences), -1)[0]  # [16]
        mid = [h[0] for h in r.hidden_states[1:]]
        lastr = T.code_predictor.get_input_embeddings()[-1](r.sequences[..., -1:])
        x = torch.cat([lid] + mid + [lastr], 1).sum(1, keepdim=True) + text_embed
        o = T(inputs_embeds=x, **{self.cache_arg:self.cache}, use_cache=True, output_hidden_states=True, generation_step=0)
        self.cache = getattr(o,self.cache_arg)
        return frame, self._sample(o)

    @torch.no_grad()
    def decode(self, codes, start, end, pos):
        """codes: [16, T]. Decode frames [start-ctx, end) (Code2Wav is causal) and return the new samples from absolute
        sample position `pos` to the end of this output, plus the new pos. The output for frames [a, b) covers samples
        a*up .. b*up - X (X = samples the causal stack trims at the right), so chunks join without gaps or overlap."""
        ctx = min(self.L, start)
        w = self.c2w(codes[None, :, start - ctx:end]).reshape(-1)
        a = (start - ctx) * self.up
        out = w[pos - a:].float().cpu().numpy()
        return out, a + w.shape[0]


class Mouth:
    def __init__(self, lead_s=0.2, sink=None, **kw):
        self.m = Talker(**kw); self.tok = self.m.tok
        self.lead = lead_s; self.sink = sink or (lambda m: None)
        self.lock = threading.Lock(); self.cancelled = set(); self.says = {}; self.order = queue.Queue(); self.outq = queue.Queue()
        self.emitted = {}; self._held = None
        from collections import deque
        self.finished=deque()
        self.retired=set()
        self.play_sid=None
        self.play_end=0.0
        threading.Thread(target=self._gen_loop, daemon=True).start(); threading.Thread(target=self._pace_loop, daemon=True).start()
        self._warmup()

    def submit(self, msg):
        now = time.time()
        if "cancel" in msg: return self._cancel(msg["cancel"], now)
        sid = msg["say_id"]
        with self.lock:
            if sid in self.cancelled: return
            if sid in self.retired:raise ValueError('Use a fresh say_id')
            if sid not in self.says:
                self.says[sid] = {"q": queue.Queue(), "t_first_in": now, "seed": msg.get("seed"), "user": msg.get("context", USER), "voice": dict(msg.get("voice") or {})}
                self.emitted[sid] = {"chunks": 0, "chars": 0, "sec": 0.0}; self.order.put(sid)
            st=self.says[sid]
            if st.get("closed"):raise ValueError("say_id already final")
            if msg.get("final"):st["closed"]=True
            st["q"].put((msg, now))

    def _retire(self,sid):
        # Caller holds lock. Keep a bounded history for late interrupt acknowledgements.
        self.says.pop(sid,None)
        if sid not in self.retired:
            self.finished.append(sid)
            self.retired.add(sid)
        while len(self.finished)>512:
            old=self.finished.popleft()
            self.emitted.pop(old,None)
            self.retired.discard(old)
            self.cancelled.discard(old)

    def _cancel(self, sid, now):
        with self.lock:
            self.cancelled.add(sid); kept, dropped = [], 0
            while True:
                try: c = self.outq.get_nowait()
                except queue.Empty: break
                if c.get("say_id") == sid and c["type"] == "audio": dropped += 1
                else: kept.append(c)
            for c in kept: self.outq.put(c)
            if self._held is not None and self._held.get("say_id") == sid: dropped += 1
            if sid in self.says: self.says[sid]["q"].put(({"final": True}, now))
            e = self.emitted.get(sid, {"chunks": 0, "chars": 0, "sec": 0.0})
            if self.play_sid==sid:
                self.play_end=now
                self.play_sid=None
            if sid not in self.says or self.says[sid].get("generated"):self._retire(sid)
            ack = {"type": "cancelled", "say_id": sid, "played_chunks": e["chunks"], "played_chars": chars_est(e["sec"], e["chars"]),
                   "played_chars_fed_max": e["chars"], "played_sec": round(e["sec"], 3), "dropped_chunks": dropped,
                   "t_mouth_recv": now, "t": time.time()}
        self.sink(ack); return ack

    def _toks(self, msg):
        t = msg.get("text_tokens")
        return list(t) if t is not None else self.tok(msg.get("text", ""), add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def _speak(self, sid):
        st = self.says[sid]; m = self.m
        if st["seed"] is not None: torch.manual_seed(st["seed"]); random.seed(st["seed"])
        text, final = [], False
        def pull(block):
            nonlocal final
            try:
                msg, _ = st["q"].get(timeout=block) if block else st["q"].get_nowait()
            except queue.Empty: return False
            text.extend(self._toks(msg)); final = final or bool(msg.get("final", False)); return True
        while not text and not final:  # wait for the first token
            pull(1.0)
            if sid in self.cancelled: break
        if sid in self.cancelled: return self._stopped(sid, 0)
        busy = 0.0; t0 = time.time()
        if not text: text = self.tok(".", add_special_tokens=False)["input_ids"]
        prefix = m.voice.begin(st["voice"], text)
        text[:0] = prefix
        m.text_closed=False
        nxt = m.prefill(text[0], st["user"]); ptr = 1; eos_fed = False; t_first_tok = time.time()
        frames, emitted_to, idx, n_pad, n_wait, spos = [], 0, 0, 0, 0.0, 0
        chars_at = []  # chars fed when each frame was produced
        def chars_fed(): return len(self.tok.decode(text[len(prefix):ptr]))
        busy += time.time() - t0
        while True:
            if sid in self.cancelled: return self._stopped(sid, len(frames))
            while pull(0): pass
            if nxt.item() == m.TC.codec_eos_token_id: break
            if len(frames) >= 1500: raise RuntimeError("Exceeded 120 s without EOS; split the next turn")
            # text item for this step
            tid = text[ptr] if ptr < len(text) else None
            if ptr < len(text): te = m.proj([text[ptr]]); ptr += 1
            elif final and not eos_fed: te = m.eos; eos_fed = True
            elif final or m.policy == "pad":
                te = m.pad; n_pad += (not final)
            else:  # wait for more text (no step)
                tw = time.time(); pull(0.05); n_wait += time.time() - tw; continue
            t0 = time.time()
            m.text_closed=eos_fed
            te = te + m.voice.frame(tid)
            frame, nxt = (m.step_graph if m.fast else m.step)(nxt, te); frames.append(frame); chars_at.append(chars_fed())
            if len(frames) - emitted_to >= m.N:
                codes = torch.stack(frames, 1); w, spos = m.decode(codes, emitted_to, len(frames), spos)
                self._emit(sid, idx, w, chars_at[-1], False); idx += 1; emitted_to = len(frames)
            busy += time.time() - t0
        t0 = time.time()
        if len(frames) > emitted_to:
            w, spos = m.decode(torch.stack(frames, 1), emitted_to, len(frames), spos)
        else: w = np.zeros(1, np.float32)
        busy += time.time() - t0
        self._emit(sid, idx, w, chars_fed(), True)
        self.outq.put({"type": "done", "say_id": sid, "chars": chars_fed(), "gen_busy_s": round(busy, 3), "frames": len(frames),
                       "wait_for_text_s": round(n_wait, 3), "pad_mid_steps": n_pad, "t_first_in": st["t_first_in"], "t_first_tok": t_first_tok})

    def _stopped(self, sid, n):
        self.sink({"type": "gen_stopped", "say_id": sid, "t": time.time(), "frames": n})

    def _emit(self, sid, idx, wav, chars, final):
        self.outq.put({"type": "audio", "say_id": sid, "idx": idx, "wav": wav.astype(np.float32), "dur": len(wav) / SR,
                       "chars_fed": int(chars), "final": final, "t_made": time.time()})

    def _gen_loop(self):
        while True:
            sid = self.order.get()
            with self.lock:
                if sid in self.cancelled:
                    self._retire(sid)
                    continue
            try: self._speak(sid)
            except Exception as ex:
                import traceback; traceback.print_exc()
                self.outq.put({"type":"error","say_id":sid,"err":repr(ex)})
            finally:
                with self.lock:
                    if sid in self.cancelled:self._retire(sid)
                    elif sid in self.says:self.says[sid]["generated"]=True

    def _pace_loop(self):
        while True:
            c = self.outq.get()
            if c["type"] == "audio":
                self._held = c
                while True:
                    if c["say_id"] in self.cancelled:break
                    wait = self.play_end - self.lead - time.time()
                    if wait <= 0: break
                    time.sleep(min(wait, 0.005))
                with self.lock:
                    self._held = None
                    if c["say_id"] in self.cancelled: continue
                    now = time.time(); gap = max(0.0, now - self.play_end) if c["idx"] > 0 else 0.0
                    play_start = max(now, self.play_end); self.play_end = play_start + c["dur"]; self.play_sid=c["say_id"]
                    e = self.emitted[c["say_id"]]; e["chunks"] += 1; e["chars"] = c["chars_fed"]; e["sec"] += c["dur"]
                    pcm = (np.clip(c["wav"], -1, 1) * 32767).astype("<i2").tobytes()
                    self.sink({"type": "audio", "say_id": c["say_id"], "idx": c["idx"], "sr": SR, "dur": round(c["dur"], 3),
                               "chars_upto": c["chars_fed"] if c["final"] else chars_est(e["sec"], c["chars_fed"]),
                               "chars_fed": c["chars_fed"], "final": c["final"], "t": now, "t_made": c["t_made"],
                               "play_start": play_start, "underrun_s": round(gap, 3), "pcm_b64": base64.b64encode(pcm).decode()})
            else:
                with self.lock:
                    if c.get("say_id") in self.cancelled: continue
                    self._retire(c["say_id"])
                c["t"] = time.time(); self.sink(c)

    def _warmup(self):
        done = threading.Event(); old = self.sink
        status=[]
        def warm_sink(m):
            if m["type"] in ("done","error"):status.append(m);done.set()
        self.sink=warm_sink
        self.submit({"say_id": "_warm", "text": "Hi, I am here.", "final": True, "seed": 0})
        if not done.wait(120): raise TimeoutError("Talker warmup timed out")
        if status[0]["type"]=="error":raise RuntimeError(status[0])
        self.play_end=0.
        self.sink=old


def serve(port, **kw):
    """One loopback client. Give each connection a distinct namespace for utterances."""
    srv=socket.socket()
    if os.name!="nt":srv.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
    srv.bind(("127.0.0.1",port))
    box={"f":None,"epoch":0,"active":set()}
    wl=threading.Lock()
    def sink(m):
        epoch,sid=m['say_id']
        with wl:
            if epoch!=box['epoch'] or box['f'] is None:return
            if m['type'] in ('cancelled','done','error'):box['active'].discard((epoch,sid))
            try:box['f'].sendall((json.dumps(dict(m,say_id=sid))+'\n').encode('utf-8'))
            except OSError:pass
    mouth=Mouth(sink=sink,**kw)
    srv.listen(1)
    print(json.dumps({'ready':srv.getsockname()[1]}),flush=True)
    while True:
        c,_=srv.accept()
        c.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
        with wl:
            box['epoch']+=1
            ep=box['epoch']
            box['f']=c
            box['active']=set()
        try:
            with c, c.makefile('rb') as f:
                for line in f:
                    if not line.strip():continue
                    sid=None
                    try:
                        msg=json.loads(line)
                        key='cancel' if 'cancel' in msg else 'say_id'
                        sid=msg[key]
                        if type(sid) not in (str,int):
                            sid=None
                            raise ValueError('use str or int say_id')
                        msg[key]=(ep,sid)
                        if key=='say_id':
                            if msg.get("text_tokens") is not None:
                                ids=msg['text_tokens']
                                if not isinstance(ids,list) or any(type(x)!=int or not 0<=x<len(mouth.tok) for x in ids):
                                    raise ValueError("invalid text_tokens")
                            elif not isinstance(msg.get('text',''),str):raise ValueError('invalid text')
                            with wl:box['active'].add(msg[key])
                        mouth.submit(msg)
                    except Exception as ex:sink(dict(type='error',say_id=(ep,sid),err=repr(ex)))
        except (OSError,UnicodeError):
            pass
        finally:
            with wl:
                box['f']=None
                to_cancel=list(box['active'])
            for key in to_cancel:mouth.submit(dict(cancel=key))

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--port',type=int,default=7795)
    ap.add_argument('--frames',type=int,default=4)
    ap.add_argument('--lead',type=float,default=.2)
    opts=ap.parse_args()
    serve(opts.port,policy="wait",chunk_frames=opts.frames,left_ctx=25,lead_s=opts.lead)

