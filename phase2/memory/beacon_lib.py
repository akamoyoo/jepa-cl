# In the original runs these model-facing strings were Chinese; they are translated here, so this file documents the architecture and is not byte-compatible with the trained adapters.
# English markers and regular expressions approximate the original text rules.
"""Beacon memory training base (12-25). Glimmer text model in NF4 on one GPU, own layer loop so each layer type
gets its own mask: later tokens read beacons only through the 13 global (NoPE) layers, as in deployment where beacons sit
far back. LoRA on the beacon positions only (gate per token), base frozen.
Load: G = Glim(hf_dir); logits = G.forward(ids, pos, mask_full, mask_swa)."""
import json, math, re, datetime, torch, torch.nn as nn, bitsandbytes as bnb
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.muse_glimmer import modeling_muse_glimmer as M
P = "model.language_model."
import os; LORA_ROWS = bool(os.environ.get('LORA_ROWS'))
# INTERLEAVE (12-26, from Activation Beacon: one beacon at the end of every unit of `ratio` raw tokens instead of all beacons
# after the segment; their ablation loses as much with all-at-the-end as without pretraining). The visibility rules stay ours:
# a raw token never sees a beacon of its own segment, a beacon sees the raw tokens before it and the earlier beacons.
# A beacon takes the position of the last raw token of its unit, so the raw stream keeps the positions of plain text.
INTERLEAVE = bool(os.environ.get('INTERLEAVE'))
# STATE (12-26 night, fixed-size state, first arm = "overwrite"): with STATE['segs'] = M > 0 a reader (later raw text, later
# beacons, the question) sees only the beacons of the last M segments before it. Older beacons are gone, so whatever of them
# is still needed must have been carried into the newer beacons when those were written (they could read the old ones).
# 0 = every earlier beacon stays visible (growing memory, as before). A dict so the training loop can change it per episode.
STATE = {'segs': int(os.environ.get('STATE_SEGS', 0))}
def layout(sys_ids, segs, ratio, bea_id):
    """ids, kind (0 sys, 1 raw, 2 bea), seg, positions and spans of [sys][segments with their beacons]; next free position."""
    ids, kind, seg, pos = list(sys_ids), [0] * len(sys_ids), [-1] * len(sys_ids), list(range(len(sys_ids)))
    spans = {}; p = len(sys_ids)
    for i, s in enumerate(segs):
        k = max(1, len(s) // (ratio[i] if isinstance(ratio, (list, tuple)) else ratio)); lo = len(ids)   # ratio: one number, or one per segment
        if INTERLEAVE:
            cuts = [round((u + 1) * len(s) / k) for u in range(k)]; a = 0; ri, bi = [], []
            for c in cuts:
                ri += range(len(ids), len(ids) + c - a); ids += list(s[a:c]); kind += [1] * (c - a); seg += [i] * (c - a); pos += range(p + a, p + c)
                bi.append(len(ids)); ids.append(bea_id); kind.append(2); seg.append(i); pos.append(p + c - 1); a = c
            spans[('raw', i)] = spans[('bea', i)] = (lo, len(ids)); spans[('rawidx', i)] = ri; spans[('beaidx', i)] = bi; p += len(s)
        else:
            ids += list(s); kind += [1] * len(s); seg += [i] * len(s); spans[('raw', i)] = (lo, len(ids)); pos += range(p, p + len(s))
            lo = len(ids); ids += [bea_id] * k; kind += [2] * k; seg += [i] * k; spans[('bea', i)] = (lo, len(ids)); pos += range(p + len(s), p + len(s) + k)
            spans[('rawidx', i)] = list(range(spans[('raw', i)][0], spans[('raw', i)][1])); spans[('beaidx', i)] = list(range(lo, len(ids))); p += len(s) + k
    return ids, kind, seg, pos, spans, p

class LoRA4(nn.Module):
    """NF4 base linear + rank-r LoRA that only acts where Glim.gate (n,) is 1 (beacon tokens)."""
    def __init__(s, base, r, src):
        super().__init__(); s.base = base; s.src = [src]; s.r = r
        s.rd = None   # reader LoRA (A, B) of enable_reader; a plain tuple, so it is not one of the layer's parameters (train_beacon asserts those are the writer's only)
        s.rd2 = None  # READER_WIDEN_TO: the rank components added later (A2, B2), kept as tensors of their own so the old ones keep their optimizer state
        if r:
            s.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device, dtype=torch.float32) / math.sqrt(base.in_features))
            s.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))
    def forward(s, x):
        y = s.base(x); g = s.src[0].gate
        if s.r and g is not None:
            if LORA_ROWS:
                # 12-26 16:35: the low-rank path only on the beacon rows. Before, it ran on every row and was multiplied by
                # the gate; the matmul then had the shape of the whole sequence, and its rounding on the beacon rows changed
                # with the number of tokens that FOLLOW them (kv_stability.py: 0.1 % at layer 0, grown to > 100 % by layer
                # 32). With only the beacon rows the result cannot depend on what comes after the memory. Also cheaper.
                idx = g.nonzero().flatten()
                if idx.numel(): d = (x[0, idx].float() @ s.A.t()) @ s.B.t(); y = y.index_add(1, idx, d.to(y.dtype)[None])
            else: d = (x.float() @ s.A.t()) @ s.B.t(); y = y + (d * g.view(1, -1, 1)).to(y.dtype)
        if s.rd is not None and getattr(s.src[0], 'reader_on', False):
            # READER (12-27): the second LoRA, on every row that is NOT a beacon (the complement of the gate; no gate = no beacons = all
            # rows). Rows are picked by index, as with LORA_ROWS: a beacon row never gets the reader's term, not even times zero.
            # rd2 (widen_reader): the term of the added components is a second sum, so with B2 = 0 the old result comes out bit for bit
            rdf = (lambda z: (z @ s.rd[0].t()) @ s.rd[1].t()) if s.rd2 is None else (lambda z: (z @ s.rd[0].t()) @ s.rd[1].t() + (z @ s.rd2[0].t()) @ s.rd2[1].t())
            if g is None: y = y + rdf(x.float()).to(y.dtype)
            else:
                assert x.dim() == 3 and x.shape[1] == g.numel(), 'reader LoRA: this linear is not called with (1, n, in)'
                idx = (g == 0).nonzero().flatten()
                if idx.numel(): d = rdf(x[0, idx].float()); y = y.index_add(1, idx, d.to(y.dtype)[None])
        return y
def lora_rows(gate, n=None):
    """(writer rows, reader rows) as bool (n,): where LoRA4.forward applies the beacon LoRA / the reader LoRA. No gate: reader everywhere."""
    if gate is None: z = torch.zeros(n, dtype=torch.bool); return z, ~z
    w = gate != 0; return w, ~w
def enable_reader(G, r=16, targets='qkvo', r_m=None):
    """READER LoRA (12-27): a second, separate LoRA for how it thinks and speaks, on all non-beacon rows (deployment: the engine applies
    it to everything except memory cells). targets: letters q k v o = self_attn.<x>_proj; m = every other wrapped linear of the layer
    that is not inside self_attn (the MLP: mlp.gate_proj / up_proj / down_proj; self_attn.gate_proj has no letter). Every nn.Linear of
    a layer is already a LoRA4 around its NF4 linear, so the MLP needs no other mechanism than the attention projections: the term is
    added inside the linear, per row. B = 0: the model is unchanged until the first update. r_m: rank of the MLP ones (default r).
    Returns the parameters [A, B, ...]; G.reader_n = parameter counts, G.reader_names = which linears got one. G.reader_on switches it."""
    att = {c + '_proj' for c in targets if c in 'qkvo'}; G.reader = []; G.reader_n = {'attn': 0, 'mlp': 0}; G.reader_names = set()
    G.reader_mods = []   # the linears that got a reader, in the order of G.reader (pair i = G.reader[2i], G.reader[2i + 1]); for widen_reader / reader_cat
    for L in G.layers:
        for name, m in L.named_modules():
            if not isinstance(m, LoRA4): continue
            m.rd2 = None
            ina = 'self_attn' in name.split('.'); rr = (r if name.rsplit('.', 1)[-1] in att else 0) if ina else ((r_m or r) if 'm' in targets else 0)
            if not rr: m.rd = None; continue
            b = m.base; A = nn.Parameter(torch.randn(rr, b.in_features, device=b.weight.device, dtype=torch.float32) / math.sqrt(b.in_features))
            B = nn.Parameter(torch.zeros(b.out_features, rr, device=b.weight.device, dtype=torch.float32))
            m.rd = (A, B); G.reader += [A, B]; G.reader_n['attn' if ina else 'mlp'] += A.numel() + B.numel(); G.reader_names.add(name)
            m.rd_attn = ina; G.reader_mods.append(m)
    G.reader_on = True
    return G.reader
def reader_lr_factor(step, warm, ramp):
    """Late start of the reader group: 0 for the optimizer steps 1..warm (step = the reader's own count of optimizer steps, 1 = its
    first, kept across restarts), then linear over `ramp` steps: (step - warm) / ramp, 1 from step warm + ramp on."""
    if step <= warm: return 0.0
    return 1.0 if ramp <= 0 else min(1.0, (step - warm) / ramp)
# READER_WIDEN_TO (12-27): more rank for a reader that is already trained, without starting it again. The reader's term is
# (x A^T) B^T with NO factor that depends on the rank (no alpha / r), and A is drawn as randn / sqrt(in_features), also free of the
# rank: so new components (A2 random the same way, B2 = 0) add exactly zero and the old ones need no rescaling. They are separate
# tensors (LoRA4.rd2), not longer matrices: the old A / B keep their identity, and with it their Adam state; the new ones get a
# parameter group of their own. A checkpoint stores the two joined (reader_cat), so every loader sees one reader of the new rank.
def widen_reader(G, r_to=0, r_to_m=0):
    """Every reader pair below its target rank (r_to: attention projections, r_to_m: the MLP linears; 0 = leave) gets the missing
    components. Returns (new parameters [A2, B2, ...], pairs = index of each widened pair in G.reader_mods). A pair that already has
    added components is left alone (one widening per run)."""
    new, pairs = [], []
    for i, m in enumerate(G.reader_mods):
        A, B = m.rd; to = r_to if m.rd_attn else r_to_m
        if m.rd2 is not None or not to or to <= A.shape[0]: continue
        k = to - A.shape[0]
        A2 = nn.Parameter(torch.randn(k, A.shape[1], device=A.device, dtype=torch.float32) / math.sqrt(A.shape[1]))
        B2 = nn.Parameter(torch.zeros(B.shape[0], k, device=B.device, dtype=torch.float32))
        m.rd2 = (A2, B2); new += [A2, B2]; pairs.append(i)
    return new, pairs
def reader_cat(G):
    """The reader as one [A, B, ...] list in the order of G.reader, old and added components joined (A: rows, B: columns)."""
    out = []
    for m in G.reader_mods:
        A, B = m.rd; out += [A, B] if m.rd2 is None else [torch.cat([A, m.rd2[0]], 0), torch.cat([B, m.rd2[1]], 1)]
    return out
def reader_load(G, mats, split=False):
    """Copy a checkpoint's reader matrices into the built reader. split: a pair saved at a HIGHER rank than built (a checkpoint
    written after a widening, loaded by the unchanged launch script) puts its first components into the built pair and the rest into
    rd2, as they were trained. Returns (rd2 parameters, pairs) like widen_reader, or None if the matrices do not fit (nothing copied)."""
    mods = G.reader_mods
    if len(mats) != 2 * len(mods): return None
    for m, A, B in zip(mods, mats[0::2], mats[1::2]):
        r = m.rd[0].shape[0]
        if tuple(A.shape[1:]) != tuple(m.rd[0].shape[1:]) or B.shape[0] != m.rd[1].shape[0] or A.shape[0] != B.shape[1] or A.shape[0] < r or (A.shape[0] > r and not split): return None
    new, pairs = [], []
    with torch.no_grad():
        for i, (m, A, B) in enumerate(zip(mods, mats[0::2], mats[1::2])):
            r = m.rd[0].shape[0]; A = A.to(m.rd[0].device, torch.float32); B = B.to(m.rd[1].device, torch.float32)
            m.rd[0].copy_(A[:r]); m.rd[1].copy_(B[:, :r]); m.rd2 = None
            if A.shape[0] > r: m.rd2 = (nn.Parameter(A[r:].clone()), nn.Parameter(B[:, r:].clone())); new += list(m.rd2); pairs.append(i)
    return new, pairs
def widen_lr_factor(reader_step, widen_step, warm, ramp):
    """Late start of the added components: reader_lr_factor on THEIR count of optimizer steps (the reader's count minus its count
    at the widening, which the checkpoint keeps): 0 for `warm` steps, then linear over `ramp` (the reader's own ramp length)."""
    return reader_lr_factor(reader_step - widen_step, warm, ramp)
# Saved optimizer states (torch: {'state': {parameter number: Adam's values}, 'param_groups': [{'params': [numbers], ...}]}, numbers
# counted through the groups in order) when the run has other parameters than the checkpoint. torch checks the number of groups
# and their sizes on load but never a shape: moments of a wrong shape only fail at the first step.
def opt_state_grow(sd, gi, k=1):
    """The saved state as if group gi had k more parameters at its END (MERGE_KEEP: the merger's keep weights). They get no state,
    so Adam starts them fresh; every later number moves up by k."""
    cut = sd['param_groups'][gi]['params'][-1] + 1; sh = lambda i: i + k if i >= cut else i
    return {'state': {sh(i): v for i, v in sd['state'].items()},
            'param_groups': [{**g, 'params': [sh(i) for i in g['params']] + (list(range(cut, cut + k)) if j == gi else [])} for j, g in enumerate(sd['param_groups'])]}
def opt_state_fold_widen(sd, gi, pairs):
    """The saved state with the group of the added reader components (the LAST group) folded into the reader's group gi, for a
    reader that is now built at the full rank: Adam's moments of an old pair and of its added components are joined as the matrices
    are (A: rows, B: columns), the step count is the old pair's. A matrix whose two parts do not both have a state starts fresh."""
    gs = sd['param_groups']; rp, wp = gs[gi]['params'], gs[-1]['params']; st = dict(sd['state'])
    for j, i in enumerate(pairs):
        for t in (0, 1):   # 0 = A (joined along dim 0), 1 = B (dim 1)
            o = rp[2 * i + t]; so, sw = st.get(o), st.get(wp[2 * j + t])
            if so is None or sw is None or 'exp_avg' not in so or 'exp_avg' not in sw: st.pop(o, None); continue
            st[o] = {**so, **{k_: torch.cat([so[k_], sw[k_].to(so[k_].device)], t) for k_ in ('exp_avg', 'exp_avg_sq')}}
    for w in wp: st.pop(w, None)
    return {'state': st, 'param_groups': gs[:-1]}
def opt_state_fits(sd, opt):
    """May this saved state be loaded into opt: the same groups, the same number of parameters in each, moments of the parameters' shapes."""
    gs = sd['param_groups']
    if len(gs) != len(opt.param_groups) or any(len(a['params']) != len(b['params']) for a, b in zip(gs, opt.param_groups)): return False
    for a, b in zip(gs, opt.param_groups):
        for i, p in zip(a['params'], b['params']):
            st = sd['state'].get(i)
            if st is not None and 'exp_avg' in st and tuple(st['exp_avg'].shape) != tuple(p.shape): return False
    return True

# depth <= 3 exact, depth 4 one third of the questions, depth >= 5 two thirds. Which third: a fixed hash of the question text (md5 -
# python's hash() changes with every process), so a question is treated the same at every visit and after a restart; the questions
# swapped at depth 4 are among those swapped at depth 5. Never: no gist, answer readable in raw text (rawok), recap questions.
def gist_bucket(q):
    import hashlib
    return int(hashlib.md5(q.encode('utf-8')).hexdigest(), 16) % 3
def gist_by_level(depth, q, has_gist, rawok=False, recap=False):
    if rawok or recap or not has_gist or depth <= 3: return False
    return gist_bucket(q) < (1 if depth == 4 else 2)
def gist_depth(val, seg_txt, lev):
    """Merge depth of the deepest memory block that holds the row's value: lev[i] = how often segment i is merged for the questions,
    seg_txt[i] = its text. The value in no segment's text (a paraphrased answer): the deepest level of the episode."""
    hit = [l for t, l in zip(seg_txt, lev) if val and val in t]
    return max(hit) if hit else max(lev or [0])

class Glim:
    def __init__(s, hf, dev="cuda", r=0, lora_on=("q_proj", "k_proj", "v_proj", "o_proj")):
        cfg = AutoConfig.from_pretrained(hf); tc = cfg.text_config; tc._attn_implementation = "sdpa"; s.tc = tc; s.dev = dev; s.gate = None
        idx = json.load(open(f"{hf}/model.safetensors.index.json"))["weight_map"]; hs = {}
        def get(n):
            f = idx[n]
            if f not in hs: hs[f] = safe_open(f"{hf}/{f}", "pt", device="cpu")
            return hs[f].get_tensor(n)
        with torch.no_grad():
            s.emb = M.MuseGlimmerTextNormedEmbedding(tc.vocab_size, tc.hidden_size, tc.pad_token_id, tc.rms_norm_eps)
            s.emb.weight.data = get(P + "embed_tokens.weight"); s.emb = s.emb.to(dev, torch.bfloat16)
            s.rot = M.MuseGlimmerTextRotaryEmbedding(tc).to(dev)
            s.layers = []; s.lora = []
            for li in range(tc.num_hidden_layers):
                with torch.device("meta"): L = M.MuseGlimmerTextDecoderLayer(tc, li)
                pre = f"{P}layers.{li}."; sd = {k[len(pre):]: get(k).to(torch.bfloat16) for k in idx if k.startswith(pre)}
                L.load_state_dict(sd, strict=True, assign=True)
                for mod_name, mod in list(L.named_modules()):
                    for cn, ch in list(mod.named_children()):
                        if isinstance(ch, nn.Linear):
                            q = bnb.nn.Linear4bit(ch.in_features, ch.out_features, bias=ch.bias is not None, compute_dtype=torch.bfloat16, quant_type="nf4", device="cpu")
                            q.weight = bnb.nn.Params4bit(ch.weight.data.contiguous(), requires_grad=False, quant_type="nf4")
                            if ch.bias is not None: q.bias = nn.Parameter(ch.bias.data, requires_grad=False)
                            q = q.to(dev)
                            w = LoRA4(q, r if cn in lora_on else 0, s); setattr(mod, cn, w)
                            if w.r: s.lora += [w.A, w.B]
                L = L.to(dev); [p.requires_grad_(False) for n, p in L.named_parameters() if not n.endswith((".A", ".B"))]
                s.layers.append(L); del sd
                if li % 13 == 0: print("loaded layer", li, torch.cuda.memory_allocated() // 2**20, "MiB", flush=True)
            s.norm = M.MuseGlimmerRMSNorm(tc.hidden_size, eps=tc.rms_norm_eps); s.norm.load_state_dict({"weight": get(P + "norm.weight")}); s.norm = s.norm.to(dev, torch.bfloat16)
            s.W = get("lm_head.weight").to(dev, torch.bfloat16)
    def hidden(s, ids, pos, mask_full, mask_swa, gate=None, ckpt=False, kv_hook=None, cache=None, replacement=None):  # emb1
        """ids, pos: (n,) long. masks: (n, n) bool, True = may attend. gate: (n,) float, 1 on beacon tokens (LoRA on)."""
        # emb1: map sentinel rows to safe lookup ids, then overwrite AFTER text embedding normalization.
        if replacement is not None:
            rows, vectors = replacement
            rows = rows.to(device=ids.device, dtype=torch.long)
            ids = ids.index_fill(0, rows, 0)
        s.gate = gate; h = s.emb(ids[None]); p = pos[None]
        if replacement is not None:
            h[0].index_copy_(0, rows, vectors.to(h))
        if getattr(s, 'bea_emb', None) is not None and gate is not None:        # learnable beacon input vector
            h = torch.where(gate.bool()[None, :, None], s.bea_emb.to(h.dtype)[None, None, :], h)
        pe = s.rot(h, p)
        mf, ms = mask_full[None, None], mask_swa[None, None]
        for li, L in enumerate(s.layers):
            full = s.tc.layer_types[li] == "full_attention"
            f = lambda x, L=L, li=li, full=full: L(x, attention_mask=mf if full else ms, position_embeddings=pe if s.tc.layer_rope_theta[li] else None, position_ids=p, cache=cache)
            h = torch.utils.checkpoint.checkpoint(f, h, use_reentrant=False) if ckpt else f(h)
        return h[0]   # gate stays set: checkpointed layers recompute in backward
    def hidden_prefix(s, ids, pos, mask_full, mask_swa, gate, c, ckpt=False, pre=None, replacement=None):   # g34 emb1
        """PREFIX_NOGRAD (g34): the hidden states of hidden(), computed in two passes. Rows [0, c) once, WITHOUT gradient; what every
        layer's attention needs of them afterwards - their keys and values - is kept as constants (PrefixKV). Rows [c, n) with
        gradient (ckpt as in hidden), reading those constants and never recomputing a prefix row. Valid only if no row < c attends
        to a column >= c: prefix_check refuses anything else. pre = {'merge_plan', 'order'} of the prefix ALONE (prefix_state);
        G.distract / G.harvest are off in the first pass (question rows / the loss forward only). The sequence's own G.merge_plan,
        G.order, G.distract, G.harvest are put back for the second pass, and G.gate is left at the second pass's rows: checkpointed
        layers recompute in backward. Returns (n, d); rows < c carry no graph. c = 0: hidden() itself."""
        if not c: return s.hidden(ids, pos, mask_full, mask_swa, gate, ckpt=ckpt, replacement=replacement)
        # emb1: row offsets are local to each pass. RoPE positions stay global.
        left = right = None
        if replacement is not None:
            rows, vectors = replacement
            before = rows < c
            left = rows[before], vectors[before]
            right = rows[~before] - c, vectors[~before]
        prefix_check(mask_full, mask_swa, c); assert getattr(s, 'age_F', None) is None, 'PREFIX_NOGRAD has no AGE form (the forward of enable_age_bias reads no cache)'
        ks = torch.cat([torch.nonzero(mask_swa[c:, :c].any(0)).flatten(), torch.arange(c, len(ids), device=mask_swa.device)])   # the columns a sliding layer of the second pass can read: the prefix ones some later row sees, then all later ones
        kv = PrefixKV({li: ks[ks < c] for li, t in enumerate(s.tc.layer_types) if t != 'full_attention'})   # global layers keep every prefix column (merge plan / ORDER index the columns of the whole sequence)
        own = {a: getattr(s, a) for a in ('merge_plan', 'order', 'distract', 'harvest') if hasattr(s, a)}
        try:
            for a in own: setattr(s, a, (pre or {}).get(a))
            with torch.no_grad(): hp = s.hidden(ids[:c], pos[:c], mask_full[:c, :c], mask_swa[:c, :c], None if gate is None else gate[:c], cache=kv, replacement=left)  # emb1
        finally:
            for a, x in own.items(): setattr(s, a, x)
        kv.frozen = True
        hs = s.hidden(ids[c:], pos[c:], mask_full[c:], mask_swa[c:][:, ks], None if gate is None else gate[c:], ckpt=ckpt, cache=kv, replacement=right)  # emb1
        return torch.cat([hp.detach(), hs], 0)
    def logits(s, h):
        lg = (s.norm(h) @ s.W.T).float() * s.tc.output_multiplier
        return torch.tanh(lg / s.tc.final_logit_softcapping) * s.tc.final_logit_softcapping

class KV:
    """Key/value cache for generation: without it every generated token
    recomputed the whole sequence (2-3 raw segments + beacons + the ~900-token thinking prompt). The attention layers only
    call update(). sel: on the FIRST update of a layer keep only these positions (the ones a tail may attend to: sys and
    beacons) - the raw segments are needed in that pass but never again."""
    def __init__(s, k=None, v=None, sel=None): s.k = dict(k or {}); s.v = dict(v or {}); s.sel = sel
    def update(s, k, v, li, kwargs=None):
        if li in s.k:
            k = torch.cat([s.k[li], k], 2); v = torch.cat([s.v[li], v], 2); s.k[li], s.v[li] = k, v; return k, v
        s.k[li], s.v[li] = (k[:, :, s.sel], v[:, :, s.sel]) if s.sel is not None else (k, v); return k, v
    def copy(s): return KV(s.k, s.v)   # tensors are never changed in place (cat makes new ones)

# ---- g34: PREFIX_NOGRAD (12-28), first step towards "live a day, back-propagate only through the last seconds": the front part of a
# training sequence is computed once without gradient and only read by the rest (Glim.hidden_prefix). What is cut: every gradient
# path that runs through a prefix row (writer LoRA and beacon vector on its beacons, reader LoRA on its other rows, merges and
# ORDER terms that only prefix rows read, any loss term ON a prefix row). The forward values are the same. ----
class PrefixKV:   # g34
    """Keys / values of the prefix rows per layer, taken through update() - the call the attention layers make on a KV. First pass
    (frozen False): stored, detached; sel[li] = keep only these columns of layer li. Second pass (frozen True): update() returns
    [stored, new] and stores NOTHING - a checkpointed layer is run again in backward and must get the same columns, and the
    graph of the second pass must not be held here."""
    def __init__(s, sel=None): s.k, s.v, s.sel, s.frozen = {}, {}, dict(sel or {}), False
    def update(s, k, v, li, kwargs=None):
        if s.frozen: return torch.cat([s.k[li], k], 2), torch.cat([s.v[li], v], 2)
        ix = s.sel.get(li); kd, vd = k.detach(), v.detach(); s.k[li], s.v[li] = (kd, vd) if ix is None else (kd[:, :, ix], vd[:, :, ix]); return k, v
def prefix_check(mask_full, mask_swa, c):   # g34
    """Refuses a cut that is not a causal prefix: some row before c may attend to a column at or behind c (then its value would
    depend on rows that are computed later), or the cut leaves one side empty."""
    n = mask_full.shape[0]
    if not 0 < c < n: raise ValueError('PREFIX_NOGRAD: cut %d outside the sequence (1..%d)' % (c, n - 1))
    if bool(mask_full[:c, c:].any()) or bool(mask_swa[:c, c:].any()): raise ValueError('PREFIX_NOGRAD: rows before %d attend to columns behind them - not a prefix in this layout, refusing' % c)
def prefix_cut(spans, nseg, n_sys, k, nraw=0):   # g34
    """(kp, c): how many memory segments the no-gradient prefix holds and its length in tokens (the system prompt + those segments
    with their beacons). k >= 0: the first k segments; k < 0: all but the last -k. Never the newest segment that the questions
    read as MEMORY (nraw = the trailing segments they read raw, RAW_LAST_P / RAWGAP), so the writer always keeps a gradient from
    the answers. k = 0 or nothing left: the system prompt alone."""
    nm = nseg - int(nraw); kp = max(0, min(k if k >= 0 else nm + k, nm - 1))
    return kp, (spans[('raw', kp)][0] if nseg else n_sys)
def prefix_state(spans, kp, c, lev=None, src=None, times=None, dev="cpu"):   # g34
    """G.merge_plan / G.order of the prefix ALONE (c tokens: system prompt + the first kp segments), for the first pass of
    hidden_prefix: what its rows get inside the whole sequence. lev: the sequence's level table (None = no merge); src, times: as
    for order_terms (None = no ORDER). A prefix has no question rows: the question column of its level table is 0 (no merge is
    made that only later rows read), its 'now' is never read."""
    if not kp: return {'merge_plan': None, 'order': None}
    plan = merge_plan(spans, kp, c, [[lev[i][j] if j < kp else 0 for j in range(kp + 1)] for i in range(kp)], dev=dev) if lev else None
    order = order_terms(spans, kp, c, src[:kp], list(times[:kp]) + [times[kp - 1]], plan, dev=dev) if src is not None else None
    return {'merge_plan': plan, 'order': order}

@torch.no_grad()
def gen_tokens(G, sys_ids, segs, ratio, bea_id, head, n, window=2048, dev="cuda"):
    """Greedy generation after [sys][raw_1][bea_1]...[head], same masks as build(), with a key/value cache: yields up to n
    token ids, the caller stops by breaking. The memory part (sys + segments + beacons) is computed once per episode and
    reused for its other questions (G._mem); per question one pass over the head, then one position per token."""
    ids, pos, mf, ms, gate, sp = build(sys_ids, segs, ratio, bea_id, tail=list(head) + [0] * n, window=window, dev=dev)
    lo = sp[('raw', len(segs))][0]; H = len(head); N = len(ids)
    key = hash((tuple(sys_ids), tuple(tuple(x) for x in segs), tuple(ratio) if isinstance(ratio, list) else ratio, STATE['segs']))   # by content; the caller clears G._mem whenever the weights change
    if getattr(G, '_mem', (None,))[0] != key:
        idx = (mf[lo:, :lo].any(0) | ms[lo:, :lo].any(0)).nonzero().flatten(); kv = KV(sel=idx)
        G.hidden(ids[:lo], pos[:lo], mf[:lo, :lo], ms[:lo, :lo], gate[:lo], cache=kv); kv.sel = None; G._mem = (key, idx, kv)
    _, idx, mem = G._mem; kv = mem.copy(); col = torch.cat([idx, torch.arange(lo, N, device=dev)]); MF, MS = mf[lo:][:, col], ms[lo:][:, col]; m = len(idx)
    z = torch.zeros(N, device=dev)
    h = G.hidden(ids[lo:lo + H], pos[lo:lo + H], MF[:H, :m + H], MS[:H, :m + H], z[:H], cache=kv)
    for t in range(n):
        nx = int(G.logits(h[-1:])[0].argmax()); yield nx
        i = H + t
        h = G.hidden(torch.tensor([nx], device=dev), pos[lo + i:lo + i + 1], MF[i:i + 1, :m + i + 1], MS[i:i + 1, :m + i + 1], z[:1], cache=kv)

def causal_masks(n, window, dev):
    i = torch.arange(n, device=dev); d = i[:, None] - i[None, :]
    return d >= 0, (d >= 0) & (d < window)

def build(sys_ids, segs, ratio, bea_id, tail=None, window=2048, dev="cuda"):
    """One training/eval sequence: [sys][raw_1][bea_1][raw_2][bea_2]...[tail]. Rules (match deployment, 12-25):
    raw_i sees sys, raw_i (causal), and bea_<i through global layers only; bea_i sees sys, raw_i, bea_i (causal) in all layers
    and bea_<i through global layers only; tail = a last raw segment (question). Sliding layers also need distance < window.
    Returns ids, pos, mask_full, mask_swa, gate, spans {('raw',i)|('bea',i)|('tail',): (lo, hi)}."""
    ids, kind, seg, posl, spans, p = layout(sys_ids, segs, ratio, bea_id)   # kind 0 sys, 1 raw, 2 bea
    if tail is not None:
        lo = len(ids); ids += list(tail); kind += [1] * len(tail); seg += [len(segs)] * len(tail); posl += range(p, p + len(tail)); spans[('raw', len(segs))] = (lo, len(ids))
    n = len(ids); K = torch.tensor(kind, device=dev); S = torch.tensor(seg, device=dev); pos = torch.tensor(posl, device=dev)
    q, k = slice(None), None
    causal = pos[:, None] >= pos[None, :]
    sysk = (K == 0)[None, :]
    same = (S[:, None] == S[None, :]) & (K[None, :] != 0)                 # own segment (raw + its beacons)
    own_ok = same & ~((K[:, None] == 1) & (K[None, :] == 2))              # raw does not see its own segment's beacons
    oldbea = (K[None, :] == 2) & (S[None, :] < S[:, None])                 # beacons of earlier segments
    if STATE['segs']: oldbea = oldbea & (S[None, :] >= S[:, None] - STATE['segs'])   # fixed-size state: only the last M segments' beacons
    base = causal & (sysk | own_ok)
    mf = base | (causal & oldbea); mf[K == 0] = causal[K == 0] & sysk.expand(n, n)[K == 0]
    near = (pos[:, None] - pos[None, :]) < window
    ms = base & near; ms[K == 0] = (causal & near)[K == 0] & sysk.expand(n, n)[K == 0]
    gate = (K == 2).float()
    return torch.tensor(ids, device=dev), pos, mf, ms, gate, spans

def capture_kv(G):
    """Hooks on k_proj / v_proj of the global layers; returns (store dict, remove fn). store[li] = (k, v) for the last forward."""
    store, hs = {}, []
    for li, L in enumerate(G.layers):
        if G.tc.layer_types[li] != "full_attention": continue
        for nm in ("k_proj", "v_proj"):
            m = getattr(L.self_attn, nm)
            hs.append(m.register_forward_hook(lambda mod, inp, out, li=li, nm=nm: store.__setitem__((li, nm), out[0].detach().float())))
    return store, lambda: [h.remove() for h in hs]

def build_keep(sys_ids, segs, keep, tail, window=2048, dev="cuda"):
    """Baseline with no training (12-25): instead of beacons, keep[i] = positions (within segment i) of raw tokens that
    stay as memory. Later segments and the tail see those kept tokens through the global layers only, like beacons."""
    ids, K, S = list(sys_ids), [0] * len(sys_ids), [-1] * len(sys_ids); kept = [False] * len(sys_ids)
    for i, s in enumerate(segs + [tail]):
        ks = set(keep[i]) if i < len(segs) else set()
        for j, t in enumerate(s): ids.append(t); K.append(1); S.append(i); kept.append(j in ks)
    n = len(ids); Kt = torch.tensor(K, device=dev); St = torch.tensor(S, device=dev); kp = torch.tensor(kept, device=dev); pos = torch.arange(n, device=dev)
    causal = pos[:, None] >= pos[None, :]; sysk = (Kt == 0)[None, :]
    same = (St[:, None] == St[None, :]) & (Kt[None, :] != 0)
    old = kp[None, :] & (St[None, :] < St[:, None])
    near = (pos[:, None] - pos[None, :]) < window
    mf = causal & (sysk | same | old); ms = causal & (sysk | same) & near
    return torch.tensor(ids, device=dev), pos, mf, ms, None, {}


# Deployment: after each write every old beacon's K is reset to K0 + b * f(age), age = segments since it was written,
# f = log(1 + age); on NoPE global layers that adds scale * (q . b) * f(age) to the score. Training computes exactly that
# term per (reader, key) pair, so every reader (raw text, beacon writing, question) gets its own age.
import torch.nn.functional as Fn
def enable_age_bias(G):
    nG = sum(1 for t in G.tc.layer_types if t == 'full_attention'); kv = G.tc.num_key_value_heads; hd = G.layers[0].self_attn.head_dim
    G.age_b = torch.nn.Parameter(torch.zeros(nG, kv, hd, device=G.dev)); G.age_F = None; gi = 0
    for li, L in enumerate(G.layers):
        if G.tc.layer_types[li] != 'full_attention': continue
        A = L.self_attn
        def fwd(hidden_states, position_embeddings=None, attention_mask=None, cache=None, A=A, gi=gi, **kw):
            shp = (*hidden_states.shape[:-1], -1, A.head_dim)
            q = A.q_proj(hidden_states).view(shp).transpose(1, 2); k = A.k_proj(hidden_states).view(shp).transpose(1, 2); v = A.v_proj(hidden_states).view(shp).transpose(1, 2)
            q = A.qk_norm(q) * A.qk_scale_factor; k = A.qk_norm(k)
            rep = q.shape[1] // k.shape[1]; k2 = k.repeat_interleave(rep, 1); v2 = v.repeat_interleave(rep, 1)
            m = torch.zeros(attention_mask.shape, dtype=q.dtype, device=q.device).masked_fill(~attention_mask, float('-inf'))
            if G.age_F is not None:
                b = G.age_b[gi].to(q.dtype).repeat_interleave(rep, 0)                     # (H, hd)
                qb = (q * b[None, :, None, :]).sum(-1)                                  # (1, H, n)
                m = m + (A.scaling * qb[..., None] * G.age_F[None, None].to(q.dtype))
            o = Fn.scaled_dot_product_attention(q, k2, v2, attn_mask=m, scale=A.scaling)
            o = o.transpose(1, 2).reshape(*hidden_states.shape[:-1], -1).contiguous()
            o = o * torch.sigmoid(A.gate_proj(hidden_states))
            return A.o_proj(o), None
        A.forward = fwd; gi += 1
    return G.age_b

def age_matrix(spans, n, gaps=None, dev='cuda'):
    """F[i, j] = log(1 + age): i is any token of segment s2 (raw, beacon, or the tail, which build() stores as the last
    ('raw', k)), j a beacon of an earlier segment s; age = s2 - s plus random gaps[t] (extra segments before segment t,
    12-25: covers long deployments). 0 everywhere else."""
    F = torch.zeros(n, n, device=dev)
    idx = sorted({k[1] for k in spans if k[0] in ('raw', 'bea')}); vpos, acc = {}, 0
    for s in idx: acc += 1 + (gaps.get(s, 0) if gaps else 0); vpos[s] = acc
    for s in idx:
        if ('bea', s) not in spans: continue
        blo, bhi = spans[('bea', s)]
        for s2 in idx:
            if s2 <= s: continue
            f = float(torch.log1p(torch.tensor(float(vpos[s2] - vpos[s]))))
            for kk in ('raw', 'bea'):
                if (kk, s2) in spans: lo, hi = spans[(kk, s2)]; F[lo:hi, blo:bhi] = f
    return F
def load_ckpt(G, path):
    """Load LoRA, bea_emb and (if the checkpoint has one) the age bias; AGE_ZERO=1 switches the bias off (eval control).
    Eval scripts must use this so a v2b checkpoint is never scored with its age bias silently missing."""
    import os
    ck = torch.load(path, map_location=G.dev)
    with torch.no_grad():
        for p, w in zip(G.lora, ck['lora']): p.copy_(w.to(G.dev))
        G.bea_emb.copy_(ck['bea_emb'].to(G.dev))
        if ck.get('age_b') is not None:
            if not hasattr(G, 'age_b'): enable_age_bias(G)
            G.age_b.copy_(ck['age_b'].to(G.dev))
            if os.environ.get('AGE_ZERO'): G.age_b.zero_()
        if ck.get('reader'):   # trained with READER_LORA: never scored with the reader silently missing
            if not getattr(G, 'reader', None): enable_reader(G, ck.get('reader_rank', 16), ck.get('reader_targets', 'qkvo'), ck.get('reader_rank_m'))
            assert len(G.reader) == len(ck['reader']) and all(p.shape == w.shape for p, w in zip(G.reader, ck['reader'])), 'reader LoRA of the checkpoint does not fit (READER_RANK / READER_TARGETS)'
            for p, w in zip(G.reader, ck['reader']): p.copy_(w.to(G.dev))
            print('reader LoRA loaded', sum(p.numel() for p in G.reader), 'params, targets', ck.get('reader_targets', 'qkvo'), flush=True)
    print('loaded', path, 'step', ck.get('step'), 'age_b', 'none' if ck.get('age_b') is None else ('zeroed' if os.environ.get('AGE_ZERO') else 'on'), flush=True)
    return ck



# Two actions only: WRITE (a segment -> beacons at the base ratio) and MERGE (two adjacent memory tokens -> one, in the same
# layer, so nothing has to travel up a layer as in the failed relay). Level l of a segment = its beacons merged l times
# (pairs of level l-1, an odd last one is carried). A merged token stands for `count` original ones: readers add log(count)

# plus a small MLP correction that starts at zero, so training starts exactly at averaging.
# Who sees what: a reader (raw text / beacon of a later segment, or a question) sees an earlier segment i at level
# lev[i][j], j = the reader's segment (nseg = questions): the number of merge events between writing i and the reader.
# Readers inside segment i see its original beacons. Everything is built as extra key/value columns behind the n tokens.
def merge_plan(spans, nseg, n, lev, dev="cpu"):
    """lev[i][j] (i < j <= nseg). Returns None if no merge, else dict:
    ops: list of (a, b, carry) index tensors into the column array (n originals, then appended blocks in op order);
         each op appends len(a) + len(carry) columns: merged pairs first, then carried ones.
    count (n + M,), hide (n, n) bool: original beacon columns a reader must NOT see, show (n, M) bool: extra columns it sees."""
    mx = [max([lev[i][j] for j in range(i + 1, nseg + 1)] or [0]) for i in range(nseg)]
    if not any(mx): return None
    rseg = torch.full((n,), -1, dtype=torch.long)
    for i in range(nseg): lo, hi = spans[('raw', i)]; rseg[lo:hi] = i
    end = spans[('raw', nseg - 1)][1]; rseg[end:] = nseg
    count = [1] * n; ops = []; blocks = {}; nxt = n
    cur = {i: list(spans[('beaidx', i)]) for i in range(nseg)}
    for l in range(1, max(mx) + 1):
        A, B, C = [], [], []; newc = {}
        for i in range(nseg):
            if mx[i] < l: continue
            c = cur[i]; A += c[0:len(c) - 1:2]; B += c[1:len(c):2]; newc[i] = [len(c) // 2, c[-1] if len(c) % 2 else None]
        k = nxt; pa = 0
        for i in sorted(newc):   # column ids: all merged pairs of this level first (in segment order), then the carried ones
            m = newc[i][0]; newc[i].append(list(range(k + pa, k + pa + m))); pa += m
        k2 = k + pa
        for i in sorted(newc):
            cols = newc[i][2]
            if newc[i][1] is not None: C.append(newc[i][1]); cols = cols + [k2]; k2 += 1
            cur[i] = cols; blocks[(i, l)] = cols
        for a, b in zip(A, B): count.append(count[a] + count[b])
        for c in C: count.append(count[c])
        ops.append((torch.tensor(A, dtype=torch.long, device=dev), torch.tensor(B, dtype=torch.long, device=dev), torch.tensor(C, dtype=torch.long, device=dev))); nxt = k2
    M = nxt - n; hide = torch.zeros(n, n, dtype=torch.bool); show = torch.zeros(n, M, dtype=torch.bool)
    for i in range(nseg):
        for j in range(i + 1, nseg + 1):
            l = lev[i][j]
            if not l: continue
            rows = rseg == j
            hide[rows[:, None] & torch.zeros(n, dtype=torch.bool).index_fill(0, torch.tensor(spans[('beaidx', i)]), True)[None, :]] = True
            show[rows[:, None] & torch.zeros(M, dtype=torch.bool).index_fill(0, torch.tensor(blocks[(i, l)]) - n, True)[None, :]] = True
    return {'ops': ops, 'count': torch.tensor(count, dtype=torch.float32, device=dev), 'hide': hide.to(dev), 'show': show.to(dev), 'blocks': blocks, 'M': M}

class Merger(nn.Module):
    """Two memory tokens' (key, value) of one global layer -> one. Count-weighted mean + zero-initialised MLP correction."""
    def __init__(s, nG, kvh, hd, hid=256, dev="cuda", keep=False):
        super().__init__(); d = kvh * hd * 2; s.kvh, s.hd = kvh, hd
        s.W1 = nn.Parameter(torch.randn(nG, 2 * d, hid, device=dev) / math.sqrt(2 * d)); s.b1 = nn.Parameter(torch.zeros(nG, hid, device=dev))
        s.W2 = nn.Parameter(torch.zeros(nG, hid, d, device=dev))
        # MERGE_KEEP (12-27): which of the two tokens a merged one keeps more of is learned, per pair and key/value head. One score
        # vector per global layer and head (nG x kvh x 2 hd numbers, the LAST parameter of the merger), zero at the start = the
        # count-weighted mean. No bias: a term shared by the two candidates drops out of their softmax.
        s.keep = nn.Parameter(torch.zeros(nG, kvh, 2 * hd, device=dev)) if keep else None
    def keep_w(s, gi, ka, va, kb, vb, wa, wb):
        """Weight of the first token (a) of every pair, (m, kvh, 1); the second gets 1 - it. It is the softmax over the two of
        log(count) + score, score = keep[gi, head] . [k / |k|, v / |v|] * sqrt(hd) of the token's own key and value in that head
        (unit-size features: the score must not follow the raw size of the values). Written as wa / (wa + wb * exp(score_b - score_a)):
        with zero scores that is wa / (wa + wb) bit for bit. The difference is clamped (exp must not overflow in backward)."""
        nz = torch.nn.functional.normalize; f = lambda k, v: torch.cat([nz(k, dim=-1), nz(v, dim=-1)], -1) * math.sqrt(s.hd)
        d = ((f(kb, vb) - f(ka, va)) * s.keep[gi]).sum(-1, keepdim=True).clamp(-30.0, 30.0)
        wa, wb = wa.view(-1, 1, 1), wb.view(-1, 1, 1)
        return wa / (wa + wb * torch.exp(d))
    def forward(s, gi, ka, va, kb, vb, wa, wb):
        """ka, va, kb, vb: (m, kvh, hd) float32; wa, wb: (m,) counts."""
        m = ka.shape[0]; w = (wa / (wa + wb)).view(m, 1, 1)
        if s.keep is not None: w = s.keep_w(gi, ka, va, kb, vb, wa, wb)   # (m, kvh, 1): mean, key norm below and nothing else use it; counts, log(count) and the source share stay by count
        km = w * ka + (1 - w) * kb; vm = w * va + (1 - w) * vb
        x = torch.cat([ka.flatten(1), va.flatten(1), kb.flatten(1), vb.flatten(1)], 1)
        x = torch.nn.functional.normalize(x, dim=-1) * math.sqrt(x.shape[1])
        dkv = (torch.tanh(x @ s.W1[gi] + s.b1[gi]) @ s.W2[gi]).view(m, 2, s.kvh, s.hd)
        k = km + dkv[:, 0]; v = vm + dkv[:, 1]
        tn = w * ka.norm(dim=-1, keepdim=True) + (1 - w) * kb.norm(dim=-1, keepdim=True)   # keys keep the members' norm: a mean of two unit-ish keys is shorter and would lose score
        return k * tn / k.norm(dim=-1, keepdim=True).clamp_min(1e-6), v

def extend_kv(k, v, plan, merge_fn):
    """k, v: (n, kvh, hd) float32 of one layer. Appends the plan's merged columns level by level. merge_fn(ka, va, kb, vb, wa, wb)."""
    cnt = plan['count']
    for a, b, c in plan['ops']:
        mk, mv = merge_fn(k[a], v[a], k[b], v[b], cnt[a], cnt[b]) if len(a) else (k[:0], v[:0])
        k = torch.cat([k, mk, k[c]], 0); v = torch.cat([v, mv, v[c]], 0)
    return k, v

def ext_mask(mask_full, plan):
    """bool (n, n) -> float (n, n + M): hidden originals removed, merged columns added, + log(count) on every visible column."""
    vis = torch.cat([mask_full & ~plan['hide'], plan['show']], 1)
    m = torch.zeros(vis.shape, dtype=torch.float32, device=vis.device).masked_fill(~vis, float('-inf'))
    return m + torch.log(plan['count'])[None, :]

def enable_mem_attn(G):
    """Global layers get ONE forward for MERGE, ORDER and DISTRACT: it reads G.merge_plan, G.order, G.distract and G.harvest
    (all None = the layer's own forward)."""
    if getattr(G, '_mem_attn', False): return
    G._mem_attn = True; G.merge_plan = getattr(G, 'merge_plan', None); G.order = None; G.distract = None; G.harvest = None; gi = 0
    for li, L in enumerate(G.layers):
        if G.tc.layer_types[li] != 'full_attention': continue
        A = L.self_attn; orig = A.forward
        def fwd(hidden_states, position_embeddings=None, attention_mask=None, cache=None, A=A, gi=gi, orig=orig, li_=li, **kw):   # g34: li_
            P = G.merge_plan; O = G.order; D = G.distract; Hv = G.harvest; pk = isinstance(cache, PrefixKV); c0 = 0   # g34: c0 = prefix rows that are columns only (second pass of hidden_prefix)
            if P is None and O is None and D is None and Hv is None and not pk: return orig(hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask, cache=cache, **kw)   # g34: a PrefixKV never goes to the layer's own forward here, so both passes hand over the keys at the same stage
            shp = (*hidden_states.shape[:-1], -1, A.head_dim)
            q = A.q_proj(hidden_states).view(shp).transpose(1, 2); k = A.k_proj(hidden_states).view(shp).transpose(1, 2); v = A.v_proj(hidden_states).view(shp).transpose(1, 2)
            q = A.qk_norm(q) * A.qk_scale_factor; k = A.qk_norm(k)
            if pk: k, v = cache.update(k, v, li_); c0 = k.shape[2] - q.shape[2]   # g34: K0 / V of the prefix columns in front (first pass: stored, c0 = 0). From here on k, v have the columns of the whole sequence, q the rows from c0 on
            if Hv is not None:   # DISTRACT pool: K0 (after qk_norm, before merge and ORDER) and V of the real columns, or only of Hv['idx']
                ix = Hv.get('idx'); kd_, vd_ = k.detach()[0], v.detach()[0]; Hv[gi] = (kd_, vd_) if ix is None else (kd_[:, ix], vd_[:, ix])   # detach BEFORE indexing: an index on the live tensor adds a graph node, and the checkpointed layer then saves a different number of tensors in forward (harvest on) and recomputation (harvest off) -> CheckpointError (12-27, run_mg8 first try)
            if P is not None:
                ke, ve = extend_kv(k[0].transpose(0, 1).float(), v[0].transpose(0, 1).float(), P, lambda *a: G.merger(gi, *a))
                k = ke.transpose(0, 1)[None].to(q.dtype); v = ve.transpose(0, 1)[None].to(q.dtype)
            rep = q.shape[1] // k.shape[1]; k2 = k.repeat_interleave(rep, 1); v2 = v.repeat_interleave(rep, 1)
            if P is not None: m = ext_mask(attention_mask[0, 0], P if not c0 else {**P, 'hide': P['hide'][c0:], 'show': P['show'][c0:]}).to(q.dtype)[None, None]   # g34: the plan's rows from c0 on
            else: m = torch.zeros(attention_mask.shape, dtype=q.dtype, device=q.device).masked_fill(~attention_mask, float('-inf'))
            if D is not None:
                # DISTRACT: D extra memory columns (memory of other episodes) that ONLY the question rows read. They are never
                # appended to k / v / m: the question group's attention call gets them behind its own columns (cols = n + M + D
                # exists only inside that call), every other row runs exactly as without them. + log(count) on a distractor
                # column as on a merged one; with ORDER its key gets the question group's terms: K0 + age_b * age + src vector.
                dk = D['k'][gi].to(k.dtype); dv = D['v'][gi].to(v.dtype).repeat_interleave(rep, 0)[None]; dm = torch.log(D['count']).to(q.dtype)
                if O is not None: dk = dk + (G.age_b[gi][:, None, :] * D['age'][None, :, None] + ((1 - D['src'])[:, None, None] * G.src_b[gi, 0] + D['src'][:, None, None] * G.src_b[gi, 1]).transpose(0, 1)).to(k.dtype)
                dk = dk.repeat_interleave(rep, 0)[None]
                qatt = lambda rows, kg: Fn.scaled_dot_product_attention(q[:, :, rows], torch.cat([kg, dk], 2), torch.cat([v2, dv], 2), attn_mask=torch.cat([m[:, :, rows], dm.expand(1, 1, len(rows), -1)], 3), scale=A.scaling)
            if O is not None:
                # ORDER: score += scaling * (q . age_b) * log(1 + hours) + scaling * (q . src vector) for readers of a later segment.
                # Done in KEY space, one attention call per reader group (rows of one segment / the question share their ages): the
                # group's keys are K + age_b * age + src vector, exactly the deployed form. (12-27: the first version added a
                # per-head (H, n, cols) term to the mask, 2.5 GB per layer, out of memory in training.)
                pc = O['src'].clamp(min=0); has = (O['src'] >= 0).to(k.dtype)
                sv = (((1 - pc) * has)[:, None, None] * G.src_b[gi, 0] + (pc * has)[:, None, None] * G.src_b[gi, 1]).transpose(0, 1)   # (kvh, cols, hd)
                o = None; parts = []
                for g_, rows in enumerate(O['rows']):
                    if c0: rows = rows[rows >= c0] - c0   # g34: only the rows of this pass, counted from its first row
                    if not len(rows): continue
                    add = G.age_b[gi][:, None, :] * O['gage'][g_][None, :, None] + sv * O['gon'][g_][None, :, None]
                    kg = (k[0] + add.to(k.dtype)).repeat_interleave(rep, 0)[None]
                    parts.append((rows, qatt(rows, kg) if (D is not None and g_ == len(O['rows']) - 1) else Fn.scaled_dot_product_attention(q[:, :, rows], kg, v2, attn_mask=m[:, :, rows], scale=A.scaling)))
                o = torch.cat([x for _, x in parts], 2)[:, :, torch.argsort(torch.cat([r for r, _ in parts]))]
            elif D is not None and D['q0'] - c0 < q.shape[2]:   # no ORDER: two calls, the rows before the questions as they are, the question rows with the distractors   # g34: - c0
                q0 = D['q0'] - c0; o = torch.cat([Fn.scaled_dot_product_attention(q[:, :, :q0], k2, v2, attn_mask=m[:, :, :q0], scale=A.scaling), qatt(torch.arange(q0, q.shape[2], device=q.device), k2)], 2)   # g34: - c0
            else: o = Fn.scaled_dot_product_attention(q, k2, v2, attn_mask=m, scale=A.scaling)
            o = o.transpose(1, 2).reshape(*hidden_states.shape[:-1], -1).contiguous()
            o = o * torch.sigmoid(A.gate_proj(hidden_states))
            return A.o_proj(o), None
        A.forward = fwd; gi += 1
def enable_merge(G, hid=256, keep=False):
    """Global layers get a forward that reads G.merge_plan (None = the layer's own forward). Returns the merger's parameters.
    keep: MERGE_KEEP, the learned keep weights (see Merger)."""
    nG = sum(1 for t in G.tc.layer_types if t == 'full_attention'); kvh = G.tc.num_key_value_heads; hd = G.layers[0].self_attn.head_dim
    G.merger = Merger(nG, kvh, hd, hid, G.dev, keep=keep); G.merge_plan = None; enable_mem_attn(G)
    return list(G.merger.parameters())

# ---- ORDER: when and who (12-27: engine run memduo2 read both values of a changed fact and could not tell which was newer / who

# Two learned vectors per global layer in key space, zero at the start: age_b (how old) and src_b (0 = heard from the user,
# 1 = said by itself). A reader of a LATER segment gets, on a memory column,
#   score += scaling * (q . age_b) * log(1 + hours) + scaling * (q . ((1 - p) * src_b[0] + p * src_b[1]))
# hours = reader's time - end time of the column's segment (>= 0), p = share of "said" among the tokens the column stands for
# (0 / 1 before a merge). Readers inside the column's own segment get no term: the deployed writer reads its own beacons from the
# cache as they are. Deployment form on these NoPE layers: the stored key becomes K0 + age_b * log(1 + hours) + src vector.
def enable_order(G):
    nG = sum(1 for t in G.tc.layer_types if t == 'full_attention'); kvh = G.tc.num_key_value_heads; hd = G.layers[0].self_attn.head_dim
    G.age_b = torch.nn.Parameter(torch.zeros(nG, kvh, hd, device=G.dev)); G.src_b = torch.nn.Parameter(torch.zeros(nG, 2, kvh, hd, device=G.dev)); enable_mem_attn(G)
    return [G.age_b, G.src_b]
def src_roles(ids, h_user, h_asst, start=0):
    """Per token: 0 = inside a user message (heard), 1 = inside its own message (said). A role starts at the LAST token of its
    header; before the first header the role is `start` (text without headers, e.g. an encyclopedia segment: heard)."""
    out, r = [], start; hs = ((list(h_user), 0), (list(h_asst), 1))
    for t in range(len(ids)):
        for h, x in hs:
            if t + 1 >= len(h) and list(ids[t + 1 - len(h):t + 1]) == h: r = x
        out.append(r)
    return out
def beacon_src(seg_ids, rawidx, beaidx, h_user, h_asst, start=0):
    """0 / 1 per beacon of one segment: the role of the last message header seen at or before the beacon."""
    roles = src_roles(seg_ids, h_user, h_asst, start); out = []; c = 0
    for b in beaidx:
        while c < len(rawidx) and rawidx[c] < b: c += 1
        out.append(roles[c - 1] if c else start)
    return out
_TS = re.compile(r'^\[(?:(\d{4})-(\d\d)-(\d\d) )?(\d\d):(\d\d)[^\]]*\] ')
def seg_times(e, spans, qj=0):
    """Hours (from the first line) of the end of every segment and of the question: [end_0, ..., end_last, now], or None if the
    episode has no times. spans: (first line, last line) per segment. Uses e['t'] / e['qt'] (gen_ts.py, seconds) if there, else
    the stamps in the text (assemble_life.py: full stamp on a new day, [HH:MM] after 5 minutes, unstamped lines keep the last time)."""
    if not spans: return None
    if e.get('t') and e.get('qt'): t = e['t']; return [(t[b] - t[0]) / 3600 for a, b in spans] + [max(e['qt'][min(qj, len(e['qt']) - 1)], t[spans[-1][1]]) / 3600 - t[0] / 3600]
    day, cur, ts = None, None, []
    def rd(l, day, cur):
        m = _TS.match(l)
        if not m: return day, cur
        if m.group(1): day = datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3))).toordinal()
        return day, (None if day is None else day * 24 + int(m.group(4)) + int(m.group(5)) / 60)
    for l in e['lines']:
        day, cur = rd(l, day, cur)
        if cur is None: return None
        ts.append(cur)
    now = cur
    for r in e.get('qa') or []:
        d2, c2 = rd(r[0], day, None)
        if c2 is not None: now = c2; break
    return [ts[b] - ts[0] for a, b in spans] + [max(now, ts[spans[-1][1]]) - ts[0]]
def order_times(ns, rng=None, seg_h=(0.05, 12.0), gap=720.0, eval_gap=0.0):
    """Times for an episode without any: rng given (training) = every segment lasts log-uniform seg_h hours and the question comes
    after a pause of 0..gap hours (log-uniform in 1 + hours), so months of running are covered; no rng (eval) = fixed middle values."""
    acc, out = 0.0, []
    for _ in range(ns): acc += math.exp(rng.uniform(math.log(seg_h[0]), math.log(seg_h[1]))) if rng else math.sqrt(seg_h[0] * seg_h[1]); out.append(acc)
    return out + [acc + ((math.exp(rng.random() * math.log(1 + gap)) - 1) if rng else eval_gap)]
def order_terms(spans, nseg, n, src, times, plan=None, dev="cpu", dense=False):
    """G.order for one sequence of build() / build_tails() (everything behind the last segment reads as the question).
    src[i]: beacon_src of segment i; times: [end of segment 0, ..., now] in hours; plan: the merge plan of the same sequence.
    Returns age (n, cols) = log(1 + hours) where a reader of a later segment meets a memory column, else 0; on (n, cols) bool: the
    same cells; src (cols,) = p, -1 on non-memory columns. cols = n + the plan's merged columns: a merged column keeps the
    segment (so the end time) of its members and the count-weighted mean of their p."""
    rseg = torch.full((n,), -1, dtype=torch.long); cseg = rseg.clone(); p = torch.full((n,), -1.0); end = 0
    for i in range(nseg):
        for kk in ('raw', 'bea'): lo, hi = spans[(kk, i)]; rseg[lo:hi] = i; end = max(end, hi)
        bi = torch.tensor(spans[('beaidx', i)], dtype=torch.long); cseg[bi] = i; p[bi] = torch.tensor(src[i], dtype=torch.float32)
    rseg[end:] = nseg
    if plan is not None:
        cnt = plan['count'].cpu()
        for a, b, c in plan['ops']:
            a, b, c = a.cpu(), b.cpu(), c.cpu()
            p = torch.cat([p, (cnt[a] * p[a] + cnt[b] * p[b]) / (cnt[a] + cnt[b]), p[c]]); cseg = torch.cat([cseg, cseg[a], cseg[c]])
    rseg, cseg = rseg.to(dev), cseg.to(dev); vp = torch.tensor([float(x) for x in times], dtype=torch.float32, device=dev)
    # reader groups (what the forward uses): group g = the rows of segment g, the last group = the question; rows before any segment join group 0
    gs = torch.arange(nseg + 1, device=dev); gon = (cseg[None, :] >= 0) & (gs[:, None] > cseg[None, :])
    gage = (vp[gs][:, None] - vp[cseg.clamp(min=0)][None, :]).clamp_(min=0).log1p_().mul_(gon)
    out = {'src': p.to(dev), 'gage': gage, 'gon': gon.float(), 'rows': [torch.nonzero(rseg.clamp(min=0) == g_)[:, 0] for g_ in range(nseg + 1)]}
    if dense:   # (n, cols) matrices for the tests
        on = (cseg[None, :] >= 0) & (rseg[:, None] > cseg[None, :])
        out['age'] = (vp[rseg.clamp(min=0)][:, None] - vp[cseg.clamp(min=0)][None, :]).clamp_(min=0).log1p_().mul_(on); out['on'] = on
    return out

# ---- DISTRACT (12-27: answering from memory fell from 0.69 to 0.41 as the memory grew to deployment size, without any merge; in
# training the questions only ever read the 1-3 segments of their own episode). The questions of a training sequence also read
# memory blocks of OTHER episodes. No extra forward: the training forward stashes K0 / V of its beacon columns (G.harvest), one
# block per segment goes to a FIFO pool on the CPU (float16, detached copies); per sequence some blocks are drawn, a third of them
# pseudo-merged (pairs averaged, counts add up), all older than the episode, and put on the GPU as G.distract (see the forward).
# A block must not carry this episode's answers, so it is skipped when (coordinator 12-27):
#   1 same episode by CONTENT (life-log episodes are in the data twice): key = life_id / teacher_id / hash of the first 3 lines
#   2 it shares a (question, answer) pair with the episode (same fact about the same person), or it has the question of one of
#     the episode's 'never' rows (it would answer what must be refused here)
#   3 the episode has a change / changep / past / back row and the block has ANY of the episode's questions (an older statement
#     about the same thing would be a legitimate earlier value). Without such rows, same question + other answer stays allowed.
# Same value or same kind of fact about another person stays in on purpose: those are the hardest distractors.
_DSTAMP = re.compile(r'^\[[^\]]*\] '); _DQA = ('tq', 'change', 'changep', 'past'); _DHARD = ('change', 'changep', 'past', 'back')
def distract_meta(e, ep=None):
    """What the pool keeps of an episode besides its K / V, and what the current episode is compared with (see the rules above)."""
    nq = lambda q_: _DSTAMP.sub('', q_).strip().rstrip('?').strip(); rows = [r for r in (e.get('qa') or []) if len(r) > 2]
    key = ('life', e['life_id']) if e.get('life_id') is not None else (('teacher', e['teacher_id']) if e.get('teacher_id') is not None else ('lines', hash('\n'.join(e.get('lines', [])[:3]))))
    return {'key': key, 'ep': ep, 'cat': e.get('src') or e.get('psrc'), 'qa': {(nq(r[0]), r[1].rstrip('.')) for r in rows if r[2] in _DQA}, 'qs': {nq(r[0]) for r in rows if r[2] in _DQA},
            'never': {nq(r[0]) for r in rows if r[2] == 'never'}, 'qall': {nq(r[0]) for r in rows if r[2] in _DQA + ('back',)}, 'hard': any(r[2] in _DHARD for r in rows)}
def distract_ok(b, cur):
    """May pool block b be a distractor for the episode with meta cur?"""
    if b['key'] == cur['key'] or (b['ep'] is not None and b['ep'] == cur['ep']): return False
    if (b['qa'] & cur['qa']) or (cur['never'] & b['qs']): return False
    return not (cur['hard'] and (b['qs'] & cur['qall']))
def distract_pick(pool, curs, n, rng, max_tok=0):
    """n blocks without repeats (fewer if the pool has fewer allowed ones): about half with the first episode's 'cat' if there are
    any, the rest from all allowed. curs: metas of the episodes in play (eval: the asked one and the one whose memory is read).
    max_tok > 0: stop before the blocks' tokens ('nb', before any pseudo-merge) pass it."""
    cand = [b for b in pool if all(distract_ok(b, c) for c in curs)] if n > 0 else []
    same = [b for b in cand if curs[0]['cat'] is not None and b['cat'] == curs[0]['cat']]; pick = rng.sample(same, min(len(same), n // 2))
    got = {id(b) for b in pick}; rest = [b for b in cand if id(b) not in got]; pick = pick + rng.sample(rest, min(len(rest), n - len(pick)))
    if max_tok:
        out, t = [], 0
        for b in pick:
            if t + b['nb'] > max_tok: break
            out.append(b); t += b['nb']
        pick = out
    return pick
def distract_pmerge(k, v, cnt, src):
    """One pseudo-merge of a block: k, v (nG, kvh, nb, hd) float32, cnt (nb,), src (nb,) or None. Adjacent pairs -> their
    count-weighted mean (the plain mean while the counts are equal), counts add, an odd last token stays as it is."""
    m = k.shape[2] // 2
    if not m: return k, v, cnt, src
    wa, wb = cnt[0:2 * m:2], cnt[1:2 * m:2]; w = (wa / (wa + wb)).view(1, 1, m, 1); odd = k.shape[2] % 2
    mg = lambda x: torch.cat([w * x[:, :, 0:2 * m:2] + (1 - w) * x[:, :, 1:2 * m:2]] + ([x[:, :, -1:]] if odd else []), 2)
    return mg(k), mg(v), torch.cat([wa + wb, cnt[-1:]] if odd else [wa + wb]), (None if src is None else torch.cat([(wa * src[0:2 * m:2] + wb * src[1:2 * m:2]) / (wa + wb)] + ([src[-1:]] if odd else [])))
def distract_build(blocks, rng, now_h, order, q0, dev="cpu", dtype=torch.float32):
    """G.distract from pool blocks ({'k', 'v': (nG, kvh, nb, hd) float16 on the CPU, 'src': 0/1 per token or None}). Per block:
    with probability 1/3 pseudo-merged 1..4 times; age = now_h (the span of the episode's own memory at the question) plus
    0.5..720 h (log-uniform), so it is older than everything of the episode. order False: no 'age' / 'src' (keys used as stored).
    q0 = first question row. Returns {'k': [per global layer (kvh, D, hd)], 'v': same, 'count', 'age', 'src': (D,), 'q0', 'n'}."""
    ks, vs, cn, ag, sr = [], [], [], [], []
    for b in blocks:
        k, v = b['k'], b['v']; c = torch.ones(k.shape[2]); s = torch.tensor(b['src'], dtype=torch.float32) if (order and b['src'] is not None) else None
        assert s is not None or not order, 'ORDER needs the source of every pool block'
        if rng.random() < 1 / 3:
            k, v = k.float(), v.float()
            for _ in range(rng.randint(1, 4)): k, v, c, s = distract_pmerge(k, v, c, s)
            k, v = k.to(b['k'].dtype), v.to(b['v'].dtype)
        h = now_h + math.exp(rng.uniform(math.log(0.5), math.log(720.0)))
        ks.append(k); vs.append(v); cn.append(c); ag.append(torch.full((len(c),), math.log1p(h))); sr.append(s)
    return {'k': [torch.cat([x[g_] for x in ks], 1).to(dev, dtype) for g_ in range(ks[0].shape[0])], 'v': [torch.cat([x[g_] for x in vs], 1).to(dev, dtype) for g_ in range(vs[0].shape[0])],
            'count': torch.cat(cn).to(dev), 'age': torch.cat(ag).to(dev) if order else None, 'src': torch.cat(sr).to(dev) if order else None, 'q0': q0, 'n': len(blocks)}

# ---- DATA_DIR (12-27): training goes on while new data shards arrive. Episodes are drawn by CLASS: every class has a share of the
# draws, a small class is capped so that none of its episodes repeats too often, a new class comes in gradually. Plain python (no
# torch) from here on: what train_beacon does with it is in its own DATA_DIR comment. ----
import random, hashlib, sys, glob
def class_of(e, shard=None):
    """Class of an episode: its own 'cls' field; else the shard's file name up to the first '.' (tool_calls.0001.jsonl ->
    tool_calls); else (shard None = the positional training file) 'base'."""
    c = e.get('cls') if isinstance(e, dict) else None
    if c: return str(c)
    return 'base' if shard is None else os.path.basename(shard).split('.', 1)[0]
def class_targets(n, shares=None):
    """Target share of every class that has episodes (n: {class: episodes}); they sum to 1. No CLASS_SHARES: n_c / N, which is
    uniform over the episodes as before. With it: a listed class gets its number, the classes not listed share what the WHOLE list
    leaves (1 - its sum) equally; the share of a listed class without episodes is then spread over the present ones in proportion."""
    cs = sorted(c for c in n if n[c] > 0); N = sum(n[c] for c in cs)
    if not cs: return {}
    if not shares: return {c: n[c] / N for c in cs}
    free = [c for c in cs if c not in shares]; left = max(0.0, 1.0 - sum(max(0.0, float(v)) for v in shares.values()))
    t = {c: (max(0.0, float(shares[c])) if c in shares else left / len(free)) for c in cs}; tot = sum(t.values())
    return {c: t[c] / tot for c in cs} if tot > 0 else {c: n[c] / N for c in cs}
def class_caps(n, cap_repeat=2, cap_window=1000, per_step=1):
    """Largest share at which an episode of the class is drawn at most cap_repeat times, in expectation, within cap_window
    optimizer steps of per_step episodes each: share x window x per_step / n <= cap_repeat."""
    return {c: n[c] * cap_repeat / (cap_window * per_step) for c in n if n[c] > 0}
def fill_shares(tgt, cap):
    """Shares = targets, none above its cap; what the capped classes give up goes to the others in proportion to their targets
    (which can push one of them over its own cap: repeated until none is). Returns (shares summing to 1, over). over = the caps
    together leave less than 1 (too little data for CAP_REPEAT, or the uncapped classes have target 0): something has to be drawn,
    so the shares are scaled up in proportion and the cap is NOT kept - the caller prints it."""
    eff = dict(tgt); capped = set()
    while True:
        new = {c for c in eff if c not in capped and eff[c] > cap[c]}
        if not new: break
        capped |= new
        for c in new: eff[c] = cap[c]
        rest = [c for c in eff if c not in capped]; s = sum(tgt[c] for c in rest); free = 1.0 - sum(cap[c] for c in capped)
        if not rest or s <= 0: break
        for c in rest: eff[c] = tgt[c] * free / s
    tot = sum(eff.values()); over = tot < 1.0 - 1e-9
    if over: eff = {c: v / tot for c, v in eff.items()} if tot > 0 else {c: 1.0 / len(eff) for c in eff}
    return eff, over
def ramp_factor(step, first, ramp):
    """How far a class first seen at step `first` has come in: 0 at that step, linear to 1 at first + ramp. first None (the classes
    of the positional file) or ramp <= 0: 1."""
    if first is None or ramp <= 0: return 1.0
    return min(1.0, max(0.0, (step - first) / ramp))
def class_shares(n, shares=None, step=0, first=None, cap_repeat=2, cap_window=1000, per_step=1, ramp=200):
    """Everything about the classes at one step. n: {class: episodes}, shares: CLASS_SHARES or None, first: {class: step first seen
    or None} (a class missing there is not ramped). Returns {'target', 'cap', 'eff' = effective share once fully in, 'ramp' = factor,
    'now' = the shares to draw with, 'over', 'over_now'}. now: a class in its ramp is held at factor x eff (and never above its
    cap), and what it does not take yet goes to the classes that are not at a limit, in proportion to their targets."""
    tgt = class_targets(n, shares); cap = class_caps(n, cap_repeat, cap_window, per_step); eff, over = fill_shares(tgt, cap)
    f = {c: ramp_factor(step, (first or {}).get(c), ramp) for c in tgt}
    # the limit of a class in its ramp is factor x eff; the others keep their own cap as the limit, so they can take what it leaves
    now, over_now = fill_shares(tgt, {c: (min(cap[c], f[c] * eff[c]) if f[c] < 1.0 else cap[c]) for c in tgt}) if any(v < 1.0 for v in f.values()) else (dict(eff), over)
    return {'target': tgt, 'cap': cap, 'eff': eff, 'ramp': f, 'now': now, 'over': over, 'over_now': over_now}
def pool_drop_plan(n, eff, max_n):
    """MAX_POOL_EPISODES: {class: how many episodes to drop} so that max_n stay. Taken from the classes whose part of the pool is
    furthest above their effective share: a class keeps min(n_c, (eff_c + L) x max_n), with the one level L at which max_n are left
    (so the largest excess n_c / N - eff_c is cut first, and all cut classes end at the same excess)."""
    N = sum(n.values())
    if not max_n or N <= max_n: return {}
    keep = lambda L: {c: min(n[c], max(0, int((eff.get(c, 0.0) + L) * max_n))) for c in n}
    lo, hi = -1.0, 1.0   # keep(-1) is empty; keep(1) holds at least max_n
    for _ in range(60):
        mid = (lo + hi) / 2
        if sum(keep(mid).values()) >= max_n: hi = mid
        else: lo = mid
    k = keep(hi); extra = sum(k.values()) - max_n
    while extra > 0:   # whole episodes: the last few, one at a time from the class with the largest excess
        c = max((c for c in sorted(k) if k[c] > 0), key=lambda c: k[c] / max_n - eff.get(c, 0.0)); k[c] -= 1; extra -= 1
    return {c: n[c] - k[c] for c in n if n[c] > k[c]}
def deep_size(o):
    """Rough bytes of a parsed episode in memory: the object and everything inside it (shared strings counted each time)."""
    z = sys.getsizeof(o)
    if isinstance(o, dict): return z + sum(deep_size(k) + deep_size(v) for k, v in o.items())
    if isinstance(o, (list, tuple)): return z + sum(deep_size(x) for x in o)
    return z
def pool_bytes(eps, sample=64):
    """Estimated bytes of a list of episodes: the mean deep_size of up to `sample` evenly spaced ones x their number."""
    if not eps: return 0
    pick = eps[::max(1, len(eps) // sample)][:sample]
    return int(sum(deep_size(e) for e in pick) / len(pick) * len(eps))
def rss_gib():
    """Resident memory of this process in GiB (-1 if /proc does not say): what counts against the account's limit."""
    try: return int(next(l for l in open('/proc/self/status') if l.startswith('VmRSS')).split()[1]) / 2 ** 20
    except Exception: return -1.0
def scan_shards(d, done, pend):
    """One look at DATA_DIR/*.jsonl. done: {file name: bytes of it already loaded}, pend: {file name: size at the last look}
    (updated here). Returns [(path, name, start, end)] for every file with bytes not loaded yet whose size is the SAME as at the
    last look (a file that is still being written is left until it stands still), in name order. A file that grew after it was
    loaded gives only its new part (start = the bytes loaded); a file that shrank (replaced by something else) is left alone."""
    out = []
    for p in sorted(glob.glob(os.path.join(d, '*.jsonl'))):
        try: z = os.path.getsize(p)
        except OSError: continue
        nm = os.path.basename(p); had = done.get(nm, 0)
        if z <= had: pend.pop(nm, None); continue
        if pend.get(nm) == z: out.append((p, nm, had, z))
        else: pend[nm] = z
    return out
def read_shard(path, start, end):
    """The episodes in bytes [start, end) of a jsonl file. Returns (episodes, bytes loaded up to, bad lines). A last line without
    a line break that does not parse is not counted as loaded (it may still be completed); other lines that do not parse are bad."""
    with open(path, 'rb') as f: f.seek(start); buf = f.read(end - start)
    parts = buf.split(b'\n'); last = parts.pop(); eps, bad, used = [], 0, 0
    def one(ln):
        e = json.loads(ln.decode('utf-8'))
        if not isinstance(e, dict): raise ValueError('not an episode')
        return e
    for ln in parts:
        used += len(ln) + 1
        if not ln.strip(): continue
        try: eps.append(one(ln))
        except Exception: bad += 1
    if last.strip():
        try: eps.append(one(last)); used += len(last)
        except Exception: pass
    else: used += len(last)
    return eps, start + used, bad
class ClassSampler:
    """Draws episode numbers class by class. Which class: one random number against the shares given to draw() (classes in name
    order). Inside a class: one shuffled pass after another, as the plain episode order of train_beacon (every episode of the class
    before any repeats); new episodes join the pass in progress. Everything comes from `seed` and the calls made, so the same
    seed and the same arrivals give the same draws; a class's order depends only on its own arrivals and draws."""
    def __init__(s, seed=0): s.seed = seed; s.rng = random.Random(seed); s.items = {}; s.order = {}; s.crng = {}
    def _r(s, c):
        if c not in s.crng: s.crng[c] = random.Random(int(hashlib.md5(('%d|%s' % (s.seed, c)).encode('utf-8')).hexdigest()[:15], 16))   # md5: python's hash() changes with every process
        return s.crng[c]
    def add(s, c, ids):
        ids = list(ids)
        if not ids: return
        s.items.setdefault(c, []).extend(ids); o = s.order.setdefault(c, []); o.extend(ids); s._r(c).shuffle(o)
    def remove(s, c, ids):
        gone = set(ids); s.items[c] = [i for i in s.items.get(c, []) if i not in gone]; s.order[c] = [i for i in s.order.get(c, []) if i not in gone]
    def counts(s): return {c: len(v) for c, v in s.items.items() if v}
    def draw(s, shares):
        """(class, episode number). A class with share 0 or without episodes is never drawn; no usable share at all: by episode count."""
        cs = [c for c in sorted(shares) if shares[c] > 0 and s.items.get(c)]; w = [shares[c] for c in cs]
        if not cs: cs = sorted(c for c in s.items if s.items[c]); w = [len(s.items[c]) for c in cs]
        x = s.rng.random() * sum(w); c = cs[-1]
        for c_, w_ in zip(cs, w):
            x -= w_
            if x < 0: c = c_; break
        o = s.order[c]
        if not o: o.extend(s.items[c]); s._r(c).shuffle(o)
        return c, o.pop()

# ---- MOMENTS (12-28, moment_format.md): "moment" episodes = one heard line of an engine run with the thought and
# the speech a teacher wrote for it. The tokens are laid out as the engine (code/duo_rt31.cpp) feeds them; line numbers of that file:
#   trunk message  = tok(header) + tok(body, no special tokens) + tok("<|eot|>"), three separate tokenisations (commit(), 232-234)
#     heard line   header "<|start|>user<|message|>" (1072), the line as it came, NO time stamp


#     its speech   header "<|start|>assistant to=user<|message|>" (876, 1054, 1112)

#   SPEAK branch   = trunk + tok(private prompt + "<|start|>assistant to=user<|message|>") as ONE string (876, 898-902, 986); the first-line
#                    conclusion is committed to the trunk and the speak tail re-placed behind it (1035-1037, 990-993)
#   private prompt = "<|start|>system<|message|>" + text + "<|eot|>" (919 / 898); a message ends with <|eot|> (875, 1140)
# The two prompt texts come from branch_prompts.txt (sections ### THINK / ### SPEAK). Plain python: enc = the tokenizer function.
# g32 (12-28; the engine's line numbers above are those before g32, see duo_rt31.cpp.bak_g32): (A) the committed thought is cut at the
# first line break only, plus the engine's run-on guard (g32_runon) - moment_commit. (C) time stamps, engine STAMP_RULE=1: an episode
# with e['stamped'] carries them as data - a user entry's 'stamp' ("[..] ", put in front of its text) and e['think_now'] (the full

import re as _mre
MO_H_USER, MO_H_SELF, MO_H_SAY = '<|start|>user<|message|>', '<|start|>assistant to=self<|message|>', '<|start|>assistant to=user<|message|>'
MO_SYS, MO_EOT, MO_PRE = '<|start|>system<|message|>', '<|eot|>', 'Conclusion: '
MO_KINDS = ('mthink', 'mspeak')   # row kinds of a moment episode; no other code path knows them
def ts_prompts(path):
    """(THINK text, SPEAK text) of branch_prompts.txt: a section starts at a line '### NAME...' and runs to the next '### ' line or
    the end; its text is everything between, without the line breaks at its two ends (nothing else is changed)."""
    sec, cur = {}, None
    for l in open(path, encoding='utf-8').read().split('\n'):
        if l.startswith('### '):
            m = _mre.match(r'### ([A-Za-z]+)', l); cur = m.group(1).upper() if m else None
            if cur: sec[cur] = []
        elif cur: sec[cur].append(l)
    out = {k: '\n'.join(v).strip('\r\n') for k, v in sec.items()}
    assert out.get('THINK') and out.get('SPEAK'), 'no ### THINK / ### SPEAK section in ' + path
    return out['THINK'], out['SPEAK']
_MO_RUNON = _mre.compile(r'(?<=[.!?]) ?(?:Check|Revision:)')   # English equivalent of g32_runon
def _mo_words(s): return [c for c in s if (ord(c) < 0x80 and c.isalnum()) or 0x3400 <= ord(c) <= 0x9FFF]   # the engine's word_chars (77-85)
def moment_commit(think, said=None):
    """Return the first usable conclusion, trimming run-on checks and revisions.
    Skip silence, tiny fragments and corrections without a recent matching quote.
    Stateful duplicate checks and retry limits belong to the engine."""
    body = think[len(MO_PRE):] if think.startswith(MO_PRE) else think
    m = _MO_RUNON.search(body); cut = [i for i in (body.find('\n'), m.start() if m else -1) if i >= 0]   # g32
    th = body[:min(cut)] if cut else body
    th = th.rstrip(' ')
    if not th or '[Silent]' in th or len(_mo_words(th)) < 2: return None
    if th.startswith('[Correction]'):
        a, b = th.find('<'), th.find('>'); q = th[a + 1:b] if (a >= 0 and b > a) else ''
        if not q or not any(q in h for h in (said or [])[-6:]): return None
    return th
_MO_DAY = _mre.compile(r'Day (\d+)')
def moment_prep(e):
    """A moment episode gets what the ordinary code paths read: e['lines'] = the earlier user lines (text only, as the engine's trunk
    has no stamps), e['qa'] = []. Times for ORDER / AGE from the day stamps (the logs have no clock): the lines of one day are spread
    evenly over 08:00-23:00, the heard line is at noon of its day or at the last earlier line, whichever is later. Idempotent."""
    et = e.get('earlier_turns') or []; e['lines'] = [x['user'] for x in et]; e.setdefault('qa', [])
    d = [_MO_DAY.search(x.get('t') or '') for x in et]; dn = _MO_DAY.search(e.get('now') or '')
    if et and all(d) and dn and 't' not in e:
        d = [int(m.group(1)) for m in d]; cnt = {}; seen = {}; t = []
        for x in d: cnt[x] = cnt.get(x, 0) + 1
        for x in d: j = seen.get(x, 0); seen[x] = j + 1; t.append(x * 86400.0 + 8 * 3600 + 15 * 3600 * j / cnt[x])
        e['t'] = t; e['qt'] = [max(int(dn.group(1)) * 86400.0 + 12 * 3600, t[-1])]
    return e
def moment_filter(eps, on):
    """Episodes of a loaded file / shard for the training pool. on (MOMENTS=1): the moment episodes are prepared (moment_prep); off:
    they are left out, every other episode stays the same object in the same order. Returns (episodes, moments left out)."""
    if on: return [moment_prep(x) if x.get('moment') else x for x in eps], 0
    keep = [x for x in eps if not x.get('moment')]; return keep, len(eps) - len(keep)
def _mo_msg(enc, header, body): return enc(header) + enc(body) + enc(MO_EOT)
# g32 (C): stamps. _mo_u = a user entry's text as it is in the engine's trunk; _mo_lines = the earlier user lines of an episode
_MO_WD = ('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'); _MO_MARK = _mre.compile(r'\(Day .*\)', _mre.S)
def _mo_u(e, x): return ((x.get('stamp') or '') + x['user']) if e.get('stamped') else x['user']
def _mo_lines(e):
    et = e.get('earlier_turns') or []
    if e.get('stamped'): return [_mo_u(e, x) for x in et]
    return e['lines'] if 'lines' in e else [x['user'] for x in et]
def moment_stamp_fill(e, ts, tz):
    """Writes the stamps of one moment as the engine gives them with STAMP_RULE=1 (duo_rt31.cpp stamp_for; format of gen_ts.py).
    ts = the time (unix seconds) of every user line in order: earlier_turns, the user entries of history_turns, the heard line;
    tz = hours east of UTC, one number or one per line. Full stamp "[YYYY-MM-DD HH:MM +HH:MM Www]" on the first line, on a new
    local day, on a new timezone; "[HH:MM]" when >= 300 s have passed since the last stamp; none otherwise; a day-marker line
    "(Day N...)" gets none and leaves the state alone. Sets x['stamp'] = stamp + ' ' on the entries that get one, e['think_now'] =
    the full stamp of the heard line's time, e['stamped'] = 1. Deterministic. The state starts at the first line the episode has:
    if earlier lines were dropped from the episode, the stamps differ from those of the run. A line whose text already starts
    with a stamp needs no call: set e['stamped'] and e['think_now'] only."""
    import datetime as _D
    own = list(e.get('earlier_turns') or []) + [x for x in (e.get('history_turns') or []) if 'user' in x] + [e['line']]
    tzs = list(tz) if isinstance(tz, (list, tuple)) else [tz] * len(own); assert len(ts) == len(own) == len(tzs), 'one time per user line'
    loc = lambda t, z: _D.datetime(1970, 1, 1) + _D.timedelta(seconds=int(t) + round(z * 3600))
    def full(t, z):
        l = loc(t, z); m = round(abs(z) * 60); return '[%s %s%02d:%02d %s]' % (l.strftime('%Y-%m-%d %H:%M'), '+' if z >= 0 else '-', m // 60, m % 60, _MO_WD[l.weekday()])
    last = None
    for x, t, z in zip(own, ts, tzs):
        x.pop('stamp', None)
        if _MO_MARK.fullmatch(x['user']): continue
        day = loc(t, z).date()
        if last is None or day != last[1] or z != last[2]: st = full(t, z)
        elif int(t) - last[0] >= 300: st = loc(t, z).strftime('[%H:%M]')
        else: st = ''
        if st: x['stamp'] = st + ' '; last = (int(t), day, z)
    e['stamped'] = 1; e['think_now'] = full(ts[-1], tzs[-1]); return e
def moment_parts(e, P):
    """Token ids of the pieces of one moment. P = {'enc', 'think', 'speak', 'now'}: tokenizer function, the two private prompt texts,
    now = put 'current time <now>' at the end of the THINK prompt (the engine does not: off). Returns {'trunk': history + heard line,
    'think_head', 'think_tgt', 'speak_pre': the committed thought as a to=self message ([] if none), 'speak_head', 'speak_tgt'};
    the three speak entries are None for an overheard moment. e['commit'] (a list of texts) overrides the committed thought.
    g32: with e['stamped'] the user lines carry their 'stamp' and the THINK prompt ends with 'current time ' + e['think_now'] (P['now'] not needed)."""
    enc = P['enc']; H = {'user': MO_H_USER, 'self': MO_H_SELF, 'said': MO_H_SAY}; trunk = []; hist = e.get('history_turns') or []
    for x in hist:
        k = next(k_ for k_ in ('user', 'self', 'said') if k_ in x); trunk += _mo_msg(enc, H[k], _mo_u(e, x) if k == 'user' else x[k])   # g32
    trunk += _mo_msg(enc, MO_H_USER, _mo_u(e, e['line']))   # g32
    th = e['think']; assert th.startswith(MO_PRE), 'a moment thought must start with ' + MO_PRE
    tn = e['think_now'] if (e.get('stamped') and e.get('think_now')) else (e['now'] if (P.get('now') and e.get('now')) else '')   # g32: a stamped episode has the engine's time line
    tp = MO_SYS + P['think'] + (('Current time: ' + tn) if tn else '') + MO_EOT
    out = {'trunk': trunk, 'think_head': enc(tp + MO_H_SELF) + enc(MO_PRE), 'think_tgt': enc(th[len(MO_PRE):]) + enc(MO_EOT), 'speak_pre': None, 'speak_head': None, 'speak_tgt': None}
    if not e.get('overheard'):
        c = e['commit'] if 'commit' in e else moment_commit(th, [x['said'] for x in hist if 'said' in x])
        notes = list(c) if isinstance(c, (list, tuple)) else ([c] if c else [])
        out['speak_pre'] = sum((_mo_msg(enc, MO_H_SELF, n_) for n_ in notes), [])
        out['speak_head'] = enc(MO_SYS + P['speak'] + MO_EOT + MO_H_SAY); out['speak_tgt'] = enc(e['say']) + enc(MO_EOT)
    return out
def moment_rows(e, P, segments_fn):
    """The training rows of one moment. segments_fn(lines, spans) = train_beacon's segments(): the earlier lines in 2048-token
    segments. All segments but the last are full and go to the writer as memory; the lines of the last one stay raw text in front
    of the trunk. Returns {'segs': memory segments, 'spans': their (first line, last line), 'fill': [raw remainder + trunk] = the
    prefix both rows read, 'rows': [(kind, ids, targets)]: 'mthink' always, 'mspeak' unless overheard; targets are -100 except on
    the teacher's text and its end token}."""
    p = moment_parts(e, P); lines = _mo_lines(e)   # g32
    spans = []; segs = segments_fn(lines, spans) if lines else []
    rem = sum((_mo_msg(P['enc'], MO_H_USER, l) for l in lines[spans[-1][0]:]), []) if segs else []
    rows = [('mthink', p['think_head'] + p['think_tgt'], [-100] * len(p['think_head']) + p['think_tgt'])]
    if p['speak_head'] is not None:
        h = p['speak_pre'] + p['speak_head']; rows.append(('mspeak', h + p['speak_tgt'], [-100] * len(h) + p['speak_tgt']))
    return {'segs': segs[:-1], 'spans': spans[:-1], 'fill': [rem + p['trunk']], 'rows': rows}
def moment_ids(e, which, P, sys_ids):
    """The full input of one branch at the point where it starts to generate, memory left as raw text: system prompt + every earlier
    line + trunk + the branch's own part. which: 'think' (ends with the prefilled conclusion prefix), 'speak' (the committed thought, the speak
    prompt, the speech header), 'speak0' (the same without the committed thought: the engine starts speech before the thought's
    first line unless the heard line is a question, 1109-1113). None for the speak forms of an overheard moment. Nothing is drawn."""
    p = moment_parts(e, P); lines = _mo_lines(e)   # g32
    pre = list(sys_ids) + sum((_mo_msg(P['enc'], MO_H_USER, l) for l in lines), []) + p['trunk']
    if which == 'think': return pre + p['think_head']
    assert which in ('speak', 'speak0'), which
    if p['speak_head'] is None: return None
    return pre + (p['speak_pre'] if which == 'speak' else []) + p['speak_head']
def moment_from_events(events, k):
    """A moment episode for the k-th heard line (from 1) of an engine run, built from its events.jsonl rows (dicts with 'kind' and
    'text'), so that a dump of that same run can be compared: the trunk holds what the engine committed, in its order - heard,
    thought / retrieval (to=self notes), said, and a speech cut off by a new line (speak_stopped with text, committed with ...,
    1057-1068). e['commit'] = the notes committed after the k-th heard line and before its first spoken piece. None if the run
    has fewer heard lines. think / say are empty placeholders (only the inputs are compared). g32: a run with STAMP_RULE=1 logs the
    stamp it put in front of a heard line (field 'stamp') and the think prompt's time (event think_now); they are carried over
    (e['stamped'], entry 'stamp', e['think_now'] = the first think_now behind the k-th heard line)."""
    hist, n, line, notes = [], 0, None, []; lst, now, stamped = '', None, False
    for ev in events:
        kd, tx = ev.get('kind'), ev.get('text', '')
        if line is None:
            if kd == 'heard':
                n += 1; stamped = stamped or 'stamp' in ev
                if n == k: line = tx; lst = ev.get('stamp') or ''
                else: hist.append({'t': '', 'user': tx, **({'stamp': ev['stamp']} if ev.get('stamp') else {})})
            elif kd in ('thought', 'retrieval'): hist.append({'t': '', 'self': tx})
            elif kd == 'said': hist.append({'t': '', 'said': tx})
            elif kd == 'speak_stopped' and tx: hist.append({'t': '', 'said': tx + '...'})
        elif kd in ('heard', 'say_tok', 'said', 'speak_stopped'): break
        elif kd in ('thought', 'retrieval'): notes.append(tx)
        elif kd == 'think_now' and now is None: now = tx
    if line is None: return None
    e = {'moment': 1, 'id': 'events:%d' % k, 'earlier_turns': [], 'history_turns': hist, 'line': {'t': '', 'user': line}, 'now': '', 'think': MO_PRE, 'say': '', 'overheard': False, 'commit': notes, 'lines': [], 'qa': []}
    if stamped or now is not None:   # g32
        e['stamped'] = 1; e['think_now'] = now or ''
        if lst: e['line']['stamp'] = lst
    return e
