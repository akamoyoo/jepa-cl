# In the original runs these model-facing strings were Chinese; they are translated here, so this file documents the architecture and is not byte-compatible with the trained adapters.
# English markers and regular expressions approximate the original text rules.
"""Evaluate free generation from merged memory. The memory of an episode is written segment by segment with the key/value cache,
every segment's beacons are then merged g times with the LEARNED merger of the checkpoint (a merged token is kept `count`
times = attention score + log count), and it answers a few held questions by greedy generation, seeing sys + that memory.
Same situation as the eval lines EVALm<g> of the training script, but it writes the answer itself.
usage: python gen_merged.py hf ckpt held.jsonl   env: LEVELS=0,2,3 NTQ=8 NNEV=4 NH=16"""
import json, math, os, random, re, sys, torch
torch.cuda.set_per_process_memory_fraction(float(os.environ.get('MEMFRAC', '0.24')))
from transformers import AutoTokenizer
from beacon_lib import Glim, build, layout, KV, load_ckpt, Merger, beacon_src, src_roles, seg_times, order_times
from judge import lenient_ok
import re

REFUSE_RE = re.compile(r'No (?:record|matching (?:entry|record)|prior (?:mention|entry)|relevant text)', re.I)
UNSURE_RE = re.compile(r'Uncertain|Unclear|Unknown detail|^Approximate:', re.I)
hf, ckpt, heldf = sys.argv[1:4]; RATIO = 4; BEA = 200009; SEG = 2048; WINDOW = 2048
LEVELS = [int(x) for x in os.environ.get('LEVELS', '0,2,3').split(',')]; NTQ = int(os.environ.get('NTQ', 8)); NNEV = int(os.environ.get('NNEV', 4)); NH = int(os.environ.get('NH', 16))
tok = AutoTokenizer.from_pretrained(hf); enc = lambda s: tok(s, add_special_tokens=False)['input_ids']
G = Glim(hf, r=int(os.environ.get('RANK', 64))); dev = G.dev
with torch.no_grad(): G.bea_emb = torch.nn.Parameter(G.emb(torch.tensor([[BEA]], device=dev))[0, 0].float().clone())
ck = torch.load(ckpt, map_location='cpu'); ck.pop('opt', None)   # on the CPU first: the optimizer state (1 GB) must not go to the GPU of the small slot
with torch.no_grad():
    for p_, w_ in zip(G.lora, ck['lora']): p_.copy_(w_.to(dev))
    G.bea_emb.copy_(ck['bea_emb'].to(dev))
print('loaded', ckpt, 'step', ck.get('step'), flush=True)
GL = [li for li, t in enumerate(G.tc.layer_types) if t == 'full_attention']; NL = len(G.layers); GI = {li: i for i, li in enumerate(GL)}
merger = Merger(len(GL), G.tc.num_key_value_heads, G.layers[0].self_attn.head_dim, int(os.environ.get('MERGE_HID', 256)), dev); merger.load_state_dict(ck['merger']); print('merger loaded', flush=True)
# ORDER (12-27: engine run memduo2 read both values of a changed fact and could not tell which was newer / who said it). A checkpoint
# trained with ORDER=1 has age_b and src_b; on the global layers (no positions) its two score terms are the same as moving the
# stored key: K' = K0 + age_b * log(1 + hours) + (1 - p) * src_b[0] + p * src_b[1]. Blocks keep K0 (merges work on K0) and p per
# token; K' is made for each reader from the block's age at that moment (apply_order). Without src_b nothing changes.
ORD = ck.get('src_b') is not None and ck.get('age_b') is not None
if ORD: age_b = ck['age_b'].float().to(dev); src_b = ck['src_b'].float().to(dev); print('order terms loaded', flush=True)
def apply_order(blk, src, hours):
    """blk {layer: (K0, V)} of one segment, src = p per token, hours since the segment ended -> the K/V a reader gets (K' on the global layers)."""
    if not ORD: return blk
    p = torch.tensor(src, dtype=torch.float32, device=dev)[:, None, None]; f = math.log1p(max(0.0, hours)); out = dict(blk)
    for li in GL:
        k, v = blk[li]; d = age_b[GI[li]] * f + (1 - p) * src_b[GI[li], 0] + p * src_b[GI[li], 1]   # (tokens, kv heads, head_dim); not renormalised
        out[li] = ((k.float() + d.transpose(0, 1)[None].to(k.device)).to(k.dtype), v)
    return out
def merge_src(src, cnt): m = len(cnt) // 2; return [(cnt[2 * i] * src[2 * i] + cnt[2 * i + 1] * src[2 * i + 1]) / (cnt[2 * i] + cnt[2 * i + 1]) for i in range(m)] + ([src[-1]] if len(cnt) % 2 else [])
SYS = "<|begin_of_text|><|start|>system<|message|><system prompt omitted><|eot|>"

# engine's private speak prompt between the question and the speech header.
if os.environ.get('SYS_FILE'): SYS = open(os.environ['SYS_FILE'], encoding='utf-8').read().rstrip('\n')
SPK = enc(open(os.environ['SPEAK_FILE'], encoding='utf-8').read().rstrip('\n')) if os.environ.get('SPEAK_FILE') else []
# THINK_FILE: answer behind the engine's think prefix (first line of the thought) instead of the speech header
THK = enc(open(os.environ['THINK_FILE'], encoding='utf-8').read() + '<|start|>assistant to=self<|message|>Conclusion: ') if os.environ.get('THINK_FILE') else []
sys_ids = enc(SYS); U = lambda l: enc('<|start|>user<|message|>' + l + '<|eot|>'); AS = enc('<|start|>assistant to=user<|message|>'); EOT = enc('<|eot|>'); EOM = enc('<|eom|>')[0]; n0 = len(sys_ids)
HU = enc('<|start|>user<|message|>')

def segments(lines, replies=None, spans=None):
    out, cur, first = [], [], 0
    for i, l in enumerate(lines):
        t = U(l)
        if replies and i < len(replies) and replies[i]: t = t + AS + enc(replies[i]) + EOT
        if cur and len(cur) + len(t) > SEG:
            out.append(cur); cur = []
            if spans is not None: spans.append((first, i - 1))
            first = i
        cur += t
    if cur:
        out.append(cur)
        if spans is not None: spans.append((first, len(lines) - 1))
    return out

@torch.no_grad()
def sys_kv():
    kv = KV(); i = torch.arange(n0, device=dev); c = i[:, None] >= i[None, :]
    G.hidden(torch.tensor(sys_ids, device=dev), i, c, c, torch.zeros(n0, device=dev), cache=kv); return kv
def cat_state(base, st):
    if st is None: return base.copy()
    return KV({li: torch.cat([base.k[li], st[li][0]], 2) for li in range(NL)}, {li: torch.cat([base.v[li], st[li][1]], 2) for li in range(NL)})
def nslots(st): return 0 if st is None else st[0][0].shape[2]
def cat2(a, b): return b if a is None else {li: (torch.cat([a[li][0], b[li][0]], 2), torch.cat([a[li][1], b[li][1]], 2)) for li in range(NL)}

@torch.no_grad()
def write_segment(base, st, seg, off, role=0):
    ids, kind, sg, pos, sp, p = layout(sys_ids, [seg], RATIO, BEA)
    write_segment.src = [float(x) for x in beacon_src(seg, [x - n0 for x in sp[('rawidx', 0)]], [x - n0 for x in sp[('beaidx', 0)]], HU, AS, role)]   # who spoke, per beacon
    write_segment.role = src_roles(seg, HU, AS, role)[-1] if len(seg) else role   # a segment cut inside a message: the next one starts in this role
    _, _, mf, ms, gate, _ = build(sys_ids, [seg], RATIO, BEA, window=WINDOW, dev=dev)
    L = len(ids) - n0; S = nslots(st); pos_new = torch.tensor(pos[n0:], device=dev) + off
    near_sys = (pos_new[:, None] - torch.arange(n0, device=dev)[None, :]) < WINDOW
    MF = torch.cat([mf[n0:, :n0], torch.ones(L, S, dtype=torch.bool, device=dev), mf[n0:, n0:]], 1)
    MS = torch.cat([ms[n0:, :n0] & near_sys, torch.zeros(L, S, dtype=torch.bool, device=dev), ms[n0:, n0:]], 1)
    kv = cat_state(base, st)
    G.hidden(torch.tensor(ids[n0:], device=dev), pos_new, MF, MS, gate[n0:], cache=kv)
    b = torch.tensor(sp[('beaidx', 0)], device=dev) + S
    return {li: (kv.k[li][:, :, b], kv.v[li][:, :, b]) for li in range(NL)}

@torch.no_grad()
def merge_once(blk, cnt, src=None):
    """One merge of a segment's block: consecutive pairs -> one (learned merger in the global layers, plain weighted mean in
    the others, whose memory columns no reader sees), an odd last one is carried. blk holds K0 (never apply_order's K').
    With src (p per token) the merged p (count-weighted mean) is returned as a third value."""
    if src is not None: return merge_once(blk, cnt) + (merge_src(src, cnt),)
    S = len(cnt); m = S // 2; a = torch.arange(0, 2 * m, 2, device=dev); b = a + 1; w = torch.tensor(cnt, device=dev, dtype=torch.float32); out = {}
    for li in range(NL):
        k, v = blk[li]; K = k[0].transpose(0, 1).float(); V = v[0].transpose(0, 1).float()
        if li in GI: mk, mv = merger(GI[li], K[a], V[a], K[b], V[b], w[a], w[b])
        else: ww = (w[a] / (w[a] + w[b])).view(-1, 1, 1); mk = ww * K[a] + (1 - ww) * K[b]; mv = ww * V[a] + (1 - ww) * V[b]
        if S % 2: mk = torch.cat([mk, K[-1:]], 0); mv = torch.cat([mv, V[-1:]], 0)
        out[li] = (mk.transpose(0, 1)[None].to(k.dtype), mv.transpose(0, 1)[None].to(v.dtype))
    return out, [cnt[2 * i] + cnt[2 * i + 1] for i in range(m)] + ([cnt[-1]] if S % 2 else [])
def expand(blk, cnt):
    idx = torch.tensor([i for i, c in enumerate(cnt) for _ in range(c)], device=dev)
    return {li: (blk[li][0][:, :, idx], blk[li][1][:, :, idx]) for li in range(NL)}

@torch.no_grad()
def memory(base, segs, g, times=None):
    """times (ORDER): hours of the end of every segment and of the question (seg_times); None = the fixed values of the training eval."""
    st, off, blocks, srcs = None, 0, [], []
    if times is None or len(times) != len(segs) + 1: times = order_times(len(segs))
    for n_, s in enumerate(segs):
        if ORD:   # the writer of segment n_ reads every older block at its age then
            st = None
            for i_, b_ in enumerate(blocks): st = cat2(st, apply_order(b_, srcs[i_], times[n_] - times[i_]))
        new = write_segment(base, st, s, off); off += len(s); blocks.append(new); srcs.append(write_segment.src); st = cat2(st, new)   # written with the earlier segments unmerged
    out = None; cols = 0
    for i_, blk in enumerate(blocks):
        cnt = [1] * nslots(blk); src = srcs[i_]
        for _ in range(g): blk, cnt, src = merge_once(blk, cnt, src)
        cols += len(cnt); out = cat2(out, expand(apply_order(blk, src, times[-1] - times[i_]), cnt))
    return out, cols

@torch.no_grad()
def generate(base, st, head, p0, n=int(os.environ.get('GEN_N', 40))):
    kv = cat_state(base, st); S = nslots(st); m = n0 + S
    def step(ids_, start):
        T = len(ids_); tot = start + T; pos = torch.arange(p0 + start, p0 + tot, device=dev); i = torch.arange(start, tot, device=dev); j = torch.arange(tot, device=dev)
        c = i[:, None] >= j[None, :]
        MF = torch.cat([torch.ones(T, m, dtype=torch.bool, device=dev), c], 1)
        MS = torch.cat([(pos[:, None] - torch.arange(n0, device=dev)[None, :]) < WINDOW, torch.zeros(T, S, dtype=torch.bool, device=dev), c & ((i[:, None] - j[None, :]) < WINDOW)], 1)
        return G.hidden(torch.tensor(ids_, device=dev), pos, MF, MS, torch.zeros(T, device=dev), cache=kv)
    h = step(list(head), 0); out = []
    lp0 = torch.log_softmax(G.logits(h[-1:])[0].float(), -1); t0 = torch.topk(lp0, 20); generate.top = [[int(i_), round(float(v_), 4)] for v_, i_ in zip(t0.values, t0.indices)]
    for t in range(n):
        nx = int(G.logits(h[-1:])[0].argmax())
        if nx in EOT or nx == EOM: break
        out.append(nx); h = step([nx], len(head) + t)
    return tok.decode(out).strip()

DUMP = os.environ.get('DUMP')   # stage 3, step 1 (12-27): save the memory it reads (global layers only, counts already expanded into repeated
# tokens) so that the llama.cpp engine can inject it and answer the same questions. File ep<i>_g<g>.kv: int32 n, int32 n_layers(13),
# int32 row(256), int32 raw_tokens; then per global layer K [n, 256] float16 (KV heads x head_dim, after qk_norm), then per layer V.
def dump_mem(i, g, st, raw):
    import numpy as np; os.makedirs(DUMP, exist_ok=True); n = nslots(st)
    with open(f'{DUMP}/ep{i}_g{g}.kv', 'wb') as f:
        f.write(np.array([n, len(GL), st[GL[0]][0].shape[1] * st[GL[0]][0].shape[3], raw], dtype=np.int32).tobytes())
        for w in (0, 1):
            for li in GL: f.write(st[li][w][0].transpose(0, 1).reshape(n, -1).to(torch.float16).cpu().numpy().tobytes())
held = [json.loads(l) for l in open(heldf, encoding='utf-8')][:NH]; rng = random.Random(7)
rows = [(i, j, r) for i, e in enumerate(held) for j, r in enumerate(e['qa']) if r[2] in ('tq', 'never')]; rng.shuffle(rows)
seen = set(); uniq = [x for x in rows if not (x[2][0] in seen or seen.add(x[2][0]))]
pick = sorted([x for x in uniq if x[2][2] == 'tq'][:NTQ] + [x for x in uniq if x[2][2] == 'never'][:NNEV], key=lambda x: x[:2])
base = sys_kv(); step = ck.get('step')
if DUMP:   # the system prompt's own K/V (plain tokens, no LoRA): lets inject_test compare PyTorch and llama.cpp numbers on identical input
    import numpy as np; os.makedirs(DUMP, exist_ok=True)
    with open(f'{DUMP}/sys.kv', 'wb') as f:
        f.write(np.array([n0, len(GL), 256, 0], dtype=np.int32).tobytes())
        for w in (base.k, base.v):
            for li in GL: f.write(w[li][0].transpose(0, 1).reshape(n0, -1).to(torch.float16).cpu().numpy().tobytes())
    open(f'{DUMP}/sys.txt', 'w').write(' '.join(map(str, sys_ids)))
    if os.environ.get('DUMP_SYS_ONLY'): sys.exit(0)
for g in LEVELS:
    ok = {'tq': 0, 'never': 0}; n = {'tq': 0, 'never': 0}; wr = 0; last = None; cols = []; un = 0
    for i, j, row in pick:
        e = held[i]; sp_e = []; segs = segments(e['lines'], e.get('replies'), sp_e)
        if last != i: st, c_ = memory(base, segs, g, seg_times(e, sp_e)); last = i; cols.append(c_)
        if DUMP and not os.path.exists(f'{DUMP}/ep{i}_g{g}.kv'): dump_mem(i, g, st, sum(len(s_) for s_ in segs))
        gen = generate(base, st, (U(row[0]) + THK) if THK else (U(row[0]) + SPK + AS), n0 + sum(len(s) for s in segs)).split('\n')[0]; k = row[2]; ref = bool(REFUSE_RE.search(gen))
        good = ref if k == 'never' else (lenient_ok(row[1], gen) and not ref and not UNSURE_RE.search(gen)); ok[k] += good; n[k] += 1; wr += (k == 'tq' and ref)
        un += (k == 'tq' and not ref and bool(UNSURE_RE.search(gen)))
        if DUMP: open(f'{DUMP}/rows.jsonl', 'a').write(json.dumps({'ep': i, 'merges': g, 'kind': k, 'q': row[0], 'gold': row[1], 'gen': gen, 'head_ids': U(row[0]) + AS, 'sys_ids': sys_ids, 'top': generate.top}, ensure_ascii=False) + '\n')
        print('GENROW', json.dumps({'step': step, 'merges': g, 'kind': k, 'src': e.get('psrc'), 'ok': bool(good), 'q': row[0], 'gold': row[1], 'gen': gen}, ensure_ascii=False), flush=True)
    print('GENM', json.dumps({'step': step, 'merges': g, 'ratio': RATIO * 2 ** g, 'slots_per_episode': round(sum(cols) / max(1, len(cols))), 'answered_right': f"{ok['tq']}/{n['tq']}", 'refused_right': f"{ok['never']}/{n['never']}", 'refused_but_had_answer': wr, 'said_unsure': un, 'answered_wrong': n['tq'] - ok['tq'] - wr - un}), flush=True)
