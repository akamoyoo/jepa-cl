"""Memory side process for the engine (stage 3, minimal version, 12-27). PyTorch writes and merges, the llama.cpp engine only reads.
Protocol (directory MEM): the engine drops seg_<n>.ids (token ids of one segment of about 2048 tokens that left the context
window, text file) and this process answers with state_<n>.kv = the updated blocks after that segment, ready to inject:
  int32 n, int32 13, int32 256, int32 raw_tokens_so_far; K [13][n][256] f16 (HF layout, the engine permutes), V [13][n][256] f16
(counts already expanded into repeated tokens = attention + log count), and state_<n>.json (blocks: segment, level, tokens, count).
State = one block per segment. Tier rule: every level holds at most
CAP * 2^level blocks by default. When a level overflows its oldest block is merged once (pairs of neighbours, learned merger) and moves one level up;
past MAXLEV the block is dropped (the raw text stays in the engine's archive for retrieval). Size is bounded by about
CAP * 512 * (MAXLEV + 1) logical slots before count expansion.
A later segment is written while reading the current (merged) state, as in training (merge events between segments).
usage: python mem_side.py hf ckpt MEM   env: CAP=2 MAXLEV=6 MEMFRAC=0.24 ; stops when MEM/STOP exists.
The functions (write_segment, merge_once, expand, cat2, sys_kv) are those of gen_merged.py: its source up to the DUMP line is run here."""
import json, os, sys, time
hf, ckpt, MEM = sys.argv[1:4]; CAP = int(os.environ.get('CAP', 2)); MAXLEV = int(os.environ.get('MAXLEV', 6))
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get('GM', 'gen_merged.py'))).read().split("DUMP = os.environ.get('DUMP')")[0]
sys.argv = [sys.argv[0], hf, ckpt, '/dev/null']; exec(src)
import numpy as np
GEOM = os.environ.get('GEOM', '1') != '0'
WSEE = int(os.environ.get('WSEE', 2))   # the writer reads only the newest WSEE blocks of the state: in training it saw at most the 2 earlier
# segments of its episode, and with the whole state (counts expanded into repeated tokens, 512 per live block) the write ran out of the
# 19 GB slot at the 7th segment (12-27 05:55). Bounded memory, same situation as training.
base = sys_kv(); blocks = []; raw = 0; n = 0; role = 0   # blocks: oldest first; each {'seg', 'lev', 'kv', 'cnt', 'src', 't'}
# ORDER (checkpoint with age_b / src_b, see gen_merged.py): a block keeps K0, who spoke per token ('src') and the wall-clock time its
# segment was handed over ('t', seconds: file seg_<n>.t if the engine wrote one, else the time it is read here). Every reader gets
# K' = apply_order(K0, src, hours since 't'). The engine holds K' of the moment a block was sent, so a block is sent again when its
# round(4 * log(1 + hours)) has changed ('qage'), checked at every new segment.
open(f'{MEM}/sys.txt', 'w').write(' '.join(map(str, sys_ids))); open(f'{MEM}/READY', 'w').write('1'); print('ready', flush=True)

# TIME_SCALE (test harness): a stream that stands for 7 days is fed in about 80 minutes; with TIME_SCALE=126 the block ages read as days.
TSC = float(os.environ.get('TIME_SCALE', 1)); T_START = time.time()
def wall(t): return T_START + (t - T_START) * TSC
def state(bl=None, now=None):
    st = None
    for b in (blocks if bl is None else bl): st = cat2(st, expand(apply_order(b['kv'], b['src'], ((wall(time.time()) if now is None else now) - b['t']) / 3600), b['cnt']))
    return st
def merge_g(blk, cnt, src=None):
    """merge_once for a block that holds only the global layers on the CPU (old blocks): pairs of neighbours through the learned merger."""
    if src is not None: return merge_g(blk, cnt) + (merge_src(src, cnt),)
    S = len(cnt); m = S // 2; a = torch.arange(0, 2 * m, 2, device=dev); bb = a + 1; w = torch.tensor(cnt, device=dev, dtype=torch.float32); out = {}
    with torch.no_grad():
        for li in GL:
            k, v = blk[li]; K = k[0].transpose(0, 1).float().to(dev); V = v[0].transpose(0, 1).float().to(dev)
            mk, mv = merger(GI[li], K[a], V[a], K[bb], V[bb], w[a], w[bb])
            if S % 2: mk = torch.cat([mk, K[-1:]], 0); mv = torch.cat([mv, V[-1:]], 0)
            out[li] = (mk.transpose(0, 1)[None].to(k.dtype).cpu(), mv.transpose(0, 1)[None].to(v.dtype).cpu())
    return out, [cnt[2 * i] + cnt[2 * i + 1] for i in range(m)] + ([cnt[-1]] if S % 2 else [])
def strip_old():
    """Blocks the writer no longer reads keep only the 13 global layers, on the CPU: a state of 70k memory tokens (about 1 GB) would
    not fit next to the model in the 20 GB slot with all 52 layers on the GPU."""
    for b in blocks[:-WSEE]:
        if len(b['kv']) > len(GL): b['kv'] = {li: (b['kv'][li][0].cpu(), b['kv'][li][1].cpu()) for li in GL}
def tiers():
    """Overflowing levels push their oldest block one level up; returns what happened."""
    ev = []; l = 0
    while l <= MAXLEV:
        idx = [i for i, b in enumerate(blocks) if b['lev'] == l]
        if len(idx) <= CAP * (2 ** l if GEOM else 1): l += 1; continue   # GEOM: every level holds the same number of memory TOKENS (level l = CAP * 2^l blocks), so each level doubles the time span - the power-law curve. The first long run (12-27 06:2x) had CAP blocks per level by mistake: 10 segments later a text was already at 64-128x
        b = blocks[idx[0]]
        if l == MAXLEV: blocks.pop(idx[0]); ev.append(['drop', b['seg']]); continue
        b['kv'], b['cnt'], b['src'] = (merge_g if len(b['kv']) == len(GL) else merge_once)(b['kv'], b['cnt'], b['src']); b['lev'] += 1; b['dirty'] = 1; ev.append(['merge', b['seg'], b['lev']])
    return ev
while not os.path.exists(f'{MEM}/STOP'):
    p = f'{MEM}/seg_{n}.ids'
    if not os.path.exists(p) or not os.path.exists(p + '.done'): time.sleep(0.2); continue
    t0 = time.time(); seg = [int(x) for x in open(p).read().split()]; tn = float(open(p[:-4] + '.t').read()) if os.path.exists(p[:-4] + '.t') else wall(t0)
    torch.cuda.empty_cache(); new = write_segment(base, state(blocks[-WSEE:], tn) if blocks else None, seg, raw, role); role = write_segment.role; raw += len(seg); torch.cuda.empty_cache()   # the first run died of fragmentation at the third segment (19 GB cap)
    blocks.append({'seg': n, 'lev': 0, 'kv': new, 'cnt': [1] * nslots(new), 'dirty': 1, 'src': write_segment.src, 't': tn}); strip_old(); ev = tiers()
    for b in blocks:
        b['q_'] = round(4 * math.log1p(max(0.0, tn - b['t']) / 3600))
        if ORD and b['q_'] != b.get('qage'): b['dirty'] = 1   # its age term has moved since the engine got it
    D_ = [b for b in blocks if b['dirty']]; m = sum(sum(b['cnt']) for b in D_)   # only the blocks that changed go to the engine (incremental update)
    for b in D_: b['out'] = apply_order(b['kv'], b['src'], (tn - b['t']) / 3600); b['qage'] = b['q_']
    with open(f'{MEM}/state_{n}.kv.tmp', 'wb') as f:
        f.write(np.array([m, len(GL), 256, raw], dtype=np.int32).tobytes())
        for w in (0, 1):
            for li in GL:
                for b in D_:
                    idx = torch.tensor([i for i, c in enumerate(b['cnt']) for _ in range(c)], device=b['out'][li][w].device)
                    f.write(b['out'][li][w][0][:, idx].transpose(0, 1).reshape(len(idx), -1).to(torch.float16).cpu().numpy().tobytes())
    meta = {'n': n, 'cells': m, 'raw': raw, 'sec': round(time.time() - t0, 2), 'events': ev,
            'tokens': sum(len(b['cnt']) for b in blocks), 'blocks': [{'seg': b['seg'], 'lev': b['lev'], 'tokens': len(b['cnt']), 'count': sum(b['cnt']), 'dirty': b['dirty']} for b in blocks]}
    json.dump(meta, open(f'{MEM}/state_{n}.json', 'w')); os.rename(f'{MEM}/state_{n}.kv.tmp', f'{MEM}/state_{n}.kv')
    for b in blocks: b['dirty'] = 0; b.pop('out', None)
    print('STATE', json.dumps({k: v for k, v in meta.items() if k != 'blocks'} | {'levels': {str(l): sum(b['lev'] == l for b in blocks) for l in range(MAXLEV + 1)}}), flush=True); n += 1
