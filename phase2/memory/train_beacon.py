# In the original runs these model-facing strings were Chinese; they are translated here, so this file documents the architecture and is not byte-compatible with the trained adapters.
# English markers and regular expressions approximate the original text rules.
"""Train beacon memory (12-25): LoRA (r, on q/k/v/o of every layer) that only acts on beacon tokens, plus one
learnable beacon input vector; base NF4 frozen. Each step = one episode: [sys][seg_1][bea_1]...[seg_K][bea_K][tail], the tail
holds the questions with their answers; loss = answer CE (+ LM_W x CE on raw segments 2..K, which only see earlier beacons).
Eval on held-out episodes, four memories: own beacons, another episode's beacons, none, raw text (ceiling).
usage: python train_beacon.py hf train.jsonl held.jsonl outdir [steps]"""
import json, math, os, random, sys, time, torch
torch.cuda.set_per_process_memory_fraction(float(os.environ.get('MEMFRAC', '0.5')))
# g35 (12-28): host memory. The process had 257 threads and glibc gave each its own malloc arena; the arenas' free chunks were never returned
# (RSS +0.2 GB per step). CPU_THREADS caps torch's CPU threads; MTRIM=n calls malloc_trim(0) every n optimizer steps (launch with MALLOC_ARENA_MAX=2).
if os.environ.get('CPU_THREADS'): torch.set_num_threads(int(os.environ['CPU_THREADS'])); torch.set_num_interop_threads(max(1, int(os.environ['CPU_THREADS']) // 2))
MTRIM = int(os.environ.get('MTRIM', 0))
MEMREP = int(os.environ.get('MEMREP', 0))   # g37: every MEMREP steps one line on WHERE the host memory is (RSS grew 0.2-0.3 GB/step with 16 threads too)
TRACEM = int(os.environ.get('TRACEMALLOC', 0)); TRACEM_PREV = [None]
if TRACEM:
    import tracemalloc; tracemalloc.start(1)
def memrep(step):
    try:
        import ctypes, gc, collections
        class MI(ctypes.Structure): _fields_ = [(n_, ctypes.c_size_t) for n_ in ('arena', 'ordblks', 'smblks', 'hblks', 'hblkhd', 'usmblks', 'fsmblks', 'uordblks', 'fordblks', 'keepcost')]
        lc = ctypes.CDLL('libc.so.6'); lc.mallinfo2.restype = MI; mi = lc.mallinfo2(); g_ = 2 ** 30
        nb = collections.Counter(); nt = 0; cb = 0; no = 0
        for o_ in gc.get_objects():
            no += 1
            try:
                if isinstance(o_, torch.Tensor) and o_.device.type == 'cpu' and o_.layout == torch.strided:
                    b_ = o_.numel() * o_.element_size(); nt += 1; cb += b_; nb[(tuple(o_.shape), str(o_.dtype))] += b_
            except Exception: pass
        rss_ = int(next(l for l in open('/proc/self/status') if l.startswith('VmRSS')).split()[1]) / 2 ** 20
        print('MEMREP step', step, 'rss_gib', round(rss_, 2), 'malloc main arena', round(mi.arena / g_, 2), 'in_use', round(mi.uordblks / g_, 2), 'free', round(mi.fordblks / g_, 2), 'mmapped', round(mi.hblkhd / g_, 2),
              '| py objects', no, 'cpu tensors', nt, 'gib', round(cb / g_, 2), 'top', [(k_, round(v_ / g_, 3)) for k_, v_ in nb.most_common(4)], flush=True)
        try: hs_ = torch.cuda.host_memory_stats(); print('MEMREP host pinned allocated', round(hs_.get('allocated_bytes.current', hs_.get('allocated_bytes', {}).get('current', 0)) if not isinstance(hs_.get('allocated_bytes.current', 0), dict) else 0, 0), 'keys', [(k_, v_) for k_, v_ in list(hs_.items())[:6]], flush=True)
        except Exception as ex_: print('MEMREP host_memory_stats n/a', repr(ex_)[:80], flush=True)
        if TRACEM:
            import tracemalloc; sn_ = tracemalloc.take_snapshot()
            if TRACEM_PREV[0] is not None:
                for d_ in sn_.compare_to(TRACEM_PREV[0], 'lineno')[:10]: print('MEMREP tracemalloc', str(d_)[:200], flush=True)
            TRACEM_PREV[0] = sn_; print('MEMREP tracemalloc traced_gib', round(tracemalloc.get_traced_memory()[0] / 2 ** 30, 3), flush=True)
    except Exception as ex_: print('memrep failed', repr(ex_), flush=True)
def mtrim():
    try:
        import ctypes; ctypes.CDLL('libc.so.6').malloc_trim(0)
    except Exception as ex_: print('malloc_trim failed', ex_, flush=True)
from transformers import AutoTokenizer
from beacon_lib import Glim, build, build_keep, causal_masks, enable_age_bias, age_matrix, gen_tokens, layout, INTERLEAVE, STATE, merge_plan, enable_merge, enable_order, beacon_src, seg_times, order_times, order_terms, enable_mem_attn, distract_meta, distract_pick, distract_build, enable_reader, lora_rows, reader_lr_factor, gist_by_level, gist_depth, widen_reader, reader_cat, reader_load, widen_lr_factor, opt_state_grow, opt_state_fold_widen, opt_state_fits, class_of, class_shares, pool_drop_plan, pool_bytes, rss_gib, scan_shards, read_shard, ClassSampler
hf, trf, hef, out = sys.argv[1:5]; STEPS = int(sys.argv[5]) if len(sys.argv) > 5 else 600
RATIO, R, LR, LM_W, SEG = int(os.environ.get('RATIO', 4)), int(os.environ.get('RANK', 16)), float(os.environ.get('LR', 1e-4)), float(os.environ.get('LM_W', 0.2)), 2048
MAXSEG = int(os.environ.get('MAXSEG', 3)); EVAL_GAP = int(os.environ.get('EVAL_GAP', 0)); EVAL_EVERY = int(os.environ.get('EVAL_EVERY', 50)); BEA = 200009
os.makedirs(out, exist_ok=True); log = open(f'{out}/log.jsonl', 'a')
tok = AutoTokenizer.from_pretrained(hf); enc = lambda s: tok(s, add_special_tokens=False)['input_ids']
# one seed for everything that is drawn (review 12-26 #P1-2: SEED fixed only the episode order; the LoRA init, the AE spans and
# the continuation positions were drawn from unseeded sources, so two runs to be compared did not share them)
SEED_ALL = int(os.environ.get('SEED', 0)); random.seed(SEED_ALL); torch.manual_seed(SEED_ALL); AE_RNG = random.Random(SEED_ALL + 1)
# MOMENTS=1 (12-28, default off; moment_format.md): episodes with "moment": 1 (moments/assemble_moments.py) = one heard
# line of an engine run with the thought and the speech the teacher wrote for it. Laid out as the engine feeds them (beacon_lib: MOMENTS):
#   memory  = the earlier user lines through segments() / the writer; all segments but the last one, whose lines stay raw text
#   prefix  = that raw rest + the trunk history (user lines, its committed thoughts to=self, its spoken lines to=user) + the heard line.
#             One raw block behind the memory that both rows read (the `fill` of build_tails, as the RAWGAP fillers), not a target

#   mspeak  = the thought's first line as a to=self message + the private SPEAK prompt + speech header -> the teacher's speech and its end token
#             (no mspeak row for an overheard moment)
# Loss only on those targets, each row's tokens sharing weight 1. Both are reader rows (not beacons); READER_KL stays on 'chat' rows. A moment
# run() has no UNSURE pass, no DISTRACT columns (and gives no block to the pool), no RAWGAP draw. Needs ISO_TAILS. The two prompt texts:
# TS_PROMPTS (branch_prompts.txt, ### THINK / ### SPEAK). MOMENT_NOW=1 (default off: the engine's think branch gets no time) adds

# MO_NOW: the prefix block of the moment run() in progress (None otherwise).
# MOMENT_DUMP=<file>: no training, no model - write the branch inputs for compare_ids.py and stop. <file> = a moment shard (the moments
# MOMENT_DUMP_SCENE:1..MOMENT_DUMP_N, default final2_scene1 and 5) or an engine events.jsonl (its first MOMENT_DUMP_N heard lines, the
# trunk rebuilt from what that run committed). System prompt = the SYS_MIX file (the engine's). Output: MOMENT_DUMP_OUT (default
# <outdir>/moment_ids.jsonl), one line per moment {"id", "turn", "heard", "think", "speak", "speak0"} (speak0: without the committed thought).
from beacon_lib import ts_prompts, moment_prep, moment_filter, moment_from_events, MO_KINDS, moment_rows as _moment_rows, moment_ids as _moment_ids
MOMENTS = os.environ.get('MOMENTS', '0') not in ('', '0'); TS_PROMPTS = os.environ.get('TS_PROMPTS', 'branch_prompts.txt'); MOMENT_NOW = os.environ.get('MOMENT_NOW', '0') not in ('', '0'); MO_NOW = None; MO_P = None
assert not MOMENTS or os.environ.get('ISO_TAILS'), 'MOMENTS needs ISO_TAILS'
if MOMENTS or os.environ.get('MOMENT_DUMP'):
    _mt, _ms = ts_prompts(TS_PROMPTS); MO_P = {'enc': enc, 'think': _mt, 'speak': _ms, 'now': MOMENT_NOW}
    print('MOMENTS prompts from', TS_PROMPTS, 'think tokens', len(enc(_mt)), 'speak tokens', len(enc(_ms)), 'current time in the think prompt', MOMENT_NOW, flush=True)
def moment_ids(ep, which, sys=None):
    """Full input token ids of one branch ('think' | 'speak' | 'speak0') of a moment episode, memory left as raw text (beacon_lib.moment_ids).
    Nothing is drawn: the system prompt is `sys` if given, else the SYS_MIX file's (the engine's), else the short one."""
    return _moment_ids(ep, which, MO_P, sys if sys is not None else (SYS_LONG if SYS_MIX else SYS_SHORT))
def moment_rows(e): return _moment_rows(e, MO_P, lambda ls_, sp_: segments(ls_, None, None, sp_))
def moment_tail(mo):
    """tail_of for a moment episode: (ids, targets, value mask, weights) of its rows chained, and tail_of's row lists set for run()."""
    ids, tgt, wts = [], [], []
    for _, a, b in mo['rows']: n = sum(1 for x in b if x != -100); ids += a; tgt += b; wts += [(1.0 / n if x != -100 else 0.0) for x in b]
    nr = len(mo['rows']); tail_of.lens = [len(a) for _, a, _ in mo['rows']]; tail_of.kinds = [k for k, _, _ in mo['rows']]; assert all(k in MO_KINDS for k in tail_of.kinds)
    tail_of.gists = [''] * nr; tail_of.rawok = [False] * nr; tail_of.meta = [('', '', False)] * nr; tail_of.ae_tokens = 0
    return ids, tgt, [0] * len(ids), wts
if os.environ.get('MOMENT_DUMP'):
    assert os.environ.get('SYS_MIX'), 'MOMENT_DUMP needs SYS_MIX=<the engine system prompt file>'
    rows_ = [json.loads(l_) for l_ in open(os.environ['MOMENT_DUMP'], encoding='utf-8') if l_.strip()]; nd_ = int(os.environ.get('MOMENT_DUMP_N', 5))
    sysd_ = enc(open(os.environ['SYS_MIX'], encoding='utf-8').read().rstrip('\n')); eps_ = []
    if rows_ and 'kind' in rows_[0]: eps_ = [(k_, x_) for k_, x_ in ((k_, moment_from_events(rows_, k_)) for k_ in range(1, nd_ + 1)) if x_ is not None]
    else:
        by_ = {x_.get('id'): x_ for x_ in rows_ if x_.get('moment')}; sc_ = os.environ.get('MOMENT_DUMP_SCENE', 'final2_scene1')
        for k_ in range(1, nd_ + 1):
            if f'{sc_}:{k_}' in by_: eps_.append((k_, moment_prep(by_[f'{sc_}:{k_}'])))
            else: print('MOMENT_DUMP: no episode', f'{sc_}:{k_}', 'in the shard (dropped by the assembler?)', flush=True)
    dp_ = os.environ.get('MOMENT_DUMP_OUT', f'{out}/moment_ids.jsonl')
    with open(dp_, 'w', encoding='utf-8') as f_:
        for k_, x_ in eps_: f_.write(json.dumps({'id': x_['id'], 'turn': k_, 'heard': x_['line']['user'], **{w_: _moment_ids(x_, w_, MO_P, sysd_) for w_ in ('think', 'speak', 'speak0')}}, ensure_ascii=False) + '\n')
    print('MOMENT_DUMP wrote', len(eps_), 'moments to', dp_, flush=True); raise SystemExit
G = Glim(hf, r=R); dev = G.dev
LM_GEN = torch.Generator(device=dev); LM_GEN.manual_seed(SEED_ALL + 2)
with torch.no_grad(): G.bea_emb = torch.nn.Parameter(G.emb(torch.tensor([[BEA]], device=dev))[0, 0].float().clone())
for mod in (G.emb, G.norm, G.rot): [p.requires_grad_(False) for p in mod.parameters()]
params = G.lora + [G.bea_emb]
AGE = bool(os.environ.get('AGE'))   # v2b: recency bias on old beacons (K = K0 + b * log(1 + age))
if AGE: params.append(enable_age_bias(G))

# the learned merger of beacon_lib (mean + zero-initialised correction) and, per training episode, random merge events:
# before each later segment is written every earlier segment is merged once with probability p (p drawn per episode from
# MERGE_P), and MERGE_END more times before the questions; capped at MERGE_MAX. Eval lines EVALm<g> (EVAL_MERGES): the
# questions see every segment merged g times (= ratio * 2^g), later segments were written with the earlier ones unmerged.
MERGE = bool(os.environ.get('MERGE')); MERGE_MAX = int(os.environ.get('MERGE_MAX', 4)); MERGE_EVAL = 0; MRNG = random.Random(SEED_ALL + 6)
MERGE_P = [float(x) for x in os.environ.get('MERGE_P', '0,0.5,1').split(',')]; MERGE_END = [int(x) for x in os.environ.get('MERGE_END', '0,1,2').split(',')]
EVAL_MERGES = [int(x) for x in os.environ.get('EVAL_MERGES', '').split(',') if x]


# the reader to say something specific anyway. In training, for an episode whose questions see some segment merged >= UNSURE_MINLEV
# times, one extra forward without gradient gives every answerable question's loss under THAT memory; a question above

# external retrieval plugs in later). Not all are swapped and never at 0-1 merges, so the writer keeps the pressure to store

UNSURE = bool(os.environ.get('UNSURE')); UNSURE_THR = float(os.environ.get('UNSURE_THR', 2.0)); UNSURE_P = float(os.environ.get('UNSURE_P', 0.7)); UNSURE_MINLEV = int(os.environ.get('UNSURE_MINLEV', 2))

# word it writes still decides the branch; the wording after it varies.
UNSURE_TEXTS = ['Uncertain detail. Check the source.', 'Unclear value. Check the log.',
                'Unknown detail. Verify the source.', 'Uncertain number. Check the record.',
                'Unclear detail. Verify the text.', 'Unknown detail. Search the log.',
                'Uncertain value. Verify the record.', 'Unclear match. Check the source.',
                'Unknown detail. Review the entry.', 'Uncertain wording. Check the text.']


import re


#   exact answer readable (loss <= UNSURE_THR)                      -> the exact answer, as before

#   else                                                            -> one of UNSURE_TEXTS (no gist)
# The gist of every question is written by the teacher: a true but vaguer phrase; episodes carry it in e['gist'][q].
UNSURE_THR_G = float(os.environ.get('UNSURE_THR_G', UNSURE_THR)); GIST_PRE = 'Approximate: '
# 12-27 05:25: the gist's own loss cannot tell whether it is readable - a gist is a paraphrase and costs 3.7-4.9 even when the exact
# answer is half there (37 swaps, 0 with gist). GIST_BY_CE=x: the exact answer's loss is the measure instead - between UNSURE_THR

GIST_BY_CE = float(os.environ.get('GIST_BY_CE', 0))

UNSURE_L3 = float(os.environ.get('UNSURE_L3', 0))
# GIST_LEVEL=1 (12-27): for a 'tq' row that HAS a gist the target is decided by merge depth instead of by its loss (beacon_lib.gist_by_level):

# hash of the question text). Depth = the level of the deepest merged segment whose text holds the row's value (in none: the episode's

# UNSURE_MINLEV - 1 (UNSURE_L3). Works inside the UNSURE pass (needs UNSURE=1); depth 5 only exists with MERGE_MAX >= 5.

GIST_LEVEL = os.environ.get('GIST_LEVEL', '0') not in ('', '0'); assert not GIST_LEVEL or UNSURE, 'GIST_LEVEL works inside the UNSURE pass: set UNSURE=1'
NGP = len(enc(GIST_PRE))
GIST_TAILS = ['Uncertain detail.', 'Unclear details. Check the log.', 'Unknown detail. Verify the text.', 'Uncertain value.', 'Unclear match.']
URNG = random.Random(SEED_ALL + 7)
# RAW_LAST_P (12-27 06:1x, after the first run of the memory loop in the engine: questions whose answer was still in the raw context and
# not yet in memory were echoed back - every training question had been answered from memory alone): in this share of the episodes with

# in the raw text, answer only in memory, a fact changed across the border (old value in memory, new one in the text).
RAW_LAST_P = float(os.environ.get('RAW_LAST_P', 0)); RLRNG = random.Random(SEED_ALL + 8)
# RAWGAP (12-27, deployment fixed as sys + memory + the newest ~16k tokens of RAW text + the new line: between memory and question there is
# almost always raw text, and recent things are read from it, not from memory; training had the question right behind the memory). Per
# training episode K raw segments stand between memory and questions: 10 % K=0, 40 % K in {1,2}, 50 % K in 3..RAWGAP_MAX. They are the
# episode's own last k_own = min(K, segments - 1) segments (raw for the questions, their beacons hidden, never merged) and then K - k_own
# FILLERS = first segments of other training episodes of public text (source in RAWGAP_SRC: a filler stating facts about the user would
# read as the latest user statement and contradict the targets), plain raw text WITHOUT beacons, nearest to the questions. Up to RAWGAP_Q 'tq' rows
# per filler join the tail as kind 'tqr' (answer in the raw text: exact target, no UNSURE swap). Replaces RAW_LAST_P (ignored). Training
# only, needs ISO_TAILS. RAWGAP_TOK > 0: no filler that takes the raw tokens of the sequence past it. RG_NOW: the draw of the next run().
RAWGAP = bool(os.environ.get('RAWGAP')); RAWGAP_MAX = int(os.environ.get('RAWGAP_MAX', 4)); RAWGAP_Q = int(os.environ.get('RAWGAP_Q', 2)); RAWGAP_TOK = int(os.environ.get('RAWGAP_TOK', 0))
RAWGAP_SRC = tuple(x for x in os.environ.get('RAWGAP_SRC', 'chat,wiki').split(',') if x); RGRNG = random.Random(SEED_ALL + 17); RG_NOW = None
UNSURE_RE = re.compile(r'Uncertain|Unclear|Unknown detail|^Approximate:', re.I)
def lev_table(ns, ev): return [[min(MERGE_MAX, sum(ev.get(x, 0) for x in range(i + 1, j + 1))) if j > i else 0 for j in range(ns + 1)] for i in range(ns)]
def sample_lev(ns):
    p_ = MRNG.choice(MERGE_P)
    if not p_: return None
    ev = {b: int(MRNG.random() < p_) for b in range(1, ns)}; ev[ns] = MRNG.choice(MERGE_END); return lev_table(ns, ev)
# MERGE_KEEP=1 (12-27; today the merger is "the average plus a very small correction"): the weights of the two tokens of a pair are
# learned instead of fixed by their counts - softmax over the two of log(count) + a score read from the token's own key and value,
# per global layer and key/value head (beacon_lib.Merger.keep_w). Zero at the start = today's merge exactly. Its nG x kvh x 2 hd
# numbers are the merger's last parameter: same optimizer group (MERGE_LR_MULT), same checkpoint key ('merger'); a checkpoint
# without them loads with zeros, a checkpoint WITH them needs MERGE_KEEP=1. Counts, the log(count) bias and ORDER's source share
# of a merged token stay by count; the DISTRACT pool's pseudo-merge stays the plain mean (as it never used the learned merger).
MERGE_KEEP = os.environ.get('MERGE_KEEP', '0') not in ('', '0'); assert not MERGE_KEEP or MERGE, 'MERGE_KEEP works inside the merger: set MERGE=1'
if MERGE: mparams = enable_merge(G, hid=int(os.environ.get('MERGE_HID', 256)), keep=MERGE_KEEP); params = params + mparams
# ORDER (12-27: engine run memduo2 read both values of a changed fact and could not tell which was newer / who said it): memory
# columns get an age term (log(1 + hours since the segment ended)) and a source term (heard / said), see beacon_lib.enable_order.
# Hours come from the episode's own times (seg_times) or, without any, are drawn: ORDER_SEG_H = hours per segment (log-uniform),
# ORDER_GAP = longest pause before the questions. Eval without times: fixed middle values, EVAL_GAP hours before the question.
ORDER = bool(os.environ.get('ORDER')); ORDER_SEG_H = tuple(float(x) for x in os.environ.get('ORDER_SEG_H', '0.05,12').split(',')); ORDER_GAP = float(os.environ.get('ORDER_GAP', 720)); ORNG = random.Random(SEED_ALL + 9)
if ORDER: assert not AGE, 'ORDER replaces AGE'; oparams = enable_order(G); params = params + oparams
# DISTRACT (12-27: answers from memory fell 0.69 -> 0.41 as the memory grew to deployment size; training memories hold <= 3 segments):
# the question rows of a training sequence also read memory blocks of other episodes (beacon_lib: DISTRACT). The pool DPOOL (CPU,
# float16, detached, FIFO of DISTRACT_POOL blocks = one per segment) is filled from the training forwards themselves. Per sequence
# N blocks, log-uniform in 1 + N over 0..DISTRACT_MAX (DISTRACT_TOK > 0: at most that many distractor tokens). Eval is unchanged
# unless EVAL_DISTRACT=<n>: then every teacher-forced eval sequence reads n pool blocks, drawn with a fixed seed (needs DISTRACT=1:
# the pool only exists while training; generated answers never get distractors). DCUR: metas of the episode(s) of the next run().
DISTRACT = bool(os.environ.get('DISTRACT')); DISTRACT_MAX = int(os.environ.get('DISTRACT_MAX', 100)); DISTRACT_POOL = max(1, int(os.environ.get('DISTRACT_POOL', 600))); DISTRACT_TOK = int(os.environ.get('DISTRACT_TOK', 0))
EVAL_DISTRACT = int(os.environ.get('EVAL_DISTRACT', 0)); DRNG = random.Random(SEED_ALL + 15); DPOOL = []; DCUR = []
if DISTRACT: assert not AGE, 'DISTRACT has no AGE form (use ORDER)'; enable_mem_attn(G)
elif EVAL_DISTRACT: print('EVAL_DISTRACT ignored: the pool is only filled with DISTRACT=1', flush=True)
def dpool_push(e, ei):
    """After a training run(): one pool block per segment from the K0 / V that its loss forward stashed (run.harv, already on the CPU)."""
    hv = getattr(run, 'harv', None); run.harv = None
    if not hv: return
    meta = distract_meta(e, ei); c = 0
    for i_, nb in enumerate(hv['nb']):   # clone: a slice would keep the whole episode's tensor alive after its other blocks left the pool
        DPOOL.append({**meta, 'nb': nb, 'k': hv['k'][:, :, c:c + nb].clone(), 'v': hv['v'][:, :, c:c + nb].clone(), 'src': hv['src'][i_] if hv['src'] is not None else None}); c += nb
    del DPOOL[:-DISTRACT_POOL]
allp = [p for L in G.layers for p in L.parameters() if p.requires_grad] + [p for mod in (G.emb, G.norm, G.rot) for p in mod.parameters() if p.requires_grad]
assert {id(p) for p in allp} == {id(p) for p in G.lora}, 'only LoRA (and bea_emb, age_b) may train'
AGE_MULT = float(os.environ.get('AGE_LR_MULT', 1))
groups = [{'params': [p for p in params if not (AGE and p is G.age_b) and not (MERGE and any(p is q for q in mparams)) and not (ORDER and any(p is q for q in oparams))], 'mult': 1.0}] + ([{'params': [G.age_b], 'mult': AGE_MULT}] if AGE else []) + ([{'params': mparams, 'mult': float(os.environ.get('MERGE_LR_MULT', 1))}] if MERGE else []) + ([{'params': oparams, 'mult': float(os.environ.get('ORDER_LR_MULT', 5))}] if ORDER else [])
MERGE_GI = 1 + int(AGE)   # the merger's place among the optimizer groups (when MERGE)
# READER_LORA=1 (12-27): a second, separate LoRA that teaches the reader how it thinks and speaks (beacon_lib.enable_reader). Active on
# every row that is NOT a beacon - the exact complement of the writer's rows - as the engine applies it to everything except memory cells.
# READER_TARGETS: q k v o select attention projections. m includes MLP layers.
# READER_RANK (16), READER_RANK_M for the MLP ones (default = READER_RANK). B starts at zero. Its own optimizer group (always the LAST one),
# LR = LR x READER_LR_MULT, with a late start: 0 for READER_WARM optimizer steps, then linear over READER_RAMP steps. The count is the
# reader's own (READER_STEP0 from the checkpoint + this run's step), so a restart goes on where it was. Its gradient is clipped on its
# own: inside the writer's clip_grad_norm_ it would shrink the writer's update while its own LR is still 0. Not in the EMA copy.
# READER_KL=w: + w x KL(reader off || reader on) on the answer tokens of the 'chat' rows (ordinary talk must stay what the original
# model says); the reference is one more forward without gradient of memory + the chat rows only, reader switched off. Needs ISO_TAILS.
READER = os.environ.get('READER_LORA', '0') not in ('', '0'); READER_RANK = int(os.environ.get('READER_RANK', 16)); READER_RANK_M = int(os.environ.get('READER_RANK_M', 0)) or READER_RANK
READER_TARGETS = os.environ.get('READER_TARGETS', 'qkvo'); READER_LR_MULT = float(os.environ.get('READER_LR_MULT', 0.2)); READER_WARM = int(os.environ.get('READER_WARM', 300)); READER_RAMP = int(os.environ.get('READER_RAMP', 200))
READER_KL = float(os.environ.get('READER_KL', 0)); READER_STEP0 = 0; rparams = []
RD_DETACH = os.environ.get('READER_LM_DETACH', '0') not in ('', '0')   # g38 the reader's matrices get no gradient through the rows of [sys] and of the episode's own segments (where the raw-text loss lives); values unchanged (LoRA4.forward)
if RD_DETACH: print('READER_LM_DETACH on: reader terms on the system-prompt rows and the raw rows of the own segments are computed with detached matrices (filler block and tails stay live)' if READER else 'READER_LM_DETACH set without READER_LORA: ignored', flush=True)   # g38
# READER_WIDEN_TO=<rank> / READER_WIDEN_TO_M=<rank> (12-27; 0 = off): right after a checkpoint's reader is loaded, the attention /
# MLP pairs below that rank get the missing components, A random as at the start and B zero, so the model computes the same as before
# (beacon_lib.widen_reader; the reader's term has no factor that depends on the rank, so the old components are not rescaled). The
# old components stay in the reader's group with their Adam state; the new ones are the group right AFTER it: same LR multiplier,
# 0 for READER_WIDEN_WARM of their own optimizer steps, then linear over READER_RAMP, and never above the reader's own factor. Their
# gradient is clipped on its own, like the reader's. Checkpoints hold the reader joined at the new rank ('reader', 'reader_rank',
# 'reader_rank_m') plus 'reader_widen' (old ranks, the reader's step count at the widening, which pairs). Next start, either way:
#   launch script unchanged (READER_RANK = old rank): the two parts are taken apart again, group, schedule and Adam state go on;
#   READER_RANK = new rank, READER_WIDEN_TO off: one reader of the new rank, the saved Adam state of the two parts is joined.
READER_WIDEN_TO = int(os.environ.get('READER_WIDEN_TO', 0)); READER_WIDEN_TO_M = int(os.environ.get('READER_WIDEN_TO_M', 0)); READER_WIDEN_WARM = int(os.environ.get('READER_WIDEN_WARM', 100))
wparams = []; WIDEN = None; WFOLD = False; READER_GI = -1
def reader_ranks():   # (attention, MLP) rank of the reader as it stands, added components included
    tot = lambda att: max([m_.rd[0].shape[0] + (m_.rd2[0].shape[0] if m_.rd2 is not None else 0) for m_ in G.reader_mods if m_.rd_attn == att] or [READER_RANK if att else READER_RANK_M])
    return tot(True), tot(False)
assert not READER_KL or (READER and not AGE and os.environ.get('ISO_TAILS')), 'READER_KL needs READER_LORA=1 and ISO_TAILS, and has no AGE form'
if READER:
    assert set(READER_TARGETS) <= set('qkvom') and READER_TARGETS, 'READER_TARGETS: letters of qkvom'
    rparams = enable_reader(G, READER_RANK, READER_TARGETS, READER_RANK_M); groups.append({'params': rparams, 'mult': READER_LR_MULT}); READER_GI = len(groups) - 1
    print('READER_LORA params', sum(p.numel() for p in rparams), 'attention', G.reader_n['attn'], 'mlp', G.reader_n['mlp'], 'targets', READER_TARGETS, 'rank', READER_RANK, 'rank_m', READER_RANK_M, 'on', sorted(G.reader_names), 'lr mult', READER_LR_MULT, 'warm', READER_WARM, 'ramp', READER_RAMP, 'kl', READER_KL, flush=True)
for g in groups: g['lr'] = LR * g['mult']
opt = torch.optim.AdamW(groups, lr=LR, weight_decay=0.0)
print('trainable', sum(p.numel() for p in params), flush=True)
SYS = "<|begin_of_text|><|start|>system<|message|><system prompt omitted><|eot|>"
sys_ids = enc(SYS); U = lambda l: enc('<|start|>user<|message|>' + l + '<|eot|>'); AS = enc('<|start|>assistant to=user<|message|>'); EOT = enc('<|eot|>')
# SYS_MIX=<file> (12-27, engine run memduo1 warned: the engine's system prompt has 246 tokens, training used the 40-token one above):
# a training episode uses the file's prompt with probability SYS_MIX_P (default 0.7), the short one otherwise. Eval keeps the short one.
SYS_MIX = os.environ.get('SYS_MIX'); SYS_MIX_P = float(os.environ.get('SYS_MIX_P', 0.7)); SYS_SHORT = sys_ids; SRNG = random.Random(SEED_ALL + 11)
SYS_LONG_TXT = open(SYS_MIX, encoding='utf-8').read().rstrip('\n') if SYS_MIX else ''; SYS_LONG = enc(SYS_LONG_TXT) if SYS_MIX else None

# SYS_VAR mixes external prompt variants with sampled time and location fields.
# Keep the input JSON key for compatibility.


SYS_VAR = json.load(open(os.environ['SYS_VAR'], encoding='utf-8'))['personas'] if os.environ.get('SYS_VAR') else None
_FH = "<|begin_of_text|><|start|>system<|message|>Knowledge cutoff: 2026-02-28.\n\nCurrent date: %s.\n\n"
_FT = SYS_LONG_TXT[SYS_LONG_TXT.index("\n\nReasoning strength:"):] if SYS_MIX else ''
_DAY = re.compile(r'^\[(\d{4}-\d\d-\d\d) ')
def sys_variant(e=None):
    day = None
    for l in reversed((e or {}).get('lines') or []):
        m = _DAY.match(l)
        if m: day = m.group(1); break
    if day is None: day = '%d-%02d-%02d' % (SRNG.choice((2026, 2027)), SRNG.randint(1, 12), SRNG.randint(1, 28))
    t = SRNG.choice(SYS_VAR); ctx = []
    if SRNG.random() < 0.3: ctx.append(' Day: ' + SRNG.choice(('Mon','Tue','Wed','Thu','Fri','Sat','Sun')) + ' ' + SRNG.choice(('early morning','morning','noon','afternoon','evening','night','late night')) + '.')
    if SRNG.random() < 0.3: ctx.append(' Time zone: ' + SRNG.choice(('US Eastern','US Pacific','China Standard Time','UTC-5','UTC-8','UTC+8')) + '.')
    if SRNG.random() < 0.2: ctx.append(' Remote voice input from ' + SRNG.choice(('site A','site B','site C','site D','site E','another site')) + '.')
    body = t + (('\n\n' if SRNG.random() < 0.5 else '') + ''.join(ctx) if ctx else '')
    if SRNG.random() < 0.75: return enc((_FH % day) + body + _FT)
    return enc('<|begin_of_text|><|start|>system<|message|>' + body + '<|eot|>')
def pick_sys(e=None):
    if SYS_VAR: return SYS_LONG if SRNG.random() < SYS_MIX_P else sys_variant(e)
    return SYS_LONG if (SYS_MIX and SRNG.random() < SYS_MIX_P) else SYS_SHORT


NEVER_SAY = bool(os.environ.get('NEVER_SAY'))
NEVER_TEXTS = ['No record.', 'No matching entry.', 'No prior mention.', 'No matching record.', 'No prior entry.', 'No record. Input required.']
REFUSE_RE = re.compile(r'No (?:record|matching (?:entry|record)|prior (?:mention|entry)|relevant text)', re.I)
# LOOKUP_FRAC (12-27, long stream memlong5: after the archive lookup it continued the retrieved text instead of answering): this
# share of the speech-format tq / never rows gets the engine's lookup note between question and answer (duo_rt31 mem_retrieve:


LOOKUP_FRAC = float(os.environ.get('LOOKUP_FRAC', 0)); LRNG = random.Random(SEED_ALL + 12)
LOOKED_TEXTS = ['Search complete. No record.', 'Search complete. No matching entry.', 'Search complete. No prior mention.']
# SPEAK_MIX=<file> (12-27): the engine puts a private "speak" system prompt between the heard line and the speech header; training
# never had it (the quick PyTorch checks and the engine behaved differently). A share SPEAK_P (default 0.3) of the speech-format rows gets it.
SPEAK_IDS = enc(open(os.environ['SPEAK_MIX'], encoding='utf-8').read().rstrip('\n')) if os.environ.get('SPEAK_MIX') else []
# SPEAK_VAR=<json array of rewrites>: half of the rows that get a speak prompt get one of these instead of the engine's own
SPEAK_VARS = [enc('<|start|>system<|message|>' + t + '<|eot|>') for t in json.load(open(os.environ['SPEAK_VAR'], encoding='utf-8'))] if os.environ.get('SPEAK_VAR') else []; SPEAK_P = float(os.environ.get('SPEAK_P', 0.3)); SPRNG = random.Random(SEED_ALL + 14)
def find_ev(lines, an, width=120):
    """The original words for a lookup note: up to `width` characters around the first place the answer occurs in the episode ('' if nowhere)."""
    a_ = an.rstrip('.!')
    for l in (lines or []):
        l = STAMP.sub('', l); i = l.find(a_) if a_ else -1
        if i >= 0: lo = max(0, i - width); return l[lo:i + len(a_) + width // 2]
    return ''
def near_line(lines, q):
    """Hard distractor for a never question (12-27: the model is misled by lines that look alike, more often than by random ones): the
    episode line sharing most character bigrams with the question (same word / same kind of fact about someone else)."""
    bg = lambda t: {t[i:i + 2] for i in range(len(t) - 1)}; Q = bg(re.sub(r'\W', '', STAMP.sub('', q)))
    return max((STAMP.sub('', l) for l in lines), key=lambda l: len(Q & bg(re.sub(r'\W', '', l))))[:160]
def note_ids(t): return enc('<|start|>assistant to=self<|message|>' + t + '<|eot|>')
HU = enc('<|start|>user<|message|>'); assert not ORDER or U('OK')[:len(HU)] == HU, 'the user header is not a token prefix of a user message'
def set_order(segs, sp, n, times=None, train=False):
    """G.order for a beacon-mode sequence (None without segments). times: seg_times of the episode, or None = drawn / fixed."""
    if not len(segs): G.order = None; return
    if times is None or len(times) != len(segs) + 1: times = order_times(len(segs), ORNG if train else None, ORDER_SEG_H, ORDER_GAP, EVAL_GAP)
    G.order = order_terms(sp, len(segs), n, [beacon_src(s_, sp[('rawidx', i_)], sp[('beaidx', i_)], HU, AS) for i_, s_ in enumerate(segs)], times, G.merge_plan if MERGE else None, dev=dev)
def segments(lines, replies=None, fixed=None, spans=None):
    """spans (optional list): filled with (first line, last line) of each segment."""
    if fixed and not replies: replies = [fixed.get(str(i), fixed.get(i, '')) for i in range(len(lines))]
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
def time_gaps(e, spans, tail_t, train):
    """Stamped data (gen_ts.py): the unseen segments between two stored segments follow the time between them
    (12-26: age gaps must agree with the stamps). rate = segments of unseen talk per waking hour."""
    t = e['t']; rate = math.exp(random.uniform(math.log(0.05), math.log(1.0))) if train else 0.3; g = {}
    for s_ in range(1, len(spans) + 1):
        nxt = t[spans[s_][0]] if s_ < len(spans) else tail_t
        x = max(0.0, nxt - t[spans[s_ - 1][1]]) / 3600 * (2 / 3) * rate
        if train: x *= math.exp(random.gauss(0, 0.3)); x = int(x) + (random.random() < x - int(x))
        else: x = int(round(x))
        g[s_] = x
    return g
import re
NEG = ('never', 'vague', 'nevern', 'rnever', 'rnear')   # nevern (add_never.py): never said, but something close to it was (other person / other attribute)
# Match English temporal labels and a final period.
OPEN = [r'^(?:Value|Recorded|Current|Previous|Earlier|Former|Unchanged|Still): (.+)\.$', r'^(.+), unchanged\.$', r'^(.+)\.$']
def split_answer(a, kind):
    """(prefix, value, suffix): the value is what memory must supply; for vague / never the whole answer counts."""
    if kind in NEG: return '', a, ''
    for p in OPEN:
        m = re.match(p, a)
        if m: i = a.index(m.group(1)); return a[:i], m.group(1), a[i + len(m.group(1)):]
    return '', a, ''
THINK_P = open(os.environ.get('THINK_PROMPT', 'think_prompt_rt30.txt'), encoding='utf-8').read() + '<|start|>assistant to=self<|message|>Conclusion: '
STAMP = re.compile(r'^\[[^\]]*\] ')   # gen_ts.py stamps: '[HH:MM] ' or '[YYYY-MM-DD HH:MM -08:00 Mon] '
def think_p(now=''):   # the thinking branch gets the full current time in its system prompt (input-timestamp-rules 7)
    if not now: return THINK_P
    i = THINK_P.index('<|eot|>'); return THINK_P[:i] + 'Current time: ' + now + THINK_P[i:]
THINK_FRAC = float(os.environ.get('THINK_FRAC', 0)); THINK_FMT = os.environ.get('THINK_FMT', 'cfirst')
THINK_PLAIN = bool(os.environ.get('THINK_PLAIN')); THINK_IDS = enc(THINK_P) if THINK_PLAIN else []
V3 = bool(os.environ.get('V3'))   # review round 3 (C4, D2, E10, E12): symmetric conclusions, two values, per-question loss
W_MAIN = float(os.environ.get('W_MAIN', 0.7))

# Whether there is a record, and whether the question is about now or before, is for memory + question to decide.
W_PRE = float(os.environ.get('W_PRE', 0))

# same share of the loss in every kind of question; the rest of the question's weights are scaled to 1 - W_FIRST. Before,

W_FIRST = float(os.environ.get('W_FIRST', 0))

# conclusion first lists what is remembered of that family (e['ev'], add_reverse.py), then decides:

# is made with the names on the page. The list is a target (share W_EVID of the question), W_FIRST stays on the first word
# of the decision.
EVF = bool(os.environ.get('EVF'))
W_EVID = float(os.environ.get('W_EVID', 0)); W_EVH = float(os.environ.get('W_EVH', 0.2)); W_NL = float(os.environ.get('W_NL', 0.05)); W_EVH1 = float(os.environ.get('W_EVH1', 0)); W_EVH2 = float(os.environ.get('W_EVH2', 0.04)); W_DEC1 = float(os.environ.get('W_DEC1', 0)); W_REC = float(os.environ.get('W_REC', 0)); W_EVCOPY = float(os.environ.get('W_EVCOPY', 0))   # share of a near-miss never question's loss on its contrast text

ONCE_OPEN = os.environ.get('ONCE_OPEN', 'Recorded: ')
CHG = ('change', 'back', 'changep')
def conclusion(q, a, k, v, old, lines):
    """The target conclusion line. cfirst: the value or no record; quote: evidence line first (as in the quote-then-check test)."""
    if k in NEG or not v: return 'No record: ' + STAMP.sub('', q).rstrip('?')
    if THINK_FMT == 'quote':
        ev = [l for l in lines if v in l]
        if ev: return 'User input: <' + ev[-1] + '>, value: ' + v + '.'
    if k == 'past': return 'Previous: ' + v + ' (Current: ' + (old or '') + ').'
    return 'Recorded: ' + v + '.'
def tail_think3(q, a, k, v, old, ev, now=''):   # ev: the evidence list of this question ('' if none), see EVF
    """Order current and past values by the question. Both values are targets (main W_MAIN, other 1-W_MAIN); for never/vague
    only 'no record' is a target. Each question's weights sum to 1. The message is closed with EOT (not a target)."""
    p = U(q) + enc(think_p(now)); qc = STAMP.sub('', q)
    if k in NEG or not v:


        if k == 'nevern' and old and W_EVID: parts = [('No record', 1.0 - W_EVID, True), (': ', 0, False), (old + '.', W_EVID, False)]
        else: parts = [('No record', 1.0, True), (': query <' + qc + '>', 0, False)]
    elif k in CHG and old: parts = [('Current: ', W_PRE, 2), (v, W_MAIN * (1 - W_PRE), True), (' (Previous: ', 0, False), (old, (1 - W_MAIN) * (1 - W_PRE), False), (').', 0, False)]
    elif k == 'past' and old: parts = [('Previous: ', W_PRE, 2), (v, W_MAIN * (1 - W_PRE), True), (' (Current: ', 0, False), (old, (1 - W_MAIN) * (1 - W_PRE), False), (').', 0, False)]
    elif k == 'plan': parts = [('Still: ', W_PRE, 2), (v, 1.0 - W_PRE, True), ('.', 0, False)]
    else: parts = [(ONCE_OPEN, W_PRE, 2), (v, 1.0 - W_PRE, True), ('.', 0, False)]
    ids, tg, val, w = [], [], [], []
    for txt, wt, is_val in parts:
        t = enc(txt); ids += t; tg += t if wt else [-100] * len(t); val += [int(is_val) if wt else 0] * len(t); w += [wt / len(t)] * len(t) if wt else [0.0] * len(t)
    if W_FIRST and tg[0] != -100 and sum(w[1:]) > 0: r = (1 - W_FIRST) / sum(w[1:]); w = [W_FIRST] + [x * r for x in w[1:]]
    neg = k in NEG or not v

    if W_REC and neg and not (EVF and ev and isinstance(ev, str)) and sum(w[1:]) > 0: r = W_REC / sum(w[1:]); w = [w[0]] + [x * r for x in w[1:]]
    if EVF and ev and isinstance(ev, str):   # val 3 = evidence list

        # generated conclusion began with it - the same mistake as the untrained openings of 12-26 08:00.
        e1 = enc('Evidence: '); e2 = enc(ev + '.'); ids = e1 + e2 + ids; tg = e1 + e2 + tg; val = [3] * (len(e1) + len(e2)) + val
        wh = [W_EVH] if len(e1) == 1 else [W_EVH * 0.7] + [W_EVH * 0.3 / (len(e1) - 1)] * (len(e1) - 1)
        if W_EVH1: wh = [W_EVH1] + [W_EVH2 / max(1, len(e1) - 1)] * (len(e1) - 1)
        rest = 1 - W_EVID - sum(wh)

        # kind; without it it was 0.135 and the near-miss never line reads exactly this token
        if W_DEC1 and sum(w[1:]) > 0: r = ((W_REC if (W_REC and neg) else rest - W_DEC1)) / sum(w[1:]); wd = [W_DEC1] + [x * r for x in w[1:]]
        else: wd = [x * rest for x in w]
        we = [W_EVID / len(e2)] * len(e2)

        # the question (the asked name and attribute in a forward question, the value in a reverse one). Copyable tokens get
        # W_EVCOPY each, the tokens that must come from memory share the rest of W_EVID. The rule reads only the question text.
        if W_EVCOPY:
            cp = [bool(x.strip()) and x.strip() in qc for x in (tok.decode([t]) for t in e2)]; nn = cp.count(False)
            if nn and W_EVID > W_EVCOPY * cp.count(True): we = [W_EVCOPY if c else (W_EVID - W_EVCOPY * cp.count(True)) / nn for c in cp]
        w = wh + we + wd
    # the line break that ends the conclusion is a small target (W_NL): without it free generation repeated the conclusion

    nl = enc('\n'); ids += nl; tg += nl if W_NL else [-100] * len(nl); val += [0] * len(nl); w += [W_NL / len(nl)] * len(nl)
    t = EOT; ids += t; tg += [-100] * len(t); val += [0] * len(t); w += [0.0] * len(t)
    return p + ids, [-100] * len(p) + tg, [0] * len(p) + val, [0.0] * len(p) + w
def tail_think(q, a, k, v, old, lines, now=''):
    if V3: return tail_think3(q, a, k, v, old, lines, now)[:3]
    p = U(q) + enc(think_p(now)); c = conclusion(q, a, k, v, old, lines)
    if k not in NEG and v and v in c: i = c.index(v); pre, vv, suf = c[:i], v, c[i + len(v):]
    else: pre, vv, suf = '', c, ''
    tp, tv, ts = (enc(pre) if pre else []), enc(vv), (enc(suf) if suf else []); nl = enc('\n')
    tt = tp + tv + ts + nl

    # beacons push it would be the format shortcut again
    tg = ([-100] * len(tp) + tv + [-100] * (len(ts) + len(nl))) if (k not in NEG and v and v in c) else tt
    return p + tt, [-100] * len(p) + tg, [0] * len(p) + [0] * len(tp) + [1] * len(tv) + [0] * (len(ts) + len(nl))
def tail_one(q, a, k, v, old=None):
    """One question with its answer. Returns ids, targets, value mask. With old: the same answer with the old value in its place."""
    p = U(q) + AS
    if k in NEG or not v or v not in a: pre, vv, suf = '', a, ''
    else: i = a.index(v); pre, vv, suf = a[:i], (old if old else v), a[i + len(v):]
    tp, tv, ts = (enc(pre) if pre else []), enc(vv), (enc(suf) if suf else [])
    t = tp + tv + ts + EOT
    # target = the value only (whole answer for vague / never): the wording around it is the reader's, training it lets beacons
    # lower loss by tone
    tg = t if (k in NEG or not v or v not in a) else [-100] * len(tp) + tv + [-100] * (len(ts) + len(EOT))
    return p + t, [-100] * len(p) + tg, [0] * len(p) + [0] * len(tp) + [1] * len(tv) + [0] * (len(ts) + len(EOT))
def neutral(a, k):
    return 'Value: ' + a[len('Recorded: '):] if (V3 and k in CHG and a.startswith('Recorded: ')) else a

# Sample current and past queries separately to prevent answer leakage.
PAIR = bool(os.environ.get('PAIR'))
# Field labels replace dialogue examples. Match two forms per field except the single-form field.
_FIELDS = ('district', 'start time', 'gym', 'vendor', 'team lead', 'meeting day')
NOW_BEFORE = [([f'Current {f}?', f'{f} now?'][:n], [f'Previous {f}?', f'{f} before change?'][:n])
              for f, n in zip(_FIELDS, (2, 2, 2, 1, 2, 2))]
NEUTRAL_BEFORE = [f'Previous {f}?' for f in _FIELDS]

P_SAME = float(os.environ.get('P_SAME', 0.04))
def pair_row(row):
    q, a, k, v, old = row[:5]
    m = STAMP.match(q); st = m.group(0) if m else ''; q0 = q[len(st):]
    fi = next((i for i, (n, b) in enumerate(NOW_BEFORE) if q0 in n or q0 in b), None)
    if fi is None: return row
    if k in ('once', 'repeat') and v and random.random() < P_SAME:   # never changed, asked about before: still the one value
        return [st + NEUTRAL_BEFORE[fi], random.choice(['Unchanged: {v}.', '{v}, unchanged.', 'Still: {v}.']).format(v=v), k, v, ''] + list(row[5:])
    if k not in ('change', 'changep', 'past') or not old: return row
    if random.random() < 0.5:   # ask about now: gold = the current value
        now = v if k != 'past' else old; bef = old if k != 'past' else v
        return [st + random.choice(NOW_BEFORE[fi][0]), random.choice(['Value: {v}.', 'Current: {v}.', '{v}.']).format(v=now), 'change' if k == 'past' else k, now, bef] + list(row[5:])
    now = v if k != 'past' else old; bef = old if k != 'past' else v
    return [st + random.choice(NOW_BEFORE[fi][1]), random.choice(['Previous: {v}.', 'Earlier: {v}.', '{v}.', 'Former: {v}.']).format(v=bef), 'past', bef, now] + list(row[5:])
def ev_of(e, q): return (e.get('ev') or {}).get(STAMP.sub('', q), '') if isinstance(e, dict) else ''


# So far every hole (order, whose value, exact names, the second value) was patched with one more question type; they are
# one gap: the memory was only asked to answer our few kinds of question, never to keep what was said. This task needs no
# list of question types: who, what, which character, all are in the sentence. It is NOT "store the text": one sentence
# per cue, sentences with content (a name, a place, a number) are picked CUE_W times as often as small talk.
# The picking rule is only sampling, nothing of it is in the model. The cue is the shortest opening (2-6 characters) that no
# other line of the episode shares; the line's own time stamp is not part of the cue.
CUE_N = int(os.environ.get('CUE_N', 0)); CUE_N_EMPTY = int(os.environ.get('CUE_N_EMPTY', 0)) or CUE_N; CUE_W = float(os.environ.get('CUE_W', 8))   # CUE_W: how much more often a sentence with a value / number is picked
CUE_Q = ['Retrieve the user entry starting with <{c}>.', 'Repeat the user entry starting with <{c}>.']
CUE_QE = ['Retrieve the user entry ending with <{c}>.', 'Repeat the user entry ending with <{c}>.']

CUE_QT = ['Retrieve the source sentence starting with <{c}>.', 'Repeat the source sentence starting with <{c}>.']
CUE_QTE = ['Retrieve the source sentence ending with <{c}>.', 'Repeat the source sentence ending with <{c}>.']
try:
    import vals_big as _VB; _CUE_VALS = re.compile('|'.join(map(re.escape, sorted(_VB.all_values(), key=len, reverse=True))) + r'|\d')
except Exception: _CUE_VALS = re.compile(r'\d')
_CUE_SENT = re.compile(r'[^.!?;\n]+[.!?;]?'); CUE_MAXLEN = int(os.environ.get('CUE_MAXLEN', 80))
def cue_rows(e, n, rng):
    """n rows [question, the whole sentence, 'cue', the part after the cue, '', now] for one episode."""
    # sentences, not lines (12-26 15:00, general text): a line may be a whole paragraph of an article
    L = [x.strip().rstrip('.!;') for l in e['lines'] for x in _CUE_SENT.findall(STAMP.sub('', l)) if x.strip()]; cand = []
    for l in sorted(set(L)):
        if len(l) < 6 or len(l) > CUE_MAXLEN or l.endswith('?') or L.count(l) > 1: continue

        ok = lambda i: not (0 < i < len(l) and l[i - 1].isdigit() and l[i].isdigit())
        c = next((l[:m] for m in range(2, 11) if m < len(l) - 2 and ok(m) and sum(1 for x in L if x.startswith(l[:m])) == 1), None)
        d = next((l[-m:] for m in range(2, 11) if m < len(l) - 2 and ok(len(l) - m) and sum(1 for x in L if x.endswith(l[-m:])) == 1), None)
        if c or d: cand.append((l, c, CUE_W if _CUE_VALS.search(l) else 1.0, d))
    Q, QE = (CUE_QT, CUE_QTE) if e.get('src') else (CUE_Q, CUE_QE)
    cand.sort(); out = []; first = e['qa'][0] if e.get('qa') else None; m = STAMP.match(first[0]) if first else None; st = m.group(0) if m else ''
    for _ in range(min(n, len(cand))):
        l, c, _w, d = rng.choices(cand, [x[2] for x in cand])[0]; cand = [x for x in cand if x[0] != l]


        if d and (not c or rng.random() < 0.5): out.append([st + rng.choice(QE).format(c=d), l, 'cuer', l[:-len(d)], ''] + (list(first[5:]) if first else []))
        else: out.append([st + rng.choice(Q).format(c=c), l, 'cue', l[len(c):], ''] + (list(first[5:]) if first else []))
    return out
# AE (12-26, copied from ICAE / 500xCompressor: "restore the text from the memory" is the dense objective in which every token
# needs the memory; our continuation loss only needs it in the first ~100 tokens of a segment): AE_N rows per training step.
# A row = a random span of a random segment: its first AE_K tokens are quoted in the question as the starting point (not

CUE_TRAIN = int(os.environ.get('CUE_TRAIN', 1))   # 0: finish-a-sentence rows only at eval (training on AE rows alone)
AE_N = int(os.environ.get('AE_N', 0)); AE_K = int(os.environ.get('AE_K', 8)); AE_LEN = int(os.environ.get('AE_LEN', 512))
AE_PRE = enc('<|start|>user<|message|>Repeat the source text starting with <'); AE_POST = enc('>.<|eot|>') + AS
def ae_rows(segs, n, rng):
    """n rows (ids, targets), every target exactly AE_LEN tokens (review 12-26 #P1-1: a start near the segment end gave short
    targets with a 15x per-token weight, and short segments were drawn too often). Segments are drawn by their number of valid
    starts; rows of one step overlap by less than half. An episode whose segments are all shorter gets one row as long as fits."""
    L = AE_LEN; cand = [(i, len(sg) - AE_K - L + 1) for i, sg in enumerate(segs) if len(sg) >= AE_K + L]
    if not cand:
        i = max(range(len(segs)), key=lambda j: len(segs[j])); L = len(segs[i]) - AE_K
        if L < 32: return []
        cand = [(i, 1)]; n = 1
    out, used = [], []
    for _ in range(n):
        for tr in range(40):
            i = rng.choices([c[0] for c in cand], [c[1] for c in cand])[0]; sg = segs[i]; st = rng.randrange(len(sg) - AE_K - L + 1)
            q = sg[st:st + AE_K]; t = sg[st + AE_K:st + AE_K + L]
            if '\ufffd' in tok.decode(q) or '\ufffd' in tok.decode(t[:3]): continue   # do not start inside a multi-token character
            if tr < 30 and any(i == ui and abs(st - us) < L // 2 for ui, us in used): continue
            used.append((i, st)); pr = AE_PRE + q + AE_POST; out.append((pr + t, [-100] * len(pr) + t)); break
    return out
def raw_hit(row, txt):
    """Can the row be answered from the raw text `txt`? Simple test: its value (row[3], else the answer without the final .) occurs in it."""
    if len(row) < 3 or row[2] in NEG + ('chat', 'neverl'): return False
    v = row[3] if (len(row) > 3 and row[3]) else row[1].rstrip('.'); return bool(v) and v in txt
def rawgap_k(rng, kmax):   # RAWGAP: 10 % 0, 40 % 1-2, 50 % 3..kmax (capped at kmax when it is below 3)
    u = rng.random()
    if u < 0.1 or kmax < 1: return 0
    return min(kmax, rng.choice((1, 2))) if u < 0.5 else (rng.randint(3, kmax) if kmax >= 3 else kmax)
def tail_of(qa, lines=None, e=None, segs=None, rawtxt=None):   # rawtxt (RAWGAP): text the tails read raw -> tail_of.rawok marks the rows answered from it. training: all questions of the episode in one tail; THINK_FRAC of them in the thinking format
    ids, tgt, val, wts = [], [], [], []; lens = []
    kinds = []; gists = []; rawok = []; meta = []   # meta (GIST_LEVEL): per row (question without its stamp, the value memory must hold, is a recap question)
    if CUE_N and CUE_TRAIN and isinstance(e, dict): qa = list(qa) + cue_rows(e, CUE_N if qa else CUE_N_EMPTY, random.Random(CUE_SEED + e['_i']) if (CUE_FIXED and '_i' in e) else random)   # running text without questions: more sentences
    for row in qa:
        q0_ = row[0]
        if PAIR: row = pair_row(row)
        if THINK_PLAIN and THINK_FRAC and (row[2] in ('tq', 'never') or (row[2] == 'chat' and len(row) > 5 and row[5]) or (row[2] == 'recall' and row[3] and row[3] in row[1])) and random.random() < THINK_FRAC:

            # was 3 questions behind speech on deeply merged memory). Same question, same target, behind the engine's own think prefix

            q, an, k, v = row[:4]
            if k == 'chat': an = row[5]   # 12-27 (engine run memduo4: the thought's first line refused everyday chat, speech waits for it): the conclusion the ORIGINAL model writes behind the think prefix
            if k == 'recall':
                i_ = an.index(v); p_ = U(q) + AS; tp, tv, ts = enc(an[:i_]) if i_ else [], enc(v), enc(an[i_ + len(v):]) if an[i_ + len(v):] else []
                a = p_ + tp + tv + ts + EOT; b = [-100] * len(p_) + tp + tv + [-100] * (len(ts) + len(EOT)); c = [0] * (len(p_) + len(tp)) + [1] * len(tv) + [0] * (len(ts) + len(EOT))
            else: a, b, c = tail_one(q, neutral(an, k), k, v)
            lp_ = len(U(q) + AS); np_ = U(q) + THINK_IDS
            a = np_ + a[lp_:]; b = [-100] * len(np_) + b[lp_:]; c = [0] * len(np_) + c[lp_:]; w = None
        elif THINK_FRAC and not THINK_PLAIN and row[2] not in ('cue', 'cuer') and random.random() < THINK_FRAC:
            if V3: a, b, c, w = tail_think3(*row[:5], ev_of(e, row[0]), row[5] if len(row) > 5 else '')
            else: a, b, c = tail_think(*row[:5], lines or [], row[5] if len(row) > 5 else ''); w = None
        else:
            q, an, k, v = row[:4]; note = None
            if LOOKUP_FRAC and k in ('tq', 'never') and LRNG.random() < LOOKUP_FRAC:
                ev_ = (ev_of(e, q) or find_ev(lines, an)) if k == 'tq' else ''
                if k == 'tq' and ev_: note = 'Retrieved text: ' + ev_; lookk = 'tql'
                elif k == 'never': note = 'No relevant text found.' if (LRNG.random() < 0.67 or not lines) else 'Retrieved text: ' + near_line(lines, q); an = LRNG.choice(LOOKED_TEXTS); lookk = 'neverl'
            if note is None and NEVER_SAY and k == 'never': an = random.choice(NEVER_TEXTS)
            if k == 'recall' and v and v in an:

                # says something ordinary (no question about the memory) and its reply brings up one earlier fact on its own. Target = its
                # reply from its first token through the detail `v` (it starts to bring it up and gets it right); the rest is not a target.
                i_ = an.index(v); p_ = U(q) + AS; tp, tv, ts = enc(an[:i_]) if i_ else [], enc(v), enc(an[i_ + len(v):]) if an[i_ + len(v):] else []
                a = p_ + tp + tv + ts + EOT; b = [-100] * len(p_) + tp + tv + [-100] * (len(ts) + len(EOT)); c = [0] * (len(p_) + len(tp)) + [1] * len(tv) + [0] * (len(ts) + len(EOT)); w = None
            else: a, b, c = tail_one(q, neutral(an, k), k, v); w = None
            if note is not None:
                lp_ = len(U(q)); nn_ = note_ids(note); a = a[:lp_] + nn_ + a[lp_:]; b = b[:lp_] + [-100] * len(nn_) + b[lp_:]; c = c[:lp_] + [0] * len(nn_) + c[lp_:]; row = list(row); row[2] = lookk
            if SPEAK_IDS and SPRNG.random() < SPEAK_P:   # the engine's speak prompt between the heard line (and note) and the speech header
                lp_ = len(U(q)) + (len(note_ids(note)) if note is not None else 0); sk_ = SPRNG.choice(SPEAK_VARS) if (SPEAK_VARS and SPRNG.random() < 0.5) else SPEAK_IDS; a = a[:lp_] + sk_ + a[lp_:]; b = b[:lp_] + [-100] * len(sk_) + b[lp_:]; c = c[:lp_] + [0] * len(sk_) + c[lp_:]
        if w is None:   # per-question weights: this question's target tokens share weight 1
            n = sum(1 for x in b if x != -100); w = [(1.0 / n if x != -100 else 0.0) for x in b] if n else [0.0] * len(b)
        ids += a; tgt += b; val += c; wts += w; lens.append(len(a)); kinds.append(row[2]); rawok.append(bool(rawtxt) and raw_hit(row, rawtxt)); gists.append(((e.get('gist') or {}).get(row[0], '') if isinstance(e, dict) else '') if row[2] == 'tq' else '')
        meta.append((STAMP.sub('', row[0]), (row[3] if (len(row) > 3 and row[3]) else row[1].rstrip('.')), isinstance(e, dict) and 'recap' in ((e.get('cat') or {}).get(q0_), (e.get('cat') or {}).get(row[0]))))
    na = 0
    for a, b in (ae_rows(segs, AE_N, AE_RNG) if (AE_N and segs) else []):
        n = sum(1 for x in b if x != -100); na += n
        ids += a; tgt += b; val += [0] * len(a); wts += [(1.0 / n if x != -100 else 0.0) for x in b]; lens.append(len(a)); kinds.append('ae'); gists.append(''); rawok.append(False); meta.append(('', '', False))
    tail_of.lens = lens; tail_of.ae_tokens = na; tail_of.kinds = kinds; tail_of.gists = gists; tail_of.rawok = rawok; tail_of.meta = meta
    return ids, tgt, val, wts
def load(f): return [json.loads(l) for l in open(f, encoding='utf-8')]
train, held = load(trf), load(hef)[:int(os.environ.get('NHELD', 16))]
if MOMENTS or any(x_.get('moment') for x_ in train + held):   # MOMENTS: moment episodes are prepared (on) or left out (off); never evaluated (no questions)
    train, nmo_ = moment_filter(train, MOMENTS); held = [x_ for x_ in held if not x_.get('moment')]
    print('MOMENTS', 'on:' if MOMENTS else 'off:', sum(1 for x_ in train if x_.get('moment')), 'moment episodes in the training file,', nmo_, 'left out', flush=True)
# CUE_FIXED (fit test, review 12-26): the finish-a-sentence rows of a training episode are the same at every visit and the same
# as the eval draws for the episode with that index (seed CUE_SEED + index). EVAL2 draws with CUE_SEED2: other sentences.
CUE_FIXED = bool(os.environ.get('CUE_FIXED')); CUE_SEED = int(os.environ.get('CUE_SEED', 1000)); CUE_SEED2 = int(os.environ.get('CUE_SEED2', CUE_SEED))
for i_, x_ in enumerate(train): x_['_i'] = i_
held2 = [x_ for x_ in (load(os.environ['HELD2'])[:int(os.environ.get('NHELD2', 40))] if os.environ.get('HELD2') else []) if not x_.get('moment')]   # (moment episodes have no questions to evaluate)

# needs 16-32x): in training every segment draws its ratio from this set; evals run at fixed ratios (EVAL_RATIOS), one line per
# ratio (tags EVAL, EVALr8, EVALr16 ...). RATIO_NOW = the ratios of the training forward in progress (None at eval).
RATIO_SET = [int(x) for x in os.environ.get('RATIO_SET', '').split(',') if x]; RATIO_RNG = random.Random(SEED_ALL + 3); RATIO_NOW = None
EVAL_RATIOS = [int(x) for x in os.environ.get('EVAL_RATIOS', '').split(',') if x] or [RATIO]
# STATE_SET (fixed-size state, overwrite arm): in training every episode draws how many segments' beacons stay visible
# (0 = all). EVAL_STATES: extra eval lines with that state size (tags EVALs1 ...); the plain evals always use 0.
# CUE_FIRST: eval sentences only from the first segment of an episode = the content that has to survive the rewrites.
STATE_SET = [int(x) for x in os.environ.get('STATE_SET', '').split(',') if x]; STATE_RNG = random.Random(SEED_ALL + 4)
EVAL_STATES = [int(x) for x in os.environ.get('EVAL_STATES', '').split(',') if x]; CUE_FIRST = bool(os.environ.get('CUE_FIRST')); STATE0 = STATE['segs']

# is kept at the lowest ratio, older ones at higher and higher ratios (they are re-written from the archived text at the next
# ratio when they age). In training, with probability RATIO_AGE an episode's sampled ratios are ordered that way (oldest
# segment = highest ratio); the rest stay random so every ratio is still seen at every place. EVAL_AGE=32,16,4 adds an eval
# line (tag EVALage) with exactly that schedule: last ratio for the newest segment, earlier ones for older segments.
RATIO_AGE = float(os.environ.get('RATIO_AGE', 0)); AGE_RNG = random.Random(SEED_ALL + 5)
def age_sort(r): return sorted(r, reverse=True) if (RATIO_AGE and AGE_RNG.random() < RATIO_AGE) else r
EVAL_AGE = [int(x) for x in os.environ.get('EVAL_AGE', '').split(',') if x]
RATIO_FIX = None   # eval with one ratio per segment by age: the newest segment gets the last entry
def rat(segs):
    if RATIO_FIX and not RATIO_NOW: return ([RATIO_FIX[0]] * max(0, len(segs) - len(RATIO_FIX)) + RATIO_FIX[-len(segs):]) if len(segs) else RATIO
    return RATIO_NOW if (RATIO_NOW and len(RATIO_NOW) == len(segs)) else RATIO
ISO_TAILS = bool(os.environ.get('ISO_TAILS'))   # training: one tail per question (see run)
RG_POOL = [i_ for i_, x_ in enumerate(train) if (x_.get('psrc') or x_.get('src')) in RAWGAP_SRC] if RAWGAP else []   # filler episodes: public chat / encyclopedia text only
if RAWGAP: assert ISO_TAILS, 'RAWGAP needs ISO_TAILS'; print('RAWGAP filler pool', len(RG_POOL), 'of', len(train), 'training episodes, sources', RAWGAP_SRC, '(empty: no fillers, K = k_own)' if not RG_POOL else '', flush=True)
def rawgap_draw(e, ei, segs):
    """One draw per training episode: {'K', 'own': k_own, 'fill': [token ids of each filler segment], 'rows': [(its 'tq' rows that the segment
    answers, its lines)], 'tag'}. A pool episode is skipped if it is this episode or an earlier filler by content (distract_meta key, or the
    same first 3 lines), or shares a question with them: then no 'never' question of the episode is answered by a filler, and no question
    has one answer in memory and another in the raw text. Fewer than K - k_own fillers if 30 tries find none (the tag shows it)."""
    K = rawgap_k(RGRNG, RAWGAP_MAX); ko = min(K, max(0, len(segs) - 1)); m = distract_meta(e, ei); taken = m['never'] | m['qall']; l3 = lambda x: ('l3', hash('\n'.join(x.get('lines', [])[:3])))
    if not RG_POOL: K = ko
    fill, rows, used, keys, tot = [], [], {ei}, {m['key'], l3(e)}, sum(len(s) for s in segs)
    for _ in range(K - ko):
        for tr in range(30):
            j = RGRNG.choice(RG_POOL); f = train[j]; fm = distract_meta(f, j)
            if j in used or fm['key'] in keys or l3(f) in keys or (taken & fm['qall']): continue
            sp = []; fs = segments(f['lines'], f.get('replies'), f.get('fixed'), sp)
            if not fs or (RAWGAP_TOK and tot + len(fs[0]) > RAWGAP_TOK): continue
            txt = tok.decode(fs[0], clean_up_tokenization_spaces=False); qr = [r for r in (f.get('qa') or []) if len(r) > 3 and r[2] == 'tq' and raw_hit(r, txt)]
            fill.append(fs[0]); rows.append((RGRNG.sample(qr, min(len(qr), RAWGAP_Q)), f['lines'][:sp[0][1] + 1])); used.add(j); keys |= {fm['key'], l3(f)}; taken |= fm['qall']; tot += len(fs[0]); break
    return {'K': K, 'own': ko, 'fill': fill, 'rows': rows, 'tag': f'{K}:{ko}+{len(fill)}'}
def tail_rawgap(e, segs, rg):
    """tail_of for a RAWGAP draw: the episode's rows (those answered by its own raw-visible segments marked in tail_of.rawok; restore rows only
    from the segments that stay memory, a restore row that reads its text raw is a copy) + the fillers' rows (kind 'tqr', no cue / restore rows)."""
    ko = rg['own']; nm = len(segs) - ko; txt = '\n'.join(tok.decode(s_, clean_up_tokenization_spaces=False) for s_ in segs[nm:]) if ko else None
    ti, tt, tv, tw = tail_of(e['qa'], e['lines'], e, segs[:nm], rawtxt=txt); ti, tt, tv, tw = list(ti), list(tt), list(tv), list(tw)
    lens, kinds, gists, rawok, na = list(tail_of.lens), list(tail_of.kinds), list(tail_of.gists), list(tail_of.rawok), tail_of.ae_tokens; meta = list(tail_of.meta)
    for qr, ln in rg['rows']:
        if not qr: continue
        a, b, c, w = tail_of(qr, ln); ti += a; tt += b; tv += c; tw += w; nr = len(tail_of.lens)
        lens += tail_of.lens; kinds += ['tqr'] * nr; gists += [''] * nr; rawok += [True] * nr; meta += tail_of.meta
    tail_of.lens = lens; tail_of.kinds = kinds; tail_of.gists = gists; tail_of.rawok = rawok; tail_of.ae_tokens = na; tail_of.meta = meta
    return ti, tt, tv, tw
FREE = {}   # filled by run() at eval: 'strict' = every token from the first word of the conclusion through the main value is
# top-1, which is exactly what greedy free generation writes; 'tok0' = the first word it would write
REFUSE0 = enc('No record')[0]
def run(segs, tail_ids, tail_tgt, mode='beacon', lm=True, grad=True, tail_val=None, tgaps=None, tail_w=None):
    """mode beacon: segs compressed; raw: segs as plain text before the tail; none: tail only. Returns (answer CE, LM CE, first-token acc list)."""
    if mode == 'beacon':
        if ISO_TAILS and grad:
            assert sum(getattr(tail_of, 'lens', [])) == len(tail_ids), 'ISO_TAILS: tail lengths do not match the tail'
        if ISO_TAILS and grad:
            # review 12-26 18:36: with all questions and their gold answers chained in one tail a later question can read the
            # earlier answers (a way around the memory), while the eval asks every question alone. Here every question is its
            # own tail behind the same memory: sees sys + beacons + itself, positions as if it were alone (build_tails).
            parts, c = [], 0
            for L in tail_of.lens: parts.append(tail_ids[c:c + L]); c += L
            if MO_NOW is not None: run.rawlast = 0; run.fill = MO_NOW   # MOMENTS: the raw rest of the earlier lines + the trunk, one block behind the memory that both rows read
            elif RAWGAP: run.rawlast = RG_NOW['own'] if RG_NOW else 0; run.fill = RG_NOW['fill'] if RG_NOW else None   # rawlast: False / True (RAW_LAST_P) or the number of own trailing segments the tails read raw
            else: run.rawlast = bool(RAW_LAST_P) and len(segs) >= 2 and RLRNG.random() < RAW_LAST_P; run.fill = None
            ids, pos, mf, ms, gate, _ = build_tails(segs, parts, run.rawlast, run.fill); sp = build_tails.sp; c = build_tails.n0
            if not getattr(run, 'mchecked' if MO_NOW is not None else 'checked', False):
                # raw-visible text (RAW_LAST_P / RAWGAP: the last nr_ own segments and the fillers in f0_..n0_) is the exception: every tail must see all of it and none of those segments' beacons
                nr_ = int(run.rawlast); nm_ = len(segs) - nr_; n0_ = c; f0_ = n0_ - sum(len(x) for x in (run.fill or [])); rawc = torch.zeros(len(ids), dtype=torch.bool, device=dev); rawv = rawc.clone()
                for i in range(len(segs)): (rawc if i < nm_ else rawv)[torch.tensor(sp[('rawidx', i)], device=dev)] = True
                rawa = rawc | rawv; rawv[f0_:n0_] = True
                assert not mf[f0_:, rawc].any() and not ms[f0_:, rawc].any(), 'a tail sees raw text'
                assert mf[n0_:, rawv].all() and not mf[f0_:n0_, n0_:].any(), 'a tail misses raw-visible text, or a filler sees a tail'
                c_ = n0_
                for L in tail_of.lens: assert not mf[c_:c_ + L, n0_:c_].any() and not mf[c_:c_ + L, c_ + L:].any(), 'a tail sees another tail'; c_ += L
                beac = torch.zeros(len(ids), dtype=torch.bool, device=dev)
                for i in range(len(segs)): beac[torch.tensor(sp[('beaidx', i)], device=dev)] = True
                vis = torch.zeros(len(ids), dtype=torch.bool, device=dev)   # the beacons a tail must see: all, or those of the last STATE['segs'] segments
                for i in range(len(segs)):
                    if i < nm_ and (not STATE['segs'] or i >= len(segs) - STATE['segs']): vis[torch.tensor(sp[('beaidx', i)], device=dev)] = True
                assert mf[f0_:, vis].all(), 'a tail misses beacons in the global layers'
                assert not mf[f0_:, beac & ~vis].any(), 'a tail sees beacons that left the state'
                assert int(rawa.sum()) == sum(len(x) for x in segs) and int(beac.sum()) == sum(max(1, len(x) // (rat(segs)[i_] if isinstance(rat(segs), list) else RATIO)) for i_, x in enumerate(segs)) and not (rawa & beac).any()
                setattr(run, 'mchecked' if MO_NOW is not None else 'checked', True); print('ISO_TAILS mask check passed' + (' (moment episode, rows ' + ','.join(tail_of.kinds) + ')' if MO_NOW is not None else '') + ': interleave', INTERLEAVE, 'state', STATE['segs'], 'tails', len(tail_of.lens), 'lengths', tail_of.lens[:6], 'sequence', len(ids), *(('raw-visible own segments', nr_, 'filler tokens', n0_ - f0_) if (nr_ or n0_ > f0_) else ()), flush=True)
        else: ids, pos, mf, ms, gate, sp = build(sys_ids, segs, rat(segs) if (grad or RATIO_FIX) else RATIO, BEA, tail=tail_ids, dev=dev)
        if AGE:
            if tgaps is not None: gaps = tgaps
            elif grad: gaps = {s: int(math.exp(random.random() * math.log(20001))) - 1 for s in range(1, len(segs) + 1)}
            else: gaps = {s: EVAL_GAP for s in range(1, len(segs) + 1)} if EVAL_GAP else None
            G.age_F = age_matrix(sp, len(ids), gaps, dev=dev)
    elif mode == 'raw': ids, pos, mf, ms, gate, sp = build(sys_ids, [], RATIO, BEA, tail=sum(segs, []) + tail_ids, dev=dev)
    elif mode == 'keep':
        G.age_F = None   # baseline: per segment keep the len/RATIO most surprising raw tokens (plain causal pass to score them)
        keep = []
        with torch.no_grad():
            for sg in segs:
                t = torch.tensor(sys_ids + sg, device=dev); p = torch.arange(len(t), device=dev); a, b = causal_masks(len(t), G.tc.sliding_window, dev)
                lp = torch.log_softmax(G.logits(G.hidden(t, p, a, b)), -1); n0 = len(sys_ids)
                sur = -lp[n0 - 1:-1].gather(1, t[n0:, None])[:, 0]; keep.append(torch.topk(sur, max(1, len(sg) // RATIO)).indices.tolist())
        ids, pos, mf, ms, gate, sp = build_keep(sys_ids, segs, keep, tail_ids, dev=dev)
    else: ids, pos, mf, ms, gate, sp = build(sys_ids, [], RATIO, BEA, tail=tail_ids, dev=dev)
    if mode != 'beacon' and AGE: G.age_F = None
    if ORDER:   # tgaps carries the episode's times here (one episode = one draw, also for the tails rebuilt below)
        otm = (tgaps if tgaps is not None and len(tgaps) == len(segs) + 1 else order_times(len(segs), ORNG if grad else None, ORDER_SEG_H, ORDER_GAP, EVAL_GAP)) if mode == 'beacon' else None
        if mode == 'beacon' and grad and ISO_TAILS and getattr(run, 'fill', None) and not (tgaps is not None and len(tgaps) == len(segs) + 1):   # RAWGAP, drawn times: the fillers were heard after the memory, "now" moves on by one drawn segment length each (stamped episodes keep their own "now", which is never before the last segment)
            otm = list(otm[:-1]) + [otm[-1] + sum(math.exp(ORNG.uniform(math.log(ORDER_SEG_H[0]), math.log(ORDER_SEG_H[1]))) for _ in run.fill)]
        if mode != 'beacon': G.order = None
        elif not MERGE: set_order(segs, sp, len(ids), otm)
    if DISTRACT:   # one draw per run(): the UNSURE / tails rebuilds below read the same blocks (same memory part, same first question row).
        # Stays set after a training run() (checkpointed layers recompute in backward); the training loop clears it after backward().
        G.distract = None; run.dis = '0/0'; run.harv = None
        if mode == 'beacon' and len(segs) and DPOOL and DCUR and (grad or EVAL_DISTRACT) and MO_NOW is None:   # MOMENTS: no distractor columns on moment rows
            rng_ = DRNG if grad else random.Random(SEED_ALL + 16); nb_ = (int(math.exp(rng_.uniform(0, math.log(1 + DISTRACT_MAX)))) - 1) if grad else EVAL_DISTRACT
            blk_ = distract_pick(DPOOL, DCUR, nb_, rng_, DISTRACT_TOK)
            if blk_: G.distract = distract_build(blk_, rng_, float(otm[-1]) if ORDER else 0.0, ORDER, max(sp[(kk_, i_)][1] for kk_ in ('raw', 'bea') for i_ in range(len(segs))), dev, G.W.dtype); run.dis = f"{len(blk_)}/{len(G.distract['count'])}"
    if MERGE:   # stays set until the next forward: checkpointed layers recompute in backward
        lev_ = (sample_lev(len(segs)) if grad else (lev_table(len(segs), {len(segs): MERGE_EVAL}) if MERGE_EVAL else None)) if (mode == 'beacon' and len(segs)) else None
        if lev_ and getattr(run, 'rawlast', False) and grad: lev_[-int(run.rawlast):] = [[0] * len(r_) for r_ in lev_[-int(run.rawlast):]]   # the raw last segment(s) have no memory to merge
        G.merge_plan = merge_plan(sp, len(segs), len(ids), lev_, dev=dev) if lev_ else None; run.lev = [r_[-1] for r_ in lev_] if lev_ else []
        if ORDER and mode == 'beacon': set_order(segs, sp, len(ids), otm)
        run.uns = ''
        if UNSURE and grad and ISO_TAILS and MO_NOW is None and lev_ and (max(run.lev) >= UNSURE_MINLEV or (UNSURE_L3 and max(run.lev) == UNSURE_MINLEV - 1)) and getattr(tail_of, 'kinds', None) and len(tail_of.kinds) == len(tail_of.lens):
            deep_ = max(run.lev) >= UNSURE_MINLEV; thr_ = UNSURE_THR if deep_ else UNSURE_L3
            with torch.no_grad():
                lo_ = len(ids) - len(tail_ids); lp_ = torch.log_softmax(G.logits(G.hidden(ids, pos, mf, ms, gate)[lo_ - 1:-1]), -1)
            tg_all = torch.tensor(tail_tgt, device=dev); nll_ = -lp_.gather(1, tg_all.clamp(min=0)[:, None])[:, 0]; del lp_
            rows_, c_, ces, cand = [], 0, [], []; cemap = {}; rk_ = getattr(tail_of, 'rawok', None) or [False] * len(tail_of.lens)   # rawok (RAWGAP): the answer is in raw text it reads -> exact target, never swapped
            gi_ = getattr(tail_of, 'gists', None) or [''] * len(tail_of.lens); mt_ = getattr(tail_of, 'meta', None) or [('', '', False)] * len(tail_of.lens); glev = []   # glev (GIST_LEVEL): rows whose target becomes the gist because of their depth
            stx_ = [tok.decode(s_, clean_up_tokenization_spaces=False) for s_ in segs] if (GIST_LEVEL and deep_) else []
            for ri, (L_, k_) in enumerate(zip(tail_of.lens, tail_of.kinds)):
                pi, pt = list(tail_ids[c_:c_ + L_]), list(tail_tgt[c_:c_ + L_]); pw = list(tail_w[c_:c_ + L_]) if tail_w is not None else None
                if k_ == 'tq' and not rk_[ri] and not mt_[ri][2]:   # a recap question keeps its own answer at any depth
                    msk = tg_all[c_:c_ + L_] != -100; ce_ = float(nll_[c_:c_ + L_][msk].mean()) if bool(msk.any()) else 0.0; ces.append(round(ce_, 2))
                    if GIST_LEVEL and deep_ and gi_[ri]:
                        if gist_by_level(gist_depth(mt_[ri][1], stx_, run.lev), mt_[ri][0], True): glev.append(ri)
                    elif ce_ > thr_ and URNG.random() < UNSURE_P: cand.append(ri); cemap[ri] = ce_
                rows_.append([pi, pt, pw]); c_ += L_
            sw = len(cand) + len(glev); ng = 0
            if cand or glev:
                npre = {ri: next(i_ for i_, x_ in enumerate(rows_[ri][1]) if x_ != -100) for ri in cand + glev}; gtok = {ri: enc(GIST_PRE + gi_[ri]) for ri in cand if gi_[ri]} if not GIST_BY_CE else {}
                if gtok:
                    pg = [rows_[ri][0][:npre[ri]] + gtok[ri] if ri in gtok else rows_[ri][0] for ri in range(len(rows_))]
                    with torch.no_grad():
                        ig, pg_, mfg, msg, gg, _ = build_tails(segs, pg, run.rawlast, run.fill); G.merge_plan = merge_plan(build_tails.sp, len(segs), len(ig), lev_, dev=dev)
                        if ORDER: set_order(segs, build_tails.sp, len(ig), otm)
                        lo_g = len(ig) - sum(len(x) for x in pg); lpg = torch.log_softmax(G.logits(G.hidden(ig, pg_, mfg, msg, gg)[lo_g - 1:-1]), -1)
                    cg = 0; flat = torch.tensor(sum(pg, []), device=dev); nllg = -lpg.gather(1, flat[:, None])[:, 0]; del lpg; gce = {}
                    for ri, x in enumerate(pg):
                        if ri in gtok: seg_ = nllg[cg + npre[ri] + NGP:cg + len(x)]; gce[ri] = float(seg_.mean()) if len(seg_) else 9.9
                        cg += len(x)
                else: gce = {}
                for ri in cand + glev:
                    if ri in glev or ((deep_ and gi_[ri] and cemap[ri] <= GIST_BY_CE) if GIST_BY_CE else (ri in gce and gce[ri] <= UNSURE_THR_G)): uids = enc(GIST_PRE + gi_[ri] + ', ' + URNG.choice(GIST_TAILS)) + EOT; ng += ri not in glev
                    else: uids = enc(URNG.choice(UNSURE_TEXTS)) + EOT
                    rows_[ri][0] = rows_[ri][0][:npre[ri]] + uids; rows_[ri][1] = [-100] * npre[ri] + uids
                    if rows_[ri][2] is not None: rows_[ri][2] = [0.0] * npre[ri] + [1.0 / len(uids)] * len(uids)
            parts2 = [r_[0] for r_ in rows_]; tgt2 = sum((r_[1] for r_ in rows_), []); w2 = sum((r_[2] for r_ in rows_), []) if tail_w is not None else []
            run.uns = f'{sw}/{len(ces)}' + (f'g{ng}' if sw else '') + (f'L{len(glev)}' if GIST_LEVEL else '')   # L<n>: targets that are a gist by level
            if os.environ.get('UNSURE_LOG'): print('UNS', json.dumps({'lev': run.lev, 'ce': ces, 'swapped': sw, 'with_gist': ng, 'gist_level': len(glev), 'rawlast': int(getattr(run, 'rawlast', False)), 'gist_have': len(gtok) if cand else 0, 'gist_ce': [round(x, 2) for x in gce.values()] if cand else []}), flush=True)
            if sw:
                tail_ids = sum(parts2, []); tail_tgt = tgt2; tail_w = w2 if tail_w is not None else None; parts = parts2
                ids, pos, mf, ms, gate, _ = build_tails(segs, parts2, run.rawlast, run.fill); sp = build_tails.sp
                G.merge_plan = merge_plan(sp, len(segs), len(ids), lev_, dev=dev)
                if ORDER: set_order(segs, sp, len(ids), otm)
    if READER_KL:
        run.klref = None; run.rkl = None
        if grad and mode == 'beacon' and ISO_TAILS and getattr(tail_of, 'kinds', None) and len(tail_of.kinds) == len(parts) and 'chat' in tail_of.kinds:
            # READER_KL reference: what it says on the chat rows with the reader switched off. One forward without gradient of the same
            # memory + the chat rows only (a tail reads sys, memory and itself, so its rows are the same as in the full sequence), with
            # its own merge plan / ORDER terms as in the gist forward above; the full sequence's are put back for the loss forward.
            ck_ = [ri for ri, k_ in enumerate(tail_of.kinds) if k_ == 'chat']; off_ = [0]
            for p_ in parts: off_.append(off_[-1] + len(p_))
            tk_ = sum((list(tail_tgt[off_[ri]:off_[ri + 1]]) for ri in ck_), [])
            if any(x_ != -100 for x_ in tk_):
                mp0_, or0_ = getattr(G, 'merge_plan', None), getattr(G, 'order', None); G.reader_on = False
                try:
                    with torch.no_grad():
                        ik, pk, mfk, msk, gk, _ = build_tails(segs, [parts[ri] for ri in ck_], run.rawlast, run.fill)
                        if MERGE: G.merge_plan = merge_plan(build_tails.sp, len(segs), len(ik), lev_, dev=dev) if lev_ else None
                        if ORDER: set_order(segs, build_tails.sp, len(ik), otm)
                        tgk = torch.full((len(ik),), -100, dtype=torch.long, device=dev); tgk[len(ik) - len(tk_):] = torch.tensor(tk_, device=dev)
                        lp0 = torch.log_softmax(G.logits(G.hidden(ik, pk, mfk, msk, gk)[(tgk != -100).roll(-1)]), -1)
                finally:   # the loss forward and its recomputation in backward read these
                    G.reader_on = True
                    if MERGE: G.merge_plan = mp0_
                    if ORDER: G.order = or0_
                km_ = torch.zeros(len(ids), dtype=torch.bool, device=dev); lo_k = len(ids) - len(tail_ids)
                for ri in ck_: km_[lo_k + off_[ri]:lo_k + off_[ri + 1]] = torch.tensor([x_ != -100 for x_ in tail_tgt[off_[ri]:off_[ri + 1]]], device=dev)
                run.klref = (lp0, km_)
    rdm = None   # g38
    if RD_DETACH and READER and grad and mode == 'beacon':   # g38 only the training loss forward; every other G.hidden call leaves G.rd_detach None
        # g38 [sys][seg + beacons ...] is the front of both layouts (build / build_tails); behind it come the filler block (ISO_TAILS: RAWGAP
        # g38 fillers or the moment block, no raw-text loss there) and the tails. True on the non-beacon rows of the front.
        rdm = gate == 0; rdm[len(ids) - len(tail_ids) - (sum(len(x_) for x_ in (run.fill or [])) if ISO_TAILS else 0):] = False   # g38
        assert int(rdm.sum()) == len(sys_ids) + sum(len(x_) for x_ in segs) and all(bool(rdm[torch.tensor(sp[('rawidx', i_)], dtype=torch.long, device=dev)].all()) for i_ in range(len(segs))), 'READER_LM_DETACH: the mask is not [sys] + the raw rows of the segments'   # g38
    if READER and grad and not getattr(run, 'rchecked', False):   # once per run: the two LoRAs' rows share nothing and cover the sequence
        wm_, rm_ = lora_rows(gate, len(ids)); nw_ = int(gate.nonzero().numel()) if gate is not None else 0; nr_r = int((gate == 0).nonzero().numel()) if gate is not None else len(ids)   # counted the way LoRA4.forward picks its rows
        assert not bool((wm_ & rm_).any()) and bool((wm_ | rm_).all()) and nw_ == int(wm_.sum()) and nr_r == int(rm_.sum()) and nw_ + nr_r == len(ids), 'writer and reader LoRA rows overlap or miss rows'
        run.rchecked = True; print('READER_LORA mask check passed: writer (beacon) rows', nw_, 'reader rows', nr_r, 'sequence', len(ids), 'beacon tokens', int((ids == BEA).sum()), 'reader params', sum(p.numel() for p in rparams), *(('rd_detach rows', int(rdm.sum())) if rdm is not None else ()), flush=True)   # g38
    n = len(ids); tgt = torch.full((n,), -100, dtype=torch.long, device=dev); lo = n - len(tail_ids)
    tgt[lo:] = torch.tensor(tail_tgt, device=dev)
    lmt = torch.full((n,), -100, dtype=torch.long, device=dev); lm_src, lm_tgt = [], []
    if lm and mode == 'beacon':
        for i in range(1, len(segs)):
            if INTERLEAVE: r_ = sp[('rawidx', i)]; lm_src += r_[:-1]; lm_tgt += r_[1:]
            else: a, b = sp[('raw', i)]; lmt[a + 1:b] = ids[a + 1:b]
    if DISTRACT and grad and mode == 'beacon' and len(segs) and MO_NOW is None: G.harvest = {'idx': torch.tensor(sum((sp[('beaidx', i_)] for i_ in range(len(segs))), []), device=dev)}   # the loss forward stashes K0 / V of its beacon columns
    with torch.set_grad_enabled(grad):
        h = G.hidden(ids, pos, mf, ms, gate, ckpt=grad, rd_detach=rdm)   # g38
        if DISTRACT and G.harvest is not None:   # off before backward (the recomputed layers must not stash again); straight to the CPU in float16, detached
            hv_ = G.harvest; G.harvest = None; gl_ = sorted(x_ for x_ in hv_ if x_ != 'idx')
            run.harv = {'k': torch.stack([hv_[x_][0] for x_ in gl_]).to('cpu', torch.float16), 'v': torch.stack([hv_[x_][1] for x_ in gl_]).to('cpu', torch.float16), 'nb': [len(sp[('beaidx', i_)]) for i_ in range(len(segs))],
                        'src': [beacon_src(s_, sp[('rawidx', i_)], sp[('beaidx', i_)], HU, AS) for i_, s_ in enumerate(segs)] if ORDER else None}; del hv_
        sel = (tgt != -100).roll(-1); ha = h[sel]; lg = G.logits(ha); ya = tgt.roll(-1)[sel]
        if tail_w is not None and V3:   # per-question loss: weights sum to 1 per question; mean over questions
            wv = torch.zeros(n, device=dev); wv[lo:] = torch.tensor(tail_w, device=dev); ws = wv.roll(-1)[sel]
            ce = (torch.nn.functional.cross_entropy(lg, ya, reduction='none') * ws).sum() / ws.sum().clamp_min(1e-6)
        else: ce = torch.nn.functional.cross_entropy(lg, ya)
        if READER_KL and run.klref is not None:   # KL(reader off || reader on), mean over the chat rows' answer tokens; the same rows in the same order as the reference
            lp0, km_ = run.klref; run.klref = None; lp1 = torch.log_softmax(G.logits(h[km_.roll(-1)]), -1); run.rkl = (lp0.exp() * (lp0 - lp1)).sum(-1).mean(); del lp0, lp1
        first = []
        if not grad and tail_val is not None:   # per question: value CE and whether every value token is top-1
            vm = torch.zeros(n, dtype=torch.long, device=dev); vm[lo:] = torch.tensor(tail_val, device=dev)
            vall = vm.roll(-1)[sel]; vsel = vall == 1; ok = (lg.argmax(-1) == ya); lpv = -torch.nn.functional.cross_entropy(lg, ya, reduction='none')
            j0 = torch.nonzero((vall == 1) | (vall == 2)).flatten().tolist(); j1 = [j for i, j in enumerate(j0) if j == j0[0] + i]   # decision: opening + main value
            je = torch.nonzero(vall == 3).flatten().tolist()   # evidence list (given the gold list, strict / tok0 are upper bounds)
            FREE.update(strict=int(all(ok[j].item() for j in j1)), tok0=int(lg[j0[0]].argmax()), ev_ok=int(all(ok[j].item() for j in je)) if je else -1)
            idx = torch.nonzero(vsel).flatten().tolist(); runs = []
            for j in idx:
                if runs and j == runs[-1][-1] + 1: runs[-1].append(j)
                else: runs.append([j])
            first = [(int(all(ok[j].item() for j in r)), -sum(lpv[j].item() for j in r) / len(r), int(all(ok[j].item() for j in r[:3]))) for r in runs]
        lmce = torch.zeros((), device=dev)
        if lm and mode == 'beacon' and ((lmt != -100).any() or lm_src):
            if lm_src: idx = torch.tensor(lm_src, device=dev); ty = ids[torch.tensor(lm_tgt, device=dev)]
            else: s2 = (lmt != -100).roll(-1); idx = torch.nonzero(s2).flatten(); ty = lmt.roll(-1)[idx]
            pm = torch.randperm(len(idx), device=dev, generator=LM_GEN)[:1024]; idx, ty = idx[pm], ty[pm]   # subsample: logits over 200k vocab are big
            lmce = torch.nn.functional.cross_entropy(G.logits(h[idx]), ty)
    return ce, lmce, first
# NO_FULL: the no-memory and full-text columns of this eval set are already known (they do not move with training)
EVAL_DONE = {(t, 'full') for t in ('EVAL', 'EVALEMA', 'EVAL2', 'EVAL2EMA', 'TRAINEVAL')} if os.environ.get('NO_FULL') else {('EVALEMA', 'full'), ('EVAL2EMA', 'full')} | {(f'EVALr{r_}', 'full') for r_ in (2, 4, 8, 16, 32, 64)}   # full-text / no-memory columns do not depend on the writer or the ratio
FREE_CHECK = int(os.environ.get('FREE_CHECK', 0))
# compare with thinkfree (a different token split of the same text would make thinkfree too low, never too high)
def dec_part(gen):
    g = gen.split('<|eom|>')[0].split('\n')[0]
    return (g.split('.', 1)[1] if '.' in g else '') if g.startswith('Evidence:') else g
FREE_ALL = bool(os.environ.get('FREE_ALL'))   # quick sets of a few dozen questions: generate every conclusion
FREE_SINGLE = ('nevern',)   # generated one by one: the multi-tail pass is not token-identical, and this cell decides
FREE_KINDS = CHG + ('past', 'plan', 'nevern', 'who')   # always generated at eval; the other kinds only a sample of FREE_CHECK
def content_ok(k, v, old, gen):
    """Score a freely generated conclusion by value and temporal role. Inspect third-value errors manually."""
    g = dec_part(gen)
    if k in NEG or not v: return int(g.startswith('No record'))
    if g.startswith('No record') or v not in g or (not v.endswith(' and a half') and v + ' and a half' in g and g.count(v) == g.count(v + ' and a half')): return 0
    has_old = bool(old) and old in g; first = (not has_old) or g.index(v) < g.index(old)
    bef = re.search('(?:Previous|Earlier|Former)[^,.()]{0,8}' + re.escape(v), g) is not None; now = re.search('Current[^,.()]{0,8}' + re.escape(v), g) is not None
    if k == 'past': return int(bef or (first and not now))    # the asked (old) value marked as before, or first and not called current
    if k in CHG: return int(now or (first and not bef))       # the current value marked as now, or first and not called old
    return int(first)                                        # unchanged facts and plans: the value, not the plan's candidate
GEN_CACHE = bool(os.environ.get('GEN_CACHE'))   # generation with a key/value cache (beacon_lib.gen_tokens); FREE_VERIFY compares it with the plain path
@torch.no_grad()
def greedy_think(segs, q, now, tg, n=18, plain=False):
    head = U(q) + enc(think_p(now)); out = []
    if DISTRACT: G.distract = None
    if GEN_CACHE and not AGE and not ORDER and not plain:   # ORDER: the cache path has no age / source terms, so every token is a full pass
        for nx in gen_tokens(G, sys_ids, segs, RATIO, BEA, head, n, dev=dev):
            if nx in EOT or nx == EOM: break
            out.append(nx)
            if '\n' in tok.decode(out[-1:]): break
        return tok.decode(out).strip()
    for _ in range(n):
        ids, pos, mf, ms, gate, sp = build(sys_ids, segs, RATIO, BEA, tail=head + out, dev=dev)
        if AGE: G.age_F = age_matrix(sp, len(ids), tg, dev=dev)
        if ORDER: set_order(segs, sp, len(ids), tg)
        nx = int(G.logits(G.hidden(ids, pos, mf, ms, gate)[-1:])[0].argmax())
        if nx in EOT or nx == EOM: break
        out.append(nx)
        if '\n' in tok.decode(out[-1:]): break
    if ORDER: G.order = None
    return tok.decode(out).strip()
EOM = enc('<|eom|>')[0]
def build_tails(segs, tails, rawlast=False, fill=None):
    """One sequence with several tails behind the same memory (12-26: a generated conclusion took 9 s because every token
    recomputed the whole episode for one question; an eval point took 25-30 min). Every tail sees sys, the beacons and
    itself, never another tail, and has the positions it would have alone - same rules as beacon_lib.build with one tail.
    Returns ids, pos, mask_full, mask_swa, gate, index of each tail's last token."""
    ids, kind, seg, pos, sp_, p0 = layout(sys_ids, segs, rat(segs), BEA); build_tails.sp = sp_; f0 = len(ids)
    # fill (RAWGAP): raw segments of other episodes between the memory and the tails, no beacons, not in the spans. One block with segment
    # number len(segs) (the tails move up by one): its rows read sys, the memory like a tail (so merge plan / ORDER / DISTRACT take them
    # as question rows), the raw-visible own segments and the block itself; every tail reads the whole block. n0 = first tail row.
    for f_ in (fill or []): pos += list(range(p0, p0 + len(f_))); ids += list(f_); kind += [1] * len(f_); seg += [len(segs)] * len(f_); p0 += len(f_)
    ends = []; n0 = build_tails.n0 = len(ids); off = 1 if fill else 0
    for j, t in enumerate(tails):
        pos += list(range(p0, p0 + len(t))); ids += list(t); kind += [1] * len(t); seg += [len(segs) + off + j] * len(t); ends.append(len(ids) - 1)
    n = len(ids); K = torch.tensor(kind, device=dev); S = torch.tensor(seg, device=dev); P = torch.tensor(pos, device=dev)
    causal = P[:, None] >= P[None, :]; sysk = (K == 0)[None, :]
    same = (S[:, None] == S[None, :]) & (K[None, :] != 0); own_ok = same & ~((K[:, None] == 1) & (K[None, :] == 2))
    oldbea = (K[None, :] == 2) & (S[None, :] < S[:, None]); base = causal & (sysk | own_ok)
    if STATE['segs']: Sr = S.clamp(max=len(segs)); oldbea = oldbea & (S[None, :] >= Sr[:, None] - STATE['segs'])   # every tail reads as segment len(segs)
    if rawlast:   # deployment shape (12-27, memrun1): the last segment is still raw text in the context window and has no memory yet -
        # the tails read its raw tokens (all layers, sliding ones within the window) and not its beacons
        # rawlast = True or a number (RAWGAP): the last int(rawlast) segments
        L_ = len(segs) - int(rawlast); tl = (S[:, None] >= len(segs)); rv = (S[None, :] >= L_) & (S[None, :] < len(segs)); last_raw = tl & (K[None, :] == 1) & rv; oldbea = oldbea & ~(tl & rv)
    mf = base | (causal & oldbea); mf[K == 0] = causal[K == 0] & sysk.expand(n, n)[K == 0]
    near = (P[:, None] - P[None, :]) < G.tc.sliding_window; ms = base & near; ms[K == 0] = (causal & near)[K == 0] & sysk.expand(n, n)[K == 0]
    if rawlast: mf = mf | (causal & last_raw); ms = ms | (causal & last_raw & near)
    if n0 > f0: mf[n0:, f0:n0] = True; ms[n0:, f0:n0] = near[n0:, f0:n0]   # tails x filler block (every filler position is before every tail position); slices, no new (n, n) tensor
    return torch.tensor(ids, device=dev), P, mf, ms, (K == 2).float(), ends


# an answer in the episode = kind 'tq', 1/3 asked about another text = 'never'), greedy, with the key/value cache, at each

# wrong by plain containment): numerals are normalised, and an answer also counts when every number of the gold answer and
# at least half of its two-character pieces are in the reply.
# English scoring assumes decimal digits. Omit the original character-based numeral conversion.
def _norm(x):
    return re.sub(r'[\s,.;:!?"<>()]', '', x)

def lenient_ok(gold, gen):
    g, r = _norm(gold.rstrip('.')), _norm(gen)
    if g and g in r: return True
    if re.search(r'\b(?:hundred|thousand|million|billion)\b', gold, re.I): return False
    nums = re.findall(r'\d+', g); rn = re.findall(r'\d+', r)
    if nums: return all(n in rn for n in nums)   # an answer with numbers: every number must be there
    bi = [g[i:i + 2] for i in range(len(g) - 1)]
    return len(g) >= 3 and sum(b in r for b in bi) * 3 >= len(bi) * 2   # no numbers: two thirds of its two-character pieces
FREEQ_N = int(os.environ.get('FREEQ_N', 0)); FREEQ_RATIOS = [int(x) for x in os.environ.get('FREEQ_RATIOS', '4,16').split(',') if x]
@torch.no_grad()
def freeq(step):
    global RATIO
    rng = random.Random(7); rows = [(i, j, r) for i, e in enumerate(held) for j, r in enumerate(e['qa']) if r[2] in ('tq', 'never')]; rng.shuffle(rows)
    pick = [x for x in rows if x[2][2] == 'tq'][:FREEQ_N * 2 // 3]; pick += [x for x in rows if x[2][2] == 'never'][:FREEQ_N - len(pick)]
    R0 = RATIO; S0 = STATE['segs']; STATE['segs'] = STATE0
    if DISTRACT: G.distract = None
    if MERGE: G.merge_plan = None   # generation with the key/value cache: unmerged memory only (the cache path has no merged columns yet)
    def gen_plain(segs, head, n, tm):   # ORDER: no cache (it has no age / source terms): the whole sequence again for every token
        out = []
        for _ in range(n):
            ids, pos, mf, ms, gate, sp = build(sys_ids, segs, RATIO, BEA, tail=list(head) + out, dev=dev); set_order(segs, sp, len(ids), tm)
            out.append(int(G.logits(G.hidden(ids, pos, mf, ms, gate)[-1:])[0].argmax())); yield out[-1]
    for r_ in FREEQ_RATIOS:
        RATIO = r_; G._mem = (None,); ok = {'tq': 0, 'never': 0}; n = {'tq': 0, 'never': 0}; wrong_refusal = 0; uns = 0
        for i, j, row in sorted(pick, key=lambda x: x[:2]):   # by episode: its memory is computed once
            e = held[i]; sp_f = []; segs = segments(e['lines'], e.get('replies'), e.get('fixed'), sp_f); out_ = []
            for nx in (gen_plain(segs, U(row[0]) + AS, 40, seg_times(e, sp_f)) if ORDER else gen_tokens(G, sys_ids, segs, RATIO, BEA, U(row[0]) + AS, 40, dev=dev)):
                if nx in EOT or nx == EOM: break
                out_.append(nx)
            gen = tok.decode(out_).strip(); k = row[2]; ref = bool(REFUSE_RE.search(gen))
            uns += (k == 'tq' and not ref and bool(UNSURE_RE.search(gen)))
            good = ref if k == 'never' else (lenient_ok(row[1], gen) and not ref)
            ok[k] += good; n[k] += 1; wrong_refusal += (k == 'tq' and ref)
            log.write(json.dumps({'tag': 'FREEQ', 'step': step, 'ratio': r_, 'kind': k, 'ok': bool(good), 'q': row[0], 'gold': row[1], 'gen': gen}, ensure_ascii=False) + '\n')
        log.flush(); print('FREEQ', json.dumps({'step': step, 'ratio': r_, 'answered_right': f"{ok['tq']}/{n['tq']}", 'refused_right': f"{ok['never']}/{n['never']}", 'refused_but_had_answer': wrong_refusal, 'said_unsure': uns}), flush=True)
    RATIO = R0; STATE['segs'] = S0; G._mem = (None,)
    if ORDER: G.order = None
@torch.no_grad()
def greedy_think_multi(segs, heads, n=18, tm=None):   # all conclusions of one episode, one forward pass per generated token
    outs = [[] for _ in heads]; live = list(range(len(heads)))
    if DISTRACT: G.distract = None
    for _ in range(n):
        if not live: break
        ids, pos, mf, ms, gate, ends = build_tails(segs, [heads[j] + outs[j] for j in live])
        if ORDER: set_order(segs, build_tails.sp, len(ids), tm)
        nxt = G.logits(G.hidden(ids, pos, mf, ms, gate)[ends]).argmax(-1).tolist(); keep = []
        for j, nx in zip(live, nxt):
            if nx in EOT or nx == EOM: continue
            outs[j].append(nx)
            if '\n' not in tok.decode([nx]): keep.append(j)
        live = keep
    if ORDER: G.order = None
    return [tok.decode(o).strip() for o in outs]
FREE_VERIFY = int(os.environ.get('FREE_VERIFY', 0))   # the first N generated conclusions are also generated one by one and compared
CUE_N_EVAL = int(os.environ.get('CUE_N_EVAL', 0))   # finish-a-sentence rows per episode at eval (default: as in training)
def evaluate(step, held=held, tag='EVAL'):
    nchk = 0; cont = {}; agree = []; tev = {}; kce = {}
    G._mem = (None,)   # cached memory of the last episode (gen_tokens): the weights have changed since the last eval
    names = ('own', 'other', 'none', 'raw') + (('keep',) if step == 0 and not os.environ.get('NOKEEP') else ())
    # FAST_EVAL=2 keeps the other-episode column: own minus other is the part of the score that needs THIS memory

    if os.environ.get('FAST_EVAL') and (tag, 'full') in EVAL_DONE: names = ('own', 'other') if os.environ.get('FAST_EVAL') == '2' else ('own',)   # the full-text and no-memory columns do not move with training
    EVAL_DONE.add((tag, 'full'))
    if os.environ.get('OWN_ONLY'): names = ('own',)   # short side runs: skip the full-text / no-memory columns altogether
    vex = {m: [] for m in names}; vce = {m: [] for m in names}; bykind = {m: {} for m in names}; margin = {m: [] for m in names}; mk = {m: {} for m in names}; tk = {m: {} for m in names}; tf = {m: {} for m in names}; trf = {m: {} for m in names}
    for i, e in enumerate(held):
        sp_e, sp_o = [], []
        segs = segments(e['lines'], e.get('replies'), e.get('fixed'), sp_e); oe = held[(i + 1) % len(held)]; o = segments(oe['lines'], oe.get('replies'), oe.get('fixed'), sp_o)
        g_o = time_gaps(oe, sp_o, oe['qt'][0], False) if (AGE and 't' in oe) else (seg_times(oe, sp_o) if ORDER and o else None)
        if DISTRACT: DCUR[:] = [distract_meta(e), distract_meta(oe)]   # EVAL_DISTRACT: no pool block of the asked episode or of the one whose memory is read
        conds = {'own': (segs, 'beacon'), 'other': (o, 'beacon'), 'none': ([], 'none'), 'raw': (segs, 'raw'), 'keep': (segs, 'keep')}
        pend = []   # conclusions to generate for this episode (all at once after its questions)
        first_txt = '\n'.join(e['lines'][:sp_e[0][1] + 1]) if (CUE_FIRST and len(segs) > 1) else None   # sentences are chosen on the whole episode (unique there), then only those of the first segment are kept
        for j, row in enumerate(list(e['qa']) + (([r_ for r_ in cue_rows(e, 6 * (CUE_N_EVAL or (CUE_N if e['qa'] else CUE_N_EMPTY)), random.Random((CUE_SEED2 if tag in ('EVAL2', 'EVAL2EMA') else CUE_SEED) + i)) if r_[1] in first_txt][:CUE_N_EVAL or (CUE_N if e['qa'] else CUE_N_EMPTY)] if first_txt is not None else cue_rows(e, CUE_N_EVAL or (CUE_N if e['qa'] else CUE_N_EMPTY), random.Random((CUE_SEED2 if tag in ('EVAL2', 'EVAL2EMA') else CUE_SEED) + i))) if CUE_N else [])):
            q, a, k, v, old = row[:5]; now = row[5] if len(row) > 5 else ''
            g_e = time_gaps(e, sp_e, e['qt'][min(j, len(e['qt']) - 1)], False) if (AGE and 't' in e) else (seg_times(e, sp_e, j) if ORDER and segs else None)
            ti, tt, tv = tail_one(q, neutral(a, k), k, v)
            evt = ev_of(e, q)
            if THINK_FRAC and k not in ('cue', 'cuer'): tti, ttt, ttv = tail_think(q, a, k, v, old, evt if V3 else e['lines'], now)
            for m in names:
                sg, mode = conds[m]; tg = g_e if m == 'own' else (g_o if m == 'other' else None)
                _, _, f = run(sg, ti, tt, mode, lm=False, grad=False, tail_val=tv, tgaps=tg)
                x, y, z = f[0]; vex[m].append(x); vce[m].append(y); kce.setdefault(m, {}).setdefault(k, []).append(y); bykind[m].setdefault(k, []).append(z if k in NEG else x)   # vague / never: first 3 tokens right
                if THINK_FRAC and m in ('own', 'raw') and k not in ('cue', 'cuer'):
                    _, _, ft = run(sg, tti, ttt, mode, lm=False, grad=False, tail_val=ttv, tgaps=tg); tk[m].setdefault(k, []).append(ft[0][2] if k in NEG else ft[0][0])
                    if V3 and W_PRE: tf[m].setdefault(k, []).append(FREE['strict']); trf[m].setdefault(k, []).append(int(FREE['tok0'] == REFUSE0))
                    if V3 and W_PRE and FREE_CHECK and m == 'own' and tag in ('EVAL', 'EVAL2') and (k in FREE_KINDS or FREE_ALL or (nchk < FREE_CHECK and (i * 7 + j) % 4 == 0)):
                        nchk += k not in FREE_KINDS; pend.append((k, v, old, q, now, FREE['strict'], tok.decode([t for t, x in zip(tti, ttv) if x in (1, 2)]), tg, (22 + len(enc(evt)) + 6) if (EVF and evt) else 18))
                    if V3 and W_PRE and m == 'own' and FREE['ev_ok'] >= 0: tev.setdefault(k, []).append(FREE['ev_ok'])
                if old and k not in NEG:   # change / back / plan / past: log P(right) - log P(the other value)
                    oi, ot, ov = tail_one(q, neutral(a, k), k, v, old); _, _, g = run(sg, oi, ot, mode, lm=False, grad=False, tail_val=ov, tgaps=tg)
                    margin[m].append(g[0][1] - y); mk[m].setdefault(k, []).append(g[0][1] - y)    # = log P(right) - log P(other), per value token
        if pend:
            multi = [x for x in pend if x[0] not in FREE_SINGLE and not AGE and not GEN_CACHE]; gm = {}   # with the cache every conclusion goes the single path
            if multi: gm = dict(zip([id(x) for x in multi], greedy_think_multi(segs, [U(x[3]) + enc(think_p(x[4])) for x in multi], n=max(x[8] for x in multi), tm=multi[0][7])))
            for x in pend:
                k, v, old, q, now, st, gold, tg, nmax = x; gen = gm[id(x)] if id(x) in gm else greedy_think(segs, q, now, tg, n=nmax)
                vo = content_ok(k, v, old, gen); cont.setdefault(k, []).append(vo); agree.append(int(st == int(dec_part(gen).startswith(gold))))
                y = {'tag': tag, 'step': step, 'kind': k, 'strict': st, 'content': vo, 'agree': agree[-1], 'gold': gold + (('(' + old + ')') if old else ''), 'q': STAMP.sub('', q), 'gen': gen}
                if (id(x) in gm or GEN_CACHE) and len(agree) <= FREE_VERIFY: one = greedy_think(segs, q, now, tg, n=nmax, plain=True); y['same_as_single'] = int(one == gen); y['single'] = one
                print('FREECHECK', json.dumps(y, ensure_ascii=False), flush=True)
    if DISTRACT: DCUR[:] = []; G.distract = None
    av = lambda v: sum(v) / max(1, len(v))
    r = {'step': step, **{f'vce_{m}': round(av(vce[m]), 3) for m in names}, **{f'vexact_{m}': round(av(vex[m]), 3) for m in names},
         **{f'margin_{m}': round(av(margin[m]), 3) for m in names}, **{f'kind_{m}': {k: round(av(v), 3) for k, v in bykind[m].items()} for m in names}, **{f'kindce_{m}': {k: round(av(v), 3) for k, v in kce[m].items()} for m in kce}, **{f'mkind_{m}': {k: round(av(v), 3) for k, v in mk[m].items()} for m in names}, **{f'think_{m}': {k: round(av(v), 3) for k, v in tk[m].items()} for m in names if tk[m]},

         # think_ (opening given) is only an upper bound: every thinking-format eval must carry the free columns.
         **{f'thinkfree_{m}': {k: round(av(v), 3) for k, v in tf[m].items()} for m in names if tf[m]}, **{f'thinkrefuse_{m}': {k: round(av(v), 3) for k, v in trf[m].items()} for m in names if trf[m]},
         # content_own: free conclusions really generated and judged by content (main measure); content_n: how many per kind
         **({'content_own': {k: round(av(v), 3) for k, v in cont.items()}, 'content_n': {k: len(v) for k, v in cont.items()}, 'free_agree': round(av(agree), 3)} if cont else {}),
         # thinkev_own: every token of the evidence list top-1 (teacher-forced), per kind
         **({'thinkev_own': {k: round(av(v), 3) for k, v in tev.items()}} if tev else {}), 'n_q': len(vex['own'])}
    print(tag, json.dumps(r, ensure_ascii=False), flush=True); r['tag'] = tag; log.write(json.dumps(r, ensure_ascii=False) + '\n'); log.flush()
if os.environ.get('CKPT'):   # evaluate a saved checkpoint (e.g. on a held-out set with new change shapes) and stop if STEPS == 0
    ck = torch.load(os.environ['CKPT'], map_location=dev)
    with torch.no_grad():
        # a checkpoint of a smaller rank can be loaded into a bigger writer (12-26 17:10, RANK 16 -> 64): the old rows of A
        # and the old columns of B are kept, the new columns of B are zero, so the function at the start is unchanged
        grown = 0
        for p, w in zip(G.lora, ck['lora']):
            w = w.to(dev)
            if p.shape == w.shape: p.copy_(w)
            elif p.shape[1] == w.shape[1] and p.shape[0] > w.shape[0]: p[:w.shape[0]].copy_(w); grown += 1                 # A (r, in): new rows keep their random init
            elif p.shape[0] == w.shape[0] and p.shape[1] > w.shape[1]: p.zero_(); p[:, :w.shape[1]].copy_(w); grown += 1   # B (out, r)
            else: raise SystemExit(f'checkpoint shape {tuple(w.shape)} does not fit {tuple(p.shape)}')
        if grown: print('rank grown from the checkpoint:', grown, 'matrices, new rank', R, flush=True)
        G.bea_emb.copy_(ck['bea_emb'].to(dev))
        if MERGE and ck.get('merger'):
            msd_ = ck['merger']
            if 'keep' in msd_ and not MERGE_KEEP: raise SystemExit('the merger of the checkpoint has learned keep weights: set MERGE_KEEP=1 (without them it is another merger)')
            if MERGE_KEEP and 'keep' not in msd_: msd_ = {**msd_, 'keep': torch.zeros_like(G.merger.keep)}; print('no keep weights in the checkpoint: they start at zero (= the count-weighted mean)', flush=True)
            G.merger.load_state_dict(msd_); print('merger loaded from the checkpoint', flush=True)
        if AGE and ck.get('age_b') is not None: G.age_b.copy_(ck['age_b'].to(dev))
        if AGE and os.environ.get('AGE_ZERO'): G.age_b.zero_()   # eval control: same checkpoint with the age bias switched off
        if ORDER and ck.get('src_b') is not None: G.age_b.copy_(ck['age_b'].to(dev)); G.src_b.copy_(ck['src_b'].to(dev)); print('order terms loaded from the checkpoint', flush=True)   # a checkpoint without them starts from zeros
        if ORDER and os.environ.get('ORDER_ZERO'): G.age_b.zero_(); G.src_b.zero_()   # eval control: same checkpoint without the two terms
        if READER and ck.get('reader'):   # reader_step: how many optimizer steps the reader has behind it (its late start goes on from there)
            wd_ = ck.get('reader_widen') or None   # set by a run that widened the reader; split: only for this script's own old ranks
            got_ = reader_load(G, ck['reader'], split=bool(wd_) and (wd_['rank'], wd_['rank_m']) == (READER_RANK, READER_RANK_M))
            if got_ is None: raise SystemExit('the reader LoRA of the checkpoint does not fit READER_RANK / READER_RANK_M / READER_TARGETS (saved: ' + str((ck.get('reader_rank'), ck.get('reader_rank_m'), ck.get('reader_targets'))) + ')')
            READER_STEP0 = int(ck.get('reader_step', 0)); print('reader LoRA loaded from the checkpoint, its step count', READER_STEP0, flush=True)
            if got_[0]: wparams = got_[0]; WIDEN = {**wd_, 'gi': READER_GI}; print('reader: the components added at its step', WIDEN['step'], 'are a group of their own again,', len(got_[1]), 'pairs, ranks now', reader_ranks(), flush=True)
            elif wd_: WFOLD = True   # built at the full rank: the saved Adam state of the added group is joined to the reader's below
            if (READER_WIDEN_TO or READER_WIDEN_TO_M) and not wparams:
                wparams, prs_ = widen_reader(G, READER_WIDEN_TO, READER_WIDEN_TO_M)
                if wparams: WIDEN = {'rank': READER_RANK, 'rank_m': READER_RANK_M, 'step': READER_STEP0, 'pairs': prs_, 'gi': READER_GI}; print('READER_WIDEN_TO: reader widened in place,', len(prs_), 'pairs,', sum(p.numel() for p in wparams), 'new params, ranks', (READER_RANK, READER_RANK_M), '->', reader_ranks(), 'warm', READER_WIDEN_WARM, 'ramp', READER_RAMP, flush=True)
                else: print('READER_WIDEN_TO: nothing to widen, the loaded ranks', (READER_RANK, READER_RANK_M), 'are not below', (READER_WIDEN_TO, READER_WIDEN_TO_M), flush=True)
        elif READER: print('no reader LoRA in the checkpoint: it starts from zero B, READER_WARM counts from this start' + (' (READER_WIDEN_TO ignored: there is nothing to widen)' if (READER_WIDEN_TO or READER_WIDEN_TO_M) else ''), flush=True)
        elif ck.get('reader'): print('WARNING: the checkpoint has a reader LoRA and READER_LORA is off: running WITHOUT it', flush=True)
    if wparams:   # the added components: a group of their own, right after the reader's (before the saved optimizer state is looked at)
        [p.requires_grad_(True) for p in wparams]; wg_ = {'params': wparams, 'mult': READER_LR_MULT, 'lr': LR * READER_LR_MULT}; opt.add_param_group(wg_); groups.append(wg_)
    osd_ = ck.get('opt') if (os.environ.get('RESUME_OPT') and not grown) else None
    if osd_ and WFOLD and len(osd_['param_groups']) == wd_['gi'] + 2: osd_ = opt_state_fold_widen(osd_, wd_['gi'], wd_['pairs']); print('optimizer state: the group of the added reader components joined to the reader group', flush=True)
    if osd_ and MERGE_KEEP and ck.get('merger') and 'keep' not in ck['merger'] and len(osd_['param_groups']) > MERGE_GI and len(osd_['param_groups'][MERGE_GI]['params']) == len(mparams) - 1: osd_ = opt_state_grow(osd_, MERGE_GI, 1)   # the keep weights are new: no state for them, the rest keeps its own
    if osd_:
        nck_ = len(osd_['param_groups']); sz_ = lambda gs_: [len(g_['params']) for g_ in gs_]; what_ = 'optimizer state loaded'
        if READER and nck_ == len(groups) - 1 and sz_(osd_['param_groups']) == sz_(opt.param_groups[:-1]):
            # a checkpoint from before this run's LAST group (the reader's with a checkpoint from before READER_LORA, the added components'
            # at a widening): its groups are this run's without the last one and its parameter numbers are the same (the last group's
            # come after them) -> the saved state for the old groups, a fresh Adam state for the last one
            osd_ = {'state': osd_['state'], 'param_groups': osd_['param_groups'] + [opt.state_dict()['param_groups'][-1]]}; what_ = 'optimizer state loaded for the old groups; the ' + ('added reader components start' if wparams else 'reader group starts') + ' fresh'
        elif nck_ != len(groups): print('optimizer state NOT loaded: the checkpoint has other parameter groups', flush=True); osd_ = None
        if osd_ and not opt_state_fits(osd_, opt): print('optimizer state NOT loaded: its parameters do not fit this run (other counts or shapes in a group)', flush=True); osd_ = None
        if osd_:
            opt.load_state_dict(osd_); print(what_, flush=True)
            for g_, s_ in zip(opt.param_groups, groups): g_['mult'] = s_['mult']   # the saved groups carry the OLD multipliers (12-27: ORDER_LR_MULT 5 -> 20 would have been silently undone)
    print('loaded', os.environ['CKPT'], 'step', ck['step'], flush=True)
def taildiag(what):
    """Checks without training (review 12-26 18:36). 'tail': training puts all questions of an episode AND their gold answers in
    one tail, so a later question can read earlier answers; the eval asks every question alone. Per question: loss alone vs
    loss in the chain, with the own and with another episode's memory. 'lm': how much of the continuation loss needs the
    memory: second segment after the own first segment's memory / another episode's / none, by distance from the segment start."""
    import collections
    assert not AGE and not ORDER   # these checks call G.hidden themselves and set no age / source terms
    def fwd(segs_, tail):
        ids, pos, mf, ms, gate, sp = build(sys_ids, segs_, RATIO, BEA, tail=tail, dev=dev)
        with torch.no_grad(): return ids, sp, G.hidden(ids, pos, mf, ms, gate, ckpt=False)
    def row_ces(segs_, rows):   # one forward, rows chained in one tail; mean loss of each row's target tokens
        it, tt, bounds = [], [], []
        for a, b in rows: bounds.append((len(it), len(it) + len(a))); it += a; tt += b
        ids, sp, h = fwd(segs_, it); n = len(ids); lo = n - len(it)
        tgt = torch.full((n,), -100, dtype=torch.long, device=dev); tgt[lo:] = torch.tensor(tt, device=dev)
        sel = (tgt != -100).roll(-1)
        with torch.no_grad(): ce = torch.nn.functional.cross_entropy(G.logits(h[sel]).float(), tgt.roll(-1)[sel], reduction='none')
        ix = torch.nonzero(sel).flatten() + 1 - lo
        return [ce[(ix >= a) & (ix < b)].mean().item() for a, b in bounds]
    if what == 'stamp':

        # of a changed fact can be told apart only by the timestamps in the text. Are they still in the memory? Dialogue
        # episodes, first segment: "which day / what time was this said" for lines that carry a stamp; loss on the date / time
        # and the answer really generated, with the own memory / another episode's / none / the full text.
        import re as _re
        res = collections.defaultdict(list)
        def ce_of(segs_, a, b, mode):
            if mode == 'raw': ids, pos, mf, ms, gate, sp = build(sys_ids, [], RATIO, BEA, tail=sum(segs_, []) + a, dev=dev)
            else: ids, pos, mf, ms, gate, sp = build(sys_ids, segs_, RATIO, BEA, tail=a, dev=dev)
            n = len(ids); lo = n - len(a); tg = torch.full((n,), -100, dtype=torch.long, device=dev); tg[lo:] = torch.tensor(b, device=dev); sl = (tg != -100).roll(-1)
            with torch.no_grad(): lg = G.logits(G.hidden(ids, pos, mf, ms, gate, ckpt=False)[sl]).float()
            return torch.nn.functional.cross_entropy(lg, tg.roll(-1)[sl]).item(), int((lg.argmax(-1) == tg.roll(-1)[sl]).all())
        for i, e in enumerate(held):
            if not any(l.startswith('[') for l in e['lines'][:8]): continue
            spn = []; segs = segments(e['lines'], e.get('replies'), e.get('fixed'), spn)[:1]; oe = next(x for x in held[i + 1:] + held[:i] if any(l.startswith('[') for l in x['lines'][:8]))
            o = segments(oe['lines'], oe.get('replies'), oe.get('fixed'), [])[:1]; rows = []
            for l in e['lines'][spn[0][0]:spn[0][1] + 1]:
                m = _re.match(r'\[(\d{4}-\d\d-\d\d) (\d\d:\d\d) [^\]]*\] (.+)', l); m2 = _re.match(r'\[(\d\d:\d\d)\] (.+)', l)
                if m and len(m.group(3)) >= 4: rows.append(('day', f'Date of entry <{m.group(3)}>?', m.group(1)))
                elif m2 and len(m2.group(2)) >= 4 and len([r for r in rows if r[0] == 'time']) < 6: rows.append(('time', f'Time of entry <{m2.group(2)}>?', m2.group(1)))
            for k, q, a_ in rows:
                a, b = tail_one(q, a_, 'once', a_)[:2]
                for nm, sg, md in (('own', segs, 'beacon'), ('other', o, 'beacon'), ('none', [], 'beacon'), ('raw', segs, 'raw')):
                    c, ok = ce_of(sg, a, b, md); res[(k, nm)].append(c); res[(k, nm, 'ok')].append(ok)
            print('TAILDIAG ep', i, 'rows', len(rows), flush=True)
        for k in ('day', 'time'):
            for nm in ('own', 'other', 'none', 'raw'):
                v = res[(k, nm)]
                if v: print(f"TAILDIAG stamp {k:4s} {nm:6s} n {len(v):3d}  loss {sum(v) / len(v):.3f}  every token top-1 (given the earlier ones) {sum(res[(k, nm, 'ok')])}/{len(v)}", flush=True)
        return
    if what == 'head':
        # review 12-26 20:50: teacher forcing may flatter the reading (every predicted token has the right answer before it).
        # Unseen articles, first segment only: (1) loss on the first 1 / 4 / 8 answer tokens with the own memory, another
        # article's memory, no memory and the full text; (2) the answer really generated (greedy, nothing given) from the own /
        # other memory: exact = the generated tokens equal the whole answer.
        res = collections.defaultdict(list)
        def tok_ce(segs_, a, b, mode):
            if mode == 'raw': ids, pos, mf, ms, gate, sp = build(sys_ids, [], RATIO, BEA, tail=sum(segs_, []) + a, dev=dev)
            else: ids, pos, mf, ms, gate, sp = build(sys_ids, segs_, RATIO, BEA, tail=a, dev=dev)
            n = len(ids); lo = n - len(a); tg = torch.full((n,), -100, dtype=torch.long, device=dev); tg[lo:] = torch.tensor(b, device=dev); sl = (tg != -100).roll(-1)
            with torch.no_grad(): return torch.nn.functional.cross_entropy(G.logits(G.hidden(ids, pos, mf, ms, gate, ckpt=False)[sl]).float(), tg.roll(-1)[sl], reduction='none')
        for i, e in enumerate(held):
            spn = []; segs = segments(e['lines'], e.get('replies'), e.get('fixed'), spn)[:1]; oe = held[(i + 1) % len(held)]; o = segments(oe['lines'], oe.get('replies'), oe.get('fixed'), [])[:1]
            e = {**e, 'lines': e['lines'][spn[0][0]:spn[0][1] + 1]}; heads, golds, kinds = [], [], []
            for r in cue_rows(e, 8, random.Random(CUE_SEED + i)):
                a, b = tail_one(r[0], neutral(r[1], r[2]), r[2], r[3])[:2]; ti = [j for j, t in enumerate(b) if t != -100]
                if not ti: continue
                heads.append(a[:ti[0]]); golds.append([b[j] for j in ti]); kinds.append(r[2])
                for nm, sg, md in (('own', segs, 'beacon'), ('other', o, 'beacon'), ('none', [], 'beacon'), ('raw', segs, 'raw')):
                    ce = tok_ce(sg, a, b, md)
                    for h in (1, 4, 8): res[(r[2], nm, h)].append(ce[:h].mean().item())
                    res[(r[2], nm, 'all')].append(ce.mean().item())
            nmax = max(len(g) for g in golds) + 2
            for nm, sg in (('own', segs), ('other', o)):
                outs = [[] for _ in heads]; live = list(range(len(heads)))
                with torch.no_grad():
                    for _ in range(nmax):   # all rows of the episode in one forward per generated token (isolated tails)
                        if not live: break
                        ids, pos, mf, ms, gate, ends = build_tails(sg, [heads[j] + outs[j] for j in live])
                        nxt = G.logits(G.hidden(ids, pos, mf, ms, gate)[ends]).argmax(-1).tolist()
                        for j, nx in zip(live, nxt): outs[j].append(nx)
                        live = [j for j in live if len(outs[j]) < len(golds[j])]
                for j in range(len(heads)):
                    res[(kinds[j], nm, 'gen')].append(int(outs[j][:len(golds[j])] == golds[j]))
                    res[(kinds[j], nm, 'lead')].append(next((x for x in range(len(golds[j])) if x >= len(outs[j]) or outs[j][x] != golds[j][x]), len(golds[j])) / len(golds[j]))
                    if nm == 'own' and i < 3 and j < 3: print('TAILDIAG head sample', kinds[j], '| gold:', tok.decode(golds[j])[:60].replace('\n', ' '), '| generated:', tok.decode(outs[j])[:60].replace('\n', ' '), flush=True)
            raw_txt = sum(segs, [])
            for j in range(len(heads)):   # may not restore a sentence word by word even from the text; without this column 6/26 says little)
                out = []
                with torch.no_grad():
                    for _ in range(len(golds[j])):
                        ids, pos, mf, ms, gate, sp = build(sys_ids, [], RATIO, BEA, tail=raw_txt + heads[j] + out, dev=dev)
                        out.append(int(G.logits(G.hidden(ids, pos, mf, ms, gate)[-1:]).argmax(-1)))
                        if out[-1] != golds[j][len(out) - 1]: break
                res[(kinds[j], 'raw', 'gen')].append(int(out == golds[j])); res[(kinds[j], 'raw', 'lead')].append((len(out) - (out[-1] != golds[j][len(out) - 1])) / len(golds[j]))
            print('TAILDIAG ep', i, flush=True)
        for k in ('cue', 'cuer'):
            for nm in ('own', 'other', 'none', 'raw'):
                g = res.get((k, nm, 'gen')); m = lambda h: sum(res[(k, nm, h)]) / max(1, len(res[(k, nm, h)]))
                print(f"TAILDIAG head {k:5s} {nm:6s} n {len(res[(k, nm, 1)]):3d}  loss first token {m(1):.3f}  first 4 {m(4):.3f}  first 8 {m(8):.3f}  whole answer {m('all'):.3f}" + (f"  generated exactly {sum(g)}/{len(g)}  share of the answer right before the first wrong token {sum(res[(k, nm, 'lead')]) / len(g):.2f}" if g else ''), flush=True)
        return
    if what == 'leak':
        # hard leak check (12-26 20:40, after the interleaved layout reached 0.93): the finish-a-sentence rows of unseen articles with
        # the own memory, once as usual and once with every attention edge from the question to a beacon cut while the raw text
        # stays in the sequence. If the memory is the only way from the text to the answer, the cut must fall back to no memory.
        res = collections.defaultdict(list)
        def ce_of(segs_, a, b, cut):
            ids, pos, mf, ms, gate, sp = build(sys_ids, segs_, RATIO, BEA, tail=a, dev=dev); n = len(ids); lo = n - len(a)
            if cut: mf = mf.clone(); ms = ms.clone(); mf[lo:, gate.bool()] = False; ms[lo:, gate.bool()] = False
            tg = torch.full((n,), -100, dtype=torch.long, device=dev); tg[lo:] = torch.tensor(b, device=dev); sl = (tg != -100).roll(-1)
            with torch.no_grad(): return torch.nn.functional.cross_entropy(G.logits(G.hidden(ids, pos, mf, ms, gate, ckpt=False)[sl]).float(), tg.roll(-1)[sl]).item()
        for i, e in enumerate(held):
            spn = []; segs = segments(e['lines'], e.get('replies'), e.get('fixed'), spn)[:1]; oe = held[(i + 1) % len(held)]; o = segments(oe['lines'], oe.get('replies'), oe.get('fixed'), [])[:1]
            e = {**e, 'lines': e['lines'][spn[0][0]:spn[0][1] + 1]}   # first segment only (the small process has ~2 GB above the model): sentences from that segment
            for r in cue_rows(e, 8, random.Random(CUE_SEED + i)):
                a, b = tail_one(r[0], neutral(r[1], r[2]), r[2], r[3])[:2]
                if not any(t != -100 for t in b): continue
                res['own'].append(ce_of(segs, a, b, False)); res['own, edges to the beacons cut'].append(ce_of(segs, a, b, True))
                res['other'].append(ce_of(o, a, b, False)); res['no memory'].append(ce_of([], a, b, False))
            print('TAILDIAG ep', i, flush=True)
        for k in ('own', 'own, edges to the beacons cut', 'other', 'no memory'): print(f"TAILDIAG leak {k:32s} n {len(res[k]):3d} loss {sum(res[k]) / len(res[k]):.3f}", flush=True)
        return
    if what == 'ae':
        B = (('0-32', 0, 32), ('32-128', 32, 128), ('128-256', 128, 256), ('256-512', 256, 512)); res = collections.defaultdict(list)
        def tails_ce(segs_, rows):   # isolated tails behind the memory of segs_; per-token loss of every row
            ids, pos, mf, ms, gate, _ = build_tails(segs_, [x[0] for x in rows]); n = len(ids); tt = sum((x[1] for x in rows), []); lo = n - len(tt)
            tg = torch.full((n,), -100, dtype=torch.long, device=dev); tg[lo:] = torch.tensor(tt, device=dev); sl = (tg != -100).roll(-1)
            with torch.no_grad():
                ix = torch.nonzero(sl).flatten(); hs = G.hidden(ids, pos, mf, ms, gate, ckpt=False)[ix].clone(); ty = tg.roll(-1)[ix]; ces = []
                del mf, ms; torch.cuda.empty_cache()   # the small process has ~2 GB above the model: logits in chunks of 64 positions
                for c in range(0, len(ix), 64): ces.append(torch.nn.functional.cross_entropy(G.logits(hs[c:c + 64]).float(), ty[c:c + 64], reduction='none'))
            ce = torch.cat(ces); out, c = [], 0
            for x in rows: k = sum(1 for t in x[1] if t != -100); out.append(ce[c:c + k]); c += k
            return out
        for i, e in enumerate(held):
            segs = segments(e['lines'], e.get('replies'), e.get('fixed'), []); oe = held[(i + 1) % len(held)]; o = segments(oe['lines'], oe.get('replies'), oe.get('fixed'), [])
            rows = ae_rows(segs, 3, random.Random(7000 + i))   # the same spans for every checkpoint
            if not rows: continue
            for name, sg in (('own', segs), ('other', o), ('none', [])):
                for r_ in rows:   # one row per forward: three 546-token tails behind a 3-segment memory did not fit in the small process
                    ce = tails_ce(sg, [r_])[0]
                    for bn, lo, hi in B:
                        if len(ce) > lo: res[(name, bn)].append(ce[lo:hi].mean().item())
            print('TAILDIAG ae ep', i, 'rows', len(rows), flush=True)
        for bn, lo, hi in B:
            m = {nm: sum(res[(nm, bn)]) / max(1, len(res[(nm, bn)])) for nm in ('own', 'other', 'none')}
            print(f"TAILDIAG ae target tokens {bn:8s} n {len(res[('own', bn)]):3d}  own memory {m['own']:.3f}  other memory {m['other']:.3f}  no memory {m['none']:.3f}  gain of own over other {m['other'] - m['own']:.3f}", flush=True)
        return
    if what == 'tail':
        res = collections.defaultdict(list); d0 = []; diso = []
        for i, e in enumerate(held):
            segs = segments(e['lines'], e.get('replies'), e.get('fixed'), []); oe = held[(i + 1) % len(held)]; o = segments(oe['lines'], oe.get('replies'), oe.get('fixed'), [])
            rows = list(e['qa']) + (cue_rows(e, CUE_N if e['qa'] else CUE_N_EMPTY, random.Random(1000 + i)) if CUE_N else [])
            ab = [tail_one(r[0], neutral(r[1], r[2]), r[2], r[3])[:2] for r in rows]
            keep = [j for j, x in enumerate(ab) if any(t != -100 for t in x[1])]; rows = [rows[j] for j in keep]; ab = [ab[j] for j in keep]
            co, cx = row_ces(segs, ab), row_ces(o, ab)
            ids_, pos_, mf_, ms_, gate_, _ = build_tails(segs, [x[0] for x in ab]); n_ = len(ids_); tt_ = sum((x[1] for x in ab), []); lo_ = n_ - len(tt_)
            tg_ = torch.full((n_,), -100, dtype=torch.long, device=dev); tg_[lo_:] = torch.tensor(tt_, device=dev); sl_ = (tg_ != -100).roll(-1)
            with torch.no_grad(): ce_ = torch.nn.functional.cross_entropy(G.logits(G.hidden(ids_, pos_, mf_, ms_, gate_, ckpt=False)[sl_]).float(), tg_.roll(-1)[sl_], reduction='none')
            ix_ = torch.nonzero(sl_).flatten() + 1 - lo_; c_ = 0; iso = []
            for x in ab: iso.append(ce_[(ix_ >= c_) & (ix_ < c_ + len(x[0]))].mean().item()); c_ += len(x[0])
            for j, (r, x) in enumerate(zip(rows, ab)):
                io, ix = row_ces(segs, [x])[0], row_ces(o, [x])[0]
                diso.append(abs(io - iso[j]))
                if j == 0: d0.append(abs(io - co[0]))
                else: res[r[2]].append((io, ix, co[j], cx[j]))
            print('TAILDIAG ep', i, 'rows', len(rows), flush=True)
        print('TAILDIAG first row alone vs chained (must be ~0): max', round(max(d0), 4))
        print('TAILDIAG isolated tails in one forward vs each question alone (must be ~0): max', round(max(diso), 4), 'mean', round(sum(diso) / len(diso), 4))
        allr = [x for v in res.values() for x in v]
        for k, v in sorted(res.items(), key=lambda t: -len(t[1])) + [('ALL', allr)]:
            m = [sum(x[c] for x in v) / len(v) for c in range(4)]
            print(f'TAILDIAG {k:8s} n {len(v):3d}  alone: own {m[0]:.3f} other {m[1]:.3f} gap {m[1] - m[0]:.3f}   chained: own {m[2]:.3f} other {m[3]:.3f} gap {m[3] - m[2]:.3f}', flush=True)
    else:
        B = (('0-32', 0, 32), ('32-128', 32, 128), ('128-512', 128, 512), ('512+', 512, 10 ** 9)); res = collections.defaultdict(list)
        for i, e in enumerate(held):
            segs = segments(e['lines'], e.get('replies'), e.get('fixed'), []); oe = held[(i + 1) % len(held)]; o = segments(oe['lines'], oe.get('replies'), oe.get('fixed'), [])
            if len(segs) < 2 or not o: continue
            for name, sg in (('own', [segs[0], segs[1]]), ('other', [o[0], segs[1]]), ('none', [segs[1]])):
                ids, sp, h = fwd(sg, None); r_ = torch.tensor(sp[('rawidx', len(sg) - 1)], device=dev); src_, tgt_ = r_[:-1], r_[1:]; ces = []
                with torch.no_grad():
                    for c in range(0, len(src_), 512): ces.append(torch.nn.functional.cross_entropy(G.logits(h[src_[c:c + 512]]).float(), ids[tgt_[c:c + 512]], reduction='none'))
                ce = torch.cat(ces)
                for bn, lo, hi in B:
                    if len(ce) > lo: res[(name, bn)].append(ce[lo:hi].mean().item())
            print('TAILDIAG lm ep', i, flush=True)
        for bn, lo, hi in B:
            m = {nm: sum(res[(nm, bn)]) / max(1, len(res[(nm, bn)])) for nm in ('own', 'other', 'none')}
            print(f"TAILDIAG lm tokens {bn:8s} n {len(res[('own', bn)]):3d}  own memory {m['own']:.3f}  other memory {m['other']:.3f}  no memory {m['none']:.3f}  gain of own over other {m['other'] - m['own']:.3f}", flush=True)
if os.environ.get('TAILDIAG'): taildiag(os.environ['TAILDIAG']); raise SystemExit
if not os.environ.get('SKIP0'): [evaluate(int(os.environ.get('EVAL_STEP', 0)))] + [(STATE.__setitem__('segs', m_), evaluate(int(os.environ.get('EVAL_STEP', 0)), tag=f'EVALs{m_}'), STATE.__setitem__('segs', STATE0)) for m_ in EVAL_STATES]   # SKIP0: step-0 score already known
if EVAL_MERGES and not os.environ.get('SKIP0'):
    for g_ in EVAL_MERGES: MERGE_EVAL = g_; evaluate(int(os.environ.get('EVAL_STEP', 0)), tag=f'EVALm{g_}'); MERGE_EVAL = 0
if FREEQ_N and not os.environ.get('SKIP0'): freeq(int(os.environ.get('EVAL_STEP', 0)))
if STEPS == 0: sys.exit(0)
# Episode order: one shuffled pass after another (every episode is seen before any repeats), seeded by SEED. Before
# 12-26 05:00 this was Random(0).choice on every start, so each restart replayed the same first episodes (v3 and v3b
# trained the same 200 picks twice -> seen episodes ~1.0, held-out fell).
R0 = random.Random(int(os.environ.get('SEED', 0))); t0 = time.time(); skipped = nan = 0; seen = []; step = 0; order = []

# line: kept share 0.22 at step 200, 0.34 at step 300). A shadow copy of the writer, ema = EMA * ema + (1 - EMA) * weights, is
# evaluated next to the raw weights (tag EVALEMA): smooth and rising = the direction is right and only the single steps wander.
EMA = float(os.environ.get('EMA', 0)); ema_params = list(G.lora) + [G.bea_emb]; ema = [p.detach().clone() for p in ema_params] if EMA else []
if EMA and os.environ.get('CKPT') and ck.get('ema') and all(a_.shape == b_.shape for a_, b_ in zip(ema, ck['ema'])):
    for a_, b_ in zip(ema, ck['ema']): a_.copy_(b_.to(dev))
    print('EMA weights loaded from the checkpoint', flush=True)
def ema_swap():
    with torch.no_grad():
        for s_, p_ in zip(ema, ema_params): t_ = p_.detach().clone(); p_.copy_(s_); s_.copy_(t_)
ACCUM = int(os.environ.get('ACCUM', 1)); GN_SKIP = float(os.environ.get('GN_SKIP', 0)); gns = []; spikes = 0; SAVE_EVERY = int(os.environ.get('SAVE_EVERY', 0))
# DATA_DIR=<dir> (12-27, default off): training goes on while new data arrives. Every DATA_RESCAN optimizer steps (100) DATA_DIR/*.jsonl
# is listed and every file not loaded yet is added to the pool (known by name + bytes loaded; a file whose size changed since the
# last look waits until it stands still; a file that grew gives only its new lines; write shards under another name and rename them,
# never rewrite one). The positional training file is loaded first as always. Every episode has a CLASS: its 'cls' field, else the
# shard's file name up to the first '.', else 'base' (positional file). Episodes are then drawn class by class (beacon_lib.class_shares):
#   CLASS_SHARES=<json file> {"base": 0.3, "tool_calls": 0.07}: target shares; classes not listed share the rest equally. Empty: n_c / N,
#     uniform over the episodes as before.
#   CAP_REPEAT (2) / CAP_WINDOW (1000): no episode of a class more than CAP_REPEAT times, in expectation, within CAP_WINDOW optimizer
#     steps: share <= n x CAP_REPEAT / (CAP_WINDOW x ACCUM). What a capped class gives up goes to the uncapped ones in proportion.
#   CLASS_RAMP (200): a class first seen at step s goes from 0 to its share linearly over that many steps; the classes of the positional
#     file are not ramped. The checkpoint keeps 'seen_classes' {class: step first seen} and 'data_step' (the count of optimizer steps
#     over all runs, as 'reader_step'): after a restart all shards are loaded at once and only classes NOT in that list are ramped.
#   MAX_POOL_EPISODES (0 = no limit): above it, episodes are dropped uniformly at random from the classes furthest above their share
#     (the account has 62 GB of host memory; every rescan prints episodes per class, the pool's estimated size and the process RSS).
# Inside a class: one shuffled pass after another. Deterministic given SEED and the arrivals (the generators are seeded with SEED and
# data_step, so a restart does not replay the draws of the run before). CLASS_SHARES alone (no DATA_DIR) uses the same sampler on the
# positional file ('cls' fields). Neither set: the old episode order, untouched.
DATA_DIR = os.environ.get('DATA_DIR', ''); DATA_RESCAN = max(1, int(os.environ.get('DATA_RESCAN', 100))); CLASS_SHARES = json.load(open(os.environ['CLASS_SHARES'], encoding='utf-8')) if os.environ.get('CLASS_SHARES') else None
CAP_WINDOW = int(os.environ.get('CAP_WINDOW', 1000)); CAP_REPEAT = float(os.environ.get('CAP_REPEAT', 2)); CLASS_RAMP = int(os.environ.get('CLASS_RAMP', 200)); MAX_POOL_EPISODES = int(os.environ.get('MAX_POOL_EPISODES', 0))
SAMPLER = None; DATA_STEP0 = 0; SEEN_CLS = {}; DATA_DONE = {}; DATA_PEND = {}; POOL_BYTES = {}; SH_NOW = [None, None]; LAST_CLS = None
def pool_add(idx, shard, gstep):
    """Episodes train[idx] (from `shard`; None = the positional file) join the sampler under their classes; a class seen for the first time is noted with its step."""
    by = {}
    for i in idx:
        by.setdefault(class_of(train[i], shard), []).append(i)
        if RAWGAP and shard is not None and (train[i].get('psrc') or train[i].get('src')) in RAWGAP_SRC: RG_POOL.append(i)   # new public text can be a filler too
    for c in sorted(by):
        SAMPLER.add(c, by[c]); POOL_BYTES[c] = POOL_BYTES.get(c, 0) + pool_bytes([train[i] for i in by[c]])
        if c not in SEEN_CLS: SEEN_CLS[c] = None if shard is None else gstep
def shares_at(step): return class_shares(SAMPLER.counts(), CLASS_SHARES, DATA_STEP0 + step, SEEN_CLS, CAP_REPEAT, CAP_WINDOW, ACCUM, CLASS_RAMP)
def data_rescan(step):
    """Load the shards that are new and complete, drop episodes above MAX_POOL_EPISODES, print the status line."""
    new = []
    for p_, nm, a_, b_ in (scan_shards(DATA_DIR, DATA_DONE, DATA_PEND) if DATA_DIR else []):
        try: eps, used, bad = read_shard(p_, a_, b_)
        except OSError as ex: print('DATA shard not read', nm, ex, flush=True); continue
        eps, nmo_ = moment_filter(eps, MOMENTS)   # MOMENTS off: moment episodes of a shard are left out
        DATA_DONE[nm] = used; DATA_PEND.pop(nm, None); i0 = len(train)
        for x_ in eps: x_['_i'] = len(train); train.append(x_)
        pool_add(range(i0, len(train)), nm, DATA_STEP0 + step); new.append(f'{nm}:{len(eps)}' + (f'(+{bad} bad lines)' if bad else '') + (f'({nmo_} moments left out)' if nmo_ else ''))
    n = SAMPLER.counts(); sh = shares_at(step); dropped = {}
    if MAX_POOL_EPISODES and sum(n.values()) > MAX_POOL_EPISODES:
        for c, k in sorted(pool_drop_plan(n, sh['eff'], MAX_POOL_EPISODES).items()):
            gone = DROP_RNG.sample(SAMPLER.items[c], k); SAMPLER.remove(c, gone); POOL_BYTES[c] = POOL_BYTES.get(c, 0) * (1 - k / n[c]); dropped[c] = k
            for i in gone: train[i] = None   # the numbers of the other episodes must not move (RG_POOL, DISTRACT metas, '_i')
        if RAWGAP: RG_POOL[:] = [i for i in RG_POOL if train[i] is not None]
        n = SAMPLER.counts(); sh = shares_at(step)
    SH_NOW[0] = None
    print('DATA step', step, 'data_step', DATA_STEP0 + step, 'new', ' '.join(new) or '-', 'pool', sum(n.values()), 'est_gib', round(sum(POOL_BYTES.get(c, 0) for c in n) / 2 ** 30, 2), 'rss_gib', round(rss_gib(), 2), *(('dropped', json.dumps(dropped, ensure_ascii=False)) if dropped else ()),
          '|', ' '.join(f"{c}:n={n[c]},target={sh['target'][c]:.4f},eff={sh['eff'][c]:.4f},now={sh['now'][c]:.4f}" for c in sorted(n)), *(('| CAP_REPEAT cannot be kept (too few episodes): shares scaled up',) if (sh['over'] or sh['over_now']) else ()), flush=True)
def next_ep():
    """The number of the next training episode: the old shuffled passes, or (DATA_DIR / CLASS_SHARES) a draw by class at this step's shares."""
    global order, LAST_CLS
    if SAMPLER is None:
        if not order: order = list(range(len(train))); R0.shuffle(order)
        return order.pop()
    if SH_NOW[0] != step: SH_NOW[0] = step; SH_NOW[1] = shares_at(step)['now']   # the ramp moves with the step
    LAST_CLS, i = SAMPLER.draw(SH_NOW[1]); return i
if DATA_DIR or CLASS_SHARES is not None:
    if os.environ.get('CKPT'): DATA_STEP0 = int(ck.get('data_step', 0)); SEEN_CLS.update(ck.get('seen_classes') or {})
    SAMPLER = ClassSampler(SEED_ALL + 21 + 7919 * DATA_STEP0); DROP_RNG = random.Random(SEED_ALL + 22 + 7919 * DATA_STEP0)
    pool_add(range(len(train)), None, DATA_STEP0)
    if DATA_DIR: scan_shards(DATA_DIR, DATA_DONE, DATA_PEND); time.sleep(1.0)   # the first of the two looks a file needs: at the start everything that stands still is loaded at once
    data_rescan(0)

# RESUME_OPT=1 instead of starting Adam fresh with a new warmup
def save(step): torch.save({**({'merger': {k_: v_.detach().cpu() for k_, v_ in G.merger.state_dict().items()}} if MERGE else {}), 'lora': [p.detach().cpu() for p in G.lora], 'bea_emb': G.bea_emb.detach().cpu(), 'age_b': G.age_b.detach().cpu() if (AGE or ORDER) else None, **({'src_b': G.src_b.detach().cpu()} if ORDER else {}), 'step': step, 'rank': R, 'opt': opt.state_dict(), **({'reader': [p.detach().cpu() for p in (reader_cat(G) if wparams else rparams)], 'reader_rank': reader_ranks()[0], 'reader_rank_m': reader_ranks()[1], 'reader_targets': READER_TARGETS, 'reader_step': READER_STEP0 + step} if READER else {}), **({'reader_widen': WIDEN} if wparams else {}), **({'seen_classes': dict(SEEN_CLS), 'data_step': DATA_STEP0 + step} if SAMPLER is not None else {}), **({'ema': [x.detach().cpu() for x in ema]} if EMA else {})}, f'{out}/ckpt_{step}.pt')
# g35 same-card hand-over: HANDOVER=<dir>: everything is loaded -> write <dir>/READY and wait for <dir>/GO before the first step (the
# switching script stops the old run and checks that its GPU memory is gone in between). Without HANDOVER nothing changes.
if os.environ.get('HANDOVER'):
    hd_ = os.environ['HANDOVER']; os.makedirs(hd_, exist_ok=True); torch.cuda.empty_cache(); torch.cuda.synchronize()
    with open(os.path.join(hd_, 'READY.tmp'), 'w') as f_: f_.write(str(os.getpid()))
    os.replace(os.path.join(hd_, 'READY.tmp'), os.path.join(hd_, 'READY')); print('HANDOVER: READY written, waiting for GO', flush=True)   # g36: atomic
    while not os.path.exists(os.path.join(hd_, 'GO')): time.sleep(2)
    print('HANDOVER: GO', flush=True)
while step < STEPS:   # only a successful opt.step() advances the step count, warmup and LR schedule
    ei = next_ep(); e = train[ei]; sp_t = []; mo_ = moment_rows(e) if (MOMENTS and e.get('moment')) else None   # MOMENTS: memory segments, prefix block and rows of a moment episode
    segs = mo_['segs'] if mo_ else segments(e['lines'], e.get('replies'), e.get('fixed'), sp_t)
    if mo_: sp_t = mo_['spans']
    if len(segs) > MAXSEG:
        skipped += 1
        if skipped > 10 * STEPS: print('too many skipped episodes', flush=True); break
        continue
    if nan > 50: print('too many non-finite steps', flush=True); break
    step += 1; clsd_ = [LAST_CLS]
    rg_ = rawgap_draw(e, ei, segs) if (RAWGAP and not mo_) else None; ti, tt, _, tw = moment_tail(mo_) if mo_ else (tail_rawgap(e, segs, rg_) if rg_ else tail_of(e['qa'], e['lines'], e, segs)); ntqr = sum(tail_of.rawok); rgs_ = [rg_['tag']] if rg_ else []
    tg_ = time_gaps(e, sp_t, e['qt'][0], True) if (AGE and 't' in e) else None; otm_ = seg_times(e, sp_t) if ORDER else None
    RATIO_NOW = age_sort([RATIO_RNG.choice(RATIO_SET) for _ in segs]) if RATIO_SET else None; rused = list(RATIO_NOW or [])
    if STATE_SET: STATE['segs'] = STATE_RNG.choice(STATE_SET)
    sys_ids = pick_sys(e)
    if DISTRACT: DCUR[:] = [distract_meta(e, ei)]
    RG_NOW = rg_; MO_NOW = mo_['fill'] if mo_ else None; ce, lmce, _ = run(segs, ti, tt, 'beacon', tail_w=tw, tgaps=otm_ if ORDER else tg_, lm=LM_W != 0); aet = getattr(tail_of, 'ae_tokens', 0); eids = [ei]; RATIO_NOW = None; RG_NOW = None; MO_NOW = None
    loss = ce + LM_W * lmce; rkl_ = []
    if READER_KL and run.rkl is not None: loss = loss + READER_KL * run.rkl; rkl_.append(run.rkl.item())
    opt.zero_grad(set_to_none=True); (loss / ACCUM).backward()
    if DISTRACT:   # the GPU copies of this sequence's distractors go after backward; its own memory joins the pool (not from a non-finite forward)
        G.distract = None; dis_ = [run.dis]
        if math.isfinite(loss.item()): dpool_push(e, ei)
    if ACCUM > 1:
        cs, ls = [ce.item()], [lmce.item()]; bs_ = [e]   # way; the average of several is a direction. Printed ce / lm are the means.
        while len(cs) < ACCUM:
            ej = next_ep(); e2 = train[ej]; sp2 = []; mo2 = moment_rows(e2) if (MOMENTS and e2.get('moment')) else None
            s2 = mo2['segs'] if mo2 else segments(e2['lines'], e2.get('replies'), e2.get('fixed'), sp2)
            if mo2: sp2 = mo2['spans']
            if len(s2) > MAXSEG: skipped += 1; continue
            clsd_.append(LAST_CLS)
            rg2 = rawgap_draw(e2, ej, s2) if (RAWGAP and not mo2) else None; ti2, tt2, _, tw2 = moment_tail(mo2) if mo2 else (tail_rawgap(e2, s2, rg2) if rg2 else tail_of(e2['qa'], e2['lines'], e2, s2)); ntqr += sum(tail_of.rawok); rgs_ += [rg2['tag']] if rg2 else []
            RATIO_NOW = age_sort([RATIO_RNG.choice(RATIO_SET) for _ in s2]) if RATIO_SET else None; rused += list(RATIO_NOW or [])
            if STATE_SET: STATE['segs'] = STATE_RNG.choice(STATE_SET)
            sys_ids = pick_sys(e2)
            if DISTRACT: DCUR[:] = [distract_meta(e2, ej)]
            RG_NOW = rg2; MO_NOW = mo2['fill'] if mo2 else None; c2, l2, _ = run(s2, ti2, tt2, 'beacon', tail_w=tw2, tgaps=time_gaps(e2, sp2, e2['qt'][0], True) if (AGE and 't' in e2) else (seg_times(e2, sp2) if ORDER else None), lm=LM_W != 0); aet += getattr(tail_of, 'ae_tokens', 0); eids.append(ej); RATIO_NOW = None; RG_NOW = None; MO_NOW = None
            if READER_KL and run.rkl is not None: rkl_.append(run.rkl.item()); ((c2 + LM_W * l2 + READER_KL * run.rkl) / ACCUM).backward()
            else: ((c2 + LM_W * l2) / ACCUM).backward()
            cs.append(c2.item()); ls.append(l2.item()); bs_.append(e2); del c2, l2
            if DISTRACT:
                G.distract = None; dis_.append(run.dis)
                if math.isfinite(cs[-1] + ls[-1]): dpool_push(e2, ej)
        ce = torch.tensor(sum(cs) / ACCUM); lmce = torch.tensor(sum(ls) / ACCUM); loss = ce + LM_W * lmce
    sys_ids = SYS_SHORT
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item(); rgn = torch.nn.utils.clip_grad_norm_(rparams, 1.0).item() if READER else 0.0   # the reader's gradient is clipped on its own (see READER_LORA)
    wgn = torch.nn.utils.clip_grad_norm_(wparams, 1.0).item() if wparams else 0.0   # and so is the added components': their LR starts at 0 too
    wlr_ = min(reader_lr_factor(READER_STEP0 + step, READER_WARM, READER_RAMP), widen_lr_factor(READER_STEP0 + step, WIDEN['step'], READER_WIDEN_WARM, READER_RAMP)) if wparams else 0.0
    # GN_SKIP (12-26: run_v3c broke right after one step with grad norm 1394, ~30x the usual): drop a step whose
    # pre-clip grad norm is far above the recent median instead of applying it

    print('S', step, 'ep', (ei if ACCUM == 1 else eids), 'ratios', ''.join(str(x) + ' ' for x in rused).strip(), 'ae_tok', aet, 'nseg', len(segs), 'mlev', getattr(run, 'lev', []), 'uns', getattr(run, 'uns', ''), 'gaps', list((tg_ or {}).values()), 'ce', round(ce.item(), 3), 'gn', round(gn, 1), *(('dis', ' '.join(dis_)) if DISTRACT else ()), *(('rawgap', ' '.join(rgs_)) if RAWGAP else ()), *(('rgn', round(rgn, 2), 'rlr', reader_lr_factor(READER_STEP0 + step, READER_WARM, READER_RAMP)) if READER else ()), *(('rkl', round(sum(rkl_) / len(rkl_), 4) if rkl_ else '-') if READER_KL else ()), *(('wgn', round(wgn, 2), 'wlr', wlr_) if wparams else ()), *(('cls', ','.join(clsd_)) if SAMPLER is not None else ()), *(('moment', e.get('id'), 'rows', len(mo_['rows']), 'prefix_tok', len(mo_['fill'][0])) if mo_ else ()), flush=True)
    gns.append(gn); med = sorted(gns[-50:])[len(gns[-50:]) // 2]
    if GN_SKIP and len(gns) > 20 and gn > GN_SKIP * max(med, 1.0):
        spikes += 1; print('grad spike skipped', step, round(gn, 1), 'median', round(med, 1), flush=True); opt.zero_grad(set_to_none=True); step -= 1; continue
    if not (math.isfinite(loss.item()) and math.isfinite(gn) and math.isfinite(rgn) and math.isfinite(wgn)): nan += 1; print('non-finite step', step, flush=True); opt.zero_grad(set_to_none=True); step -= 1; continue
    if os.environ.get('LR_DECAY'):
        for g in opt.param_groups: g['lr'] = LR * g['mult'] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / STEPS)))
    elif os.environ.get('WSD'):   # warmup-stable-decay: constant LR, cosine to 10 % over the last WSD fraction of the steps
        # SCHED_OFF / SCHED_TOTAL: continue a schedule from a checkpoint (this run = steps OFF+1 .. of a TOTAL-step schedule)
        so = int(os.environ.get('SCHED_OFF', 0)); T = int(os.environ.get('SCHED_TOTAL', STEPS)); sg = step + so
        d0 = T * (1 - float(os.environ['WSD']))
        for g in opt.param_groups: g['lr'] = LR * g['mult'] * (1.0 if sg < d0 else (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (sg - d0) / (T - d0)))))
    if os.environ.get('WARM'):   # linear warmup after loading a checkpoint (fresh Adam state); schedules above set lr fresh each step
        if not (os.environ.get('LR_DECAY') or os.environ.get('WSD')):
            for g in opt.param_groups: g['lr'] = LR * g['mult']
        for g in opt.param_groups: g['lr'] *= min(1.0, step / int(os.environ['WARM']))
    if READER:   # late start, after the schedules above (they set every group's LR fresh); without a schedule the group's LR is set fresh here
        gr_ = opt.param_groups[READER_GI]   # the last group, unless the reader was widened (then the added components' group follows it)
        if not (os.environ.get('LR_DECAY') or os.environ.get('WSD') or os.environ.get('WARM')): gr_['lr'] = LR * gr_['mult']
        gr_['lr'] *= reader_lr_factor(READER_STEP0 + step, READER_WARM, READER_RAMP)
        if wparams:   # the added components: their own late start, counted from the widening, and never above the reader's own factor
            gw_ = opt.param_groups[READER_GI + 1]
            if not (os.environ.get('LR_DECAY') or os.environ.get('WSD') or os.environ.get('WARM')): gw_['lr'] = LR * gw_['mult']
            gw_['lr'] *= wlr_
    opt.step()
    if step == 1 and os.environ.get('HANDOVER'): torch.cuda.synchronize(); print('HANDOVER: FIRST_STEP_OK', flush=True)   # g36: the S line is printed BEFORE the update
    if EMA:
        with torch.no_grad():
            for s_, p_ in zip(ema, ema_params): s_.mul_(EMA).add_(p_.detach(), alpha=1 - EMA)
    seen.extend(x_ for x_ in (bs_ if ACCUM > 1 else [e]) if not x_.get('moment')); seen = seen[-400:]   # (moment episodes have no questions: not in TRAINEVAL)
    if DATA_DIR and step % DATA_RESCAN == 0: data_rescan(step)
    if MTRIM and step % MTRIM == 0: mtrim()   # g35
    if MEMREP and (step % MEMREP == 0 or step == 1): memrep(step)   # g37
    if step % 5 == 0:
        r = {'step': step, 'ce': ce.item(), 'lm': lmce.item(), 'gn': gn, 'nseg': len(segs), 's_per_step': (time.time() - t0) / step, 'peak_mib': torch.cuda.max_memory_allocated() // 2**20, 'skipped': skipped, 'nonfinite': nan, 'spikes': spikes, **({'age_b_max': round(G.age_b.detach().norm(dim=-1).max().item(), 4)} if (AGE or ORDER) else {}), **({'src_b_max': round(G.src_b.detach().norm(dim=-1).max().item(), 4)} if ORDER else {}), **({'dpool': len(DPOOL)} if DISTRACT else {}), **({'tqr': ntqr} if RAWGAP else {})}
        print(json.dumps(r), flush=True); log.write(json.dumps(r) + '\n'); log.flush()
    if SAVE_EVERY and step % SAVE_EVERY == 0 and step % EVAL_EVERY != 0: save(step)   # cheap extra checkpoints for diagnosis (swap tests)
    if os.environ.get('HANDOVER_PAUSE') and SAVE_EVERY and step % SAVE_EVERY == 0 and os.path.exists(os.environ['HANDOVER_PAUSE']):   # g39 (12-28 13:08: the old run held 63 GB, the new one could not load beside it)
        torch.cuda.empty_cache(); print('HANDOVER_PAUSE: checkpoint', step, 'saved, GPU cache released (%d MiB reserved), waiting to be stopped' % (torch.cuda.memory_reserved() // 2**20), flush=True)
        while True: time.sleep(5)
    if os.path.exists(f'{out}/eval_every.txt'):
        try:
            xs = open(f'{out}/eval_every.txt').read().split(); EVAL_EVERY = int(xs[0]) or EVAL_EVERY
            if len(xs) > 1: os.environ['EVAL2_EVERY'] = xs[1]
        except Exception as ex: print('eval_every.txt ignored:', ex, flush=True)
    if step % EVAL_EVERY == 0 and all(torch.isfinite(p).all() for p in params + rparams + wparams):
        save(step)   # before the eval: an eval with long generated conclusions can take 40 min (v5 step 150), the checkpoint must not wait for it
        STATE['segs'] = STATE0; evaluate(step)
        for m_ in EVAL_STATES: STATE['segs'] = m_; evaluate(step, tag=f'EVALs{m_}'); STATE['segs'] = STATE0
        for r_ in EVAL_RATIOS[1:]: R_BASE = RATIO; RATIO = r_; evaluate(step, tag=f'EVALr{r_}'); RATIO = R_BASE   # the same questions at the other ratios
        if EVAL_AGE: RATIO_FIX = EVAL_AGE; evaluate(step, tag='EVALage'); RATIO_FIX = None
        for g_ in EVAL_MERGES: MERGE_EVAL = g_; evaluate(step, tag=f'EVALm{g_}'); MERGE_EVAL = 0
        if FREEQ_N: freeq(step)
        if EMA:
            ema_swap()
            try:
                evaluate(step, tag='EVALEMA')
                if held2 and step % int(os.environ.get('EVAL2_EVERY', 200)) == 0: evaluate(step, held=held2, tag='EVAL2EMA')
            finally: ema_swap()
        if held2 and step % int(os.environ.get('EVAL2_EVERY', 200)) == 0: evaluate(step, held=held2, tag='EVAL2')
        if seen: evaluate(step, held=list({id(x): x for x in seen[-200:]}.values())[:int(os.environ.get('TRAINEVAL_N', 16))], tag='TRAINEVAL')
if step % EVAL_EVERY != 0 or not os.path.exists(f'{out}/ckpt_{step}.pt'):   # always leave a final checkpoint
    if all(torch.isfinite(p).all() for p in params + rparams + wparams): evaluate(step); save(step)
print('done step', step, 'skipped', skipped, 'nonfinite', nan, flush=True)
