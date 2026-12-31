# NOTE: model-facing strings in this file were Chinese in the original runs; they are translated here for the public repo.
# 2026-12-29 step 1 (user: compress Glimmer's own image head into a few tokens the trunk can read). Input = Glimmer's native
# vision tokens of one frame (vision_tower -> adapter -> projection -> perception_emb_norm; 640x360 -> ~299 tokens). Compressor =
# 64 ordered learned queries, 3 blocks (cross-attention to the full tokens, self-attention among the queries, MLP) at width D,
# output -> 6656, EMA-centred, RMSNorm x scale; frame message = [start, 8 soft tokens, K tokens, end]. Matryoshka: each step a random
# K in {8,16,32,64} (only the first K queries run). Teacher = the same frozen Glimmer reading the full tokens in the same engine
# layout; loss = truncated forward KL (top-64) on the Luna answer positions (Luna text only as prompt + answer positions).
import os, sys, json, math, time, random, torch, torch.nn as nn, torch.nn.functional as F
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("MEMFRAC", "0.31"))); torch.set_num_threads(4)
sys.path.insert(0, "/root/work/vproj"); from vcommon import *
import numpy as np; from PIL import Image
E = os.environ.get; OUT = E("OUT", "/root/work/vproj/runC1"); os.makedirs(OUT, exist_ok=True)
DATA = E("DATA", "/root/work/vproj/data/luna_batch1_items.json"); BS = int(E("BS", 6)); LR = float(E("LR", 3e-4)); WARM = int(E("WARM", 30))
STEPS = int(E("STEPS", 400)); BUDGET = float(E("BUDGET_MIN", 100)) * 60; EVAL_STEPS = int(E("EVAL_STEPS", 100)); NEV = int(E("NEV", 20))
KS = [int(x) for x in E("KS", "8,16,32,64").split(",")]; KSMALL = [k for k in KS if k < 8]; P_SMALL = float(E("P_SMALL", 0.25)); SAVE_EVERY = int(E("SAVE_EVERY", 100)); W_M = float(E("W_M", 0)); MARGIN = float(E("MARGIN", 0.3)); MFRAC = float(E("MFRAC", 1.0)); INIT = E("INIT", ""); NATB = E("NATB") == "1"; POOL = E("POOL") == "1"; PSHAPE = {1: (1, 1), 2: (1, 2), 4: (2, 2), 8: (2, 4), 16: (4, 4), 32: (4, 8), 64: (8, 8)}; NGRID = (13, 23); TCH = int(E("TCH", 1)); NQ = 64; DW = int(E("DW", 1024)); NL = int(E("NL", 3)); NSOFT = int(E("NSOFT", 8)); MAXT = int(E("MAXT", 120)); P_DESC = float(E("P_DESC", 0.5))
DESC_Q = ["Describe the scene in front of you.", "What do you see? Be specific.", "What does it look like in front of you?", "Describe what you see."]; CHG_Q = ["What changed in the picture just now?", "How is the picture different from before?", "What happened between these two frames?"]
class Comp(nn.Module):
    def __init__(s, d_v=6656, D=DW, nq=NQ, L=NL, nsoft=NSOFT, ema=0.99):
        super().__init__(); s.ema = ema
        s.inp = nn.Sequential(nn.LayerNorm(d_v), nn.Linear(d_v, D)); s.q = nn.Parameter(torch.randn(nq, D) * 0.02)
        s.ca = nn.ModuleList([nn.MultiheadAttention(D, 8, batch_first=True) for _ in range(L)]); s.sa = nn.ModuleList([nn.MultiheadAttention(D, 8, batch_first=True) for _ in range(L)])
        s.mlp = nn.ModuleList([nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D)) for _ in range(L)])
        s.n1 = nn.ModuleList([nn.LayerNorm(D) for _ in range(L)]); s.n2 = nn.ModuleList([nn.LayerNorm(D) for _ in range(L)])
        s.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d_v)); s.scale = nn.Parameter(torch.ones(1)); s.bnd = nn.Parameter(torch.randn(2, d_v))
        s.soft = nn.Parameter(torch.randn(nsoft, d_v)) if nsoft else None; s.register_buffer("mu", torch.zeros(nq, d_v))
        if POOL:   # residual on area-pooled native tokens: the correction starts at zero, so step 0 = plain pooling
            nn.init.zeros_(s.out[1].weight); nn.init.zeros_(s.out[1].bias)
    @staticmethod
    def rms(x): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
    def forward(s, v, K):   # v (N, 6656) native tokens of one frame -> (K, 6656); only the first K queries exist
        kv = s.inp(v.float())[None]; h = s.q[:K][None]
        for ca, sa, mlp, n1, n2 in zip(s.ca, s.sa, s.mlp, s.n1, s.n2):
            x = n1(h); h = h + ca(x, kv, kv, need_weights=False)[0]; x = n2(h); h = h + sa(x, x, x, need_weights=False)[0]; h = h + mlp(h)
        o = s.out(h[0])
        if POOL:
            assert v.shape[0] == NGRID[0] * NGRID[1], v.shape
            g = v.float().reshape(NGRID[0], NGRID[1], -1).permute(2, 0, 1)[None]; pk = F.adaptive_avg_pool2d(g, PSHAPE[K]).flatten(2)[0].T
            return s.rms(pk + o) * s.scale
        if s.training:
            with torch.no_grad(): s.mu[:K].mul_(s.ema).add_((1 - s.ema) * o.detach())
        return s.rms(o - s.mu[:K]) * s.scale
    def wrap(s, x):
        if NATB: return torch.cat([IMS, x, IME], 0)   # native <|image_start|> ... <|image_end|> embeddings (frozen)
        b = s.rms(s.bnd); return torch.cat([b[:1]] + ([s.rms(s.soft)] if s.soft is not None else []) + [x, b[1:]], 0)
items = json.load(open(DATA)); TR = [i for i in items if i["split"] == "train"]; TE = [i for i in items if i["split"] == "test"]
G, tok = load(); Fm = Fmt(tok); kv0, NS = sys_kv(G, Fm); EOT = tok.convert_tokens_to_ids("<|eot|>"); st = stops(tok); embed = glim_vision()
with torch.no_grad(): IMS, IME = [G.emb(torch.tensor([[tok.convert_tokens_to_ids(t_)]], device="cuda"))[0].float() for t_ in ["<|image_start|>", "<|image_end|>"]]
FULLWRAP = (lambda v: torch.cat([IMS, v.float(), IME], 0)) if NATB else (lambda v: v)
VC = {}
def native(p):   # full native vision tokens of one frame (cached in RAM as fp16 on CPU, ~4 MB each)
    if p not in VC:
        if len(VC) > 1500: VC.pop(next(iter(VC)))
        VC[p] = embed(Image.open(p).convert("RGB")).half().cpu()
    return VC[p].cuda()
x0 = native(TR[0]["imgs"][0]).float(); print("native tokens", tuple(x0.shape), "L2 norm/token %.2f" % x0.norm(dim=-1).mean(), flush=True)
Cp = Comp().cuda(); print("compressor params %.1fM" % (sum(p.numel() for p in Cp.parameters()) / 1e6), flush=True)
def target(a): return tok(a, add_special_tokens=False)["input_ids"][:MAXT] + [EOT]
def sample(it, r):
    if it["qa"] and r.random() > P_DESC: q, a = r.choice(it["qa"]); return q, target(a)
    return r.choice(CHG_Q if it["kind"] == "pair" else DESC_Q), target(it["desc"])
def run(xs, mode, K=64, ckpt=False):
    """xs: (item, q, ans, image item). mode full (native tokens) | comp. Returns log-probs at the answer positions, lengths."""
    seqs, spans = [], []
    for it, q, ans, im in xs:
        Pc = []
        for p in im["imgs"]:
            v = native(p); Pc += [Fm.hh + Fm.t(PREFIX), (FULLWRAP(v) if mode == "full" else Cp.wrap(Cp(v, K))).to(torch.bfloat16), Fm.eot]
        Pc += [Fm.hh + Fm.t(q) + Fm.eot, Fm.speak + Fm.hu]
        e = torch.cat([embed_pieces(G, Pc), G.emb(torch.tensor(ans[:-1], device="cuda")[None])[0]], 0); n0 = e.shape[0] - len(ans); seqs.append(e); spans.append((n0, n0 + len(ans)))
    h, pos, mask, n = pad_batch(seqs); B = len(seqs); pos = pos + NS
    mask = torch.cat([torch.ones(B, mask.shape[1], NS, dtype=torch.bool, device="cuda"), mask], 2)
    h = layers(G, h, pos, mask, cache=PrefixKV(kv0, B), ckpt=ckpt)
    return G.logits(torch.cat([h[i, a:b] for i, (a, b) in enumerate(spans)], 0)).float().log_softmax(-1), [b - a for a, b in spans]
def wrong_of(it, r, pool):
    c = [o for o in pool if o["src"] == it["src"] and o["kind"] == it["kind"] and o["id"] != it["id"]]; return r.choice(c) if c else None
rv = random.Random(0); EV = {}
for it in TE:
    w = wrong_of(it, random.Random(it["id"]), TE)
    if w is None: continue
    key = f"{it['src']}_{it['kind']}"; EV.setdefault(key + "_desc", []).append((it, rv.choice(CHG_Q if it["kind"] == "pair" else DESC_Q), target(it["desc"]), w))
    if it["qa"]: q, a = rv.choice(it["qa"]); EV.setdefault(key + "_qa", []).append((it, q, target(a), w))
for k in EV: EV[k] = rv.sample(EV[k], min(NEV, len(EV[k])))
log = open(OUT + "/log.jsonl", "a")
def sce(lp, y, ln): return torch.stack([c.mean() for c in (-lp.gather(1, y[:, None])[:, 0]).split(ln)])
TCACHE = {}
@torch.no_grad()
def evaluate(tag):
    Cp.eval(); out = {}
    for k, xs in EV.items():
        r = {}
        for i in range(0, len(xs), 3):
            bt = xs[i:i + 3]; xr = [(it, q, a, it) for it, q, a, w in bt]; xw = [(it, q, a, w) for it, q, a, w in bt]; y = torch.cat([torch.tensor(a) for _, _, a, _ in bt]).cuda()
            if (k, i) not in TCACHE:
                lr_, ln = run(xr, "full"); lw_, _ = run(xw, "full"); TCACHE[(k, i)] = (sce(lr_, y, ln).tolist(), sce(lw_, y, ln).tolist())
            tr_, tw_ = TCACHE[(k, i)]; r.setdefault("full_right", []).extend(tr_); r.setdefault("full_wrong", []).extend(tw_)
            for K in KS:
                lr_, ln = run(xr, "comp", K); lw_, _ = run(xw, "comp", K); r.setdefault(f"K{K}_right", []).extend(sce(lr_, y, ln).tolist()); r.setdefault(f"K{K}_wrong", []).extend(sce(lw_, y, ln).tolist())
        m = {a: float(np.mean(b)) for a, b in r.items()}; fg = m["full_wrong"] - m["full_right"]
        o = {"full_ce": round(m["full_right"], 4), "full_dCE_wrong": round(fg, 4)}
        for K in KS: o[f"K{K}"] = {"ce_minus_full": round(m[f"K{K}_right"] - m["full_right"], 4), "dCE_wrong": round(m[f"K{K}_wrong"] - m[f"K{K}_right"], 4), "wrong_gap_vs_full": round((m[f"K{K}_wrong"] - m[f"K{K}_right"]) / fg, 3) if fg > 0 else None}
        o["n"] = len(xs); out[k] = o; print("   ", k, json.dumps(o), flush=True)
    log.write(json.dumps({"tag": tag, "eval": out}) + "\n"); log.flush(); Cp.train(); return out
@torch.no_grad()
def gen(tag, n=5, K=16):
    Cp.eval(); xs = random.Random(3).sample([x for k, v in EV.items() if k.endswith("_desc") and "single" in k for x in v], n); rows = []
    for it, q, a, w in xs:
        Pc = []
        for p in it["imgs"]: Pc += [Fm.hh + Fm.t(PREFIX), Cp.wrap(Cp(native(p), K)).to(torch.bfloat16), Fm.eot]
        Es = [embed_pieces(G, Pc + [Fm.hh + Fm.t(q) + Fm.eot, Fm.speak + Fm.hu])]
        Pf = []
        for p in it["imgs"]: Pf += [Fm.hh + Fm.t(PREFIX), FULLWRAP(native(p)).to(torch.bfloat16), Fm.eot]
        Es.append(embed_pieces(G, Pf + [Fm.hh + Fm.t(q) + Fm.eot, Fm.speak + Fm.hu]))
        o = gen_prefix(G, kv0, NS, Es, max_new=90, stop=st)
        rows.append({"id": it["id"], "img": it["imgs"], "K": K, "student": tok.decode([t for t in o[0][0] if t not in st]), "full": tok.decode([t for t in o[1][0] if t not in st]), "luna": it["desc"]})
        print("GEN", tag, it["id"], "| K%d:" % K, rows[-1]["student"][:150].replace("\n", " "), "| FULL:", rows[-1]["full"][:150].replace("\n", " "), flush=True)
    json.dump(rows, open(f"{OUT}/gen_{tag}.json", "w"), ensure_ascii=False, indent=1); Cp.train()
if INIT:
    ck_ = torch.load(INIT); Cp.load_state_dict({k: v.float() for k, v in ck_["C"].items()}); print("init from", INIT, "step", ck_["step"], flush=True)
opt = torch.optim.AdamW(Cp.parameters(), lr=LR, weight_decay=0.01, betas=(0.9, 0.98))
save = lambda step: torch.save({"C": {k: v.to(torch.bfloat16) for k, v in Cp.state_dict().items()}, "cfg": {"DW": DW, "NL": NL, "NSOFT": NSOFT, "NQ": NQ, "POOL": POOL, "PSHAPE": PSHAPE, "NGRID": NGRID, "NATB": NATB}, "step": step}, OUT + "/comp.pt")
print("CONFIG", json.dumps({"P_SMALL": P_SMALL, "W_M": W_M, "MARGIN": MARGIN, "MFRAC": MFRAC, "INIT": INIT, "STEPS": STEPS, "POOL": POOL, "NATB": NATB, "BS": BS, "LR": LR, "WARM": WARM, "DW": DW, "NL": NL, "NSOFT": NSOFT, "KS": KS, "P_DESC": P_DESC, "MAXT": MAXT, "NEV": NEV}), flush=True)
if E("EVAL0", "1") == "1": evaluate("step0")
rng = random.Random(1); t0 = time.time(); step = 0; ra = {}
while step < STEPS and time.time() - t0 < BUDGET and not os.path.exists(OUT + "/STOP"):
    step += 1; f = min(1, step / WARM) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, step / STEPS))))
    for g in opt.param_groups: g["lr"] = LR * f
    K = rng.choice(KSMALL) if KSMALL and rng.random() < P_SMALL else rng.choice([k for k in KS if k >= 8]); bt = []
    for _ in range(BS): it = rng.choice(TR); q, a = sample(it, rng); bt.append((it, q, a, it))
    with torch.no_grad():   # teacher in chunks of TCH (full native tokens are long; MoE/MLP activations)
        parts = [run(bt[c:c + TCH], "full") for c in range(0, len(bt), TCH)]; lt = torch.cat([p[0] for p in parts], 0); ln = [x for p in parts for x in p[1]]
        tl, ti = lt.topk(64, -1); pt = tl.exp(); del parts, lt
    ls, _ = run(bt, "comp", K, ckpt=True); kl = (pt * (tl - ls.gather(1, ti))).sum(1).mean(); loss = kl
    if W_M > 0:   # mismatch margin: the answer must be likelier with its own frame than with another frame of the same source and kind
        nm = max(1, int(round(MFRAC * len(bt)))); xw = [(it, q, a, wrong_of(it, rng, TR)) for it, q, a, _ in bt[:nm]]; keep = [i for i, x in enumerate(xw) if x[3] is not None]
        if keep:
            y = torch.cat([torch.tensor(a) for _, _, a, _ in bt]).cuda(); cr = sce(ls, y, ln)[keep]
            lw, lnw = run([xw[i] for i in keep], "comp", K, ckpt=True); yw = torch.cat([torch.tensor(xw[i][2]) for i in keep]).cuda(); cw = sce(lw, yw, lnw)
            mg = F.relu(MARGIN + cr - cw).mean(); loss = loss + W_M * mg; ra.setdefault("margin", []).append(mg.item()); ra.setdefault("mgap", []).extend((cw - cr).tolist())
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(Cp.parameters(), 1.0); opt.step()
    ra.setdefault(K, []).append(kl.item())
    if step % 20 == 0:
        mgl = ra.pop("margin", None); mgp = ra.pop("mgap", None)
        o = {"step": step, "kl_by_K": {k_: round(float(np.mean(v)), 4) for k_, v in sorted(ra.items())}, "margin": round(float(np.mean(mgl)), 4) if mgl else None, "train_gap_median": round(float(np.median(mgp)), 4) if mgp else None, "s": round(time.time() - t0), "lr": round(LR * f, 7), "mem": torch.cuda.max_memory_allocated() // 2**20}
        print(json.dumps(o), flush=True); log.write(json.dumps(o) + "\n"); log.flush(); ra = {}
    if SAVE_EVERY and step % SAVE_EVERY == 0: save(step)
    if step % EVAL_STEPS == 0: print(f"step{step}", flush=True); evaluate(f"step{step}"); save(step); gen(f"step{step}")
print(f"final{step}", flush=True); evaluate(f"final{step}"); save(step); gen(f"final{step}"); print("TRAIN_DONE", step, flush=True)
