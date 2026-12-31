# 2026-12-30: fast core v1 (user: body = main line; "STEVE-1 / fast loop / slow loop are one whole"; fast eye = general DINO, not STEVE's CNN;
# fast loop always runs WITH the slow loop -> every window has her real L26, no empty token).
# Data: VPT contractor videos (20 fps, 640x360, real human keyboard/mouse in the jsonl) + her L26 at 1 s ticks (L26 dir, one file per
# video: {"t": [n] video seconds, "l26": [n,6656]}). Windows of WIN_S=3 s at 10 fps (30 frames).
# Net: frozen DINOv2-small on 182x322 (13x23 = 299 patches) -> learned attention pool (64 queries, 2 layers) -> per frame 64 tokens
#      + L26 token + previous-action token + ACT query -> causal (block-causal over frames) transformer -> heads on ACT:
#      11 buttons (BCE) + camera yaw/pitch 11 mu-law bins each (CE, VPT binning: 0.15 deg/px, max 10 deg, mu 10).
# Held-out videos by name hash. Eval: button acc/F1, camera NLL + bin acc + corr of expected deg, copy-previous baseline,
# and the L26 test: swap L26 across the batch -> loss change and action KL (does her state move the body?).
import os; ROOT = os.environ.get("GROWTH_ROOT", os.path.abspath("."))   # data / model root (was a server path)
import os, sys, json, time, glob, math, random, zlib, threading, queue
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, av
E = os.environ.get
if E("CAP_GB"): torch.cuda.set_per_process_memory_fraction(float(E("CAP_GB")) / (torch.cuda.get_device_properties(0).total_memory / 2**30))
torch.set_num_threads(2)
H = ROOT + ""; VD = E("VIDS", H + "/data/minecraft/vpt7"); LD = E("L26", H + "/work/fastcore/l26"); OUT = E("OUT", H + "/work/fastcore/run1")
os.makedirs(OUT, exist_ok=True); os.makedirs(LD, exist_ok=True)
WIN, FPS, BS, STEPS, LR = int(E("WIN", 30)), 10, int(E("BS", 12)), int(E("STEPS", 20000)), float(E("LR", 3e-4))
D, NQ, NL, EV, BUDGET = 512, 64, int(E("NL", 6)), int(E("EVAL_EVERY", 500)), float(E("BUDGET_H", 10)) * 3600
BUT = [("k", "key.keyboard.w"), ("k", "key.keyboard.s"), ("k", "key.keyboard.a"), ("k", "key.keyboard.d"), ("k", "key.keyboard.space"),
       ("k", "key.keyboard.left.shift"), ("k", "key.keyboard.left.control"), ("k", "key.keyboard.e"), ("k", "key.keyboard.q"), ("b", 0), ("b", 1)]
NB, NC = len(BUT), 11
def mulaw_bin(deg):
    x = np.clip(deg, -10, 10) / 10; y = np.sign(x) * np.log1p(10 * np.abs(x)) / np.log1p(10); return np.round((y + 1) / 2 * (NC - 1)).astype(np.int64)
BIN_DEG = np.array([np.sign(y) * (np.expm1(abs(y) * np.log1p(10)) / 10) * 10 for y in np.linspace(-1, 1, NC)], np.float32)

# ---- L26 store: build per-video files from the 25 real-L26 episodes (tick_mat/l26_s10 + episodes.jsonl) if missing
def build_l26_from_eps():
    S = H + "/work/tick_mat"; per = {}
    for l in open(S + "/episodes.jsonl"):
        m = json.loads(l); p = f"{S}/l26_s10/{m['episode']:04d}.pt"
        if not os.path.exists(p): continue
        d = torch.load(p, weights_only=False); e = torch.load(f"{S}/ep3/{m['episode']:04d}.pt", weights_only=False)
        per.setdefault(m["video"], []).append((np.asarray(e["t"], np.float64) + m["t0"], d["l26"].half()))
    for v, parts in per.items():
        o = f"{LD}/{v}.pt"
        if os.path.exists(o): continue
        t = np.concatenate([a for a, _ in parts]); l = torch.cat([b for _, b in parts]); k = np.argsort(t, kind="stable")
        torch.save({"t": torch.tensor(t[k]), "l26": l[torch.as_tensor(k)], "src": "l26_s10 episodes (sft10, live generation)"}, o)
if E("BUILD_EPS", "1") == "1": build_l26_from_eps()

def acts(v):   # per 20 fps frame: [11 buttons], dx px, dy px
    c = f"{OUT}/../actcache/{v}.npy"; os.makedirs(os.path.dirname(c), exist_ok=True)
    if os.path.exists(c): return np.load(c)
    R = []
    for l in open(f"{VD}/{v}.jsonl", encoding="utf-8", errors="replace"):
        try: j = json.loads(l)
        except Exception: R.append(np.zeros(NB + 2, np.float32)); continue
        k = set(j.get("keyboard", {}).get("keys", [])); m = j.get("mouse", {}); b = set(m.get("buttons", []))
        R.append(np.array([float(x in k) if t == "k" else float(x in b) for t, x in BUT] + [m.get("dx", 0.0), m.get("dy", 0.0)], np.float32))
    a = np.stack(R); np.save(c, a); return a
L26 = {}
def l26(v):
    if v not in L26: d = torch.load(f"{LD}/{v}.pt", weights_only=False); L26[v] = (d["t"].numpy(), d["l26"])
    return L26[v]
vids = sorted(os.path.basename(p)[:-3] for p in glob.glob(LD + "/*.pt") if os.path.exists(f"{VD}/{os.path.basename(p)[:-3]}.mp4"))
held = [v for v in vids if zlib.crc32(v.encode()) % 10 == 0]; train = [v for v in vids if v not in held]
if not held: held = train[-1:]; train = train[:-1]
print("videos", len(vids), "train", len(train), "held", len(held), flush=True)

def windows(v):   # start seconds where every frame time has a L26 tick within the last 1.5 s
    t, _ = l26(v); ok = []
    for s in np.arange(0, t.max() - WIN / FPS, 0.5):
        ft = s + np.arange(WIN) / FPS; i = np.searchsorted(t, ft, "right") - 1
        if (i >= 0).all() and (ft - t[np.maximum(i, 0)] <= 1.5).all(): ok.append(float(s))
    return ok
WN = {v: windows(v) for v in vids}; train = [v for v in train if WN[v]]; held = [v for v in held if WN[v]]
print("windows train", sum(len(WN[v]) for v in train), "held", sum(len(WN[v]) for v in held), flush=True)

def sample(v, s):
    c = av.open(f"{VD}/{v}.mp4"); st = c.streams.video[0]; st.thread_type = "NONE"; fps = float(st.average_rate)
    f0 = int(round(s * fps)); idx = [f0 + 2 * j for j in range(WIN)]; want = set(idx); fr = {}
    c.seek(int(max(0, s - 0.1) / st.time_base), stream=st, backward=True)
    for f in c.decode(st):
        n = int(round(float(f.pts * st.time_base) * fps))
        if n in want: fr[n] = np.asarray(f.to_image().resize((322, 182)))
        if n >= idx[-1]: break
    c.close()
    if len(fr) < WIN: return None
    X = np.stack([fr[i] for i in idx]); A = acts(v); t, L = l26(v)
    def lab(i):   # action after frame i = 2 sub-frames i, i+1: buttons OR, camera summed
        a = A[i:i + 2] if i + 2 <= len(A) else A[max(0, len(A) - 2):]
        return a[:, :NB].max(0), a[:, NB:].sum(0) * 0.15
    Y = [lab(i) for i in idx]; P = [lab(i - 2) if i >= 2 else (np.zeros(NB, np.float32), np.zeros(2, np.float32)) for i in idx]
    li = np.searchsorted(t, s + np.arange(WIN) / FPS, "right") - 1
    return (torch.from_numpy(X), L[torch.as_tensor(li)].float(),
            torch.tensor(np.stack([y[0] for y in Y])), torch.tensor(np.stack([mulaw_bin(y[1]) for y in Y])),
            torch.tensor(np.stack([y[1] for y in Y])), torch.tensor(np.stack([p[0] for p in P])), torch.tensor(np.stack([mulaw_bin(p[1]) for p in P])))
def batch_of(items):
    out = [x for x in (sample(v, s) for v, s in items) if x is not None]
    return [torch.stack([o[k] for o in out]) for k in range(7)]
Q = queue.Queue(maxsize=6)
def loader(seed):
    r = random.Random(seed)
    while True:
        try: Q.put(batch_of([(v, r.choice(WN[v])) for v in (r.choice(train) for _ in range(BS))]))
        except Exception as e: print("loader", repr(e), flush=True)
for k in range(int(E("WORKERS", 3))): threading.Thread(target=loader, args=(k,), daemon=True).start()
rh = random.Random(7); HELD_SET = [(v, rh.choice(WN[v])) for v in (rh.choice(held) for _ in range(int(E("NHELD", 96))))]

from transformers import AutoModel
dino = AutoModel.from_pretrained("facebook/dinov2-small", dtype=torch.bfloat16).cuda().eval()
MEAN = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]; STD = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]
@torch.no_grad()
def eye(X):   # [B,T,182,322,3] uint8 -> [B,T,299,384]
    B, T = X.shape[:2]; x = X.cuda().flatten(0, 1).permute(0, 3, 1, 2).float() / 255; x = ((x - MEAN) / STD).bfloat16()
    return torch.cat([dino(pixel_values=x[i:i + 120]).last_hidden_state[:, 1:] for i in range(0, len(x), 120)]).float().view(B, T, -1, 384)

class Block(nn.Module):
    def __init__(s, cross=False):
        super().__init__(); s.n1 = nn.LayerNorm(D); s.a = nn.MultiheadAttention(D, 8, batch_first=True); s.n2 = nn.LayerNorm(D)
        s.m = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D)); s.cross = cross
    def forward(s, x, kv=None, mask=None):
        h = s.n1(x); k = kv if s.cross else h
        x = x + s.a(h, k, k, attn_mask=mask, need_weights=False)[0]; return x + s.m(s.n2(x))
class FastCore(nn.Module):
    def __init__(s):
        super().__init__()
        s.pin = nn.Linear(384, D); s.ppos = nn.Parameter(torch.zeros(299, D)); s.q = nn.Parameter(torch.randn(NQ, D) * 0.02)
        s.pool = nn.ModuleList([Block(cross=True) for _ in range(2)])
        s.lin = nn.Sequential(nn.LayerNorm(6656), nn.Linear(6656, D)); s.ab = nn.Linear(NB, D); s.ac = nn.Embedding(NC * NC, D)
        s.act = nn.Parameter(torch.randn(1, D) * 0.02); s.typ = nn.Parameter(torch.zeros(NQ + 3, D)); s.tpos = nn.Parameter(torch.zeros(WIN, D))
        s.tf = nn.ModuleList([Block() for _ in range(NL)]); s.no = nn.LayerNorm(D)
        s.hb = nn.Linear(D, NB); s.hx = nn.Linear(D, NC); s.hy = nn.Linear(D, NC)
        n = NQ + 3; fr = torch.arange(WIN).repeat_interleave(n); s.register_buffer("mask", fr[None, :] > fr[:, None])   # True = blocked
    def forward(s, P, L, pb, pc):   # P [B,T,299,384], L [B,T,6656], prev buttons [B,T,NB], prev cam bins [B,T,2]
        B, T = P.shape[:2]; kv = s.pin(P.flatten(0, 1)) + s.ppos; q = s.q.expand(B * T, -1, -1)
        for b in s.pool: q = b(q, kv)
        q = q.view(B, T, NQ, D)
        tok = torch.cat([q, s.lin(L)[:, :, None], (s.ab(pb) + s.ac(pc[..., 0] * NC + pc[..., 1]))[:, :, None], s.act.expand(B, T, 1, D)], 2)
        x = (tok + s.typ + s.tpos[:T, None]).flatten(1, 2); m = s.mask[:x.shape[1], :x.shape[1]]
        for b in s.tf: x = b(x, mask=m)
        a = s.no(x.view(B, T, NQ + 3, D)[:, :, -1]); return s.hb(a), s.hx(a), s.hy(a)
net = FastCore().cuda(); opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.05)
print("params", sum(p.numel() for p in net.parameters()) / 1e6, "M", flush=True)
def losses(out, yb, yc):
    lb, lx, ly = out
    return F.binary_cross_entropy_with_logits(lb.float(), yb), F.cross_entropy(lx.float().flatten(0, 1), yc[..., 0].flatten()) + F.cross_entropy(ly.float().flatten(0, 1), yc[..., 1].flatten())

@torch.no_grad()
def evaluate(tag):
    net.eval(); R = {"lb": [], "lc": [], "lb_sw": [], "lc_sw": [], "kl": [], "acc": [], "acc_copy": [], "cacc": [], "ex": [], "tx": []}; TP = FP = FN = 0
    for i in range(0, len(HELD_SET), BS):
        b = batch_of(HELD_SET[i:i + BS])
        if not len(b[0]): continue
        X, L, yb, yc, ydeg, pb, pc = [z.cuda() for z in b]; P = eye(X)
        with torch.autocast("cuda", torch.bfloat16):
            o = net(P, L, pb, pc); o2 = net(P, L.roll(1, 0), pb, pc)
        a, c = losses(o, yb, yc); a2, c2 = losses(o2, yb, yc); R["lb"].append(a.item()); R["lc"].append(c.item()); R["lb_sw"].append(a2.item()); R["lc_sw"].append(c2.item())
        px, px2 = o[1].float().log_softmax(-1), o2[1].float().log_softmax(-1); R["kl"].append((px.exp() * (px - px2)).sum(-1).mean().item())
        pr = (o[0].float() > 0).float(); R["acc"].append((pr == yb).float().mean().item()); R["acc_copy"].append((pb == yb).float().mean().item())
        TP += (pr * yb).sum().item(); FP += (pr * (1 - yb)).sum().item(); FN += ((1 - pr) * yb).sum().item()
        R["cacc"].append(((o[1].argmax(-1) == yc[..., 0]) & (o[2].argmax(-1) == yc[..., 1])).float().mean().item())
        R["ex"].append((px.exp() * torch.tensor(BIN_DEG, device="cuda")).sum(-1).flatten().cpu()); R["tx"].append(ydeg[..., 0].flatten().cpu())
    ex, tx = torch.cat(R.pop("ex")), torch.cat(R.pop("tx")); m = {k: round(float(np.mean(v)), 4) for k, v in R.items()}
    m["yaw_corr"] = round(float(torch.corrcoef(torch.stack([ex, tx]))[0, 1]), 4); m["btn_f1"] = round(2 * TP / max(1, 2 * TP + FP + FN), 4); m["tag"] = tag
    print("EVAL", json.dumps(m), flush=True); open(OUT + "/eval.jsonl", "a").write(json.dumps(m) + "\n"); net.train(); return m

if E("EVAL0", "1") == "1": evaluate("step0")
t0 = time.time(); step = 0; ra = {}
while step < STEPS and time.time() - t0 < BUDGET and not os.path.exists(OUT + "/STOP"):
    step += 1; f = min(1, step / 500) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / STEPS)))
    for g in opt.param_groups: g["lr"] = LR * f
    X, L, yb, yc, ydeg, pb, pc = [z.cuda() for z in Q.get()]; P = eye(X)
    with torch.autocast("cuda", torch.bfloat16): a, c = losses(net(P, L, pb, pc), yb, yc)
    loss = a + 0.5 * c; opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    for k, v in (("lb", a.item()), ("lc", c.item())): ra[k] = 0.98 * ra.get(k, v) + 0.02 * v
    if step % 50 == 0: print(json.dumps({"step": step, **{k: round(v, 4) for k, v in ra.items()}, "q": Q.qsize(), "min": round((time.time() - t0) / 60, 1)}), flush=True)
    if step % EV == 0:
        evaluate(f"step{step}"); torch.save({"net": net.state_dict(), "step": step}, OUT + "/fc.pt")
evaluate(f"final{step}"); torch.save({"net": net.state_dict(), "step": step}, OUT + "/fc.pt")
