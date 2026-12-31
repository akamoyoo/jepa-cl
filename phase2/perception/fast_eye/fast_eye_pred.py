# 12-30 PREDICTION head (glance residual / D1 surprise): same model, but the DINO window ends AHEAD s before the target K2,
# so it predicts the next K2 from the past only. surprise = actual - predicted. Init from fast eye v2. Baseline = copy previous K2.
# (orig) fast eye v0: DINOv2-small (16x384 per frame, 10 fps) -> the runC6 compressor's K2 (and K4) tokens (every 0.5 s),
# so a cheap per-frame eye speaks the same token language Glimmer already reads. Causal: each target at time t sees DINOv2
# frames in [t-1 s, t]. Model: per-frame MLP + small causal transformer over the last 10 frames + K learned queries.
# Data: sanhao/vpt_feat/*.pt (ext_vpt.py), mmap-loaded. Held-out = every 10th video. Metrics on held-out: cosine to target,
# retrieval@1 among the batch (does the prediction pick its own frame out of 256), and the "copy previous K2" baseline.
import os; ROOT = os.environ.get("GROWTH_ROOT", os.path.abspath("."))   # data / model root (was a server path)
import os, glob, random, time, json, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); random.seed(0); torch.set_num_threads(4); dev = "cuda"
D = ROOT + "/work/vpt_feat"; OUT = ROOT + "/work/fast_eye/pred"; os.makedirs(OUT, exist_ok=True)
files = sorted(glob.glob(D + "/*.pt")); test = files[::10]; train = [f for f in files if f not in set(test)]
KS = int(os.environ.get("K", 2)); WIN = 10; AHEAD = float(os.environ.get("AHEAD", 0.5))
def load(f): return torch.load(f, mmap=True, weights_only=False)
def samples(f, n):
    d = load(f); dt = torch.tensor(d["dino_t"]); kt = torch.tensor(d["k_t"]); out = []
    ok = [i for i in range(1, len(kt)) if (dt <= kt[i] - AHEAD + 1e-3).sum() >= WIN]
    for i in random.sample(ok, min(n, len(ok))):
        j = int((dt <= kt[i] - AHEAD + 1e-3).sum()) - 1; x = d["dino"][j - WIN + 1:j + 1].float(); y = d[f"k{KS}"][i].float()
        yp = d[f"k{KS}"][i - 1].float() if i > 0 else y
        out.append((x, y, yp))
    return out
class FastEye(nn.Module):
    def __init__(s, d=512, L=3, K=KS):
        super().__init__(); s.inp = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, d)); s.pos = nn.Parameter(torch.zeros(1, WIN * 16, d))
        s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 4 * d, 0.1, batch_first=True, norm_first=True), L)
        s.q = nn.Parameter(torch.randn(K, d) * 0.02); s.ca = nn.MultiheadAttention(d, 8, batch_first=True); s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 6656))
        s.scale = nn.Parameter(torch.ones(1))
    def forward(s, x):            # x (B, WIN, 16, 384)
        B = x.shape[0]; h = s.inp(x).reshape(B, WIN * 16, -1) + s.pos; h = s.tr(h)
        o = s.ca(s.q[None].expand(B, -1, -1), h, h, need_weights=False)[0]; o = s.out(o)
        return o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-5) * s.scale
M = FastEye().to(dev); M.load_state_dict(torch.load(ROOT + "/work/fast_eye/v2/fast_eye_k2.pt")["M"]); opt = torch.optim.AdamW(M.parameters(), lr=3e-4, weight_decay=0.01)
with torch.no_grad():   # match the compressor's output scale
    y0 = torch.stack([s[1] for f in random.sample(train, 40) for s in samples(f, 16)]); pass
    MU = y0.mean(0).to(dev)   # (K,6656): the frame-independent part; K2 of Minecraft frames is ~99% this (copy-previous cos 0.989)
TE = [s for f in test for s in samples(f, 40)]; print("train files", len(train), "test samples", len(TE), "target rms", round(float(M.scale), 3), flush=True)
def loss_fn(p, y): return (1 - F.cosine_similarity(p - MU, y - MU, dim=-1)).mean() + 0.1 * F.mse_loss(p, y) / float(M.scale.detach()) ** 2   # centred: learn what changes
@torch.no_grad()
def evaluate():
    M.eval(); cs, cp, r1, n = 0.0, 0.0, 0, 0
    for i in range(0, len(TE), 256):
        b = TE[i:i + 256]; x = torch.stack([s[0] for s in b]).to(dev); y = torch.stack([s[1] for s in b]).to(dev); yp = torch.stack([s[2] for s in b]).to(dev)
        p = M(x); cs += F.cosine_similarity(p - MU, y - MU, dim=-1).mean(-1).sum().item(); cp += F.cosine_similarity(yp - MU, y - MU, dim=-1).mean(-1).sum().item()
        pf, yf = F.normalize((p - MU).flatten(1), dim=-1), F.normalize((y - MU).flatten(1), dim=-1); r1 += (pf @ yf.T).argmax(1).eq(torch.arange(len(b), device=dev)).sum().item(); n += len(b)
    M.train(); return {"cos_centred": round(cs / n, 4), "copy_prev_cos_centred": round(cp / n, 4), "retr@1_of_256": round(r1 / n, 4)}
print("EVAL0", json.dumps(evaluate()), flush=True)
STEPS = int(os.environ.get("STEPS", 4000)); t0 = time.time(); best = -1
for step in range(1, STEPS + 1):
    b = [s for f in random.sample(train, 8) for s in samples(f, 8)]
    x = torch.stack([s[0] for s in b]).to(dev); y = torch.stack([s[1] for s in b]).to(dev)
    loss = loss_fn(M(x), y); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0); opt.step()
    if step % 100 == 0: print("step", step, round(loss.item(), 4), int(time.time() - t0), "s", flush=True)
    if step % 500 == 0:
        r = evaluate(); print("EVAL", step, json.dumps(r), flush=True)
        if r["cos_centred"] > best: best = r["cos_centred"]; torch.save({"M": M.state_dict(), "K": KS, "win": WIN, "ahead": AHEAD, "step": step, "eval": r}, f"{OUT}/fast_eye_pred_k{KS}.pt")
print("DONE", best, flush=True)
