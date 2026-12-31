# 2026-12-30 16:4x: action head conditioned on HER L26 (user: "everything should be continuous, there should not even be a set_goal").
# Final structure only (no image-only control, user/the engine lead): input = her latest L26 (6656) + fast-eye DINO window (last 1 s, 10 frames x 16 x 384);
# output = the next 0.5 s of VPT keyboard/mouse (5 steps at 10 Hz): 9 keys + attack/use (BCE), gui (BCE), mouse dx/dy (tanh units, MSE), hotbar (CE).
# Data (already recorded, no new teacher data):
#   rec_int/out/b*/<seg>.pt : h_int (L26 right after her own intention self block, at t0) + h_seg (L26 after each of 4 K16 frames, t0+2..8)
#   rec_hid/out/<video>.hid.pt : passive L26 every 2 s (layer 26 = index 0) - she is just watching, no intention
#   vpt_feat/<video>.pt (dino 10 fps) + <video>.act.npy (20 fps actions, fast_eye_act.py encoding)
# Held-out = whole videos (10 %). Out: acthead/acthead.pt, acthead/eval.json, acthead/moments.jsonl
import os; ROOT = os.environ.get("GROWTH_ROOT", os.path.abspath("."))   # data / model root (was a server path)
import os, sys, json, glob, random, time, torch, torch.nn as nn, torch.nn.functional as F, numpy as np
CAP = float(os.environ.get("CAP_GB", 0))
if CAP: torch.cuda.set_per_process_memory_fraction(CAP * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
random.seed(0); torch.manual_seed(0); dev = "cuda"; S = ROOT + "/work"; V = S + "/vpt_feat"; O = S + "/acthead"; os.makedirs(O, exist_ok=True)
WIN, NS, STEP = 10, 5, 0.1; NK = 9; AD = 23   # act.npy: 9 keys, dx, dy, b0, b1, gui, 9 hotbar
KEYN = ["w", "a", "s", "d", "space", "shift", "ctrl", "e", "q"]
STEPS = int(os.environ.get("STEPS", 6000)); BS = int(os.environ.get("BS", 256)); PER_SEG = 10; PER_HID = int(os.environ.get("PER_HID", 400))
vids = sorted({os.path.basename(p)[:-3] for p in glob.glob(V + "/*.pt")}); random.shuffle(vids); HELD = set(vids[:max(1, len(vids) // 10)])
# ---- index: (video, t, L26 source, kind, text)
idx = []
for p in glob.glob(S + "/rec_int/out/b[1-4]/*.pt"):
    d = torch.load(p, weights_only=False); v, t0 = d["seg"].rsplit("_", 1)[0], float(d["t0"])
    hs = [(t0, d["h_int"])] + list(zip([float(x) for x in d["t_seg"]], d["h_seg"]))
    for _ in range(PER_SEG):
        t = t0 + random.uniform(0.5, 9.5); h = [x for x in hs if x[0] <= t][-1][1]
        idx.append((v, t, h.half(), "int", d["self"]))
n_int = len(idx)
for p in glob.glob(S + "/rec_hid/out/*.hid.pt"):
    d = torch.load(p, weights_only=False); v = os.path.basename(p)[:-7]; ts = [float(x) for x in d["t"]]; H = d["hid"][:, 0]
    for _ in range(PER_HID):
        i = random.randrange(len(ts)); t = ts[i] + random.uniform(0.2, 1.9); idx.append((v, t, H[i].half(), "passive", ""))
idx = [x for x in idx if os.path.exists(f"{V}/{x[0]}.act.npy") or os.path.exists(f"{V}/{x[0]}.jsonl")]
print("samples", n_int, "intention +", len(idx) - n_int, "passive; held videos", len(HELD), flush=True)
KEYS = ["key.keyboard.w", "key.keyboard.a", "key.keyboard.s", "key.keyboard.d", "key.keyboard.space", "key.keyboard.left.shift",
        "key.keyboard.left.control", "key.keyboard.e", "key.keyboard.q"]
def act_arr(v):   # same encoding as fast_eye/fast_eye_act.py (cached next to the features)
    c = f"{V}/{v}.act.npy"
    if os.path.exists(c): return np.load(c)
    rows = []
    for l in open(f"{V}/{v}.jsonl", encoding="utf-8", errors="replace"):
        try: j = json.loads(l)
        except Exception: rows.append(np.zeros(AD, np.float32)); continue
        k = set(j.get("keyboard", {}).get("keys", [])); m = j.get("mouse", {}); b = set(m.get("buttons", []))
        r = [float(x in k) for x in KEYS] + [np.tanh(m.get("dx", 0) / 20), np.tanh(m.get("dy", 0) / 20), float(0 in b), float(1 in b), float(j.get("isGuiOpen", False))]
        hb = np.zeros(9, np.float32); hb[int(j.get("hotbar", 0)) % 9] = 1; rows.append(np.concatenate([np.array(r, np.float32), hb]))
    a = np.stack(rows) if rows else np.zeros((1, AD), np.float32); np.save(c, a); return a
FE = {}
def feat(v):
    if v not in FE:
        d = torch.load(f"{V}/{v}.pt", mmap=True, weights_only=False); FE[v] = (d["dino"], np.array(d["dino_t"]), act_arr(v), d["fps"])
    return FE[v]
def make(s):
    v, t, h, kind, _ = s; D, dt, A, fps = feat(v); j = int((dt <= t + 1e-3).sum()) - 1
    if j < WIN - 1: return None
    e = [int(round((t + (k + 1) * STEP) * fps)) for k in range(NS)]
    if e[-1] >= len(A): return None
    return D[j - WIN + 1:j + 1], h, torch.from_numpy(A[e])
tr = [s for s in idx if s[0] not in HELD]; te = [s for s in idx if s[0] in HELD]; print("train", len(tr), "held", len(te), flush=True)
class Head(nn.Module):
    def __init__(s):
        super().__init__()
        s.fe = nn.Sequential(nn.Linear(384, 128), nn.GELU()); s.fr = nn.Linear(16 * 128, 384)        # per frame: 16 DINO tokens -> 384
        s.tm = nn.GRU(384, 384, batch_first=True); s.hp = nn.Sequential(nn.LayerNorm(6656), nn.Linear(6656, 384), nn.GELU())
        s.mx = nn.Sequential(nn.Linear(768, 768), nn.GELU(), nn.Dropout(0.1), nn.Linear(768, 768), nn.GELU())
        s.out = nn.Linear(768, NS * (NK + 2 + 1 + 2 + 9))
    def forward(s, x, h):
        B = x.shape[0]; f = s.fr(s.fe(x).reshape(B, WIN, -1)); _, g = s.tm(f); z = s.mx(torch.cat([g[0], s.hp(h)], -1))
        return s.out(z).reshape(B, NS, -1)
def loss_fn(o, a):
    lb = torch.cat([a[..., :NK], a[..., 11:14]], -1); lo = torch.cat([o[..., :NK], o[..., NK:NK + 3]], -1)
    l_bin = F.binary_cross_entropy_with_logits(lo, lb); l_m = F.mse_loss(o[..., NK + 3:NK + 5], a[..., 9:11]) * 4
    l_h = F.cross_entropy(o[..., NK + 5:].reshape(-1, 9), a[..., 14:].argmax(-1).reshape(-1)) * 0.3
    return l_bin + l_m + l_h, (l_bin.item(), l_m.item(), l_h.item())
def batch(S_):
    xs, hs, ys = [], [], []
    for s in S_:
        r = make(s)
        if r is None: continue
        xs.append(r[0].float()); hs.append(r[1].float()); ys.append(r[2].float())
    return torch.stack(xs).to(dev), torch.stack(hs).to(dev), torch.stack(ys).to(dev)
M = Head().to(dev); opt = torch.optim.AdamW(M.parameters(), 3e-4, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=STEPS, pct_start=0.05); t0 = time.time()
for st in range(STEPS):
    x, h, a = batch(random.sample(tr, BS)); o = M(x, h); l, parts = loss_fn(o, a)
    opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0); opt.step(); sched.step()
    if st % 500 == 0: print(st, round(l.item(), 4), [round(p, 4) for p in parts], round(time.time() - t0), "s", flush=True)
torch.save({"M": M.state_dict(), "held": sorted(HELD)}, O + "/acthead.pt")
# ---- held-out readout (whole held videos): per key/button AUC-free view = precision/recall at 0.5 vs base rate; mouse correlation
M.eval(); P, Y, K = [], [], []
with torch.no_grad():
    for i in range(0, min(len(te), 20000), 512):
        ch = te[i:i + 512]; ok = [s for s in ch if make(s) is not None]; x, h, a = batch(ok); o = M(x, h)
        P.append(o.cpu()); Y.append(a.cpu()); K += [s[3] for s in ok]
P = torch.cat(P); Y = torch.cat(Y); ev = {"n_held": len(K), "intention_frac": round(sum(k == "int" for k in K) / len(K), 3)}
names = KEYN + ["attack", "use", "gui"]; lb = torch.cat([Y[..., :NK], Y[..., 11:14]], -1); pb = torch.sigmoid(torch.cat([P[..., :NK], P[..., NK:NK + 3]], -1))
for i, n in enumerate(names):
    y = lb[..., i].flatten(); p = pb[..., i].flatten(); pr = p > 0.5; tp = (pr & (y > 0.5)).sum().item()
    ev[n] = {"base": round(y.mean().item(), 3), "pred_rate": round(pr.float().mean().item(), 3), "prec": round(tp / max(1, pr.sum().item()), 3), "rec": round(tp / max(1, (y > 0.5).sum().item()), 3)}
for k, n in ((0, "dx"), (1, "dy")):
    y = Y[..., 9 + k].flatten(); p = P[..., NK + 3 + k].flatten(); ev[n + "_corr"] = round(float(np.corrcoef(y.numpy(), p.numpy())[0, 1]), 3)
ev["hotbar_acc"] = round((P[..., NK + 5:].argmax(-1) == Y[..., 14:].argmax(-1)).float().mean().item(), 3)
json.dump(ev, open(O + "/eval.json", "w"), indent=1); print(json.dumps(ev), flush=True)
# ---- concrete moments to read: held intention segments, first step
with open(O + "/moments.jsonl", "w") as mf:
    ints = [s for s in te if s[3] == "int"]; random.shuffle(ints)
    for s in ints[:16]:
        r = make(s)
        if r is None: continue
        with torch.no_grad(): o = M(r[0].float()[None].to(dev), r[1].float()[None].to(dev))[0].cpu()
        a = r[2]; pk = torch.sigmoid(torch.cat([o[:, :NK], o[:, NK:NK + 3]], -1)); rk = torch.cat([a[:, :NK], a[:, 11:14]], -1)
        mf.write(json.dumps({"video": s[0], "t": round(s[1], 2), "self": s[4],
                             "pred": [[n for i, n in enumerate(names) if pk[k, i] > 0.5] for k in range(NS)], "real": [[n for i, n in enumerate(names) if rk[k, i] > 0.5] for k in range(NS)],
                             "dx_pred": [round(float(x), 2) for x in o[:, NK + 3]], "dx_real": [round(float(x), 2) for x in a[:, 9]]}, ensure_ascii=False) + "\n")
print("ACTHEAD_DONE", flush=True)
