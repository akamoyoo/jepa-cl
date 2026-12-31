# NOTE: model-facing strings in this file were Chinese in the original runs; they are translated here for the public repo.
# 2026-12-30 17:4x: L26 ADAPTER inside STEVE-1 (the 512-d condition port barely moves its actions: steve_sens.py, 17:3x).
# STEVE-1 frozen; its MineCLIP condition = 0 (STEVE was trained with goal dropout, so 0 = its unconditional policy: no MineCLIP at all).
# Her L26 -> z (LN + MLP, 512) -> zero-initialised residual adds: before each of STEVE's recurrent (transformer) blocks and on the
# final latent before the action heads. Step 0 = unconditional STEVE exactly; BC on the real VPT keys/mouse teaches what her
# state should change. L26 = h_int only (her state right after inserting her own intention at the segment start; the engine lead: no later states).
# Chunks of 128 consecutive kept frames, fresh STEVE state, loss on frames 32..127. Held-out = whole videos.
# Out: steve_bc/adapter.pt, ad_eval.json, ad_moments.jsonl (yaw following for left/right intentions).
import os; ROOT = os.environ.get("GROWTH_ROOT", os.path.abspath("."))   # data / model root (was a server path)
import os, sys, json, glob, random, time, pickle, numpy as np, torch, torch.nn as nn
sys.path.insert(0, ROOT + "/work/steve1/code")
from gym3.types import DictType
from steve1.VPT.agent import CameraHierarchicalMapping
from steve1.embed_conditioned_policy import MinecraftAgentPolicy
CAP = float(os.environ.get("CAP_GB", 0))
if CAP: torch.cuda.set_per_process_memory_fraction(CAP * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
torch.set_num_threads(4); random.seed(0); torch.manual_seed(0); dev = "cuda"; H = ROOT + ""; S = H + "/work"; O = S + "/steve_bc"
T, WARM, B = int(os.environ.get("T", 128)), 32, int(os.environ.get("B", 4)); STEPS = int(os.environ.get("STEPS", 4000)); LR = float(os.environ.get("LR", 3e-4))
DEADLINE = float(os.environ.get("DEADLINE", 0))
ap = pickle.load(open(H + "/models/steve1/2x.model", "rb")); pk = ap["model"]["args"]["net"]["args"]; hk = ap["model"]["args"]["pi_head_opts"]; hk["temperature"] = float(hk["temperature"])
pol = MinecraftAgentPolicy(action_space=DictType(**CameraHierarchicalMapping(n_camera_bins=11).get_action_space_update()), policy_kwargs=pk, pi_head_kwargs=hk).to(dev)
print(pol.load_state_dict(torch.load(H + "/models/steve1/steve1.weights", map_location=dev), strict=False), flush=True)
pol.eval(); [p.requires_grad_(False) for p in pol.parameters()]
net = pol.net; HS = net.hidsize; blocks = list(net.recurrent_layer.blocks); print("hidsize", HS, "blocks", len(blocks), flush=True)
class Adapter(nn.Module):
    def __init__(s, nb):
        super().__init__(); s.enc = nn.Sequential(nn.LayerNorm(6656), nn.Linear(6656, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU())
        s.add = nn.ModuleList([nn.Linear(512, HS) for _ in range(nb + 1)])
        for l in s.add: nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)
    def forward(s, h): z = s.enc(h); return [l(z) for l in s.add]
AD_ = Adapter(len(blocks)).to(dev); CUR = {"adds": None}
def pre_hook(i):
    def f(mod, args):
        if CUR["adds"] is None: return None
        x = args[0]; return (x + CUR["adds"][i][:, None, :].to(x.dtype),) + tuple(args[1:])
    return f
for i, b_ in enumerate(blocks): b_.register_forward_pre_hook(pre_hook(i))
def ln_hook(mod, inp, out):
    if CUR["adds"] is None: return out
    return out + CUR["adds"][-1][:, None, :].to(out.dtype)
net.final_ln.register_forward_hook(ln_hook)
segs = []
for f in sorted(glob.glob(O + "/seg/*.npz")):
    n = os.path.basename(f)[:-4]; r = glob.glob(f"{S}/rec_int/out/b[1-4]/{n}.pt")
    if r: segs.append((n, f, r[0]))
vids = sorted({n.rsplit("_", 1)[0] for n, _, _ in segs}); random.shuffle(vids); HELD = set(vids[:max(1, len(vids) // 10)])
tr = [s for s in segs if s[0].rsplit("_", 1)[0] not in HELD]; te = [s for s in segs if s[0].rsplit("_", 1)[0] in HELD]
print("segments", len(segs), "train", len(tr), "held", len(te), flush=True)
def sample(s, start=None):
    n, f, rp = s; d = np.load(f); L = len(d["step"])
    if L < T: return None
    a = random.randrange(0, L - T + 1) if start is None else min(start, L - T); r = torch.load(rp, weights_only=False)
    return (torch.from_numpy(d["frames"][a:a + T]), r["h_int"].float(), torch.from_numpy(d["buttons"][a:a + T]).long(), torch.from_numpy(d["camera"][a:a + T]).long(), r["self"])
def run(batch, use_ad, train):
    n = len(batch); img = torch.stack([b[0] for b in batch]).to(dev); h = torch.stack([b[1] for b in batch]).to(dev)
    with torch.set_grad_enabled(train):
        CUR["adds"] = AD_(h) if use_ad else None
        first = torch.zeros(n, T, dtype=torch.bool, device=dev); first[:, 0] = True
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pd, _, _ = pol.get_output_for_observation({"img": img, "mineclip_embed": torch.zeros(n, T, 512, device=dev)}, pol.initial_state(n), first)
        pd = {k: v.float().reshape(n, T, *v.shape[-2:]) if v.dim() > 2 else v.float() for k, v in pd.items()}
        act = {"buttons": torch.stack([b[2] for b in batch]).to(dev)[..., None], "camera": torch.stack([b[3] for b in batch]).to(dev)[..., None]}
        lp = pol.get_logprob_of_action(pd, act).reshape(n, T)
    CUR["adds"] = None; return lp[:, WARM:], pd
def evaluate(use_ad, n=80):
    st = random.getstate(); random.seed(123); tot, k = 0.0, 0
    with torch.no_grad():
        for i in range(0, min(n, len(te)), B):
            bt = [x for x in (sample(s, 0) for s in te[i:i + B]) if x is not None]
            if bt: lp, _ = run(bt, use_ad, False); tot += lp.mean().item() * len(bt); k += len(bt)
    random.setstate(st); return round(tot / max(1, k), 4)
ev = {"held_logp_unconditional": evaluate(False)}; print("step0 (unconditional STEVE) held logp", ev["held_logp_unconditional"], flush=True)
opt = torch.optim.AdamW(AD_.parameters(), LR, weight_decay=0.01); t0 = time.time(); done = 0
for stp in range(STEPS):
    if DEADLINE and time.time() > DEADLINE: print("deadline at step", stp, flush=True); break
    bt = [x for x in (sample(s) for s in random.sample(tr, B)) if x is not None]
    lp, _ = run(bt, True, True); loss = -lp.mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(AD_.parameters(), 1.0); opt.step(); done = stp + 1
    if stp % 100 == 0: print(stp, round(loss.item(), 4), round(time.time() - t0), "s", flush=True)
    if stp % 500 == 499: print("held logp", evaluate(True), flush=True); torch.save({"A": AD_.state_dict(), "hidsize": HS, "nblocks": len(blocks), "step": done}, O + "/adapter.pt")
ev.update(held_logp_adapter=evaluate(True), steps=done, train=len(tr), held=len(te)); print(json.dumps(ev), flush=True)
torch.save({"A": AD_.state_dict(), "hidsize": HS, "nblocks": len(blocks), "step": done, "held": sorted(HELD)}, O + "/adapter.pt"); json.dump(ev, open(O + "/ad_eval.json", "w"))
# ---- yaw following: held segments whose intention says left / right; mean predicted yaw (expected bin) vs real
def yaw_mean(pd_cam):   # pd camera logits [T, 1, 121] -> expected yaw offset per frame
    p = torch.softmax(pd_cam.reshape(T, -1), -1).reshape(T, 11, 11); return (p.sum(1) * torch.arange(-5, 6, device=p.device)).sum(-1)
rows = []
with torch.no_grad():
    for s in te:
        b = sample(s, 0)
        if b is None or not any(w in b[4] for w in ("left", "right", "turn", "look back")): continue
        _, p1 = run([b], True, False); _, p0 = run([b], False, False)
        real = torch.tensor([divmod(int(c), 11)[1] - 5 for c in b[3]], dtype=torch.float32)
        rows.append({"seg": s[0], "self": b[4], "yaw_real": round(float(real[WARM:].mean()), 2), "yaw_adapter": round(float(yaw_mean(p1["camera"][0])[WARM:].mean()), 2),
                     "yaw_uncond": round(float(yaw_mean(p0["camera"][0])[WARM:].mean()), 2)})
        if len(rows) >= 30: break
with open(O + "/ad_moments.jsonl", "w") as mf:
    for r in rows: mf.write(json.dumps(r, ensure_ascii=False) + "\n")
print("AD_DONE", len(rows), flush=True)
