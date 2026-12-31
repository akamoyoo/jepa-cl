# 2026-12-30 17:3x: how much does STEVE-1's action likelihood depend on its 512-d condition at all? (decides the next step, the engine lead agreed)
# Same 64-frame chunks of the same intention segments, four conditions, mean log p(real VPT action) on frames 16..63:
#   zero      : condition = 0
#   proj      : today's goal_proj net (rec_int/proj_fh.pt) on (sight, L26)  -> what the live game gets
#   mc_true   : the segment's own MineCLIP embedding (mean over its 10 s, raw scale) = STEVE-1's hindsight goal
#   mc_other  : the MineCLIP embedding of a DIFFERENT random segment (wrong goal)
# If mc_true ~ mc_other ~ zero, the condition barely moves STEVE and L26 cannot drive the body through this port.
import os, sys, json, random, torch, numpy as np
src = open(os.path.dirname(os.path.abspath(__file__)) + "/steve_bc.py").read()
exec(src[:src.index("ev = {\"held_logp_step0\"")])        # frozen STEVE-1, P / M0 (proj_fh), segs, sample(), run()
N = int(os.environ.get("NSEG", 60)); random.seed(7); pick = random.sample(segs, min(N, len(segs)))
MC = {}
def mc_of(n):
    v, t0 = n.rsplit("_", 1); t0 = float(t0)
    if v not in MC: MC[v] = torch.load(f"{S}/vpt_mc/{v}.mc.pt")
    te = np.array(MC[v]["t_end"]); m = (te > t0 + 1) & (te <= t0 + 10)
    return MC[v]["emb"][torch.from_numpy(m)].float().mean(0) if m.any() else None
class Const(torch.nn.Module):
    def __init__(s, v): super().__init__(); s.v = v
    def forward(s, x0, h): return s.v.to(dev).expand(x0.shape[0], 512), None
res = {k: [] for k in ("zero", "proj", "mc_true", "mc_other")}; cams = []
others = [s for s in segs]
with torch.no_grad():
    for s in pick:
        b = sample(s, 0); mt = mc_of(s[0])
        if b is None or mt is None: continue
        o = random.choice(others); mo = mc_of(o[0])
        while mo is None or o[0].rsplit("_", 1)[0] == s[0].rsplit("_", 1)[0]: o = random.choice(others); mo = mc_of(o[0])
        out = {}
        for k, model in (("zero", Const(torch.zeros(512))), ("proj", M0), ("mc_true", Const(mt)), ("mc_other", Const(mo))):
            lp, pd = run(model, [b], False); res[k].append(lp.mean().item()); out[k] = pd["camera"][0].argmax(-1).reshape(-1).tolist()
        if len(cams) < 10:
            def cam(i): p, y = divmod(int(i), 11); return [p - 5, y - 5]
            ii = list(range(WARM, T, 8))
            cams.append({"seg": s[0], "self": b[5], "real": [cam(b[4][i]) for i in ii], **{k: [cam(out[k][i]) for i in ii] for k in out}})
ev = {k: {"mean_logp": round(float(np.mean(v)), 4), "n": len(v)} for k, v in res.items()}
d = np.array(res["mc_true"]) - np.array(res["mc_other"]); ev["true_minus_other"] = {"mean": round(float(d.mean()), 4), "frac_true_better": round(float((d > 0).mean()), 3)}
d2 = np.array(res["proj"]) - np.array(res["zero"]); ev["proj_minus_zero"] = {"mean": round(float(d2.mean()), 4), "frac_proj_better": round(float((d2 > 0).mean()), 3)}
print(json.dumps(ev, ensure_ascii=False), flush=True); json.dump({"ev": ev, "cams": cams}, open(O + "/sens.json", "w"), ensure_ascii=False, indent=1)
for c in cams[:6]: print(json.dumps(c, ensure_ascii=False), flush=True)
print("SENS_DONE", flush=True)
