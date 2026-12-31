# 2026-12-30: glance (peripheral vision) writer v0 for the tick engine (rt40k+: VEC glance lines go into the tick message).
# Fast path, 10 fps: DINOv2-small on the newest frame -> ring of the last 10 frames.
# Every GLANCE_S seconds one glance = 4 vectors in Glimmer's K2 space, written as <VD>/<n>.glance.f32 + "VEC\tglance\t\t<f>\t4":
#   [0:2] fast eye v2: K2 of what is on screen now (fast_eye/v2/fast_eye_k2.pt)
#   [2:4] surprise: (now) - (residual action-conditioned prediction made from frames up to t-0.5 s + actions), rescaled so a
#         typical surprise has the K2 norm; size grows with surprise. Only an input she reads; it wakes nothing.
# Actions: <run>/live/act.jsonl lines {"t": unix_s, "keys": [...], "dx", "dy", "buttons": [...], "gui": bool, "hotbar": i}
#   (PC side to stream the executed actions; until then zeros, logged as act=none).
# v0 is scaffolding: the glance content is fixed (fast-eye K2 + residual). Later a trained projection of the fast loop's own
# hidden state replaces it (design 12-30: learned state, not hand-picked fields).
# Test: --mp4 <file> plays a VPT video in real time instead of tailing the bridge stream (actions from its .jsonl).
import os; ROOT = os.environ.get("GROWTH_ROOT", os.path.abspath("."))   # data / model root (was a server path)
import os, sys, json, time, glob, argparse, collections, torch, torch.nn as nn, torch.nn.functional as F, av, numpy as np
import torch as _t, os as _o
if _o.environ.get("CAP_GB"): _t.cuda.set_per_process_memory_fraction(float(_o.environ["CAP_GB"]) / (_t.cuda.get_device_properties(0).total_memory / 2**30))   # hard cap on shared cards
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--eng", required=True); ap.add_argument("--mp4")
A = ap.parse_args(); torch.set_num_threads(2); dev = "cuda"
H = os.path.dirname(ROOT); S = ROOT + "/work"; VP = S + "/r1228/vproj"; FE = S + "/fast_eye"
GLANCE_S = float(os.environ.get("GLANCE_S", 1.0)); SUB = float(os.environ.get("GLANCE_SUB", 0.1)); VD = A.run + "/live/glancevec"; os.makedirs(VD, exist_ok=True)
vc_src = open(VP + "/vcommon.py").read(); ns = {"__name__": "vc", "os": os, "sys": sys, "json": json, "torch": torch, "nn": nn, "F": F, "HF": ROOT + "/models/glim_unc"}
exec(vc_src[vc_src.index("MEAN, STD"):vc_src.index("def stamp(")], ns); dino = ns["Dino"]()
WIN, NA = 10, 30
KEYS = ["key.keyboard.w", "key.keyboard.a", "key.keyboard.s", "key.keyboard.d", "key.keyboard.space", "key.keyboard.left.shift",
        "key.keyboard.left.control", "key.keyboard.e", "key.keyboard.q"]; AD = len(KEYS) + 2 + 2 + 1 + 9
class FastEye(nn.Module):        # same layout as fast_eye_v2.py / fast_eye_res.py
    def __init__(s, act, d=512, L=3, K=2):
        super().__init__(); s.act = act; s.inp = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, d)); s.pos = nn.Parameter(torch.zeros(1, WIN * 16, d))
        s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 4 * d, 0.1, batch_first=True, norm_first=True), L)
        s.q = nn.Parameter(torch.randn(K, d) * 0.02); s.ca = nn.MultiheadAttention(d, 8, batch_first=True); s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 6656))
        s.scale = nn.Parameter(torch.ones(1))
        if act:
            s.ain = nn.Sequential(nn.Linear(AD, d), nn.GELU(), nn.Linear(d, d)); s.apos = nn.Parameter(torch.zeros(1, NA, d))
            s.res = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 6656))
    def forward(s, x, a=None, yp=None):
        B = x.shape[0]; h = s.inp(x).reshape(B, WIN * 16, -1) + s.pos
        if s.act: h = torch.cat([h, s.ain(a) + s.apos], 1)
        h = s.tr(h); o = s.ca(s.q[None].expand(B, -1, -1), h, h, need_weights=False)[0]
        if s.act: return yp + s.res(o)
        o = s.out(o); return o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-5) * s.scale
def load(act, p):
    m = FastEye(act).to(dev).eval(); sd = torch.load(p, map_location=dev)["M"]; own = m.state_dict()
    print(p, m.load_state_dict({k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}, strict=False), flush=True); return m
EYE = load(False, FE + "/v2/fast_eye_k2.pt"); PRED = load(True, FE + "/res_long/fast_eye_res_k2.pt")
K2_RMS = float(EYE.scale); SUR_TYP = float(os.environ.get("SUR_TYP", 0.0)) or None     # typical |residual| (set from the first 60 s if 0)
ring = collections.deque(maxlen=40); k2_hist = collections.deque(maxlen=20); acts = collections.deque(maxlen=200); sur_seen = []
def act_row(j):
    k = set(j.get("keys", [])); b = j.get("buttons", [])
    b = {i for i, x in enumerate(b) if x} if len(b) == 3 and all(isinstance(x, (bool, int)) and x in (0, 1, True, False) for x in b) and not j.get("_vpt") else set(b)   # PC: [m0,m1,m2] flags; VPT: pressed ids
    r = [float(x in k) for x in KEYS] + [np.tanh(j.get("dx", 0) / 20), np.tanh(j.get("dy", 0) / 20), float(0 in b), float(1 in b), float(bool(j.get("gui")))]
    h = np.zeros(9, np.float32); h[int(j.get("hotbar", 0)) % 9] = 1; return np.concatenate([np.array(r, np.float32), h])
def frames_src():
    if A.mp4:                                   # test: real-time playback of a VPT video + its action log
        c = av.open(A.mp4); st = c.streams.video[0]; fps = float(st.average_rate or 20); t0 = time.time()
        jl = [json.loads(l) for l in open(A.mp4[:-4] + ".jsonl", encoding="utf-8", errors="replace") if l.strip().startswith("{")]
        for i, fr in enumerate(c.decode(st)):
            while time.time() - t0 < i / fps: time.sleep(0.005)
            if i < len(jl):
                m = jl[i].get("mouse", {}); acts.append((time.time(), act_row({"keys": jl[i].get("keyboard", {}).get("keys", []), "dx": m.get("dx", 0),
                    "dy": m.get("dy", 0), "buttons": m.get("buttons", []), "_vpt": True, "gui": jl[i].get("isGuiOpen"), "hotbar": jl[i].get("hotbar", 0)})))
            yield fr
        return
    dec = av.CodecContext.create("h264", "r"); src = A.run + "/live/video.h264"; af = A.run + "/live/act.jsonl"
    while not os.path.exists(src): time.sleep(1)
    f = open(src, "rb"); f.seek(0, 2); fa = open(af, "a+"); fa.seek(0, 2)
    while True:
        b = f.read(1 << 16)
        for l in fa.readlines():
            try: j = json.loads(l); acts.append((j.get("t", time.time()), act_row(j)))
            except Exception: pass
        if not b: time.sleep(0.01); continue
        try:
            for pk in dec.parse(b):
                try:
                    for fr in dec.decode(pk): yield fr
                except av.error.InvalidDataError: pass
        except av.error.InvalidDataError: pass
log = open(A.run + "/live/glance.log", "a", buffering=1); t_dino = 0.0; t_gl = time.time() + GLANCE_S; n = 0; t_sub = 0.0; subs = []; last_rec = False
for fr in frames_src():
    now = time.time()
    if now - t_dino < 0.1: continue
    t_dino = now; img = fr.to_ndarray(format="rgb24")
    if img.shape[:2] != (360, 640): img = np.asarray(fr.to_image().convert("RGB").resize((640, 360)))
    ring.append((now, dino([img])[0].float()))
    if len(ring) >= WIN + 5:
        with torch.no_grad():
            x = torch.stack([r[1] for r in list(ring)[-WIN:]])[None].to(dev); k2_now = EYE(x)[0]; k2_hist.append((now, k2_now))
    # 12-30 13:3x (user: "a glance only every 2 s? too few"): surprise every SUB s (0.1 = every fast-eye frame), one glance per GLANCE_S (1 s tick) =
    # [latest fast-eye K2, the PEAK surprise residual of the last GLANCE_S]. Peak pooling is scaffolding (scaffolds.md):
    # to be replaced by a learned pooling over the sub-steps. Same rule in tick_mat_make.py (training material).
    if now >= t_sub and len(ring) >= WIN + 5 and len(k2_hist) >= 6:
        t_sub = now + SUB
        with torch.no_grad():
            past = [r for r in ring if r[0] <= now - 0.5][-WIN:]; prev = min(k2_hist, key=lambda r: abs(r[0] - (now - 0.5)))[1]
            a = np.zeros((NA, AD), np.float32); rec = [r[1] for r in acts if now - 1.5 < r[0] <= now][-NA:]
            if rec: a[NA - len(rec):] = np.stack(rec)
            pred = PRED(torch.stack([r[1] for r in past])[None].to(dev), torch.from_numpy(a)[None].to(dev), prev[None])[0]
            r = k2_now - pred; subs.append((float(r.norm(dim=-1).mean()), r)); last_rec = bool(rec)
    if now >= t_gl and subs:
        t_gl = now + GLANCE_S; sur, r = max(subs, key=lambda x: x[0]); subs.clear(); sur_seen.append(sur)
        typ = SUR_TYP or float(np.median(sur_seen[-120:]))
        g = torch.cat([k2_now, r / (r.norm(dim=-1, keepdim=True) + 1e-6) * K2_RMS * (6656 ** 0.5) * min(3.0, sur / (typ + 1e-6))])
        n += 1; p = f"{VD}/{n:06d}.glance.f32"; g.float().cpu().numpy().astype("<f4").tofile(p)
        with open(A.eng + "/percept.txt", "a") as pf: pf.write(f"VEC\tglance\t\t{p}\t4\n")
        log.write(json.dumps({"n": n, "t": round(now, 2), "surprise": round(sur, 3), "rel": round(sur / (typ + 1e-6), 2), "act": "yes" if last_rec else "none",
                              "ms": round(1000 * (time.time() - now))}) + "\n")
        for old in glob.glob(VD + "/*.f32"):
            if now - os.path.getmtime(old) > 120: os.remove(old)
