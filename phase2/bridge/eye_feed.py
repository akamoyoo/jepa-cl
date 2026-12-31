# 12-29: live eye. Follows the bridge's growing H.264 file (<run>/live/video.h264), decodes it, and once per second runs
# Glimmer's vision tower + the runC6 compressor on the newest frame -> K16 + K2 float32 files -> one VEC sight line in
# <eng>/percept.txt (rt39m: PERCEPT=1 PERCEPT_WRAP=1 PERCEPT_TIER=1). Old vector files are deleted after 120 s.
# 12-30 (user: "every now and then give a detailed image" / "no need for native tokens, 8/16/32/64 are all available"): every DETAIL_S (12 s), or at once when
# detail_feed.py drops live/detail_req (health down / inventory change / big glance surprise; MIN_GAP 4 s), this frame goes out as
# K64 instead of K16 (same runC6 compressor, trained on K2..K64; same VEC line, downgrade K2). DETAIL_S=0 turns it off.
import os; ROOT = os.environ.get("GROWTH_ROOT", os.path.abspath("."))   # data / model root (was a server path)
import os, sys, json, time, glob, torch, torch.nn as nn, torch.nn.functional as F, av, numpy as np
import torch as _t, os as _o
if _o.environ.get("CAP_GB"): _t.cuda.set_per_process_memory_fraction(float(_o.environ["CAP_GB"]) / (_t.cuda.get_device_properties(0).total_memory / 2**30))   # hard cap on shared cards
torch.set_num_threads(2)
H = os.path.dirname(ROOT); VP = ROOT + "/work/r1228/vproj"; HF = ROOT + "/models/glim_unc"
RUN, ENG = sys.argv[1], sys.argv[2]; FPS_IN = float(os.environ.get("EYE_FPS", 1.0)); VD = RUN + "/live/eyevec"; os.makedirs(VD, exist_ok=True)
DETAIL_S = float(os.environ.get("DETAIL_S", 12)); MIN_GAP = float(os.environ.get("MIN_GAP", 4)); REQ = RUN + "/live/detail_req"; t_det = 0.0
vc_src = open(VP + "/vcommon.py").read(); ns = {"__name__": "vc", "os": os, "sys": sys, "json": json, "torch": torch, "nn": nn, "F": F, "HF": HF}
exec(vc_src[vc_src.index("MEAN, STD"):vc_src.index("def stamp(")], ns)
ck = torch.load(VP + "/runC6/comp.pt", map_location="cpu", weights_only=False); cfg = ck["cfg"]
cs = open(VP + "/comp.py").read(); exec(cs[cs.index("class Comp(nn.Module):"):cs.index("items = json.load(")], cg := {"nn": nn, "torch": torch, "F": F, "DW": cfg["DW"], "NQ": cfg["NQ"], "NL": cfg["NL"],
    "NSOFT": cfg["NSOFT"], "POOL": cfg["POOL"], "PSHAPE": cfg["PSHAPE"], "NGRID": tuple(cfg["NGRID"]), "NATB": cfg["NATB"], "IMS": None, "IME": None})
Cp = cg["Comp"](); Cp.load_state_dict({k: v.float() for k, v in ck["C"].items()}, strict=False); Cp = Cp.cuda().eval(); embed = ns["glim_vision"]()
dec = av.CodecContext.create("h264", "r"); src = RUN + "/live/video.h264"
while not os.path.exists(src): time.sleep(1)
f = open(src, "rb"); f.seek(0, 2); last = None; t_next = time.time(); n = 0; log = open(RUN + "/live/eye.log", "a", buffering=1)
print("eye ready", flush=True)
while True:
    b = f.read(1 << 16)
    if b:
        try:
            for pk in dec.parse(b):
                try:
                    for fr in dec.decode(pk): last = fr
                except av.error.InvalidDataError: pass   # joined mid-stream: skip until the next key frame with SPS/PPS
        except av.error.InvalidDataError: pass
    else: time.sleep(0.02)
    if last is not None and time.time() >= t_next:
        t0 = time.time(); img = last.to_image().convert("RGB")
        if img.size != (640, 360): img = img.resize((640, 360))
        with torch.no_grad():
            x = embed(img)
            if x.shape[0] == cfg["NGRID"][0] * cfg["NGRID"][1]:
                why = None
                if DETAIL_S > 0:
                    if os.path.exists(REQ) and time.time() - t_det >= MIN_GAP:
                        try: why = open(REQ).read().strip() or "event"
                        except Exception: why = "event"
                    elif time.time() - t_det >= DETAIL_S: why = "timer"
                    if why: t_det = time.time(); os.path.exists(REQ) and os.remove(REQ)
                K = 64 if why else 16
                kf = Cp(x, K).float().cpu().numpy().astype("<f4"); k2 = Cp(x, 2).float().cpu().numpy().astype("<f4"); n += 1
                pf_, p2 = f"{VD}/{n:06d}.K{K}.f32", f"{VD}/{n:06d}.K2.f32"; kf.tofile(pf_); k2.tofile(p2)
                with open(ENG + "/percept.txt", "a") as pf: pf.write(f"VEC\tsight\t\t{pf_}\t{K}\t{p2}\t2\n")
                log.write(json.dumps({"n": n, "K": K, "why": why, "ms": round(1000 * (time.time() - t0)), "t": round(time.time(), 2)}) + "\n")
        for old in glob.glob(VD + "/*.f32"):
            if time.time() - os.path.getmtime(old) > 120: os.remove(old)
        t_next = max(t_next + 1.0 / FPS_IN, time.time())
