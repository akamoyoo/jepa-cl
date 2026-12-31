# NOTE: model-facing strings in this file were Chinese in the original runs; they are translated here for the public repo.
# 2026-12-30: her intention -> STEVE-1 goal vector (ch20 act.goal_vec), v0 for the 1-hour game test.
# When the engine logs a set_goal / game_set_goal tool call (the moment she has decided what to do), take
#   - her L26 state right then (<eng>/hidden.bin, single HID_LAYER=26), and
#   - the newest sight frame she was given (last "VEC sight" line in <eng>/percept.txt, K16 file, mean over 16),
# run the trained projector (rec_int/proj_fh.pt, MineCLIP head = game adapter) -> 512 floats, append
# {"id", "vec": [512], "goal": text} to <run>/live/goal_vec.q; the bridge sends it on ch20. The text goal still goes on ch19.
# The own (domain-free) head output is logged too (future: our goal space -> other games / computer use / robots).
import os; ROOT = os.environ.get("GROWTH_ROOT", os.path.abspath("."))   # data / model root (was a server path)
import os, sys, json, time, struct, torch, torch.nn as nn, numpy as np
RUN, ENG = sys.argv[1], sys.argv[2]; S = ROOT + "/work"; dev = "cuda"
ck = torch.load(os.environ.get("PROJ", S + "/rec_int/proj_fh.pt"), map_location=dev); mu, sd = ck["mu"], ck["sd"]
class P(nn.Module):              # same as rec_int/train_int.py
    def __init__(s, use_h):
        super().__init__(); s.use_h = use_h; din = 6656 * (2 if use_h else 1)
        s.body = nn.Sequential(nn.Dropout(0.2), nn.Linear(din, 1024), nn.GELU(), nn.Dropout(0.2), nn.Linear(1024, 1024), nn.GELU())
        s.mc = nn.Linear(1024, 512); s.own = nn.Linear(1024, 6656)
    def forward(s, x0, h):
        z = (x0 - mu["x"]) / sd["x"]
        if s.use_h: z = torch.cat([z, (h - mu["h"]) / sd["h"]], -1)
        z = s.body(z); return s.mc(z) + mu["m"], s.own(z) + mu["o"]
M = P(ck["use_h"]).to(dev).eval(); M.load_state_dict(ck["M"])
H = struct.Struct("<4sIIIQdii24s")
def hid():
    b = open(ENG + "/hidden.bin", "rb").read(); h = H.unpack(b[:64]); return np.frombuffer(b[64:64 + 4 * h[2]], "<f4").copy(), h[4]
def last_sight():
    with open(ENG + "/percept.txt", "rb") as f:
        f.seek(0, 2); n = f.tell(); f.seek(max(0, n - 20000)); lines = f.read().decode(errors="ignore").splitlines()
    for l in reversed(lines):
        p = l.split("\t")
        if len(p) >= 5 and p[0] == "VEC" and p[1] == "sight" and os.path.exists(p[3]): return np.fromfile(p[3], "<f4").reshape(-1, 6656).mean(0)
    return None
tc = ENG + "/tool_calls.jsonl"; open(tc, "a").close(); off = os.path.getsize(tc); q = RUN + "/live/goal_vec.q"; log = open(RUN + "/live/goal_proj.log", "a", buffering=1)
print("goal_proj ready", flush=True)
# 12-30 14:0x (user: "do the fast and slow loops only interact through set_goal?", "you decide"): while a goal is active, RE-PROJECT every REPROJ_S (1 s = one tick)
# from her newest L26 + newest sight, same id (PC does not reset), smoothed v = (1-A)*v + A*new (A = REPROJ_A, 0.5; scaffolding
# against jitter, to be replaced by a learned slow->fast head). set_goal = big change of direction: new id, no smoothing.
REPROJ_S = float(os.environ.get("REPROJ_S", 1.0)); REPROJ_A = float(os.environ.get("REPROJ_A", 0.5))
# 12-30 16:3x (user: "everything should be continuous, there should not even be a set_goal"): GOAL_MODE=cont -> project from the first sight on, every
# REPROJ_S, with ONE fixed id for the whole run (PC never resets); a set_goal call only relabels the text shown, it triggers nothing.
CONT = os.environ.get("GOAL_MODE", "cont") == "cont"; CID = f"cont-{int(time.time())}"
last, t_last, cur, t_rp, cnt_rp, v0 = None, 0.0, None, 0.0, -1, None   # cur = (id, goal, smoothed vec); v0 = vector at set_goal
GW = S + "/rec_int/goal_words.pt"   # MineCLIP text table (rec_int/mk_goalwords.py): for the user's watch window only, not used by STEVE-1
GW = torch.load(GW) if os.path.exists(GW) else None
def near(v):
    if GW is None: return []
    T = GW["T"].numpy(); c = T @ v / (np.linalg.norm(T, axis=1) * np.linalg.norm(v) + 1e-9); o = np.argsort(-c)[:2]
    return [[GW["zh"][i], round(float(c[i]), 3)] for i in o]
def emit(cid, goal, v):
    global last, t_last
    last = json.dumps({"id": cid, "goal": goal, "vec": [round(float(a), 5) for a in v], "near": near(v)}, ensure_ascii=False) + "\n"; t_last = time.time()
    with open(q, "a") as g: g.write(last)
while True:
    if (cur is not None or CONT) and time.time() - t_rp >= REPROJ_S:
        t_rp = time.time(); x0 = last_sight()
        try: h, cnt = hid()
        except Exception: x0 = None
        if x0 is not None and cnt != cnt_rp:
            cnt_rp = cnt
            with torch.no_grad(): vm, _ = M(torch.from_numpy(x0)[None].to(dev), torch.from_numpy(h)[None].to(dev))
            new = vm[0].float().cpu().numpy()
            if cur is None: cur, v0 = (CID, "(continuous)", new), new; log.write(json.dumps({"t": round(time.time(), 2), "cont_start": CID}) + "\n")
            v = (1 - REPROJ_A) * cur[2] + REPROJ_A * new; cur = (cur[0], cur[1], v); emit(cur[0], cur[1], v)
            cs = lambda a, b: float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
            log.write(json.dumps({"t": round(time.time(), 2), "reproj": cur[0], "hid_count": cnt, "cos_prev_new": round(cs(new, v), 3), "cos_set": round(cs(v, v0), 3)}) + "\n")
    if last is not None and time.time() - t_last > 1.5:
        with open(q, "a") as g: g.write(last)
        t_last = time.time()
    with open(tc, "rb") as f:
        f.seek(off)
        for line in f:
            if not line.endswith(b"\n"): break
            off += len(line)
            try: c = json.loads(line)
            except Exception: continue
            if c.get("name") not in ("set_goal", "game_set_goal"): continue
            x0 = last_sight(); h, cnt = hid()
            if x0 is None: log.write(json.dumps({"id": c.get("id"), "skip": "no sight yet"}) + "\n"); continue
            with torch.no_grad():
                vm, vo = M(torch.from_numpy(x0)[None].to(dev), torch.from_numpy(h)[None].to(dev))
            v = vm[0].float().cpu().numpy(); goal = (c.get("args") or {}).get("goal", "")
            if CONT:   # only a label for the watch window; the vector stays continuous (no jump, same id)
                if cur is not None: cur = (cur[0], goal, cur[2])
                log.write(json.dumps({"t": round(time.time(), 2), "label": goal, "id": c.get("id")}, ensure_ascii=False) + "\n"); continue
            cur, v0, t_rp, cnt_rp = (c.get("id"), goal, v), v, time.time(), cnt; emit(c.get("id"), goal, v)
            log.write(json.dumps({"t": round(time.time(), 2), "id": c.get("id"), "goal": goal, "hid_count": cnt, "norm": round(float(np.linalg.norm(v)), 2),
                                  "own_norm": round(float(vo.norm()), 1)}, ensure_ascii=False) + "\n")
    time.sleep(0.05)
