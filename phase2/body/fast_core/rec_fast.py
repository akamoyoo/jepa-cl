# 2026-12-30: her L26 on the VPT contractor videos, FAST (rt40zc offline clock, the engine lead): the engine watches each video as in a
# live game (same sys/tools as longrun40i, sft10 reader, PUPPET=1 so she generates nothing, like the coach-puppet games), one TICK per
# video second, and we copy hidden.bin after each tick's clock_tick receipt. Feeds for the fast core (fastcore/train_fc.py).
# Sight per tick s (covers (s-1, s]): the frame at s-1 from vpt_feat: K16 where it exists (every 2 s), else K4 (same runC6
# compressor, every 0.5 s); K2 as the downgrade. No glance (not in vpt_feat). Video = one segment: control reset between videos.
# Out: fastcore/l26_off/<video>.pt {"t": [n] video seconds (= s, state after seeing frames up to s-1), "l26": [n,6656] fp16}. Resumable.
# Usage: rec_fast.py ENGDIR [N_MAX]
import os; ROOT = os.environ.get("GROWTH_ROOT", os.path.abspath("."))   # data / model root (was a server path)
import os, sys, json, time, glob, struct, torch, numpy as np
E = sys.argv[1]; NMAX = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
S = ROOT + "/work"; F = S + "/vpt_feat"; O = S + "/fastcore/l26_off"; VD = E + "/vec"
os.makedirs(O, exist_ok=True); os.makedirs(VD, exist_ok=True); H = struct.Struct("<4sIIIQdii24s"); HB = E + "/hidden.bin"
def hid():
    with open(HB, "rb") as f: b = f.read()
    h = H.unpack(b[:64]); d = h[2]; return np.frombuffer(b[64:64 + 4 * d], "<f4").copy(), h[4]
slot = 0
def put(arr, tag):
    global slot; slot = (slot + 1) % 512; p = f"{VD}/{slot:03d}.{tag}.f32"; arr.float().numpy().astype("<f4").tofile(p); return p
ev = open(E + "/events.jsonl", "r", encoding="utf-8", errors="ignore")
def wait(kind, key=None, val=None, timeout=60):
    t0 = time.time(); buf = ""
    while time.time() - t0 < timeout:
        l = ev.readline()
        if not l: time.sleep(0.002); continue
        buf += l
        if not buf.endswith("\n"): continue
        line, buf = buf, ""
        try: m = json.loads(line)
        except Exception: continue
        if m.get("kind") == kind and (key is None or abs(float(m.get(key, -1)) - val) < 1e-6): return m
    raise TimeoutError(f"{kind} {val}")
wait("ready", timeout=600)
vids = sorted(os.path.basename(p)[:-3] for p in glob.glob(F + "/*.pt")); done = 0; first = True; T0 = time.time()
for v in vids:
    o = f"{O}/{v}.pt"
    if os.path.exists(o): continue
    if done >= NMAX or os.path.exists(E + "/stop_rec"): break
    d = torch.load(f"{F}/{v}.pt", weights_only=False, mmap=True)
    k16t = {round(float(x), 1): i for i, x in enumerate(d["k16_t"])}; kt = {round(float(x), 1): i for i, x in enumerate(d["k_t"])}
    if not first:
        with open(E + "/inbox.txt", "a") as f: f.write(json.dumps({"who": "control", "op": "reset"}) + "\n")
        wait("reset", timeout=120)
    first = False; L, Ts = [], []; t1 = time.time(); n_sec = int(float(d["k_t"][-1]))
    for s in range(0, n_sec + 2):
        fr = round(float(s - 1), 1); lines = []
        if fr in k16t: lines.append(f"VEC\tsight\t\t{put(d['k16'][k16t[fr]], 'K16')}\t16\t{put(d['k2'][kt[fr]], 'K2')}\t2\n")
        elif fr in kt: lines.append(f"VEC\tsight\t\t{put(d['k4'][kt[fr]], 'K4')}\t4\t{put(d['k2'][kt[fr]], 'K2')}\t2\n")
        lines.append(f"TICK\t{s:.3f}\n")
        with open(E + "/percept.txt", "a") as pf: pf.write("".join(lines))
        wait("clock_tick", "tick_s", float(s)); h, c = hid(); L.append(torch.from_numpy(h).half()); Ts.append(float(s))
    torch.save({"t": torch.tensor(Ts, dtype=torch.float64), "l26": torch.stack(L), "src": "rt40zc offline clock, puppet, sft10, tick5/v5, K16/K4 sight"}, o + ".tmp"); os.rename(o + ".tmp", o)
    done += 1; print(json.dumps({"video": v, "ticks": len(Ts), "s": round(time.time() - t1, 1), "done": done, "total_min": round((time.time() - T0) / 60, 1)}), flush=True)
print("REC_FAST_DONE", done, flush=True)
