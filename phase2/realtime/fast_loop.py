# ROUND 7: every row also carries "ear0_b64" = the RAW Ear frame of the user channel (1024 f16, before f2_norm), so the
# scheduler can project the user's turn for Glimmer without a second Whisper.
# skeleton step 3 (skel3, 2026-12-28): round-2 fast loop + the learned turn head (TurnPolicy, <root>/work/r1228/turn) run on
# the same normalised ear rows xn; its output goes into every row as row["turn"]. "speaking" for the head = her mouth is
# playing, told by the scheduler in each audio line ("her_playing").
# skeleton step 2 (2026-12-28): FAST-LOOP PROCESS. f2 model (f2_duplex.py, weights fast2.pt) run online.
# Strictly causal: it only ever sees audio the scheduler has already sent (audio up to "now"); the ear encodes 0.2 s
# chunks, so the 5 model frames of a chunk come out together when the chunk is complete (lag 0-200 ms + compute).
# Output = numbers and vectors only (no text). See the message formats at the bottom.
import os; ROOT = os.environ.get("GROWTH_ROOT", os.path.abspath("."))   # data / model root (was a server path)
import os, sys, json, time, socket, base64, argparse, threading, math
import numpy as np, torch, torch.nn as nn
from scipy.special import erf
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("MEMFRAC", "0.12")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ear import Ear
TURN = os.environ.get("SKEL_TURN", ROOT + "/work/r1228/turn"); sys.path.insert(0, TURN); from turn_policy import TurnPolicy   # paths configurable (the GPU server move)

D = os.environ.get("SKEL_DATA", ROOT + "/work/r1228/skel/data"); dev = "cuda"; W = 400; FPS = 25; SAMP = 640   # 40 ms at 16 kHz


class Fast(nn.Module):   # copied from f2_duplex.py
    def __init__(s, d=384, L=6, H=6):
        super().__init__(); s.inp = nn.Linear(2048, d); s.pos = nn.Parameter(torch.zeros(1, 512, d))
        s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, H, 4 * d, 0.1, batch_first=True, norm_first=True), L)
        s.jepa = nn.ModuleList([nn.Linear(d, 2048) for _ in (5, 12)]); s.act = nn.Linear(d, 4); s.turn = nn.Linear(d, 1)
    def forward(s, x):
        T = x.shape[1]; m = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
        h = s.tr(s.inp(x) + s.pos[:, :T], mask=m); return h, [j(h) for j in s.jepa], s.act(h), s.turn(h)[..., 0]


def mlp(hd, p, x):
    y = x @ hd[p + ".0.weight"].T + hd[p + ".0.bias"]; y = 0.5 * y * (1 + erf(y / math.sqrt(2)))   # exact GELU
    return y @ hd[p + ".2.weight"].T + hd[p + ".2.bias"]
def sig(x): return 1 / (1 + np.exp(-x))
ON, OFF, OFF_N = 0.5, 0.3, 3        # cur head hysteresis: speaking when > ON; silent after OFF_N frames < OFF (pause counted from the first)


class FastLoop:
    """Online f2: push 40 ms of 2-channel audio, get back the model frames that became available."""
    def __init__(self, vad_db=-45.0):
        self.ear = Ear(2, dev); self.vad_db = vad_db; nrm = torch.load(f"{D}/f2_norm.pt", map_location="cpu")
        self.mu, self.sd = nrm["mu"].to(dev), nrm["sdv"].to(dev)
        self.M = Fast().to(dev).eval(); self.M.load_state_dict(torch.load(f"{D}/fast2.pt", map_location=dev))
        # round 2 heads on the frozen trunk (train_heads.py), run on the CPU from the copied hidden state
        hd = {k: v.float().numpy() for k, v in torch.load(f"{D}/heads/heads2.pt", map_location="cpu").items()}
        self.hd = hd
        self.tp = TurnPolicy(weights=f"{TURN}/turn_head.pt", norm=f"{D}/f2_norm.pt"); self.her_playing = False
        self.reset()
        for _ in range(10): self.push(np.zeros((2, SAMP), np.float32))   # warm-up (first call ~1.2 s), then clear state
        self.reset()

    def reset(self):
        self.ear.reset()
        if hasattr(self, "tp"): self.tp.reset()
        self.x = torch.zeros(0, 2048, device=dev)       # normalised features, last W frames
        self.f = 0                                       # absolute frame index of the next frame
        self.prev_j5 = None                              # jepa(+5) predictions of the previous chunk
        self.S = []                                      # raw surprise history (both, ch0, ch1)
        self.rms = []              # per-frame dBFS per channel (helper VAD for pause timing)
        self.last_voice = [-10**9, -10**9]; self.owner_voiced_since = False
        self.speaking = [False, False]; self.low = [0, 0]; self.end = [-10**9, -10**9]   # hysteresis on the cur head

    @torch.no_grad()
    def push(self, pcm2):                                # pcm2: float32 (2, 640)
        self.rms.append([float(20 * np.log10(np.sqrt(np.mean(pcm2[c] ** 2)) + 1e-9)) for c in range(2)])
        t0 = time.perf_counter(); feats = self.ear.push(pcm2)
        if feats.shape[0] == 0: return [], 0.0
        e0 = feats[:, 0].half().cpu().numpy(); n = feats.shape[0]; xn = ((feats - self.mu) / self.sd).reshape(n, 2048)
        self.x = torch.cat([self.x, xn])[-W:]
        h, js, a, tu = self.M(self.x[None])
        h, a, tu, j5 = h[0, -n:], torch.sigmoid(a[0, -n:]), torch.sigmoid(tu[0, -n:]), js[0][0, -n:]
        # JEPA(+5) error for these frames: predictions were made 5 frames earlier (n == 5 == horizon -> the previous chunk)
        if self.prev_j5 is not None and self.prev_j5.shape[0] == n:
            e = (self.prev_j5 - xn).pow(2); err = torch.stack([e.mean(1), e[:, :1024].mean(1), e[:, 1024:].mean(1)], 1)
        else: err = torch.full((n, 3), float("nan"), device=dev)
        self.prev_j5 = j5
        tp_rows = self.tp.step_chunk(xn, speaking=self.her_playing)
        # one device->host copy per chunk (each small .item() would sync the shared GPU)
        pack = torch.cat([a, tu[:, None], err], 1).cpu().numpy(); hh = h.half().cpu().numpy()
        dt = time.perf_counter() - t0
        rows = []
        for i in range(n):
            f = self.f; s = None if np.isnan(pack[i, 5]) else [float(v) for v in pack[i, 5:8]]
            hist = [q for q in self.S[-50:] if q is not None]
            sur = None if s is None or not hist else [round(s[k] / (np.mean([q[k] for q in hist]) + 1e-6), 3) for k in range(3)]
            self.S.append(s)
            db = self.rms[f] if f < len(self.rms) else self.rms[-1]          # logged only (no longer used for decisions)
            hf = hh[i].astype(np.float32)[None]; cur = sig(mlp(self.hd, "cur", hf))[0]
            for c in range(2):
                if cur[c] > ON: self.speaking[c] = True; self.low[c] = 0
                elif self.speaking[c] and cur[c] < OFF:
                    self.low[c] += 1
                    if self.low[c] >= OFF_N: self.speaking[c] = False; self.end[c] = f - OFF_N + 1
                elif self.speaking[c]: self.low[c] = 0
            if self.speaking[0]: self.owner_voiced_since = True
            silent = not self.speaking[0] and not self.speaking[1]
            pause = f - max(self.end) if silent else 0                      # frames since the later speaker's first low frame
            owner_pause = pause if (silent and self.end[0] >= self.end[1] and self.end[0] >= 0) else None
            tc2 = None
            if owner_pause is not None:
                x = np.concatenate([hf, [[owner_pause / FPS, 0.0]]], 1).astype(np.float32); tc2 = float(sig(mlp(self.hd, "turn", x))[0, 0])
            rows.append({"type": "fast", "frame": f, "t_audio": round((f + 1) / FPS, 3),
                         "act": [round(float(v), 4) for v in pack[i, :4]],     # [user+200ms, her+200ms, user+480ms, her+480ms]
                         "vad_db": [round(v, 1) for v in db],
                         "cur": [round(float(v), 4) for v in cur], "speaking": list(self.speaking),
                         "pause_frames": int(pause), "owner_pause_frames": owner_pause,
                         "turn_complete": None if tc2 is None else round(tc2, 4),               # round-2 head (pause length as input)
                         "turn_complete_v1": round(float(pack[i, 4]), 4) if owner_pause is not None else None,
                         "surprise": sur, "turn": tp_rows[i], "ear0_b64": base64.b64encode(e0[i].tobytes()).decode(), "her_playing": self.her_playing,
                         "h_b64": base64.b64encode(hh[i].tobytes()).decode()})
            self.f += 1
        return rows, dt


def serve(port):
    fl = FastLoop(); print(json.dumps({"ready": port, "ear_load": fl.ear.load_report}), flush=True)
    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind(("127.0.0.1", port)); srv.listen(1)
    while True:
        c, _ = srv.accept(); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); f = c.makefile("rw", encoding="utf-8")
        fl.reset()
        for line in f:
            m = json.loads(line)
            if m.get("type") != "audio": continue
            t_in = time.time()
            pcm = np.stack([np.frombuffer(base64.b64decode(m[k]), "<i2").astype(np.float32) / 32768 for k in ("a", "b")])
            fl.her_playing = bool(m.get("her_playing", False)); rows, dt = fl.push(pcm); sl = m.get("slow") or {}
            for r in rows:   # slow slot read without waiting; echo which version this frame saw and its age
                r.update(slow_seq=sl.get("seq"), slow_age_s=None if sl.get("based_on_t") is None else round(r["t_audio"] - sl["based_on_t"], 3))
                r.update(step=m["step"], t_in=t_in, compute_ms=round(1000 * dt, 2), t=time.time())
                f.write(json.dumps(r) + "\n")
            f.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=7792); a = ap.parse_args(); serve(a.port)

# ---------------- interface ----------------
# in  (scheduler -> fast loop, one JSON per line, every 40 ms of audio, in order, never ahead of the clock):
#   {"type":"audio","step":k,"t":<sender time>,"t_audio":(k+1)*0.04,"a":<b64 int16 LE 640 samples 16 kHz, user>,
#    "b":<b64 int16 LE 640 samples 16 kHz, her (what the mouth actually played)>}
# out (fast loop -> scheduler; one line per 25 Hz model frame; the 5 frames of a 0.2 s chunk come together):
#   {"type":"fast","frame":f,"t_audio":(f+1)/25,"act":[p_user(+200ms),p_her(+200ms),p_user(+480ms),p_her(+480ms)],
#    "vad_db":[user,her] (log only),"cur":[p_user_voiced_now,p_her_voiced_now] (round-2 head),"speaking":[bool,bool]
#    (hysteresis on cur: on > 0.5, off after 3 frames < 0.3),"pause_frames":frames since the later speaker stopped (0 while
#    anyone speaks),"user_pause_frames":same if the user spoke last else null,"turn_complete":round-2 head p (input: h,
#    pause length, channel; only while an user pause runs),"turn_complete_v1":old f2 head (log only),
#    "surprise":[both,user,her] (JEPA +5 error / running mean of last 50 frames) or null,
#    "h_b64":<b64 float16 x 384, transformer last hidden = summary vector>,"step":k of the audio line that completed it,
#    "t_in","compute_ms" (ear + transformer for this chunk),"t","slow_seq","slow_age_s" (latest slow->fast slot seen)}
#   in-lines may carry "slow":{"seq","based_on_t","vec"}; the fast loop never waits for it (stub: vec is null).
