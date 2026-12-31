# NOTE: model-facing strings in this file were Chinese in the original runs; they are translated here for the public repo.
# skeleton step 3 (skel3, 2026-12-28): SCHEDULER with the REAL SLOW LOOP (Glimmer 30B in the duo_rt32 llama.cpp engine).
# Changes from round 2 (<root>/work/r1228/skel/scheduler.py):
#  1. Slow loop = the engine (separate process, started before this one; read/run only, not rebuilt). When the round-2 gate says
#     the user's turn is over, the user's words since the last line are appended as ONE line to <engine dir>/inbox.txt (the
#     engine's input protocol; STAMP_RULE=1 in the engine adds its own time stamps).
#     TEMPORARY until the ear projector exists: the words are the GROUND-TRUTH transcript of the user intervals that have
#     ended (smoothconv2 manifest "text", tags like <pause> removed), not ASR and not the audio itself.
#  2. Engine -> mouth: this process tails <engine dir>/events.jsonl. Every "say_tok" piece goes to the mouth as a text piece of
#     the current say_id (numbered here); "said" or "speak_stopped" closes it (final). After a yield / withdrawal the engine's
#     remaining pieces of that speak are dropped (logged as dropped_text).
#  3. Barge-in: duck when the user is voiced (round-2 cur head, duck_n frames); then the learned turn head (TurnPolicy, in the fast
#     loop) decides: p(yield | she speaks) >= yield_thr while the user speaks -> finish the word -> fade -> cancel; user silent and
#     p(yield) < yield_thr -> unduck. Safety hard limit only: still ducked and the user still speaking after safety_s -> stop.
#  4. Backchannel: TurnPolicy argmax == "backchannel" while the user holds the floor and she is silent -> a pre-synthesised
#     "mm" / "right" (made by the mouth at start-up, before T0) is mixed into her channel; at most one per bc_gap_s.
#  ENGINE MEMORY vs PLAYED: duo_rt32 has no input for "what the mouth actually played". It paces itself (5 chars/s from its
#     own first piece) and commits "said" when its own clock ends, or played_so_far + "……" (said_cut) when the next heard line
#     arrives. So after a yield it still believes the whole (or its clock's) part was said. This run only MEASURES the mismatch
#     (says.json: played_text vs engine_said); the fix is the engine patch in engine_played_patch.md (not compiled here).
# ROUND 4 (duo_rt33b, PLAYED=1; on said_cut_wait the scheduler answers with CUT at once): the scheduler now tells the engine what was played, in <eng>/played.txt:
#   CUT\t<played text> at every yield decision and every withdrawal (empty text), DONE\t<sentence> when a finished say has
#   really finished PLAYING (not at the mouth's generation "done": a barge-in after that would come too late). "say_end" (generation
#   finished) now closes the say towards the mouth; "said" comes only after DONE.
# ROUND 6 (vision): --video DIR of 10 fps JPEGs (looped) is sent in real time to vision_fast.py (port --vision); its rows go
#   into the timeline (kind "vision", vectors dropped), the latest summary + surprise + change go to the fast loop in each audio
#   line ("vision"; the fast-loop model ignores it for now). look_request = change or surprise above the running 98th percentile
#   of all earlier frames (>= 50 frames of history, at most one per 1 s). The engine has no image input yet: look_request is only logged.
# CLAUSE PROTOCOL v1 (--clause 1, for engine rt36; agent/state/research/chat45/report_1227/clause_protocol_v1.md): the engine sends
#   say_start / say_clause (S, K, text) / say_end (S, n) / say_repeat / say_repeat_prev / shown. Each clause goes to the mouth whole
#   (through symmap) under one say_id per say; clause.ClauseSay maps the mouth's heard-character estimate back to clauses and writes
#   "DONE\tS.K\t<clause>" when a clause has been played, "CUT\tS.K\t<original prefix>" when interrupted (later clauses void).
#   --clause 0 = the old whole-say DONE / CUT. Paths: --eng / --run / --proj, env SKEL_EAR (projector code dir).
# SYMBOLS (12-28 night): the mouth gets the spoken form of × ÷ = ≈ and of +/- between numbers (symmap.py); chars_upto /
#   played_chars count mapped characters, so every CUT / said text is mapped back to a prefix of the ORIGINAL text; DONE = original.
# ROUND 7 (real hearing, duo_rt34 PERCEPT=1): the TEMPORARY ground-truth transcript is no longer sent. At the gate the
#   user channel's raw Ear frames (from the fast loop, same Whisper) from the end of the previous submitted turn to the last
#   complete 0.2 s chunk go through the ear projector v1 (<root>/work/r1228/ear/run1/proj.pt, CPU): [start bnd, tokens (5 frames
#   -> 1), end bnd] as float32 -> <run>/vec/turn_KKK.f32, then "VEC\theard\t\t<file>\t<n>" in <eng>/percept.txt (empty stamp
#   field = the engine's own stamp rule). The ground-truth text is still logged (lines.json "line") for the report only; the
#   mouth gets no user text either.
import os; ROOT = os.environ.get("GROWTH_ROOT", os.path.abspath("."))   # data / model root (was a server path)
import os, sys, json, glob, time, socket, base64, threading, argparse
import numpy as np, soundfile as sf
from scipy.signal import resample_poly

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="/root/work/skel3/run"); ap.add_argument("--eng", default="/root/work/skel3/run/eng")
ap.add_argument("--mouth", type=int, default=7795); ap.add_argument("--fast", type=int, default=7796)
ap.add_argument("--cancel_thr", type=float, default=0.5); ap.add_argument("--cancel_n", type=int, default=3)   # user voiced NOW (cur head) > thr for N frames
ap.add_argument("--turn_thr", type=float, default=0.9); ap.add_argument("--p480_thr", type=float, default=0.3)  # reply gate (round 2): turn2 > thr and user p(+480ms) < p480_thr
ap.add_argument("--min_pause_frames", type=int, default=10); ap.add_argument("--fallback_frames", type=int, default=38)
ap.add_argument("--duck_n", type=int, default=2); ap.add_argument("--duck_db", type=float, default=-9.0)
ap.add_argument("--yield_thr", type=float, default=0.5)          # TurnPolicy p(yield)/(p(yield)+p(continue)): argmax of the two
# 12-29: safety_s 1.5 -> 0.6 (ref round: policy rarely fired, stops waited the full 1.5 s). unduck_s: word gaps shorter than this count as still talking.
ap.add_argument("--unduck_s", type=float, default=0.5); ap.add_argument("--safety_s", type=float, default=0.6); ap.add_argument("--fade_s", type=float, default=0.15)
ap.add_argument("--bc_gap_s", type=float, default=4.0)
ap.add_argument("--limit", type=float, default=0)
ap.add_argument("--live", default=""); ap.add_argument("--hours", type=float, default=1.2)   # live: <run>/live dir of the bridge
ap.add_argument("--clause", type=int, default=0); ap.add_argument("--inject", default=""); ap.add_argument("--hear", type=int, default=1); ap.add_argument("--proj", default=ROOT + "/work/r1228/ear/run1/proj.pt")
ap.add_argument("--video", default=""); ap.add_argument("--vision", type=int, default=7797)
ap.add_argument("--look_pct", type=float, default=98.0); ap.add_argument("--look_gap_s", type=float, default=1.0)
A = ap.parse_args()
RUNTAG = f"{int(time.time()) % 100000:05d}_"
R = A.run; SR16, SR24 = 16000, 24000; STEP = 0.04; N16 = 640
INBOX, EVENTS, PLAYED = f"{A.eng}/inbox.txt", f"{A.eng}/events.jsonl", f"{A.eng}/played.txt"

if A.live:
    owner = np.zeros(int(A.hours * 3600 * SR16), np.float32); segs = []          # filled from the bridge as audio arrives
else:
    owner, sr = sf.read(f"{R}/owner.wav", dtype="float32"); assert sr == SR16
    if A.limit: owner = owner[:int(A.limit * SR16)]
    segs = json.load(open(f"{R}/owner_segs.json"))
NSTEP = len(owner) // N16 + (0 if A.live else int(8.0 / STEP))               # run 8 s past the end of the user stream
owner = np.concatenate([owner, np.zeros(NSTEP * N16 - len(owner), np.float32)])
her24 = np.zeros(int(NSTEP * STEP * SR24) + SR24 * 10, np.float32); her16 = np.zeros(NSTEP * N16 + SR16 * 10, np.float32)

log = open(f"{R}/timeline.jsonl", "w"); loglock = threading.Lock(); T0 = None
def L(kind, **kw):
    kw = {"kind": kind, "t_rel": None if T0 is None else round(time.time() - T0, 4), **kw}
    with loglock: log.write(json.dumps(kw, ensure_ascii=False) + "\n"); log.flush()

def conn(port):
    s = socket.create_connection(("127.0.0.1", port)); s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); return s, s.makefile("rw", encoding="utf-8")
ms, mf = conn(A.mouth); mlock = threading.Lock()
def to_mouth(m):
    m["t"] = time.time()
    with mlock: mf.write(json.dumps(m, ensure_ascii=False) + "\n"); mf.flush()
    return m["t"]

lock = threading.RLock()
OUTQ = open(f"{A.live}/out_voice.q", "a", buffering=1) if A.live else None; outlock = threading.Lock()
def out_voice(obj):
    if OUTQ is None: return
    with outlock: OUTQ.write(json.dumps(obj) + "\n")
from symmap import SymMap   # spoken form of × ÷ = ≈ and +/- between numbers; maps mouth positions back to the original text
import torch; torch.set_num_threads(8); sys.path.insert(0, os.environ.get("SKEL_EAR", ROOT + "/work/r1228/ear")); from proj import Proj
from clause import ClauseSay
_ck = torch.load(A.proj, map_location="cpu"); PROJ = Proj(n_spk=_ck["P"]["cls"].shape[0]); PROJ.load_state_dict(_ck["P"]); PROJ.eval()
EAR0 = {}; PERCEPT = f"{A.eng}/percept.txt"; os.makedirs(f"{R}/vec", exist_ok=True)
@torch.no_grad()
def project(f0, f1):     # user raw Ear frames [f0, f1) -> (n, 6656) float32 incl. boundary embeddings, as in <root>/work/r1228/ear/train.py
    x = torch.from_numpy(np.stack([np.frombuffer(EAR0[f], np.float16) for f in range(f0, f1)]).astype(np.float32))
    a = PROJ(x); b = PROJ.bounds(); return torch.cat([b[:1], a, b[1:]], 0).float().numpy()
DUCK_G = 10 ** (A.duck_db / 20); GT, GG = [0.0], [1.0]                # her gain envelope (stream time -> gain)
def gain_plan(now_t, pts):
    g = float(np.interp(now_t, GT, GG)); keep = [(t, x) for t, x in zip(GT, GG) if t < now_t]
    new = keep + [(now_t, g)] + [(max(t, now_t + 1e-4 * (k + 1)), x) for k, (t, x) in enumerate(pts)]
    GT[:] = [t for t, _ in new]; GG[:] = [x for _, x in new]
RATE, OFFSET = 5.0, -0.06                                              # mouth_q3.py chars-heard estimate
def chars_est(sec, fed): return int(min(fed, round(RATE * max(0.0, sec - OFFSET))))
def played_sec(s, now): return sum(max(0.0, min(c["play_start"] + c["dur"], now) - c["play_start"]) for c in s["chunks"] if c["play_start"] < now)
st = {"say": None, "eng_say": None, "await": None, "n_say": 0, "n_line": 0, "owner_spoke": False, "act_run": 0, "says": {}, "lines": [],
      "sent_upto": 0, "pending_cancel": None, "last_bc": -1e9, "bcs": [], "bc_k": 0}

def write_played(kind, txt, s=None, why="", h=None):
    if A.clause:      # clause protocol: receipts per clause through the say's ClauseSay (h = mapped characters heard)
        cs = s.get("cs") if s is not None else None
        if cs is not None:
            if kind == "DONE": cs.finish()
            else: cs.cut(int(h or 0))
            if s is not None: s.setdefault("played_msgs", []).append([kind, cs.said(), round(time.time() - T0, 3), why])
        return
    with open(PLAYED, "a") as f: f.write(f"{kind}\t{(txt or '').replace(chr(10), ' ')}\n")
    if s is not None: s.setdefault("played_msgs", []).append([kind, txt, round(time.time() - T0, 3), why])
    L("played_sent", ptype=kind, text=txt, say_id=s and s["id"], why=why)
def receipt(kind, sk, text, sid=None):   # clause protocol line (text already without newline / tab)
    with open(PLAYED, "a") as f: f.write(f"{kind}\t{sk}\t{text}\n")
    L("played_sent", ptype=kind, sk=sk, text=text, say_id=sid)
def clause_progress(now):     # DONE every clause the mouth has finished playing
    s = st["say"]
    if not A.clause or s is None or "cs" not in s or cut_or_closed(s) or s["first_play"] is None: return
    fed = max([c["chars_fed"] for c in s["chunks"]] or [0]); s["cs"].progress(chars_est(played_sec(s, now), fed))
def flush_done(now):     # DONE for a say that finished playing without being cut
    s = st["say"]
    if s is None or cut_or_closed(s) or s.get("done_sent") or not (s["final_sent"] and s["done"]) or s["play_end"] is None or now < s["play_end"]: return
    s["done_sent"] = True; write_played("DONE", s["text"], s, "played_to_end")
def cut_or_closed(s): return s["cancel_t"] is not None or s["yield"] == "stop" or s["withdrawn"]
def busy(now):
    s = st["say"]
    if s is None or cut_or_closed(s): return False
    if s["final_sent"] and s["done"] and (s["play_end"] is None or now >= s["play_end"]): return False
    return True
def playing(now):
    s = st["say"]
    return busy(now) and s["first_play"] is not None and now - T0 >= s["first_play"]

# ---------------- slow loop: feed the engine ----------------
def trigger(reason, row):
    t_aud = row["t_audio"]; new = [g for g in segs[st["sent_upto"]:] if g["stop"] <= t_aud + 1e-6]
    st["owner_spoke"] = False; st["act_run"] = 0
    clause_progress(time.time()); flush_done(time.time())                # DONE before the next heard line
    words = "".join(g["text"] for g in new).strip()      # ground truth: logged for the report only
    if not words: L("gate_no_text", reason=reason, frame=row["frame"])
    f1 = ((row["frame"] + 1) // 5) * 5; f0 = st.get("ear_from", 0)
    if f1 - f0 < 5 or any(f not in EAR0 for f in range(f0, f1)): L("hear_skip", f0=f0, f1=f1); return
    st["sent_upto"] += len(new); k = st["n_line"]; st["n_line"] += 1; st["ear_from"] = f1
    tp0 = time.time(); v = project(f0, f1); path = f"{R}/vec/turn_{k:03d}.f32"; v.astype("<f4").tofile(path)
    with open(PERCEPT, "a") as f: f.write(f"VEC\theard\t\t{path}\t{len(v)}\n")
    L("vec_sent", k=k, f0=f0, f1=f1, n=len(v), proj_ms=round(1000 * (time.time() - tp0), 1), audio_s=round((f1 - f0) / 25, 2))
    a = {"k": k, "line": words, "t_sent": time.time() - T0, "reason": reason, "frame": row["frame"], "segs": [g["start"] for g in new],
         "owner_stop": new[-1]["stop"] if new else None, "withdrawn": False, "engine_heard_t": None, "engine_heard_et": None, "say": None}
    st["await"] = a; st["lines"].append(a)
    L("line_sent", k=k, line=words, reason=reason, frame=row["frame"], turn_complete=row["turn_complete"], owner_pause_frames=row["owner_pause_frames"])

INJ = json.load(open(A.inject)) if A.inject else []   # round 11: text heard lines at fixed stream times [{"t","text"}]
def inject_text(text, t_stream):
    flush_done(time.time()); k = st["n_line"]; st["n_line"] += 1
    with open(INBOX, "a") as f: f.write(text + "\n")
    a = {"k": k, "line": text, "t_sent": time.time() - T0, "reason": "inject_text", "frame": None, "segs": [], "owner_stop": t_stream,
         "withdrawn": False, "engine_heard_t": None, "engine_heard_et": None, "say": None}
    st["await"] = a; st["lines"].append(a); L("text_injected", k=k, line=text)

def new_say(a, piece_t):
    k = st["n_say"]; st["n_say"] += 1; sid = f"{RUNTAG}r{k:03d}"
    s = {"id": sid, "line_k": a["k"] if a else None, "line": a["line"] if a else None, "based_on_t": a["t_sent"] if a else None,
         "trigger_t": a["t_sent"] if a else piece_t, "reason": a["reason"] if a else "engine_own", "first_play": None, "play_end": None,
         "done": False, "final_sent": False, "cancel_t": None, "cut_t": None, "chunks": [], "ack": None, "gen_stopped": None,
         "yield": None, "ducks": [], "stop": None, "withdrawn": bool(a and a["withdrawn"]), "text": "", "mtext": "", "sym": SymMap(), "mouth_open": False, "eng_text": "", "dropped_text": "",
         "eng_first_tok_t": piece_t, "eng_first_tok_et": None, "engine_said": None, "eng_end": None, "seed": 1000 + k}
    st["says"][sid] = s
    if a is not None and a["say"] is None: a["say"] = sid
    st["last_es"] = s
    if A.clause: s["S"] = a.get("_S") if a else None
    if s["withdrawn"] and not A.clause: write_played("CUT", "", s, "line_withdrawn_before_tok")
    if not s["withdrawn"]:
        st["say"] = s; gain_plan(time.time() - T0, [(time.time() - T0 + 1e-3, 1.0)])   # new reply starts at full gain
    L("say_open", say_id=sid, line_k=s["line_k"], withdrawn=s["withdrawn"])
    return s

def on_engine(e):
    now = time.time(); t = now - T0; k = e.get("kind")
    with lock:
        es = st["eng_say"]
        if k == "heard":
            a = st["await"]
            if a is not None and a["engine_heard_t"] is None: a["engine_heard_t"] = t; a["engine_heard_et"] = e["t"]; a["stamp"] = e.get("stamp")
        elif A.clause and k == "say_start":
            es = new_say(st["await"], t); S = e.get("say"); es["S"] = S
            es["cs"] = ClauseSay(S, lambda kind, sk, text, sid=es["id"]: receipt(kind, sk, text, sid)); st["eng_say"] = es; st.setdefault("byS", {})[S] = es
            if es["withdrawn"]: es["cs"].cut(0)                     # the user talked on before the reply began
        elif A.clause and k == "say_clause":
            es = st.get("byS", {}).get(e.get("say"))
            if es is not None:
                es["eng_text"] += e.get("text", "")
                if cut_or_closed(es) or es["cs"].closed: es["dropped_text"] += e.get("text", "")
                else:
                    raw = e.get("text", ""); mp = es["cs"].add(e.get("k"), raw); es["text"] += raw; es["mtext"] += mp
                    if mp:   # round 13b: every clause is its own mouth say "<id>.<K>" with final: the Qwen talker voices the end of a
                        # text only after final, so one say_id per utterance deadlocked (mouth waits for final, engine waits for DONE)
                        c = es["cs"].cl[-1]; sub = f"{es['id']}.{c['k']}"; es.setdefault("subs", {})[sub] = c["m0"]; es["mouth_open"] = True
                        to_mouth({"say_id": sub, "text": mp, "final": True, "seed": es["seed"] + 7 * c["k"]})
        elif A.clause and k == "say_end":
            es = st.get("byS", {}).get(e.get("say"))
            if es is not None:
                es["cs"].end(e.get("n")); es["eng_end"] = k; es["eng_end_t"] = t
                if not cut_or_closed(es):
                    if es["mouth_open"]:
                        es["final_sent"] = True
                        if len(es.get("sub_done", ())) >= len(es.get("subs", {})): es["done"] = True
                    else: es["withdrawn"] = True; es["cs"].finish()          # nothing to say (e.g. only shown): no mouth turn at all
                if st["eng_say"] is es: st["eng_say"] = None
        elif A.clause and k in ("say_repeat", "say_repeat_prev", "shown"):
            es = st.get("byS", {}).get(e.get("say"))
            if es is not None: es.setdefault(k, []).append(e.get("text") or e.get("code"))
        elif A.clause and k == "say_tok":
            if es is not None: pass                                     # rt36: log only, the mouth uses say_clause
        elif k == "say_tok":
            if es is None:
                es = new_say(st["await"], t); es["eng_first_tok_et"] = e["t"]; st["eng_say"] = es; first = True
            else: first = False
            es["eng_text"] += e["text"]
            if cut_or_closed(es): es["dropped_text"] += e["text"]
            else:
                es["text"] += e["text"]; mp = es["sym"].push(e["text"]); es["mtext"] += mp   # text = original (engine), mtext = what the mouth reads
                if mp:
                    m = {"say_id": es["id"], "text": mp, "final": False}
                    if not es["mouth_open"]: m.update(seed=es["seed"]); es["mouth_open"] = True   # round 7: no user text for the mouth either
                    to_mouth(m)
        elif k == "say_end" and es is not None and not A.clause:  # rt33: generation finished; "said" waits for our DONE
            es["eng_say_end_text"] = e["text"]; es["eng_end"] = k; es["eng_end_t"] = t
            if not cut_or_closed(es):
                rest = es["sym"].push("", final=True); es["mtext"] += rest
                to_mouth({"say_id": es["id"], "text": rest, "final": True}); es["final_sent"] = True
            st["eng_say"] = None
        elif k == "said_cut_wait":                               # rt33b: engine waits for our CUT before committing the new line
            ls = st.get("last_es"); txt = ""
            if ls is not None and not ls["withdrawn"] and ls["first_play"] is not None:
                txt = ls["stop"]["said_text"] if ls["stop"] else ls["sym"].raw_said(chars_est(played_sec(ls, now), len(ls["mtext"])))
            write_played("CUT", txt, ls, "answer_said_cut_wait", h=(ls["stop"]["said_chars"] if ls and ls["stop"] else
                          (chars_est(played_sec(ls, now), len(ls["mtext"])) if ls and ls["first_play"] is not None and not ls["withdrawn"] else 0)))
            # round-12 fix: the CUT says only txt was played, so the mouth must stop there too (an injected text line can arrive
            # while she is still playing; run12_a8 r008 kept playing the whole sentence after CUT "right")
            if ls is not None and ls is not es and not cut_or_closed(ls) and st["say"] is ls: send_cancel(ls, "engine_cut_wait_stop_mouth")
            if ls is not None: ls.setdefault("eng_commits", []).append([k, e["text"], round(t, 3)])
            if es is not None:
                if not cut_or_closed(es): es["withdrawn"] = es["first_play"] is None; send_cancel(es, "engine_cut_wait")
                st["eng_say"] = None
        elif k in ("said", "speak_stopped_ext", "said_cut_timeout", "said_done_timeout", "said_dropped_no_done", "said_ext_mismatch") and st.get("last_es") is not None:
            ls = st["last_es"]; ls.setdefault("eng_commits", []).append([k, e["text"], round(t, 3)])
            if k == "said": ls["engine_said"] = e["text"]; ls["eng_end"] = ls["eng_end"] or k
            elif k == "speak_stopped_ext": ls["engine_said"] = e["text"] + ("……" if e["text"] else ""); ls["eng_end"] = ls["eng_end"] or k
            elif k == "said_dropped_no_done": ls["engine_said"] = ""
            if es is ls and k in ("speak_stopped_ext", "said_dropped_no_done"):
                # round-11 fix: the engine ended this speak on its own (no CUT from us): release the mouth, which plays says in order
                # and would otherwise wait for more text of this say forever (blocked every later reply in run11 after 48 s)
                if not cut_or_closed(es):
                    if es["first_play"] is None: es["withdrawn"] = True
                    send_cancel(es, "engine_ended_speak")
                st["eng_say"] = None
        elif k in ("said", "speak_stopped") and es is not None:
            es["engine_said"] = e["text"] + ("……" if k == "speak_stopped" and e["text"] else ""); es["eng_end"] = k; es["eng_end_t"] = t
            if not cut_or_closed(es):
                rest = es["sym"].push("", final=True); es["mtext"] += rest
                to_mouth({"say_id": es["id"], "text": rest, "final": True}); es["final_sent"] = True
            st["eng_say"] = None
        elif k == "speak_echo_restart" and es is not None:      # engine drops what it generated and restarts the speak
            es["eng_end"] = k; es["engine_said"] = ""
            if not cut_or_closed(es):
                if es["first_play"] is None: es["withdrawn"] = True
                send_cancel(es, "engine_echo_restart")
            st["eng_say"] = None
    L("engine", ek=k, et=e.get("t"), text=e.get("text"), **{x: e[x] for x in ("stamp",) if x in e})

def engine_reader():
    f = open(EVENTS, "rb"); f.seek(0, 2); buf = b""      # bytes: the engine can write a cut multi-byte character
    while True:
        line = f.readline()
        if not line: time.sleep(0.005); continue
        buf += line
        if not buf.endswith(b"\n"): continue
        try: on_engine(json.loads(buf.decode("utf-8", errors="replace")))
        except Exception as ex: L("error", where="engine", err=repr(ex), line=buf[:200].decode("utf-8", errors="replace"))
        buf = b""

# ---------------- yielding (mechanism from round 2) ----------------
def send_cancel(s, why):
    now = time.time(); s["cancel_t"] = now - T0
    for sub in (s.get("subs") or {s["id"]: 0}): to_mouth({"cancel": sub}); out_voice({"cancel": sub})
    if s["cut_t"] is None: s["cut_t"] = now - T0
    end = (s["play_end"] - T0) if s["play_end"] is not None else s["cut_t"]
    if end > s["cut_t"]:
        her24[int(s["cut_t"] * SR24):int(end * SR24) + 1] = 0; her16[int(s["cut_t"] * SR16):int(end * SR16) + 1] = 0
    s["played_sec_sched"] = played_sec(s, T0 + s["cut_t"])
    L("cancel_sent", say_id=s["id"], why=why, cut_t=round(s["cut_t"], 4), played_sec_sched=round(s["played_sec_sched"], 3), had_audio=s["first_play"] is not None,
      said_chars=s["stop"]["said_chars"] if s["stop"] else 0)

def duck(s, row, now):
    t = now - T0; gain_plan(t, [(t + 0.05, DUCK_G)]); s["yield"] = "duck"; s["last_voiced"] = now; s["ducks"].append({"t": t, "frame": row["frame"], "outcome": None})
    L("duck", say_id=s["id"], frame=row["frame"], cur=row["cur"], p_yield=row["turn"]["p_yield_given_speaking"])

def unduck(s, row, now):
    t = now - T0; gain_plan(t, [(t + 0.1, 1.0)]); s["yield"] = None; s["ducks"][-1].update(outcome="resumed", t_end=t)
    L("unduck", say_id=s["id"], frame=row["frame"], after_s=round(t - s["ducks"][-1]["t"], 3), p_yield=row["turn"]["p_yield_given_speaking"])

def stop(s, row, now, why):
    t = now - T0; ps = played_sec(s, now); k = int(np.floor(RATE * (ps - OFFSET) - 0.5)) + 1
    t_word = t + min(0.25, max(0.0, (k + 0.5) / RATE + OFFSET - ps))       # finish the character being spoken
    if s["play_end"] is not None: t_word = min(t_word, s["play_end"] - T0)
    fed = max([c["chars_fed"] for c in s["chunks"]] or [0]); said = chars_est(ps + (t_word - t), fed)
    gain_plan(t, [(t_word, float(np.interp(t, GT, GG))), (t_word + A.fade_s, 0.0)]); s["cut_t"] = t_word + A.fade_s
    s["yield"] = "stop"; s["ducks"][-1].update(outcome="stopped", t_end=t)
    s["stop"] = {"t_decide": t, "t_word_end": t_word, "t_cut": s["cut_t"], "said_chars": said, "said_text": s["sym"].raw_said(said), "said_mapped": s["mtext"][:said], "reason": why,
                 "p_yield": row["turn"]["p_yield_given_speaking"]}
    write_played("CUT", s["stop"]["said_text"], s, why, h=said)
    if A.clause and "cs" in s: s["stop"]["said_text"] = s["cs"].said()
    st["pending_cancel"] = s; L("stop_decided", say_id=s["id"], frame=row["frame"], **{k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in s["stop"].items()})

# ---------------- backchannel ----------------
BC = {}   # word -> float32 24 kHz audio, made by the mouth before T0
def play_bc(row, now):
    w = ["mm", "right"][st["bc_k"] % 2] if "right" in BC else "mm"; st["bc_k"] += 1; a24 = BC[w]; t = now - T0 + 0.04
    i24 = int(t * SR24); her24[i24:i24 + len(a24)] += a24
    out_voice({"say_id": f"_bc{st['bc_k']}", "seq": 0, "pcm_b64": base64.b64encode((np.clip(a24, -1, 1) * 32767).astype("<i2").tobytes()).decode()})
    a16 = resample_poly(a24, 2, 3).astype(np.float32); i16 = int(t * SR16); her16[i16:i16 + len(a16)] += a16
    if float(np.interp(t, GT, GG)) < 0.99: gain_plan(now - T0, [(t - 1e-3, 1.0)])
    st["last_bc"] = now; rec = {"t": round(t, 3), "word": w, "dur": round(len(a24) / SR24, 3), "frame": row["frame"], "probs": row["turn"]["probs"],
                                "owner_speaking": row["speaking"][0]}
    st["bcs"].append(rec); L("backchannel", **rec)

# ---------------- fast loop ----------------
def on_fast(row):
    now = time.time(); f = row["frame"]; row.pop("h_b64", None); e0 = row.pop("ear0_b64", None)
    if e0 is not None: EAR0[f] = base64.b64decode(e0)
    row["lag_ms"] = round(1000 * (now - (T0 + row["t_audio"])), 1)
    tp = row["turn"]; py = tp["p_yield_given_speaking"]
    with lock:
        if row["speaking"][0]: st["owner_spoke"] = True
        st["act_run"] = st["act_run"] + 1 if row["cur"][0] > A.cancel_thr else 0
        s = st["say"]; a = st["await"]
        # withdraw a reply nobody has heard yet when the user talks on (round 2 rule)
        if a is not None and a["say"] is None and not a["withdrawn"] and row["t_audio"] > a["t_sent"] and st["act_run"] >= A.cancel_n:
            a["withdrawn"] = True; L("withdrawn_before_tok", line_k=a["k"], frame=f); write_played("CUT", "", None, "line_withdrawn_before_tok")
        if busy(now) and row["t_audio"] > s["trigger_t"]:
            if s["yield"] == "stop": pass
            elif not playing(now):
                if st["act_run"] >= A.cancel_n: s["withdrawn"] = True; write_played("CUT", "", s, "withdrawn_before_audio", h=0); send_cancel(s, "withdrawn_before_audio")
            elif s["yield"] is None:
                if st["act_run"] >= A.duck_n: duck(s, row, now)
            else:   # ducked: the learned turn head decides
                el = now - T0 - s["ducks"][-1]["t"]
                # 12-29 (audio round 1: 22 ducks, 0 stops, user turns up to 8 s): the user's word gaps made "speaking" drop for a
                # frame, which unducked at once and restarted the clock, so the safety stop never fired. Now short gaps (< unduck_s)
                # count as still talking; unduck only after a real silence.
                voiced = row["speaking"][0] or row["cur"][0] > A.cancel_thr   # same user-voice signal that triggered the duck
                if voiced: s["last_voiced"] = now
                quiet = now - s.get("last_voiced", now) >= A.unduck_s
                if row["speaking"][0] and py >= A.yield_thr: stop(s, row, now, "policy_yield")
                elif not quiet and el >= A.safety_s: stop(s, row, now, "safety_timeout")
                elif quiet and py < A.yield_thr: unduck(s, row, now)
        elif not busy(now):
            holds = row["speaking"][0] or (row["owner_pause_frames"] is not None and row["owner_pause_frames"] < A.min_pause_frames)
            if (holds and tp["action"] == "backchannel" and now - st["last_bc"] >= A.bc_gap_s and st["pending_cancel"] is None
                    and st["eng_say"] is None and BC): play_bc(row, now)
            if st["owner_spoke"] and row["owner_pause_frames"] is not None and row["owner_pause_frames"] >= A.min_pause_frames:
                tc = row["turn_complete"]
                if tc is not None and tc > A.turn_thr and row["act"][2] < A.p480_thr: trigger("turn_complete", row)
                elif row["owner_pause_frames"] >= A.fallback_frames: trigger("fallback_pause", row)
    L("fast", **row)

def fast_reader():
    for line in ff:
        try: on_fast(json.loads(line))
        except Exception as ex:
            import traceback; L("error", where="fast", err=repr(ex), tb=traceback.format_exc()[-400:])

def on_mouth(m):
    now = time.time(); sid = m.get("say_id"); pcm = m.pop("pcm_b64", None)
    if T0 is None or str(sid).startswith("_bc"):      # start-up: pre-synthesised backchannels
        if m["type"] == "audio" and pcm: BCBUF.setdefault(sid, []).append(np.frombuffer(base64.b64decode(pcm), "<i2").astype(np.float32) / 32768)
        if m["type"] in ("done", "error"): BCDONE.add(sid)
        return
    with lock:
        s = st["says"].get(sid); off = 0
        if s is None and isinstance(sid, str) and "." in sid:      # clause sub-say "<id>.<K>"
            s = st["says"].get(sid.rsplit(".", 1)[0])
            if s is not None: off = s.get("subs", {}).get(sid, 0); m["sub"] = sid
        if s is not None:
            m["based_on_t"] = s["based_on_t"]; m["age_s"] = None if s["based_on_t"] is None else round(now - T0 - s["based_on_t"], 4)
        if m["type"] == "audio" and s is not None:
            if s["cut_t"] is not None and m["play_start"] - T0 >= s["cut_t"]:
                L("mouth_audio_after_cut", say_id=sid, idx=m["idx"]); return
            w = np.frombuffer(base64.b64decode(pcm), "<i2").astype(np.float32) / 32768
            if s["cut_t"] is not None: w = w[:max(0, int((s["cut_t"] - (m["play_start"] - T0)) * SR24))]
            a = int((m["play_start"] - T0) * SR24); her24[a:a + len(w)] = w
            out_voice({"say_id": sid, "seq": m["idx"], "pcm_b64": base64.b64encode((np.clip(w, -1, 1) * 32767).astype("<i2").tobytes()).decode()})
            w16 = resample_poly(w, 2, 3).astype(np.float32); b = int((m["play_start"] - T0) * SR16); her16[b:b + len(w16)] = w16
            s["chunks"].append({"idx": m["idx"], "play_start": m["play_start"], "dur": m["dur"], "chars_fed": m["chars_fed"] + off})
            if s["first_play"] is None: s["first_play"] = m["play_start"] - T0
            s["play_end"] = m["play_start"] + m["dur"]
        elif m["type"] == "done" and s is not None:
            if "sub" in m:
                s.setdefault("sub_done", set()).add(m["sub"])
                if s["final_sent"] and len(s["sub_done"]) >= len(s.get("subs", {})): s["done"] = True; s["done_msg"] = m
            else: s["done"] = True; s["done_msg"] = m
        elif m["type"] == "cancelled" and s is not None: s["ack"] = m
        elif m["type"] == "gen_stopped" and s is not None: s["gen_stopped"] = m
    m["t_recv"] = now; L("mouth", **m)

def mouth_reader():
    for line in mf:
        try: on_mouth(json.loads(line))
        except Exception as ex: L("error", where="mouth", err=repr(ex))

# ---- start-up: backchannel sounds from the mouth itself (same voice), before the clock starts
BCBUF, BCDONE = {}, set()
threading.Thread(target=mouth_reader, daemon=True).start()
for w in ("mm", "right"):
    sid = f"_bc_{RUNTAG}{w}"; to_mouth({"say_id": sid, "text": w + ".", "final": True, "seed": 7})
    for _ in range(300):
        if sid in BCDONE: break
        time.sleep(0.05)
    if BCBUF.get(sid):
        x = np.concatenate(BCBUF[sid]); nz = np.nonzero(np.abs(x) > 0.01)[0]
        if len(nz): x = x[max(0, nz[0] - 480):nz[-1] + 2400]
        BC[w] = (x * 0.8).astype(np.float32)
print("BC", {k: round(len(v) / SR24, 2) for k, v in BC.items()}, flush=True)

fs, ff = conn(A.fast)
VIS = {"frame": None, "t": None, "surprise": None, "change": None, "summary_b64": None, "new": False}; VH = {"chg": [], "sur": [], "last_look": -1e9, "looks": []}
def vision_reader(vf):
    for line in vf:
        try:
            r = json.loads(line); now = time.time()
            with lock:
                VIS.update(frame=r["frame"], t=r["t"], surprise=r["surprise"], change=r["change"], summary_b64=r["summary_b64"], new=True)
                why = []
                for key, v in (("chg", r["change"]), ("sur", r["surprise"])):
                    h = VH[key]
                    if v is not None and len(h) >= 50 and v > np.percentile(h, A.look_pct): why.append(key)
                    if v is not None: h.append(v)
                if why and now - VH["last_look"] >= A.look_gap_s:
                    VH["last_look"] = now; VH["looks"].append(r["frame"])
                    L("look_request", frame=r["frame"], src_frame=r["step"] % NVID, why=why, change=r["change"], surprise=r["surprise"])
            L("vision", **{k: v for k, v in r.items() if not k.endswith("b64")}, lag_ms=round(1000 * (now - (T0 + r["t"])), 1))
        except Exception as ex: L("error", where="vision", err=repr(ex))
def video_sender(vf):
    k = 0
    while k * 0.1 < NSTEP * STEP:
        due = T0 + (k + 1) * 0.1                                     # frame k is shown during [k*0.1, (k+1)*0.1)
        while time.time() < due: time.sleep(0.002)
        jpg = open(VID[k % NVID], "rb").read()
        vf.write(json.dumps({"type": "frame", "step": k, "t_video": round((k + 1) * 0.1, 3), "jpg": base64.b64encode(jpg).decode()}) + "\n"); vf.flush(); k += 1
VID = sorted(glob.glob(f"{A.video}/f*.jpg")) if A.video else []; NVID = len(VID)
if NVID: vs, vfile = conn(A.vision)
T0 = time.time() + 1.0
threading.Thread(target=fast_reader, daemon=True).start(); threading.Thread(target=engine_reader, daemon=True).start()
if NVID: threading.Thread(target=vision_reader, args=(vfile,), daemon=True).start(); threading.Thread(target=video_sender, args=(vfile,), daemon=True).start()
def live_reader():   # mic_user + mic_astra -> user[] at the scheduler clock (a chunk lands at max(write pointer, now))
    fh = {}; ptr = {}
    while True:
        got = False
        for nm in ("mic_owner.pcm", "mic_astra.pcm"):
            p = f"{A.live}/{nm}"
            if nm not in fh:
                if not os.path.exists(p): continue
                fh[nm] = open(p, "rb"); fh[nm].seek(0, 2); ptr[nm] = 0
            b = fh[nm].read(N16 * 2 * 25)
            if len(b) < 2: continue
            b = b[:len(b) // 2 * 2]; x = np.frombuffer(b, "<i2").astype(np.float32) / 32768; got = True
            i = max(ptr[nm], int((time.time() - T0) * SR16)); j = min(len(owner), i + len(x))
            with lock: owner[i:j] += x[:j - i]
            ptr[nm] = j
        if not got: time.sleep(0.01)
if A.live: threading.Thread(target=live_reader, daemon=True).start()
L("start", T0=T0, nstep=NSTEP, args=vars(A), bc={k: round(len(v) / SR24, 3) for k, v in BC.items()})
late = []
for k in range(NSTEP):
    if A.live and os.path.exists(f"{A.live}/sched_stop"): break
    due = T0 + (k + 1) * STEP
    while True:
        d = due - time.time()
        if d <= 0: break
        time.sleep(min(d, 0.002))
    late.append(time.time() - due)
    a = (np.clip(owner[k * N16:(k + 1) * N16], -1, 1) * 32767).astype("<i2")
    with lock:
        pc = st.get("pending_cancel")
        if pc is not None and time.time() - T0 >= pc["cut_t"]: st["pending_cancel"] = None; send_cancel(pc, "after_fade")
        clause_progress(time.time()); flush_done(time.time())
        while INJ and (k + 1) * STEP >= INJ[0]["t"]: x = INJ.pop(0); inject_text(x["text"], x["t"])
        g = np.interp((k * N16 + np.arange(N16)) / SR16, GT, GG)
        b = (np.clip(her16[k * N16:(k + 1) * N16] * g, -1, 1) * 32767).astype("<i2")
        hp = playing(time.time())
        vis = None
        if NVID and VIS["frame"] is not None:
            vis = {"frame": VIS["frame"], "t": VIS["t"], "surprise": VIS["surprise"], "change": VIS["change"]}
            if VIS["new"]: vis["summary_b64"] = VIS["summary_b64"]; VIS["new"] = False   # 16x384 f16, only when a new frame came
    ff.write(json.dumps({"type": "audio", "step": k, "t": time.time(), "t_audio": round((k + 1) * STEP, 3), "her_playing": hp, "vision": vis,
                         "a": base64.b64encode(a.tobytes()).decode(), "b": base64.b64encode(b.tobytes()).decode()}) + "\n"); ff.flush()
time.sleep(2.0)
L("end", send_late_ms_p50=round(1000 * float(np.median(late)), 2), send_late_ms_max=round(1000 * float(np.max(late)), 2))
with lock:
    n = int(min(NSTEP, k + 1) * STEP * SR24); o24 = resample_poly(owner[:int(min(NSTEP, k + 1) * N16)], 3, 2).astype(np.float32)[:n]
    h24 = her24[:len(o24)] * np.interp(np.arange(len(o24)) / SR24, GT, GG)
    sf.write(f"{R}/run_stereo.wav", np.stack([o24, np.clip(h24, -1, 1)], 1), SR24, subtype="PCM_16")
    for s in st["says"].values():   # what she was heard to say
        if "cs" in s: s["played_text"] = s["cs"].said()
        elif s["withdrawn"] or s["first_play"] is None: s["played_text"] = ""
        elif s["stop"]: s["played_text"] = s["stop"]["said_text"]
        elif s["cancel_t"] is not None: s["played_text"] = s["sym"].raw_said(chars_est(s.get("played_sec_sched", 0.0), len(s["mtext"])))
        else: s["played_text"] = s["text"]
    json.dump({sid: {k: v for k, v in s.items() if k not in ("chunks", "sym", "cs", "sub_done")} | {"n_chunks": len(s["chunks"])} for sid, s in st["says"].items()},
              open(f"{R}/says.json", "w"), ensure_ascii=False, default=str, indent=0)
    json.dump({"lines": st["lines"], "backchannels": st["bcs"]}, open(f"{R}/lines.json", "w"), ensure_ascii=False, indent=0)
log.close(); print("DONE", flush=True)

# ---------------- message formats ----------------
# scheduler -> fast loop : {"type":"audio","step","t","t_audio","her_playing","a","b"}; fast -> scheduler rows carry "turn" = TurnPolicy
#                          {"action","probs":{listen,start,continue,yield,backchannel},"duck","p_yield_given_speaking"}
# scheduler -> engine    : one line appended to <eng>/inbox.txt per user turn (TEMPORARY ground-truth words)
# engine -> scheduler    : <eng>/events.jsonl {"t","kind","text"}: say_tok (piece), said, speak_stopped, speak_echo_restart, heard, ...
# scheduler -> mouth     : {"t","say_id","text":piece,"final":false,"seed","context"} ... {"say_id","text":"","final":true} | {"cancel":say_id}
# timeline.jsonl kinds   : start|fast|line_sent|gate_no_text|engine|say_open|withdrawn_before_tok|duck|unduck|stop_decided|cancel_sent|
#                          backchannel|mouth|mouth_audio_after_cut|error|end
