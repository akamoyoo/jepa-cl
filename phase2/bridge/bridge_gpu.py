# 2026-12-29: the GPU server side of the PC <-> the GPU server media bridge (protocol by the PC-side lead, <pc>/PROTOCOL.md).
# One TCP connection on 127.0.0.1:47100 (the PC reaches it through ssh -L). Frame = u32 len | u8 ch | u64 t_ns | u32 seq | payload,
# big-endian; len counts ch..payload. PC -> brain: 0 hello, 1 hb, 2 mic.user, 3 mic.astra, 4 video.game, 5 text.in, 6 played.her,
# 7 game.state, 8 event. Brain -> PC: 16 voice.her, 17 voice.cancel, 18 text.out, 19 act.goal. No replay after reconnect.
# v0 job: keep the link, write what arrives where the real-time rig can read it, send what the rig produces.
#   mic.user / mic.astra -> <run>/live/mic_user.pcm, mic_astra.pcm (append, 16 kHz PCM16) + index lines (t_ns, bytes)
#   video.game            -> <run>/live/video.h264 (Annex-B append) + index
#   text.in               -> engine inbox as {"who","text"} JSON line (who fixed by source: the PC fills it; Coach rules below)
#   played.her            -> <run>/live/played_her.jsonl ; game.state -> <run>/live/game_state.jsonl (+ answers game_set_goal)
#   engine tool_calls game_set_goal -> act.goal ; <run>/live/out_voice.q (written by the rig) -> voice.her ; text.out from events
# Coach rules (the coach, via the engine lead, 12-29): who comes only from the PC's source binding; a text.in line whose who is missing or not
# user/astra is dropped (never becomes the user); after a reconnect coach input is dropped until the new hello is seen.
import re, os, sys, json, time, socket, struct, threading, argparse, pathlib, queue
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--eng", required=True)
ap.add_argument("--port", type=int, default=47100); A = ap.parse_args()
RUN = pathlib.Path(A.run); LIVE = RUN / "live"; LIVE.mkdir(parents=True, exist_ok=True); ENG = pathlib.Path(A.eng)
HDR = struct.Struct(">IBQI"); CH = {0: "hello", 1: "hb", 2: "mic.owner", 3: "mic.astra", 4: "video.game", 5: "text.in", 6: "played.her",
                                    7: "game.state", 8: "event", 16: "voice.her", 17: "voice.cancel", 18: "text.out", 19: "act.goal",
                                    20: "act.goal_vec", 9: "control"}
LOG = open(LIVE / "bridge.log", "a", buffering=1)
def log(**k): k["t"] = round(time.time(), 3); LOG.write(json.dumps(k, ensure_ascii=False) + "\n")
st = {"conn": None, "session": None, "seq": 0, "last_rx": 0.0, "goals": {}}; lock = threading.Lock()

def send(ch, payload):
    with lock:
        c = st["conn"]
        if c is None: return False
        st["seq"] += 1; body = HDR.pack(0, ch, time.monotonic_ns(), st["seq"])[4:] + payload
        try: c.sendall(struct.pack(">I", len(body)) + body); return True
        except OSError: return False
def send_json(ch, obj): return send(ch, json.dumps(obj, ensure_ascii=False).encode())

def recv_exact(c, n):
    b = b""
    while len(b) < n:
        x = c.recv(n - len(b))
        if not x: raise ConnectionError("closed")
        b += x
    return b

files = {}
def app(name, data):
    f = files.get(name) or open(LIVE / name, "ab"); files[name] = f; f.write(data); f.flush()

def handle(ch, t_ns, seq, p):
    name = CH.get(ch, f"ch{ch}")
    if ch == 0:
        h = json.loads(p); st["session"] = h.get("session"); log(kind="hello", **{k: h[k] for k in h if k != "secret"}); return
    if ch == 1: return
    if st["session"] is None and ch in (3, 5):    # coach input before the new hello: drop
        log(kind="drop_before_hello", ch=name); return
    if ch in (2, 3):
        fn = "mic_owner.pcm" if ch == 2 else "mic_astra.pcm"; app(fn, p); app(fn + ".idx", f"{t_ns}\t{len(p)}\n".encode()); return
    if ch == 4: app("video.h264", p); app("video.idx", f"{t_ns}\t{len(p)}\n".encode()); return
    if ch == 5:
        m = json.loads(p); who = m.get("who")
        if who == "control":   # 12-30 18:4x (rt40z puppet mode, user: "the coach thinks and speaks in her place"): {"who":"control","op":"puppet","on":bool} -> engine inbox as is
            if m.get("op") != "puppet" or not isinstance(m.get("on"), bool): log(kind="drop_text", reason="bad control"); return
            with open(ENG / "inbox.txt", "a") as f: f.write(json.dumps({"who": "control", "op": "puppet", "on": m["on"]}) + "\n")
            log(kind="control_in", op="puppet", on=m["on"]); return
        if who == "inner_tool":   # 12-30 17:5x (user: "the coach should also inject tool calls, e.g. search"): coaching as HER tool call (rt40x+): {"who","name","args"}
            if not str(m.get("name", "")).strip(): log(kind="drop_text", reason="inner_tool without name"); return
            with open(ENG / "inbox.txt", "a") as f: f.write(json.dumps({"who": "inner_tool", "name": m["name"], "args": m.get("args") or {}}, ensure_ascii=False) + "\n")
            log(kind="text_in", who="inner_tool", name=m["name"], held=False); return
        if who not in ("owner", "astra", "inner", "inner_say") or not str(m.get("text", "")).strip(): log(kind="drop_text", reason="bad who/empty", who=who); return
        if who in ("inner", "inner_say"):   # 16:3x: inner_say = coaching as HER speech (rt40w+). 12-30 16:1x (user: "the coach could add thought blocks directly into her context"): the coach's coaching as HER thought; rt40v+ writes it as a self block
            with open(ENG / "inbox.txt", "a") as f: f.write(json.dumps({"who": who, "text": m["text"]}, ensure_ascii=False) + "\n")   # as is: no prefix, no TEXT_HOLD (engine picks the moment)
            log(kind="text_in", who=who, n=len(m["text"]), held=False); return
        plain = who == "astra" and (LIVE / "astra_plain").exists()   # user 12-30 (via the engine lead): "the coach may talk to her without a marker" -> no (Astra) prefix while this flag file exists
        rec = {"text": m["text"]} if plain else {"who": who, "text": m["text"]}
        with lock: held.append((time.time(), rec))   # 12-30 15:2x (the engine lead): held until the next glance line, so the text shares a tick with that second's sight + glance
        log(kind="text_in", who=who, plain=plain, n=len(m["text"]), held=True); return
    if ch == 6: app("played_her.jsonl", p + b"\n"); return
    if ch == 9:   # 12-30 18:1x (user: "I want to set the system prompt and reset state/memory myself"): {"op":"set_system","text"} | {"op":"reset"} -> live/control.jsonl (chat_ctl.py acts)
        try: m = json.loads(p)
        except Exception: log(kind="drop_control", reason="bad json"); return
        if m.get("op") not in ("set_system", "reset"): log(kind="drop_control", reason="bad op", op=m.get("op")); return
        m["t"] = time.time(); app("control.jsonl", (json.dumps(m, ensure_ascii=False) + "\n").encode()); log(kind="control", op=m["op"], n=len(m.get("text", ""))); return
    if ch == 7:
        app("game_state.jsonl", p + b"\n"); s = json.loads(p)
        gid = s.get("goal_id")
        for cid in ([gid] if gid in st["goals"] else list(st["goals"])):     # answer the named game_set_goal, else every pending one
            with open(ENG / "tool_results.jsonl", "a") as f:
                f.write(json.dumps({"id": cid, "name": st["goals"][cid][1], "text": s.get("summary") or json.dumps(s, ensure_ascii=False)[:600]}, ensure_ascii=False) + "\n")
            st["goals"].pop(cid, None)
        return
    if ch == 8:
        app("events_pc.jsonl", p + b"\n")
        try:
            m = json.loads(p)
            if m.get("kind") == "act": m["t_pc_ns"] = m.get("t"); m["t"] = time.time(); app("act.jsonl", (json.dumps(m) + "\n").encode())   # executed actions -> glance_feed (wall clock)
        except Exception: pass
        return

held = []   # text interjections waiting for the next tick
def text_sync():   # flush held text right after the glance feed writes its VEC line for this second (max wait HOLD_MAX s)
    pf = ENG / "percept.txt"; pf.touch(); off = pf.stat().st_size; HOLD_MAX = float(os.environ.get("TEXT_HOLD_MAX", 1.2))
    while True:
        tick = False
        try:
            if pf.stat().st_size < off: off = 0
            with open(pf, "rb") as f:
                f.seek(off); data = f.read(); off += len(data)
            tick = b"VEC\tglance" in data
        except FileNotFoundError: pass
        with lock:
            if held and (tick or time.time() - held[0][0] > HOLD_MAX):
                with open(ENG / "inbox.txt", "a") as f:
                    for t0, rec in held: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                log(kind="text_flush", n=len(held), why="tick" if tick else "timeout", wait_ms=round(1000 * (time.time() - held[0][0]))); held.clear()
        time.sleep(0.02)
def ack_watch():   # chat_ctl.py -> live/control_ack.jsonl -> ch18 {"kind":"control_ack",...}
    q = LIVE / "control_ack.jsonl"; q.touch(); off = q.stat().st_size
    while True:
        with q.open("rb") as h:
            h.seek(off)
            for line in h:
                if not line.endswith(b"\n"): break
                off += len(line)
                try: send_json(18, {"kind": "control_ack", **json.loads(line)})
                except Exception: pass
        time.sleep(0.2)
def status_watch():   # chat channel: live/chat_status.json (chat_ctl.py) -> ch18 kind=chat_status every 3 s
    f = LIVE / "chat_status.json"
    while True:
        try:
            if f.exists(): send_json(18, {"kind": "chat_status", **json.loads(f.read_text())})
        except Exception: pass
        time.sleep(3)
def tool_watch():   # engine tool calls -> act.goal
    f = ENG / "tool_calls.jsonl"; f.touch(); off = f.stat().st_size
    while True:
        if f.stat().st_size < off: off = 0   # engine restarted in the same dir
        with f.open("rb") as h:
            h.seek(off)
            for line in h:
                if not line.endswith(b"\n"): break
                off += len(line); c = json.loads(line)
                if c.get("name") in ("set_goal", "game_set_goal"):   # 12-30: generic name set_goal (game_set_goal kept for old engines)
                    g = (c.get("args") or {}).get("goal", ""); ok = send_json(19, {"goal": g, "id": c["id"]})
                    st["goals"][c["id"]] = (time.time(), c["name"]); log(kind="act_goal", goal=g, sent=ok)
        time.sleep(0.05)

def goalvec_watch():   # 12-30: goal_proj.py -> <live>/goal_vec.q {"id","goal","vec":[512]} -> ch20 act.goal_vec (JSON payload)
    q = LIVE / "goal_vec.q"; q.touch(); off = q.stat().st_size
    while True:
        with q.open("rb") as h:
            h.seek(off)
            for line in h:
                if not line.endswith(b"\n"): break
                off += len(line)
                try: m = json.loads(line)
                except Exception: continue
                ok = send_json(20, {"id": m.get("id"), "goal": m.get("goal", ""), "vec": m["vec"], "near": m.get("near", [])}); log(kind="act_goal_vec", goal=m.get("goal", ""), sent=ok)
        time.sleep(0.05)

def voice_watch():  # rig -> PC: <live>/out_voice.q lines {"say_id","seq","pcm_b64"} or {"cancel": say_id|"*"}; events -> text.out
    import base64
    q = LIVE / "out_voice.q"; q.touch(); off = q.stat().st_size; ev = ENG / "events.jsonl"; ev.touch(); eoff = ev.stat().st_size
    while True:
        with q.open("rb") as h:
            h.seek(off)
            for line in h:
                if not line.endswith(b"\n"): break
                off += len(line); m = json.loads(line)
                if "cancel" in m: send_json(17, {"say_id": m["cancel"]}); continue
                hd = json.dumps({"say_id": m["say_id"], "seq": m["seq"], "sr": 24000}).encode()
                send(16, struct.pack(">H", len(hd)) + hd + base64.b64decode(m["pcm_b64"]))
        if ev.stat().st_size < eoff: eoff = 0   # engine restarted in the same dir
        with ev.open("rb") as h:
            h.seek(eoff)
            for line in h:
                if not line.endswith(b"\n"): break
                eoff += len(line)
                try: e = json.loads(line)
                except Exception: continue
                if e.get("kind") in ("say_clause", "said", "speak_stopped_ext", "speak_stopped_tool", "heard", "tool_call", "think_now", "puppet_mode") or str(e.get("kind", "")).startswith("tool"):
                    if e.get("kind") == "puppet_mode": st["puppet"] = {"kind": "puppet_mode", "on": e.get("on"), "t": e.get("t")}
                    send_json(18, {"kind": e["kind"], "text": e.get("text", ""), "t": e.get("t"), **({"name": e["name"], "args": e.get("args")} if "name" in e else {}), **({"who": e["who"]} if "who" in e else {}), **({"on": e["on"]} if "on" in e else {})})   # 18:4x: heard carries who (user/astra/game)
                elif e.get("kind") in ("inner", "inner_say", "inner_tool"):   # 12-30 16:2x (the engine lead): confirm to the PC coach that an injected thought / speech entered her context (rt40v/w+)
                    send_json(18, {"kind": e["kind"], "text": e.get("text", ""), "t": e.get("t"), **({"name": e["name"], "args": e.get("args")} if "name" in e else {})})
                elif e.get("kind") == "block" and e.get("channel") in ("self", "tool") and str(e.get("text", "")).strip():   # 12-30: thought / tool call, for the user's watch window on the PC
                    tx = e["text"]
                    if e["channel"] == "tool":
                        mm = re.search(r'invoke name="([^"]+)"', tx); gg = re.search(r'parameter name="goal">([^<]*)<', tx)
                        tx = (mm.group(1) if mm else "tool") + ("(" + gg.group(1) + ")" if gg else "")
                    send_json(18, {"kind": e["channel"], "text": tx, "t": e.get("t")})
        time.sleep(0.02)

def serve():
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("127.0.0.1", A.port)); s.listen(1)
    log(kind="listen", port=A.port); print("bridge listening", A.port, flush=True)
    while True:
        c, addr = s.accept(); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with lock: old = st["conn"]; st["conn"] = c; st["session"] = None; st["seq"] = 0
        if old:
            try: old.close()
            except OSError: pass
        log(kind="connect"); c.settimeout(15.0)
        import uuid; send_json(0, {"role": "brain", "client": "server-bridge", "session": uuid.uuid4().hex[:12], "proto": 0})
        if st.get("puppet"): send_json(18, dict(st["puppet"], replay=True))   # 18:5x (the coach): tell a (re)connecting PC the current puppet mode   # the PC-side lead 12-29: PC confirms the session only after the brain hello
        try:
            while True:
                n = struct.unpack(">I", recv_exact(c, 4))[0]; body = recv_exact(c, n)
                ch, t_ns, seq = struct.unpack(">BQI", body[:13]); handle(ch, t_ns, seq, body[13:])
        except (ConnectionError, socket.timeout, OSError, ValueError) as e:
            log(kind="disconnect", why=repr(e)[:120])
        with lock:
            if st["conn"] is c: st["conn"] = None; st["session"] = None
        try: c.close()
        except OSError: pass

def hb():
    while True: send(1, b""); time.sleep(5)
threading.Thread(target=tool_watch, daemon=True).start(); threading.Thread(target=ack_watch, daemon=True).start(); threading.Thread(target=status_watch, daemon=True).start(); threading.Thread(target=text_sync, daemon=True).start(); threading.Thread(target=goalvec_watch, daemon=True).start(); threading.Thread(target=voice_watch, daemon=True).start()
threading.Thread(target=hb, daemon=True).start(); serve()
