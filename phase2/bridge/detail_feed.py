# NOTE: model-facing strings in this file were Chinese in the original runs; they are translated here for the public repo.
# 2026-12-30: trigger for DETAILED sight (user: "every now and then give a detailed image" / "no need for native tokens, 8/16/32/64 are all available").
# No native image: eye_feed.py itself sends a K64 sight frame every DETAIL_S (12 s) instead of K16. This script only asks for an
# extra K64 frame at once on an event: health down, inventory change, big glance surprise. It writes the reason to
# <run>/live/detail_req; eye_feed consumes it (MIN_GAP 4 s). Events only trigger a closer look; nothing is sent to her as a signal.
# Health comes from the game_state summary ("health 17/20"; the original runs used a Chinese summary). Usage: detail_feed.py RUN
import os, sys, re, json, time
RUN = sys.argv[1]; L = RUN + "/live"; REQ = L + "/detail_req"; REL = float(os.environ.get("SURPRISE_REL", 2.0))
log = open(L + "/detail.log", "a", buffering=1)
def tail_open(p):
    open(p, "a").close(); f = open(p, "r", encoding="utf-8", errors="ignore"); f.seek(0, 2); return f
fg, fl = tail_open(L + "/game_state.jsonl"), tail_open(L + "/glance.log"); prev = None
print("detail ready", flush=True)
while True:
    why = None
    for l in fg.readlines():
        try: s = json.loads(l)
        except Exception: continue
        m = re.search(r"health (\d+(?:\.\d+)?)/", s.get("summary") or ""); hp = float(m.group(1)) if m else None
        inv = s.get("inventory") or {}
        if prev is not None:
            if hp is not None and prev[0] is not None and hp < prev[0]: why = "health"
            elif inv != prev[1] or s.get("inv_events"): why = why or "inventory"
        prev = (hp, inv)
    for l in fl.readlines():
        try:
            if json.loads(l).get("rel", 0) >= REL: why = why or "surprise"
        except Exception: pass
    if why:
        open(REQ, "w").write(why); log.write(json.dumps({"t": round(time.time(), 2), "why": why}) + "\n")
    time.sleep(0.2)
