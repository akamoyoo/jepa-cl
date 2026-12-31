"""Five-phase timeline for World5: per arm, old_mean, motion, occlusion, language (online sign) and effective rank over transactions."""
import json, sys, os
from PIL import Image, ImageDraw
d0, out = sys.argv[1], sys.argv[2]
ARMS = [("local", (255, 120, 90), "always updating (local)"), ("frozen", (150, 150, 160), "frozen after base"), ("trial", (90, 200, 255), "trial + consolidation")]
PANELS = [("old_mean", "mean of old capabilities"), ("motion", "motion twins (online sign)"), ("occlusion", "occlusion twins (online sign)"),
          ("language", "language twins (online sign)"), ("writes", "cumulative long-term writes"), ("rank", "effective rank of the state")]
data, bounds = {}, None
for a, _, _ in ARMS:
    ev, tx = [], []
    for l in open(f"{d0}/2402_{a}.log"):
        if l.startswith("{"):
            d = json.loads(l)
            if d.get("event") == "evaluation": ev.append(d)
            if d.get("event") == "transaction": tx.append(d)
    data[a] = (ev, tx)
    if bounds is None:
        bounds, last = [], None
        for i, t in enumerate(tx):
            if t["phase"] != last: bounds.append((i, t["phase"])); last = t["phase"]
        N = len(tx)
W, H, L, T, PH = 1500, 190, 70, 60, 150
im = Image.new("RGB", (W, T + len(PANELS) * H + 20), (16, 20, 28)); dr = ImageDraw.Draw(im)
dr.text((L, 10), "World5 v4b, seed 2402: learned world -> long static -> long junk -> new rule -> old rule returns   (x = transactions; no boundary is told to the learner)", fill=(230, 230, 230))
for k, (a, c, name) in enumerate(ARMS):
    dr.line([L + 20 + k * 330, 36, L + 60 + k * 330, 36], fill=c, width=3); dr.text((L + 68 + k * 330, 30), name, fill=c)
X = lambda i: L + (W - L - 30) * i / N
for pi, (key, title) in enumerate(PANELS):
    y0 = T + pi * H; top, bot = y0 + 26, y0 + 26 + PH
    vals = []
    for a, c, _ in ARMS:
        ev, tx = data[a]
        if key == "writes":
            s, pts = 0, []
            for i, t in enumerate(tx): s += bool(t.get("accepted")); pts.append((i + 1, s))
        elif key == "rank":
            pts = [(i + 1, t.get("rank_old", 0)) for i, t in enumerate(tx)]
        else:
            pts = []
            for e in ev:
                i = e.get("window", 0)
                v = e["old_mean"] if key == "old_mean" else e["scores"].get("base/" + key, {}).get("online", {}).get("sign")
                if v is not None: pts.append((i, v))
        vals.append(pts)
    hi = 1.0 if key not in ("writes", "rank") else max(1e-9, max(v for p in vals for _, v in p))
    Y = lambda v: bot - PH * min(max(v / hi, 0), 1)
    for (i, ph), nx in zip(bounds, bounds[1:] + [(N, None)]):
        shade = {"base": (22, 28, 38), "static": (30, 30, 46), "junk": (46, 30, 30), "new": (26, 42, 30), "return": (22, 28, 38)}[ph]
        dr.rectangle([X(i), top, X(nx[0]), bot], fill=shade)
        if pi == 0: dr.text((X(i) + 4, top - 14), ph, fill=(200, 200, 120))
    for g in (0, .5, 1):
        dr.line([L, Y(g * hi), W - 30, Y(g * hi)], fill=(60, 66, 80)); dr.text((8, Y(g * hi) - 6), f"{g * hi:.2f}" if hi <= 1 else f"{g * hi:.0f}", fill=(150, 150, 150))
    dr.text((L, y0 + 6), title, fill=(220, 220, 220))
    for (a, c, _), pts in zip(ARMS, vals):
        if len(pts) > 1: dr.line([(X(i), Y(v)) for i, v in pts], fill=c, width=2)
im.save(out); print("saved", out, im.size)
