"""World5 five-phase summary: per arm, per phase end: old_mean, new_rule, writes in phase, weight displacement, rank, per-capability online sign."""
import json, sys, glob, os
d0 = sys.argv[1]
for a in ("local", "frozen", "trial", "bp", "bp_trial"):
    p = f"{d0}/2402_{a}.log"
    if not os.path.exists(p): continue
    tx, ev, boot = [], [], None
    for l in open(p):
        if not l.startswith("{"): continue
        d = json.loads(l)
        if d.get("event") == "transaction": tx.append(d)
        if d.get("event") == "evaluation": ev.append(d)
        if d.get("event") == "bootstrap_failed": boot = d
    print(f"== {a}: transactions {len(tx)}, accepted {sum(bool(t.get('accepted')) for t in tx)}" + ("  BOOTSTRAP FAILED" if boot else ""))
    for ph in ("base", "static", "junk", "new", "return"):
        t = [x for x in tx if x["phase"] == ph]
        e = [x for x in ev if x["phase"] == ph and x.get("at") == "end"]
        if not t or not e: continue
        e = e[-1]
        s = {k[5:9]: round(v["online"]["sign"], 2) for k, v in e["scores"].items() if k.startswith("base/")}
        n = {k[4:8]: round(v["online"]["sign"], 2) for k, v in e["scores"].items() if k.startswith("new/")}
        print(f"  {ph:7s} tx {len(t):3d} writes {sum(bool(x.get('accepted')) for x in t):3d}  old_mean {e['old_mean']:.3f}  new_rule {e.get('new_rule', float('nan')):.3f}  "
              f"disp {e['displacement']['relative']:.4f}  phase_disp {e.get('phase_displacement', {}).get('relative', float('nan')):.4f}  rank {t[-1].get('rank_old', 0):.1f}  old {s}  new {n}")
