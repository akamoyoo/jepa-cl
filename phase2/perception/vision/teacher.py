# 2026-12-28: teacher = Glimmer seeing the frame through its own vision (640x360, ~299 tokens) in the engine layout.
# Per image: DINOv2-small summary (student input) + 3 prompts -> greedy reply (<= 40 tokens) + top-64 log-probs. Shards in data/T_*.pt.
import os, sys, json, time, glob, random, torch, numpy as np
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("MEMFRAC", "0.30"))); torch.set_num_threads(4)
sys.path.insert(0, "/root/work/vproj"); from vcommon import *
from PIL import Image
D = "/root/work/vproj/data"; NIMG = int(os.environ.get("NIMG", 12)); LIMIT = int(os.environ.get("LIMIT", 100000))
SRC_CAP = {"mc": int(os.environ.get("CAP_MC", 2100)), "coco": int(os.environ.get("CAP_COCO", 3600)), "shot": int(os.environ.get("CAP_SHOT", 1500))}
def manifest():
    out = {}
    for f in glob.glob(D + "/man_*.jsonl"):
        for l in open(f):
            try: m = json.loads(l)
            except Exception: continue
            out[m["id"]] = m
    return out
def prompts_for(m, r):
    rest = [p for p in PROMPTS[1:]]
    if m["src"] == "shot": return [PROMPTS[0], PROMPTS[1], r.choice([PROMPTS[2], PROMPTS[3], PROMPTS[4]])]
    return [PROMPTS[0]] + r.sample(rest, 2)
if __name__ == "__main__":
    G, tok = load(); Fm = Fmt(tok); st = stops(tok); embed = glim_vision(); dino = Dino(); kv0, NS = sys_kv(G, Fm)
    done = set()
    for f in glob.glob(D + "/T_*.pt"): done |= {k for k in torch.load(f)}
    print("loaded", torch.cuda.memory_allocated() // 2**20, "MiB; done", len(done), flush=True)
    shard = len(glob.glob(D + "/T_*.pt")); buf = {}; t0 = time.time(); nrep = 0; idle = 0
    while nrep < LIMIT and not os.path.exists(D + "/STOP"):
        man = manifest(); cnt = {s: 0 for s in SRC_CAP}
        for k in done: cnt[k.split("/")[0]] = cnt.get(k.split("/")[0], 0) + 1
        todo = {}
        for k, m in sorted(man.items()):
            if k in done or k in buf or cnt[m["src"]] >= SRC_CAP[m["src"]]: continue
            todo.setdefault(m["src"], []).append(m)
        # tests first, then round-robin across sources
        for s in todo: todo[s].sort(key=lambda m: (m["split"] != "test", random.Random(m["id"]).random()))
        batch = []
        while len(batch) < NIMG and any(todo.values()):
            for s in list(todo):
                if todo[s] and len(batch) < NIMG and cnt[s] < SRC_CAP[s]: batch.append(todo[s].pop(0)); cnt[s] += 1
        if not batch:
            idle += 1
            if idle > 30: break
            time.sleep(20); continue
        idle = 0; seqs, meta = [], []; pils = [Image.open(m["path"]).convert("RGB") for m in batch]
        feats = dino([np.asarray(p) for p in pils]).half().cpu()
        for m, pil, fe in zip(batch, pils, feats):
            r = random.Random(m["id"]); img = embed(pil); sp = stamp(r); qs = prompts_for(m, r)
            for q in qs: seqs.append(embed_pieces(G, pieces(Fm, sp, q, img))); meta.append((m["id"], q))
            buf[m["id"]] = {"meta": m, "dino": fe, "stamp": sp, "n_img": int(img.shape[0]), "replies": {}}
        res = gen_prefix(G, kv0, NS, seqs, max_new=40, stop=st)
        for (k, q), (o, ti, tl) in zip(meta, res): buf[k]["replies"][q] = {"reply": o, "ti": ti, "tl": tl}; nrep += 1
        if len(buf) >= 300:
            torch.save(buf, f"{D}/T_{shard:03d}.pt"); done |= set(buf); buf = {}; shard += 1
        if (len(done) + len(buf)) % (NIMG * 5) < NIMG:
            k, q = meta[0]; print(len(done) + len(buf), "imgs", nrep, "replies", round(time.time() - t0), "s", cnt, "|", k, q, "->", repr(tok.decode([t for t in res[0][0] if t not in st]))[:120], flush=True)
    if buf: torch.save(buf, f"{D}/T_{shard:03d}.pt")
    print("TEACHER_DONE", nrep, round(time.time() - t0), flush=True)
