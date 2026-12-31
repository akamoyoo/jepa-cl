# NOTE: model-facing strings in this file were Chinese in the original runs; they are translated here for the public repo.
# 2026-12-28: shared pieces: Glimmer vision tower (HF parts), DINOv2-small summary exactly as vision_fast.py,
# engine-format message layout for one frame + one question, prefix-KV forward/generation.
import os, sys, json, random, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "/root/work/vproj"); sys.path.insert(0, "/root/sb/beacon")
from ecommon import *          # copy of ear/common.py (load, layers, pad_batch, KV, stops)
from engfmt import Fmt         # copy of ear/engfmt.py (engine SYS, heard/said headers, speak prompt)
PREFIX = "(what I see)"
PROMPTS = ["Describe what you see.", "Is there any text in the picture? What does it say?", "What am I doing right now?", "What objects are in the picture, and roughly where?", "Where is this?"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

class Dino:
    """DINOv2-small -> 16 x 384 (4x4 pooled patch tokens), same ops as vision_fast.FastVision.push"""
    def __init__(s, size=224, grid=4):
        from transformers import AutoModel; s.size, s.grid = size, grid
        s.enc = AutoModel.from_pretrained("facebook/dinov2-small", dtype=torch.bfloat16).cuda().eval()
        s.m = torch.tensor(MEAN, device="cuda")[:, None, None]; s.s = torch.tensor(STD, device="cuda")[:, None, None]
    @torch.no_grad()
    def __call__(s, frames):   # list of HxWx3 uint8 -> (B,16,384) float
        out = []
        for fr in frames:
            im = torch.as_tensor(fr).cuda().permute(2, 0, 1)[None].float() / 255
            im = (F.interpolate(im, size=(s.size, s.size), mode="bilinear", antialias=True) - s.m) / s.s
            h = s.enc(pixel_values=im.bfloat16()).last_hidden_state[:, 1:]; g = int(h.shape[1] ** .5)
            out.append(F.adaptive_avg_pool2d(h.float().transpose(1, 2).reshape(1, -1, g, g), s.grid).reshape(1, 384, s.grid * s.grid).transpose(1, 2)[0])
        return torch.stack(out)

def glim_vision():
    from safetensors import safe_open
    from transformers import AutoConfig, AutoProcessor
    from transformers.models.muse_glimmer import modeling_muse_glimmer as M
    cfg = AutoConfig.from_pretrained(HF); vc = cfg.vision_config; vc._attn_implementation = "sdpa"
    idx = json.load(open(f"{HF}/model.safetensors.index.json"))["weight_map"]; hs = {}
    def get(n):
        f = idx[n]
        if f not in hs: hs[f] = safe_open(f"{HF}/{f}", "pt", device="cpu")
        return hs[f].get_tensor(n)
    class Vis(nn.Module):
        def __init__(s):
            super().__init__(); s.vision_tower = M.MuseGlimmerVisionModel(vc); s.vision_adapter = M.MuseGlimmerVisionAdapter(cfg)
            s.vision_projection = nn.Linear(cfg.projector_hidden_size, cfg.text_config.hidden_size, bias=False)
            s.perception_emb_norm = M.MuseGlimmerRMSNorm(eps=cfg.text_config.rms_norm_eps, with_scale=False)
        def forward(s, pv, thw):
            o = s.vision_tower(pixel_values=pv, grid_thw=thw)
            return s.perception_emb_norm(s.vision_projection(s.vision_adapter(o.last_hidden_state)))
    V = Vis(); sd = {k[len("model."):]: get(k) for k in idx if k.startswith(("model.vision_tower", "model.vision_adapter", "model.vision_projection"))}
    V.load_state_dict(sd, strict=False); V = V.to("cuda", torch.bfloat16).eval(); proc = AutoProcessor.from_pretrained(HF)
    @torch.no_grad()
    def embed(pil):   # one PIL image -> (N, 6656) bf16 image embeddings (what fills the <|patch|> positions)
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "x"}]}]
        p = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        b = proc(text=[p], images=[pil], return_tensors="pt", images_kwargs={"max_image_tokens": 320})
        return V(b["pixel_values"].cuda().to(torch.bfloat16), b["image_grid_thw"].cuda())
    return embed

def stamp(r):
    return "" if r.random() < 0.5 else f"[{r.randint(0, 23):02d}:{r.randint(0, 59):02d}] "

def pieces(Fm, st, q, img):
    """after the engine SYS: heard(stamp + PREFIX + img) + heard(q) + speak prompt + 'assistant to=user'. img is a tensor
    (N, D) of embeddings, or None (= the frame message is absent: the 'no image' baseline)."""
    P = []
    if img is not None: P += [Fm.hh + Fm.t(st + PREFIX), img, Fm.eot]
    P += [Fm.hh + Fm.t(q) + Fm.eot, Fm.speak + Fm.hu]
    return P

def embed_pieces(G, P):
    return torch.cat([p.to(torch.bfloat16) if torch.is_tensor(p) else G.emb(torch.tensor(p, device="cuda")[None])[0] for p in P], 0)

class PrefixKV:
    """fixed prefix k/v per layer; optional growing part (for generation)."""
    def __init__(s, kv, B, grow=False): s.kv = kv; s.B = B; s.grow = grow; s.k = {}; s.v = {}
    def update(s, k, v, li, kwargs=None):
        if s.grow and li in s.k: k = torch.cat([s.k[li], k], 2); v = torch.cat([s.v[li], v], 2)
        if s.grow: s.k[li], s.v[li] = k, v
        pk, pv = s.kv.k[li], s.kv.v[li]
        return torch.cat([pk.expand(s.B, -1, -1, -1), k], 2), torch.cat([pv.expand(s.B, -1, -1, -1), v], 2)

def sys_kv(G, Fm):
    ids = torch.tensor(Fm.sys, device="cuda"); n = len(ids); kv = KV()
    with torch.no_grad(): layers(G, G.emb(ids[None]), torch.arange(n, device="cuda")[None], torch.ones(1, n, n, dtype=torch.bool, device="cuda").tril(), cache=kv)
    return kv, n

@torch.no_grad()
def gen_prefix(G, kv0, NS, E, max_new=40, stop=(), topk=64, CH=8):
    """greedy batched generation after the cached SYS. E: list of (n, D) embeddings. Left-padded inside the non-prefix part."""
    n = [len(e) for e in E]; N = max(n); Bn = len(E); D = E[0].shape[1]
    h0 = torch.zeros(Bn, N, D, dtype=torch.bfloat16, device="cuda"); off = torch.tensor([N - x for x in n], device="cuda")
    for i, e in enumerate(E): h0[i, N - n[i]:] = e
    ar = torch.arange(N, device="cuda"); pos = NS + (ar[None] - off[:, None]).clamp(min=0); valid = ar[None] >= off[:, None]
    mask = ((ar[:, None] >= ar[None, :])[None] & valid[:, None, :]) | torch.eye(N, dtype=torch.bool, device="cuda")[None]
    pm = torch.ones(Bn, N, NS, dtype=torch.bool, device="cuda"); full = torch.cat([pm, mask], 2); kv = PrefixKV(kv0, Bn, grow=True); hs = []; parts = []
    for c in range(0, Bn, CH):   # prefill in chunks (MoE/MLP activations), then merge the caches for batched decoding
        kc = PrefixKV(kv0, min(CH, Bn - c), grow=True); hs.append(layers(G, h0[c:c + CH], pos[c:c + CH], full[c:c + CH], cache=kc)[:, -1:]); parts.append(kc)
    for li in parts[0].k: kv.k[li] = torch.cat([p.k[li] for p in parts], 0); kv.v[li] = torch.cat([p.v[li] for p in parts], 0)
    del parts; h = torch.cat(hs, 0)
    out = [[] for _ in range(Bn)]; ti = [[] for _ in range(Bn)]; tl = [[] for _ in range(Bn)]; done = torch.zeros(Bn, dtype=torch.bool, device="cuda")
    last = h[:, -1:]; p = pos[:, -1:]; kmask = valid
    for t in range(max_new):
        lp = G.logits(last[:, 0]).float().log_softmax(-1); v, ix = lp.topk(topk, -1); nx = ix[:, 0]
        for i in range(Bn):
            if not done[i]: out[i].append(int(nx[i])); ti[i].append(ix[i].cpu()); tl[i].append(v[i].half().cpu())
        done |= torch.tensor([int(x) in stop for x in nx.tolist()], device="cuda")
        if bool(done.all()): break
        p = p + 1; kmask = torch.cat([kmask, torch.ones(Bn, 1, dtype=torch.bool, device="cuda")], 1)
        last = layers(G, G.emb(nx[:, None]), p, torch.cat([torch.ones(Bn, 1, NS, dtype=torch.bool, device="cuda"), kmask[:, None, :]], 2), cache=kv)
    return [(out[i], torch.stack(ti[i]).to(torch.int32), torch.stack(tl[i])) for i in range(Bn)]
