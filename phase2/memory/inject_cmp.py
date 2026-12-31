# compare PyTorch (rows_sorted.json) with llama.cpp (inject_test output): first-token agreement, KL over PyTorch's top-20, answers.
# usage: inject_cmp.py dump_dir out_mem.txt [out_nomem.txt] hf_dir
import json, sys, math
from transformers import AutoTokenizer
d = sys.argv[1]; tok = AutoTokenizer.from_pretrained(sys.argv[-1]); R = json.load(open(d + '/rows_sorted.json'))
def load(p):
    out = []
    for l in open(p):
        if not l.startswith('ROW'): continue
        a, g = l.split(' GEN'); top = {int(x.split(':')[0]): float(x.split(':')[1]) for x in a.split(' TOP ')[1].split()}
        out.append((top, tok.decode([int(x) for x in g.split()]).strip()))
    return out
outs = [load(p) for p in sys.argv[2:-1]]
def kl(pt, lc):   # KL(PyTorch || llama.cpp) over PyTorch's top-20; a token missing from llama.cpp's top-20 gets its floor
    fl = min(lc.values()) - 1; return sum(math.exp(lp) * (lp - lc.get(t, fl)) for t, lp in pt)
for name, O in zip(['memory', 'no memory'], outs):
    same = sum(max(o[0], key=o[0].get) == r['top'][0][0] for o, r in zip(O, R)); ks = [kl(r['top'], o[0]) for o, r in zip(O, R)]
    eq = sum(o[1] == r['gen'] for o, r in zip(O, R))
    print(f'{name}: first token same {same}/{len(R)}  mean KL {sum(ks)/len(ks):.3f}  median {sorted(ks)[len(ks)//2]:.3f}  identical answers {eq}/{len(R)}')
for i, r in enumerate(R):
    print(json.dumps({'ep': r['ep'], 'merges': r['merges'], 'kind': r['kind'], 'q': r['q'], 'gold': r['gold'], 'pytorch': r['gen'], **{n: O[i][1] for n, O in zip(['llamacpp', 'llamacpp_nomem'], outs)}}, ensure_ascii=False))
